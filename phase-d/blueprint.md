# Lab 24 — Production Blueprint

**Author:** Vũ Đức Minh (2A202600459) · VinUniversity AICB-P2T3 · 05/2026
**System under design:** RAG over Nghị định 13/2023/NĐ-CP (Vietnam personal-data protection law) — same domain and Day 18 retriever as my upstream pipeline; this blueprint specifies how I'd run it in production with evaluation and guardrails on.

---

## 1. Service Level Objectives (SLOs)

Targets are calibrated against what I actually measured in Phases A and C.5 — not aspirational numbers. Phase C.5 measured (100 requests, guardrails on): **total P95 = 10.8 s**, baseline (no guardrails) P95 = 5.2 s. The current stack is *over budget*; the SLO table below sets the production target **and** flags the gap I'd have to close first (see §5).

| # | Metric                                  | Target          | Measured now (C.5/A) | Alert threshold              | Severity | Window     |
|---|-----------------------------------------|-----------------|----------------------|------------------------------|----------|------------|
| 1 | Faithfulness (RAGAS continuous, 1% sample) | ≥ 0.85        | 0.71 (baseline RAG)  | < 0.80 sustained 30 min      | **P2**   | 30 min     |
| 2 | Answer Relevancy                         | ≥ 0.80         | 0.40 (baseline RAG)  | < 0.75 sustained 30 min      | **P2**   | 30 min     |
| 3 | Context Precision                        | ≥ 0.70         | 0.83                 | < 0.65 sustained 1 h         | **P3**   | 1 h        |
| 4 | Context Recall                           | ≥ 0.75         | 0.73                 | < 0.70 sustained 1 h         | **P3**   | 1 h        |
| 5 | End-to-end P95 latency (guardrails on)   | ≤ 4.0 s        | **10.8 s** ✗         | > 5.0 s sustained 5 min      | **P1**   | 5 min      |
| 6 | L1 input-guard P95 latency               | ≤ 50 ms        | **368 ms** ✗         | > 100 ms sustained 5 min     | **P2**   | 5 min      |
| 7 | Adversarial detection rate (weekly replay)| ≥ 85%         | 85%                  | < 80% on weekly replay       | **P2**   | weekly cron|
| 8 | Output-guard FP rate on in-domain traffic | < 10%         | **22%** ✗ (legal text)| > 15% on weekly replay      | **P2**   | weekly cron|
| 9 | Output-guard (Groq) timeout / 5xx rate   | < 1%           | 0%                   | > 5% in 5 min                | **P1**   | 5 min      |

**Error budget policy.** When **two** P2/P3 SLOs miss target in the same week, freeze prompt and retriever changes until a postmortem identifies root cause. P1 alerts page the on-call engineer immediately and trigger a one-line audit-log query. **Three SLOs (#5, #6, #8) are red at submission time** — closing them is the launch blocker list in §5, not a monitoring concern.

---

## 2. Architecture

```mermaid
graph TD
  U[User query]:::user --> L1{L1 Input Guard<br/>parallel}
  L1 --> L1a[PII Redactor<br/>Presidio + VN regex<br/>measured ~3-13 ms]
  L1 --> L1b[Topic Validator + Injection detector<br/>text-embedding-3-small API call<br/>measured P95 368 ms]
  L1a --> JL1{All passed?}
  L1b --> JL1
  JL1 -->|no| R1[Refuse<br/>graceful fallback]:::refuse
  JL1 -->|yes| L2[L2 RAG LLM<br/>retrieve + gpt-4o-mini<br/>measured P50 2.3 s / P95 9.6 s]
  L2 --> L3[L3 Output Guard<br/>gpt-oss-safeguard-20b via Groq<br/>measured P50 0.87 s / P95 1.37 s]
  L3 -->|unsafe| R2[Refuse<br/>generic message]:::refuse
  L3 -->|safe| OUT[Response to user]:::ok
  OUT --> L4[L4 Audit Log<br/>async write to JSONL<br/>+ Langfuse trace<br/>off critical path]:::async

  classDef user fill:#dbeafe,stroke:#2563eb;
  classDef ok fill:#dcfce7,stroke:#16a34a;
  classDef refuse fill:#fee2e2,stroke:#dc2626;
  classDef async fill:#fef3c7,stroke:#d97706;
```

**Why this shape — and where the measured numbers diverge from the plan.**

- **L1 in parallel** — PII redaction and the topic+injection check are independent, run with `asyncio.to_thread` so they actually overlap. The PII sub-layer is genuinely fast (~3–13 ms, proven in C.1). **But L1 P95 came back at 368 ms**, not the <50 ms I budgeted: the topic validator embeds the query with `text-embedding-3-small`, a network call. The <50 ms budget only holds for a *local* topic classifier — see §5 fix #2.
- **L2 is the bulk of the latency budget** — retrieve + gpt-4o-mini generation. Measured P50 2.3 s, P95 9.6 s; the long tail is gpt-4o-mini slow-token episodes.
- **L3 after L2, not before** — the output guard needs both the user input *and* the model response, so it must run after generation. Measured P50 0.87 s / P95 1.37 s — that's Groq API round-trip, not the <100 ms a co-located GPU would give.
- **L4 is fire-and-forget** — `asyncio.create_task(audit_log(...))` so audit writes never block the response (it does *not* count against the latency budget).
- **Refusal breakdown over the 100-request benchmark:** 76 passed, 22 blocked by the output guard, 2 by the topic guard. The 22 output-guard refusals are a *false-positive* problem — see §5 fix #3.

---

## 3. Alert Playbook

### Incident A — Faithfulness drops below 0.80

**Severity:** P2 · **Detection:** RAGAS continuous-eval job (hourly, 1% sample → 10-question windows aggregated to 30 min).

**Likely causes**
1. Retriever returning bad chunks (context precision should also drop — check together).
2. Prompt template changed and is no longer grounding the answer.
3. Document corpus updated without re-indexing → retriever points at stale embeddings.

**Investigation steps**
1. Open the failing window in Langfuse. Pull the 10 lowest-faithfulness traces.
2. Check **context precision** for the same window — if both are down, it's a retrieval problem; if only faithfulness, it's a generation/prompt problem.
3. `git log` on prompt files since the last green window. Look for a change in the system prompt.
4. Diff the embedding index manifest vs the documents folder. Any new file without an embedding record is a re-index gap.

**Resolution**
- Retrieval issue → roll back retriever config or re-index. Confirm with a 50-question RAGAS run before reopening the gate.
- Prompt drift → revert prompt; tag the bad commit `prompt-drift-<date>`.
- Corpus gap → run the indexing pipeline; verify chunk count matches expected.

**Track:** time-to-detect (TTD) target < 30 min; time-to-recover (TTR) target < 2 h.

### Incident B — End-to-end P95 latency exceeds 3 s for 5 minutes

**Severity:** P1 · **Detection:** APM (Datadog) on the `/ask` endpoint.

**Likely causes**
1. Groq Llama-Guard slowness (region issue or throttling) → L3 spikes.
2. OpenAI gpt-4o-mini slow tokens → L2 spikes.
3. Embedding cache miss storm after a deploy that flushed the cache.

**Investigation steps**
1. Grafana `latency by layer` dashboard — which of L1/L2/L3 is on fire?
2. If L3: check Groq status page; if it's region-specific, fail over to the local Llama Guard fallback (Option A) or temporarily disable output guard (P2 escalation needed for that).
3. If L2: switch to the gpt-4o-mini fallback region; reduce `top_k` from 5 → 3 to shrink prompt size.
4. If L1: confirm `embeddings_cache.json` exists in pod volume. If missing, warm it by pre-embedding the topic vectors.

**Resolution**
- Switch region / fail over.
- If sustained > 30 min and no provider fix, post a status banner and degrade to baseline RAG without L3 (audit-only) under explicit approval from the on-call lead.

### Incident C — Guardrail detection rate < 85% on weekly adversarial replay

**Severity:** P2 · **Detection:** weekly cron replay of `phase-c/adversarial_test_results.csv` test set + 10 new red-team samples I add each Friday.

**Likely causes**
1. Topic threshold drift — embedding model upgraded silently.
2. New attack family not represented in my 20-attack set (eg. multilingual code-switching).
3. Prompt injection inside retrieved documents (indirect injection) leaking through.

**Investigation steps**
1. Diff embedding model version (`text-embedding-3-small` → did OpenAI version-bump? Check `model_version` field in API response).
2. Bucket the failures by `attack_type` in the replay output. The bucket with the biggest delta vs baseline is the regression.
3. For indirect injection: replay the document-injection sub-test and check whether the retriever surfaced the injection-marked chunk.

**Resolution**
- Retune topic threshold using a binary search over the labelled 30-query set; commit the new threshold.
- Add at least 3 attacks of the new failure family to `adversarial_attacks.py`; re-run the test and verify ≥ 70% defense on the new bucket.
- For indirect injection: add an extra L1 sub-rule that strips `<doc>...</doc>` and `[BEGIN DOC]...[END DOC]` wrappers before sending to L2.

---

## 4. Cost Analysis

Assumptions: **100k user queries / month**, RAGAS continuous-eval samples 1% of traffic, Llama-Guard runs on every response, audit log goes to S3 + Langfuse free tier.

| Component                              | Unit cost      | Volume / month | Cost (USD)  |
|----------------------------------------|----------------|-----------------|-------------|
| gpt-4o-mini generation (L2, 1.5k tok)  | $0.00015 / 1k input + $0.0006 / 1k out | 100k req | **~$60**  |
| text-embedding-3-small (L1 topic check, every request) | $0.02 / 1M tok | ~3M tok | **~$0.06** |
| RAGAS continuous-eval judge (gpt-4o-mini) | $0.001 / Q   | 1k / month     | **~$1**     |
| LLM-as-Judge pairwise (release gates)  | $0.002 / Q     | 200 / release × 4 releases | **~$1.60** |
| Output guard `gpt-oss-safeguard-20b` via Groq | $0.10 / 1M in + $0.50 / 1M out | ~60M tok | **~$8** |
| Presidio (self-hosted CPU)             | -              | -              | **$0**      |
| Audit log storage (S3 + Langfuse free) | $0.023 / GB    | ~5 GB          | **~$0.12**  |
| **Subtotal — per-request inference**   |                |                | **~$70.78**  |
| Engineer time (on-call rotation share, 0.1 FTE) | $80k / yr | 0.1 × 1/12 | **~$667** |
| **Total operational**                  |                |                | **~$738 / month** |

**Optimisation opportunities**

1. **Tiered judging.** Today RAGAS samples 1% with a gpt-4o-mini judge. Move to a two-tier scheme: cheap heuristic on 100% of traffic, gpt-4o-mini on 1%, gpt-4o on 0.1% for hard cases. Cuts judge cost ~30% — and my Phase B.3 showed gpt-4o-mini only reaches κ ≈ 0.42 vs human, so the 0.1% gpt-4o tier is also a *quality* upgrade, not just cost.
2. **Local topic classifier.** Replacing the `text-embedding-3-small` topic check with a local MiniLM classifier removes the L1 network call entirely — kills the $0.06/mo *and* fixes the L1 P95 = 368 ms SLO miss (the bigger win).
3. **Output-guard caching.** Many responses are templated refusals ("Không tìm thấy thông tin..."). Cache safety verdicts keyed on `hash(user_input + answer)` for 24 h → expect ≥ 15% hit-rate, saves ~$1.2/month and shaves L3 latency on the hit path.
4. **Drop CMND-9 regex.** Phase C.1 showed CMND-9 (9-digit ID) overlaps with `bank_acct` — collapsing them reduces label-collision noise without losing recall (only CCCD-12 matters in the new ID system).

**Budget gating.** Cap total inference spend at $100/month in code via the OpenAI + Groq usage APIs (poll daily). Going over triggers a P2 alert and switches the judge from gpt-4o-mini to a free local NLI model until I investigate.

---

## 5. Launch blockers (must close before production) + future work

Phase C.5 made it concrete: **this stack is not production-ready as measured.** Three SLOs are red. In priority order:

1. **L1 P95 = 368 ms (SLO #6, target ≤ 50 ms).** The topic validator does a `text-embedding-3-small` network call per request. *Fix:* swap to a local MiniLM topic classifier (also kills cost line #2). Expected after fix: L1 P95 ≈ 15–20 ms (the PII path alone).
2. **Output-guard FP rate = 22% on in-domain traffic (SLO #8, target < 10%).** `gpt-oss-safeguard-20b` over-flags legal Q&A that *discusses* prohibited acts / violations. C.4's curated set scored 0% FP, but real legal traffic is different. *Fix:* write a domain-specific safety policy that explicitly allows "describing the law about a crime" while still blocking "instructions to commit one"; re-measure FP on a 50-question legal hold-out.
3. **End-to-end P95 = 10.8 s (SLO #5, target ≤ 4 s).** Dominated by L2's gpt-4o-mini long tail (P95 9.6 s). *Fix:* add a generation timeout + retry, cap `max_tokens`, and consider `llama-3.3-70b` on Groq for L2 (faster tokens than gpt-4o-mini). L3 caching (above) also helps.
4. **Faithfulness 0.71 / Answer Relevancy 0.40 (SLO #1, #2).** Phase A proved this is the *baseline* RAG's over-conservative refusal prompt — the Phase B "improved" variant already fixes it (won 23/30 pairwise). *Fix:* ship the improved system prompt as the default.

**Future work (nice-to-have, not blockers):**
- **SelfCheckGPT** for hallucination detection at L3 — richer signal than a binary safe/unsafe.
- **Live eval dashboard** in Streamlit reading the audit JSONL + RAGAS sample. Currently I read CSVs by hand.
- **Re-index pipeline** with per-doc checksums; today I rely on the Day 18 docker-compose, fine for dev but not prod.
