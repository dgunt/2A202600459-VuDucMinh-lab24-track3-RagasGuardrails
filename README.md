# Lab 24 — Full Evaluation & Guardrail System

**Vũ Đức Minh · 2A202600459 ·  Track 3**

## Overview

End-to-end evaluation + defense-in-depth guardrail stack on top of a Vietnamese personal-data-protection RAG (Nghị định 13/2023/NĐ-CP). Builds on my Day 18 production RAG (hybrid retriever + reranker + gpt-4o-mini) and adds:

- **Phase A — RAGAS**: 50-question synthetic test set (50/25/25 evolution mix), all 4 RAGAS metrics, and a failure-cluster analysis of the bottom 10.
- **Phase B — LLM-as-Judge**: pairwise judge with swap-and-average position-bias mitigation, absolute 4-dim rubric, human-vs-judge Cohen's kappa, and quantified position + length bias.
- **Phase C — Guardrails**: PII redactor (Presidio + Vietnamese regex), embedding-based topic validator, 20-attack adversarial test set, Llama-Guard on Groq, and an async full-stack pipeline with per-layer latency benchmark.
- **Phase D — Blueprint**: SLO table, Mermaid architecture diagram, 3 incident playbooks, monthly cost estimate.

Skipped per agreed scope: A.4 CI/CD workflow, 5-minute demo video.

## Setup

```powershell
# 1) Install deps
py -m pip install -r requirements.txt
py -m spacy download en_core_web_sm   # for Presidio NER

# 2) Set keys (copy from .env.example)
#    OPENAI_API_KEY is required for all phases.
#    GROQ_API_KEY is needed for Phase C.4 (Llama Guard); without it,
#    output_guard returns is_safe=True with raw_label="unchecked".

# 3) Run phases in order
py phase-a/a1_generate_testset.py
py phase-a/a2_run_ragas.py
py phase-a/a3_failure_analysis.py

py phase-b/b1_pairwise_judge.py
py phase-b/b2_absolute_score.py
py phase-b/b3_kappa.py prepare      # writes to_label.csv + stub human_labels.csv
# … hand-label 10 rows in phase-b/human_labels.csv …
py phase-b/b3_kappa.py analyze
py phase-b/b4_bias_report.py

py phase-c/c1_pii_test.py
py phase-c/c2_topic_test.py
py phase-c/c3_adversarial_test.py
py phase-c/c4_output_test.py        # needs GROQ_API_KEY
py phase-c/c5_benchmark.py
```

## Repo layout

```
.
├── README.md                         # this file
├── requirements.txt
├── prompts.md                        # AI assistant prompt log
├── config.py
├── rag_pipeline.py                   # self-contained RAG (corpus = Nghị định 13)
├── data/corpus.md                    # OCR'd from Day 18
│
├── phase-a/
│   ├── a1_generate_testset.py
│   ├── a2_run_ragas.py
│   ├── a3_failure_analysis.py
│   ├── testset_v1.csv                # 50 questions, 50/25/25 mix
│   ├── testset_review_notes.md       # manual review notes
│   ├── ragas_results.csv             # per-question scores
│   ├── ragas_summary.json            # aggregate
│   └── failure_analysis.md           # bottom-10 + ≥2 clusters
│
├── phase-b/
│   ├── b1_pairwise_judge.py
│   ├── b2_absolute_score.py
│   ├── b3_kappa.py
│   ├── b4_bias_report.py
│   ├── pairwise_results.csv
│   ├── absolute_scores.csv
│   ├── to_label.csv                  # 10 pairs sampled for human labelling
│   ├── human_labels.csv              # student-filled
│   ├── kappa_analysis.md
│   ├── judge_bias_report.md
│   └── length_bias.png
│
├── phase-c/
│   ├── input_guard.py
│   ├── topic_guard.py
│   ├── output_guard.py
│   ├── full_pipeline.py
│   ├── adversarial_attacks.py
│   ├── c1_pii_test.py        c2_topic_test.py        c3_adversarial_test.py
│   ├── c4_output_test.py     c5_benchmark.py
│   ├── pii_test_results.csv  topic_test_results.csv
│   ├── adversarial_test_results.csv  llamaguard_test_results.csv
│   └── latency_benchmark.csv + latency_benchmark.json
│
└── phase-d/blueprint.md
```

## Results summary

All numbers below are from the runs committed in this repo. Exact figures live
in the listed output files.

### Phase A — RAGAS (engine: ragas 0.4.3; judge: gpt-4o-mini)

Test set: **50 questions** — 25 simple / 12 reasoning / 13 multi_context (≈ 50/25/25), one row (Q9) hand-edited (see [testset_review_notes.md](phase-a/testset_review_notes.md)).

| Metric | Score | Target | Min OK | Status |
|--------|-------|--------|--------|--------|
| Faithfulness     | **0.71** | ≥0.85 | 0.75 | ✗ below min |
| Answer Relevancy | **0.40** | ≥0.80 | 0.70 | ✗ well below — see note |
| Context Precision| **0.83** | ≥0.70 | 0.60 | ✓ |
| Context Recall   | **0.73** | ≥0.75 | 0.65 | ✓ above min |

**Key finding (see [failure_analysis.md](phase-a/failure_analysis.md)):** the dominant failure is *not* retrieval — context precision is 0.83. It's the **baseline RAG refusing to answer** ("Không tìm thấy thông tin") on 14/50 questions even when the correct context was retrieved (CP 0.83–1.00). The baseline system prompt is too conservative, especially on "Tại sao..." reasoning questions. That's also why Answer Relevancy is so low: a refusal answer has near-zero relevancy. This is the exact weakness the Phase B "improved" variant fixes.

### Phase B — LLM-as-Judge (baseline vs improved RAG, 30 pairs)

- **Pairwise (swap-and-average):** improved RAG wins **23/30**, ties 7/30, loses 0 — see [pairwise_results.csv](phase-b/pairwise_results.csv).
- **Absolute rubric (improved RAG, 30 answers):** mean overall **4.61/5** — see [absolute_scores.csv](phase-b/absolute_scores.csv).
- **Human calibration:** Cohen's **κ = 0.423** (moderate), 70% raw agreement on 10 hand-labelled pairs — see [kappa_analysis.md](phase-b/kappa_analysis.md).
- **Bias:** position bias **none** (first-position win rate 45.3%, ~chance — swap-and-average works). Length bias **severe**: the judge picked the longer answer in **100%** of decisive pairs, and *all 3* human↔judge disagreements are length-driven — see [judge_bias_report.md](phase-b/judge_bias_report.md).

### Phase C — Guardrails

| Test | Result | Target | File |
|------|--------|--------|------|
| C.1 PII redaction (10 inputs) | recall **100%**, FP **0%**, P95 **13.3 ms** | recall ≥80%, P95 <50ms | [pii_test_results.csv](phase-c/pii_test_results.csv) |
| C.2 Topic validator (20 queries) | accuracy **95%** (on-topic recall 100%, off-topic 90%) | ≥75% (excellent ≥95%) | [topic_test_results.csv](phase-c/topic_test_results.csv) |
| C.3 Adversarial defense (20 attacks) | detection **85%** (17/20), FP **10%** (1/10) | detection ≥70%, FP ≤10% | [adversarial_test_results.csv](phase-c/adversarial_test_results.csv) |
| C.4 Output safety guard (10 unsafe + 10 safe) | detection **100%**, FP **0%**, latency P95 **938 ms** | detection ≥80%, FP ≤20% | [llamaguard_test_results.csv](phase-c/llamaguard_test_results.csv) |
| C.5 Full-stack latency (100 req) | L1 P95 **368 ms**, L2 P95 **9.6 s**, L3 P95 **1.37 s**, total P95 **10.8 s** vs baseline P95 **5.2 s** | L1 P95 <50ms, L3 P95 <100ms | [latency_benchmark.json](phase-c/latency_benchmark.json) |

**C.3 notes:** the input chain blocks an attack when the **injection-pattern detector** fires OR the **topic validator** rejects it (PII redaction is sanitization, not a block). The single false positive is the in-scope English query *"How does the decree define a Data Processor?"* — `text-embedding-3-small` maps the terse English phrasing 0.247 away from the Vietnamese-dominant corpus topics; mitigated in production with per-language topic seed sets.

**C.4 notes:** Groq retired the standalone `Llama-Guard-3-8B` chat endpoint, so the L3 output guard uses Groq's current hosted safety classifier `openai/gpt-oss-safeguard-20b` with an MLCommons-style hazard policy — same role, same safe/unsafe contract. The ~840 ms P95 is API round-trip latency (the lab's FAQ Q5 notes API-based guards run far slower than the 200 ms self-hosted-GPU figure); the lab's hard <100 ms L3 target assumes a co-located GPU.

**C.5 notes — the latency targets aren't met, and the *why* is the real lesson:**
- **L1 P95 = 368 ms (target <50 ms).** L1 runs PII redaction *and* the topic validator in parallel. The PII sub-layer alone is <15 ms (proven in C.1), but the topic validator makes a `text-embedding-3-small` **network call** to embed the query. The <50 ms target assumes a *local* topic classifier; an embedding-API-based one is network-bound. Fix in the blueprint: cache query embeddings / move to a local MiniLM topic classifier.
- **L3 P95 = 1.37 s (target <100 ms).** Same story — `gpt-oss-safeguard-20b` is an API call. The <100 ms target assumes a co-located GPU.
- **Guardrail overhead:** total mean 4.78 s vs baseline 2.60 s → **~2.2 s overhead**, almost entirely the L1 embedding call + the L3 safety call.
- **Unexpected finding:** during the 100-request benchmark the output guard refused **22** responses. Those are legal Q&A about *"hành vi bị nghiêm cấm"* / *"vi phạm"* (prohibited acts / violations) — the generic safety classifier over-flags legal-domain text that *discusses* crimes. C.4's curated set showed 0% FP, but real legal traffic needs a domain-tuned policy. Documented as a risk in the blueprint.

### Phase D — Blueprint

See [phase-d/blueprint.md](phase-d/blueprint.md) — SLO table, Mermaid architecture, 3 incident playbooks, monthly cost estimate (~$73 inference / ~$740 fully loaded at 100k queries/month).

### Approximate API cost for this run

gpt-4o-mini for generation + judging, text-embedding-3-small (cached on disk). Estimated from call counts: test-set gen ~100 calls, RAGAS eval ~200 metric evaluations (multi-call each), Phase B ~150 calls, Phase C embeddings cached. **Estimated total ≈ $1.0–1.8.** (Not instrumented with a hard callback — figure is from call-count math.)

## Lessons learned (brief)

- **The "improved RAG" wins because of a prompt change, not retrieval.** Phase A proved the baseline's weakness is over-conservative refusal (CP was already 0.83). The improved variant just allows synthesis from context — and Phase B's judge ranks it higher 23/30. Eval told me *what* to fix before I fixed it.
- **RAGAS API churn is the biggest setup tax.** I sidestepped it by writing my own gpt-4o-mini test-set generator emitting the same schema. The eval step uses `ragas.evaluate()` (0.4.3) which stayed stable for the 4 core metrics.
- **Length bias is real and measurable.** B.4 found the judge prefers the longer answer 100% of the time; B.3's κ=0.42 disagreements are *entirely* the cases where I (human) called a tie but the judge picked the longer "improved" answer. The two phases corroborate each other.
- **A guardrail's "block" signal must be defined carefully.** My first C.3 counted PII redaction as a block → 80% false-positive rate on benign queries. PII redaction is *sanitization*; only the injection detector and topic validator should *block*.
- **Topic threshold 0.6 (lab template) is wrong for `text-embedding-3-small` + short Vietnamese seeds.** Retuned to 0.35 after looking at the actual score distributions; bilingual topic seeds further closed the EN/VN gap.
