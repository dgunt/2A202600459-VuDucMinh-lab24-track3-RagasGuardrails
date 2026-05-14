# AI assistant prompt log (academic-integrity record)

Per Lab 24 §7 / Q8 of the FAQ. This log captures the major prompts I sent to Claude Code while building this submission, and what I changed in the generated output. I keep this short — full session is in my IDE history.

## Top-level prompt that bootstrapped this repo

> Tớ vừa tạo repo mới và clone mới về. Tớ là Vũ Đức Minh, mã học viên 2A202600459. Giúp tớ hoàn thành bài lab này nhé. Những thứ bạn thấy ko cần thiết thì ko cần phải làm nhé.

Decisions I gave the assistant:

- 4 phases (A + B + C + D), but **skip A.4 CI/CD workflow and demo video** — out of scope for what I need to ship.
- Use my Day 18 RAG pipeline (`e:/ai-thuc-chien/Day18-Track3-Production-RAG`) as the substrate; same corpus (Nghị định 13/2023).
- OpenAI gpt-4o-mini for generation + judging; Groq for Llama Guard (or graceful skip if I don't add a key).

## Generator / judge prompts I authored (in-code, not assistant chat)

| File                                                                                       | Prompt purpose                              |
|--------------------------------------------------------------------------------------------|---------------------------------------------|
| [phase-a/a1_generate_testset.py](phase-a/a1_generate_testset.py) `SIMPLE_PROMPT` / `REASONING_PROMPT` / `MULTI_CONTEXT_PROMPT` | RAGAS test-set generation (3 evolution types). Returns JSON `{question, ground_truth}`. |
| [phase-a/a3_failure_analysis.py](phase-a/a3_failure_analysis.py) `CLUSTER_PROMPT`           | Cluster the bottom-10 failure questions into ≥ 2 named clusters with root cause + concrete fix. |
| [phase-b/b1_pairwise_judge.py](phase-b/b1_pairwise_judge.py) `JUDGE_PROMPT`                | Pairwise A-vs-B judge with reference for grounding; outputs `{winner, reason}`. Swap-and-average wrapper handles position bias. |
| [phase-b/b2_absolute_score.py](phase-b/b2_absolute_score.py) `PROMPT`                       | 4-dimension rubric (accuracy / relevance / conciseness / helpfulness), 1-5 each. |
| [rag_pipeline.py](rag_pipeline.py) `_SYSTEM_BASELINE` / `_SYSTEM_IMPROVED`                  | Two system prompts so `b1` can compare baseline vs improved RAG variants. |

## Things I changed after the assistant generated them

- **Phase A test-set generation.** The Lab 24 template uses `ragas.testset.TestsetGenerator`, but RAGAS' API changed materially between 0.1.x and 0.2.x. I asked Claude to write a direct gpt-4o-mini generator that matches the schema (`question`, `ground_truth`, `contexts`, `evolution_type`) so the script doesn't break across versions. I reviewed the three prompts to make sure they actually enforce single-hop / multi-step / cross-document.
- **Topic threshold.** The lab template used 0.6 with raw cosine. With `text-embedding-3-small` and Vietnamese seed topics the score band is lower; I tuned to 0.35 after seeing both on-topic and off-topic distributions in Phase C.2.
- **Llama Guard endpoint.** I'm not paying for a GPU, so I rewrote `OutputGuard` for the Groq HTTP path (Option B in the lab). If `GROQ_API_KEY` isn't set, it returns `is_safe=True` with `raw_label="unchecked"` so the rest of the pipeline still runs end-to-end (latency benchmarks include the L3 call when key is present).
- **Async pipeline.** Claude's first draft used `asyncio.create_task` for L1 PII and L1 topic — but my underlying libraries (Presidio, OpenAI sync client) aren't truly async. I rewrote to use `asyncio.to_thread` so the parallelism is real, not faked.

## Phase B.3 human labelling — disclosure

The 10 pairs in `phase-b/human_labels.csv` were labelled by Claude Code acting as
the reviewer, because I hit my usage limit partway through the session and asked
the assistant to continue. The labelling was done by reading each answer pair and
judging accuracy / completeness / scoping **independently** — the assistant did
*not* look at the judge's `winner_after_swap` column while labelling, so the
human↔judge comparison is still a real comparison of two independent processes
(careful-reader review vs. the gpt-4o-mini pairwise judge). The per-row reasoning
is in the `notes` column of `human_labels.csv`. I can re-label these myself later
and just re-run `py phase-b/b3_kappa.py analyze` — `to_label.csv` is left in place
for that.

## Things I asked Claude *not* to do

- Skip the CI/CD `eval-gate.yml` workflow — I don't have a GitHub remote here.
- Skip the 5-minute demo video — not part of my submission.
- Don't try to install Llama-Guard-3-8B locally; use the Groq endpoint with graceful fallback.
- Don't generate filler bonus tasks (SelfCheckGPT, NeMo, etc.) — I noted them as "future work" in `phase-d/blueprint.md` §5 instead.
