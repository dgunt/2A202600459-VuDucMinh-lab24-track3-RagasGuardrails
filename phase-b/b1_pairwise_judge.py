"""Phase B.1 — Pairwise judge with position-bias mitigation.

For each test-set question, generate two answers (baseline vs improved RAG),
then ask gpt-4o-mini to pick a winner — twice, swapping (A,B) order between
runs. The "real" winner is what both orderings agree on; disagreement = tie.

Outputs: phase-b/pairwise_results.csv
  columns: question, answer_a, answer_b, run1_winner, run2_winner, winner_after_swap
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import JUDGE_MODEL, OPENAI_API_KEY, PHASE_A_DIR, PHASE_B_DIR  # noqa: E402
from rag_pipeline import RAG  # noqa: E402

JUDGE_PROMPT = """You are an impartial evaluator. Compare two answers to the same question.

Question: {question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Rate based on:
- Factual accuracy (compared against the reference if helpful)
- Relevance to the question
- Conciseness and clarity

Reference (for grounding only — do not echo): {reference}

Output JSON only (no markdown fences):
{{"winner": "A" | "B" | "tie", "reason": "..."}}
"""


def _parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"winner": "tie", "reason": "parse error"}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"winner": "tie", "reason": "parse error"}


def judge(client: OpenAI, q: str, a: str, b: str, ref: str) -> dict:
    prompt = JUDGE_PROMPT.format(question=q, answer_a=a, answer_b=b, reference=ref)
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=200,
    )
    return _parse_json(resp.choices[0].message.content or "")


def pairwise_with_swap(client: OpenAI, q: str, ans_baseline: str, ans_improved: str, ref: str) -> dict:
    """Treat ans_baseline as candidate 'baseline', ans_improved as 'improved'.

    Run 1: A=baseline, B=improved
    Run 2: A=improved, B=baseline → flip winner letter so semantics match
    """
    r1 = judge(client, q, ans_baseline, ans_improved, ref)
    r2 = judge(client, q, ans_improved, ans_baseline, ref)

    # Flip r2 so 'A' always refers to baseline
    flip = {"A": "B", "B": "A", "tie": "tie"}
    r2_norm = flip.get(r2.get("winner", "tie"), "tie")

    if r1.get("winner") == r2_norm:
        winner_after_swap = r1["winner"]
    else:
        winner_after_swap = "tie"

    return {
        "run1_winner": r1.get("winner", "tie"),
        "run1_reason": r1.get("reason", ""),
        "run2_winner_raw": r2.get("winner", "tie"),
        "run2_winner_normalized": r2_norm,
        "run2_reason": r2.get("reason", ""),
        "winner_after_swap": winner_after_swap,  # 'A' = baseline, 'B' = improved, or 'tie'
    }


def main(n: int = 30) -> None:
    if not OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY missing.")
    PHASE_B_DIR.mkdir(parents=True, exist_ok=True)

    src = PHASE_A_DIR / "testset_v1.csv"
    if not src.exists():
        raise SystemExit(f"Run phase-a/a1_generate_testset.py first ({src} missing).")

    df = pd.read_csv(src).head(n).reset_index(drop=True)
    print(f"Generating two RAG variants over {len(df)} questions...")
    rag_a = RAG("baseline")
    rag_b = RAG("improved")

    answers_a: list[str] = []
    answers_b: list[str] = []
    for i, row in enumerate(df.itertuples(index=False), 1):
        try:
            ans_a, _ = rag_a.query(row.question)
        except Exception as e:
            print(f"  [{i}] baseline error: {e}")
            ans_a = ""
        try:
            ans_b, _ = rag_b.query(row.question)
        except Exception as e:
            print(f"  [{i}] improved error: {e}")
            ans_b = ""
        answers_a.append(ans_a)
        answers_b.append(ans_b)
        print(f"  [{i}/{len(df)}] {row.question[:60]}")

    client = OpenAI(api_key=OPENAI_API_KEY)
    print("\nRunning pairwise judge with swap-and-average...")
    out_rows: list[dict] = []
    for i, row in enumerate(df.itertuples(index=False), 1):
        verdict = pairwise_with_swap(client, row.question, answers_a[i - 1], answers_b[i - 1], row.ground_truth)
        out_rows.append(
            {
                "question_id": i,
                "question": row.question,
                "evolution_type": row.evolution_type,
                "answer_a": answers_a[i - 1],
                "answer_b": answers_b[i - 1],
                **verdict,
            }
        )
        print(
            f"  [{i}/{len(df)}] run1={verdict['run1_winner']} run2_norm={verdict['run2_winner_normalized']} "
            f"final={verdict['winner_after_swap']}"
        )
        time.sleep(0.1)  # be polite to rate limits

    out = pd.DataFrame(out_rows)
    out.to_csv(PHASE_B_DIR / "pairwise_results.csv", index=False, encoding="utf-8")
    print(f"\nSaved {PHASE_B_DIR / 'pairwise_results.csv'}")
    print("\nFinal winner distribution:")
    print(out["winner_after_swap"].value_counts())


if __name__ == "__main__":
    main()
