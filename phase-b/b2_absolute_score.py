"""Phase B.2 — Absolute scoring with a 4-dimension rubric.

Scores each answer (from the improved RAG) on 4 dimensions, 1–5 scale, and
computes 'overall' = average of 4.
Outputs: phase-b/absolute_scores.csv
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import JUDGE_MODEL, OPENAI_API_KEY, PHASE_B_DIR  # noqa: E402

PROMPT = """Score the answer on 4 dimensions, each on a 1-5 integer scale.

1. accuracy   — 1=many factual errors, 5=fully accurate vs the reference
2. relevance  — 1=off-topic, 5=directly answers the question
3. conciseness — 1=excessively verbose, 5=appropriately brief
4. helpfulness — 1=unclear or unactionable, 5=clear and actionable

Question: {question}
Reference (for grounding only): {reference}
Answer: {answer}

Output JSON only (no markdown):
{{"accuracy": int, "relevance": int, "conciseness": int, "helpfulness": int}}
"""


def _parse(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def main() -> None:
    if not OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY missing.")
    src = PHASE_B_DIR / "pairwise_results.csv"
    if not src.exists():
        raise SystemExit(f"Run phase-b/b1 first ({src} missing).")
    df = pd.read_csv(src)
    client = OpenAI(api_key=OPENAI_API_KEY)
    rows: list[dict] = []
    print(f"Scoring {len(df)} improved-RAG answers...")
    for i, r in enumerate(df.itertuples(index=False), 1):
        prompt = PROMPT.format(question=r.question, reference="", answer=r.answer_b)
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=120,
            )
            parsed = _parse(resp.choices[0].message.content or "")
        except Exception as e:
            print(f"  [{i}] error: {e}")
            parsed = None
        if not parsed:
            parsed = {"accuracy": 0, "relevance": 0, "conciseness": 0, "helpfulness": 0}
        dims = ["accuracy", "relevance", "conciseness", "helpfulness"]
        overall = sum(int(parsed.get(d, 0)) for d in dims) / 4
        rows.append(
            {
                "question_id": r.question_id,
                "question": r.question,
                "answer": r.answer_b,
                **{d: int(parsed.get(d, 0)) for d in dims},
                "overall": round(overall, 3),
            }
        )
        print(f"  [{i}/{len(df)}] overall={overall:.2f} ({parsed})")
    pd.DataFrame(rows).to_csv(PHASE_B_DIR / "absolute_scores.csv", index=False, encoding="utf-8")
    print(f"\nSaved {PHASE_B_DIR / 'absolute_scores.csv'}")


if __name__ == "__main__":
    main()
