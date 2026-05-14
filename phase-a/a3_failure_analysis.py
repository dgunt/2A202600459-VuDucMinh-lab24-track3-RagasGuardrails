"""Phase A.3 — Failure cluster analysis.

Identifies the bottom-10 questions by average metric and clusters them into
themes using the judge LLM (gpt-4o-mini). Writes phase-a/failure_analysis.md
with the bottom-10 table, ≥2 named clusters, example questions per cluster,
root cause, and concrete proposed fix.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import JUDGE_MODEL, OPENAI_API_KEY, PHASE_A_DIR  # noqa: E402

METRIC_COLS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


CLUSTER_PROMPT = """Bạn là RAG engineer phân tích một pipeline RAG **retrieval + prompt** (KHÔNG fine-tune).
Stack: OpenAI embedding retrieval (cosine top-k=3) -> gpt-4o-mini generation với system prompt
bảo "nếu context không đủ thì trả lời 'Không tìm thấy thông tin'".

Dưới đây là bottom-N câu hỏi điểm RAGAS thấp. Mỗi mục có: question, evolution_type, ANSWER thực tế
mà RAG trả về, và 4 điểm (F=faithfulness, AR=answer_relevancy, CP=context_precision, CR=context_recall).

QUAN TRỌNG khi đọc điểm:
- CP cao (>0.7) NHƯNG answer là "Không tìm thấy..." => retrieval ĐÚNG, lỗi ở GENERATION/PROMPT.
- CP = 0 => retrieval SAI (lấy nhầm chunk).
- Answer = "Không tìm thấy..." trên câu "Tại sao..." => prompt quá thận trọng, model không chịu suy luận.

Phân tích và:
1. Nhóm thành >= 2 cluster theo PATTERN thất bại THỰC SỰ (suy ra từ answer + điểm, không đoán bừa).
2. Mỗi cluster: tên, pattern, 2-3 example question_ids, root_cause, proposed_fix.
3. proposed_fix phải CỤ THỂ & TECHNICAL cho một RAG retrieval+prompt: ví dụ "đổi system prompt cho phép
   tổng hợp từ context", "tăng top_k 3->5", "thêm hybrid BM25+dense", "thêm reranker", "tăng chunk size",
   "lọc chunk form-template". TUYỆT ĐỐI KHÔNG nói "thêm dữ liệu huấn luyện" / "fine-tune" / "improve prompt"
   chung chung — pipeline này không train.

Trả về JSON DUY NHẤT (không markdown fence) đúng schema:
{{
  "clusters": [
    {{
      "name": "...",
      "pattern": "...",
      "example_ids": [int, int, ...],
      "root_cause": "...",
      "proposed_fix": "..."
    }},
    ...
  ]
}}

Bottom-N failures:
{rows}
"""


def _parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in:\n{text[:300]}")
    return json.loads(match.group(0))


def main(bottom_n: int = 10) -> None:
    if not OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY missing.")

    src = PHASE_A_DIR / "ragas_results.csv"
    if not src.exists():
        raise SystemExit(f"Run phase-a/a2_run_ragas.py first ({src} missing).")

    df = pd.read_csv(src)
    have = [c for c in METRIC_COLS if c in df.columns]
    df["avg_score"] = df[have].mean(axis=1, skipna=True)
    df = df.sort_values("avg_score", ascending=True).reset_index(drop=True)
    bottom = df.head(bottom_n).copy()
    bottom["question_id"] = bottom.index + 1

    # Compose prompt input
    rows = []
    for _, r in bottom.iterrows():
        scores = {m: round(float(r[m]), 3) for m in have if pd.notna(r.get(m))}
        rows.append(
            {
                "question_id": int(r["question_id"]),
                "question": str(r["question"])[:300],
                "evolution_type": str(r.get("evolution_type", "")),
                "answer": str(r.get("answer", ""))[:300],
                "avg": round(float(r["avg_score"]), 3),
                **scores,
            }
        )

    client = OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {
                "role": "user",
                "content": CLUSTER_PROMPT.format(rows=json.dumps(rows, ensure_ascii=False, indent=2)),
            }
        ],
        temperature=0.2,
    )
    try:
        clusters = _parse_json(resp.choices[0].message.content or "")["clusters"]
    except Exception as e:
        print(f"[warn] failed to parse clusters: {e}")
        # Fall back to a single 'mixed' cluster so we still produce an artifact
        clusters = [
            {
                "name": "Mixed failures (auto-fallback)",
                "pattern": "Could not auto-cluster; please re-run.",
                "example_ids": [int(r["question_id"]) for r in rows[:3]],
                "root_cause": "n/a",
                "proposed_fix": "Re-run a3 with a smaller subset to debug.",
            }
        ]

    # Write markdown report
    md = ["# Phase A.3 — Failure Cluster Analysis\n"]
    md.append("## Bottom 10 Questions by Average RAGAS Score\n")
    md.append("| # | Question | Type | F | AR | CP | CR | Avg |")
    md.append("|---|---|---|---|---|---|---|---|")
    for _, r in bottom.iterrows():
        q = str(r["question"]).replace("|", "/")[:120]
        f = r.get("faithfulness")
        ar = r.get("answer_relevancy")
        cp = r.get("context_precision")
        cr = r.get("context_recall")
        avg = r["avg_score"]
        fmt = lambda x: "n/a" if pd.isna(x) else f"{float(x):.2f}"
        md.append(
            f"| {int(r['question_id'])} | {q} | {r.get('evolution_type','')} "
            f"| {fmt(f)} | {fmt(ar)} | {fmt(cp)} | {fmt(cr)} | {avg:.2f} |"
        )
    md.append("")
    md.append("## Clusters Identified\n")
    for i, c in enumerate(clusters, 1):
        md.append(f"### Cluster C{i}: {c.get('name','(unnamed)')}\n")
        md.append(f"**Pattern:** {c.get('pattern','')}\n")
        md.append(f"**Example question IDs:** {c.get('example_ids', [])}\n")
        md.append(f"**Root cause:** {c.get('root_cause','')}\n")
        md.append(f"**Proposed fix:** {c.get('proposed_fix','')}\n")

    (PHASE_A_DIR / "failure_analysis.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )
    print(f"Wrote {PHASE_A_DIR / 'failure_analysis.md'}")


if __name__ == "__main__":
    main()
