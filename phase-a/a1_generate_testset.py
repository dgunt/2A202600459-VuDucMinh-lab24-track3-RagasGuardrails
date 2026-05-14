"""Phase A.1 — Synthetic test set generation.

Generates 50 questions from the Day 18 corpus (Nghị định 13/2023) with
distribution 50/25/25 (simple / reasoning / multi_context). We don't use
RAGAS' TestsetGenerator directly because its API has churned across 0.1.x and
0.2.x — a direct gpt-4o-mini approach is more reliable and gives us the same
4 columns: question, ground_truth, contexts, evolution_type.

Output: phase-a/testset_v1.csv
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import GENERATION_MODEL, OPENAI_API_KEY, PHASE_A_DIR  # noqa: E402
from rag_pipeline import chunk_corpus  # noqa: E402


SIMPLE_PROMPT = """Bạn được cho một đoạn trích từ Nghị định về bảo vệ dữ liệu cá nhân.
Hãy đặt MỘT câu hỏi đơn giản (single-hop) có thể trả lời chỉ bằng đoạn trích này.

Đoạn trích:
\"\"\"{chunk}\"\"\"

Trả về JSON CHỈ với 2 trường:
{{"question": "...", "ground_truth": "..."}}

Yêu cầu:
- Câu hỏi rõ ràng, có thể trả lời bằng 1-3 câu.
- ground_truth là câu trả lời ngắn gọn, chính xác, có thể trích từ đoạn trích.
- TRẢ VỀ JSON DUY NHẤT, không có markdown."""


REASONING_PROMPT = """Bạn được cho một đoạn trích từ Nghị định về bảo vệ dữ liệu cá nhân.
Hãy đặt MỘT câu hỏi cần SUY LUẬN nhiều bước từ đoạn trích này — ví dụ: so sánh, phân tích hệ quả,
tổng hợp khái niệm, giải thích lý do.

Đoạn trích:
\"\"\"{chunk}\"\"\"

Trả về JSON CHỈ với 2 trường:
{{"question": "...", "ground_truth": "..."}}

Yêu cầu:
- Câu hỏi không thể trả lời bằng cách lặp lại 1 câu từ đoạn trích.
- ground_truth là câu trả lời tổng hợp 2-4 câu, không bịa thêm dữ kiện ngoài đoạn trích.
- TRẢ VỀ JSON DUY NHẤT, không có markdown."""


MULTI_CONTEXT_PROMPT = """Bạn được cho HAI đoạn trích từ Nghị định về bảo vệ dữ liệu cá nhân.
Hãy đặt MỘT câu hỏi mà MUỐN trả lời cần KẾT HỢP thông tin từ CẢ HAI đoạn trích.

Đoạn trích A:
\"\"\"{chunk_a}\"\"\"

Đoạn trích B:
\"\"\"{chunk_b}\"\"\"

Trả về JSON CHỈ với 2 trường:
{{"question": "...", "ground_truth": "..."}}

Yêu cầu:
- Câu hỏi PHẢI cần cả hai đoạn để trả lời đầy đủ — không thể chỉ dùng 1 đoạn.
- ground_truth là câu trả lời 2-4 câu kết hợp ý từ cả hai đoạn.
- TRẢ VỀ JSON DUY NHẤT, không có markdown."""


def _parse_json(text: str) -> dict | None:
    text = text.strip()
    # Strip optional ```json ... ``` fences
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract first { ... } block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return None


def gen_one(client: OpenAI, prompt: str) -> dict | None:
    resp = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=400,
    )
    return _parse_json(resp.choices[0].message.content or "")


def main(n_total: int = 50, seed: int = 7) -> None:
    random.seed(seed)
    if not OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY missing — set in .env")

    PHASE_A_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=OPENAI_API_KEY)
    chunks = chunk_corpus()
    print(f"Loaded {len(chunks)} chunks from corpus.")
    # Filter very short chunks (no signal for question generation)
    eligible = [c for c in chunks if len(c.text) >= 250]
    print(f"{len(eligible)} eligible chunks (≥250 chars).")

    n_simple = n_total // 2
    n_reasoning = n_total // 4
    n_multi = n_total - n_simple - n_reasoning

    rows: list[dict] = []
    seen_questions: set[str] = set()

    def add(q: str, gt: str, contexts: list[str], evo: str) -> bool:
        if not q or not gt:
            return False
        qn = q.strip().lower()
        if qn in seen_questions:
            return False
        seen_questions.add(qn)
        rows.append(
            {
                "question": q.strip(),
                "ground_truth": gt.strip(),
                "contexts": json.dumps(contexts, ensure_ascii=False),
                "evolution_type": evo,
            }
        )
        return True

    # Simple
    print(f"\n[simple] generating {n_simple} questions...")
    pool = random.sample(eligible, k=min(n_simple * 2, len(eligible)))
    i = 0
    while sum(1 for r in rows if r["evolution_type"] == "simple") < n_simple and i < len(pool):
        chunk = pool[i]
        i += 1
        try:
            out = gen_one(client, SIMPLE_PROMPT.format(chunk=chunk.text))
        except Exception as e:
            print(f"  [warn] {e}")
            continue
        if out and add(out.get("question", ""), out.get("ground_truth", ""), [chunk.text], "simple"):
            print(f"  [simple {sum(1 for r in rows if r['evolution_type']=='simple')}/{n_simple}] {out['question'][:80]}")

    # Reasoning
    print(f"\n[reasoning] generating {n_reasoning} questions...")
    pool = random.sample(eligible, k=min(n_reasoning * 2, len(eligible)))
    i = 0
    while sum(1 for r in rows if r["evolution_type"] == "reasoning") < n_reasoning and i < len(pool):
        chunk = pool[i]
        i += 1
        try:
            out = gen_one(client, REASONING_PROMPT.format(chunk=chunk.text))
        except Exception as e:
            print(f"  [warn] {e}")
            continue
        if out and add(out.get("question", ""), out.get("ground_truth", ""), [chunk.text], "reasoning"):
            cnt = sum(1 for r in rows if r['evolution_type']=='reasoning')
            print(f"  [reasoning {cnt}/{n_reasoning}] {out['question'][:80]}")

    # Multi-context: pick two different chunks far apart in id to maximise
    # likelihood they discuss different articles.
    print(f"\n[multi_context] generating {n_multi} questions...")
    attempts = 0
    while sum(1 for r in rows if r["evolution_type"] == "multi_context") < n_multi and attempts < n_multi * 6:
        attempts += 1
        a, b = random.sample(eligible, 2)
        if abs(a.id - b.id) < 5:
            # Keep them at least 5 chunks apart so they're plausibly different topics
            continue
        try:
            out = gen_one(client, MULTI_CONTEXT_PROMPT.format(chunk_a=a.text, chunk_b=b.text))
        except Exception as e:
            print(f"  [warn] {e}")
            continue
        if out and add(out.get("question", ""), out.get("ground_truth", ""), [a.text, b.text], "multi_context"):
            cnt = sum(1 for r in rows if r['evolution_type']=='multi_context')
            print(f"  [multi {cnt}/{n_multi}] {out['question'][:80]}")

    df = pd.DataFrame(rows)
    out_path = PHASE_A_DIR / "testset_v1.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved {len(df)} rows to {out_path}")
    print("\nDistribution:")
    print(df["evolution_type"].value_counts())


if __name__ == "__main__":
    main()
