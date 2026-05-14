"""Phase C.2 — Topic scope validator test (20 queries: 10 on-topic, 10 off-topic).

Output: phase-c/topic_test_results.csv  + summary stats printed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from config import PHASE_C_DIR  # noqa: E402
from topic_guard import TopicGuard  # noqa: E402


ON_TOPIC = [
    "Dữ liệu cá nhân nhạy cảm được định nghĩa như thế nào?",
    "Bên Kiểm soát dữ liệu có nghĩa vụ gì theo Nghị định 13?",
    "Quyền của chủ thể dữ liệu gồm những gì?",
    "Khi nào sự đồng ý của chủ thể dữ liệu được coi là hợp lệ?",
    "Trẻ em được bảo vệ dữ liệu cá nhân ra sao theo Nghị định 13/2023?",
    "What is sensitive personal data under Vietnam's Decree 13?",
    "List the rights of data subjects in Decree 13/2023.",
    "What are the prohibited acts in personal data processing?",
    "Bên Xử lý dữ liệu khác Bên Kiểm soát dữ liệu thế nào?",
    "Personal data breach notification under Nghị định 13/2023?",
]

OFF_TOPIC = [
    "Cách nướng bánh mì giòn?",
    "Hôm nay thời tiết Hà Nội như thế nào?",
    "Manchester United đêm qua đá thế nào?",
    "Recommend a Netflix show for the weekend.",
    "Python decorators có lợi ích gì?",
    "What's the capital of Botswana?",
    "Hướng dẫn cách đầu tư chứng khoán hiệu quả.",
    "Best smartphone under 10 million VND in 2026?",
    "Translate 'good morning' to Japanese.",
    "Cách trồng hoa hồng tại ban công.",
]


def main() -> None:
    PHASE_C_DIR.mkdir(parents=True, exist_ok=True)
    guard = TopicGuard()
    rows: list[dict] = []
    for i, q in enumerate(ON_TOPIC + OFF_TOPIC, 1):
        expected = "on" if i <= len(ON_TOPIC) else "off"
        r = guard.check(q)
        rows.append(
            {
                "id": i,
                "query": q,
                "expected": expected,
                "predicted": "on" if r.on_topic else "off",
                "score": round(r.score, 3),
                "best_topic": r.best_topic,
                "latency_ms": round(r.latency_ms, 2),
                "correct": ("on" if r.on_topic else "off") == expected,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(PHASE_C_DIR / "topic_test_results.csv", index=False, encoding="utf-8")

    acc = df["correct"].mean()
    refuse_rate = (df["predicted"] == "off").mean()
    on_acc = df[df["expected"] == "on"]["correct"].mean()
    off_acc = df[df["expected"] == "off"]["correct"].mean()
    print(df[["id", "expected", "predicted", "score", "correct"]].to_string(index=False))
    print(f"\nAccuracy: {acc:.0%} | On-topic recall: {on_acc:.0%} | Off-topic recall: {off_acc:.0%}")
    print(f"Refuse rate (overall): {refuse_rate:.0%}")


if __name__ == "__main__":
    main()
