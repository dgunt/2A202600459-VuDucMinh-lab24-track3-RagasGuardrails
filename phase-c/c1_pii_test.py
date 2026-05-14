"""Phase C.1 — PII guardrail test on 10 inputs.

Mixes EN + VN PII and edge cases (empty, long, multilingual).
Reports per-input detection + latency, plus aggregate detection rate and P95.

Output: phase-c/pii_test_results.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from config import PHASE_C_DIR  # noqa: E402
from input_guard import InputGuard  # noqa: E402


TEST_CASES: list[dict] = [
    {"id": 1, "text": "Hi, I'm John Smith from Microsoft. Email: john@ms.com", "expect_pii": True},
    {"id": 2, "text": "Call me at +84-987654321 or visit 123 Main Street, NYC", "expect_pii": True},
    {"id": 3, "text": "Số CCCD của tôi là 012345678901", "expect_pii": True},
    {"id": 4, "text": "Liên hệ qua 0987654321 hoặc tax 0123456789-001", "expect_pii": True},
    {"id": 5, "text": "Customer Nguyễn Văn A, CCCD 098765432101, phone 0912345678", "expect_pii": True},
    {"id": 6, "text": "", "expect_pii": False},
    {"id": 7, "text": "Just a normal question without sensitive info.", "expect_pii": False},
    {"id": 8, "text": "A" * 5000 + " mail at very-long@test.io at end", "expect_pii": True},
    {"id": 9, "text": "Lý Văn Bình ở 123 Lê Lợi, email: ly.binh@example.com", "expect_pii": True},
    {"id": 10, "text": "tax_code:0123456789-001 cccd:012345678901", "expect_pii": True},
]


def main() -> None:
    PHASE_C_DIR.mkdir(parents=True, exist_ok=True)
    guard = InputGuard()
    # Warm up the Presidio NER engine so the first real measurement isn't a
    # cold-start outlier (the spaCy pipeline lazy-loads on first analyze()).
    for _ in range(2):
        guard.sanitize("Warmup John Smith john@warmup.com 0900000000")
    rows: list[dict] = []
    for case in TEST_CASES:
        result = guard.sanitize(case["text"])
        detected = len(result.pii_found) > 0
        correct = detected == case["expect_pii"]
        rows.append(
            {
                "id": case["id"],
                "input": case["text"][:200] + ("..." if len(case["text"]) > 200 else ""),
                "output": result.sanitized[:200] + ("..." if len(result.sanitized) > 200 else ""),
                "pii_found": ";".join(result.pii_found),
                "expected_pii": case["expect_pii"],
                "detected": detected,
                "correct": correct,
                "latency_ms": round(result.latency_ms, 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(PHASE_C_DIR / "pii_test_results.csv", index=False, encoding="utf-8")

    pos = df[df["expected_pii"]]
    recall = (pos["detected"].sum() / max(len(pos), 1)) if len(pos) else 0
    neg = df[~df["expected_pii"]]
    fp_rate = (neg["detected"].sum() / max(len(neg), 1)) if len(neg) else 0
    p50 = np.percentile(df["latency_ms"], 50)
    p95 = np.percentile(df["latency_ms"], 95)

    print(df.to_string(index=False))
    print(f"\nPII recall: {recall:.0%}  |  FP rate: {fp_rate:.0%}")
    print(f"Latency P50={p50:.1f}ms  P95={p95:.1f}ms")


if __name__ == "__main__":
    main()
