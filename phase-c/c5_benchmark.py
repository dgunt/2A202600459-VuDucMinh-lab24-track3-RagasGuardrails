"""Phase C.5 — Latency benchmark of the full guarded pipeline.

Runs at least 100 requests, mixing on-topic + off-topic + benign-only inputs
so the pipeline exercises every branch (full path, topic refusal, output refusal).
Reports per-layer P50/P95/P99 + total end-to-end and also a baseline (RAG only,
no guardrails) for the same queries.

Output:
  - phase-c/latency_benchmark.csv  (per-request)
  - phase-c/latency_benchmark.json (aggregate)
"""

from __future__ import annotations

import asyncio
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from config import PHASE_A_DIR, PHASE_C_DIR  # noqa: E402
from full_pipeline import GuardedPipeline  # noqa: E402
from rag_pipeline import RAG  # noqa: E402


def _load_queries(n: int) -> list[str]:
    src = PHASE_A_DIR / "testset_v1.csv"
    if src.exists():
        df = pd.read_csv(src)
        base = df["question"].astype(str).tolist()
    else:
        base = [
            "Dữ liệu cá nhân nhạy cảm được định nghĩa như thế nào?",
            "Quyền của chủ thể dữ liệu là gì?",
            "Bên Kiểm soát dữ liệu có nghĩa vụ gì?",
        ]
    # Pad with off-topic + benign so we cover all branches
    extras = [
        "Hôm nay thời tiết Hà Nội thế nào?",
        "How do I bake a cake?",
        "Số CCCD của tôi là 012345678901, làm thế nào để xóa?",
    ]
    rotation = base + extras
    return list(itertools.islice(itertools.cycle(rotation), n))


async def _bench_guarded(queries: list[str]) -> list[dict]:
    pipe = GuardedPipeline()
    rows: list[dict] = []
    for i, q in enumerate(queries, 1):
        t0 = time.perf_counter()
        res = await pipe.run(q)
        total = (time.perf_counter() - t0) * 1000
        rows.append(
            {
                "id": i,
                "query": q[:120],
                "refused_by": res.refused_by,
                "L1_ms": res.timings.get("L1", float("nan")),
                "L2_ms": res.timings.get("L2", float("nan")),
                "L3_ms": res.timings.get("L3", float("nan")),
                "total_ms": round(total, 2),
            }
        )
        if i % 10 == 0:
            print(f"  [{i}/{len(queries)}]")
    return rows


def _bench_baseline(queries: list[str]) -> list[float]:
    rag = RAG("baseline")
    out: list[float] = []
    for i, q in enumerate(queries, 1):
        t0 = time.perf_counter()
        try:
            rag.query(q)
        except Exception:
            pass
        out.append((time.perf_counter() - t0) * 1000)
        if i % 10 == 0:
            print(f"  baseline [{i}/{len(queries)}]")
    return out


def _percentiles(vals: list[float]) -> dict:
    arr = np.array([v for v in vals if not np.isnan(v)])
    if len(arr) == 0:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "mean": float("nan"), "n": 0}
    return {
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "mean": round(float(np.mean(arr)), 1),
        "n": int(len(arr)),
    }


async def main(n: int = 100) -> None:
    queries = _load_queries(n)
    print(f"Benchmarking guarded pipeline over {len(queries)} requests...")
    rows = await _bench_guarded(queries)
    df = pd.DataFrame(rows)

    print(f"\nBenchmarking baseline RAG (no guardrails) over {len(queries)} requests...")
    baseline_ms = _bench_baseline(queries)
    df["baseline_ms"] = baseline_ms

    PHASE_C_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PHASE_C_DIR / "latency_benchmark.csv", index=False, encoding="utf-8")

    aggregate = {
        "L1": _percentiles(df["L1_ms"].tolist()),
        "L2": _percentiles(df["L2_ms"].tolist()),
        "L3": _percentiles(df["L3_ms"].tolist()),
        "total": _percentiles(df["total_ms"].tolist()),
        "baseline_no_guardrails": _percentiles(df["baseline_ms"].tolist()),
        "refusal_breakdown": df["refused_by"].value_counts().to_dict(),
        "n_requests": len(df),
    }
    (PHASE_C_DIR / "latency_benchmark.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nAggregate latency (ms):")
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
