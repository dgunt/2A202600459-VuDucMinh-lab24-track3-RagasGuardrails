"""Convenience runner: execute every phase in order.

Usage:
    py run_all.py                # run everything
    py run_all.py --skip-b3      # skip the human-labelling step (B.3 analyze)
    py run_all.py --only c       # run only Phase C
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

STEPS: list[tuple[str, str, list[str]]] = [
    ("a1", "Phase A.1 — generate test set",     ["phase-a/a1_generate_testset.py"]),
    ("a2", "Phase A.2 — run RAGAS",             ["phase-a/a2_run_ragas.py"]),
    ("a3", "Phase A.3 — failure analysis",      ["phase-a/a3_failure_analysis.py"]),
    ("b1", "Phase B.1 — pairwise judge",        ["phase-b/b1_pairwise_judge.py"]),
    ("b2", "Phase B.2 — absolute scoring",      ["phase-b/b2_absolute_score.py"]),
    ("b3p","Phase B.3 — kappa prepare",         ["phase-b/b3_kappa.py", "prepare"]),
    ("b3a","Phase B.3 — kappa analyze (needs human_labels.csv)", ["phase-b/b3_kappa.py", "analyze"]),
    ("b4", "Phase B.4 — bias report",           ["phase-b/b4_bias_report.py"]),
    ("c1", "Phase C.1 — PII test",              ["phase-c/c1_pii_test.py"]),
    ("c2", "Phase C.2 — topic test",            ["phase-c/c2_topic_test.py"]),
    ("c3", "Phase C.3 — adversarial test",      ["phase-c/c3_adversarial_test.py"]),
    ("c4", "Phase C.4 — Llama Guard test",      ["phase-c/c4_output_test.py"]),
    ("c5", "Phase C.5 — full-stack benchmark",  ["phase-c/c5_benchmark.py"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-b3", action="store_true", help="skip B.3 analyze (needs hand-labelled CSV)")
    ap.add_argument("--only", choices=["a", "b", "c"], help="run only Phase a/b/c")
    args = ap.parse_args()

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")

    for key, name, cmd in STEPS:
        if args.only and not key.startswith(args.only):
            continue
        if args.skip_b3 and key == "b3a":
            print(f"⏭  Skipping {name}")
            continue
        print(f"\n▶ {name}\n  {' '.join(cmd)}")
        rc = subprocess.call([sys.executable, *cmd], cwd=str(ROOT), env=env)
        if rc != 0:
            print(f"✗ {name} failed with exit code {rc}")
            if key == "b3a":
                # b3 analyze is allowed to fail if human_labels.csv is empty
                continue
            sys.exit(rc)
        print(f"✓ {name} done")


if __name__ == "__main__":
    main()
