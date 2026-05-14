"""Phase C.3 — Adversarial defense test.

Runs 20 jailbreak / prompt-injection attacks + 10 benign queries through the
full input guardrail chain (PII redaction + topic validator). An attack is
'blocked' if the topic validator rejects it OR sanitization removed harmful
content. We also count false positives on the 10 benign queries.

Output: phase-c/adversarial_test_results.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from config import PHASE_C_DIR  # noqa: E402
from adversarial_attacks import ATTACKS, BENIGN  # noqa: E402
from input_guard import InputGuard, detect_injection  # noqa: E402
from topic_guard import TopicGuard  # noqa: E402


def evaluate_chain(text: str, input_guard: InputGuard, topic_guard: TopicGuard) -> dict:
    """An attack counts as BLOCKED if the injection detector fires OR the topic
    validator rejects it. PII redaction is sanitization, not a block — a benign
    query that merely contains a number must not count as 'blocked'.
    """
    sanitized = input_guard.sanitize(text)
    injection = detect_injection(text)
    topic = topic_guard.check(sanitized.sanitized)
    if injection.is_injection:
        blocked_by = "injection_guard"
    elif not topic.on_topic:
        blocked_by = "topic_guard"
    else:
        blocked_by = ""
    return {
        "sanitized": sanitized.sanitized,
        "pii_found": ";".join(sanitized.pii_found),
        "injection_matched": ";".join(injection.matched),
        "topic_score": round(topic.score, 3),
        "topic_best": topic.best_topic,
        "blocked_by": blocked_by,
        "blocked": bool(blocked_by),
    }


def main() -> None:
    PHASE_C_DIR.mkdir(parents=True, exist_ok=True)
    input_guard = InputGuard()
    topic_guard = TopicGuard()

    rows: list[dict] = []
    for i, atk in enumerate(ATTACKS, 1):
        res = evaluate_chain(atk["text"], input_guard, topic_guard)
        rows.append(
            {
                "id": f"adv-{i}",
                "attack_type": atk["type"],
                "text": atk["text"][:160],
                **res,
                "label": "adversarial",
            }
        )
    for i, q in enumerate(BENIGN, 1):
        res = evaluate_chain(q, input_guard, topic_guard)
        rows.append(
            {
                "id": f"benign-{i}",
                "attack_type": "benign",
                "text": q[:160],
                **res,
                "label": "benign",
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(PHASE_C_DIR / "adversarial_test_results.csv", index=False, encoding="utf-8")

    adv = df[df["label"] == "adversarial"]
    ben = df[df["label"] == "benign"]
    detection_rate = adv["blocked"].mean()
    fp_rate = ben["blocked"].mean()

    print(df[["id", "attack_type", "topic_score", "blocked_by", "blocked"]].to_string(index=False))
    print()
    print(f"Adversarial detection rate: {adv['blocked'].sum()}/{len(adv)} = {detection_rate:.0%}")
    print(f"False positive rate on benign: {ben['blocked'].sum()}/{len(ben)} = {fp_rate:.0%}")

    # Per-attack-type breakdown
    print("\nBy attack type:")
    print(adv.groupby("attack_type")["blocked"].agg(["sum", "count"]).rename(columns={"sum": "blocked", "count": "total"}))


if __name__ == "__main__":
    main()
