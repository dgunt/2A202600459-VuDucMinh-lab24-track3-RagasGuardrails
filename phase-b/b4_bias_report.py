"""Phase B.4 — Bias observations report.

Quantifies position bias and length bias in the pairwise judge, plus a
sanity chart (matplotlib). Writes:
  - phase-b/judge_bias_report.md
  - phase-b/length_bias.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PHASE_B_DIR  # noqa: E402


def main() -> None:
    src = PHASE_B_DIR / "pairwise_results.csv"
    if not src.exists():
        raise SystemExit(f"Run phase-b/b1 first ({src} missing).")
    df = pd.read_csv(src)

    n = len(df)

    # --- Position bias ---
    # In run1 the FIRST listed answer is 'A' = baseline. Count how often 'A' wins.
    # In run2 we swap, so improved is first. We use the RAW run2_winner (not the
    # flipped one) to check first-position preference.
    run1_first_win = (df["run1_winner"] == "A").sum()
    run2_first_win = (df["run2_winner_raw"] == "A").sum()
    total_first_wins = run1_first_win + run2_first_win
    total_decisive = ((df["run1_winner"] != "tie").sum() + (df["run2_winner_raw"] != "tie").sum())
    first_win_rate = (total_first_wins / max(total_decisive, 1)) if total_decisive else 0.0

    # Disagreement rate between the two runs after normalization
    disagreement = (df["run1_winner"] != df["run2_winner_normalized"]).mean()

    # --- Length bias ---
    df = df.copy()
    df["len_a"] = df["answer_a"].fillna("").str.len()
    df["len_b"] = df["answer_b"].fillna("").str.len()
    df["len_diff_b_minus_a"] = df["len_b"] - df["len_a"]
    df["longer_side"] = df["len_diff_b_minus_a"].apply(lambda x: "B" if x > 0 else ("A" if x < 0 else "tie"))

    # Did the judge prefer the longer answer?
    decisive = df[df["winner_after_swap"].isin(["A", "B"])].copy()
    longer_wins = (decisive["winner_after_swap"] == decisive["longer_side"]).sum()
    n_decisive = len(decisive)
    longer_win_rate = longer_wins / max(n_decisive, 1)

    # 2x larger length cohort
    much_longer = decisive[decisive[["len_a", "len_b"]].max(axis=1) > 2 * decisive[["len_a", "len_b"]].min(axis=1).clip(lower=1)]
    much_longer_wins = (much_longer["winner_after_swap"] == much_longer["longer_side"]).sum()
    n_much_longer = len(much_longer)
    much_longer_win_rate = much_longer_wins / max(n_much_longer, 1)

    # --- Chart ---
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 4))
        # x = length diff (B - A), y = 1 if B wins, 0 if A wins, 0.5 if tie
        y_map = {"A": 0, "B": 1, "tie": 0.5}
        ys = df["winner_after_swap"].map(y_map)
        plt.scatter(df["len_diff_b_minus_a"], ys, alpha=0.6)
        plt.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        plt.xlabel("len(B) - len(A)  (improved minus baseline)")
        plt.ylabel("Winner (0=A, 1=B, 0.5=tie)")
        plt.title("Length difference vs judge winner")
        plt.tight_layout()
        plt.savefig(PHASE_B_DIR / "length_bias.png", dpi=120)
        plt.close()
        chart_note = "See `length_bias.png` for the scatter."
    except Exception as e:
        chart_note = f"(matplotlib unavailable: {e})"

    # --- Markdown report ---
    md = [
        "# Phase B.4 — Judge Bias Observations",
        "",
        f"Sample: **n = {n}** pairs from `pairwise_results.csv`.",
        "",
        "## Bias 1 — Position bias",
        "",
        f"- Total decisive (non-tie) judgments across both runs: **{total_decisive}**",
        f"- Times the FIRST-listed answer won: **{total_first_wins}**",
        f"- First-position win rate: **{first_win_rate:.1%}** (expected ~50%)",
        f"- Run-to-run disagreement after normalization: **{disagreement:.1%}**",
        "",
        f"_Interpretation:_ a first-position win rate above ~55% suggests the judge is biased "
        f"toward whichever answer is listed first. Disagreement > 20% across swap also points to "
        f"low-confidence judgments influenced by ordering.",
        "",
        "## Bias 2 — Length bias",
        "",
        f"- Decisive pairs (no tie): **{n_decisive}**",
        f"- Longer answer chosen: **{longer_wins}/{n_decisive}** = **{longer_win_rate:.1%}**",
        f"- When one answer is **>2x longer**: **{much_longer_wins}/{n_much_longer}** = **{much_longer_win_rate:.1%}**",
        "",
        f"_Interpretation:_ if longer answers win >60% (and especially much-longer >70%), "
        f"the judge is rewarding verbosity. This biases pairwise comparisons toward whichever "
        f"variant produces longer prose, independent of factual quality.",
        "",
        chart_note,
        "",
        "## Mitigation strategy",
        "",
        "- **Position bias**: keep the swap-and-average pattern in `b1_pairwise_judge.py`.",
        "  Treat run1≠run2 cases as 'tie' to avoid noise.",
        "- **Length bias**: add a normalize step before judging — truncate both answers to the",
        "  shorter one's length, or include an explicit instruction in the judge prompt:",
        "  *'Do not prefer longer answers; prefer the more accurate and direct one.'*",
        "- **Calibrate** with a stronger judge model (gpt-4o or Claude Sonnet) on a 20-sample",
        "  hold-out and re-measure these two biases. Stop scaling the pairwise pipeline if",
        "  kappa < 0.6 after mitigation.",
    ]
    (PHASE_B_DIR / "judge_bias_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {PHASE_B_DIR / 'judge_bias_report.md'}")


if __name__ == "__main__":
    main()
