# Phase B.3 — Cohen's Kappa Analysis

- Sample size: **n = 10** pairs
- Raw agreement: **70.0%**
- **Cohen's kappa = 0.423**
- Interpretation: Moderate agreement — usable for monitoring, not for hard gates.

## Confusion (rows = human, cols = judge)

|  | A | B | tie |
|---|---|---|---|
| A | 0 | 1 | 0 |
| B | 0 | 5 | 0 |
| tie | 0 | 2 | 2 |

## Root cause analysis (kappa < 0.6)

There are **3** human≠judge disagreements. Of those, the judge sided with the **longer** answer in **3/3**:

  - QID 1: human=**tie**, judge=**B** (len A=193, B=270; judge picked the longer answer)
  - QID 10: human=**A**, judge=**B** (len A=310, B=812; judge picked the longer answer)
  - QID 24: human=**tie**, judge=**B** (len A=169, B=1360; judge picked the longer answer)

This lines up directly with `judge_bias_report.md`: the judge chose the longer answer in 100% of decisive pairs. The disagreements here are not random — they are exactly the cases where the human rated the answers as **equivalent (tie)** or preferred the **shorter, more precise** answer, but the judge defaulted to the longer 'improved' variant. **Primary root cause: length / verbosity bias in the judge.** Position bias is ruled out (first-position win rate 45%, ~chance).

Mitigations to apply:
- Add an explicit anti-verbosity instruction to the judge prompt: *'Do not prefer longer   answers; a concise fully-correct answer beats a longer one with filler.'*
- Normalise answer length before judging (truncate both to the shorter length) for a   controlled re-measure.
- Re-calibrate with a stronger judge (gpt-4o / Claude Sonnet) on ≥30 pairs; only promote the   pairwise pipeline to a release gate once kappa ≥ 0.6.
