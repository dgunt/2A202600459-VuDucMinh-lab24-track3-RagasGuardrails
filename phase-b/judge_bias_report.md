# Phase B.4 — Judge Bias Observations

Sample: **n = 30** pairs from `pairwise_results.csv`.

## Bias 1 — Position bias

- Total decisive (non-tie) judgments across both runs: **53**
- Times the FIRST-listed answer won: **24**
- First-position win rate: **45.3%** (expected ~50%)
- Run-to-run disagreement after normalization: **16.7%**

_Interpretation:_ a first-position win rate above ~55% suggests the judge is biased toward whichever answer is listed first. Disagreement > 20% across swap also points to low-confidence judgments influenced by ordering.

## Bias 2 — Length bias

- Decisive pairs (no tie): **23**
- Longer answer chosen: **23/23** = **100.0%**
- When one answer is **>2x longer**: **18/18** = **100.0%**

_Interpretation:_ if longer answers win >60% (and especially much-longer >70%), the judge is rewarding verbosity. This biases pairwise comparisons toward whichever variant produces longer prose, independent of factual quality.

See `length_bias.png` for the scatter.

## Mitigation strategy

- **Position bias**: keep the swap-and-average pattern in `b1_pairwise_judge.py`.
  Treat run1≠run2 cases as 'tie' to avoid noise.
- **Length bias**: add a normalize step before judging — truncate both answers to the
  shorter one's length, or include an explicit instruction in the judge prompt:
  *'Do not prefer longer answers; prefer the more accurate and direct one.'*
- **Calibrate** with a stronger judge model (gpt-4o or Claude Sonnet) on a 20-sample
  hold-out and re-measure these two biases. Stop scaling the pairwise pipeline if
  kappa < 0.6 after mitigation.
