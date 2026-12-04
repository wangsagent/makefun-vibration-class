# Vibration Trend Classification and Onset Estimation

`main.py` (Python 3.13, standard library only) reads one JSON line per
`.in` file from `MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"label", "onset_time"}` to the matching `.out` in `MAKEFUN_OUTPUT_DIR`.

## Approach (all in log10 amplitude)

1. **Inactive floor:** the low floor readings form a cluster separated by a
   clear log-gap below the upper quartile (guarded: the low cluster's
   median must be <= -0.85 dex and >= 0.6 dex below the active level, so a
   genuinely low pre-step level is never mistaken for floor). A handful of
   low readings are treated as glitches, not floor, and still count for
   rules A/B.
2. **De-glitch:** isolated outliers whose neighbours on both sides agree
   with each other but not with the reading are dropped from fitting only.
3. **Change detection on robust time-binned medians** (<=60 bins): a spike
   is a brief elevation that recovers to within 0.15 dex of the pre-spike
   baseline; otherwise the best two-level split gives a step, or a
   sustained rise if the level is still climbing at the end (post-onset
   segment comparison + flat-vs-linear fit). A return to an earlier high
   regime is rejected as no change. A change counts only if it shifts the
   level by >= 0.07 dex (steps observed >= 0.09 dex; no-change drift
   <= 0.05 dex).
4. **Onset:** first sustained departure from the pre-change level near the
   fitted change point (step/spike), or the average of a value-space
   flat+linear grid fit and a threshold crossing (rise).
5. **Rules A/B/C:** fewer than 15 active readings, active span < 14 days,
   or an unconfirmed tail departure (2-5 elevated readings, < 7 days from
   the departure midpoint) give `insufficient_data`; confirmed changes need
   >= 6 pre-onset readings spanning >= 10 days and >= 7 post-onset
   readings spanning >= 14 days. An unconfirmed tail departure falls back
   to checking for an earlier confirmed change in the truncated series.

Local grade: 8/8 public examples pass (label + onset within the 4-day
bracketing tolerance). Largest-case runtime ~0.2 s for 30,000 points.
