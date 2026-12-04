# Undervisited Radar — Roblox Breakout Forecaster

`main.py` reads one snapshot JSON from `/input/<id>.in` and writes a
ranked shortlist of at most 10 eligible game ids (visits < 25,000) to
`/output/<id>.out` — the games most likely to pass 100,000 total visits
within the 30 days after the snapshot.

## How it works

1. **Robust trend features** per game from its 14 daily visit counts:
   Theil–Sen slope of log daily visits (overall, recent week, early
   week), shrunk by the number of nonzero days so a 3-day launch ramp
   cannot pose as sustained growth; trimmed recent level; spike ratios;
   residual noise; favorites share; session length.
2. **Ensemble of two scorers** on the same 20 features, combined by
   within-snapshot rank percentile: a regularised logistic regression
   and a small depth-2 gradient-boosted tree ensemble (120 rounds).
   Fitted parameters are in `weights.json` (fitted offline on the 12
   public practice snapshots).
3. **Week-type detection from the platform itself**: the median
   Theil–Sen slope of the ineligible (big) games and the log-slope of
   their total daily visits. Viral weeks get 10 picks, other breakout
   weeks 5. When both platform signals are clearly negative the week
   is a no-breakout week and the answer is the empty list — the only
   way to pass such a test.

Pure Python 3 standard library, deterministic, no network, ~0.1 s
per snapshot (limit: 2 s).

## Run locally

```sh
RADAR_INPUT_DIR=/tmp/in RADAR_OUTPUT_DIR=/tmp/out python3 main.py
```

Without the environment variables it uses `/input` and `/output`,
exactly as the grader mounts them.

## Validation (official checker, 13 public examples)

12/13 pass at bar 0.4 (ex1 scores 1.0; the three no-breakout weeks
score 1.0 with empty lists); only p01 fails (0.15). Mean DCG 0.73.
Leave-one-snapshot-out cross-validation of the same approach gives
mean DCG 0.72 and 11/12 practice passes.
