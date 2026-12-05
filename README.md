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
2. **Four extra features (v2) for young games and for the distance
   still to go**: the log mean over a game's nonzero days (an
   undiluted launch level — the 3-day mean divides a 1-day-old game's
   level by 3 with pre-release zeros), the log of its last nonzero
   day, the log gap between the daily visits it still needs to reach
   100,000 in 30 days and that nonzero mean, and the log of its first
   nonzero day. These lift 1-day-old breakouts that v1 ranked 19th–
   39th into the top 4 (p05, p09).
3. **Ensemble of two scorers** on the same 24 features, combined by
   within-snapshot rank percentile: a regularised logistic regression
   and a small depth-2 gradient-boosted tree ensemble (80 rounds,
   learning rate 0.08). Fitted parameters are in `weights.json`
   (fitted offline on the 12 public practice snapshots).
4. **Week-type detection from the platform itself (v3: list length
   follows the week type)**: the median Theil–Sen slope of the
   ineligible (big) games and the log-slope of their total daily
   visits. The score divides by the larger of the pick count and the
   breakout count, so picks past a week's breakout count dilute every
   correct pick: viral weeks (median slope >= 0.02, 11–18 breakouts)
   get 10 picks; quiet weeks (median slope below 0 — the platform
   drifting down — only 2–4 breakouts) get 3 picks; normal weeks
   (flat platform, 4–8 breakouts) get 5 picks. When both platform
   signals are clearly negative the week is a no-breakout week and the
   answer is the empty list — the only way to pass such a test.

Pure Python 3 standard library, deterministic, no network, ~0.05–
0.14 s per snapshot (limit: 2 s).

## Run locally

```sh
RADAR_INPUT_DIR=/tmp/in RADAR_OUTPUT_DIR=/tmp/out python3 main.py
```

Without the environment variables it uses `/input` and `/output`,
exactly as the grader mounts them.

## Validation (official checker, 13 public examples)

12/13 pass at bar 0.4; mean DCG 0.795 (v2: 0.772, v1: 0.731). Per case: ex1
1.000; p01 0.235 (fails); p02 0.765; p03 0.765; p04 0.699; p05 0.699;
p06 0.673; p07 0.711; p08 0.863; p09 0.922; p10–p12 1.000 (empty
lists). The v3 gain over v2 comes only from the list length: quiet
weeks 4 → 3 picks and normal weeks 4 → 5 picks (viral stays 10) —
the ranking, features and weights are unchanged from v2, so the
leave-one-snapshot-out cross-validation of the ranker still gives
mean DCG 0.72 and 11/12 practice passes. Two runs of every case
produce byte-identical output.

p01 still fails: its second breakout is a 3-day-old game whose daily
counts fall (1195, 954, 810) and which only just crossed 100,000
(108,644), while a near-identical young game reached only 57,803 —
no signal in the snapshot separates them, and the rules note some
breakouts are flat at the snapshot and surge only afterwards. The v2
features move it from rank 10 to rank 8, not into the top 3. The
gate thresholds were tested at ±0.002–0.003 and left unchanged: every
shift was a no-op on the practice set, and moving either threshold
toward its nearest case only trades one thin margin for another.
