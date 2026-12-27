# Live E2 comparison with a two-landmark check

Dense Maze uses fresh seeds 240–259. Rich Obstacle Field and Staggered Lane are held-out layouts and use seeds 260–279. Each group shares the live E2 drift settings and outbound path.
The two-landmark mode adds a reverse outbound-edge check to the current guard.
Both landmarks must pass the current distance and two-frame checks within two seconds. Return-learned edges are excluded from confirmation.
A harmful reset increases immediate position error by more than 1 mm. True position is used only for scoring.

| Layout | Mode | Median home error (IQR), m | Within 0.25 m | Timeouts | Resets (helped / hurt / neutral) | Route-deferred frames |
| --- | --- | --- | --- | --- | --- | --- |
| dense | off | 0.237 (0.010) | 20/20 | 0 | 0 / 0 / 0 | 0 |
| dense | guarded | 0.276 (0.018) | 0/20 | 0 | 0 / 24 / 16 | 0 |
| dense | two_landmark | 0.237 (0.010) | 20/20 | 0 | 0 / 0 / 0 | 160 |
| rich | off | 0.193 (0.006) | 20/20 | 0 | 0 / 0 / 0 | 0 |
| rich | guarded | 0.193 (0.008) | 20/20 | 0 | 4 / 0 / 16 | 0 |
| rich | two_landmark | 0.193 (0.006) | 20/20 | 0 | 0 / 0 / 0 | 100 |
| staggered | off | 4.832 (0.320) | 0/20 | 20 | 0 / 0 / 0 | 0 |
| staggered | guarded | 4.835 (0.319) | 0/20 | 20 | 1 / 3 / 36 | 0 |
| staggered | two_landmark | 4.832 (0.320) | 0/20 | 20 | 0 / 0 / 0 | 109 |

## Matched differences

Negative values indicate a smaller final home error with the two-landmark check.

| Layout | Baseline | Median paired error change, m |
| --- | --- | ---: |
| dense | off | +0.000 |
| dense | guarded | -0.040 |
| rich | off | +0.000 |
| rich | guarded | +0.000 |
| staggered | off | +0.000 |
| staggered | guarded | +0.000 |

The two-landmark arm accepted zero resets in dense, rich, staggered.

See [trial metrics](trials.csv) and [accepted reset events](reset_events.csv).
