# Live E2 comparison with a visual reset guard

The guard requires 2 consecutive eligible observations and a snapshot within 0.25 m of the estimated position.
Corridor seeds 200–219 are the regression set. Dense Maze and Tunnels seeds 220–239 are held out.
All three arms share the outbound path, sensor-noise seed and E2 drift settings. Success means the final true position is within 0.25 m of home.
Rejected and deferred counts count frames. Reset effects classify changes in immediate position error with a 1 mm neutral margin, using true position only for scoring.

| Layout | Mode | Home error, median (IQR), m | Within 0.25 m | Timeouts | Resets (helped / hurt / neutral) | Rejected / deferred frames |
| --- | --- | --- | --- | --- | --- | --- |
| corridor | off | 0.072 (0.005) | 20/20 | 0 | 0 / 0 / 0 | 0 / 0 |
| corridor | current | 0.281 (0.004) | 0/20 | 0 | 1 / 23 / 39 | 0 / 0 |
| corridor | guarded | 0.077 (0.005) | 20/20 | 0 | 3 / 0 / 37 | 119 / 40 |
| dense | off | 0.238 (0.011) | 20/20 | 0 | 0 / 0 / 0 | 0 / 0 |
| dense | current | 0.715 (0.038) | 0/20 | 0 | 42 / 37 / 15 | 0 / 0 |
| dense | guarded | 0.270 (0.019) | 1/20 | 0 | 0 / 25 / 15 | 713 / 40 |
| tunnels | off | 0.339 (0.013) | 0/20 | 0 | 0 / 0 / 0 | 0 / 0 |
| tunnels | current | 5.896 (0.009) | 0/20 | 19 | 82 / 213 / 18 | 0 / 0 |
| tunnels | guarded | 0.339 (0.013) | 0/20 | 0 | 7 / 0 / 13 | 1258 / 34 |

## Matched differences

Negative values indicate a smaller home error with the guard.

| Layout | Baseline | Median paired error (guarded minus baseline), m |
| --- | --- | ---: |
| corridor | off | +0.000 |
| corridor | current | -0.206 |
| dense | off | +0.039 |
| dense | current | -0.455 |
| tunnels | off | +0.000 |
| tunnels | current | -5.556 |

See [trial data](trials.csv) and [accepted reset events](reset_events.csv).
