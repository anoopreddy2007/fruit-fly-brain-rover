# Live E2 visual reset across matched seeds

Seeds 200–219 share the Corridor arena and the first 35 ticks in each pair.
Both arms use 0.015 rad/s gyro bias, 0.004 rad/s gyro noise and 0.01 m/s speed noise.
One arm enables reset on the return. Each arm stops at estimated home or after 250 return ticks.
Success means the physical stopping or timeout position is within 0.25 m of home.

| Condition | Median final home error (IQR), m | Within 0.25 m | Timed out | Accepted resets |
| --- | --- | --- | --- | --- |
| Reset off | 0.072 (0.005) | 20/20 | 0 | 0 |
| Reset on | 0.281 (0.004) | 0/20 | 0 | 63 |

Paired final error (on minus off), median (IQR): +0.206 m (0.002 m).
Reset on improved final error in 0 pairs, worsened it in 20 pairs and stayed within 1 mm in 0 pairs.

## Individual reset effects

Each event compares estimated position with true position immediately before and after correction,
at the same observation and before the rover moves. Improvements and regressions must exceed 1 mm.

Of 63 accepted resets, **1 helped**, **23 hurt**, and **39 were neutral**.
Median immediate position error change (after minus before): +0.000 m.
23/23 harmful resets had a similarity score of at least 0.99.
The largest immediate increase was 0.442 m at seed 212, tick 106, on a match to snapshot 4.

Snapshot IDs are local to each run.

| Snapshot ID | Helped | Hurt | Neutral |
| --- | ---: | ---: | ---: |
| 1 | 1 | 0 | 19 |
| 3 | 0 | 0 | 20 |
| 4 | 0 | 23 | 0 |

The two assessments answer different questions. A locally helpful reset can still change the later route.
The experiment covers one arena, one drift setting and varied sensor-noise seeds.

See [trial data](trials.csv) and [individual reset data](reset_events.csv).
