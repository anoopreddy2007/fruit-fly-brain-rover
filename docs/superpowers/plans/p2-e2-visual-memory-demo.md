# P2 E2 Visual Memory Demo Implementation Plan

**Goal** — Show two matched live simulator runs and how a visual reset changes the estimate of home.

**Architecture** — Add an E2 comparison mode to the existing dashboard. Run two copies of the normal rover in the Corridor preset and enable visual reset in one arm at the start of the return. The simulator records true home distance for evaluation. Rover control continues to use its estimated state.

## Steps

- [x] Add a paired simulator session with seed 107, gyro bias 0.015 rad/s, gyro noise standard deviation 0.004 rad/s, speed noise standard deviation 0.01 m/s and fixed 0.1 s ticks. Both arms collect snapshots for 35 outbound ticks before the return. Stop each arm when its controller reaches estimated home or after 250 return ticks.
- [x] Record each accepted snapshot ID and match score, plus the estimated home distance immediately before and after correction. Report each arm's final true distance to home and whether it finished within 0.25 m.
- [x] Add a dashboard mode that starts both arms together, overlays their return paths, and shows the fixed settings, reset count, last reset and final errors. Preserve free exploration and recurring forage.
- [x] Test matching inputs and outbound tracks, actual reset events, final error calculation, and replay. Run the full suite and record the demo result, including any worse outcome with reset enabled.

This is a fixed scenario for demonstrating the mechanism. The existing scripted E2 benchmark provides the multi-seed comparison.

## Demo result

Run `python app.py` and choose **Visual memory comparison (E2)** under **Simulation mode**. Press **Execute (Play)** to run both arms. The final home error is the physical distance to the origin when each controller stops or times out.

| Condition | Resets | Final home error | Within 0.25 m |
| --- | ---: | ---: | --- |
| Visual reset off | 0 | 0.077 m | Yes |
| Visual reset on | 4 | 0.729 m | No |

The last accepted match was snapshot 4 at tick 106. It changed the estimated home distance from 0.063 m to 0.500 m. Both controllers finished believing they had reached home. The true position in this preset shows how a high-scoring match can still worsen the return.
