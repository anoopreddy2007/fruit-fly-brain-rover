# Local E3 post-turn follow-up

Seeds 100–119 repeat the original controlled head-on approaches in both conditions.
After the first governor override, the same rover runs its normal exploration controller
for up to 50 ticks (5 s) with the range governor active.

- Collision means body overlap at a tick boundary. A contact ends the trial.
- Post-turn clearance includes the handoff pose and all sampled poses that follow.
- Stuck means a complete 20-tick window with under 0.15 m of net movement.
- Passed means the rover moved beyond the obstacle's far edge plus the rover radius along the approach axis.

| Reflex | First stop (loom / range / none) | Collided | Stuck | Passed | Minimum clearance (IQR), m | Post-turn clearance (IQR), m | Post-turn range / loom overrides |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Off | 0 / 20 / 0 | 0/20 | 0/20 | 0/20 | 0.101 (0.018) | 0.101 (0.018) | 0 / 0 |
| On | 11 / 9 / 0 | 0/20 | 0/20 | 7/20 | 0.169 (0.203) | 0.169 (0.203) | 0 / 0 |

Paired post-turn clearance difference (on minus off), median (IQR): +0.062 (0.223) m across 20 pairs.
These findings apply to the local head-on geometry and five-second follow-up. The experiment does not simulate link latency or packet loss.
