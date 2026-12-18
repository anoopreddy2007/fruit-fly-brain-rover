# Local E3 controlled looming approach

Twenty paired seeds per scenario. Both arms use the rover's default range governor.
Collision uses circle overlap with a 0.12 m rover radius after each tick.
Range and looming interventions count commands actually changed by each override.
Zero transport impairment. The empty arena is the negative control.

The controller requests 0.7 m/s straight ahead on each 0.1 s tick.
Trials end at the first governor override, physical contact or 40 ticks.
The simulated eye, range readings and governor are unchanged between arms.
These trials measure the approach through the first intervention.

| Scenario | Looming | Collisions | Clearance median (IQR), m | Range overrides | Looming overrides |
| --- | --- | --- | --- | --- | --- |
| head_on | off | 0/20 | 0.199 (0.028) | 20 | 0 |
| head_on | on | 0/20 | 0.309 (0.431) | 9 | 11 |
| empty | off | 0/20 | Unavailable | 0 | 0 |
| empty | on | 0/20 | Unavailable | 0 | 0 |

Median paired clearance difference (on minus off) was +0.105 m (IQR 0.437 m).
The collision counts cover the controlled approach only. They do not measure what happens after the first turn.
