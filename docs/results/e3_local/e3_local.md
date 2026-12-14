# Local E3 looming ablation

Twenty paired seeds per scenario. Both arms use the rover's default range governor.
Collision uses circle overlap with a 0.12 m rover radius after each tick.
Range and looming interventions count commands actually changed by each override.
Zero transport impairment. The empty arena is the negative control.

| Scenario | Looming | Collisions | Clearance median (IQR), m | Range overrides | Looming overrides |
| --- | --- | --- | --- | --- | --- |
| head_on | off | 0/20 | 0.291 (0.023) | 0 | 0 |
| head_on | on | 0/20 | 0.291 (0.023) | 0 | 0 |
| offset | off | 0/20 | 0.574 (0.121) | 0 | 0 |
| offset | on | 0/20 | 0.574 (0.121) | 0 | 0 |
| empty | off | 0/20 | Unavailable | 0 | 0 |
| empty | on | 0/20 | Unavailable | 0 | 0 |
