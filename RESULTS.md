# Results

Every test was sealed before it ran (SEALS.md), ran once, and is reported as measured, including misses. Simulation only; no model is
called; cost: CPU seconds. Per-test data: record/<test>/RESULT_published.json. "Stability" = share of steps where the action taken from
noisy sensors equals the action the same controller takes from the true state.

## A 3-joint arm in the MuJoCo physics simulator (ROBO5–ROBO7)
Task: reach 100 targets within 4 s with noisy joint encoders and a noisy target camera. Field arm: the standard reaching controller in
its strong form (re-solve inverse kinematics toward the filtered target every step, with the same sag correction).

ROBO7 (final form):
| Noise (rad / m) | Targets reached: layer / field | Camera reads per step: layer / field | Operations per step: layer / field | Command jitter: layer / field |
|---|---|---|---|---|
| 0 | 100 / 100 | 17 % / 100 % | 46 / 83 | 0.5 / 1.6 |
| 0.005 | 100 / 100 | 25 % / 100 % | 54 / 239 | 0.6 / 28.4 |
| 0.01 | 95 / 100 | 53 % / 100 % | 57 / 257 | 0.8 / 33.5 |
| 0.02 | 92 / 100 | 84 % / 100 % | 62 / 293 | 1.1 / 37.5 |

Measured trade: the layer moves with 34–51x less command jitter, 4–5x fewer operations and less camera sensing; under moderate and
heavy noise the field controller, which reads and re-solves every step, reaches 5 and 8 more targets out of 100.
Path to it: ROBO5 (field on raw readings collapses to 34 %, 4 %, 0 % under noise; layer 96–97 %; layer missed targets by gravity sag),
ROBO6 (sag correction from the encoders: misses closed with no and small noise; a sensing law predicted camera reads within 50 %;
heavy noise fed encoder noise into the correction), ROBO7 (the correction gated by the encoders' measured noise: heavy noise recovered).

## A point robot on a plane (ROBO1–ROBO4)
Task: reach 400 targets within 60 steps with noisy position readings. Field arms: a standard imitation-learned policy, raw and with the
same averaging (not reinforcement learning, not a large model).
| Test | Result |
|---|---|
| ROBO1 | integer zones: stability above the learned policy at small and moderate noise (+10.0 and +2.5 points), below it at heavy noise (-3.9); ~20x fewer operations |
| ROBO2 | running estimates + hysteresis: stability +14 to +19 points over the learned policy at every noise level; level with the averaged policy at heavy noise; 5–7 % fewer targets reached |
| ROBO3 | blind planning + a noise map shared from robot A to robot B: stability up to +29 points; reads on < half the steps; arrival dropped to 65–78 % (stopped too early) |
| ROBO4 | read where the noise map says it matters: 99.5–100 % of targets reached, stability 85.5–95.7 % (learned 60.9–80.3 %, averaged 77.5–79.1 %), reads on ~55 % of steps, ~3x fewer operations; robot B with A's map steadier than A (+9.2 points at heavy noise) |

Not compared: model-predictive control and reinforcement-learned controllers. Results are from simulation; no hardware has been run.
