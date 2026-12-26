# G1-Guard

**A safety layer that notices when a walking humanoid is about to fall, and steps in to keep it upright.**

On 400 new simulated walks with a push, it prevented **57% of the falls** and raised a confirmed false alarm in **1.8% of the safe
walks**. It runs around an existing learned walking policy for the Unitree G1, uses only the robot's own sensors, and leaves the
policy unchanged. Everything here is simulation (MuJoCo).

![Same push, with and without G1-Guard](results/rescue.gif)

*The same push without and with G1-Guard, recorded with an earlier version.*

## Results

400 new walks per condition. The success criteria were committed before the test, which was run once.

| Condition | Falls prevented: previous version | **final version** | Confirmed false alarms: **final version** |
|---|---|---|---|
| Normal pushes | 46% | **57%** | 1.8% |
| 2x sensor noise | 38% | **55%** | 4.0% |
| 4x sensor noise | 28% | **50%** | 3.4% |
| 4x noise starting mid-walk | 31% | **49%** | 2.4% |
| Very short pushes (0.02 s) | 49% | **53%** | 3.8% (previous version 63%) |
| High pushes (0.35 m higher), not calibrated | 11% | 14% | 16% |

A fall is prevented if the robot falls without help and stays up with it. A false alarm is a confirmed rescue on a walk that needed no
help. The target was at most 5%.

## How it works

1. **Forecast.** Small recurrent networks read the robot's sensors 50 times a second and score how close it is to a fall.
2. **Control false alarms.** The threshold comes from conformal calibration, a statistical method that bounds the false-alarm rate
   on average over walks like the calibration ones. The robot measures its own sensor noise and changes alarms when the sensors get noisy.
3. **Rescue.** A network adjusts the walking command, step timing and leg joints. It learned from a planner that searches simulated
   futures, and answers in 0.5 ms where the planner needs about 100 ms.
4. **Start early, cancel if it settles.** The rescue starts at the first sign of trouble. Unless a stricter alarm confirms it, it is
   taken back within half a second.

## Limits

- Simulation only: one robot, one walking policy, flat ground, pushes to the trunk. The arms are rigid.
- High pushes are unsolved: few of those falls are prevented, and false alarms exceed the target.
- Starting early has a price. Between 32% and 83% of safe walks get a brief correction they did not need. These caused 13 falls in about 1,400
  safe walks, against 6 with the previous version, and may cost more on a real robot.

[DESIGN.md](DESIGN.md) has the related work, the method, every experiment including the goals that were missed, and next steps.

## Run it

Python on Windows; the trained networks are included.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests                       # about 1.5 min
.venv\Scripts\python scripts/20_cancel_test.py --analyse   # prints the results above from the stored test
```

[REPRODUCE.md](REPRODUCE.md) lists the commands for every experiment.

## Layout

| File | Role |
|---|---|
| `g1guard/policy.py` | Unitree's walking policy in NumPy, with its memory as an explicit value |
| `g1guard/sim.py` | Robot, sensor noise, pushes, payload, friction |
| `g1guard/data.py` | Parallel labelled trials |
| `g1guard/forecaster.py` | Learned forecaster and three classical baselines |
| `g1guard/calibration.py` | Conformal threshold and metrics |
| `g1guard/sensor_health.py` | Noise monitor, adaptive threshold, switching and two-stage alarms |
| `g1guard/rescue.py` | Policy-in-the-loop predictive sampling, protective crouch |
| `g1guard/fast_rescue.py` | Network that replaces the planner, and its training |
| `g1guard/supervisor.py` | Closed loop: alarm, start, confirm or cancel the rescue, hand back |
| `scripts/` | Experiments, numbered in the order they were run |
| `results/` | Trained networks, thresholds and stored test results |

Robot model and pretrained policy: [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
at commit `276801e`, BSD-3-Clause, licence in `assets/g1/LICENSE`.

## Licence

MIT, see [LICENSE](LICENSE). The files in `assets/g1` are Unitree's and keep their own BSD-3-Clause licence.
