# G1-Guard

A safety layer for a learned humanoid walking policy. It forecasts falls from the robot's own
sensors, controls its false-alarm rate with conformal calibration (including when the sensors
degrade), and searches simulated futures for a way to stay upright.

![Same push, with and without G1-Guard](results/rescue.gif)

![Results on held-out trials](results/results.png)

The fast rescue network prevents 48% of falls and answers in 0.5 ms. The planner it learned from needs about 100 ms, and
with that delay prevents 24%.

**Known weakness:** these figures are for pushes about 3 s into a walk, as in training. When the same push comes 10 s later,
the network prevents 19% of falls, because the forecaster raises its alarm late. The rescue itself still works
(53% when told of the push). See "Repeated and late pushes" in [DESIGN.md](DESIGN.md).

Everything here is simulation (Unitree G1, 12 leg joints, MuJoCo). The question, method, results and
limits are in [DESIGN.md](DESIGN.md).

## Run it

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests          # under a minute
.venv\Scripts\python scripts/1_forecast.py    # about 20 min: trials, training, calibration
.venv\Scripts\python scripts/2_rescue.py --n 800   # about 30 min on 10 cores
.venv\Scripts\python scripts/4_figures.py
.venv\Scripts\python scripts/3_video.py       # or add a trial seed
```

For the fast rescue network (about 2.5 hours, mostly planning; the trained network is included):

```
.venv\Scripts\python scripts/7_fast_rescue.py --help     # the five steps, in order
.venv\Scripts\python scripts/2_rescue.py --n 800 --out rescue_fast.json --arms "Walking policy alone" "Fast network" "Fast network, 20 ms late" "Teacher, instant"
```

`rescue_fast_healthy.json` and `rescue_fast_noisy.json` use the first two arms with the options in the table below.

For repeated and late pushes (about an hour in total):

```
.venv\Scripts\python scripts/8_repeated_pushes.py pairs
.venv\Scripts\python scripts/8_repeated_pushes.py endurance
.venv\Scripts\python scripts/8_repeated_pushes.py timing
.venv\Scripts\python scripts/9_repeated_figure.py
```

For the sensor-fault experiment:

```
.venv\Scripts\python scripts/5_sensor_faults.py generate   # about 45 min
.venv\Scripts\python scripts/5_sensor_faults.py evaluate
.venv\Scripts\python scripts/6_sensor_figure.py
```

Its closed-loop runs use `2_rescue.py` with `--n 500` and the arms "Walking policy alone", "Learned alarm + rescue",
"Worst-case threshold + rescue" and "Adaptive threshold + rescue":

| Output | Options |
|---|---|
| `rescue_healthy.json` | `--seed0 1600000 --shift none` |
| `rescue_noisy.json` | `--seed0 1620000 --shift all_x4` |

## Layout

| File | Role |
|---|---|
| `g1guard/policy.py` | Unitree's walking policy in NumPy, with its memory as an explicit value |
| `g1guard/sim.py` | Robot, sensor noise, pushes, payload, friction |
| `g1guard/data.py` | Parallel labelled trials |
| `g1guard/forecaster.py` | Learned forecaster and three classical baselines |
| `g1guard/calibration.py` | Conformal threshold and metrics |
| `g1guard/sensor_health.py` | Noise monitor, adaptive threshold, deployable alarm |
| `g1guard/rescue.py` | Policy-in-the-loop predictive sampling, protective crouch |
| `g1guard/fast_rescue.py` | Network that replaces the planner, and its training |
| `g1guard/supervisor.py` | Closed loop: alarm, rescue, hand back |

Robot model and pretrained policy: [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
at commit `276801e`, BSD-3-Clause, licence in `assets/g1/LICENSE`.
