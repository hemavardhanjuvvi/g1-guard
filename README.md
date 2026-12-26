# G1-Guard

A safety layer for a learned humanoid walking policy. It forecasts falls from the robot's own
sensors, controls its false-alarm rate with conformal calibration (including when the sensors
degrade), and searches simulated futures for a way to stay upright.

![Same push, with and without G1-Guard](results/rescue.gif)

![Results on held-out trials](results/results.png)

The fast rescue network prevents 48% of falls and answers in 0.5 ms. The planner it learned from needs about 100 ms, and
with that delay prevents 24%.

**When the push comes matters.** Those figures are for pushes about 3 s into a walk. The original alarm had learned when to
expect a push, and with one 10 s later only 20% of falls are prevented. An alarm retrained on pushes at any time prevents 46%
there, and between 43% and 48% at every time tested.

**Known weaknesses of the retrained alarm:** at the usual time it prevents 44% of falls where the original prevents 50%, and it
needs healthy sensors. At 4 times the normal sensor noise it sounds in almost every walk. See "An alarm for any time" in
[DESIGN.md](DESIGN.md).

**Best so far: start at once, cancel if it settles.** The robot begins a rescue at the first sign of trouble and takes it back
within half a second unless a second, stricter alarm confirms it. On new walks it prevents 57% of falls with usual pushes (46% with the
switch below) and 50% at 4 times the normal sensor noise (28%). Confirmed false alarms are 1.8% to 4.4% of safe walks in all six
calibrated conditions, very short pushes included. The price: brief unneeded corrections in 32% to 83% of safe walks. High pushes
remain unsolved (14% of falls prevented, 16% false alarms). See "Start at once, cancel if it settles" in [DESIGN.md](DESIGN.md).

**Switching alarms when the sensors get noisy.** The robot measures its own sensor noise, uses the any-time alarm while
the sensors are healthy and alarms trained on noisy sensors otherwise. False alarms stay at 2.8% to 4.9% of safe walks from normal
to 4 times the normal noise. It prevents 42% of falls with healthy sensors (original 26% on the same walks) and 25% at 4 times the
noise, no more than the original (24%), which gives false alarms in 14% there. Very short and high pushes
cause false alarms in 42% to 67% of safe walks; the next versions address that. See "Switching alarms when the sensors get noisy" in [DESIGN.md](DESIGN.md).

**Noise that starts suddenly** used to cause false alarms in 33% of safe walks. A check that notices it within one control step
(0.02 s) brings that to 5.7%, or 9.8% if only the IMU fails. It does not prevent more falls. In that second test, false alarms in the
calibrated conditions were 3.2% to 5.7%, so the 5% target was narrowly missed in three of five. See "Noticing sudden noise in one
step" in [DESIGN.md](DESIGN.md).

**Very short and high pushes.** Two retrained versions wait 0.04 to 0.06 s before they trust the alarm. On new walks with very
short pushes, false alarms fell from 68% to 2.7% (early version) and 0.5% (strict version). With high pushes the strict version gives
8.4% instead of 53%, still not shown to be within 5%. The price is a later warning: with usual pushes they prevent 38% and 32% of
falls, where the switch above prevents 46%. So use them when a false alarm is costly. See "Short and high pushes" in
[DESIGN.md](DESIGN.md).

**The most cautious alarm** holds in those cases too. Trained on noisy sensors and on short, long, high and low pushes, it gives
false alarms in 0.4% to 4.3% of safe walks in every condition tested. But it warns later: with usual pushes it prevents 25% of
falls where the any-time alarm prevents 45%, and with noisy sensors it does no better than the original (16% against 19%). Use it
when a false alarm is costly. See "One alarm for noisy sensors and varied pushes" in [DESIGN.md](DESIGN.md).

Everything here is simulation (Unitree G1, 12 leg joints, MuJoCo). The question, method, results and
limits are in [DESIGN.md](DESIGN.md).

## Run it

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests          # about 1.5 min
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

For the alarm that works at any time (about 2.5 hours; the trained alarm is included):

```
.venv\Scripts\python scripts/10_anytime_data.py         # walks with pushes at any time
.venv\Scripts\python scripts/11a_train_anytime.py       # training and threshold
.venv\Scripts\python scripts/11_anytime_test.py         # the test; will not overwrite the stored results without --out
.venv\Scripts\python scripts/11_anytime_test.py --original800
.venv\Scripts\python scripts/12_anytime_figure.py       # every number in the tables, and the figure
.venv\Scripts\python scripts/dev_probe_alarm.py results/forecaster_anytime.pt 3.744 --rescue    # noise and unusual pushes
```

For the alarm trained on noisy sensors and varied pushes (the trained alarm is included):

```
.venv\Scripts\python scripts/10_anytime_data.py --set robust
.venv\Scripts\python scripts/11a_train_anytime.py --set robust
.venv\Scripts\python scripts/13_robust_test.py --analyse    # reprints the stored test
```

For the alarm that switches with the sensor noise (needs the walks and networks above; the finished alarm is included):

```
.venv\Scripts\python scripts/10_anytime_data.py --set mild
.venv\Scripts\python scripts/14_noise_threshold.py             # designs compared; --gates: where to switch; --freeze: writes the alarm
.venv\Scripts\python scripts/15_switch_test.py --analyse       # reprints the stored test
.venv\Scripts\python scripts/10_anytime_data.py --set sudden
.venv\Scripts\python scripts/14_noise_threshold.py --sudden    # quick checks compared; --freeze-sudden: writes the chosen one
.venv\Scripts\python scripts/16_sudden_test.py --analyse       # reprints the stored test
.venv\Scripts\python scripts/10_anytime_data.py --set pushes
.venv\Scripts\python scripts/17_odd_pushes.py                  # trains and compares; --freeze: writes the early and strict versions
.venv\Scripts\python scripts/18_odd_pushes_test.py --analyse   # reprints the stored test
.venv\Scripts\python scripts/19_cancel_rescue.py               # cancellable rescues compared; --calibrate m3-q5-t25: writes the chosen one
.venv\Scripts\python scripts/20_cancel_test.py --analyse       # reprints the stored test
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
