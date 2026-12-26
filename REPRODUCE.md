# Reproducing every experiment

The trained networks, thresholds and stored test results are included. The commands below rebuild them. What each experiment found
is in [DESIGN.md](DESIGN.md).

## First version: alarm, planner and figures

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
