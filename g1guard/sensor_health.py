"""Estimate sensor noise online, and move the alarm threshold with it.

The robot never sees ground truth, but its signals over-determine its motion: the gravity direction must
rotate as the gyro says, and joint angles must integrate joint speeds. What does not add up is noise.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .calibration import START, conformal_threshold
from .sim import CTRL_DT

WINDOW = 25  # 0.5 s; the median ignores disturbances shorter than half of this
CHANNELS = ("gravity", "gyro", "joint angle", "joint speed")


def _residuals(a, b, c):
    """Mean inconsistency per channel from three consecutive observations (oldest first), [..., 4]."""
    w = [x[..., 0:3] / 0.25 for x in (a, b, c)]
    v = [x[..., 21:33] / 0.05 for x in (a, b, c)]
    g0, g1 = b[..., 3:6], c[..., 3:6]
    grav = g1 - g0 + CTRL_DT * np.cross((w[1] + w[2]) / 2, (g0 + g1) / 2)   # body-frame gravity: g' = -w x g
    gyro = w[0] - 2 * w[1] + w[2]
    angle = c[..., 9:21] - b[..., 9:21] - CTRL_DT * (v[1] + v[2]) / 2
    speed = v[0] - 2 * v[1] + v[2]
    return np.stack([np.abs(r).mean(-1) for r in (grav[..., :2], gyro, angle, speed)], -1)


def noise_level(obs):
    """Log noise level per channel and step, using only the past. obs [N,T,47] -> [N,T,4]; NaN until known.

    Two half-second medians in a row. A push shakes the sensors too; one median alone mistakes that for
    noise and raises the threshold exactly when a warning is needed.
    """
    obs = np.asarray(obs, float)
    z = np.full(obs.shape[:2] + (4,), np.nan, np.float32)
    r = _residuals(obs[:, :-2], obs[:, 1:-1], obs[:, 2:])
    z[:, WINDOW + 1:] = np.log(np.median(_windows(r), -1) + 1e-9)
    return smooth(z)


def _windows(x):
    return np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=1)


def smooth(z):
    out, first = np.full_like(z, np.nan), 2 * WINDOW
    out[:, first:] = np.median(_windows(z[:, WINDOW + 1:]), -1)
    return out


class NoiseMonitor:
    """Streaming version of :func:`noise_level`."""

    def __init__(self):
        self.obs, self.res, self.levels = deque(maxlen=3), deque(maxlen=WINDOW), deque(maxlen=WINDOW)

    def __call__(self, obs):
        self.obs.append(np.array(obs, float))
        if len(self.obs) == 3:
            self.res.append(_residuals(*self.obs))
        if len(self.res) == WINDOW:
            self.levels.append(np.log(np.median(self.res, 0) + 1e-9))
        return np.median(self.levels, 0) if len(self.levels) == WINDOW else np.full(4, np.nan)


class ThresholdShift:
    """How far to move the alarm threshold at a given noise level, read off trials with similar noise.

    Any function would keep the false-alarm guarantee, because calibration happens afterwards. A good one
    makes one calibrated threshold fit every noise level, which is what keeps warnings early.
    """

    def __init__(self, anchors, shifts, limit, width=0.2):
        self.anchors, self.shifts = np.asarray(anchors, float), np.asarray(shifts, float)
        self.limit, self.width = np.asarray(limit, float), width   # limit: noisiest level in calibration

    def __call__(self, z):
        z = np.where(np.isnan(z), self.anchors[0], z)
        d2 = (z ** 2).sum(-1, keepdims=True) - 2 * z @ self.anchors.T + (self.anchors ** 2).sum(1)
        w = np.exp(-(d2 - d2.min(-1, keepdims=True)) / (2 * self.width ** 2))
        return w @ self.shifts / w.sum(-1)

    def adjust(self, scores, z):
        """Scores to compare with one constant threshold. Works on a batch or a single step."""
        return np.asarray(scores) - self(z)

    def in_range(self, z):
        """False where the guarantee does not apply: noise above anything calibrated, or not known yet."""
        return (np.asarray(z) <= self.limit).all(-1)


def fit_shift(peaks, levels, limit, alpha=0.05, n_anchors=60, bandwidth=0.3):
    """Local (1-alpha) quantile of peak score as a function of noise level.

    ``peaks`` [n] and ``levels`` [n,4] (one noise level per trial) come from safe trials with constant noise.
    """
    anchors = [np.median(levels, 0)]                     # farthest-point cover of the levels seen
    d2 = ((levels - anchors[0]) ** 2).sum(1)
    while len(anchors) < n_anchors:
        anchors.append(levels[d2.argmax()])
        d2 = np.minimum(d2, ((levels - anchors[-1]) ** 2).sum(1))
    order = np.argsort(peaks)
    shifts = []
    for a in anchors:
        w = np.cumsum(np.exp(-((levels - a) ** 2).sum(1) / (2 * bandwidth ** 2))[order])
        shifts.append(peaks[order][np.searchsorted(w, (1 - alpha) * w[-1])])
    return ThresholdShift(anchors, shifts, limit)


def worst_case_threshold(peaks_by_condition, alpha):
    """Conformal threshold valid for *each* calibrated condition, not only on average over them.

    The largest of the per-condition thresholds is at least the right one for whichever condition holds.
    """
    return max(conformal_threshold(p, alpha) for p in peaks_by_condition)


class AdaptiveAlarm:
    """The deployable alarm: forecaster, noise monitor, shifted threshold. Call once per control step.

    ``trusted`` turns False when the false-alarm guarantee does not hold; the alarm itself keeps running.
    """

    def __init__(self, forecaster, shift: ThresholdShift, threshold: float):
        self.forecaster, self.shift, self.threshold = forecaster, shift, threshold
        self.monitor, self.trusted, self.last = NoiseMonitor(), False, None

    def __call__(self, k, obs):
        obs = np.array(obs, np.float32)
        bad = ~np.isfinite(obs)
        if bad.any():                    # dropout: hold the last good reading, or NaN would stick in the GRU
            obs[bad] = 0.0 if self.last is None else self.last[bad]
        self.last = obs
        z = self.monitor(obs)
        self.trusted = bool(self.shift.in_range(z)) and not bad.any()
        return bool(self.shift.adjust(self.forecaster(obs), z) > self.threshold)


class SwitchAlarm:
    """Two alarms and a noise monitor. While every channel measures below ``gate``, the quick alarm decides; otherwise, and
    until the noise is known, the average of the alarms trained on noisy sensors, with a threshold that follows the noise.

    The monitor needs about half a second to notice new noise, long enough for a false alarm. ``sudden`` (optional) limits the
    contradiction between the sensors in the current step alone, per channel; above it the quick alarm is ignored at once.

    Each alarm has its own offset, so that one threshold suits both. Build one per walk; call once per control step.
    """

    def __init__(self, quick, steady, shift: ThresholdShift, gate, quick_offset, steady_offset, threshold, sudden=None):
        self.sudden = np.full(4, np.inf) if sudden is None else np.asarray(sudden, float)
        self.quick, self.steady, self.shift, self.gate = quick, steady, shift, np.asarray(gate, float)
        self.quick_offset, self.steady_offset, self.threshold = quick_offset, steady_offset, threshold
        self.monitor, self.healthy, self.last = NoiseMonitor(), False, None

    def score(self, obs):
        obs = np.array(obs, np.float32)
        bad = ~np.isfinite(obs)
        if bad.any():                    # hold the last good reading, as in AdaptiveAlarm
            obs[bad] = 0.0 if self.last is None else self.last[bad]
        self.last = obs
        z = self.monitor(obs)
        quick, steady = self.quick(obs), float(np.mean([f(obs) for f in self.steady]))     # both always listen: they have memory
        self.healthy = bool((z < self.gate).all() and (self.monitor.res[-1] < self.sudden).all())
        return quick - self.quick_offset if self.healthy else float(self.shift.adjust(steady, z)) - self.steady_offset

    def __call__(self, k, obs):
        return self.score(obs) > self.threshold


class Held:
    """Mean score of several forecasters, and of that the lowest of the last ``hold`` steps: it must stay high to count.

    Right after a very short push the robot looks as if a longer push were still going on. The score jumps, then settles.
    """

    def __init__(self, forecasters, hold=1):
        self.forecasters, self.recent = forecasters, deque(maxlen=hold)

    def __call__(self, obs):
        self.recent.append(float(np.mean([f(obs) for f in self.forecasters])))
        return min(self.recent) if len(self.recent) == self.recent.maxlen else -np.inf


class TwoStageAlarm:
    """For ``run_supervised(tentative=...)``: 2 when ``sure`` alarms, else 1 when ``early`` comes within ``margin`` of alarming.

    ``threshold`` replaces the one of ``sure``. It has to be calibrated on walks with tentative rescues, which change the motion:
    a walk is the same up to its first confirmation whatever the threshold, so the peak of ``sure`` on walks where nothing is ever
    confirmed (threshold infinite) gives the usual conformal guarantee.
    """

    def __init__(self, early, sure, margin=0.0, threshold=None):
        self.early, self.sure, self.margin = early, sure, margin
        self.threshold = sure.threshold if threshold is None else threshold
        self.peak = -np.inf

    def __call__(self, k, obs):
        early, sure = self.early.score(obs), self.sure.score(obs)
        if k >= START:
            self.peak = max(self.peak, sure)
        return 2 if sure > self.threshold else int(early > self.early.threshold - self.margin)


def load_two_stage(results, settings="cancel.json"):
    """(function that builds a fresh TwoStageAlarm, value for ``run_supervised(tentative=...)``)."""
    import json
    from pathlib import Path
    c = json.loads((Path(results) / settings).read_text())
    early, sure = load_switch(results, c["early"]), load_switch(results, c["sure"])
    return lambda: TwoStageAlarm(early(), sure(), c["margin"], c["threshold"]), (c["longest"], c["quiet"])


def load_switch(results, settings="switch.json"):
    """A function that builds a fresh SwitchAlarm from the files in ``results``. switch_sudden.json also reacts to sudden noise;
    switch_early.json and switch_strict.json also know short pushes, and the strict one high pushes."""
    import json
    from pathlib import Path
    import torch
    from .forecaster import GRUForecaster, OnlineForecaster
    results = Path(results)
    c = json.loads((results / settings).read_text())
    states = torch.load(results / c.get("networks", "forecaster_switch.pt"))
    nets = {}
    for name, state in states.items():
        nets[name] = GRUForecaster().eval()
        nets[name].load_state_dict(state)
    shift = ThresholdShift(c["anchors"], c["shifts"], c["gate"])
    quick = [nets.pop(k) for k in c.get("quick", ["any-time"])]
    return lambda: SwitchAlarm(Held([OnlineForecaster(n) for n in quick], c.get("hold_quick", 1)), [OnlineForecaster(n) for n in nets.values()], shift, c["gate"],
                               c["quick_offset"], c["steady_offset"], c["threshold"],
                               [np.inf if x is None else x for x in c.get("sudden", [None] * 4)])
