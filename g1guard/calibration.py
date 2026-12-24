"""Finite-sample false-alarm control for a fall alarm (split conformal prediction).

The unit is a whole *trial*, not a time step. A trial that would not have fallen
raises a false alarm if its score ever exceeds the threshold, so its conformity
score is the running maximum. If the calibration trials and a new safe trial are
exchangeable, then for any forecaster, however bad:

    P(false alarm on a new safe trial) <= alpha

The probability averages over calibration sets and new trials. It says nothing about
missed falls, and it is void when deployment differs from calibration.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

START = 50  # ignore the first second, while the robot starts walking from rest


def peak_scores(scores, fall):
    """Maximum score per trial from START until the trial ends."""
    s = np.array(scores, float)
    s[:, :START] = -np.inf
    for i, f in enumerate(fall):
        if f >= 0:
            s[i, f:] = -np.inf
    return s.max(1)


def conformal_threshold(safe_peaks, alpha: float) -> float:
    """Alarm when score > threshold. Infinite if there are too few trials for this alpha."""
    x = np.sort(np.asarray(safe_peaks, float))
    k = int(np.ceil((len(x) + 1) * (1 - alpha) - 1e-9))
    return float(x[k - 1]) if k <= len(x) else float("inf")


def first_alarm(scores, threshold):
    """First alarming step per trial, or -1."""
    hit = np.asarray(scores) > threshold
    hit[:, :START] = False
    return np.where(hit.any(1), hit.argmax(1), -1)


def binomial_ci(k: int, n: int, level=0.95):
    """Clopper-Pearson interval."""
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def evaluate(scores, fall, threshold, dt=0.02):
    """False-alarm rate on safe trials; detection rate and lead time on falls."""
    fall = np.asarray(fall)
    alarm = first_alarm(scores, threshold)
    safe, fell = fall < 0, fall >= 0
    detected = fell & (alarm >= 0) & (alarm < fall)
    lead = (fall - alarm)[detected] * dt
    fa, ns, nd, nf = int((alarm[safe] >= 0).sum()), int(safe.sum()), int(detected.sum()), int(fell.sum())
    usable = int((lead >= 0.3).sum())
    return {"false_alarm": fa / ns, "false_alarm_ci": binomial_ci(fa, ns), "n_safe": ns,
            "detected": nd / nf, "detected_ci": binomial_ci(nd, nf), "n_falls": nf,
            "detected_300ms": usable / nf, "median_lead_s": float(np.median(lead)) if nd else 0.0}
