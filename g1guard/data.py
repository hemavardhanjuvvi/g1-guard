"""Generate labelled walking trials in parallel."""
from __future__ import annotations

from multiprocessing import Pool

import mujoco
import numpy as np

from .policy import WalkPolicy
from .sim import G1Sim, sample_scenario

STEPS = 330           # 6.6 s; the push lands between 2.5 s and 3.3 s
G, FEET = 9.81, ("left_ankle_roll_link", "right_ankle_roll_link")
_policy = None


def capture_distance(sim: G1Sim, sensed) -> float:
    """Distance from the extrapolated centre of mass to the midpoint of the feet (m).

    Classic model-based balance signal (Hof's XCoM / instantaneous capture point),
    using the noisy base-velocity estimate as a real robot would have to.
    """
    d, m = sim.d, sim.m
    com = d.subtree_com[1]
    mid = 0.5 * sum(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f)] for f in FEET)
    w0 = np.sqrt(G / max(com[2], 0.2))
    return float(np.linalg.norm(com[:2] + sensed[1][:2] / w0 - mid[:2]))


def run_trial(args):
    """Roll out the unassisted policy. Returns (obs [T,47], capture [T], fall step or -1)."""
    global _policy
    _policy = _policy or WalkPolicy()
    seed, shift = args
    sim = G1Sim(sample_scenario(seed, shift), _policy)
    O, C, fall = np.zeros((STEPS, 47), np.float32), np.zeros(STEPS, np.float32), -1
    for k in range(STEPS):
        sensed = sim.sense()
        O[k], C[k] = sim.observe(sensed)[0], capture_distance(sim, sensed)
        sim.step(O[k:k + 1])
        if sim.is_fallen():
            fall = k + 1
            break
    return O, C, fall


def generate(seed0: int, n: int, shift="none", workers=10):
    """n trials with seeds seed0..seed0+n-1. Keep seed ranges disjoint between splits."""
    with Pool(workers) as pool:
        rows = pool.map(run_trial, [(seed0 + i, shift) for i in range(n)], chunksize=16)
    O, C, F = zip(*rows)
    return {"obs": np.stack(O), "capture": np.stack(C), "fall": np.array(F), "seed0": seed0}
