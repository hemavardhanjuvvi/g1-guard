"""What the supervisor does once a fall is forecast.

RescuePlanner  Predictive sampling with the walking policy *inside* the imagined
               rollouts. Each candidate perturbs the interface of the policy, not the
               motors: velocity command, gait clock, and a small joint-target bias.
Brace          Protective descent when no imagined future stays upright.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout

from .sim import (ACTION_SCALE, CTRL_DT, DECIMATION, GAIT_PERIOD, Q0, Scenario, build_obs, fallen,
                  gravity_in_body, make_model)

# Candidate = [vx, vy, yaw rate, clock shift (s), then mirrored/anti-symmetric leg biases (rad)]
#   biases: hip pitch L, hip roll L, knee L, hip pitch R, hip roll R, knee R
SIGMA = np.array([0.6, 0.6, 0.4, 0.15, 0.25, 0.15, 0.25, 0.25, 0.15, 0.25])
LIMIT = np.array([1.5, 1.2, 1.0, 0.4, 0.6, 0.35, 0.6, 0.6, 0.35, 0.6])
BIAS_JOINTS = np.array([0, 1, 3, 6, 7, 9])


@dataclass
class Plan:
    params: np.ndarray
    survives: bool      # the chosen candidate stays upright in imagination
    survival_rate: float  # share of candidates that stay upright


class RescuePlanner:
    def __init__(self, policy, samples=32, horizon=0.8, seed=0, use=("cmd", "clock", "bias")):
        # The planner's model is nominal: it does not know payload, friction or the push.
        self.m = make_model(Scenario(seed=0))
        self.d = [mujoco.MjData(self.m)]
        self.policy, self.n, self.steps = policy, samples, round(horizon / CTRL_DT)
        self.rng = np.random.default_rng(seed)
        self.mask = np.zeros(10)
        self.mask[:3] = "cmd" in use
        self.mask[3] = "clock" in use
        self.mask[4:] = "bias" in use
        self.nq, self.nv = self.m.nq, self.m.nv
        self.runner = rollout.Rollout(nthread=0)

    def close(self):
        self.runner.close()

    def plan(self, sensed, cmd, memory, last_action, t, previous=None, delay=0) -> Plan:
        """``delay``: steps until this plan takes effect. Until then every imagined future keeps
        following ``previous`` (or the plain policy), so the plan is optimised for the state
        the robot will be in, not the one it is in now."""
        q, v = sensed
        base = np.zeros(10)
        base[:3] = cmd
        P = base + self.rng.normal(size=(self.n, 10)) * SIGMA * self.mask
        P[0] = base                                 # never do worse than "do nothing" in imagination
        if previous is not None:                    # refine the running plan as well as exploring
            k = self.n // 2
            P[1:k] = previous + 0.35 * self.rng.normal(size=(k - 1, 10)) * SIGMA * self.mask
            P[1] = previous
        P = np.clip(P, -LIMIT, LIMIT)

        n = self.n
        state = np.concatenate([[0.0], q, v])[None].repeat(n, 0)
        mem = tuple(np.repeat(x, n, 0) for x in memory)
        act = np.repeat(last_action, n, 0)
        alive = np.ones(n, bool)
        up_steps = np.zeros(n)
        cost = np.zeros(n)
        waiting = np.repeat((base if previous is None else previous)[None], n, 0)
        for k in range(self.steps):
            now = waiting if k < delay else P
            obs = build_obs(state[:, 1:1 + self.nq], state[:, 1 + self.nq:], now[:, :3], act,
                            t + now[:, 3] + k * CTRL_DT)
            act, mem = self.policy(obs, mem)
            act = act.astype(np.float32)
            ctrl = self.targets(act, now)
            s, _ = self.runner.rollout(self.m, self.d, state, np.repeat(ctrl[:, None], DECIMATION, 1))
            state = s[:, -1]
            qq, vv = state[:, 1:1 + self.nq], state[:, 1 + self.nq:]
            alive &= ~fallen(qq)
            up_steps += alive
            tilt = 1 + gravity_in_body(qq[:, 3:7])[:, 2]
            # Late states count more: a good rescue may look bad briefly.
            w = (k + 1) / self.steps
            cost += w * (4 * tilt + 0.05 * (vv[:, 3:5] ** 2).sum(1) + 4 * np.maximum(0, 0.74 - qq[:, 2]))
        cost = cost / self.steps + 10 * (1 - up_steps / self.steps)
        cost += 0.02 * (((P - base) / SIGMA) ** 2).mean(1)
        cost = np.where(np.isfinite(cost), cost, np.inf)
        self.last = P, cost                         # kept as training data for the fast network
        best = int(np.argmin(cost))
        return Plan(P[best], bool(alive[best]), float(alive.mean()))

    @staticmethod
    def targets(action, params):
        ctrl = action * ACTION_SCALE + Q0
        ctrl[:, BIAS_JOINTS] += params[:, 4:]
        return ctrl.astype(float)


# Deep crouch. Chosen from seven poses on development seeds; the others barely helped.
CROUCH = np.array([-2.0, 0.2, 0, 2.6, -0.7, 0, -2.0, -0.2, 0, 2.6, -0.7, 0])


def brace_target(q_joint, since, ramp=0.15):
    """Joint targets ``since`` seconds after bracing starts, ramped from the current pose."""
    a = min(1.0, since / ramp)
    return (1 - a) * q_joint + a * CROUCH
