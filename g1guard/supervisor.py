"""Closed loop: walking policy + fall alarm + rescue planner + protective crouch."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import START
from .rescue import RescuePlanner, brace_target
from .sim import CTRL_DT, G1Sim, build_obs

REPLAN = 5          # control steps between plans (0.1 s)
MIN_ACTIVE = 50     # keep a rescue going at least 1 s
CALM = 25           # then hand back after 0.5 s without an alarm
GIVE_UP = 2         # consecutive hopeless plans before bracing


@dataclass
class Result:
    fall: int = -1            # step of the fall, or -1
    alarm: int = -1           # step of the first alarm, or -1
    brace: int = -1
    confirmed: int = -1       # step at which a rescue was first confirmed, or -1 (only with ``tentative``)
    cancelled: int = 0        # tentative rescues taken back
    helped: int = 0           # steps under rescue control before any fall
    head_speed: float = np.nan  # m/s when the trunk first hits the floor
    trunk_force: float = np.nan  # peak N on the trunk


def run_supervised(sim: G1Sim, alarm_fn, planner: RescuePlanner | None, brace=False,
                   latency=0, predict=False, steps=330, on_step=None, replan=REPLAN, tentative=None) -> Result:
    """``alarm_fn(step, obs) -> bool``. ``latency`` delays each plan by that many steps;
    ``predict`` makes the planner account for that delay. ``replan``: steps between plans.

    ``tentative=(longest, quiet)``: ``alarm_fn`` returns 0, 1 (perhaps) or 2 (sure). A 1 starts a rescue at once, but only
    tentatively: it is cancelled after ``quiet`` steps at 0, or after ``longest`` steps without a 2. A new tentative rescue
    then needs a 0 first. A 2 confirms the rescue, which from then on runs like any other."""
    if not 0 <= latency <= replan:
        raise ValueError(f"latency must be 0..{replan} steps: plans are computed one at a time")
    res, nominal = Result(), np.array(sim.sc.cmd, float)
    mode, plan, pending, calm, started, hopeless, q_brace = "walk", None, None, 0, -1, 0, None
    speed, sure, armed = 0.0, True, True
    for k in range(steps + 75):                  # up to 1.5 s extra to record the impact
        if k >= steps and res.fall < 0:
            break
        if res.fall >= 0 and k > res.fall + 75:
            break
        sensed = sim.sense()
        sim.cmd = nominal
        obs = sim.observe(sensed)
        raised = alarm_fn(k, obs[0])             # every step: the forecaster has memory to warm up
        alarm = res.fall < 0 and k >= START and raised
        if alarm and res.alarm < 0:
            res.alarm = k
        certain = alarm and (tentative is None or raised >= 2)
        armed = armed or not alarm
        if certain and tentative and res.confirmed < 0:
            res.confirmed = k
        if mode == "walk" and planner and (certain or alarm and armed):
            sure = certain
            mode, started, plan, pending, calm, hopeless = "rescue", k, None, None, 0, 0
        elif mode == "rescue":
            calm = 0 if alarm else calm + 1
            if not sure and certain:
                sure = True
            if not sure:
                if calm >= tentative[1] or k - started >= tentative[0]:
                    mode, plan, armed = "walk", None, not alarm
                    res.cancelled += 1
            elif k - started >= MIN_ACTIVE and calm >= CALM:
                mode, plan = "walk", None

        override = None
        if mode == "rescue" and res.fall < 0:
            res.helped += 1
            if pending and k >= pending[0]:      # adopt a finished plan before starting the next
                plan, pending = pending[1], None
            if (k - started) % replan == 0:
                new = planner.plan(sensed, nominal, sim.memory, sim.last_action, sim.t,
                                   None if plan is None else plan.params, latency if predict else 0)
                hopeless = hopeless + 1 if new.survival_rate == 0 else 0
                pending = (k + latency, new)
                if brace and hopeless >= GIVE_UP:
                    mode, res.brace, q_brace = "brace", k, sensed[0][7:].copy()
            if latency == 0 and pending:
                plan, pending = pending[1], None
        if mode == "rescue" and plan is not None:
            p = plan.params
            obs = build_obs(sensed[0][None], sensed[1][None], p[None, :3], sim.last_action, sim.t + p[3])
            act, _ = sim.policy(obs, sim.memory)
            override = planner.targets(act, p[None])[0]
        elif mode == "brace":
            override = brace_target(q_brace, (k - res.brace) * CTRL_DT)

        if on_step:
            on_step(sim, k, mode)
        speed = sim.head_speed()
        sim.step(obs, override)
        force, touching = sim.trunk_contact()
        if touching:
            if np.isnan(res.head_speed):
                res.head_speed, res.trunk_force = speed, 0.0
            res.trunk_force = max(res.trunk_force, force)
        if res.fall < 0 and sim.is_fallen():
            res.fall = k + 1
    return res
