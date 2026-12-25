"""MuJoCo simulation of the Unitree G1 (12 leg joints) under its learned walking policy."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import mujoco
import numpy as np

from .policy import ASSETS, OBS_DIM, WalkPolicy

SIM_DT, DECIMATION = 0.002, 10
CTRL_DT = SIM_DT * DECIMATION  # 50 Hz
KP = np.array([100, 100, 100, 150, 40, 40] * 2, float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2, float)
Q0 = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2)
CMD_SCALE = np.array([2.0, 2.0, 0.25])
GAIT_PERIOD, ACTION_SCALE = 0.8, 0.25
FALL_HEIGHT, FALL_UP = 0.45, 0.5  # pelvis below 0.45 m, or tilted more than 60 degrees
HEAD_LOCAL = np.array([0.0, 0.0, 0.45])  # approximate head centre in the pelvis frame


def gravity_in_body(quat):
    """Unit gravity direction in the pelvis frame; quat is (..., 4) wxyz."""
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.stack([2 * (w * y - z * x), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)], -1)


def fallen(qpos):
    """True where the robot counts as fallen. qpos is (..., 19)."""
    q = np.asarray(qpos)
    return (q[..., 2] < FALL_HEIGHT) | (-gravity_in_body(q[..., 3:7])[..., 2] < FALL_UP)


def build_obs(qpos, qvel, cmd, last_action, t):
    """Policy observation for a batch: everything here is measurable on the real robot."""
    n = len(qpos)
    obs = np.empty((n, OBS_DIM), np.float32)
    obs[:, 0:3] = qvel[:, 3:6] * 0.25
    obs[:, 3:6] = gravity_in_body(qpos[:, 3:7])
    obs[:, 6:9] = cmd * CMD_SCALE
    obs[:, 9:21] = qpos[:, 7:] - Q0
    obs[:, 21:33] = qvel[:, 6:] * 0.05
    obs[:, 33:45] = last_action
    ph = 2 * np.pi * (t % GAIT_PERIOD) / GAIT_PERIOD
    obs[:, 45], obs[:, 46] = np.sin(ph), np.cos(ph)
    return obs


@dataclass(frozen=True)
class Scenario:
    """One reproducible trial. All randomness in a trial derives from these fields."""
    seed: int
    cmd: tuple = (0.5, 0.0, 0.0)
    push_time: float = 3.0
    push_dir: float = 0.0        # rad, world frame
    push_impulse: float = 0.0    # N s
    push_duration: float = 0.1   # s
    push_height: float = 0.0     # m above the trunk's centre of mass, for all pushes
    more_pushes: tuple = ()      # further pushes, each (time, direction, impulse, duration)
    friction: float = 1.0
    payload: float = 0.0         # kg added to the trunk
    payload_offset: tuple = (0.0, 0.0)  # m, horizontal shift of that payload
    noise: float = 1.0           # multiplier on sensor noise
    fault: tuple = (1.0,) * 5    # further multipliers: gravity, gyro, joint angle, joint speed, base estimate
    fault_time: float = 0.0      # s; the fault multipliers and the bias start here
    tilt_bias: tuple = (0.0, 0.0)  # rad, constant roll/pitch error of the IMU

    def dict(self):
        return asdict(self)


# Sensor faults: (multipliers, starts mid-walk?). Order: gravity, gyro, joint angle, joint speed, base estimate.
FAULTS = {
    "all_x2": ((2.0,) * 5, False), "all_x3": ((3.0,) * 5, False), "all_x4": ((4.0,) * 5, False), "all_x6": ((6.0,) * 5, False),
    "imu_x4": ((4.0, 4.0, 1.0, 1.0, 1.0), False), "gyro_x4": ((1.0, 4.0, 1.0, 1.0, 1.0), False),
    "encoders_x4": ((1.0, 1.0, 4.0, 4.0, 1.0), False),
    "all_x3_midwalk": ((3.0,) * 5, True), "all_x4_midwalk": ((4.0,) * 5, True),
}


def sample_scenario(seed: int, shift: str = "none", impulse=(10.0, 70.0)) -> Scenario:
    """Draw a trial. ``shift`` selects a condition not represented in training."""
    r = np.random.default_rng(seed)
    s = Scenario(
        seed=seed,
        cmd=(r.uniform(-0.3, 1.0), r.uniform(-0.3, 0.3), r.uniform(-0.5, 0.5)),
        push_time=r.uniform(2.5, 3.3),  # one full gait period, so phase is uniform
        push_dir=r.uniform(-np.pi, np.pi),
        push_impulse=r.uniform(*impulse),
        push_duration=r.uniform(0.08, 0.2),
        friction=r.uniform(0.6, 1.2),
        payload=r.uniform(0.0, 3.0),
        payload_offset=(r.uniform(-0.05, 0.05), r.uniform(-0.05, 0.05)),
    )
    if shift == "none":
        return s
    if shift == "payload":
        return replace(s, payload=r.uniform(6.0, 10.0), payload_offset=(r.uniform(-0.1, 0.1), r.uniform(-0.1, 0.1)))
    if shift == "slippery":
        return replace(s, friction=r.uniform(0.25, 0.4))
    if shift == "noisy":
        return replace(s, noise=4.0)
    if shift in FAULTS:
        mult, midwalk = FAULTS[shift]
        return replace(s, fault=mult, fault_time=r.uniform(1.0, 4.0) if midwalk else 0.0)
    if shift == "random_fault":  # for fitting the threshold shift only
        mult = np.exp(r.uniform(0, np.log(5), 5)) if r.random() < 0.5 else np.full(5, np.exp(r.uniform(0, np.log(5))))
        start = r.uniform(1.0, 4.0) if r.random() < 0.5 else 0.0
        return replace(s, fault=tuple(float(x) for x in mult), fault_time=start)
    if shift == "random_group":  # likewise, but whole sensors fail: IMU, encoders, or everything
        x = np.exp(r.uniform(0, np.log(5)))
        groups = ((x, x, 1, 1, 1), (1, 1, x, x, 1), (x,) * 5)
        start = r.uniform(1.0, 4.0) if r.random() < 0.5 else 0.0
        return replace(s, fault=tuple(map(float, groups[r.integers(3)])), fault_time=start)
    if shift == "tilt_bias":     # 4 degrees off in a random direction: wrong, but not noisy
        a = r.uniform(-np.pi, np.pi)
        return replace(s, tilt_bias=(np.radians(4) * np.cos(a), np.radians(4) * np.sin(a)))
    raise ValueError(f"unknown shift {shift!r}")


def make_model(sc: Scenario | None = None) -> mujoco.MjModel:
    m = mujoco.MjModel.from_xml_path(str(ASSETS / "scene.xml"))
    m.opt.timestep = SIM_DT
    # Same PD law as Unitree's deploy script, evaluated inside MuJoCo at 500 Hz.
    m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_gainprm[:, 0] = KP
    m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2] = -KP, -KD
    if sc is not None:
        m.geom_friction[:, 0] = sc.friction
        if sc.payload > 0:
            b, dm = 1, sc.payload
            p = np.array([*sc.payload_offset, 0.2])
            old_m, old_c = m.body_mass[b], m.body_ipos[b].copy()
            com = (old_m * old_c + dm * p) / (old_m + dm)
            # Point-mass payload; the inertia frame is ~2 deg off the body axes, which we ignore.
            for mass, c in ((old_m, old_c - com), (dm, p - com)):
                m.body_inertia[b] += mass * (c @ c - c * c)
            m.body_mass[b], m.body_ipos[b] = old_m + dm, com
        mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


class G1Sim:
    """Steps the robot at 50 Hz. ``override`` lets a supervisor replace the joint targets."""

    def __init__(self, sc: Scenario, policy: WalkPolicy | None = None):
        self.sc = sc
        self.m = make_model(sc)
        self.d = mujoco.MjData(self.m)
        self.policy = policy or WalkPolicy()
        self.rng = np.random.default_rng([sc.seed, 1])
        self.d.qpos[7:] = Q0
        self.memory = self.policy.init_memory(1)
        self.last_action = np.zeros((1, 12), np.float32)
        self.cmd = np.array(sc.cmd, float)
        self.k = 0
        mujoco.mj_forward(self.m, self.d)

    @property
    def t(self):
        return self.k * CTRL_DT

    def sense(self):
        """Noisy proprioception: returns (qpos, qvel) copies with IMU and encoder noise."""
        q, v = self.d.qpos.copy(), self.d.qvel.copy()
        on = self.t >= self.sc.fault_time
        grav, gyro, angle, speed, base = self.sc.noise * (np.array(self.sc.fault) if on else np.ones(5))
        q[4:7] += self.rng.normal(0, 0.01 * grav, 3)
        if on:
            q[4:6] += np.array(self.sc.tilt_bias) / 2
        q[3:7] /= np.linalg.norm(q[3:7])
        v[3:6] += self.rng.normal(0, 0.1 * gyro, 3)
        q[7:] += self.rng.normal(0, 0.005 * angle, 12)
        v[6:] += self.rng.normal(0, 0.3 * speed, 12)
        # Base position/velocity come from a state estimator on hardware: cruder noise.
        # They never enter the policy or the forecaster, only the rescue planner.
        q[2] += self.rng.normal(0, 0.01 * base)
        v[0:3] += self.rng.normal(0, 0.05 * base, 3)
        return q, v

    def observe(self, sensed):
        q, v = sensed
        return build_obs(q[None], v[None], self.cmd[None], self.last_action, self.t)

    def step(self, obs, override=None):
        """Advance 20 ms. The policy memory always advances so control can be handed back."""
        action, self.memory = self.policy(obs, self.memory)
        self.last_action = action.astype(np.float32)
        self.d.ctrl[:] = action[0] * ACTION_SCALE + Q0 if override is None else override
        pushes = ((self.sc.push_time, self.sc.push_dir, self.sc.push_impulse, self.sc.push_duration), *self.sc.more_pushes)
        for i in range(DECIMATION):
            now = self.t + i * SIM_DT
            self.d.xfrc_applied[1, :2] = 0
            for start, angle, impulse, duration in pushes:
                if start <= now < start + duration:
                    f = impulse / duration
                    self.d.xfrc_applied[1, :2] += f * np.cos(angle), f * np.sin(angle)
            if self.sc.push_height:
                fx, fy = self.d.xfrc_applied[1, :2]
                self.d.xfrc_applied[1, 3:5] = -fy * self.sc.push_height, fx * self.sc.push_height
            mujoco.mj_step(self.m, self.d)
        self.k += 1

    def is_fallen(self):
        return bool(fallen(self.d.qpos))

    def trunk_contact(self):
        """(total normal force on the trunk from the floor, True if touching)."""
        total, touching, f = 0.0, False, np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if {b1, b2} == {0, 1}:
                touching = True
                mujoco.mj_contactForce(self.m, self.d, i, f)
                total += f[0]
        return total, touching

    def head_speed(self):
        R = self.d.xmat[1].reshape(3, 3)
        return float(np.linalg.norm(self.d.qvel[:3] + R @ np.cross(self.d.qvel[3:6], HEAD_LOCAL)))
