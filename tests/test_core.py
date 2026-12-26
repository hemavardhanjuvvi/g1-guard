import numpy as np
import pytest
import torch

from g1guard.calibration import conformal_threshold, first_alarm, peak_scores
from g1guard.forecaster import GRUForecaster, OnlineForecaster, targets_and_mask
from g1guard.policy import ASSETS, WalkPolicy
from g1guard.sim import G1Sim, Scenario, fallen, gravity_in_body, make_model, sample_scenario


def walk(sc, steps=250):
    sim = G1Sim(sc)
    for _ in range(steps):
        sim.step(sim.observe(sim.sense()))
        if sim.is_fallen():
            break
    return sim


def test_policy_matches_torch_reference():
    w, pol = np.load(ASSETS / "policy.npz"), WalkPolicy()
    lstm, l0, l1 = torch.nn.LSTM(47, 64), torch.nn.Linear(64, 32), torch.nn.Linear(32, 12)
    with torch.no_grad():
        for dst, k in ((lstm.weight_ih_l0, "w_ih"), (lstm.weight_hh_l0, "w_hh"), (lstm.bias_ih_l0, "b_ih"),
                       (lstm.bias_hh_l0, "b_hh"), (l0.weight, "W0"), (l0.bias, "b0"), (l1.weight, "W1"), (l1.bias, "b1")):
            dst.copy_(torch.from_numpy(w[k].copy()))
        x = np.random.default_rng(0).normal(size=(30, 4, 47)).astype(np.float32)
        ref = l1(torch.nn.functional.elu(l0(lstm(torch.from_numpy(x))[0]))).numpy()
    mem = pol.init_memory(4)
    for t in range(30):
        a, mem = pol(x[t], mem)
        np.testing.assert_allclose(a, ref[t], atol=1e-4)


def test_walks_forward_and_tracks_speed():
    sim = walk(Scenario(0, cmd=(0.5, 0, 0)))
    assert not sim.is_fallen()
    assert 0.3 < sim.d.qpos[0] / sim.t < 0.7


def test_big_push_causes_fall_and_small_one_does_not():
    assert walk(Scenario(0, push_impulse=90.0)).is_fallen()
    assert not walk(Scenario(0, push_impulse=8.0)).is_fallen()


def test_trials_are_reproducible():
    a, b = walk(sample_scenario(7), 120), walk(sample_scenario(7), 120)
    np.testing.assert_array_equal(a.d.qpos, b.d.qpos)


def test_gravity_and_fall_conventions():
    up = np.array([0, 0, 0.78, 1, 0, 0, 0] + [0] * 12, float)
    np.testing.assert_allclose(gravity_in_body(up[3:7]), [0, 0, -1], atol=1e-12)
    side = up.copy(); side[3:7] = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]
    assert not fallen(up) and fallen(side)


def test_payload_adds_mass_and_moves_com():
    a, b = make_model(Scenario(0)), make_model(Scenario(0, payload=5.0, payload_offset=(0.1, 0)))
    assert b.body_mass.sum() - a.body_mass.sum() == pytest.approx(5.0)
    assert b.body_ipos[1, 0] > a.body_ipos[1, 0]


def test_conformal_guarantee_holds_on_average():
    """Coverage must hold for any score distribution, here a heavy-tailed one."""
    rng, alpha, rates = np.random.default_rng(0), 0.1, []
    for _ in range(4000):
        x = rng.standard_cauchy(60)
        rates.append(rng.standard_cauchy() > conformal_threshold(x, alpha))
    assert np.mean(rates) <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / 4000)
    assert np.mean(rates) > alpha - 0.04  # and is not vacuous


def test_conformal_refuses_too_little_data():
    assert conformal_threshold(np.arange(10), 0.05) == np.inf
    assert conformal_threshold(np.arange(19), 0.05) == 18


def test_peaks_ignore_samples_after_the_fall():
    s = np.zeros((2, 100)); s[0, 80] = 9; s[1, 60] = 5
    np.testing.assert_array_equal(peak_scores(s, np.array([70, -1])), [0, 5])


def test_labels_never_leak_post_fall_steps():
    y, m = targets_and_mask(np.array([200, -1]), 330)
    assert y[0, 199] == 1 and y[0, 200] == 0 and m[0, 200:].sum() == 0 and y[1].sum() == 0


def test_online_forecaster_equals_batch():
    net, x = GRUForecaster().eval(), np.random.default_rng(0).normal(size=(40, 47)).astype(np.float32)
    on = OnlineForecaster(net)
    np.testing.assert_allclose([on(o) for o in x], net(torch.from_numpy(x[None]))[0].detach().numpy()[0], atol=1e-5)


def test_first_alarm_skips_startup():
    s = np.zeros((1, 100)); s[0, 5] = 1; s[0, 70] = 1
    assert first_alarm(s, 0.5)[0] == 70


class _StubPlanner:
    """Always proposes the same obvious joint bias, instantly."""
    targets = staticmethod(__import__("g1guard.rescue", fromlist=["x"]).RescuePlanner.targets)

    def plan(self, *_, **__):
        from g1guard.rescue import Plan
        p = np.zeros(10); p[4:] = 0.2
        return Plan(p, True, 1.0)


@pytest.mark.parametrize("latency", [0, 3, 5])
def test_delayed_plans_still_reach_the_robot(latency):
    """Regression: at latency == REPLAN each new plan used to overwrite the pending one."""
    from g1guard.supervisor import run_supervised
    ctrl = {}
    def record(sim, k, mode):
        ctrl[k] = sim.d.ctrl.copy()
    def final(planner):
        sim = G1Sim(Scenario(0, noise=0.0))
        run_supervised(sim, lambda k, o: k >= 60, planner, latency=latency, steps=80, on_step=record)
        return dict(ctrl)
    base, helped = final(None), final(_StubPlanner())
    first = min(k for k in base if not np.allclose(base[k], helped[k]))
    assert first == 60 + latency + 1  # ctrl is recorded just before the step that sets it


def _walk_obs(steps=200, **kw):
    sim, out = G1Sim(Scenario(3, **kw)), []
    for _ in range(steps):
        out.append(sim.observe(sim.sense())[0]); sim.step(out[-1][None])
    return np.array(out)


def test_noise_monitor_streams_and_is_causal():
    from g1guard.sensor_health import NoiseMonitor, noise_level
    x, mon = _walk_obs(120), NoiseMonitor()
    z = noise_level(x[None])[0]
    np.testing.assert_allclose(np.array([mon(o) for o in x]), z, atol=1e-5)
    assert np.isnan(z[:50]).all() and np.isfinite(z[50:]).all()   # ready exactly when alarms start
    y = x.copy(); y[90:] += 1
    np.testing.assert_array_equal(noise_level(y[None])[0][:90], z[:90])


def test_noise_monitor_finds_the_faulty_sensor_and_ignores_a_push():
    from g1guard.sensor_health import noise_level
    med = lambda **kw: np.median(noise_level(_walk_obs(**kw)[None])[0][100:], 0)
    ok = med()
    assert med(fault=(4, 1, 1, 1, 1))[0] - ok[0] > 1.0 and abs(med(fault=(4, 1, 1, 1, 1))[2] - ok[2]) < 0.3
    assert med(fault=(1, 1, 4, 4, 1))[2] - ok[2] > 0.8 and abs(med(fault=(1, 1, 4, 4, 1))[0] - ok[0]) < 0.3
    assert np.abs(med(push_impulse=25.0)[[0, 2]] - ok[[0, 2]]).max() < 0.3


def test_worst_case_threshold_covers_every_condition():
    from g1guard.sensor_health import worst_case_threshold
    rng, hits = np.random.default_rng(0), np.zeros(3)
    for _ in range(3000):
        tau = worst_case_threshold([rng.normal(m, 1, 60) for m in (0, 1, 1.2)], 0.1)
        hits += rng.normal([0, 1, 1.2], 1) > tau
    assert (hits / 3000 <= 0.1 + 3 * np.sqrt(0.09 / 3000)).all()


def test_fault_field_matches_the_original_noise_multiplier():
    a, b = _walk_obs(60, noise=4.0), _walk_obs(60, fault=(4.0,) * 5)
    np.testing.assert_array_equal(a, b)


def test_shift_follows_noise_and_flags_the_unknown():
    from g1guard.sensor_health import fit_shift
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 1.6, (6000, 1)) * np.ones(4)
    f = fit_shift(3 * z[:, 0] + rng.normal(0, 0.5, 6000), z, limit=np.full(4, 1.6))
    for level in (0.4, 0.8, 1.2):
        assert f(np.full(4, level)) == pytest.approx(3 * level + 0.5 * 1.645, abs=0.35)
    assert f.in_range(np.full(4, 1.0)) and not f.in_range(np.array([1.0, 1.0, 1.0, 2.0]))
    assert np.isfinite(f(np.full(4, np.nan))) and np.isfinite(f(np.full(4, 50.0)))


def test_deployed_alarm_equals_batch_evaluation():
    from g1guard.sensor_health import AdaptiveAlarm, ThresholdShift, noise_level
    net, x = GRUForecaster().eval(), _walk_obs(120)
    shift = ThresholdShift(np.array([[-4, -1, -5, 0], [-3, 0, -4, 1.0]]), np.array([0.0, 0.5]), np.full(4, 9.0))
    batch = shift.adjust(net(torch.from_numpy(x[None]))[0].detach().numpy(), noise_level(x[None]))[0]
    tau = float(np.median(batch[50:]))
    alarm = AdaptiveAlarm(OnlineForecaster(net), shift, tau)
    live = np.array([alarm(k, o) for k, o in enumerate(x)])
    clear = np.abs(batch - tau) > 1e-4
    np.testing.assert_array_equal(live[50:][clear[50:]], (batch > tau)[50:][clear[50:]])
    assert alarm.trusted and 0 < live[50:].mean() < 1


def test_alarm_survives_a_sensor_dropout():
    """Regression: one NaN used to poison the recurrent state and silence the alarm for good."""
    from g1guard.sensor_health import AdaptiveAlarm, ThresholdShift
    x = _walk_obs(140)
    shift = ThresholdShift(np.array([[-4, -1, -5, 0.0]]), np.array([0.0]), np.full(4, 9.0))
    alarm = AdaptiveAlarm(OnlineForecaster(GRUForecaster().eval()), shift, -1e9)   # should always fire
    assert not alarm.trusted            # nothing is known before the first estimate
    fired, trusted = [], []
    for k, o in enumerate(x):
        o = o.copy()
        if 70 <= k < 75:
            o[3:6] = np.nan
        fired.append(alarm(k, o)); trusted.append(alarm.trusted)
    assert all(fired) and trusted[69] and not any(trusted[70:75]) and trusted[-1]


def test_closed_loop_alarm_matches_open_loop():
    """Regression: the supervisor used to skip the alarm for the first second, so the forecaster started cold."""
    from g1guard.data import run_trial
    from g1guard.supervisor import run_supervised
    torch.manual_seed(0)
    net, sc = GRUForecaster().eval(), sample_scenario(400_000)
    obs = run_trial((400_000, "none"))[0][:150]
    batch = net(torch.from_numpy(obs[None]))[0].detach().numpy()[0]
    online, seen = OnlineForecaster(net), {}
    def alarm(k, o):
        seen[k] = online(o)
        return False
    run_supervised(G1Sim(sc), alarm, None, steps=150)
    assert list(seen) == list(range(150))
    np.testing.assert_allclose(list(seen.values()), batch, atol=1e-4)


def test_fast_rescue_ignores_heading_and_position():
    from g1guard.fast_rescue import features
    rng, sim = np.random.default_rng(0), walk(Scenario(1), 60)
    q, v = sim.d.qpos.copy(), sim.d.qvel.copy()
    turn = np.array([np.cos(0.6), 0, 0, np.sin(0.6)])                       # yaw by 1.2 rad
    import mujoco
    q2, v2 = q.copy(), v.copy()
    q2[:2] = rng.normal(size=2)
    mujoco.mju_mulQuat(q2[3:7], turn, q[3:7]); mujoco.mju_rotVecQuat(v2[:3], v[:3], turn)
    a, b = (features(s, sim.cmd, sim.memory, sim.last_action, sim.t) for s in ((q, v), (q2, v2)))
    np.testing.assert_allclose(a, b, atol=1e-5)
    back = np.zeros(3); mujoco.mju_rotVecQuat(back, v[:3], q[3:7] * [1, -1, -1, -1])
    np.testing.assert_allclose(a[48:51], back, atol=1e-5)                   # base velocity in the pelvis frame


def test_untrained_fast_rescue_changes_nothing_and_stays_bounded():
    from g1guard.fast_rescue import FastRescue, RescueNet
    from g1guard.rescue import LIMIT
    sim, net = walk(Scenario(1, cmd=(0.4, 0.1, -0.2)), 60), RescueNet()
    args = sim.sense(), sim.cmd, sim.memory, sim.last_action, sim.t
    np.testing.assert_allclose(FastRescue(net).plan(*args).params, [0.4, 0.1, -0.2] + [0] * 7, atol=1e-6)
    torch.nn.init.constant_(net.net[-1].bias, 100.0)
    np.testing.assert_allclose(FastRescue(net).plan(*args).params, LIMIT, atol=1e-6)


def test_training_picks_a_good_answer_not_the_average():
    """Two equally good answers with a bad middle: copying winners alone would land in the middle."""
    from g1guard.fast_rescue import N_FEATURES, train
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, N_FEATURES)).astype(np.float32); X[:, 6:9] = 0
    P = np.zeros((600, 32, 10), np.float32); P[:, :, 4] = rng.uniform(-0.6, 0.6, (600, 32))
    J = 10 * np.abs(np.abs(P[:, :, 4]) - 0.4).astype(np.float32)
    net = train(X, P, J, np.arange(600), steps=500, n_costs=2, log=lambda *_: None)
    a = net(torch.from_numpy(X[:100])).detach().numpy()[:, 4]
    assert np.median(np.abs(np.abs(a) - 0.4)) < 0.12


def test_shipped_rescue_net_answers_within_a_control_step():
    import time
    from g1guard.fast_rescue import FastRescue
    fast, sim = FastRescue.load(ASSETS.parent.parent / "results" / "rescue_net.pt"), walk(Scenario(1), 60)
    ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        p = fast.plan(sim.sense(), sim.cmd, sim.memory, sim.last_action, sim.t)
        ms.append(1e3 * (time.perf_counter() - t0))
    assert np.isfinite(p.params).all() and np.median(ms) < 10


def test_repeated_pushes():
    from dataclasses import replace
    one = Scenario(0, push_impulse=20.0, push_time=2.0)
    two = replace(one, more_pushes=((3.0, np.pi, 30.0, 0.1),))
    def forces(sc):
        sim, out = G1Sim(sc), []
        for _ in range(170):
            sim.step(sim.observe(sim.sense())); out.append(sim.d.xfrc_applied[1, 0])
        return np.array(out), sim.d.qpos.copy()
    (f1, q1), (f2, q2) = forces(one), forces(two)
    np.testing.assert_array_equal(f1[:149], f2[:149])                  # identical until the second push
    assert f1[102] == pytest.approx(200) and f1[152] == 0 and f2[152] == pytest.approx(-300)
    assert not np.allclose(q1, q2)
    split = replace(one, push_impulse=10.0, more_pushes=((2.0, 0.0, 10.0, 0.1),))   # overlapping pushes add up
    np.testing.assert_allclose(forces(split)[1], q1, atol=1e-6)


def test_switch_alarm_uses_the_quick_alarm_only_with_healthy_sensors():
    from g1guard.sensor_health import SwitchAlarm, ThresholdShift, noise_level
    x, shift = _walk_obs(160), ThresholdShift(np.zeros((1, 4)), np.array([2.0]), np.full(4, 9.0))
    top = np.nanmax(noise_level(x[None])[0], 0)
    make = lambda gate: SwitchAlarm(lambda o: 5.0, [lambda o: 6.0, lambda o: 10.0], shift, gate, 1.0, 3.0, 3.5)
    healthy, noisy = make(top + 0.1), make(top - 9)
    a, b = np.array([healthy.score(o) for o in x]), np.array([noisy.score(o) for o in x])
    assert a[-1] == 4.0 and healthy.healthy and a[0] == 3.0        # 5 - 1; before the noise is known: 8 - 2 - 3
    assert (b == 3.0).all() and not noisy.healthy
    assert healthy(0, x[-1]) and not noisy(0, x[-1])
    assert np.isfinite(healthy.score(np.full(47, np.nan)))


def test_sudden_noise_silences_the_quick_alarm_at_once():
    from g1guard.sensor_health import SwitchAlarm, ThresholdShift, _residuals
    x, shift = _walk_obs(160), ThresholdShift(np.zeros((1, 4)), np.array([0.0]), np.full(4, 9.0))
    limit = 1.5 * _residuals(x[:-2], x[1:-1], x[2:]).max(0)
    make = lambda sudden: SwitchAlarm(lambda o: 5.0, [lambda o: 1.0], shift, np.full(4, 9.0), 0.0, 0.0, 3.0, sudden)
    x[150:, 9:21] += np.where(np.arange(10) % 2, 1.0, -1.0)[:, None]       # joint angles start to jump
    slow, quick = make(None), make(limit)
    a, b = ([alarm(k, o) for k, o in enumerate(x)] for alarm in (slow, quick))
    assert a[149] and b[149] and a[150] and not any(b[150:])


def test_held_score_ignores_a_short_jump():
    from g1guard.sensor_health import Held
    s = [0.0, 0.0, 9.0, 9.0, 0.0, 9.0, 9.0, 9.0]
    a, b = iter(s), iter([x + 2 for x in s])
    held = Held([lambda o: next(a), lambda o: next(b)], hold=3)
    assert [held(None) for _ in s] == [-np.inf, -np.inf, 1, 1, 1, 1, 1, 10]


def test_tentative_rescue_is_cancelled_or_confirmed():
    from dataclasses import replace
    from g1guard.rescue import BIAS_JOINTS, Plan, RescuePlanner
    from g1guard.supervisor import run_supervised

    class Still:                                   # a planner that changes nothing
        targets = staticmethod(RescuePlanner.targets)

        def plan(self, *a, **k):
            return Plan(np.r_[0.5, np.zeros(3 + len(BIAS_JOINTS))], True, 1.0)

    def go(levels, tentative=(25, 5)):
        modes = []
        sc = replace(sample_scenario(1), push_impulse=0.0)
        r = run_supervised(G1Sim(sc), lambda k, o: levels(k), Still(), steps=150, tentative=tentative, on_step=lambda s, k, m: modes.append(m == "rescue"))
        return r, np.flatnonzero(modes)

    r, on = go(lambda k: int(60 <= k < 63))        # settles: cancelled 5 quiet steps later
    assert (r.confirmed, r.cancelled, on[0], on[-1]) == (-1, 1, 60, 66)
    r, on = go(lambda k: int(k >= 60))             # never sure: ends after 25 steps and does not start again
    assert (r.cancelled, on[0], on[-1]) == (1, 60, 84)
    r, on = go(lambda k: 2 if k == 70 else int(60 <= k < 71))   # confirmed: lasts at least a second from its start
    assert (r.confirmed, r.cancelled, on[-1]) == (70, 0, 109)
    assert go(lambda k: k == 60, None)[1][-1] == 109            # without tentative, as before
