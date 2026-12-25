"""The retrained alarm: its training labels (script 11a), and the bookkeeping of its test (scripts 11 and 12). Needs no retrained files."""
import importlib
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2, E6, A = (importlib.import_module(m) for m in ("2_rescue", "11_anytime_test", "12_anytime_figure"))
from g1guard.sim import Scenario, sample_scenario

SEED = 5_100_001     # alarm and fall soon after the push; development seeds only: the sealed test starts at 4_500_000


@pytest.fixture
def standin(monkeypatch):
    """The original alarm under the name of the retrained one."""
    tau = json.loads((ROOT / "results/forecast.json").read_text())["methods"]["Learned (GRU)"]["0.05"]["threshold"]
    monkeypatch.setattr(E2, "_ctx", {})
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "t.json").write_text(json.dumps({"threshold": tau, "alpha": 0.05}))
        E6.init(ROOT / "results/forecaster.pt", Path(d) / "t.json")


def test_spans():
    assert E6.spans([]) == [] and E6.spans([5]) == [[5, 6]]
    assert E6.spans([50, 51, 52, 60, 70, 71]) == [[50, 53], [60, 61], [70, 72]]


def test_open_loop_never_acts_and_ignores_startup_and_the_fall():
    seen = []
    def alarm(k, o):
        seen.append(k)
        return k in (10, 60, 61, 80)
    listen = E6.OpenLoop({"a": alarm, "b": lambda k, o: False})
    assert not any(listen(k, None) for k in range(90))
    assert seen == list(range(90))                                    # heard every step, also during startup
    assert listen.record(80) == {"a": {"first": 60, "on": [[60, 62]]}, "b": {"first": -1, "on": []}}


def test_push_starts_skip_pushes_of_strength_zero():
    sc = Scenario(0, push_time=2.51, push_impulse=20.0, more_pushes=((3.01, 0.0, 30.0, 0.1),))
    assert E6.push_starts(sc) == [126, 151]
    assert E6.push_starts(replace(sc, push_impulse=0.0)) == [151]
    assert E6.push_starts(Scenario(0)) == []


def test_conditions_give_the_intended_pushes():
    t = {k: E6.E5.scenario(SEED, k) for k in E6.KINDS}
    first = sample_scenario(SEED).push_time
    assert [len(E6.push_starts(t[k][0])) for k in E6.KINDS] == [1, 1, 1, 1, 2, 2, 2, 6, 0]
    assert [t[k][0].push_time - first for k in E6.SINGLE] == pytest.approx([0, 2.5, 5, 10])
    assert [t[f"both@{g}"][0].more_pushes[0][0] - first for g in (0.3, 1.0, 2.5)] == pytest.approx([0.3, 1, 2.5])
    assert t["six"][1] == t["none"][1]


def test_warning_rules():
    w = A.warning_steps
    assert w(200, 180, [[180, 200]], [150]) == 20
    assert w(200, 140, [[140, 200]], [150]) == -1                     # sounded before the push: not a warning of it
    assert w(200, -1, [], [150]) == -1 and w(140, 130, [[130, 140]], [150]) == -1
    # several pushes: from the last push before the fall, whatever sounded earlier, and not from pushes after the fall
    assert w(300, 160, [[160, 170], [280, 300]], [150, 270, 400]) == 20
    assert w(300, 160, [[160, 300]], [150, 270]) == 30                # already sounding when the last push came
    assert w(300, 160, [[160, 170]], [150, 270]) == -1


def test_alarm_stats_by_hand():
    walks = [(-1, -1, [], [150]), (-1, 90, [[90, 95]], [150]), (-1, -1, [], [150]), (-1, -1, [], [150]),
             (200, 185, [[185, 200]], [150]), (200, 186, [[186, 200]], [150]), (200, -1, [], [150])]
    s = A.alarm_stats(walks)
    assert s["false"][:3] == (1, 4, 25.0) and s["warned"][:2] == (1, 3)          # 15 steps are enough, 14 are not
    assert s["median"] == pytest.approx(0.29) and s["missed"] == 1


def test_paired_and_rate_handle_nothing_to_compare():
    assert A.paired([1, 1, 0], [1, 1, 0]) == (0, 0, 1.0)
    assert A.paired([1] * 6 + [0], [0] * 6 + [1]) == (6, 1, pytest.approx(0.125))
    assert A.rate(0, 0)[:2] == (0, 0) and np.isnan(A.rate(0, 0)[2]) and A.show(A.rate(0, 0)) == "0/0"
    assert A.rate(5, 10)[3:] == pytest.approx((18.7086, 81.2914), abs=1e-3)


def test_analysis_counts_against_the_unaided_walk():
    def row(fall, alarm=-1):
        return {"fall": fall, "alarm": alarm, "rescues": [], "walked": 300, "steps": 300, "pushes": [150]}
    falls = {"alone": [200, 200, 200, -1], "original": [200, 200, -1, -1], "retrained": [-1, -1, 210, 250], "told": [-1, -1, -1, -1]}
    arms = {a: {k: {str(i): row(f) for i, f in enumerate(fs)} for k in E6.KINDS} for a, fs in falls.items()}
    for walks in arms["alone"].values():
        for r in walks.values():
            r["open"] = {a: {"first": -1, "on": []} for a in E6.ALARMS}
    arms["retrained"]["six"]["0"]["alarm"] = 180
    S = A.analyse({"seed0": 0, "n": 4, "arms": arms})
    s = S["late@0.0"]
    assert [s["prevented"][a][:2] for a in ("original", "retrained", "told")] == [(1, 3), (2, 3), (3, 3)]
    assert [s["caused"][a][:2] for a in ("original", "retrained", "told")] == [(0, 1), (1, 1), (0, 1)]
    assert s["retrained vs original"][:2] == (2, 2) and s["told vs retrained"][:2] == (2, 0)
    assert s["inconsistent"] == 0 and S["six"]["inconsistent"] == 1


def test_missing_retrained_files_stop_only_the_retrained_arm(monkeypatch):
    monkeypatch.setattr(E2, "_ctx", {})
    monkeypatch.setattr(E2, "load_retrained", lambda f=E2.load_retrained: f(ROOT / "no.pt", ROOT / "no.json"))
    E2.setup()
    sc = sample_scenario(SEED)
    E2.make_alarm("Learned (GRU)", None, sc)
    with pytest.raises(FileNotFoundError):        # and never falls back to the original alarm
        E2.make_alarm("Retrained", None, sc)


def test_retrained_alarm_uses_its_own_threshold(standin):
    net, _ = E2._ctx["retrained"]
    x, sc, fires = np.zeros(47, np.float32), sample_scenario(SEED), []
    for limit in (-1e9, 1e9):
        E2._ctx["retrained"] = net, limit
        fires.append(E2.make_alarm("Retrained", None, sc)(0, x))
    assert fires == [True, False]


def test_arms_agree_where_they_must(standin):
    """One pushed walk: stand-in equals original; both open-loop alarms sound when the closed loop does; same as 2_rescue."""
    r = {arm: E6.trial((arm, SEED, E6.FIRST_TEST))[3] for arm in ("alone", "original", "retrained")}
    assert r["retrained"] == r["original"]
    assert r["original"]["alarm"] >= r["original"]["pushes"][0] and r["original"]["rescues"][0] == r["original"]["alarm"]
    assert r["alone"]["open"]["original"] == r["alone"]["open"]["retrained"]
    assert r["alone"]["open"]["original"]["first"] == r["original"]["alarm"]
    stored = {str(SEED): E2.trial(("Fast network", SEED, "none"))[2]}
    assert E6.mismatches({SEED: r["original"]}, stored) == []
    assert E6.mismatches({SEED: r["original"] | {"alarm": 1}}, stored) == [SEED]


def test_being_told_of_no_push_changes_nothing(standin, monkeypatch):
    scenario = E6.E5.scenario
    monkeypatch.setattr(E6.E5, "scenario", lambda seed, kind: (scenario(seed, kind)[0], 200))     # short is enough: 4 s, "push" at 3 s
    told, alone = (E6.trial((arm, SEED, "none"))[3] for arm in ("told", "alone"))
    assert told["rescues"] == [] and told["alarm"] == -1 and told["fall"] == alone["fall"] == -1


def test_training_labels_start_at_the_push():
    """The original labels began up to 2 s before the fall, mostly before the push, and taught the network to guess push times."""
    T = importlib.import_module("11a_train_anytime")
    valid = np.ones((4, 300), bool)
    valid[2, :120] = False                                                       # helped until step 120
    d = {"valid": valid, "fall": np.array([200, 200, 200, -1]), "end": np.array([200, 200, 200, 250]),
         "pushes": [[150], [100, 180], [150], [150]]}
    y, w = T.targets(d, "push", focus=4.0)
    assert np.flatnonzero(y[0]).tolist() == list(range(150, 200)) and not y[3].any()
    assert np.flatnonzero(y[1]).tolist() == list(range(180, 200)) and not w[1, 100:180].any()    # which push was it? no label
    assert (w[0, 149], w[0, 150], w[0, 174], w[0, 175]) == (1, 4, 4, 1)
    assert not w[:, :50].any() and not w[2, :120].any() and not w[:3, 200:].any() and not w[3, 250:].any()


def test_padding_after_a_walk_never_scores():
    T = importlib.import_module("11a_train_anytime")
    d = {"valid": np.ones((3, 80), bool), "end": np.array([30, 80, 55]), "obs": np.zeros((3, 80, 47), np.float16)}
    s = T.scores(T.F.GRUForecaster().eval(), d)
    assert [int(np.isfinite(r).sum()) for r in s] == [30, 80, 55] and np.isneginf(s[0, 30:]).all()


def test_networks_are_trained_again_when_settings_change(monkeypatch):
    T, fits = importlib.import_module("11a_train_anytime"), []
    name = "scratch, push labels, focus"
    with tempfile.TemporaryDirectory() as d:
        for f in ("anytime_train.npz", "anytime_val.npz"):
            (Path(d) / f).touch()
        for k, v in {"CACHE": Path(d), "WORK": Path(d), "load": lambda split: None, "scores": lambda *a: None,
                     "val_metrics": lambda *a: {"delay": 1.0}, "fit": lambda *a, **k: fits.append(k) or T.F.GRUForecaster()}.items():
            monkeypatch.setattr(T, k, v)
        for epochs in (14, 14, 3, 3):
            T.train_missing([(name, 0)], epochs)
        assert [f["epochs"] for f in fits] == [14, 3]
        monkeypatch.setitem(T.VARIANTS, name, T.VARIANTS[name] | {"focus": 2.0})
        T.train_missing([(name, 0)], 3)
    assert len(fits) == 3


def test_varied_walks():
    D = importlib.import_module("10_anytime_data")
    assert D.scenario(4_100_000, "mixed") == D.base(4_100_000, "mixed")              # the earlier walks are unchanged
    sc = [D.scenario(5_100_000 + i, "mixed:varied")[0] for i in range(200)]
    assert 0.3 < np.mean([max(s.fault) > 1 for s in sc]) < 0.8 and max(max(s.fault) for s in sc) <= 5.001
    assert min(s.push_duration for s in sc) >= 0.02 and max(s.push_duration for s in sc) <= 0.6
    from g1guard.sim import G1Sim
    sim = G1Sim(Scenario(0, push_impulse=20.0, push_time=0.0, push_dir=0.0, push_height=0.35))
    sim.step(sim.observe(sim.sense()))
    np.testing.assert_allclose(sim.d.xfrc_applied[1, :5], [200, 0, 0, 0, 70], atol=1e-9)
