"""12-23: a door or valve that already stands where its step wants it is not asked and counts for nobody (HOST2_ALREADY_THERE, rua/host2/labtask/already.py)."""
import math
import sys
import types

import pytest

from rua.host2.labtask import already as AT, executor as EX, run as LR
from rua.skills.door import judge as DJ
from rua.skills.valve import judge as VJ

DEG = math.pi / 180.0
FRIDGE = {"target": 1.5708, "joint": "door_joint", "kind": "swing"}


@pytest.fixture(autouse=True)
def _lab(monkeypatch):
    """The two build modules the judges read, with the build's numbers (gestures.py 0.06 rad / 6 mm, cyl_valve_head.py 0.8 of a quarter turn); as in test_judges_shut_1222.py."""
    G, C = types.ModuleType("matterix_tasks.chemlab_embodied.gestures"), types.ModuleType("matterix_tasks.chemlab_embodied.cyl_valve_head")
    G.SLIDE_TOL_M, G.SWING_TOL_RAD, C.TURN_MIN_FRAC = 0.006, 0.06, 0.8
    P, E = types.ModuleType("matterix_tasks"), types.ModuleType("matterix_tasks.chemlab_embodied")
    E.gestures, E.cyl_valve_head, P.chemlab_embodied = G, C, E
    for m in (P, E, G, C):
        monkeypatch.setitem(sys.modules, m.__name__, m)


def _inner(v):
    return types.SimpleNamespace(attach_gestures=lambda: types.SimpleNamespace(runner=types.SimpleNamespace(joint_value=lambda _i, _j: v)))


def _row(g):
    return {"verb_class": "door", "instrument": "fridge_4c", "gesture": g}


def test_a_door_one_degree_short_of_the_tolerance_is_asked():
    tol = DJ.tolerance(FRIDGE)
    at = lambda v: AT.look(_inner(v), _row(FRIDGE))  # noqa: E731
    assert at(1.5708 - tol - DEG) is None                                  # asked
    assert at(1.5708 - tol + DEG)["part"] == "fridge_4c:door_joint"        # stands there
    assert at(1.7451) and at(0.0) is None and at(None) is None             # past it (run2: 100 deg), shut, unreadable
    down = dict(FRIDGE, target=-1.5708)                                    # a leaf that opens the other way round
    assert AT.look(_inner(-1.7), _row(down)) and AT.look(_inner(1.7), _row(down)) is None
    shut = dict(FRIDGE, target=0.0)
    assert AT.look(_inner(0.019), _row(shut)) and AT.look(_inner(DJ.SHUT_TOL_RAD + DEG), _row(shut)) is None and AT.look(_inner(-0.03), _row(shut)) is None


@pytest.mark.parametrize("v", [0.0, 0.5, 1.5, 1.5708 - 0.061, 1.52, 1.5708, 1.7451])
def test_what_is_left_out_is_what_the_judge_calls_begun_open(v):
    ctx = {"gesture": FRIDGE, "instrument": "fridge_4c", "door_v0": v}
    assert bool(DJ.check_door(_inner(v), ctx).get("began_open")) == DJ.stands_there(v, FRIDGE)


def test_valve():
    assert VJ.stands_there(4.9 * DEG, -1) and not VJ.stands_there(6.0 * DEG, -1)
    assert not VJ.stands_there(71.0 * DEG, 1) and VJ.stands_there(90.0 * DEG, 1) and not VJ.stands_there(None, 1)


def test_default_is_off_and_a_part_that_cannot_be_read_is_asked(monkeypatch):
    class Q:
        def submit(self, f, timeout=None):
            return f()
    port = types.SimpleNamespace(Q=Q(), _inner=lambda: _inner(1.7))
    monkeypatch.delenv("HOST2_ALREADY_THERE", raising=False)
    assert AT.ask(port, _row(FRIDGE)) is None
    monkeypatch.setenv("HOST2_ALREADY_THERE", "1")
    assert AT.ask(port, _row(FRIDGE)) and AT.ask(port, {"verb_class": "pick"}) is None
    port._inner = lambda: 1 / 0
    assert AT.ask(port, _row(FRIDGE)) is None


def test_a_storage_door_names_no_joint(monkeypatch, capsys):
    """Found on the simulator, 12-23: the fridge's step carries joint None; the first joint of that part is meant, as the session takes it."""
    class Q:
        def submit(self, f, timeout=None):
            return f()
    asked = []

    def value(_i, j):
        if not isinstance(j, str):
            raise TypeError("first argument must be string or compiled pattern")
        asked.append(j)
        return 1.7
    inner = types.SimpleNamespace(attach_gestures=lambda: types.SimpleNamespace(runner=types.SimpleNamespace(joint_value=value)))
    port = types.SimpleNamespace(Q=Q(), _inner=lambda: inner, _articulation=lambda _i: (types.SimpleNamespace(joint_names=["shelf_joint", "door_left_joint", "door_right_joint"]), "k"))
    monkeypatch.setenv("HOST2_ALREADY_THERE", "1")
    g = dict(FRIDGE, joint=None, part="door", key=None)
    assert AT.ask(port, _row(g))["part"] == "fridge_4c:door_left_joint" and asked == ["door_left_joint"]
    port._articulation = lambda _i: None
    assert AT.ask(port, _row(g)) is None                                    # nothing that moves is known: asked
    port._inner = lambda: 1 / 0
    assert AT.ask(port, _row(FRIDGE)) is None and "not read, so it is asked" in capsys.readouterr().out


def _drive(answer):
    """One door verb through the executor with a runner that answers so -> (result, executor, the row the trainer gets, whether the helper was called)."""
    rows, helped = [], []
    runner = types.SimpleNamespace(run=lambda spec, ctx: dict(answer), assist=lambda *a, **k: helped.append(1) or {"done": True}, near=None)
    ex = EX.LabTaskExecutor(runner=runner, on_fail="assist", on_verb=rows.append)
    ex.ex = types.SimpleNamespace(station="fridge_4c")
    ex.ahead = {"specs": [], "mirror": []}
    r = ex._run(types.SimpleNamespace(step=41, t_lab_s=0.0), {"verb": "instrument", "args": []}, [{"k": 41, "verb_class": "door", "verb": "instrument", "instruction": "Open the door of fridge_4c"}])
    return r, ex, rows[0], bool(helped)


def test_the_command_goes_on_and_nobody_is_paid():
    from rua.rl_lab import reward as RW

    r, ex, row, helped = _drive({"success": False, "code": "ALREADY_THERE", "by": "lab", "already": {"part": "fridge_4c:door_joint", "value": 1.7451}})
    assert r.ok and not helped and ex.failed is None and ex.assists["already_there"] == 1 and ex.assists["after_fail"] == 0
    assert row["assisted"] and row["because"] == "already there" and not row.get("reward")
    assert not RW.verb_of(dict(row, reward=[])).get("asked", False)


def test_a_try_that_fails_is_still_a_failed_try():
    r, ex, row, helped = _drive({"success": False, "code": "DOOR_SHORT"})
    assert r.ok and helped and ex.failed["code"] == "DOOR_SHORT" and ex.assists["after_fail"] == 1 and not row.get("assisted")


def test_the_runner_opens_no_session_for_it():
    c = types.SimpleNamespace(post=lambda path, body: {"ep": "e", "verb_class": "door", "already": {"part": "p", "value": 1.7}})
    h = LR.HostRunner(c, lambda start: pytest.fail("the model was asked"))
    h.ep, h.near = "e", None
    v = h.run({"k": 41, "verb_class": "door"}, None)
    assert v["already"] and v["code"] == "ALREADY_THERE" and not v["success"] and not v.get("infra")
