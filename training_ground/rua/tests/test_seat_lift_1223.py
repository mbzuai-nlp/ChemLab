"""HOST2_SEAT_LIFT (rua/host2/seat_lift.py) on the lab's own slot rule (attachments.SlotAttach of the build), without a simulator: the small scene of
test_rest_skip_1219.  Off: a thing that a hand is lifting out is written back upright at the first step without a grip.  On: only when no finger touches it any more; setting down
is the same, write by write."""
import importlib.util
import math
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve()
_T = next(p for p in (HERE.parent, Path(os.environ.get("RUA_LIVE", "/nonexistent")) / "rua/tests") if (p / "test_rest_skip_1219.py").exists())
sys.path.insert(0, str(_T.parents[1]))


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


RS = _load("rest_skip_rig", _T / "test_rest_skip_1219.py")
_f = next(p for p in (HERE.parents[1] / "host2/seat_lift.py", HERE.parents[1] / "rua_host2/seat_lift.py") if p.exists())
SL = _load("seat_lift_under_test", _f)
HOLE, TILT4 = 7, [math.sin(math.radians(2)), 0.0, 0.0, math.cos(math.radians(2))]          # item 7 starts in the hole of instrument 1


@pytest.fixture(autouse=True)
def _clean():
    yield
    for k in [k for k in sys.modules if k.startswith("lab_rs_")]:
        del sys.modules[k]


def _run(switch, script, steps, monkeypatch, item=HOLE, rule=1):
    """script(t, body) -> (gripped, touched) at step t, after it has moved the thing.  Returns [(attached, z above the seat in mm, tilt deg, was it written)]."""
    monkeypatch.setenv("HOST2_SEAT_LIFT", "1" if switch else "0")
    A, _, _ = RS._lab(RS.NEW, "lab_rs_seatlift")
    env, inst, items, rules = RS._slot_world(A, 1, grasp_hold_only=True)
    sa, body, now = rules[rule], items[item], {"grip": False, "touch": False}
    name = f"item{item}"
    i = list(sa.object_names).index(name)
    orig = sa._held
    ses = types.SimpleNamespace(bs=types.SimpleNamespace(_finger_on=lambda s, n: {"thumb": 1.0 if now["touch"] and n == name else 0.0}, touching=lambda s: []),
                                ad=types.SimpleNamespace(hands=lambda bs: ("left", "right")))
    lift = SL.hook(ses, sa, list(sa.object_names), 0)
    assert (lift is not None) == bool(switch)

    def held():                                                    # as session._bridge_slots builds it
        h = orig().clone()
        g = {name} if now["grip"] else set()
        if g:
            h[0, i] = True
        return lift(h, g) if lift is not None else h

    sa._held = held
    out = []
    for t in range(steps):
        now["grip"], now["touch"] = script(t, body)
        k = len(body.writes)
        sa.step()
        q = body.pose[0, 3:7].tolist()
        out.append((int(sa.attached[0, i]), round(1e3 * (float(body.pose[0, 2]) - 1.02), 3), round(math.degrees(2 * math.asin(min(1.0, math.hypot(q[0], q[1])))), 2),
                    len(body.writes) > k))
    return out


def _put(b, up_mm=0.0, q=(0.0, 0.0, 0.0, 1.0), x=2.0, v=0.05):
    b.pose[:, :3] = torch.tensor([x, 0.0, 1.02 + 1e-3 * up_mm])
    b.pose[:, 3:7] = torch.tensor(list(q))
    b.vel[:] = 0.0
    b.vel[:, 2] = v


def _slow_lift(t, b):
    """gripped at step 3, raised 1 mm a step and leaning 4 deg; the grip does not read at steps 6 and 8, one finger still presses; gripped to the end"""
    if t < 3:
        return False, False
    if t == 3:
        return True, True
    _put(b, float(t - 3), TILT4)
    return t not in (6, 8), True


def test_off_a_slow_lift_is_undone_by_one_step_without_a_grip(monkeypatch):
    r = _run(False, _slow_lift, 9, monkeypatch)
    assert r[2][0] == 0 and r[3][0] == -1                          # seated; let go when gripped
    assert r[5][1:3] == (2.0, 4.0) and not r[5][3]
    assert r[6] == (0, 0.0, 0.0, True) and r[8] == (0, 0.0, 0.0, True)      # 3 mm (5 mm) up and leaning: written upright onto the seat


def test_on_the_same_lift_goes_on(monkeypatch):
    r = _run(True, _slow_lift, 9, monkeypatch)
    assert r[3][0] == -1
    assert [x[0] for x in r[3:]] == [-1] * 6 and not any(x[3] for x in r[4:])
    assert r[6][1:3] == (3.0, 4.0) and r[8][1:3] == (5.0, 4.0)


def test_on_the_seat_takes_it_when_the_hand_is_off(monkeypatch):
    def s(t, b):
        if t < 3:
            return False, False
        if t < 6:
            _put(b, 2.0, TILT4)
            return True, True
        return False, t < 9                                        # a finger leans on it up to step 8
    r = _run(True, s, 14, monkeypatch)
    n = SL.REST_STEPS
    assert [x[0] for x in r[3:8 + n]] == [-1] * (5 + n)
    assert r[8 + n] == (0, 0.0, 0.0, True)                         # then the lab's own rule, as ever


@pytest.mark.parametrize("from_seat", [False, True])
def test_setting_down_is_the_same(monkeypatch, from_seat):
    """carried in from elsewhere, or lifted out of this seat, away and back: with a finger still on it, the seat takes it at the first step without a grip, switch on or off"""
    def s(t, b):
        if not from_seat and t == 0:
            _put(b, 200.0)
        if t < 2:
            return False, False
        if t == 2:
            return True, True
        if t < 8:
            _put(b, 60.0 if t < 7 else 3.0, TILT4)
            return True, True
        return False, True
    a, b = _run(False, s, 11, monkeypatch), _run(True, s, 11, monkeypatch)
    assert a == b and a[7][0] == -1 and a[8] == (0, 0.0, 0.0, True)


def test_an_open_surface_is_left_alone(monkeypatch):
    """item 6 stands on a surface seat of instrument 0: that rule asks for rest, the switch does nothing there"""
    def s(t, b):
        return 3 <= t < 6, 3 <= t < 9
    a, b = _run(False, s, 14, monkeypatch, item=6, rule=0), _run(True, s, 14, monkeypatch, item=6, rule=0)
    assert a == b


def test_two_fingers_against_each_other_are_a_touch():
    class B:
        def _finger_on(self, s, n):
            return {"thumb": 2.0, "index": 0.0, "middle": 0.0} if s == "right" else {"thumb": 0.0}

        def touching(self, s):
            return []                                              # the sum of the hand's forces: near zero in a pinch
    assert SL.finger_touch(B(), ("left", "right"), "x") and not SL.finger_touch(B(), ("left",), "x")
    assert not SL.finger_touch(object(), ("left",), "x")
