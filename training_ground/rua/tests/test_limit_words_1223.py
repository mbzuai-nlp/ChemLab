"""HOST2_LIMIT_WORDS=1: a number told beside its limit never reads as kept while the judge says it is not (exam 12-23, Parr k 99: "turned 72 of 72 deg" was 71.6)."""
import math

import pytest

from rua.skills import _now as N

KNOB = {"name": "adjusting knob of cyl_h2_1", "asked": 72.0, "ccw": True, "seen": "from its front", "at": None}


def _on(mp, v):
    mp.setenv("HOST2_LIMIT_WORDS", v)


def test_the_exam_s_72_of_72(monkeypatch):
    d = dict(KNOB, turned=0.994 * 72.0, ok=False)                        # the record's progress
    _on(monkeypatch, "0")
    assert "turned 72 of 72 deg" in N._t_turn(d)
    _on(monkeypatch, "1")
    assert "turned 71.5 of 72 deg" in N._t_turn(d)
    assert "turned 72 of 72 deg" in N._t_turn(dict(d, turned=72.1, ok=True)) and "turned 68 of 72 deg" in N._t_turn(dict(d, turned=68.1))
    assert "turned 71.9 of 72 deg" in N._t_turn(dict(d, turned=72.0, ok=False))       # rounded in the record, short for the judge


def test_a_wheel_to_be_shut(monkeypatch):
    d = {"name": "handwheel", "turned": 80.0, "asked": 80.0, "ccw": False, "stands": 5.04, "shut": 5.0, "ok": False, "at": None}
    _on(monkeypatch, "0")
    assert "stands at 5 deg" in N._t_turn(d)
    _on(monkeypatch, "1")
    assert "stands at 5.1 deg" in N._t_turn(d) and "stands at 4.9 deg" in N._t_turn(dict(d, stands=4.9, ok=True))


@pytest.mark.parametrize("deg,shown", [(86.55, None), (93.45, None)])
def test_a_door_just_outside_its_tolerance(monkeypatch, deg, shown):
    r = math.radians
    d = {"name": "door", "slides": False, "value": r(deg), "asked": r(90.0), "tol": 0.06}
    _on(monkeypatch, "1")
    t = N._t_joint(d)
    v, a, tol = float(t.split("now at ")[1].split()[0]), float(t.split("asked ")[1].split()[0]), float(t.split("tolerance ")[1].split()[0])
    assert (abs(v - a) <= tol) is (abs(d["value"] - d["asked"]) <= 0.06), t
    _on(monkeypatch, "0")
    assert "now at 87 deg (asked 90 deg" in N._t_joint(d) or "now at 93 deg (asked 90 deg" in N._t_joint(d)


def test_every_angle_round_a_door_s_goal(monkeypatch):
    _on(monkeypatch, "1")
    for asked, tol in ((1.562, 0.06), (1.571, 0.06), (0.0, 0.02), (0.6, 0.06)):
        for k in range(-300, 301):
            v = asked + k * 0.0005
            a, b = N.told_near(v, asked, tol, 180.0 / math.pi)
            t = float(f"{tol * 180 / math.pi:.{0 if tol * 180 / math.pi >= 2.0 else 1}f}")
            if abs(v - asked) > tol:
                assert abs(float(a) - float(b)) > t, (a, b, t)


def test_held_swirled_poured_docked(monkeypatch):
    _on(monkeypatch, "1")
    p = {"name": "panel", "keys": ["on"], "down": [], "wrong": [], "hold_s": {"on": 3.0}, "held_s": {"on": 2.96}}
    assert "held 2.9 of 3 s" in N._t_press(p) and "held 3 of 3 s" in N._t_press(dict(p, down=["on"], held_s={"on": 3.01}))
    s = {"name": "f", "rounds": 1.97, "rounds_asked": 2.0, "span_mm": 9.97, "span_asked_mm": 10.0, "max_tilt": 20.2, "tilt_limit": 20.0, "tilt": 0.0, "how": "standing"}
    t = N._t_swirl(s)
    assert "1.9 of 2 rounds" in t and "path 9.9 mm" in t and "tilt 20.2 deg" in t
    q = {"name": "a", "to": "b", "into_ml": 4.66, "asked_ml": 5.0, "band_ml": 0.3, "spilled_ml": 0.104, "drop_ml": 0.1, "tilt": 10.0}
    t = N._t_pour(q)
    assert t.startswith("4.6 of 5 mL") and "0.2 mL spilled" in t
    assert N._t_pour(dict(q, into_ml=5.34)).startswith("5.4 of 5 mL") and N._t_pour(dict(q, into_ml=4.96)).startswith("5 of 5 mL")
    _on(monkeypatch, "0")
    assert N._t_pour(q).startswith("4.7 of 5 mL") and "0.1 mL spilled" in N._t_pour(q) and "2 of 2 rounds" in N._t_swirl(s) and "held 3 of 3 s" in N._t_press(p)


def test_told_never_reads_as_kept(monkeypatch):
    _on(monkeypatch, "1")
    for lim in (2.0, 7.0, 10.0, 25.0, 72.0):
        for k in range(1, 300):
            assert float(N.told(lim - k * 0.004, lim)) < lim and float(N.told(lim + k * 0.004, lim, True)) > lim
    _on(monkeypatch, "0")
    assert N.told(71.6, 72.0) == N.num(71.6) == "72"


# ---------------------------------------------------------------- the limit as told is accepted (rua/bodies/_twohand/contract.py)
@pytest.mark.parametrize("body", ["unitree_g1d_dex3", "unitree_h2plus"])
def test_the_limit_told_is_a_number_that_is_taken(monkeypatch, body):
    import importlib

    from rua.bodies._twohand import contract as C
    S = importlib.import_module(f"rua.bodies.{body}.spec").SPEC

    def go(h, j, x):
        return C.validate_action({"control": "fingers", "hand": h, "q": {j: x}}, S)["q"][j]
    met = 0
    for h, joints in S.finger_joints.items():
        for j, (lo, hi) in joints.items():
            for x, true in ((float(f"{lo:g}"), lo), (float(f"{hi:g}"), hi), (float(f"{lo:.3f}"), lo), (float(f"{hi:.3f}"), hi)):
                monkeypatch.setenv("HOST2_LIMIT_WORDS", "1")
                assert lo <= go(h, j, x) <= hi and (lo <= x <= hi or go(h, j, x) == true)
                monkeypatch.setenv("HOST2_LIMIT_WORDS", "0")
                if not lo - 1e-9 <= x <= hi + 1e-9:
                    met += 1
                    with pytest.raises(C.ContractError):
                        go(h, j, x)
            for v in ("0", "1"):                                                    # past it is refused as before
                monkeypatch.setenv("HOST2_LIMIT_WORDS", v)
                for x in (hi + 0.002, lo - 0.002, float("nan")):
                    with pytest.raises(C.ContractError):
                        go(h, j, x)
    assert met > 0


def test_every_told_range_takes_its_ends(monkeypatch):
    from rua.bodies._twohand import contract as C
    monkeypatch.setenv("HOST2_LIMIT_WORDS", "1")
    for lo, hi in ((-math.pi / 3, math.pi / 2), (0.1234567, 0.7654321), (1e-4, 0.06), (-180.0, 180.0)):
        for x, true in ((float(f"{lo:g}"), lo), (float(f"{hi:g}"), hi)):
            assert lo <= C._num("x", x, lo, hi) <= hi and abs(C._num("x", x, lo, hi) - true) <= 1e-6
            C._xyz("p", [x, x, x], [(lo, hi)] * 3)
    monkeypatch.setenv("HOST2_LIMIT_WORDS", "0")
    with pytest.raises(C.ContractError):
        C._num("x", 1.5708, 0.0, math.pi / 2)
