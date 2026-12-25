"""HOST2_ON_ITS_OWN (a container that leans on a hand does not stand on its own: LEANS) and HOST2_HELD_AT_END=2 (the pick's last reading itself is a grip).
The cases are run5's: slot 57 k 43 (styrene, 11.6 deg), slot 53 k 213 (methanol, 7.1), slot 17 k 148 (swirl, 5.9), exam 2 slot 55 k 31 (a vial set down, 14.7).  No simulator."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rua.skills import _in_hand as IH
from rua.skills import _now as NW
from rua.skills import _on_its_own as OO
from rua.skills.recap import judge as RJ
from rua.skills.swirl import judge as SJ
from rua.skills.uncap import judge as UJ
from rua.tests.test_uncap_touch_1223 import sess

ROOT = Path(__file__).resolve().parents[2]


class Session:
    """What gives a scene its hand_grips (rua/host2/session.py _bridge): the hands are found through it, with or without a hold watch of the step (run5: only a pick and a place have one)."""

    def __init__(self, touch):
        s = sess()
        self.ad, self.bs = s.ad, s.bs
        self.ad.n = touch

    def grips(self) -> set:
        return set()


def scene(tilt, touch=None, cap=False, **k):
    if touch is not None:
        k["hand_grips"] = Session(touch).grips
    return types.SimpleNamespace(tilt_deg=lambda q: tilt, pose=lambda n: ([0.0, 0.0, 1.0], [0, 0, 0, 1.0]), cap_on=lambda n: cap, held=lambda n: False, scene=types.SimpleNamespace(assets={"b": "x"}), **k)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(OO, "ON", True)
    monkeypatch.setattr(OO, "by_itself", lambda inner, n: True)


@pytest.mark.parametrize("tilt, touch, leans", [
    (11.6, {"left": 2.0}, True),                # run5 s57 k43
    (7.1, {"left": 0.004}, True),               # a light push is enough to hold a small vial
    (5.0, {"left": 2.0}, False),                # up to 5 deg it stands
    (0.0, {"left": 2.0}, False),                # upright, a finger beside it
    (7.1, {}, False),                           # no hand on it: whatever it leans on, it is not the robot
    (7.1, {"left": 0.0004}, False),             # less than any contact reads
])
def test_what_leans_on_a_hand(on, tilt, touch, leans):
    u = OO.held_up(scene(tilt, touch), "b")
    assert bool(u) is leans
    if leans:
        assert u["hand"] == "left" and u["deg"] == tilt


def test_not_asked(on, monkeypatch):
    pushed = {"left": 2.0}
    assert OO.held_up(scene(9.0), "b") is None                            # no session's hands in this scene
    assert OO.held_up(scene(9.0, pushed), "b", turned=True) is None       # the lab wants it turned there
    monkeypatch.setattr(OO, "by_itself", lambda inner, n: False)
    assert OO.held_up(scene(9.0, pushed), "b") is None                    # a tube leans by its holder's play
    monkeypatch.setattr(OO, "by_itself", lambda inner, n: 1 / 0)
    assert OO.held_up(scene(9.0, pushed), "b") is None                    # a scene that cannot say: the older rule


def test_off_changes_nothing(monkeypatch):
    monkeypatch.setattr(OO, "ON", False)
    assert OO.held_up(scene(20.0, {"left": 2.0}), "b") is None


def test_the_session_gives_the_scene_a_bound_method():
    src = (ROOT / "rua" / "host2" / "session.py").read_text()
    assert "inner.hand_grips = self._body_grips" in src                   # body_of() reads its __self__; shown live 12-24 12:15 (left hand, 5.6 N, 11.1 deg)


def judged(monkeypatch, J, tilt, touch):
    monkeypatch.setattr(J, "scene_name", lambda inner, cid: "b")
    monkeypatch.setattr(J, "turned_here", lambda *a: True)
    uncap = J is UJ
    monkeypatch.setattr(J, "_cap_state", lambda inner, n: {"cap_on": not uncap, "cap_body": "b_cap", "cap_xyz": [0.3, 0.0, 0.9], "cap_gripped": False, "cap_twist_deg": 0.0})
    monkeypatch.setattr(J, "_container_kept", lambda inner, n, ctx: {"where": {}, "where_text": "", "tilt_deg": tilt, "moved": False, "held": False})
    if uncap:
        from rua.isaac import observe as OB
        monkeypatch.setattr(OB, "finger_width", lambda inner: 0.12)
        monkeypatch.setattr(J, "cap_on_mouth", lambda inner, n: False)
        monkeypatch.setattr(J, "UNCAP_SPILL", False)
    else:
        monkeypatch.setattr(J, "still_in_hand", lambda *a, **k: False)
    return J.check(scene(tilt, touch, cap=not uncap), {"container": "b", "tcp_world": [0.0, 0.0, 1.0], "tcp_hand": "left"})


@pytest.mark.parametrize("J", [UJ, RJ])
def test_uncap_and_recap(on, monkeypatch, J):
    r = judged(monkeypatch, J, 7.1, {"left": 1.5})
    assert not r["success"] and r["code"] == "LEANS" and "7.1 deg against the left hand" in r["message"] and r["progress"] < 1.0
    assert judged(monkeypatch, J, 0.1, {"left": 1.5})["success"]
    assert judged(monkeypatch, J, 7.1, {})["success"]
    monkeypatch.setattr(OO, "ON", False)
    r = judged(monkeypatch, J, 7.1, {"left": 1.5})
    assert r["success"] and "message" not in r


def test_swirl(on, monkeypatch):
    monkeypatch.setattr(SJ, "still_in_hand", lambda *a, **k: False)
    for touch, ok in (({"right": 0.8}, False), ({}, True)):
        w = SJ.SwirlWatch(scene(5.9, touch), "b", False, rest_xy=(0.0, 0.0))
        w.best_deg, w.turn_deg, w.best_round, w.xs, w.ys = 900.0, 900.0, 900.0, [0.0, 0.05], [0.0, 0.05]
        r = w.readout({})
        assert r["success"] is ok and r["code"] == ("OK" if ok else "LEANS")


def test_the_live_line_says_the_hand(monkeypatch):
    d = {"tilt": 11.6, "how": "up", "on": "at hood_pad:P1", "side_mm": 0.4, "gap_mm": 0.0}
    assert NW._stands(d) == "stands tilted 12 deg at hood_pad:P1"
    assert NW._stands(dict(d, leans_on={"deg": 11.6, "hand": "left", "n": 2.04})) == "stands tilted 12 deg at hood_pad:P1, the left hand against it (2 N)"


def test_the_hand_is_named_before_it_counts(on):
    """the line names the hand from where it stops saying "stands upright"; the judge's 5 deg stay."""
    s = scene(4.2, {"left": 1.0})
    assert OO.held_up(s, "b") is None and OO.held_up(s, "b", least=OO.NAMED_DEG)["hand"] == "left"
    assert OO.held_up(scene(2.9, {"left": 1.0}), "b", least=OO.NAMED_DEG) is None and OO.NAMED_DEG < OO.LEAN_DEG


def test_the_last_reading_is_a_grip(monkeypatch):
    s = types.SimpleNamespace(grip=False)
    w = IH.HoldWatch.__new__(IH.HoldWatch)
    w._read, w._at, w.rows = lambda: (s.grip, s.grip, True), lambda: [0.0, 0.0, 1.0], [(0.1 * i, True, True, True, 1.0) for i in range(5)]
    monkeypatch.setattr(IH, "STRICT", False)
    assert w._kept()                                    # 1: three readings of grace
    monkeypatch.setattr(IH, "STRICT", True)
    assert not w._kept()
    s.grip = True
    assert w._kept()


def test_the_texts_say_it_only_with_the_switch():
    code = ("import json; from rua.skills import _in_hand as I, _on_its_own as O; from rua.host2 import manual as M; from rua.skills import uncap, recap, place, swirl, pipette, scrape\n"
            "print(json.dumps([I.STRICT, O.RULE, [('LEANS' in p.PACK.codes, O.RULE != '' and O.RULE in p.PACK.success) for p in (uncap, recap, place, swirl)], [O.FELL in p.PACK.codes and O.RULE_FROM != '' and O.RULE_FROM in p.PACK.success for p in (pipette, scrape)],"
            " [M.success_short(c, None).count('stands on its own') if c != 'swirl' else 0 for c in ('uncap', 'recap', 'place')],"
            " [M.success_short(c, None).count('The container it takes from stands at the end') for c in ('pipette', 'scrape')]]))")
    out = {}
    for v in ("0", "1"):
        env = dict(os.environ, HOST2_ON_ITS_OWN=v, HOST2_HELD_STEADY="1", HOST2_HELD_STEADY_ALL="1", HOST2_HELD_AT_END="2" if v == "1" else "1", PYTHONPATH=str(ROOT))
        r = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        out[v] = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["0"] == [False, "", [[False, False]] * 4, [False, False], [0, 0, 0], [0, 0]]
    assert out["1"][0] is True and "more than 5 deg with a hand against it" in out["1"][1] and out["1"][2] == [[True, True]] * 4 and out["1"][3] == [True, True] and out["1"][4] == [1, 1, 1] and out["1"][5] == [1, 1]


@pytest.mark.parametrize("pack", ["pipette", "scrape"])
def test_the_container_it_takes_from_stands(monkeypatch, pack):
    """run5 slot 7 k 14: the open bottle lies on its side beside the stand, the load is delivered, the tool is back"""
    import importlib

    from rua.isaac import checks as CH
    J = importlib.import_module(f"rua.skills.{pack}.judge")
    tilt = {"b": 88.0}
    inner = types.SimpleNamespace(tilt_deg=lambda q: tilt["b"], pose=lambda n: ([0.0, 0.0, 1.0], [0, 0, 0, 1.0]),
                                  env=types.SimpleNamespace(scene={"b": 1}), scene=types.SimpleNamespace(containers={}, assets={}))
    monkeypatch.setattr(CH, "scene_name", lambda i, cid: "b" if cid == "bottle" else "vessel_of_an_instrument")
    done = {"success": True, "code": "OK", "progress": 1.0}
    ctx = {"tooluse": types.SimpleNamespace(readout=lambda end: dict(done)), "container": "bottle"}
    monkeypatch.setattr(OO, "ON", False)
    assert J.check(inner, ctx) == done
    monkeypatch.setattr(OO, "ON", True)
    r = J.check(inner, ctx)
    assert not r["success"] and r["code"] == "TIPPED" and "leans 88 deg" in r["message"] and r["progress"] == 0.9
    assert J.check(inner, dict(ctx, container="parr_vessel")) == done          # an instrument's own vessel: not a body of its own here
    tilt["b"] = 12.0
    assert J.check(inner, ctx) == done
    done.update(success=False, code="STROKES_SHORT", progress=0.4)
    tilt["b"] = 88.0
    assert J.check(inner, ctx) == done                                          # it only takes a done away
