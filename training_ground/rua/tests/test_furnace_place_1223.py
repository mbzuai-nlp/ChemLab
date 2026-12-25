"""HOST2_FURNACE_PLACE_MM, the muffle furnace's place tolerance for a crucible (rua/host2/furnace_place.py).  No simulator."""
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import furnace_place as FP
from rua.isaac import tongs_rua as TG

R = 0.0225                                             # the crucible's rim: 45 mm across
TXM = NS(PLACE_TOL=(0.008, 0.004, 6.0), JAW_TOL_M=0.004, SET_GAP_M=0.001)
REST = (0.9035, 11.63, 1.185)                          # hearth_1 in lab 3 (run2's records)


@pytest.fixture()
def frame(monkeypatch):
    """The furnace in lab 3 as run2's records have it: its front toward +x of the world, hearth_1 at furnace (-0.065, V1)."""
    v1 = -0.060
    o = np.array([REST[0] + v1, REST[1] + 0.065, 0.9])             # furnace x (to the right, seen from the front) = world +y, furnace y (to the back) = world -x
    monkeypatch.setattr(FP, "frame", lambda inner: (o, np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])))
    monkeypatch.setitem(FP.STATE, "said", False)
    return v1


class Tongs:
    """As much of tongs_rua.TongsUse as wrap() and the read-out touch."""
    error = None
    readout = TG.TongsUse.readout
    verb, tg, cid, obj, r_v, ever_held, events, dropped_with_tool = "place", "tongs_1", "crucible_1", "crucible_1", R, False, [], False

    def __init__(self, pos, tilt=0.0, iid="nabertherm_l9"):
        self.pos, self.kit, self.TX, self.t_slot = list(pos), NS(instrument=iid), TXM, NS(rest_w=REST)
        me = self
        self.inner = NS(tongs_hold={}, holding=lambda: None, pose=lambda n: (me.pos, (0, 0, 0, 1)),
                        _tx_vessel_at=lambda obj, rest: {"off_mm": round(1e3 * float(np.hypot(me.pos[0] - rest[0], me.pos[1] - rest[1])), 1),
                                                         "dz_mm": round(1e3 * (me.pos[2] - rest[2]), 1), "tilt_deg": tilt})

    def tongs_state(self):
        return {"tongs": self.tg, "tongs_held": False, "tongs_docked": True, "tongs_off_dock_mm": 0.0}


def judged(monkeypatch, value, dx=0.0, dy=0.0, dz=0.0, tilt=0.0, iid="nabertherm_l9", cls="place"):
    if value is None:
        monkeypatch.delenv(FP.ENV, raising=False)
    else:
        monkeypatch.setenv(FP.ENV, str(value))
    t = Tongs((REST[0] + dx, REST[1] + dy, REST[2] + dz), tilt, iid)
    t = FP.wrap(NS(), t, cls)
    return t.readout({"success": True, "code": "OK"}), t


def test_the_default_changes_nothing(monkeypatch, frame):
    for v in (None, "8", "", "40", "x", "3"):                      # 40, x, 3: not approved values = 8
        r, t = judged(monkeypatch, v, dx=0.009)
        assert t.TX is TXM and "chamber" not in r and r["code"] == "MISPLACED" and not r["success"]
        r, t = judged(monkeypatch, v, dx=0.007)
        assert r["success"] and r["code"] == "OK"
    assert not FP.on()


def test_upright_inside_the_chamber_counts_up_to_the_setting(monkeypatch, frame):
    for off in (0.0, 0.008, 0.020, 0.024, 0.025):
        r, t = judged(monkeypatch, 25, dy=off)                     # toward the other crucible: nothing near
        assert r["success"] and r["code"] == "OK" and r["chamber"]["inside"], off
    r, t = judged(monkeypatch, 25, dy=0.027)
    assert not r["success"] and r["code"] == "MISPLACED"
    assert t.TX.PLACE_TOL == (0.025, 0.004, 6.0) and t.TX.JAW_TOL_M == 0.004      # every other name of the build's module as it was


def test_nothing_else_is_loosened(monkeypatch, frame):
    assert not judged(monkeypatch, 25, dy=0.015, tilt=6.1)[0]["success"]           # the build's tilt
    assert not judged(monkeypatch, 25, dy=0.015, dz=0.0041)[0]["success"]          # the build's height: it stands on the floor
    assert not judged(monkeypatch, 25, dy=0.015, dz=-0.025)[0]["success"]          # on the frame in front of the floor
    r, t = judged(monkeypatch, 25, dy=0.015, iid="malvern_leneo")                  # another furnace: its own 8 mm
    assert t.TX is TXM and not r["success"]
    r, t = judged(monkeypatch, 25, dy=0.015, cls="pick")                           # a pick is never wrapped
    assert t.TX is TXM


def test_further_than_8_mm_only_wholly_inside(monkeypatch, frame):
    v1 = frame
    wall = 0.115 - 0.065 - R                                       # the rim's way to the left wall from hearth_1: 27.5 mm
    edge = (v1 - R) - (-0.150)                                     # ... and to the floor's front edge
    r, _ = judged(monkeypatch, 25, dy=-0.020)                      # world -y = furnace -x: toward the left wall, 7.5 mm left
    assert r["success"] and r["chamber"]["least_at"] == "left wall" and r["chamber"]["least_mm"] == pytest.approx(1e3 * (wall - 0.020), abs=0.11)
    m = FP.margins(-0.065, v1, R)
    assert m["to"]["left wall"] == pytest.approx(wall) and m["to"][FP.FRONT] == pytest.approx(edge)
    # a wider vessel at the same 20 mm: its rim would be in the wall
    monkeypatch.setattr(Tongs, "r_v", 0.031)
    r, _ = judged(monkeypatch, 25, dy=-0.020)
    assert not r["success"] and r["code"] == "MISPLACED" and not r["chamber"]["inside"] and r["own_code"] == "MISPLACED"
    monkeypatch.setattr(Tongs, "r_v", R)
    assert judged(monkeypatch, 25, dy=-0.0205)[0]["success"] and not judged(monkeypatch, 25, dy=-0.0215)[0]["success"]     # the tongs' bar: 7 mm stay free at the wall
    monkeypatch.setattr(Tongs, "r_v", 0.031)
    r, _ = judged(monkeypatch, 25, dy=-0.007)                      # within the old 8 mm: as before, whatever the walls
    assert r["success"]


def test_allowed_is_the_whole_rule():
    assert FP.allowed(8.0, None, 25) and FP.allowed(0.0, -1.0, 25)                 # the old number needs no chamber
    assert FP.allowed(25.0, FP.CLEAR_M, 25) and not FP.allowed(25.1, 0.05, 25)
    assert not FP.allowed(12.0, FP.CLEAR_M - 1e-4, 25) and not FP.allowed(12.0, None, 25)


def test_the_texts_say_the_number_that_judges(monkeypatch, frame):
    monkeypatch.setenv(FP.ENV, "25")
    t = FP.wrap(NS(), Tongs(REST), "place")
    sess = NS(tongs=t)
    (line,) = FP.lines(sess, "crucible_1")
    assert "Further than 8 mm" in line and "230 mm wide and 240 mm deep" in line and "mm from the left wall" in line and "45 mm across" in line
    assert not any(w in line for w in ("move", "hand", "should", "first"))        # a fact, no recipe
    assert FP.now_word(sess, 7.0) is None and FP.now_word(sess, 26.0) is None and FP.now_word(sess, 20.0) is None   # (the vessel stands on the rest point)
    t.pos[1] = REST[1] - 0.027                                     # 27 mm toward the left wall: the rim 0.5 mm from it
    assert "from left wall (7 mm asked)" in FP.now_word(sess, 20.0)
    monkeypatch.setenv(FP.ENV, "8")
    assert FP.lines(NS(tongs=Tongs(REST)), "crucible_1") == [] and FP.now_word(NS(tongs=Tongs(REST)), 20.0) is None
    src = {p: (Path(FP.__file__).parents[1] / p).read_text() for p in ("skills/_facts.py", "skills/_now.py", "skills/place/reward.py", "skills/place/scene.py")}
    assert "tg.PLACE_TOL" in src["skills/_facts.py"] and "_FP.lines(sess, cid)" in src["skills/_facts.py"]      # the start facts: the number and the chamber rule
    assert "tx.PLACE_TOL" in src["skills/_now.py"] and "_FP.now_word" in src["skills/_now.py"]                  # the live line
    assert "slot.PLACE_TOL[:2]" in src["skills/place/reward.py"] and '"stands_inside"' in src["skills/place/reward.py"]   # the reward ladder
    assert "_FP.wrap(sess, sess.tongs, cls, plan)" in src["skills/place/scene.py"]                                # the judge


def test_live_line_and_reward_take_the_judges_lean(monkeypatch, frame):
    """with the setting above 8 the live line and the reward say the furnace judge's 6 deg of lean, not the location rule's 15."""
    monkeypatch.setenv(FP.ENV, "25")
    t = FP.wrap(NS(), Tongs(REST), "place")
    assert t.TX.LEAN_DEG == TXM.PLACE_TOL[2] == 6.0 and FP.lean_deg(NS(tongs=t)) == 6.0
    r, _t = judged(monkeypatch, "25", dx=0.010, tilt=7.0)                              # the judge itself: 7 deg is not placed, with or without the setting
    assert r["code"] == "MISPLACED"
    monkeypatch.setenv(FP.ENV, "8")
    t8 = FP.wrap(NS(), Tongs(REST), "place")
    assert FP.lean_deg(NS(tongs=t8)) is None and not hasattr(t8.TX, "LEAN_DEG")        # setting at 8: the 15 deg as before
    assert FP.lean_deg(NS(tongs=None)) is None and FP.lean_deg(NS()) is None
    src = {p: (Path(FP.__file__).parents[1] / p).read_text() for p in ("skills/_now.py", "skills/place/reward.py")}
    assert "_FP.lean_deg(sess) or UPRIGHT_DEG" in src["skills/_now.py"]
    rw = src["skills/place/reward.py"]
    assert 'lean = float(getattr(slot, "LEAN_DEG", None) or UPRIGHT_DEG)' in rw and "(off - lean) / (LEANS_DEG - lean)" in rw and "falls = RW.clip((off - lean) / lean)" in rw
    assert rw.count("UPRIGHT_DEG") == 2                                                 # its definition and the fall-back: no other use left beside the place's own number
