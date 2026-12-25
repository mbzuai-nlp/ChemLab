"""the moves of the acetanilide campaign that the text world gives to "the lab's person" (the flask with its reflux tube into and
out of the Mya 4) as verbs of the hand: HOST2_HAND_PARTS=2, and the glass fitted on a vessel that goes with it (rua/host2/room/fitted.py).  Offline."""
import json
import types
from pathlib import Path

import numpy as np

from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.host2.labtask import assist as AS
from rua.host2.labtask import expand as EXP
from rua.host2.room import fitted as FI
from rua.tests.test_picks_1222 import _session

ROOT = Path(__file__).resolve().parents[2]
TASK = "l6_lab1_acetanilide_campaign"
FLASK = "labware.radleys_rr99070_rbf_50ml"


def test_the_setting_is_a_level():
    assert [(EXP.hand_parts_on(v), EXP.hand_moves_on(v)) for v in ("0", "1", "2")] == [(False, False), (True, False), (True, True)]
    assert {k[1] for k in EXP.HAND_MOVES} == {"radleys_mya4"} and all("p. 69" in v["real"] or "as person-load" in v["real"] for v in EXP.HAND_MOVES.values())


def test_the_three_moves_are_picks_and_places_of_the_hand():
    from rua.rl_lab import fleet as FL

    f = FL.verbs_file(TASK, {"HOST2_HAND_PARTS": "2"})
    assert f.name == "lab1_acetanilide_parts2_verbs.json"
    one = FL.verbs_file(TASK, {"HOST2_HAND_PARTS": "1"})
    two = json.loads(f.read_text())
    assert two["person_steps"] == [] and len(json.loads(one.read_text())["person_steps"]) == 3
    L = FL.verb_list(TASK, f)
    of = {v["command"] for v in L if v["key"].endswith("|Place rbf_50ml_1 at radleys_mya4:zone_3.") or v["key"].endswith("|Pick up rbf_50ml_1.")}
    moves = [[v["key"].split("|")[1] for v in L if v["command"] == c and v["verb_class"] != "base"] for c in sorted(of)]
    assert ["Pick up rbf_50ml_1.", "Place rbf_50ml_1 at hood_pad:R1."] in moves and ["Pick up rbf_50ml_1.", "Place rbf_50ml_1 at radleys_mya4:zone_3."] in moves \
        and ["Pick up rbf_50ml_1.", "Place rbf_50ml_1 at ice_bath:A."] in moves, moves
    assert len(L) == len(FL.verb_list(TASK, one)) + 11


class _Exec:
    def __init__(self):
        self.scene = types.SimpleNamespace(containers={"f1": "flask", "t1": "tube"})
        self.seat = types.SimpleNamespace(object_names=["tube"], slot_names=["joint"], attached=np.array([[0]]))

    def P(self, key):
        return self.seat if key == "flask/SlotAttach" else None

    def _candidate_targets(self, obj):
        T = types.SimpleNamespace
        return [T(kind="pad", scene_obj="pad", holder_seat=None, world_loc={"place": "pad"}, key="pad:1"), T(kind="seat", scene_obj="flask", holder_seat="joint", world_loc={"on": "flask"}, key="flask:top")]

    def where(self, obj):
        return None, "elsewhere", {"tilt_deg": 1.0}


def test_a_screwed_on_tube_is_where_its_flask_is():
    class Ex(_Exec):
        pass

    class Body:
        fitted = staticmethod(lambda name: ())
    ex, bs = Ex(), Body()
    assert FI.install(ex, bs) == {"where": True, "body": "Body"}
    w = ex.where
    FI.install(ex, bs)
    assert ex.where is w                                                       # a second open wraps nothing twice
    assert ex.where("tube") == ({"on": "flask"}, "flask:top", {"tilt_deg": 1.0}) and bs.fitted("flask") == ("tube",)
    ex.seat.attached[0, 0] = -1                                                # off its thread it is a thing of its own again
    assert ex.where("tube")[0] is None and bs.fitted("flask") == ()
    assert _Exec.where(ex, "tube")[1] == "elsewhere"


def test_no_fitted_glass_unless_the_room_says_so():
    assert SM.Session.fitted("flask") == ()


# measured on the flask out of zone 3 (slot 88): thumb and middle on the neck, index on the tube's connecting cap, the tube passes the index' 9.6 N on
ON = {(1, "flask"): (0, 15.5, 0), (3, "flask"): (0, -5.9, 0), (2, "tube"): (0, -9.6, 0)}


def test_a_flask_in_the_air_with_a_finger_on_its_tube_is_held(monkeypatch):
    s = _session(["flask", "tube"], ON, {"flask": (0, 9.6, 0), "tube": (0, -9.6, 0)})
    assert s._holding_now("left") is None                                      # a loose tube: 9.6 N of something else on the flask
    monkeypatch.setattr(SM.Session, "fitted", staticmethod(lambda n: ("tube",) if n == "flask" else ()))
    assert s._holding_now("left") == "flask" and s._gripped_now("left") == "flask"
    assert float(np.linalg.norm(s.ext_force("left", held="flask"))) < 1e-6    # what the two press on each other is inside what the hand holds
    s = _session(["flask", "tube"], ON, {"flask": (0, 9.6, 5.0), "tube": (0, -9.6, 0)})
    assert s._holding_now("left") is None                                      # and one that still stands is still not held


def test_a_hand_on_the_flask_and_harder_on_its_tube_grips_the_flask(monkeypatch):
    on = {(1, "flask"): (0, 2.0, 0), (3, "flask"): (0, -2.0, 0), (1, "tube"): (0, 9.0, 0), (2, "tube"): (0, -9.0, 0)}
    s = _session(["flask", "tube"], on, {})
    assert s._gripped_now("left") == "tube"
    monkeypatch.setattr(SM.Session, "fitted", staticmethod(lambda n: ("tube",) if n == "flask" else ()))
    assert s._gripped_now("left") == "flask"
    s = _session(["flask", "tube"], {(1, "tube"): (0, 9.0, 0), (2, "tube"): (0, -9.0, 0)}, {})
    assert s._gripped_now("left") == "tube"                                    # a hand on the tube alone takes the tube


def test_grips_with_the_tube_on_are_their_own():
    g = {"id": "a", "kinds": [FLASK], "hand": "left"}
    lib = {"grips": [g, dict(g, id="b", fitted=True)]}
    AS.grips.cache_clear()
    old = AS.grips
    try:
        AS.grips = lambda body: lib
        assert [x["id"] for x in AS.grips_for("x", FLASK, True)] == ["a"] and [x["id"] for x in AS.grips_for("x", FLASK, True, fitted=True)] == ["b"]
    finally:
        AS.grips = old
