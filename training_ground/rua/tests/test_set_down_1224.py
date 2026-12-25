"""HOST2_SET_DOWN: a thing that stands by itself is set down at a free place, not let fall onto it (the conical flask, 90 to 110 mm over the ice bath, counted as placed)."""
import importlib
import types

import pytest

from rua.host2 import let_fall as LF
from rua.tests import needs

N, SEAT = "erlenmeyer_100ml_1", 0.952
LEVEL = (0.0, 0.0, 0.0, 1.0)


class Lab:
    """A place step: the step's own thing in the right hand, `over` m above where it comes to stand."""

    def __init__(self, over=0.100, verb="place", **more):
        self.H, self.off, self.has = [0.5, 0.1, SEAT + over + 0.05], (0.0, 0.0, -0.05), True
        self.P, self.bs, self.step = self.carry(), None, {"verb_class": verb}
        self.tongs, self.boat = more.get("tongs"), None
        self._o0 = lambda: (10.0, 20.0, 0.0)
        self.ad = types.SimpleNamespace(to_action=lambda bs, p: [p[0] - 10.0, p[1] - 20.0, p[2]], hands=lambda bs: ("left", "right"), holding=lambda bs, h: N if h == "right" and self.has else None, gripped=lambda bs, h: None,
                                        observe=lambda bs: {"hands": {"right": {"xyz": self.H, "quat_xyzw": LEVEL}}})
        self.inner = types.SimpleNamespace(pose=lambda n: (self.P, LEVEL), tilt_deg=lambda q: 0.0, scene=types.SimpleNamespace(cid_of={}, target=lambda to, cid: "t"),
                                           where=lambda n: ({"robot": "gripper"}, "in the robot gripper", {}) if self.has else ({"place": "ice_bath"}, "ice_bath:A", {}))
        self.ctx = {"container": N, "plan": {"to": {"place": "ice_bath", "position": "A"}}, "collateral": {"vial_1": {"loc": {"place": "bench"}}}}
        LF.look(self)

    def carry(self):
        return [a + b for a, b in zip(self.H, self.off)]

    def to(self, over):
        self.H[2] = SEAT + over + 0.05
        self.P = self.carry()
        LF.look(self)

    def open(self, rest=SEAT):
        self.has, self.P = False, [self.P[0], self.P[1], rest]
        LF.look(self)

    def take(self):
        self.has, self.P = True, self.carry()
        LF.look(self)

    def read(self, ok=True, own=None):
        return LF.judge(self, {"success": ok, "code": "OK" if ok else "KNOCKED", "own_success": ok if own is None else own, "own_code": "OK", "progress": 1.0, "collateral": []})


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    from rua.isaac import checks as CH
    monkeypatch.setenv(LF.SET, "1")
    monkeypatch.delenv(LF.ENV, raising=False)
    monkeypatch.setattr(CH, "scene_name", lambda inner, cid: cid)
    monkeypatch.setattr(LF, "free_fall", lambda inner, n, t, to: True)


@pytest.mark.parametrize("over_mm,ok", [(0, True), (12, True), (24, True), (27, False), (101, False)])
def test_let_go_over_its_place(over_mm, ok):
    s = Lab()
    s.to(1e-3 * over_mm)
    s.open()
    r = s.read()
    assert (r["success"], r["code"]) == ((True, "OK") if ok else (False, "DROPPED"))
    if not ok:
        assert r["own_success"] is False and r["own_code"] == "DROPPED" and r["fell_mm"] == over_mm and r["progress"] <= 0.9 and r["collateral"] == []


def test_let_fall_then_taken_up_and_set_down():
    s = Lab()
    s.open()
    assert not s.read()["success"]
    s.take()
    s.to(0.003)
    s.open()
    assert s.read()["success"]


def test_a_place_with_something_knocked_over_is_not_done_by_its_own_goal_either():
    """The whole task takes own_success (what else moved does not undo a goal that was met)."""
    s = Lab()
    s.open()
    r = s.read(ok=False, own=True)
    assert (r["success"], r["code"], r["own_success"], r["own_code"]) == (False, "KNOCKED", False, "DROPPED")


def test_never_gives_a_done_and_leaves_other_codes():
    s = Lab()
    s.open()
    r = {"success": False, "code": "MISPLACED", "own_success": False, "own_code": "MISPLACED"}
    assert LF.judge(s, r) is r


@pytest.mark.parametrize("more", [{"verb": "door"}, {"tongs": object()}])
def test_other_steps_are_not_asked(more):
    s = Lab(**more)
    s.open()
    assert s.read()["success"] and LF.own(s) is None


def test_off_is_as_it_was(monkeypatch):
    monkeypatch.setenv(LF.SET, "0")
    s = Lab()
    s.open()
    r = {"success": True, "code": "OK"}
    assert LF.judge(s, r) is r and "set_down" not in s.ctx and "let_fall" not in s.ctx and LF.place_rule() == ""


@pytest.mark.parametrize("kind,to,turned,spec,seat,free", [
    ("seat", {"place": "ice_bath", "position": "A"}, None, {"stands_upright": True}, None, True),
    ("pad", {"place": "analysis_pad", "position": "P3"}, None, {}, None, True),
    ("storage", {"place": "acids_cabinet", "position": "S2-02"}, None, {}, None, True),
    ("slot", {"instrument": "mt_xpr204e", "slot": "pan"}, None, {}, None, True),
    ("slot", {"instrument": "mt_xpr204e", "slot": "pan"}, None, {"stands_upright": False}, None, False),          # a tube in the pan's holder
    ("slot", {"instrument": "hach_dr6000", "slot": "cell"}, None, {}, {"off": 0.0}, False),                        # a cuvette slides into its well
    ("slot", {"instrument": "radleys_mya4", "slot": "zone_2"}, None, {}, None, False),
    ("seat", {"place": "nmr_tube_rack", "position": "R4"}, None, {"stands_upright": False}, None, False),
    ("storage", {"place": "drawer", "position": "1"}, (0.7, 0.0, 0.0, 0.7), {}, None, False),
    ("pad", {"place": "hood_pad", "position": "P1"}, None, KeyError("no Matterix asset spec"), None, True)])      # the LabUtopia conical flask
def test_where_it_is_asked(monkeypatch, kind, to, turned, spec, seat, free):
    monkeypatch.undo()
    X = needs.build("matterix_tasks.chemlab_embodied.crosswalk")
    from rua.skills.place import facts as PF

    def asset_spec(a):
        if isinstance(spec, Exception):
            raise spec
        return spec
    monkeypatch.setattr(X, "asset_spec", asset_spec)
    monkeypatch.setattr(PF, "seat_of", lambda inner, n, t: seat)
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(assets={N: "a"}))
    assert LF.free_fall(inner, N, types.SimpleNamespace(kind=kind, item_rot_w=turned), to) is free


def test_the_card_says_it_only_when_it_is_on(monkeypatch):
    from rua.skills import place as P
    on = importlib.reload(P).PACK.success
    monkeypatch.setenv(LF.SET, "0")
    off = importlib.reload(P).PACK.success
    assert LF.DOWN_MM == 25.0 and "let go more than 25 mm over" in on and "let go more than" not in off


def test_the_rule_stands_in_what_the_policy_reads(monkeypatch):
    """The short rule comes from rua/host2/manual.py, not from the pack's card."""
    from rua.host2 import manual as M
    assert "let go more than 25 mm over" in M.success_short("place", None) and "let go more than 25 mm over" not in M.success_short("pick", None)
    monkeypatch.setenv(LF.SET, "0")
    assert "let go more than" not in M.success_short("place", None)


def test_the_live_line_says_how_far_it_fell():
    from rua.skills import _now as NW
    s = Lab(over=0.092)
    assert LF.fell_mm(s, N) is None
    s.open()
    assert LF.fell_mm(s, N) == 92 and LF.fell_mm(s, "another") is None
    d = {"name": N, "at": [0.5, 0.1, SEAT], "tilt": 0.0, "held": False, "hand": None, "how": "up", "on": "ice_bath", "gap_mm": 0.0, "place": {"name": "ice_bath:A", "side_mm": 9.0, "up_mm": 0.0, "at": [0.5, 0.1, SEAT], "tol_mm": [50.0, 25.0]}}
    assert "it was let go 92 mm over what it stands on" in NW._t_place(dict(d, fell_mm=92)) and "let go" not in NW._t_place(d)


def test_not_asked_where_the_facts_say_the_hand_does_not_get_there():
    """The ice bath: held low on its side the flask cannot come nearer than 90 mm (every turn asked): letting go is the only way in, and it counts as before."""
    s = Lab(over=0.100)
    s.ctx["place_turn"] = {"hand": "right", "stop": "the right hand palm would be 43 mm inside ice_bath"}
    s.open()
    assert s.read()["success"] and LF.fell_mm(s, N) is None


def test_asked_again_with_another_hold_or_hand_or_without_that_word():
    for told, dz in (({"hand": "right", "stop": "x"}, 0.030), ({"hand": "left", "stop": "x"}, 0.0), ({"hand": "right", "ypr": [0, 0, 90], "off": [0, 0, 0]}, 0.0)):
        s = Lab(over=0.100)
        s.ctx["place_turn"] = told
        s.off = (0.0, 0.0, -0.05 - dz)                          # taken anew, higher up
        s.take()
        s.open()
        r = s.read()
        assert (r["success"], r["code"], r["fell_mm"]) == (False, "DROPPED", round(100 - 1e3 * dz))


def test_thing_and_hand_are_read_in_one_frame():
    """12-24 13:39, lab 1: the flask stood at [44.5, -92.6] and its hand at [0.22, -0.25]; the hand turned 2 deg as it opened."""
    import math
    s = Lab(over=0.040)
    assert math.dist(LF._at(s, N), s.H) < 0.06
    q = (0.0, math.sin(math.radians(1.0)), 0.0, math.cos(math.radians(1.0)))
    s.ad.observe = lambda bs: {"hands": {"right": {"xyz": s.H, "quat_xyzw": q}}}
    s.open()
    assert abs(s.read()["fell_mm"] - 40) <= 1


def test_where_the_facts_name_a_clear_height_it_counts_from_there():
    """The beaker at the bench pad, 12-24 13:42: held low, its hand meets the pad, and stands clear a little higher: 28 mm is as low as it goes, 60 mm is let fall."""
    for over, done in ((0.040, True), (0.060, False)):
        s = Lab(over=over)
        s.ctx["place_turn"] = {"hand": "right", "stop": "x", "up_m": 0.020}
        s.open()
        r = s.read()
        assert r["success"] is done and LF.fell_mm(s, N) == (None if done else 60)


def test_without_the_setting_the_frame_is_read_as_before(monkeypatch):
    from rua.skills import _facts as AF
    monkeypatch.setattr(AF, "at", lambda sess, p: [44.5, -92.6, p[2]])
    s = Lab(over=0.040)
    assert LF._at(s, N)[0] != 44.5
    monkeypatch.setenv(LF.SET, "0")
    assert LF._at(s, N)[:2] == [44.5, -92.6]


def _grip_where_it_stands(s, lift=0.0):
    s.H = [s.P[0], s.P[1], s.P[2] + 0.05]
    s.take()
    if lift:
        s.to(lift)
        s.to(0.002)
    s.open()


def test_gripped_where_it_fell_and_let_go_again_is_not_taken_up():
    """let fall 100 mm, gripped where it stood, opened: DROPPED, then OK."""
    s = Lab(over=0.100)
    s.open()
    for _ in range(2):
        _grip_where_it_stands(s)
        r = s.read()
        assert (r["success"], r["code"], r["fell_mm"]) == (False, "DROPPED", 100)
    _grip_where_it_stands(s, lift=0.030)
    assert s.read()["success"] and LF.fell_mm(s, N) is None


def test_gripped_again_after_a_clean_set_down_stays_done():
    s = Lab(over=0.004)
    s.open()
    _grip_where_it_stands(s)
    assert s.read()["success"]


def test_a_second_fall_counts_by_itself():
    s = Lab(over=0.100)
    s.open()
    s.H = [s.P[0], s.P[1], SEAT + 0.05]
    s.take()
    s.to(0.060)
    s.open()
    assert s.read()["fell_mm"] == 60


def test_a_fallen_thing_carried_in_one_move_to_a_lower_place_was_taken_up():
    """fallen on a shelf, taken to a place 100 mm lower and set down there with 0 mm of fall: it was charged for ever."""
    s = Lab(over=0.100)
    s.open()
    s.H = [s.P[0], s.P[1], SEAT + 0.05]
    s.take()
    s.to(-0.100)
    s.open(rest=SEAT - 0.100)
    assert s.read()["success"] and LF.fell_mm(s, N) is None


@pytest.mark.parametrize("aside,done", [(0.0, False), (0.020, False), (0.120, True)])
def test_carried_in_one_level_move_to_another_place(aside, done):
    """At another pad of the same height it was taken up; moved a little where it stands it was not."""
    s = Lab(over=0.100)
    s.open()
    s.H = [s.P[0], s.P[1], SEAT + 0.05]
    s.take()
    s.H[0] += aside
    s.to(0.003)
    s.open()
    assert s.read()["success"] is done


def _mishap(s, lies):
    """labtask/mishapstart.py, 12-24 (run6, round 1): after the session's first look the helper lets the thing go, 87 mm up at the walking pose, and it lies; or it is set back into the hand."""
    over = s.H[2]
    s.H[2] = SEAT + 0.087 + 0.05
    s.P = s.carry()
    s.open(rest=SEAT if lies else SEAT - 0.1)
    if not lies:
        s.H[2], s.has = over, True
        s.P = s.carry()                                      # (no look: the helper's own setting into the hand is no call of the session)


@pytest.mark.parametrize("anew", ("0", "1"))
def test_a_start_that_did_not_come_about_leaves_no_fall(monkeypatch, anew):
    """The watch glass on the balance's pan, slot 8: the start's own letting go, 86 mm, was charged to a glass that was carried down."""
    monkeypatch.setenv(LF.ANEW, anew)
    s = Lab(over=0.128)
    _mishap(s, lies=False)
    LF.anew(s)
    s.H[2], s.has = SEAT + 0.05, False                       # carried down in one call; it comes out of the hand on the pan
    s.P = s.carry()
    LF.look(s)
    if anew == "0":
        assert LF.fell_mm(s, N) > 25 and s.read()["code"] == "DROPPED"
    else:
        assert LF.fell_mm(s, N) is None and s.read()["success"] is True


@pytest.mark.parametrize("anew,fell", (("0", 86), ("1", None)))
def test_carried_down_held_and_then_opened(monkeypatch, anew, fell):
    """slot 7: the glass still in the hand after the first call, 1 mm over the pan, let go in the second: told and charged with the start's own 85 mm."""
    monkeypatch.setenv(LF.ANEW, anew)
    s = Lab(over=0.128)
    _mishap(s, lies=False)
    LF.anew(s)
    s.to(0.001)
    assert LF.fell_mm(s, N) is None                          # (still in the hand: nothing is counted yet, as in the run's reading 1)
    s.open()
    assert LF.fell_mm(s, N) == fell and s.read()["success"] is (fell is None)


def test_a_thing_that_lies_as_the_try_begins_was_not_let_go_by_it(monkeypatch):
    """slot 5: "it was let go 49 mm over what it stands on", told before the first call."""
    for anew, told in (("0", True), ("1", False)):
        monkeypatch.setenv(LF.ANEW, anew)
        s = Lab(over=0.128)
        _mishap(s, lies=True)
        LF.anew(s)
        assert (LF.fell_mm(s, N) is not None) is told


def test_what_the_try_itself_lets_fall_still_counts(monkeypatch):
    monkeypatch.setenv(LF.ANEW, "1")
    for lies in (False, True):
        s = Lab(over=0.128)
        _mishap(s, lies=lies)
        LF.anew(s)
        if lies:
            s.H = [s.P[0], s.P[1], SEAT + 0.05]
            s.take()
            s.to(0.128)
        s.open()
        assert LF.fell_mm(s, N) == 128 and s.read()["code"] == "DROPPED"


def test_the_host_forgets_after_the_start_also_when_it_fails(monkeypatch):
    from rua.host2.labtask import host_side as HS, nearstart as NS
    monkeypatch.setenv(LF.ANEW, "1")
    s = Lab(over=0.128)

    def begin(port, row, level, sess):
        _mishap(sess, lies=False)
        if level == "broken":
            raise RuntimeError("x")
        return {"start": "far"}
    monkeypatch.setattr(NS, "begin", begin)
    me = types.SimpleNamespace(port=lambda: types.SimpleNamespace(Q=types.SimpleNamespace(submit=lambda job, timeout: job())))
    assert HS.LabTaskRoutes._near(me, {}, "mishap", s) == {"start": "far"} and "gone" not in s.ctx["let_fall"][N]
    with pytest.raises(RuntimeError):
        HS.LabTaskRoutes._near(me, {}, "broken", s)
    assert "gone" not in s.ctx["let_fall"][N]
