"""HOST2_LET_FALL: what a hand carries through a step about something else and lets fall fails that step, also when it ends flat or upright (the holder, 3 of 3 OK; a cartridge, 147 mm)."""
import math
import types

import pytest

from rua.host2 import let_fall as LF

C, BENCH = "nxgen_cartridge_1", 0.900
LEVEL = (0.0, 0.0, 0.0, 1.0)


def pitch(deg):
    return (0.0, math.sin(math.radians(deg) / 2), 0.0, math.cos(math.radians(deg) / 2))


class Lab:
    """One thing in the right hand, its origin `off` from the hand's point (in the hand's own frame); the lab's own rule for it as checks.held_verdict has it (upright and still = no charge)."""

    def __init__(self, hand=(0.38, -0.28, 1.060), off=(0.0, 0.0, -0.013), others=()):
        self.H, self.q, self.off, self.has, self.flick = list(hand), LEVEL, off, True, False
        self.P, self.tilt, self.collateral, self.bs = self.carry(), 1.4, list(others), None
        self._o0 = lambda: (10.0, 20.0, 0.0)
        self.ad = types.SimpleNamespace(to_action=lambda bs, p: [p[0] - 10.0, p[1] - 20.0, p[2]], hands=lambda bs: ("left", "right"), holding=lambda bs, h: C if h == "right" and self.has and not self.flick else None, gripped=lambda bs, h: None,
                                        observe=lambda bs: {"hands": {"right": {"xyz": self.H, "quat_xyzw": self.q}, "left": {"xyz": [0.3, 0.3, 1.1], "quat_xyzw": LEVEL}}})
        self.inner = types.SimpleNamespace(pose=lambda n: (self.P, LEVEL), tilt_deg=lambda q: self.tilt, scene=types.SimpleNamespace(cid_of={}),
                                           where=lambda n: ({"robot": "gripper"}, "in the robot gripper", {}) if self.has else (None, "elsewhere", {}))
        self.ctx = {"collateral": {C: {"loc": {"robot": "gripper"}}, "vial_1": {"loc": {"place": "bench"}}}}
        self.read()

    def carry(self):
        return [a + b for a, b in zip(self.H, LF.rot(self.q, self.off))]

    def move(self, dz=0.0, q=None, leaves=False):
        self.H, self.q = [self.H[0], self.H[1], self.H[2] + dz], q or self.q
        if leaves:
            self.has = False
        if self.has:
            self.P = self.carry()
        LF.look(self)

    def open(self, rest=BENCH, tilt=0.0, told=True):
        self.has, self.P, self.tilt = False, [self.P[0], self.P[1], rest], tilt
        if told:
            LF.look(self)

    def read(self, ok=True):
        return LF.judge(self, {"success": ok, "code": "OK" if ok else "DOOR_SHORT", "own_success": ok, "collateral": list(self.collateral)})


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    from rua.skills import _facts as AF
    monkeypatch.setenv(LF.ENV, "1")
    monkeypatch.delenv(LF.SET, raising=False)
    monkeypatch.setattr(AF, "at", lambda sess, p: list(p))


def test_the_cartridge_of_21_50():
    """Lab 4, 12-23 21:50: the hand opened with the cartridge 147 mm over the bench while the block was shut: it lay flat, the verdict was OK, nothing listed."""
    s = Lab()
    assert round(1e3 * (s.P[2] - BENCH)) == 147 and s.read()["success"]
    s.open()
    r = s.read()
    assert (r["success"], r["code"], r["own_success"], r["dropped"]) == (False, "DROPPED", True, [C])
    assert [(e["container"], e["fell_mm"], e["dropped"]) for e in r["collateral"]] == [(C, 147, True)]


def test_without_the_setting_it_is_as_it_was(monkeypatch):
    monkeypatch.setenv(LF.ENV, "0")
    s = Lab()
    s.open()
    r = {"success": True, "code": "OK", "collateral": []}
    assert LF.judge(s, r) is r and r == {"success": True, "code": "OK", "collateral": []} and "let_fall" not in s.ctx
    lines = ["a"]
    assert LF.facts(s, s.ctx, lines) is lines


@pytest.mark.parametrize("over_mm,ok", [(0, True), (2, True), (24, True), (26, False)])
def test_set_down_and_let_go(over_mm, ok):
    s = Lab()
    s.move(dz=BENCH + 1e-3 * over_mm - s.P[2])
    s.open()
    assert s.read()["success"] is ok


def test_carried_down_and_left_in_the_same_call():
    s = Lab()
    s.P[2] = BENCH                                    # the call brings it down to the bench; there it slides out of the fingers, the hand ends 5 mm lower
    s.move(dz=-0.152, leaves=True)
    assert s.read()["success"]


def test_left_standing_while_the_hand_goes_up():
    s = Lab()
    s.move(dz=BENCH - s.P[2])
    s.move(dz=0.2, leaves=True)
    assert s.read()["success"]


def test_turned_and_set_down_in_one_call():
    """A thing that hangs 90 mm beside the hand's point and stands under it after the turn: the turn's 90 mm are no fall."""
    s = Lab(off=(0.09, 0.0, 0.0))
    s.P[2] = BENCH
    s.move(dz=BENCH + 0.09 - s.H[2], q=pitch(90), leaves=True)
    assert s.read()["success"]


def test_slipped_out_in_the_air():
    s = Lab()
    s.open(told=False)                                # the other hand pressed a key; this hand stayed where it was
    assert s.read()["code"] == "DROPPED"


def test_taken_up_again():
    s = Lab()
    s.open()
    assert not s.read()["success"]
    s.has = True
    s.P = s.carry()
    assert s.read()["success"]                        # held at the end: no charge, as the lab has it
    s.move(dz=BENCH - s.P[2])
    s.open()
    assert s.read()["success"]                        # and set down


def test_a_hand_that_has_it_all_the_same():
    """holding() is also no while something else touches the thing: what the lab calls in the gripper is held."""
    s = Lab()
    s.flick = True
    s.move(dz=-0.1)
    assert "gone" not in s.ctx["let_fall"][C] and s.read()["success"]


def test_the_labs_own_entry_stays_and_is_not_doubled():
    s = Lab(others=[{"container": C, "dropped": True}])
    s.open(rest=0.012, tilt=180.0)
    r = LF.judge(s, {"success": False, "code": "DROPPED", "collateral": list(s.collateral), "dropped": [C]})
    assert r["dropped"] == [C] and r["collateral"] == s.collateral
    s = Lab()
    s.open()
    r = s.read(ok=False)
    assert r["code"] == "DOOR_SHORT" and r["knocked_too"] and r["dropped"] == [C]


def test_an_error_leaves_the_verdict(monkeypatch):
    s = Lab()
    s.open()
    monkeypatch.setattr(LF, "fallen", lambda sess: 1 / 0)
    r = s.read()
    assert r["success"] and "ZeroDivisionError" in r["let_fall_error"]


def test_let_fall_by_the_first_call():
    """nothing had read the judge before the first call; the look where the verb opens is enough."""
    s = Lab()
    s.ctx.pop("let_fall")
    LF.see(s)
    s.open()
    assert s.read()["code"] == "DROPPED"


def test_a_look_that_fails_does_not_reach_the_call(monkeypatch):
    monkeypatch.setattr(LF, "look", lambda sess: 1 / 0)
    LF.see(Lab.__new__(Lab))


def test_the_line_names_the_number_that_judges():
    s = Lab()
    L = LF.facts(s, {}, ["a"])
    assert L[0] == "a" and len(L) == 2 and L[1].startswith(f"{C} is in the right hand and is not what this step works on.") and f"at most {LF.DOWN_MM:.0f} mm" in L[1] and "(DROPPED)" in L[1]
    s.has = False
    assert LF.facts(s, {}, ["a"]) == ["a"] and LF.facts(s, {}, None) is None


def test_the_session_calls_it():
    import inspect
    from rua import skills as SK
    from rua.host2 import session as S2
    assert "_LF.judge(self, r)" in inspect.getsource(S2.TwoHandSession._readout) and "LF.facts(" in inspect.getsource(SK.step_facts)
    src = inspect.getsource(S2)
    assert src.index("self.ctx = ctx") < src.index("_LF.see(self)") < src.index('self._reward_at("start")')          # not only where the training signal reads
    assert src.index("o = self._actuate2(a)") < src.index("_LF.see(self)", src.index("o = self._actuate2(a)")) < src.index("r = self.ad.act(self.bs, a)") and src.count("_LF.see(self)") == 3
