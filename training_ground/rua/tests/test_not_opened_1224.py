"""HOST2_NOT_OPENED: a call that lost a thing says when the hand did not open (rua/host2/not_opened.py)."""
import types

import pytest

from rua.host2 import not_opened as NO, step_session as SS

T = "tool_pipette10_analysis"
OLD = f"the left hand no longer holds {T}, which it held when this call began"
NEW = "; this call did not open that hand, its fingers are to 3 mm as far apart as when they held it (37 mm)"
A = {"control": "move", "hand": "left", "xyz": [0.762, 0.284, 1.287]}


def hands(**mm):
    w = {k: v / 1e3 for k, v in mm.items()}
    return types.SimpleNamespace(bs=None, ad=types.SimpleNamespace(opening=lambda bs, h: w[h]), w=w)


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(NO.ENV, "1")


@pytest.mark.parametrize("then,said", [(37.0, 37), (39.5, 40), (34.5, 34), (10.0, None), (80.0, None)])      # as it was; within 3 mm; closed further: the thing fell out; opened
def test_measured_by_the_fingers(then, said):
    s = hands(left=37.0, right=177.0)
    w0 = NO.before(s, {"left": T}); s.w["left"] = then / 1e3      # noqa: E702
    assert w0 == {"left": 37.0} and NO.after(s, {"left": T}, w0) == ({} if said is None else {"left": said})


def test_the_call_says_it():
    out = {"status": "reached", "left_hand": {"left": T}}
    old, new = SS.say(dict(A), dict(out)), SS.say(dict(A), dict(out, not_opened={"left": 37}))
    assert OLD in old and "did not open" not in old
    assert OLD + NEW in new and new.replace(NEW, "") == old
    assert SS.say(dict(A), dict(out, not_opened={"right": 37})) == old                         # the other hand's
    assert SS.say(dict(A), {"status": "reached", "not_opened": {"left": 37}}) == SS.say(dict(A), {"status": "reached"})      # nothing was lost


def test_a_turn_with_regrip_opened_the_hand_itself(monkeypatch):
    s = hands(left=37.0)
    w0 = NO.before(s, {"left": T})
    assert NO.after(s, {"left": T}, w0, {"grips": 4}) == {} and NO.after(s, {"left": T}, w0, {"grips": 1}) == {"left": 37}
    a, o = {"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": 90}, {"status": "reached", "left_hand": {"left": T}, "left_on": {T: "on hood_pad:P1"}}
    one, four = SS.say(dict(a), dict(o, grips=1)), SS.say(dict(a), dict(o, grips=4))
    assert "the left hand, which this call did not open, carries nothing of it" in one and "the left hand carries nothing of it" in four and "did not open" not in four
    monkeypatch.setenv(NO.ENV, "0")
    assert "the left hand, which this call did not open, carries nothing of it" in SS.say(dict(a), dict(o, grips=4))      # as it was


def test_behind_what_pressed_on_it(monkeypatch):
    monkeypatch.setenv("HOST2_HELD_LOSS", "1"); monkeypatch.setenv("HOST2_HELD_LOSS_BY", "1")      # noqa: E702
    s = SS.say(dict(A), {"status": "reached", "left_hand": {"left": T}, "left_by": {T: {"by": ["tool_stand"], "n": 2.1}}, "not_opened": {"left": 37}})
    assert s.index("pressed on it with up to 2.1 N)") < s.index("this call did not open that hand")


def test_off_or_unread_is_as_before(monkeypatch):
    s = hands(left=37.0)
    assert NO.before(s, {}) == {} and NO.after(s, {"left": T}, {}) == {}
    assert NO.before(types.SimpleNamespace(bs=None, ad=object()), {"left": T}) == {}             # a body without that reading
    monkeypatch.setenv(NO.ENV, "0")
    assert NO.before(s, {"left": T}) == {}


# ---- 2: let go means that the hand has opened
C, TU = "nmr_tube_5", "nmr_tube_5"


class Room:
    """one hand, one thing: run6 slot 41 (the clamp draws the tube 17 mm in) and slots 7, 16 (the stand has the pipette)"""

    def __init__(self, verb="place", thing=TU, mm=2.0):
        self.wide, self.hand, self.pos, self.thing, self.has = {"right": mm, "left": 177.0}, {"right": [0.5, 0.0, 1.1], "left": [0.0, 0.5, 1.1]}, [0.5, 0.0, 1.0], thing, {}
        self.ctx, self.step, self.press = {"container": C}, {"verb_class": verb}, {"right": 2.0, "left": 0.0}
        self.bs = types.SimpleNamespace(_finger_on=lambda h, n: {"thumb": self.press[h] if n == self.thing else 0.0, "index": 0.0}, touching=lambda h: [])
        self.quat = {"right": [0, 0, 0, 1.0], "left": [0, 0, 0, 1.0]}
        self.ad = types.SimpleNamespace(opening=lambda bs, h: self.wide[h] / 1e3, gripped=lambda bs, h: self.has.get(h), holding=lambda bs, h: self.has.get(h), to_action=lambda bs, p: p,
                                        observe=lambda bs: {"hands": {h: {"xyz": self.hand[h], "quat_xyzw": self.quat[h]} for h in self.hand}})
        self.inner = types.SimpleNamespace(pose=lambda n: (list(self.pos), [0, 0, 0, 1.0]))

    def _o0(self):
        return _np([0.0, 0.0, 0.0])

    def lost(self, *moves):
        """a call in which the lab stops reading the thing as held; moves: what happens in it"""
        w0 = NO.before(self, {"right": self.thing})
        for f in moves:
            f()
        NO.keep(self, {"right": self.thing}, NO.after(self, {"right": self.thing}, w0))

    def call(self):
        NO.keep(self, {}, None)

    def judged(self, **k):
        return NO.judge(self, dict({"success": True, "code": "OK", "own_success": True, "own_code": "OK", "progress": 1.0}, **k))


def _np(v):
    import numpy as np
    return np.array(v)


@pytest.mark.parametrize("verb,thing,code", [("place", TU, "STILL_HELD"), ("recap", "b_cap", "STILL_HELD"), ("swirl", "b", "STILL_HELD"), ("uncap", "b_cap", "CAP_IN_HAND"), ("uncap", "b", "CONTAINER_MOVED")])
def test_not_done_while_it_is_between_unopened_fingers(monkeypatch, verb, thing, code):
    monkeypatch.setenv(NO.ENV, "2")
    s = Room(verb, thing); s.lost(lambda: s.pos.__setitem__(0, s.pos[0] + 0.017))      # noqa: E702 (the clamp drew it in)
    r = s.judged()
    assert (r["success"], r["code"], r["own_code"], r["progress"]) == (False, code, code, 0.9) and "has not opened since it held" in r["message"]
    s.wide["right"] = 60.0; s.call()      # noqa: E702
    assert s.judged()["code"] == "OK"
    s.wide["right"] = 2.0; s.call()       # noqa: E702 (shut again beside it: it has opened since)
    assert s.judged()["code"] == "OK"


def test_the_tool_counts_as_in_the_hand(monkeypatch):
    monkeypatch.setenv(NO.ENV, "2")
    s = Room("pipette", T, 37.0); s.lost()      # noqa: E702
    r = s.judged(tool=T, tool_docked=True, tool_held=False)
    assert (r["code"], r["tool_held"], r["tool_docked"]) == ("TOOL_NOT_RETURNED", True, False)


def test_what_fell_out_of_shut_fingers_is_out(monkeypatch):
    """run5, nine uncaps: the cap lies 60 to 240 mm from the fingers that let it slip and never opened"""
    monkeypatch.setenv(NO.ENV, "2")
    s = Room("uncap", "b_cap", 13.0); s.lost(lambda: s.pos.__setitem__(2, s.pos[2] - 0.060))      # noqa: E702
    assert s.judged()["code"] == "OK"


@pytest.mark.parametrize("verb,thing,mm,shut", [("place", TU, 2.0, 0.2), ("scrape", "tool_spatula_characterization", 0.8, 0.2), ("pipette", T, 37.0, 35.9)])
def test_fingers_shut_on_nothing_beside_it_have_let_go(monkeypatch, verb, thing, mm, shut):
    """a thin thing slid 12 mm down out of the fingers into its clamp or stand; they read as good as before, and touch nothing.  A fist shut on nothing reads what a held pipette does."""
    monkeypatch.setenv(NO.ENV, "2")
    s = Room(verb, thing, mm)
    def slid():      # noqa: E306
        s.pos[2] -= 0.012; s.wide["right"] = shut; s.press["right"] = 0.0      # noqa: E702
    s.lost(slid)
    assert s.judged()["code"] == "OK" and NO.between(s) == {}
    s.press["right"] = 2.0                                                      # the same place, touched: in the hand
    assert s.judged()["code"] == NO.CODES[verb]
    s.bs = types.SimpleNamespace(touching=lambda h: {"index": thing})           # the second body's way of saying it
    assert s.judged()["code"] == NO.CODES[verb]
    s.bs = types.SimpleNamespace(touching=lambda h: {"index": "b"})
    assert s.judged()["code"] == "OK"
    s.bs = types.SimpleNamespace()                                              # a body that cannot say
    assert s.judged()["code"] == "OK"


def test_the_hand_may_turn_and_move_with_it_in_that_call(monkeypatch):
    """the tube's foot is 100 mm under the fingers: a quarter turn about the hand's own point carries it 141 mm along, and it is still between them"""
    monkeypatch.setenv(NO.ENV, "2")
    s = Room(); h = 2 ** -0.5      # noqa: E702
    def carry():      # noqa: E306
        s.quat["right"] = [h, 0, 0, h]; s.hand["right"] = [0.6, 0.2, 1.1]; s.pos[:] = [0.6, 0.2 + 0.1, 1.1]      # noqa: E702 (90 deg about x: down becomes +y)
    s.lost(carry)
    assert s.judged()["code"] == "STILL_HELD"


def test_it_only_takes_a_done_away_and_only_there(monkeypatch):
    monkeypatch.setenv(NO.ENV, "2")
    s = Room(); s.lost(); s.hand["right"][0] -= 0.060; s.call()      # noqa: E702 (drawn away from what stands there)
    assert s.judged()["code"] == "OK"
    s = Room(); s.lost()      # noqa: E702
    lost = {"success": False, "code": "MISPLACED", "own_success": False, "own_code": "MISPLACED"}
    assert s.judged(**lost) == dict(lost, progress=1.0)
    s.step["verb_class"] = "pick"
    assert s.judged()["code"] == "OK"
    s = Room(); s.call()      # noqa: E702 (nothing was lost)
    assert s.judged()["code"] == "OK" and NO.between(s) == {}
    r = Room(); r.lost(); r.inner = None      # noqa: E702 (a lab that cannot say)
    assert r.judged()["code"] == "OK"


def test_knocked_stays_knocked(monkeypatch):
    monkeypatch.setenv(NO.ENV, "2")
    s = Room(); s.lost()      # noqa: E702
    r = s.judged(success=False, code="KNOCKED")
    assert (r["code"], r["own_code"], r["own_success"]) == ("KNOCKED", "STILL_HELD", False)


def test_the_live_line(monkeypatch):
    from rua.skills import _now as N
    monkeypatch.setenv(NO.ENV, "2"); monkeypatch.setitem(N._TEXT, "x", lambda d: "it stands")      # noqa: E702
    s = Room(); s.lost(); d = {"kind": "x"}; NO.add(s, d)      # noqa: E702
    assert N.text(d) == "it stands; the right hand has not opened since it held nmr_tube_5, which is still between its fingers (2 mm apart) and touched by them"
    s.has["right"] = TU; d = {"kind": "x"}; NO.add(s, d)      # noqa: E702 (the line has it in the hand already)
    assert N.text(d) == "it stands"


def test_one_is_text_only(monkeypatch):
    s = Room(); s.lost()      # noqa: E702
    assert "not_opened" not in s.ctx and s.judged()["code"] == "OK" and NO.rule("place") == "" and not NO.judged() and NO.between(s) == {}


@pytest.mark.parametrize("value", ["1", "2"])
@pytest.mark.parametrize("mm,said", [(17.0, True), (39.0, True), (60.0, False)])
def test_said_only_of_what_is_still_by_those_fingers(monkeypatch, value, mm, said):
    """a cap or a tube that slid out and lies 60 mm away"""
    monkeypatch.setenv(NO.ENV, value)
    s = Room(); w0 = NO.before(s, {"right": TU}); s.pos[2] -= mm / 1e3      # noqa: E702
    assert NO.after(s, {"right": TU}, w0) == ({"right": 2} if said else {})
    s.ctx.pop("not_opened_hold")                                                  # not known how it lay: said, as before
    assert NO.after(s, {"right": TU}, w0) == {"right": 2}


def test_the_rule_is_told_only_where_it_judges():
    import json, os, subprocess, sys      # noqa: E401
    from pathlib import Path
    root = Path(NO.__file__).resolve().parents[2]
    code = ("import json; from rua.host2 import not_opened as O, manual as M; from rua.skills import uncap, recap, place, swirl, pipette, scrape, pick\n"
            "S='Out of the hand means that the hand has opened'; P=dict(uncap=uncap, recap=recap, place=place, swirl=swirl, pipette=pipette, scrape=scrape, pick=pick)\n"
            "print(json.dumps([[p.PACK.success.count(S) for p in P.values()], [M.success_short(c, None).count(S) for c in ('uncap','recap','place','pipette','scrape','pick')]]))")
    for v, want in (("0", 0), ("1", 0), ("2", 1)):
        r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, HOST2_NOT_OPENED=v, PYTHONPATH=str(root)), cwd=root, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        assert json.loads(r.stdout.strip().splitlines()[-1]) == [[want] * 6 + [0], [want] * 5 + [0]]


# ---- what the hand was last told (21:13: run6 round 22, slot 59)
def _pushed(value=-1.0):
    s = Room("pipette", T, 25.0); s.shape_cmd = {"right": value, "left": 1.0}
    return s


def test_fingers_pushed_apart_by_the_stand(monkeypatch):
    for v, said in ((-1.0, {"right": [25, 59]}), (1.0, {}), (0.3, {}), (None, {})):
        s = _pushed(v); w0 = NO.before(s, {"right": T}); s.wide["right"] = 59.0      # noqa: E702
        assert NO.after(s, {"right": T}, w0) == said, v
    s = _pushed(); w0 = NO.before(s, {"right": T}); s.wide["right"] = 9.0      # noqa: E702 (closed further: it fell out)
    assert NO.after(s, {"right": T}, w0) == {}
    s = _pushed(); w0 = NO.before(s, {"right": T}); s.wide["right"] = 59.0; s.pos[2] -= 0.060      # noqa: E702 (and lies elsewhere)
    assert NO.after(s, {"right": T}, w0) == {}
    assert "; this call did not open that hand: it was last told to close, its fingers are 59 mm apart (25 mm when they held it)" in SS.say(dict(A, hand="right"), {"status": "reached", "left_hand": {"right": T}, "not_opened": {"right": [25, 59]}})


def test_the_stand_pushed_them_apart_and_they_close_again(monkeypatch):
    monkeypatch.setenv(NO.ENV, "2")
    s = _pushed(); s.lost(lambda: s.wide.__setitem__("right", 59.0))      # noqa: E702
    assert s.judged(tool=T)["code"] == "TOOL_NOT_RETURNED"
    s.wide["right"] = 26.0; s.call()      # noqa: E702
    assert s.judged(tool=T)["code"] == "TOOL_NOT_RETURNED"                                       # closed again round it
    s.wide["right"] = 12.0; s.call()      # noqa: E702
    assert s.judged()["code"] == "OK"                                                            # nearer together than when they held it: on nothing
    s = _pushed(); s.lost(lambda: s.wide.__setitem__("right", 59.0)); s.shape_cmd["right"] = 1.0; s.wide["right"] = 120.0; s.call()      # noqa: E702
    s.shape_cmd["right"] = -1.0; s.wide["right"] = 26.0; s.call()      # noqa: E702
    assert s.judged()["code"] == "OK"                                                            # opened in between
    s = _pushed(); s.lost(lambda: s.wide.__setitem__("right", 59.0)); s.wide["right"] = 26.0; NO.keep(s, {}, None, {"grips": 3})      # noqa: E702
    assert s.judged()["code"] == "OK"                                                            # a turn in several grips opens the hand by itself


def test_a_thing_the_hand_held_as_the_step_began(monkeypatch):
    """no hand() in this step yet: the helper or the step before closed it"""
    for told, said in (({}, {"right": [25, 59]}), ({"left": "hand"}, {"right": [25, 59]}), ({"right": "hand"}, {}), ({"right": "fingers"}, {}), (None, {})):
        s = _pushed(None); s.hand_told = told; w0 = NO.before(s, {"right": T}); s.wide["right"] = 59.0      # noqa: E702
        assert NO.after(s, {"right": T}, w0) == said, told


def test_fingers_moved_joint_by_joint():
    s = _pushed(-1.0); s.hand_told = {"right": "fingers"}; w0 = NO.before(s, {"right": T}); s.wide["right"] = 59.0      # noqa: E702 (told to close first, then opened by fingers())
    assert NO.after(s, {"right": T}, w0) == {}
