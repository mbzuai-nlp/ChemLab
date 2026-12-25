"""HOST2_RELEASE_AT: in the block of the move before it a load is let out only where the lab would take it (run6: 19 of 52 such loads lost, 11 of 156 let out in a block of their own).  No simulator."""
import types

import pytest

from rua.host2 import step_session as SS
from rua.skills.pipette import release_at as RA
from rua.tests.test_stop_release_1223 import AGAIN, GO, RELEASE, T, Hand, fed, session
from rua.tests.test_why_pipette_1222 import code

WHY = "4.5 mm beside the middle of its opening (3 at most)"


class Tip(Hand):
    """The host says after each call where the tip is, when it is not in the place."""
    off = {"hand": "left", "why": WHY}

    def act(self, action):
        r = super().act(action)
        if self.off and action["control"] != "done":
            r["outcome"]["off_place"] = dict(self.off)
        return r


def go(monkeypatch, host, *replies, stop="1", at="1"):
    monkeypatch.setenv("HOST2_STOP_RELEASE", stop)
    monkeypatch.setenv("HOST2_STOP_ON_MISS", "0")
    monkeypatch.setenv("HOST2_RELEASE_AT", at)
    s, h = session(list(replies) + [code("done()")], host)
    s.run()
    return s, [a["control"] for a in h.acts if a["control"] != "done"]


@pytest.mark.parametrize("stop", ["1", "0"])
def test_a_move_that_got_there_with_the_tip_beside_the_place(monkeypatch, stop):
    s, acts = go(monkeypatch, Tip(), RELEASE, AGAIN, stop=stop)
    assert acts == ["move", "actuate"]                                                                # the next block's release runs as asked
    assert f"[not run: 2 robot calls: actuate(left, release), move(left); the load of {T} was not let out: after call 1 it is not in the release place: {WHY}]" in fed(s)


def test_in_the_place_it_runs_on_and_the_empty_hand_is_no_way_round_it(monkeypatch):
    h = Tip()
    h.off = None
    assert go(monkeypatch, h, RELEASE)[1] == ["move", "actuate", "move"]
    h = Tip()                                                                                         # the lab counts a tool in any hand: the pipette is in the right hand, the call names the left
    h.off = {"hand": "right", "why": WHY}
    assert go(monkeypatch, h, RELEASE)[1] == ["move"]


def test_only_the_last_call_before_it_counts_and_a_draw_is_free(monkeypatch):
    class Back(Tip):
        def act(self, action):
            self.off = {"hand": "left", "why": WHY} if action["control"] == "move" and action["xyz"][0] > 0.45 else None
            return super().act(action)
    assert go(monkeypatch, Back(), code(GO, "move('left', [0.40, 0.20, 1.30])", f"actuate('left', '{T}', 'release')"))[1] == ["move", "move", "actuate"]
    assert go(monkeypatch, Tip(), code(GO, f"actuate('left', '{T}', 'draw')"))[1] == ["move", "actuate"]


def test_the_rules_say_it_beforehand(monkeypatch):
    for at in ("1", "0"):
        t = go(monkeypatch, Tip(), code(GO), at=at)[0].system()
        assert (SS.ENDS_OFF_PLACE in t) == (at == "1") and SS.ENDS_AT_RELEASE in t


def test_the_host_asks_the_same_check_as_the_line(monkeypatch):
    from rua.skills import _tool_words as TW

    asked = []
    monkeypatch.setattr(TW, "off_now", lambda tu, ph, what, end: asked.append((ph, what)) or {"ok": tu.fine, "why": [WHY, "9 mm above the rim (2 at most)"]})
    tu = types.SimpleNamespace(verb="pipette", error=None, loaded=True, name=T, done_strokes=0, fine=False, rests=False, phase=lambda k, w: (k, w))
    s = types.SimpleNamespace(tooluse=tu, bs=None, ad=types.SimpleNamespace(hands=lambda bs: ["left", "right"], holding=lambda bs, h: T if h == "right" and not tu.rests else None, gripped=lambda bs, h: T if h == "right" else None))
    assert RA.look(s) == {"hand": "right", "why": WHY + ", 9 mm above the rim (2 at most)"} and asked == [((0, "release"), "release")]
    tu.rests = True                                              # gripped while the glass carries it
    assert RA.look(s)["hand"] == "right"
    tu.fine = True
    assert RA.look(s) is None
    for kw in ({"loaded": False}, {"verb": "scrape"}, {"error": "x"}, {"name": "tool_q"}):
        assert RA.look(types.SimpleNamespace(tooluse=types.SimpleNamespace(**{**vars(tu), "fine": False, **kw}), bs=None, ad=s.ad)) is None, kw
    monkeypatch.setenv("HOST2_RELEASE_AT", "0")
    assert not RA.on()
