"""HOST2_STOP_RELEASE: a pipette's load is not let out, and the pipette not let go, in the block in which the hand that holds it did not get where it was sent.  No simulator."""
import pytest

from rua.host2 import step_session as SS
from rua.tests.test_why_pipette_1222 import Host, code, fed, session

T = "tool_pipette10_storage"


class Hand(Host):
    """The left hand holds the pipette; a move whose goal has x > 0.45 ends `mm` before it (or is refused, or shakes the tool in the hand)."""

    def __init__(self, mm=0.0, refuse=False, shift=0.0, cls="pipette", holds=T):
        super().__init__(cls)
        self.mm, self.refuse, self.shift, self.h["left"]["holding"] = mm, refuse, shift, holds

    def act(self, action):
        was = list(self.h["left"]["xyz"])
        r = super().act(action)
        o = r["outcome"]
        if action["control"] == "move" and action["xyz"][0] > 0.45:
            if self.refuse:
                self.h["left"]["xyz"] = was
                o.update(status="refused", reason="IK_UNREACHABLE")
            elif self.mm:
                self.h["left"]["xyz"][0] -= 1e-3 * self.mm
                o.update(status="stopped", reason="contact")
            if self.shift:
                o["tool_shift"] = {"name": T, "hand": "left", "mm": self.shift}
            r["state"] = self.state()
            o["hands"] = r["state"]["hands"]
        return r


GO = "move('left', [0.55, 0.20, 1.10])"
RELEASE = code(GO, f"r = actuate('left', '{T}', 'release')", "print('then', r['status'])", "move('left', [0.40, 0.20, 1.30])")
OPEN = code(GO, "hand('left', 'pinch', 1)")
AGAIN = code(f"actuate('left', '{T}', 'release')")


def go(monkeypatch, host, *replies, on="1", miss="0"):
    monkeypatch.setenv("HOST2_STOP_RELEASE", on)
    monkeypatch.setenv("HOST2_STOP_ON_MISS", miss)
    s, h = session(list(replies) + [code("done()")], host)
    s.run()
    return s, [a["control"] for a in h.acts if a["control"] != "done"]


@pytest.mark.parametrize("host, says", [
    (dict(refuse=True), "that hand's last move, call 1, was refused"),
    (dict(mm=18), "that hand's last move, call 1, ended 18 mm from its goal"),
    (dict(shift=33.0), "in call 1 it gave way in that hand, its tip's end 33 mm from where that hand would have it"),
])
def test_a_load_is_not_let_out_after_a_move_that_did_not_get_there(monkeypatch, host, says):
    s, acts = go(monkeypatch, Hand(**host), RELEASE, AGAIN)
    t = fed(s)
    assert acts == ["move", "actuate"] and "then not_run" in t                             # the second block's release runs as asked
    assert f"[not run: 2 robot calls: actuate(left, release), move(left); the load of {T} was not let out: {says}]" in t and t.count("[not run:") == 1


@pytest.mark.parametrize("mm, runs", [(0, True), (8, True), (11, True), (14, False), (47, False)])
def test_near_enough_runs_on(monkeypatch, mm, runs):
    _, acts = go(monkeypatch, Hand(mm=mm), RELEASE)
    assert acts == (["move", "actuate", "move"] if runs else ["move"])


def test_a_small_shift_of_the_tool_is_no_reason(monkeypatch):
    assert go(monkeypatch, Hand(shift=8.0), RELEASE)[1] == ["move", "actuate", "move"]          # the thumb's stroke alone moves it 4 to 8 mm


def test_the_hand_that_holds_the_tool_is_not_opened(monkeypatch):
    s, acts = go(monkeypatch, Hand(mm=18), OPEN)
    assert acts == ["move"] and f"hand(left); the left hand, which holds {T}, was not opened: that hand's last move, call 1, ended 18 mm from its goal]" in fed(s)


def test_a_bottle_or_an_empty_hand_is_opened_as_before(monkeypatch):
    for holds in ("bottle_100ml_1", None):
        assert go(monkeypatch, Hand(mm=18, holds=holds), OPEN)[1] == ["move", "hand"]


def test_a_later_move_that_gets_there_makes_it_good_but_not_a_tool_that_gave_way(monkeypatch):
    back = "move('left', [0.40, 0.20, 1.10])"
    rel = f"actuate('left', '{T}', 'release')"
    assert go(monkeypatch, Hand(mm=18), code(GO, back, rel))[1] == ["move", "move", "actuate"]
    assert go(monkeypatch, Hand(shift=33.0), code(GO, back, rel))[1] == ["move", "move"]


def test_the_other_hand_and_a_draw_are_not_asked(monkeypatch):
    assert go(monkeypatch, Hand(mm=18), code(GO, "hand('right', 'open')", f"actuate('left', '{T}', 'draw')"))[1] == ["move", "hand", "actuate"]


@pytest.mark.parametrize("cls, on", [("pipette", "0"), ("scrape", "1")])
def test_off_or_another_verb_is_as_before(monkeypatch, cls, on):
    s, acts = go(monkeypatch, Hand(mm=18, cls=cls), RELEASE, on=on)
    assert acts == ["move", "actuate", "move"] and "[not run:" not in fed(s) and SS.ENDS_AT_RELEASE not in s.system()


def test_the_rules_say_it_beforehand(monkeypatch):
    s, _ = go(monkeypatch, Hand(), RELEASE)
    t = s.system()
    assert SS.ENDS_AT_RELEASE in t and "12 mm" in SS.ENDS_AT_RELEASE and ", not_run" in t and "{" not in SS.ENDS_AT_RELEASE


def test_beside_the_rule_for_every_hand(monkeypatch):
    s, acts = go(monkeypatch, Hand(mm=80), RELEASE, miss="2")
    assert acts == ["move"] and SS.ENDS_AT_LET_GO in s.system() and SS.ENDS_AT_RELEASE in s.system()
    assert go(monkeypatch, Hand(mm=80), OPEN, miss="2")[1] == ["move"]


# HOST2_STOP_RELEASE=2: a spatula's load too, but not the opening of the hand
S = "tool_spatula_analysis"
S_RELEASE, S_OPEN = RELEASE.replace(T, S), OPEN


@pytest.mark.parametrize("host, says", [(dict(refuse=True), "was refused"), (dict(mm=350), "ended 350 mm from its goal"), (dict(shift=33.0), "in call 1 it gave way in that hand")])
def test_a_scrapes_load_is_not_let_out_after_a_move_that_did_not_get_there(monkeypatch, host, says):
    s, acts = go(monkeypatch, Hand(cls="scrape", holds=S, **host), S_RELEASE, AGAIN.replace(T, S), on="2")
    t = fed(s)
    assert acts == ["move", "actuate"] and f"the load of {S} was not let out: " in t and says in t and t.count("[not run:") == 1      # the second block runs it as asked


@pytest.mark.parametrize("mm, runs", [(0, True), (11, True), (14, False)])
def test_a_scrape_near_enough_runs_on(monkeypatch, mm, runs):
    assert go(monkeypatch, Hand(mm=mm, cls="scrape", holds=S), S_RELEASE, on="2")[1] == (["move", "actuate", "move"] if runs else ["move"])


def test_in_a_scrape_the_hand_opens_as_before(monkeypatch):
    s, acts = go(monkeypatch, Hand(mm=18, cls="scrape", holds=S), S_OPEN, on="2")
    assert acts == ["move", "hand"] and "[not run:" not in fed(s)


def test_the_rules_of_a_scrape_and_of_a_pipetting_with_2(monkeypatch):
    t = go(monkeypatch, Hand(cls="scrape", holds=S), S_RELEASE, on="2")[0].system()
    assert SS.ENDS_AT_LOAD in t and SS.ENDS_AT_RELEASE not in t and ", not_run" in t and "{" not in SS.ENDS_AT_LOAD and "open a hand that holds a tool" not in SS.ENDS_AT_LOAD
    s, acts = go(monkeypatch, Hand(mm=18), OPEN, on="2")
    assert acts == ["move"] and SS.ENDS_AT_RELEASE in s.system() and SS.ENDS_AT_LOAD not in s.system()      # a pipetting: as with 1
    assert SS.ENDS_AT_LOAD not in go(monkeypatch, Hand(cls="place"), OPEN, on="2")[0].system()
