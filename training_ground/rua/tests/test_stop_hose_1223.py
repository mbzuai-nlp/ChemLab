"""HOST2_STOP_HOSE: a tube end is not let go in the block in which the hand that holds it did not get where it was sent.  No simulator."""
import pytest

from rua.host2 import step_session as SS
from rua.tests.test_stop_release_1223 import GO, Hand, code, fed, session

S = "stub_fume_hood_3"
OPEN = code(GO, "r = hand('left', 'nip', 1)", "print('then', r['status'])", "move('left', [0.40, 0.20, 1.30])")
AGAIN = code("hand('left', 'nip', 1)")


def go(monkeypatch, host, *replies, on="1", miss="0"):
    monkeypatch.setenv("HOST2_STOP_HOSE", on)
    monkeypatch.setenv("HOST2_STOP_ON_MISS", miss)
    monkeypatch.setenv("HOST2_STOP_RELEASE", "1")
    s, h = session(list(replies) + [code("done()")], host)
    s.run()
    return s, [a["control"] for a in h.acts if a["control"] != "done"]


@pytest.mark.parametrize("cls", ["connect", "disconnect"])
@pytest.mark.parametrize("host, says", [(dict(refuse=True), "was refused"), (dict(mm=18), "ended 18 mm from its goal")])
def test_the_tube_end_stays_in_the_hand_and_the_next_block_may_open_it(monkeypatch, cls, host, says):
    s, acts = go(monkeypatch, Hand(cls=cls, holds=S, **host), OPEN, AGAIN)
    t = fed(s)
    assert acts == ["move", "hand"] and "then not_run" in t
    assert f"[not run: 2 robot calls: hand(left), move(left); the left hand, which holds {S}, was not opened: that hand's last move, call 1, {says}]" in t and t.count("[not run:") == 1


@pytest.mark.parametrize("mm, runs", [(0, True), (11, True), (14, False), (47, False)])
def test_near_enough_runs_on(monkeypatch, mm, runs):
    assert go(monkeypatch, Hand(cls="connect", holds=S, mm=mm), OPEN)[1] == (["move", "hand", "move"] if runs else ["move"])


def test_another_thing_another_verb_or_off_is_as_before(monkeypatch):
    for kw in (dict(host=Hand(cls="connect", holds="bottle_100ml_1", mm=18)), dict(host=Hand(cls="place", holds=S, mm=18)), dict(host=Hand(cls="connect", holds=S, mm=18), on="0")):
        s, acts = go(monkeypatch, kw["host"], OPEN, on=kw.get("on", "1"))
        assert acts == ["move", "hand", "move"] and "[not run:" not in fed(s)
    assert SS.ENDS_AT_HOSE not in s.system()


def test_the_rules_say_it_beforehand_also_beside_the_rule_for_every_hand(monkeypatch):
    for miss in ("0", "2"):
        s, _ = go(monkeypatch, Hand(cls="disconnect", holds=S), OPEN, miss=miss)
        t = s.system()
        assert SS.ENDS_AT_HOSE in t and "12 mm" in SS.ENDS_AT_HOSE and ", not_run" in t and "{" not in SS.ENDS_AT_HOSE and SS.ENDS_AT_RELEASE not in t and (SS.ENDS_AT_LET_GO in t) == (miss == "2")
    assert go(monkeypatch, Hand(cls="connect", holds=S, mm=80), OPEN, miss="2")[1] == ["move"]


@pytest.mark.parametrize("on, held", [("connect", ("connect",)), ("disconnect", ("disconnect",)), ("connect,disconnect", ("connect", "disconnect")), ("1", ("connect", "disconnect")), ("0", ()), ("", ())])
def test_by_the_kind_of_step(monkeypatch, on, held):
    """connect at 12 mm, disconnect as today; 1 stays both (the rehearsal of next_g4 stands on it)"""
    for cls in ("connect", "disconnect"):
        s, acts = go(monkeypatch, Hand(cls=cls, holds=S, mm=18), OPEN, on=on)
        assert acts == (["move"] if cls in held else ["move", "hand", "move"]), (on, cls)
        assert (SS.ENDS_AT_HOSE in s.system()) == (cls in held) and (", not_run" in s.system()) == (cls in held)
    assert not SS.hose_waits("place") and not SS.hose_waits(None)


def test_split_the_disconnect_keeps_the_rule_for_every_hand(monkeypatch):
    """with STOP_ON_MISS=2 beside it: a disconnect 18 mm short opens as today, one 80 mm short does not; a connect not from 12 mm on"""
    for cls, mm, acts in (("disconnect", 18, ["move", "hand", "move"]), ("disconnect", 80, ["move"]), ("connect", 18, ["move"]), ("connect", 11, ["move", "hand", "move"])):
        assert go(monkeypatch, Hand(cls=cls, holds=S, mm=mm), OPEN, on="connect", miss="2")[1] == acts, (cls, mm)
