"""HOST2_STOP_ON_MISS: a block of the model's code ends at a move that missed; the calls after it are not run, not counted, and named.  No simulator."""
import importlib.util
import math
from pathlib import Path

import pytest

from rua.host2 import step_session as SS
from rua.tests.test_why_pipette_1222 import Host, code, fed, session

G = [0.50, 0.20, 1.10]


def out(st, why=None, mm=0.0, **k):
    return dict({"status": st, "reason": why, "hands": {"left": {"xyz": [G[0] + mm / 1e3, *G[1:]]}, "right": {"xyz": [0.4, -0.2, 1.1]}}}, **k)


MOVE = {"control": "move", "hand": "left", "xyz": G}


@pytest.mark.parametrize("asked, o, miss", [
    (MOVE, out("reached"), False),
    (MOVE, out("refused", "IK_UNREACHABLE"), True),
    (MOVE, out("stopped", "goal_inside", 31), True),
    (MOVE, out("stopped", "goal_inside", 29), False),
    (MOVE, out("stopped", "in_the_way", 190), True),
    (MOVE, out("stopped", "contact", 60, contact_at=[0.56, 0.20, 1.05]), True),
    (MOVE, out("stopped", "contact", 60, contact_at=[0.51, 0.21, 1.10]), False),             # it met what stands where it was sent
    (dict(MOVE, push_n=20), out("stopped", "contact", 60, contact_at=[0.56, 0.20, 1.05]), False),
    (dict(MOVE, push_n=20), out("refused", "OFF_THE_LINE"), True),
    (MOVE, out("stopped", "held_part", 300, went_as={"angle_deg": 20}), False),              # a hand on a door goes round its hinge
    (MOVE, out("stopped", "contact", 300, arc_only_deg=2.0), False),
    (MOVE, {"status": "stopped", "reason": "no_progress"}, False),                          # no place said: nothing claimed
    ({"control": "move_both", "left": {"xyz": G}, "right": {"xyz": [0.4, -0.2, 1.1]}}, out("stopped", "contact", 80), True),
    ({"control": "move_both", "left": {"xyz": G}, "right": {"xyz": [0.4, -0.2, 1.1]}}, out("stopped", "contact", 10), False),
    ({"control": "turn", "hand": "left"}, out("refused", "IK_UNREACHABLE"), False),
    ({"control": "hand", "hand": "left"}, out("stopped", "contact", 60), False),
])
def test_what_is_a_miss(asked, o, miss):
    assert SS.missed(asked, o) is miss


class Short(Host):
    """The left hand stops 50 mm before every goal at x > 0.45."""

    def act(self, action):
        r = super().act(action)
        if action["control"] == "move" and action["xyz"][0] > 0.45:
            h = self.h[action["hand"]]
            h["xyz"][0] -= 0.05
            r["state"] = self.state()
            r["outcome"].update(status="stopped", reason="goal_inside", hands=r["state"]["hands"])
        return r


BLOCK = code("r = move('left', [0.55, 0.20, 1.10])", "g = hand('left', 'pinch', -1)", "print(g['status'])", "move('left', [0.40, 0.20, 1.20])", "s = state()", "print('ran on')")
NEXT = code("move('left', [0.40, 0.20, 1.10])", "hand('left', 'pinch', -1)")


def go(monkeypatch, on, replies=(BLOCK, NEXT)):
    monkeypatch.setenv("HOST2_STOP_ON_MISS", on)
    s, h = session(list(replies) + [code("done()")], Short())
    s.run()
    return s, [(a["control"], a.get("value")) for a in h.acts]


def test_the_calls_after_a_miss_are_not_run_and_named(monkeypatch):
    s, acts = go(monkeypatch, "1")
    t = fed(s)
    assert acts[:3] == [("move", None), ("move", None), ("hand", -1)] and "not_run" in t and "ran on" in t                    # the next block runs as any other
    assert "[not run: 2 robot calls after call 1, which missed: hand(left), move(left)]" in t and t.count("[not run:") == 1
    assert s.timing[0]["not_run"] == 2 and s.timing[0]["n_prims"] == 1 and "not_run" not in s.timing[1] and s.errors == 0 and s.rejected == 0
    assert "1. move(left" in t and "\n[state]" in t.replace("after turn", "")


def test_switched_off_it_is_as_before(monkeypatch):
    s, acts = go(monkeypatch, "0")
    assert acts[:3] == [("move", None), ("hand", -1), ("move", None)] and "not run" not in fed(s) and "not_run" not in s.timing[0]
    assert "one that is refused or stopped does not end the block, the\n  next ones can look at its r['status']. Variables and functions you define stay for later turns." in s.system()
    old = Path(SS.__file__).with_name("step_session.py.bak_1223_audit_env")
    if old.exists():                                                                           # the text of the version before, letter by letter
        from importlib.machinery import SourceFileLoader
        sp = importlib.util.spec_from_loader("old_step", SourceFileLoader("old_step", str(old)))
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        fill = dict(manual="M", turns=12, prims=12, wall_note="", cut_note="", pictures="", target="", maxp_note="", functions="F")
        assert m.SYSTEM.format(**fill) == SS.SYSTEM.format(**fill, block_rule=SS.GOES_ON, not_run="")


def test_the_text_says_the_rule_and_no_advice(monkeypatch):
    monkeypatch.setenv("HOST2_STOP_ON_MISS", "1")
    s, _ = session([code("done()")], Short())
    t = s.system()
    assert "a move that missed ends them" in t and "more\n  than 30 mm from its goal" in t and "not_run)" in t and "does not end the block" not in t
    assert "{" not in SS.ENDS_AT_MISS and math.isclose(SS.MISS_M, 0.030)


def test_a_loop_that_waits_for_reached_ends(monkeypatch):
    s, acts = go(monkeypatch, "1", (code("r = {'status': ''}", "while r['status'] != 'reached':", "    r = move('left', [0.55, 0.20, 1.10])"),))
    assert len(acts) == 1 or acts[1][0] == "done" and "the block ended at the move that missed" in fed(s)
    assert s.timing[0]["not_run"] == SS.NOT_RUN_MAX and s.errors == 0


def test_done_still_ends_the_step_on_the_last_turn(monkeypatch):
    monkeypatch.setenv("HOST2_STOP_ON_MISS", "1")
    monkeypatch.setenv("RUA_TURNS", "1")
    s, h = session([code("move('left', [0.55, 0.20, 1.10])", "hand('left', 'open')", "done()")], Short())
    s.run()
    assert s.done_called and [a["control"] for a in h.acts] == ["move", "done"]


def test_a_verbs_row_counts_them():
    import inspect

    from rua.host2.labtask import run
    assert '"not_run"' in inspect.getsource(run)


# ---------------------------------------------------------------- value 2: only a hand that would let go of something after a move that missed

class Holding(Short):
    """The left hand holds a bottle until it opens; its moves to x > 0.45 stop ``short`` m before the goal."""
    short = 0.12

    def state(self):
        s = super().state()
        s["hands"]["left"]["holding"] = "bottle_1" if getattr(self, "has", True) else None
        return s

    def act(self, action):
        if action["control"] == "hand" and action["hand"] == "left":
            self.has = not (action.get("shape") == "open" or (action.get("value") or 0) >= 0)
        r = Host.act(self, action)
        if action["control"] == "move" and action["hand"] == "left" and action["xyz"][0] > 0.45:
            self.h["left"]["xyz"][0] -= self.short
            r["state"] = self.state()
            r["outcome"].update(status="stopped", reason="goal_inside", hands=r["state"]["hands"])
        r["state"] = self.state()
        return r


def play(monkeypatch, *lines, on="2", short=0.12, has=True, second=("move('left', [0.40, 0.20, 1.10])", "hand('left', 'open')")):
    monkeypatch.setenv("HOST2_STOP_ON_MISS", on)
    h = Holding()
    h.short, h.has = short, has
    s, h = session([code(*lines), code(*second), code("done()")], h)
    s.run()
    return s, [(a["control"], a.get("hand")) for a in h.acts], fed(s)


FAR, OPEN = "move('left', [0.55, 0.20, 1.10])", "hand('left', 'open')"


def test_a_full_hand_is_not_opened_after_a_miss(monkeypatch):
    s, acts, t = play(monkeypatch, FAR, "print(hand('left', 'open')['status'])", "move('left', [0.40, 0.20, 1.20])")
    assert acts == [("move", "left"), ("move", "left"), ("hand", "left"), ("done", None)] and s.timing[0]["not_run"] == 2 and "\nnot_run" in t        # the next turn opens it, if it wants to
    assert "[not run: 2 robot calls: hand(left), move(left); the left hand, which holds bottle_1, was not opened: its last move, call 1, ended 120 mm from its goal]" in t


@pytest.mark.parametrize("lines, k", [
    ((FAR, OPEN), dict(short=0.045)),                                                          # nearer than 50 mm
    ((FAR, OPEN), dict(has=False)),                                                            # nothing in the hand
    ((FAR, "hand('left', 'pinch', -1)", "move('left', [0.40, 0.20, 1.20])"), {}),              # closed again, lifted
    ((FAR, "move('left', [0.40, 0.20, 1.10])", OPEN), {}),                                     # its last move arrived
    ((FAR, "hand('right', 'open')"), {}),                                                      # the other hand, empty
    ((FAR, OPEN), dict(on="0")),
])
def test_everything_else_runs_on(monkeypatch, lines, k):
    s, acts, t = play(monkeypatch, *lines, **k)
    assert len(acts) == len(lines) + 3 and "not_run" not in s.timing[0] and "[not run:" not in t


def test_the_text_of_value_2(monkeypatch):
    monkeypatch.setenv("HOST2_STOP_ON_MISS", "2")
    t = session([code("done()")], Short())[0].system()
    assert SS.GOES_ON.split(",")[0] in t and "A call that would open a hand that holds something is not run, and ends the block, when that hand's last move in it was refused or stopped more than 50 mm" in " ".join(t.split()) and "not_run)" in t
    assert "a move that missed ends them" not in t and "{" not in SS.ENDS_AT_LET_GO


def test_an_uncap_may_let_the_loose_cap_go_anywhere(monkeypatch):
    """value 2 leaves uncaps alone (run4: 40 of the 49 it would have stopped were done, 46 of the 76 others), neither the rule nor its sentence; every other verb keeps both."""
    def one(verb, on):
        monkeypatch.setenv("HOST2_STOP_ON_MISS", on)
        h = Holding(verb)
        h.has = True
        s, h = session([code("move('left', [0.55, 0.20, 1.10])", "hand('left', 'open')"), code("done()")], h)
        s.run()
        return s.system(), [a["control"] for a in h.acts], fed(s)
    for verb, held in (("uncap", False), ("place", True), ("recap", True), ("pour", True), ("pipette", True)):
        text, acts, t = one(verb, "2")
        assert ("was not opened" in t) is held and ("hand" in acts) is not held and ("not_run" in text) is held, verb
    assert one("uncap", "2") == one("uncap", "0")                                              # letter by letter as with the switch off
    assert not SS.keeps_hold("uncap")
    monkeypatch.setenv("HOST2_STOP_ON_MISS", "2")
    assert SS.keeps_hold() and SS.keeps_hold("place") and not SS.keeps_hold("uncap")
