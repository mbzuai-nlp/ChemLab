"""HOST2_HELD_AT_END, a pick's thing that slips out of the fingers in the last moment is not in the hand."""
import pytest

from rua.skills import _in_hand as IH

from .test_judge_state_1223 import hold, pick


@pytest.mark.parametrize("on,rows,want", [
    (False, [(1.0, True, 1.0), (0.2, False, 0.0, 30.0)], "OK"),              # run2 to run4: 3 of 1,971 done picks were falling, 17 to 46 mm lower than a turn before
    (True, [(1.0, True, 1.0), (0.2, False, 0.0, 30.0)], "PICK_FAILED"),
    (True, [(1.0, True, 1.0), (0.04, False, 1.0)], "OK"),                    # a flicker of two readings
    (True, [(1.0, True, 1.0)], "OK"),
    (False, [(1.0, True, 1.0), (0.04, False, 0.0, 33.0)], "OK"),             # free for one reading, 17 mm lower: the records' shortest fall
    (True, [(1.0, True, 1.0), (0.04, False, 0.0, 33.0)], "PICK_FAILED"),     # (a grip at one of the last three readings alone let it through: seen in the simulator)
    (True, [(1.0, True, 1.0), (0.04, False, 1.0, 47.0)], "OK"),              # a flicker while it swings 3 mm
    (True, [(1.0, True, 1.0), (0.1, True, 1.0, 30.0)], "OK"),                # a hand that sinks with it
    (True, [(1.0, True, 1.0), (0.4, False, 1.0), (0.04, True, 1.0)], "PICK_FAILED"),      # the older rule stands beside it: it never makes a pick
])
def test_held_at_the_end(monkeypatch, on, rows, want):
    monkeypatch.setattr(IH, "AT_END", on)
    ctx, i = hold(rows, want == "OK", monkeypatch)
    assert ctx["hold_watch"].at_end is on and pick(i, ctx)["code"] == want


def test_only_the_pick(monkeypatch):
    monkeypatch.setattr(IH, "AT_END", True)
    s = hold([(0.1, True, 1.0)], True, monkeypatch)[0]["hold_watch"].sess
    assert [c for c in ("pick", "place", "swirl", "pour", "uncap", "recap") if IH.watch(s, "t", cls=c).at_end] == ["pick"]


def test_the_rule_says_it():
    import os
    import subprocess
    import sys

    for v, say in (("0", False), ("1", True)):
        out = subprocess.run([sys.executable, "-c", "from rua.skills import _in_hand as I; print(I.RULE['pick'], '|', I.RULE['place'])"], env=dict(os.environ, HOST2_HELD_STEADY="1", HOST2_HELD_AT_END=v),
                             capture_output=True, text=True, check=True).stdout
        a, b = out.split("|")
        assert ("still grips it at the end of the 0.5 s" in a) is say and "still grips it" not in b


# A cuvette let fall by hand in the simulator (lab 4, slot 89: picked up, lifted 100 mm, the fingers opened): its height every 1/60 s (mm), and at which of these moments the step took
# a reading.  The hand gripped it at the readings up to moment 1 and at none after.  The first form of the rule ("a grip at one of the last three readings") said OK at all of the first nine moments.
FALL_MM = [0.0, -0.4, -3.2, -8.7, -16.8, -27.7, -41.3, -57.6, -76.6, -98.2, -98.8, -97.9, -97.4, -97.4, -97.6, -97.8, -97.1, -96.5, -95.9, -95.3, -94.7]
READ_AT = (0, 1, 6, 11, 16)
STOOD_MM = -98.0                 # the height it was picked up from


def fell(i, at_end):
    """The step's HoldWatch as it stood at moment i of the fall: its rows, its own reading of the grip and its height now."""
    w = object.__new__(IH.HoldWatch)
    z = lambda k: 1.0 + 1e-3 * FALL_MM[k]  # noqa: E731
    w.rows = ([(0.0, True, True, True, z(0))] * 5 + [(0.0, k <= 1, k <= 1, True, z(k)) for k in READ_AT if k <= i])[-7:]
    w.alone, w.had, w.at_end = False, False, at_end
    w._read = lambda: (i <= 1, i <= 1, True)
    w._at = lambda: [0.0, 0.0, z(i)]
    w._clear = lambda: FALL_MM[i] - STOOD_MM >= IH.LEFT_MM
    return w


def test_a_cuvette_that_falls_as_it_fell_in_the_simulator():
    old, new = ([fell(i, on).carried() for i in range(len(FALL_MM))] for on in (False, True))
    assert old == [True] * 9 + [False] * 12                    # as the older rule judged it there: done until it lay on the bench again
    assert new == [True] * 3 + [False] * 18                    # in the hand while it has sunk 3 mm, not from 9 mm on
    first = [any(r[1] for r in fell(i, True).rows[-IH.END_N:]) and old[i] for i in range(len(FALL_MM))]
    assert first == old                                        # why the first form changed nothing: a grip up to three readings old is always there while the thing falls
