"""--held-end (rl_lab/reward.py): what a place that ran out of turns with its thing still in the hand is paid for having got nearer.  Switch not set = as before."""
import inspect

from rua.rl_lab import loop as LO
from rua.rl_lab import reward as RL
from rua.tests import test_rl_reward_1222 as T


def outcome(in_hand=True, cls="place", ok=False, end="turns_used", **kw):
    r = T.row([0.0, 0.2, 1.0 if ok else 0.4], cls=cls, k=1, end=end, **({"ok": True} if ok else {}))
    for s in r["reward"]:
        s["terms"] = {"in_hand": in_hand}
    v = RL.verb_of(r)
    st = RL.score([("d", [v], [], "/nonexistent")], None, write=False, **kw)
    return round(v["outcome"], 3), st["S"]


def test_off_is_as_before_and_one_is_off():
    assert outcome() == outcome(held_end=1.0) == outcome(held_end=None) and outcome()[0] == 0.2


def test_only_a_place_that_ran_out_of_turns_with_its_thing_in_the_hand_is_paid_less():
    assert outcome(held_end=0.0)[0] == 0.0 and outcome(held_end=0.5)[0] == 0.1
    assert outcome(in_hand=False, held_end=0.0) == outcome(in_hand=False)          # let go: as before
    assert outcome(cls="pick", held_end=0.0) == outcome(cls="pick")                # no other verb
    assert outcome(ok=True, held_end=0.0) == outcome(ok=True)                      # done stays done
    assert outcome(end="done", held_end=0.0) == outcome(end="done")                # its own done() has its own switch (--wrong-done)


def test_the_score_does_not_change():
    assert outcome(held_end=0.0)[1] == outcome()[1]


def test_the_loop_can_ask_for_it():
    src = inspect.getsource(LO)
    assert "held_end" in LO.CONTROL and '"--held-end"' in src and '"blocked_grip", "held_end"):' in src
