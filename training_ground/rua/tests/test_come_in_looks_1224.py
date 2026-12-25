"""HOST2_COME_IN_LOOKS=N (rua/bodies/unitree_g1d_dex3/comein.py): come_in looks at no more than N ways before it answers; 0 = every one, as before.
A base move with a cap in a hand deep in a fume hood took 460 s for a true refusal: 12 turns x up to 8 lines, each a whole search, twice in a fold."""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_come_in_1222 as G  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import around as AW, comein as CI  # noqa: E402

CASE = G.SEEN[1]


def shut_in(monkeypatch, free_at=None):
    """One of the training's starts; the look number free_at finds a free way, no other one.  -> (outcome, the turns that were looked at)"""
    s, seen = G.robot(*CASE[1:]), []
    s.only_free, s._refuse = False, lambda c, r, m: dict(control=c, status="refused", reason=r, message=m, steps=0)
    s._outcome = lambda c, st, n, r=None, m="", **k: dict(control=c, status=st, steps=n, reason=r, message=m, **k)

    def look(ses, tasks, *a, **k):
        seen.append(tasks)
        return None if len(seen) == free_at else types.SimpleNamespace(Q=None, goals=None, info={"in_the_way": ["a shelf"], "runs_into": True})
    monkeypatch.setattr(AW, "look", look)
    monkeypatch.setenv("HOST2_FOLD_CLEAR", "1")
    return CI.come_in(s, [CASE[4]]), seen


def test_the_switch(monkeypatch):
    for value, most in ((None, 0), ("", 0), ("0", 0), ("no", 0), ("-3", 0), ("12", 12)):
        monkeypatch.delenv(CI.ENV_LOOKS, raising=False) if value is None else monkeypatch.setenv(CI.ENV_LOOKS, value)
        assert CI.most_looks() == most, value


def test_with_it_the_same_answer_after_so_many(monkeypatch):
    full, seen = shut_in(monkeypatch)
    assert len(seen) > 12 and full["status"] != "reached", (len(seen), full)      # without it every way is looked at
    monkeypatch.setenv(CI.ENV_LOOKS, "12")
    o, seen = shut_in(monkeypatch)
    assert len(seen) == 12 and o == full, (len(seen), o, full)


@pytest.mark.parametrize("at", [1, 5, 12])
def test_a_free_way_among_them_is_gone(monkeypatch, at):
    full, _ = shut_in(monkeypatch, at)
    monkeypatch.setenv(CI.ENV_LOOKS, "12")
    o, seen = shut_in(monkeypatch, at)
    assert len(seen) == at and o["status"] == "reached" and o == full, o
