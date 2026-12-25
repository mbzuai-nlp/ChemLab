"""HOST2_IN_HAND_NOW: a pick's line says "in the hand" only while what the judge samples holds at that moment; HOST2_TOUCH_NOW also tells a touch the older reading calls
"not held" (from 0.3 N on); HOST2_HOLD_SHARES: what the last 0.5 s held, in the verdict's record only."""
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.skills import _facts as F
from rua.skills import _in_hand as IH
from rua.skills import _now as NW

from .test_judge_state_1223 import hold, pick


class Watch:
    ALONE_N, n = 0.05, "t"

    def __init__(self, push=0.0, grips=True, bears=True, had=False, alone=True, was=False):
        self.f, self.g, self.b, self.had, self.alone, self.was = push, grips, bears, had, alone, was

    def push(self):
        return (0.0, self.f, 0.0)

    def _read(self):
        return self.g, self.b, not self.alone or self.f < self.ALONE_N

    def touched(self):
        return self.was

    def carried(self):
        return not self.was

    def by(self):
        return ["rack_a"] if self.f else []


def said(monkeypatch, w, now="1", touch="1", held=True, hand="left", kind="pick"):
    monkeypatch.setenv("HOST2_IN_HAND_NOW", now)
    monkeypatch.setenv("HOST2_TOUCH_NOW", touch)
    monkeypatch.setattr(NW, "_called", lambda k: k)
    monkeypatch.setattr(F, "item", lambda s, c: {"n": "t", "base": [0.0, 0.0, 1.061], "tilt": 1.0, "held": held, "where": "", "cap": None})
    monkeypatch.setattr(F, "at", lambda s, p: list(p))
    monkeypatch.setattr(F, "hand_of", lambda s, it: hand)
    s = NS(ad=NS(observe=lambda bs: {"hands": {}}), bs=None, reward_mem={("now0", "tube"): [0.0, 0.0, 1.0]}, ctx={"hold_watch": w})
    return NW._stands(dict(NW._thing(s, "tube"), kind=kind))


IN = "in the left hand, 61 mm above where it stood"
NOT = "gripped by the left hand, 61 mm above where it stood, not in it as this step counts it at this moment: "


@pytest.mark.parametrize("push, held, want", [
    (0.05, True, IN + "; touches rack_a now (0.05 N)"), (0.29, True, IN + "; touches rack_a now (0.29 N)"),
    (3.44, False, IN + "; touches rack_a now (3.44 N)"), (4.30, False, IN + "; touches rack_a now (4.30 N)"),      # said nothing: held() is no from 0.3 N on (run4: 4 of the 6 that touched something)
    (0.02, True, IN), (0.0, True, IN)])
def test_a_strong_touch_is_told_like_a_weak_one(monkeypatch, push, held, want):
    assert said(monkeypatch, Watch(push), now="0", held=held) == want
    assert said(monkeypatch, Watch(push), now="0", touch="0", held=held) == IN


@pytest.mark.parametrize("w, want", [
    (dict(push=3.44), NOT + "touches rack_a (3.44 N)"), (dict(push=0.05), NOT + "touches rack_a (0.05 N)"), (dict(push=0.02), IN), (dict(), IN),
    (dict(bears=False), NOT + "the hand carries less than half of its weight"),
    (dict(push=0.8, bears=False), NOT + "touches rack_a (0.80 N), the hand carries less than half of its weight"),
    (dict(grips=False, bears=False), NOT.replace("gripped by", "at the fingers of") + "no hand grips it"),
    (dict(push=3.44, had=True), IN), (dict(push=3.44, alone=False), IN)])                                             # a place; a step that does not ask what touches it
def test_in_the_hand_only_while_it_holds_now(monkeypatch, w, want):
    assert said(monkeypatch, Watch(**w)) == want


def test_a_touch_for_most_of_the_time_keeps_its_own_line(monkeypatch):
    a, b = (said(monkeypatch, Watch(0.4, was=True), now=v) for v in "01")
    assert a == b and "still touches: rack_a" in a


def test_no_watch_no_change(monkeypatch):
    assert said(monkeypatch, None) == IN


ROWS = [[(1.0, True, 1.0)], [(1.0, True, 1.0), (0.4, False, 0.0)], [(0.3, True, 1.0), (0.2, False, 1.0)]]


@pytest.mark.parametrize("rows", ROWS)
def test_the_shares_are_a_record_and_the_verdict_stays(monkeypatch, rows):
    codes = []
    for v in "01":
        monkeypatch.setenv("HOST2_HOLD_SHARES", v)
        ctx, i = hold(rows, True, monkeypatch)
        w = ctx["hold_watch"]
        before = [tuple(r) for r in w.rows]
        r = IH.shares(w)
        assert [tuple(x) for x in w.rows] == before
        codes.append(pick(i, ctx)["code"])
        if v == "0":
            assert r is None
            continue
        n = len(before)
        assert r["readings"] == n and r["gripped"] == round(sum(bool(x[1]) for x in before) / n, 2) and r["carried"] == round(sum(bool(x[2]) for x in before) / n, 2)
        assert (r["touched"] is None) is (not w.alone)
    assert codes[0] == codes[1]


def test_shares_of_nothing_and_of_a_broken_watch(monkeypatch):
    monkeypatch.setenv("HOST2_HOLD_SHARES", "1")
    assert IH.shares(None) is None and IH.shares(()) is None and "error" in IH.shares(NS(rows=None))


def test_no_text_reads_the_shares():
    top = Path(IH.__file__).resolve().parents[1]
    has = sorted(str(p.relative_to(top)) for p in top.rglob("*.py") if "/tests/" not in str(p) and re.search(r"hold_window", p.read_text(errors="ignore")))
    assert has == ["host2/session.py"]
