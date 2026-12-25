"""HOST2_POUR_LIP: a pour's turn() ends once where what the vessel holds stands at its lip, in every pour alike, and says as a measured fact where the lip is."""
import math
import re
from types import SimpleNamespace as NS

import pytest

from rua.skills.pour import closed as CL, more as PM
from rua.tests.test_pour_more_1223 import TUBE, pc, reading, turned, world      # noqa: F401 - pc is a fixture


def pour(pc, monkeypatch, lean=10.0, at=(0.5, 0.0, 1.1), r=None, held="src", shut=False):      # noqa: F811
    monkeypatch.setenv("HOST2_POUR_LIP", "1")
    s = world(pc, monkeypatch, TUBE, at, turned((0, 1, 0), lean))
    pose, now = s.inner.pose, {"lean": lean}
    s.inner.pose = lambda n: (pose(n)[0], turned((0, 1, 0), now["lean"])) if n == "src" else pose(n)
    s.inner.tilt_deg = lambda q: math.degrees(math.acos(max(-1.0, min(1.0, pc.qapply(q, (0.0, 0.0, 1.0))[2]))))
    s.ctx["pour_watch"].readout = lambda _c: r or reading(10.0, 10.0)
    s.ad = NS(gripped=lambda _bs, h: held if h == "right" else None)
    monkeypatch.setattr(CL, "closed", lambda _i, n: shut)
    return s, now


def sweep(watch, now, to=100.0, lag=0.0):
    """The lean at which the turn ends, 0.2 deg a step; None: it goes to its end."""
    while now["lean"] < to:
        now["lean"] += 0.2
        if watch(lag):
            return now["lean"]
    return None


TURN = {"control": "turn", "hand": "right"}


def test_it_ends_once_just_under_the_first_drop(pc, monkeypatch):      # noqa: F811
    s, now = pour(pc, monkeypatch)
    runs = PM.of(s, reading(10.0, 10.0))["runs_deg"]
    at = sweep(PM.lip_watch(s, TURN), now)
    assert runs - 0.5 <= at < runs
    assert PM.lip_watch(s, TURN) is None               # the next turn goes on
    now["lean"] = 5.0
    assert PM.lip_watch(s, TURN) is None               # and no other one of this pour ends there


def test_what_the_hand_is_behind_counts(pc, monkeypatch):      # noqa: F811
    s, now = pour(pc, monkeypatch)
    runs = PM.of(s, reading(10.0, 10.0))["runs_deg"]
    at = sweep(PM.lip_watch(s, TURN), now, lag=2.0)
    assert runs - 2.5 <= at < runs - 2.0


@pytest.mark.parametrize("x", (0.5, 0.45, 0.2))
def test_in_every_pour_alike(pc, monkeypatch, x):      # noqa: F811
    """over the mouth, beside it, far off: the same tilt, and only the measured number differs."""
    s, now = pour(pc, monkeypatch, at=(x, 0.0, 1.1))
    at = sweep(PM.lip_watch(s, TURN), now)
    assert at == pytest.approx(PM.of(s, reading(10.0, 10.0))["runs_deg"], abs=0.6)
    t = PM.at_lip(s)
    m = re.fullmatch(r"the liquid stands at the lip; the lip's lowest point is ([\d.]+) mm beside the middle of tgt's mouth \(opening: (\d+) mm radius\)", t)
    assert m, t
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    assert abs(float(m[1]) - PM.now(s, reading(10.0, 10.0), None)["side_mm"]) <= 0.6      # the number of the [target] line
    assert not re.search(r"not over|spill|wrong|should|must|move", t)


def test_a_solid_is_called_so(pc, monkeypatch):      # noqa: F811
    s, _ = pour(pc, monkeypatch)
    s.ctx["plan"] = {"solid": True}
    assert PM.at_lip(s).startswith("the solid stands at the lip; ")


def test_turns_that_do_not_end_there(pc, monkeypatch):      # noqa: F811
    s, now = pour(pc, monkeypatch)
    assert PM.lip_watch(s, {"control": "move", "hand": "right"}) is None and PM.lip_watch(s, {"control": "turn", "hand": "left"}) is None
    now["lean"] = PM.of(s, reading(10.0, 10.0))["runs_deg"] + 1.0
    assert PM.lip_watch(s, TURN) is None and "pour_lip" not in s.ctx      # it runs already
    s, _ = pour(pc, monkeypatch, shut=True)
    assert PM.lip_watch(s, TURN) is None               # its cap is on
    s, _ = pour(pc, monkeypatch, r=reading(10.0, 5.0, into=5.0))
    assert PM.lip_watch(s, TURN) is None               # what was asked is in
    s, now = pour(pc, monkeypatch)
    w = PM.lip_watch(s, TURN)
    now["lean"] = 2.0
    assert not w(0.0) and "pour_lip" not in s.ctx      # turned back
    monkeypatch.setenv("HOST2_POUR_LIP", "0")
    assert PM.lip_watch(s, TURN) is None


def test_a_reading_that_fails_does_not_keep_the_turn_back(pc, monkeypatch):      # noqa: F811
    s, _ = pour(pc, monkeypatch)
    s.ctx["pour_watch"].readout = lambda _c: 1 / 0
    assert PM.lip_watch(s, TURN) is None and "ZeroDivisionError" in s.ctx["pour_lip_error"]
