"""HOST2_HOLDER_LIES: the powder pressed into an X-ray holder leaves it only past 90 deg of lean; any other vessel, and the setting off, as before."""
import pytest

from rua.skills.pour import judge as J
from rua.tests.test_scrape3_1222 import BOAT, PLATE, _tipped


def tip(mp, asset, cid, on, end, **kw):
    mp.setenv("HOST2_HOLDER_LIES", "1" if on else "0")
    was = J.PourWatch.readout
    with mp.context() as m:
        m.setattr(J.PourWatch, "readout", lambda self, ctx: was(self, dict(ctx, container=cid)))
        return _tipped(m, asset, kw.pop("fill", 0.039), end=end, **kw)


def test_the_holder_leaned_as_far_as_was_paid_gives_nothing_any_more(monkeypatch):
    for deg in (28.0, 33.0, 55.0, 80.0, 89.0):
        assert tip(monkeypatch, PLATE, "xrd_holder_1", False, deg)["code"] == "OK"
        r = tip(monkeypatch, PLATE, "xrd_holder_1", True, deg)
        assert r["code"] == "NO_FLOW" and not r["success"] and r["into_opening_ml"] == 0.0 and r["lies_deg"] == 90.0, (deg, r)


def test_turned_over_it_is_poured_or_spilled_by_where_its_lip_is(monkeypatch):
    r = tip(monkeypatch, PLATE, "xrd_holder_1", True, 100.0)
    assert r["code"] == "OK" and r["success"] and abs(r["into_opening_ml"] - 0.039) < 1e-6
    assert tip(monkeypatch, PLATE, "xrd_holder_1", True, 100.0, off_from=0.0)["code"] == "SPILLED"
    assert tip(monkeypatch, PLATE, "xrd_holder_1", True, 100.0, off_from=89.0)["code"] == "SPILLED"      # over the mouth on the way, beside it when it is over: beside
    assert J.lies_to("xrd_holder_2") == 90.0


def test_every_other_vessel_and_the_setting_off_are_as_before(monkeypatch):
    for cid in ("boat_1", "crucible_1", "autosorb_tube_1", None):
        for deg in (20.0, 40.0, 115.0):
            assert tip(monkeypatch, BOAT, cid, True, deg) == tip(monkeypatch, BOAT, cid, False, deg)
    monkeypatch.setenv("HOST2_HOLDER_LIES", "0")
    assert J.lies_to("xrd_holder_1") == J.DRY_LIES_DEG == 25.0


def test_what_the_model_is_told_says_the_same_angle(monkeypatch):
    more = pytest.importorskip("rua.skills.pour.more")
    from rua.skills import _facts as F
    import inspect

    assert "lies_words(src)" in inspect.getsource(F) and "float(r.get(\"lies_deg\") or 0.0)" in inspect.getsource(more.of)      # the sentence of the facts, and the angles of the live line


def test_how_far_the_filled_holder_may_lean_while_it_is_carried_is_not_loosened(monkeypatch):
    from rua.skills import _spill as SP
    import inspect

    assert "DRY_LIES_DEG" in inspect.getsource(SP._limit) and "lies_to" not in inspect.getsource(SP)


def _track(PC, pr, steps):
    """[(tilt, mm the lip is beside the mouth's axis)] -> the watch's track over a mouth 0.45 m up, 22 mm in radius."""
    import math

    import numpy as np

    out = []
    for deg, mm in steps:
        th = math.radians(deg)
        ax, dn = np.array([0.0, -math.sin(th), math.cos(th)]), np.array([0.0, -math.cos(th), -math.sin(th)])
        lip = np.array([1e-3 * mm, 0.0, 0.5])
        out.append((deg, [float(c) for c in lip - pr["z_lip"] * ax - pr["r_lip"] * dn], [math.sin(th / 2), 0.0, 0.0, math.cos(th / 2)], [0.0, 0.0, 0.0]))
    return out


def test_nothing_is_paid_that_was_not_paid_before(monkeypatch):
    """18:45: leaned beside the mouth on the way it is lost as before; every way that is poured now was poured by the old count too (and the other way round not)."""
    import random

    from rua.tests.test_scrape3_1222 import _pour_model

    PC = _pour_model(monkeypatch)
    pr = PC.profile(PLATE)
    if pr is None:
        pytest.skip("no labware data on this machine")
    op, rnd, n = (0.45, 0.022), random.Random(7), {"both": 0, "old only": 0, "new only": 0}

    def ok(steps, on):
        monkeypatch.setenv("HOST2_HOLDER_LIES", "1" if on else "0")
        into, beside, _left = J.split(PC, pr, 0.039e-6, J.leaves(_track(PC, pr, steps), "xrd_holder_1", PC, pr, op), op)
        return into >= 0.95 * 0.039 and beside <= 0.05 * 0.039
    assert not ok([(60.0, 60.0), (95.0, 0.0)], True) and not ok([(60.0, 60.0), (95.0, 0.0)], False)      # leaned 60 deg on the way, then turned over above the mouth
    assert ok([(20.0, 60.0), (30.0, 5.0), (95.0, 5.0)], True)
    for _ in range(3000):
        tilts = sorted(rnd.uniform(1.0, 130.0) for _ in range(rnd.randint(1, 6)))
        o, w = (ok(st, b) for st in [[(t, rnd.choice((0.0, 10.0, 21.0, 23.0, 60.0))) for t in tilts]] for b in (False, True))
        n["both" if o and w else "old only" if o else "new only" if w else "both"] += 1 if o or w else 0
    assert n["new only"] == 0 and n["both"] > 50 and n["old only"] > 50, n


def test_the_check_and_the_live_line_say_both_angles(monkeypatch):
    from rua.skills.pour import more as PM

    monkeypatch.setenv("HOST2_HOLDER_LIES", "1")
    s = J.lies_words("xrd_holder_1")
    assert "beside the receiver's opening it has fallen beside" in s and "25 deg" in s and "90 deg" in s
    assert J.lies_words("boat_1") == "it lies still up to a tilt of 25 deg; then, "
    assert PM.beside_words({"beside_deg": 25.0}).endswith("from 25 deg)") and PM.beside_words({}) == ""
    r = tip(monkeypatch, PLATE, "xrd_holder_1", True, 100.0)
    assert r["beside_deg"] == 25.0 and "beside_deg" not in tip(monkeypatch, PLATE, "xrd_holder_1", False, 100.0)
