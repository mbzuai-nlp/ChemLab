"""HOST2_OVERFLOW (rua/skills/pour/overflow.py): what is poured into a receiver above its brim ran over, in the pour's judge as in the lab's own books; no right pour becomes wrong by it."""
import math
import types

import pytest

from rua.skills import _now as NW
from rua.skills.pour import overflow as OV
from rua.skills.pour.judge import PourWatch
from rua.tests.test_pour_more_1223 import LITRE, TUBE, pc, pytestmark, turned, world  # noqa: F401 - the build's own pour model

NS = types.SimpleNamespace
VIAL, TUBE50, BEAKER = "labware.agilent_vial_2ml_screw", "labware.falcon_tube_50ml", "labutopia.beaker_100ml"


def judged(pc, monkeypatch, src, tgt, fill, asked, out_ml, plan=None, sideways_m=0.0):
    """`asked` mL of `fill` mL asked of src, out_ml really poured (None: all but the last 0.05 mL or so), the lip over the middle of tgt: the judge's own readout."""
    s = world(pc, monkeypatch, src, (0.5, 0.0, 1.0), (0, 0, 0, 1))
    s.inner.scene.assets["tgt"], pose, base = tgt, {}, s.inner.pose
    s.inner.pose = lambda n: pose.get(n) or base(n)
    s.inner.tilt_deg = lambda q: math.degrees(math.acos(max(-1.0, min(1.0, pc.qapply(q, (0.0, 0.0, 1.0))[2]))))
    s.inner.held = lambda n: True
    monkeypatch.setattr(pc, "asked_of", lambda *_a: {"asked_ml": asked, "sd": None, "kind": "all" if asked is None else "volume", "basis": "test"})
    s.ctx.update(plan=dict(plan or {}), fill0=(fill, "test"), args=[])
    w = PourWatch(s.inner, "src", "tgt", fill, {"asked_ml": asked})
    s.ctx["pour_watch"] = w
    end = math.degrees(pc.tilt_for(pc.profile(src), fill * 1e-6, None if out_ml is None else out_ml * 1e-6)[0])
    rim = pc.opening(tgt)[0]
    for k in range(401):
        q = turned((1, 0, 0), end * k / 400)
        at = pc.lip_point(pc.profile(src), (0.0, 0.0, 0.0), q)[0]
        pose["src"] = ([0.5 + sideways_m - at[0], -at[1], 0.8 + rim + 0.02 - at[2]], q)
        w.sample()
    return w.readout(s.ctx)


def on(monkeypatch, v="1"):
    monkeypatch.setenv("HOST2_OVERFLOW", v)


def test_a_litre_into_a_small_beaker_runs_over(pc, monkeypatch):
    plan = {"tgt_ml_before": 0.0}                                             # (the lab's record has no brim of this beaker: the asset's own counts)
    on(monkeypatch, "0")
    was = judged(pc, monkeypatch, LITRE, BEAKER, 970.0, 20.0, None, plan)
    assert was["code"] == "WRONG_AMOUNT" and was["into_opening_ml"] > 960 and was["spilled_ml"] == 0.0 and "overflow_ml" not in was
    on(monkeypatch)
    r = judged(pc, monkeypatch, LITRE, BEAKER, 970.0, 20.0, None, plan)
    assert r["code"] == "SPILLED" and not r["success"] and 120 < r["into_opening_ml"] == r["brim_ml"] < 125
    assert r["overflow_ml"] == r["spilled_ml"] and abs(r["overflow_ml"] + r["into_opening_ml"] - r["flowed_ml"]) < 0.11
    d = dict(into_ml=r["into_opening_ml"], asked_ml=20.0, band_ml=1.2, name="bottle", to="beaker_100ml_1", spilled_ml=r["spilled_ml"], over_ml=r["overflow_ml"], brim_ml=r["brim_ml"], tilt=90.0, hand="right")
    t = NW._t_pour(d)
    assert " mL spilled (" in t and "mL of it over the brim of beaker_100ml_1, which holds 122 mL)" in t


@pytest.mark.parametrize("src, tgt, fill, asked, had, brim", [
    (LITRE, BEAKER, 970.0, 20.0, 0.0, None), (LITRE, TUBE50, 970.0, 45.0, 0.399, 52.355), (TUBE, LITRE, 10.0, None, 900.0, 1291.9), (VIAL, TUBE, 1.9, None, 3.0, 17.2)])
def test_a_right_pour_reads_the_same(pc, monkeypatch, src, tgt, fill, asked, had, brim):
    plan = {"tgt_ml_before": had, **({"tgt_brim_ml": brim} if brim else {})}
    on(monkeypatch, "0")
    was = judged(pc, monkeypatch, src, tgt, fill, asked, asked, plan)
    on(monkeypatch)
    assert was["code"] == "OK" and judged(pc, monkeypatch, src, tgt, fill, asked, asked, plan) == was


def test_what_was_in_it_before_counts(pc, monkeypatch):
    on(monkeypatch)
    r = judged(pc, monkeypatch, TUBE, TUBE50, 10.0, None, None, {"tgt_ml_before": 48.0, "tgt_brim_ml": 52.355})
    assert r["code"] == "SPILLED" and r["into_opening_ml"] == 4.4 and abs(r["overflow_ml"] - 5.6) < 0.11 and r["off_ml"] == -5.6
    r = judged(pc, monkeypatch, TUBE, TUBE50, 10.0, None, None, {"tgt_ml_before": 42.4, "tgt_brim_ml": 52.355})             # a drop over the brim: as a drop beside the mouth
    assert r["code"] == "OK" and r["spilled_ml"] <= 0.1
    r = judged(pc, monkeypatch, TUBE, TUBE50, 10.0, None, None, {"tgt_ml_before": 53.0, "tgt_brim_ml": 52.355})             # full: all of it runs over
    assert r["into_opening_ml"] == 0.0 and abs(r["overflow_ml"] - 10.0) < 0.11


def test_beside_the_mouth_and_over_the_brim_add_up(pc, monkeypatch):
    on(monkeypatch)
    r = judged(pc, monkeypatch, TUBE, TUBE50, 10.0, None, None, {"tgt_ml_before": 48.0, "tgt_brim_ml": 52.355}, sideways_m=0.05)
    assert r["code"] == "SPILLED" and abs(r["spilled_ml"] - 10.0) < 0.11 and "overflow_ml" not in r                                     # nothing came in: nothing ran over


def test_not_known_or_a_powder_is_as_before(pc, monkeypatch):
    on(monkeypatch)
    for plan in ({}, {"tgt_ml_before": 0.0, "solid": True}, {"tgt_brim_ml": 5.0}):
        assert OV.room(pc, plan, BEAKER) is None and OV.counted(pc, plan, BEAKER, 970.0, 0.0, {"lands": True}) == {}
        assert OV.fact(pc, plan, BEAKER, "b", 970.0) is None
    assert OV.room(pc, {"tgt_ml_before": 1.0}, "no.such_vessel") is None


def test_the_start_fact_only_where_the_source_holds_more(pc, monkeypatch):
    on(monkeypatch)
    assert OV.fact(pc, {"tgt_ml_before": 0.0}, BEAKER, "beaker_100ml_1", 970.0) == "beaker_100ml_1 holds 122 mL to its brim, it is empty now."
    assert OV.fact(pc, {"tgt_ml_before": 12.3, "tgt_brim_ml": 52.355}, TUBE50, "qtube50_1", 970.0) == "qtube50_1 holds 52.4 mL to its brim, 12.3 mL are in it now."
    assert OV.fact(pc, {"tgt_ml_before": 0.0}, BEAKER, "beaker_100ml_1", 100.0) is None
    on(monkeypatch, "0")
    assert OV.fact(pc, {"tgt_ml_before": 0.0}, BEAKER, "beaker_100ml_1", 970.0) is None


def test_the_driver_says_what_is_in_the_receiver():
    c = lambda ml, **info: NS(info=info, fill_m3=lambda: ml * 1e-6)                                                               # noqa: E731
    w = NS(containers={"a": c(12.0, brim_capacity_m3=52.355e-6), "b": c(0.0)})
    assert OV.receiver(w, "a") == {"tgt_ml_before": 12.0, "tgt_brim_ml": 52.355} and OV.receiver(w, "b") == {"tgt_ml_before": 0.0} and OV.receiver(w, "gc:tray") == {} and OV.receiver(None, "a") == {}
