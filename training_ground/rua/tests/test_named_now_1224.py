"""HOST2_NAMED_NOW: the line of uncap and recap says what the judge reads as "moved" (rua/skills/_named_now.py)."""
import types

import pytest

from rua.skills import _named_now as NN, _now as N

P3, P4 = {"place": "hood_pad", "position": "P3"}, {"place": "hood_pad", "position": "P4"}


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(NN.ENV, "1")


def said(where, tilt=0.0, mm=50.0, moved=True, **thing):
    r = {"container_moved": moved, "container_where": where, "container_held": False}
    d = {"tilt": tilt, "side_mm": mm, "how": "upright", "on": "beside hood_pad:P4 (63 mm from its centre)", **thing}
    if (q := NN.of(types.SimpleNamespace(ctx={"where0": P3}), r, d)):
        d["named"] = q
    return N._stands(d)


def test_another_name():
    old = "stands upright beside hood_pad:P4 (63 mm from its centre), 50 mm from where it stood"
    assert said(P4) == old + "; the lab names hood_pad:P4 for it now, it stood at hood_pad:P3"
    assert said(P4, moved=None) == old


def test_the_same_name_though_the_line_reads_otherwise():
    """run6 slot 60, run5 slots 52, 53, 56: done, then lost by carrying the bottle back"""
    P1 = "beside hood_pad:P3 (54 mm from its centre)"
    assert said(P3, moved=False, mm=40.0, shift_ok_mm=49.0, on=P1) == f"stands upright {P1}, 40 mm from where it stood (up to 49 mm is no fault); the lab still names hood_pad:P3 for it"
    assert said(P3, moved=False, mm=62.0, shift_ok_mm=37.0, on="at hood_pad:P3").endswith("62 mm from where it stood; the lab still names hood_pad:P3 for it")
    assert said(P3, moved=False, mm=62.0, on="at hood_pad:P3").endswith("62 mm from where it stood; the lab still names hood_pad:P3 for it")


def test_the_same_name_and_the_line_is_clear():
    assert "names" not in said(P3, moved=False, mm=30.0, shift_ok_mm=37.0, on="at hood_pad:P3")       # within the limit, at its place
    assert "names" not in said(P3, moved=False, mm=1.0, on="beside hood_pad:P3 (40 mm from its centre)")      # it stood there from the start
    assert "names" not in said(P4, moved=False) and "names" not in said(None, moved=False)            # the reading and the name do not agree: nothing is said


def test_no_name_because_it_leans():
    """run6 slot 2: 15 deg with no hand on it; run5 slot 3: 22 deg, "14 mm from where it stood (up to 52 mm is no fault)"."""
    s = said(None, tilt=22.0, mm=14.0, shift_ok_mm=52.0)
    assert s.endswith("14 mm from where it stood (up to 52 mm is no fault); the lab names no place for it now (only for what leans less than 15 deg), it stood at hood_pad:P3")
    assert said(None, tilt=16.0, mm=1.0).endswith("(63 mm from its centre); the lab names no place for it now (only for what leans less than 15 deg), it stood at hood_pad:P3")
    assert said(None).endswith("; the lab names no place for it now, it stood at hood_pad:P3")


def test_silent_in_a_hand_fallen_over_or_off(monkeypatch):
    sess = types.SimpleNamespace(ctx={"where0": P3})
    for kw in ({"held": True}, {"hand": "left"}, {"tilt": 80.0}):
        assert NN.of(sess, {"container_moved": True, "container_where": P4}, {"tilt": 0.0, **kw}) is None
        assert NN.of(sess, {"container_moved": False, "container_where": P3}, {"tilt": 0.0, "side_mm": 60.0, **kw}) is None
    assert NN.of(types.SimpleNamespace(ctx={}), {"container_moved": True, "container_where": P4}, {"tilt": 0.0}) is None
    monkeypatch.setenv(NN.ENV, "0")
    assert "names" not in said(P4) and "names" not in said(P3, moved=False)


def test_the_names_are_the_lab_s():
    assert NN.name({"place": "bench_shelf", "position": "T1-02"}) == "bench_shelf:T1-02" and NN.name(None) == "" and NN.name({"instrument": "agilent_gc8890b", "slot": "vial"}) == "agilent_gc8890b:vial"
