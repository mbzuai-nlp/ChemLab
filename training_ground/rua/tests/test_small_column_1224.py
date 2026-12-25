"""HOST2_SMALL_COLUMN: the columns, bores and wells of the lab under a reader's names, and the line about the column a plate stands on."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import manual, step_session
from rua.host2.room import rests as RS
from rua.skills import _facts as F
from rua.skills import _now as NW
from rua.skills import _small_column as SC

SAID = {"rua_rests/analysis_pad_P4/column_0": "the small column on analysis_pad:P4", "/World/rua_rests/solid_tray_S7/column_0": "the small column on solid_tray:S7", "rua_rests": "the small column",
        "rua_bores/magritek_spinsolve80/bore_wall_d": "the bore of magritek_spinsolve80", "rua_bores/nmr_tube_rack_R1/bore_wall_a": "the well of nmr_tube_rack:R1", "rua_bores": "the bore or well there",
        "analysis_pad_P4/column_0": "the small column on analysis_pad:P4", "magritek_spinsolve80/bore_wall_d": "the bore of magritek_spinsolve80", "nmr_tube_rack_R5/bore_wall_b": "the well of nmr_tube_rack:R5",
        "autosorb_tube_2/rua_bulb": "autosorb_tube_2"}
KEPT = ("magritek_spinsolve80", "ring_hood_pad_R1", "analysis_pad:P4", "tool_rack_analysis", "column 0.26 m, lean 19.16", "xrd_holder_1", "a small column fixed there")


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(SC.ENV, "1")


def test_names(on):
    for a, b in SAID.items():
        assert SC.named(a) == b
        assert SC.named(f"right below it {a}, then the floor") == f"right below it {b}, then the floor"
    for a in KEPT:
        assert SC.named(a) == a


def test_off_is_as_before(monkeypatch):
    monkeypatch.delenv(SC.ENV, raising=False)
    for a in (*SAID, *KEPT):
        assert SC.named(a) == a
    assert SC.line(NS(inner=1), "analysis_pad:P4", "xrd_holder_1") is None
    assert NW._called("rua_rests/analysis_pad_P4/column_0") == "rua_rests"


def test_where_the_names_are_said(on):
    k = "rua_rests/analysis_pad_P4/column_0"
    assert NW._called(k) == SAID[k] and step_session.thing(k) == SAID[k]
    f = "- Between the robot and the place: from x 0.28 the floor, from x 0.82 z 0.925 (analysis_pad_P4/column_0)."
    assert manual.agent_facts(f) == f.replace("analysis_pad_P4/column_0", "the small column on analysis_pad:P4")
    assert manual.agent_facts("- -y 5 mm (autosorb_tube_2/rua_bulb), +x 0 mm (magritek_spinsolve80/bore_wall_d)") == "- -y 5 mm (autosorb_tube_2), +x 0 mm (the bore of magritek_spinsolve80)"


def test_the_line(on, monkeypatch):
    inner = object()
    monkeypatch.setitem(RS.STATE, "inner", inner)
    monkeypatch.setitem(RS.STATE, "rests", {"analysis_pad:P4": {"kind": "column_20", "item": "xrd_holder_1", "base": (1.0, 2.0, 0.905), "yaw": 0.0}})
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(p[0]) - 0.167, 3), round(float(p[1]) - 1.8, 3), round(float(p[2]), 3)])
    monkeypatch.setattr(F, "way", lambda s, v: [round(float(c), 2) + 0.0 for c in v])
    s = NS(inner=inner)
    a = SC.line(s, "analysis_pad:P4", "xrd_holder_1")
    assert a == ("analysis_pad:P4 is the top of a small column fixed there: 20 x 20 mm, 20 mm tall, its middle at [0.833, 0.2], its side of 20 mm along [1.0, 0.0, 0.0]; its top is at z 0.925, what lies round it at z 0.905. "
                 "xrd_holder_1 reaches past it on every side, with air under that part.")
    assert SC.line(s, "analysis_pad:P4", "xrd_holder_1", True) == a + " xrd_holder_1 stays up there only while its own middle is over the column's top."
    assert SC.line(s, "analysis_pad:P4", "vial_1") == a.split(" xrd_holder_1 reaches")[0]              # not the thing it was made for
    assert SC.line(s, "analysis_pad:P1", "xrd_holder_1") is None and SC.line(NS(inner=object()), "analysis_pad:P4", "xrd_holder_1") is None


def test_the_picks_place():
    """what scene.where() gives a pick: a record first, then the name (copper oxide k 103)"""
    import inspect

    assert SC.here(({"place": "analysis_pad", "position": "P4"}, "analysis_pad:P4", {})) == "analysis_pad:P4" and SC.here((None, "analysis_pad:P4", None)) == "analysis_pad:P4"
    assert SC.here(({"place": "analysis_pad", "position": "P4"}, "analysis_pad:P4", {"nearest": True, "off_centre_mm": 60.0})) is None and SC.here(None) is None and SC.here((None,)) is None
    assert 'SC.line, sess, SC.here(d.get("where")), d["n"]' in inspect.getsource(F.pick)
