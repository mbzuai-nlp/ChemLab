"""an open 15 mL tube that goes into a clip of the NanoAssemblr Ignite next is handed over with the left hand beside it (HOST2_GRIP_IGNITE, default 0 = the grips as they were)."""
import json

import pytest

from rua.host2.labtask import assist as A
from rua.tests.start_default import stands

BODY, ENV, KIND, IGNITE = "unitree_g1d_dex3", "HOST2_GRIP_IGNITE", "labware.falcon_tube_15ml", "cytiva_nanoassemblrignite"
NEW = {f"{IGNITE}:sample_tube": "falcon15_tip_open_beside_sample_left", f"{IGNITE}:waste_tube": "falcon15_tip_open_beside_waste_left"}


def ids(to=None, cap=False, at="prep_pad:P5", kind=KIND):
    return [g["id"] for g in A.grips_for(BODY, kind, cap, "tube_15ml_1", at, **({"to": to} if to else {}))]


@pytest.mark.parametrize("value", [None, "0"])
def test_off_nothing_changes(monkeypatch, value):
    monkeypatch.delenv(ENV, raising=False) if value is None else monkeypatch.setenv(ENV, value)
    was = ids()
    assert was and not set(NEW.values()) & set(was)
    assert all(ids(to) == was for to in (*NEW, "prep_pad:P1"))


def test_first_on_the_way_to_its_clip_and_nowhere_else(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    was = ids()
    monkeypatch.setenv(ENV, "1")
    for to, new in NEW.items():
        assert ids(to) == [new] + was                                    # the holds as they were stay behind it
    for to in (None, "prep_pad:P1", f"{IGNITE}:syringe_a", "tube_rack_15ml:A1"):
        assert ids(to) == was                                            # another next place, or none known
    assert not set(NEW.values()) & set(ids(f"{IGNITE}:sample_tube", cap=True))


def test_no_other_kind_and_no_other_body_gets_it(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    for kind in sorted({k for g in A.grips(BODY)["grips"] for k in g["kinds"]} - {KIND}):
        assert not set(NEW.values()) & set(ids(f"{IGNITE}:sample_tube", kind=kind))
    assert A.grips_for("no_such_body", KIND, False, to=f"{IGNITE}:sample_tube") == []


def test_the_rows_are_whole_and_the_start_script_has_them_off():
    rows = {g["id"]: g for g in A.grips(BODY)["grips"] if g.get("env") == ENV}
    assert set(rows) == set(NEW.values())
    a, b = rows.values()
    assert all(json.dumps(a[k]) == json.dumps(b[k]) for k in ("item_in_palm", "joints", "targets", "opening_mm", "shape", "hand"))        # one hold, two carrying turns
    for to, name in NEW.items():
        g = rows[name]
        assert g["to"] == [to] and g["cap"] == "off" and g["hand"] == "left" and g["lean_deg"] < 5.0 and g["evidence"] and "@" not in g["evidence"]
        assert abs(sum(v * v for v in g["carry_q"]) - 1.0) < 1e-4
    assert stands(ENV)
