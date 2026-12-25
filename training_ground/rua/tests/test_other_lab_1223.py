"""fleet.other_lab: no driver starts beside a simulator that has another room or another verb list than the plan."""
import pytest

from rua.host2.room import port as PT
from rua.rl_lab import fleet as F

SENS, ROOM = "l6_lab4_sensitiser_qc_photoox", "l6_lab4_sensitiser_qc_photoox=reactor"


@pytest.fixture(autouse=True)
def no_settings_of_the_caller(monkeypatch):
    for k in ("ROOM_INVENTORY", "HAND_PARTS", "PARTS_TOLD", "RIGHT_LEAF", "GC_SAMPLER", "COVER_REPAIR", "PARR_VENT"):
        monkeypatch.delenv(f"HOST2_{k}", raising=False)


def said(**kw):
    return {"hand_parts": "0", "parts_told": "0", "right_leaf": "0", "gc_sampler": "0", "covers": "", "room_inventory": None, **kw}


def plan(**kw):
    return {f"HOST2_{k}": v for k, v in dict(dict(HAND_PARTS="0", PARTS_TOLD="0", RIGHT_LEAF="0", GC_SAMPLER="0", PARR_VENT="0"), **kw).items()}


def test_the_same_room_and_list_pass():
    assert F.other_lab(SENS, plan(), said()) == ""
    assert F.other_lab(SENS, plan(ROOM_INVENTORY=ROOM), said(room_inventory=ROOM)) == ""
    assert F.other_lab(SENS, plan(ROOM_INVENTORY=ROOM), said(room_inventory=ROOM + ",l6_lab2_water_panel=rack11")) == ""       # another task's room does not matter here


def test_a_room_only_the_simulator_has_stops_the_driver():
    why = F.other_lab(SENS, plan(), said(room_inventory=ROOM))
    assert f"{SENS}.reactor.json" in why and "--host-env" in why
    assert F.other_lab(SENS, plan(ROOM_INVENTORY=ROOM), said())


def test_the_room_a_task_has_by_itself_need_not_be_named():
    ester = "l6_lab1_gc_monitored_ester"
    assert PT.room_file(ester, None).name == PT.room_file(ester, ester + "=tools").name == ester + ".tools.json" != PT.room_file(ester, "").name
    assert F.other_lab(ester, plan(), said(room_inventory=ester + "=tools")) == ""


def test_settings_that_give_another_list_stop_the_driver():
    why = F.other_lab(SENS, plan(HAND_PARTS="0"), said(hand_parts="1"))
    assert "verb list" in why and "_parts" in why


def test_two_names_of_one_list_are_the_same(monkeypatch, tmp_path):
    a, b = tmp_path / "a_verbs.json", tmp_path / "b_verbs.json"
    for f in (a, b):
        f.write_text('{"commands": [{"i": 1, "verbs": [{"verb_class": "pick", "instruction": "Pick up x."}]}]}')
    monkeypatch.setattr(F, "verbs_file", lambda task, env=None: b if "HOST2_COVER_REPAIR" in (env or {}) else a)
    assert F.other_lab(SENS, plan(), said()) == ""
    b.write_text('{"commands": [{"i": 1, "verbs": [{"verb_class": "pick", "instruction": "Pick up y."}]}]}')
    assert "b_verbs.json" in F.other_lab(SENS, plan(), said())


@pytest.mark.parametrize("h", [None, {}, {"hand_parts": "1"}, {"ok": True}])
def test_a_simulator_that_does_not_say_is_not_held_up(h):
    assert F.other_lab(SENS, plan(), h) == ""
