"""HOST2_ARRANGE_CHECK (room/arranged.py): a hand-made arrangement that the room did not take is said aloud and fails the start check.

The record below is the PLGA room `needle` as it opened on 12-23 (scene/room/task_pads, cut to what the check reads):
the needle rack had no asked place, the room refused the whole prep bench and nobody saw it for 15 hours."""
import json
import re
from pathlib import Path

from rua.host2.room import arranged as ARR

INV = Path(ARR.__file__).resolve().parent / "inventories"
NEEDLE = {"task_pads": {
    "not_fitted": {},
    "arrange_refused": {"pads_prep": ["body needle_rack_prep", "off the room surface"]},
    "pads_prep": {"station_shift_m": 1.2, "cost": 6.956, "reach_level": 0, "things": {
        "body needle_rack_prep": {"at": [[8.791, 3.79, 0.9]], "was": "off the room surface"}, "pad prep_pad:P2": {"at": [[8.7, 4.325, 0.905]], "was": "outside the reach box from the station's standing pose"}}},
    "pads_characterization": {"station_shift_m": 0.7, "cost": 0.21, "things": {
        n: {"was": "named by the inventory"} for n in ("tray characterization_drawer", "tray characterization_drawer 2", "pad characterization_pad:P1")}},
    "pads_storage": {"station_shift_m": -0.6, "cost": 0.18, "things": {"pad storage_pad:P5": {"was": "named by the inventory"}}}}}
READER = re.compile(r"start check: (\{.*?'ok': (True|False))")      # the form in which a start is read from the simulator's log


def _needle_inv():
    return json.loads((INV / "l6_lab4_plga_np_size.needle.json").read_text())


for _st in ("pads_characterization", "pads_storage"):        # the two stations the room took: every asked name has its thing (the record is cut above)
    NEEDLE["task_pads"][_st]["things"] = {n: {"was": "named by the inventory"} for n in _needle_inv()["arrange"][_st]["at"]}


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(ARR.SETTING, raising=False)
    assert ARR.on() is False
    monkeypatch.setenv(ARR.SETTING, "1")
    assert ARR.on() is True
    src = (Path(ARR.__file__).resolve().parent / "port.py").read_text()
    assert "ARR.check(stood, P.STATE.get(\"report\"), inv, self.log) if ARR.on() else stood" in src        # the open asks nothing with the setting off


def test_the_old_needle_room_is_named_with_its_thing_and_why():
    bad = ARR.refused(NEEDLE, _needle_inv())
    assert bad == {"pads_prep": {"thing": "body needle_rack_prep", "why": "off the room surface"}}


def test_the_start_check_fails_and_both_lines_are_written():
    lines = []
    out = ARR.check({}, NEEDLE, _needle_inv(), lines.append)
    assert out["ok"] is False and list(out)[0] == "ok" and out["arrange_refused"]["pads_prep"]["thing"] == "body needle_rack_prep"
    m = [READER.search(l) for l in lines if READER.search(l)]
    assert len(m) == 1 and m[0][2] == "False"                          # the reader of a version's start checks sees a failed one
    loud = [l for l in lines if "START CHECK FAILED" in l]
    assert len(loud) == 1 and "pads_prep" in loud[0] and "body needle_rack_prep" in loud[0] and "off the room surface" in loud[0]


def test_a_start_check_that_was_clean_stays_in_the_answer_but_is_not_ok():
    lines = []
    out = ARR.check({"ok": True, "items": 3, "moved": []}, NEEDLE, _needle_inv(), lines.append)
    assert out["ok"] is False and out["items"] == 3 and out["moved"] == []
    assert [READER.search(l)[2] for l in lines if READER.search(l)] == ["False"]


def test_a_room_that_took_its_arrangement_says_nothing():
    rec = json.loads(json.dumps(NEEDLE))
    del rec["task_pads"]["arrange_refused"]["pads_prep"]
    rec["task_pads"]["pads_prep"]["things"] = {n: {"was": "named by the inventory"} for n in _needle_inv()["arrange"]["pads_prep"]["at"]}
    lines, stood = [], {"ok": True}
    assert ARR.check(stood, rec, _needle_inv(), lines.append) is stood and lines == []
    assert ARR.check({}, rec, _needle_inv(), lines.append) == {} and lines == []


def test_a_station_with_an_arrangement_that_was_not_fitted_fails_too():
    rec = json.loads(json.dumps(NEEDLE))
    rec["task_pads"]["arrange_refused"] = {}
    rec["task_pads"]["pads_prep"] = {"fixed": False, "why_not": "the station has no line in this room"}
    del rec["task_pads"]["pads_storage"]
    bad = ARR.refused(rec, _needle_inv())
    assert bad["pads_prep"]["why"] == "the station has no line in this room" and "pads_characterization" not in bad
    assert "pads_storage" not in bad and ARR.no_thing(rec, _needle_inv()) == ["pads_storage"]        # no record at all = no thing of that station here: said, not failed


def test_a_station_of_the_arrangement_without_any_thing_is_said_and_fails_nothing():
    """lab 1 ester: the room file arranges the GC's loose vial stand; with HOST2_GC_SAMPLER=1 that stand does not exist, the
    station has no thing, the record no entry for it; nothing stands wrong, the start check must stay as it came."""
    rec = {"task_pads": {"not_fitted": {}, "pads_analysis": {"station_shift_m": 2.375, "things": {"pad analysis_pad:P1": {"was": "named by the inventory"}}}}}
    inv = {"arrange": {"pads_analysis": {"at": {"pad analysis_pad:P1": [1.0, 2.0]}}, "agilent_gc8890b": {"at": {"stand agilent_gc8890b:vial": [3.0, 4.0]}}}}
    lines, stood = [], {"ok": True, "stood": 0}
    assert ARR.refused(rec, inv) == {} and ARR.no_thing(rec, inv) == ["agilent_gc8890b"]
    assert ARR.check(stood, rec, inv, lines.append) is stood
    assert len(lines) == 1 and "agilent_gc8890b" in lines[0] and "FAILED" not in lines[0] and "start check" not in lines[0]
    assert ARR.no_thing({}, inv) == [] and ARR.no_thing(None, None) == []


def test_a_room_without_an_arrangement_or_without_a_record_is_left_alone():
    lines = []
    assert ARR.check({"ok": True}, NEEDLE, {"task": "x"}, lines.append) == {"ok": False, "arrange_refused": ARR.refused(NEEDLE, {})}   # the record's own word counts whatever the file says
    assert ARR.refused({}, {}) == {} and ARR.refused(None, None) == {} and ARR.unknown_names(None, None) == {}
    assert ARR.check({}, {"task_pads": {"not_fitted": {}}}, None, lines.append) == {}


def test_names_without_a_thing_are_said_and_fail_nothing():
    rec = json.loads(json.dumps(NEEDLE))
    rec["task_pads"]["arrange_refused"] = {}
    inv = {"arrange": {"pads_storage": {"at": {"pad storage_pad:P5": [5.2, 0.4], "pad storage_pad:P9": [5.4, 0.4]}}}}
    lines, stood = [], {"ok": True}
    assert ARR.unknown_names(rec, inv) == {"pads_storage": ["pad storage_pad:P9"]}
    assert ARR.check(stood, rec, inv, lines.append) is stood
    assert len(lines) == 1 and "storage_pad:P9" in lines[0] and "FAILED" not in lines[0]
