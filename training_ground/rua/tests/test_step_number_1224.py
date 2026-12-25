"""A helper row or a floor for one step alone, by its number in the task's list (acetanilide k 320, the filled watch glass, says the same words as k 8 and 334)."""
from rua.host2.labtask import doable as DO

GLASS = {"verb_class": "place", "item": "watch_glass_1", "target": "mt_xpr204e:pan", "station": "mt_xpr204e"}
TASK = "l6_lab1_acetanilide_campaign"


def test_a_number_names_one_step_alone():
    key = "place|watch_glass_1|mt_xpr204e:pan#320|l6_lab1_acet*"
    assert [k for k in (8, 32, 320, 334, 3200) if DO.match(key, dict(GLASS, k=k), TASK)] == [320]
    assert not DO.match(key, dict(GLASS, k=320), "l6_lab1_gc_monitored_ester")
    assert not DO.match(key, GLASS, TASK)                                    # a list without numbers


def test_rows_without_a_number_say_what_they_said():
    for key in ("place|watch_glass_1|mt_xpr204e:pan", "place|watch_glass|mt_xpr204e", "place|*|*"):
        assert all(DO.match(key, dict(GLASS, k=k), TASK) for k in (8, 320, 334)) and DO.match(key, GLASS, TASK)
    assert not DO.match("door|sash|open", {"verb_class": "door", "k": 3, "item": "sash", "target": 0.0, "gesture": {"target": 0.0}}, TASK)


def test_a_cap_step_has_no_target_its_station_carries_the_number():
    cap, task = {"verb_class": "recap", "item": "nmr_tube_1", "target": None, "station": "pads_fume_hood"}, "l6_lab4_sensitiser_qc_photoox"
    key = "recap|nmr_tube_1|pads_fume_hood#282|l6_lab4_sensitiser*"
    assert [k for k in (187, 282, 2820) if DO.match(key, dict(cap, k=k), task)] == [282] and not DO.match(key, cap, task)
    assert all(DO.match(old, dict(cap, k=187), task) for old in ("recap|nmr_tube_*|*", "recap|nmr_tube_1|pads_fume_hood"))
