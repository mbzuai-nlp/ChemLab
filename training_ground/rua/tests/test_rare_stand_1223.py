"""(from the offline look): four steps the training never reached begin beside the middle of the station's line (HOST2_RARE_STAND, default 0 = as before)."""
from rua.tests.start_default import stands

import pytest

from rua.host2.labtask import stands as ST

BODY, ENV, C, WP = "unitree_g1d_dex3", "HOST2_RARE_STAND", "l6_lab1_acetanilide_campaign", "l6_lab2_water_panel"
ROWS = [("place", "toc_std_1000", "standards_cabinet:S1-06", WP, {"right": [0.0, 0.2], "left": [0.0, 0.2]}),
        ("pick", "watch_glass_1", "bench_pad:P5", C, {"left": [-0.2, 0.062]}),
        ("pick", "watch_glass_1", "watch_glass_tray:W1", C, {"left": [-0.1, 0.062]}),
        ("place", "hs_vial_20ml_3", "reagent_cabinet:G26", C, {"left": [-0.25, 0.02]})]          # by hand; at -0.27 and -0.30 the open door is in the way


@pytest.mark.parametrize("cls,item,place,task,at", ROWS)
def test_only_with_the_setting(monkeypatch, cls, item, place, task, at):
    ENV = {"watch_glass_1": "HOST2_GLASS_STAND", "hs_vial_20ml_3": "HOST2_G26_STAND"}.get(item, "HOST2_RARE_STAND")        # k 428 has its own too; 12-24: the glass's two rows, now proven by hand, have a switch of their own
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert ST.find(BODY, cls, item, place, task) is None
    monkeypatch.setenv(ENV, "1")
    e = ST.find(BODY, cls, item, place, task)
    assert {h: e[h] for h in ("right", "left") if h in e} == at and e["env"] == ENV


def test_the_neighbours_keep_their_rows(monkeypatch):
    """The same bottle's pick, the other standards, the other task of lab 2, the glass's other places: the same answer with the setting on and off."""
    asked = [("pick", "toc_std_1000", "standards_cabinet:S1-06", WP), ("place", "std_nitrate_1000", "standards_cabinet:S1-05", WP), ("place", "std_cu_1000", "standards_cabinet:S1-01", "l6_lab2_icp_calibration"),
             ("place", "toc_std_1000", "analysis_pad:P5", WP), ("pick", "watch_glass_1", "bench_pad:P1", C), ("pick", "watch_glass_1", "mt_xpr204e:pan", C), ("place", "watch_glass_1", "watch_glass_tray:W1", C),
             ("place", "hs_vial_20ml_2", "reagent_cabinet:G26", C), ("place", "hs_vial_20ml_3", "bench_pad:P1", C)]
    got = []
    for v in ("0", "1"):
        monkeypatch.setenv(ENV, v)
        got.append([ST.find(BODY, *a) for a in asked])
    assert got[0] == got[1] and got[0][0]["right"] == [0.0, 0.2]


def test_the_start_script_has_it_off():
    assert stands(ENV) and stands("HOST2_GLASS_STAND") and stands("HOST2_G26_STAND")


def test_the_glass_does_not_turn_on_the_water_panels_row(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("HOST2_GLASS_STAND", "1")
    assert ST.find(BODY, *ROWS[0][:4]) is None and ST.find(BODY, *ROWS[3][:4]) is None and ST.find(BODY, *ROWS[1][:4]) and ST.find(BODY, *ROWS[2][:4])


def test_neither_does_the_cabinets_row(monkeypatch):
    """the water panel is an exam task: no switch of the campaign turns its row on, and its own switch turns on no row of the campaign."""
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("HOST2_G26_STAND", "1")
    assert ST.find(BODY, *ROWS[3][:4])["left"] == [-0.25, 0.02] and "right" not in ST.find(BODY, *ROWS[3][:4]) and not any(ST.find(BODY, *r[:4]) for r in ROWS[:3])
    monkeypatch.delenv("HOST2_G26_STAND")
    monkeypatch.setenv(ENV, "1")
    assert ST.find(BODY, *ROWS[0][:4]) and not any(ST.find(BODY, *r[:4]) for r in ROWS[1:])
