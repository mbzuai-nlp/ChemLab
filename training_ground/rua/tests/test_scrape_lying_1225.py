"""HOST2_SCRAPE_LYING (rua/skills/_tool_words.py lying_on, _now.py): a scrape's vessel that has gone over is told as such, as a pipetting's is."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _facts as F, _now as NW, _tool_words as TW
from rua.tests import needs

ON = "HOST2_SCRAPE_LYING"
DOWN = {"ok": False, "into_solid_mm": 3.0, "radial_mm": 60.0, "r_in_mm": 6.5, "container_tilt_deg": 90.0, "tilt_deg": 5.0,
        "container_tilted": {"tilt_deg": 90.0, "retains_ml": 0.0, "needs_ml": 19.2, "inside": False, "frame_local_mm": [0.0, 50.0, 20.0], "container": "bet_ref_alumina", "role": "source"}}
WORDS = "bet_ref_alumina lies on its side (90 deg from upright); no draw from it counts while it does"


def test_the_words_of_the_check():
    assert TW.lying("bet_ref_alumina", DOWN) == WORDS                                          # the solid's mL are left out
    to = dict(DOWN, container_tilted=dict(DOWN["container_tilted"], role="receiver"))
    assert TW.lying("autosorb_tube_1", to) == "autosorb_tube_1 lies on its side (90 deg from upright); no release into it counts while it does"
    assert TW.lying("a", {"ok": False, "radial_mm": 60.0, "r_in_mm": 6.5, "container_tilted": {"tilt_deg": 5.0, "inside": False}}) is None
    assert TW.lying("a", None) is None


def test_a_scoop_there_says_why(monkeypatch):
    needs.build("matterix_tasks.chemlab_embodied.skills_tools")
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    ev = {"event": "draw", "stroke": 1, "ok": False, "effect": "not at the source: nothing taken", "check": DOWN}
    monkeypatch.delenv(ON, raising=False)
    assert "lies on its side" not in TW.effect(NS(verb="scrape", done_strokes=0), ev)          # 0: as before
    monkeypatch.setenv(ON, "1")
    assert TW.effect(NS(verb="scrape", done_strokes=0), ev) == ": " + WORDS
    up = dict(DOWN, container_tilt_deg=0.0, container_tilted={"inside": False, "frame_local_mm": [0, 60.0, 20.0], "container": "bet_ref_alumina", "role": "source"})
    assert TW.effect(NS(verb="scrape", done_strokes=0), dict(ev, check=up)) == ": the spoon's centre was 60 mm beside the middle of it (6.5 at most)" or "beside the middle of it" in TW.effect(NS(verb="scrape", done_strokes=0), dict(ev, check=up))


def test_only_a_vessel_that_leans_is_asked(monkeypatch):
    ph, asked = NS(holder=NS(cid="bet_ref_alumina")), []
    it = {"base": [1.04, 0.0, 0.9], "top": [1.1, 0.0, 0.9], "tilt": 90.0}
    monkeypatch.setattr(F, "item", lambda s, c: it)
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(TW, "check", lambda tu, p: asked.append(1) or DOWN)
    s = NS(reward_mem={("now0", "bet_ref_alumina"): [1.0, 0.0, 0.9]})
    o = TW.vessel_now(s, None, ph, "draw")
    assert o["fallen"] == WORDS and o["side_mm"] == pytest.approx(40.0) and o["top"] == [1.1, 0.0, 0.9] and asked == [1]
    it["tilt"] = 1.0
    assert TW.vessel_now(s, None, ph, "draw") is None and asked == [1]


def line(now=None):
    d = {"kind": "tool", "name": "spatula", "verb": "scrape", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "bet_ref_alumina", "to": "autosorb_tube_1", "done": 0, "loads": 1, "spilled": False,
         "off_mm": 677.0, "ml": None, "at": [0.805, 0.364, 0.926], "end": "the spoon's centre", "lean": {"deg": 1, "about": None},
         "next": {"what": "draw", "in": "bet_ref_alumina", "way": [0.002, 0.002, -0.001], "mouth": {"up_mm": -65.0, "off_mm": 0.0, "over": [0, 0, 0.07]}, "over": False, "hand_at": [0.8, 0.3, 1.1], "hand_ypr": None}}
    if now:
        d["next"]["now"] = now
    return NW._t_tool(d)


def test_the_line_gives_no_place_in_it():
    assert "the draw place in bet_ref_alumina" in line() and "inside it, 65 mm below its rim" in line()
    t = line({"ok": False, "why": [], "fallen": WORDS, "at": [1.04, 0.0, 0.9], "top": [1.1, 0.0, 0.9], "side_mm": 40.0})
    assert t.endswith("; " + WORDS + "; its base centre is at [1.040, 0.000, 0.900], its top at [1.100, 0.000, 0.900], 40 mm from where it stood"), t
    assert "the draw place" not in t and "below its rim" not in t


def test_a_small_lean_is_told_as_it_is(monkeypatch):
    """calcination k 263: the tube leaned 5.0 deg, the lab leaves tilt_deg out of container_tilted there, the line said "leaned 0 deg" """
    needs.build("matterix_tasks.chemlab_embodied.skills_tools")
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    ev = {"event": "release", "stroke": 1, "ok": False, "effect": "released outside the target's work point: the load is lost (spilled)",
          "check": {"ok": False, "below_rim_mm": 1.0, "r_in_mm": 8.5, "radial_mm": 25.0, "container_tilt_deg": 5.0, "container_tilted": {"inside": False, "frame_local_mm": [25.0, 0.0, 300.0], "container": "autosorb_tube_2", "role": "receiver"}}}
    for v, deg in ((None, 0), ("1", 5)):
        monkeypatch.delenv(ON, raising=False) if v is None else monkeypatch.setenv(ON, v)
        assert f"autosorb_tube_2 leaned {deg} deg at that moment" in TW.effect(NS(verb="scrape", done_strokes=0), ev)
