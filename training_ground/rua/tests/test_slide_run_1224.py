"""HOST2_SLIDE_RUN: a low knob on a level leaf that slides lightly (the balance's top door): along which line the ends of a closing hand's digits run."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as AF
from rua.skills.door import slide_run as SR

WAYS = {(h, f, m): {"pinch": [0.1], "power": [0.15]} for h in ("left", "right") for f, m in (("forward", "down"), ("left", "down"), ("right", "down"))}


def test_fingers_forward_run_along_the_slide_fingers_across_do_not():
    r = {(f, m, s): (a, b) for f, m, s, a, b in SR.runs(C, WAYS, [1.0, 0.0, 0.0])}
    assert r["forward", "down", "pinch"][0] == pytest.approx(-102, abs=2) and r["forward", "down", "pinch"][1] == pytest.approx(81, abs=2)
    assert all(abs(x) < 1.0 for k, v in r.items() if k[0] != "forward" for x in v)
    r = {(f, m, s): (a, b) for f, m, s, a, b in SR.runs(C, WAYS, [0.0, 1.0, 0.0])}            # a slide to the side: the other way round
    assert abs(r["forward", "down", "pinch"][0]) < 1.0 and abs(r["left", "down", "pinch"][0]) > 95


def test_the_sentence():
    t = SR.told(SR.runs(C, WAYS, [1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], 0.9)
    assert t == ("While a hand closes at the middle of that grip: with fingers forward, palm down the ends of its fingers run along [-1.0, 0.0, 0.0] (pinch up to 102 mm, power up to 149 mm) and its thumb's the other way; "
                 "while it opens each runs back. The leaf slides with 0.9 N and goes along with what rubs on it or meets its grip. With fingers left or right, palm down they run across the slide.")
    assert SR.told(SR.runs(C, {k: v for k, v in WAYS.items() if k[1] != "forward"}, [1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], 0.9) is None


def test_the_thumb_is_named_only_where_it_runs_the_other_way():
    t = SR.told([("forward", "down", "pinch", -102.0, 81.0)], [1.0, 0.0, 0.0], 0.9)
    assert "its thumb's the other way" in t
    t = SR.told([("forward", "down", "pinch", -102.0, -30.0)], [1.0, 0.0, 0.0], 0.9)
    assert "thumb" not in t and "run along [-1.0, 0.0, 0.0] (pinch up to 102 mm); while it opens" in t


def _sess(monkeypatch, fr=0.9, proud=0.010, gap=0.0, up=1.0):
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"type": "prismatic", "grip": {"c": np.zeros(3)}, "out": np.array([0.0, 0.0, up]), "proud": proud, "gap": gap})
    monkeypatch.setattr(AF, "part_force", lambda *a: f"Its slide has {fr:.1f} N of friction.")
    monkeypatch.setattr(AF, "closing", lambda s: C)
    monkeypatch.setattr(AF, "way", lambda s, d, k=2: [round(float(x), k) + 0.0 for x in d])
    return NS(step={"instrument": "balance", "gesture": {"joint": "door_top"}}), NS(slide=True, axis=np.array([1.0, 0.0, 0.0]))


def test_only_for_a_low_knob_on_a_level_leaf_that_slides_lightly(monkeypatch):
    for kw, n in (({}, 1), ({"fr": 9.0}, 0), ({"proud": 0.043}, 0), ({"gap": 0.001}, 1), ({"gap": 0.027}, 0), ({"up": 0.0}, 0)):
        s, P = _sess(monkeypatch, **kw)
        assert len(SR.lines(s, P, 0.15, WAYS)) == n, kw
    s, P = _sess(monkeypatch)
    assert SR.lines(s, NS(slide=False, axis=P.axis), 0.15, WAYS) == [] and SR.lines(s, P, 0.15, {}) == []


def test_default_off(monkeypatch):
    monkeypatch.delenv("HOST2_SLIDE_RUN", raising=False)
    assert not SR.on()


def test_said_where_the_grip_is_its_own_leaf_too(monkeypatch):
    """12-24, a look in lab 2: the balance's top door is spoken for by shutfits.lines, not by facts.fits_line: with the switch on in a room nothing was said."""
    from rua.skills.door import facts as DF
    from rua.skills.door import far as FAR
    from rua.skills.door import shutfits as SF

    asked = []

    def fits_at(sess, p, where, poses=DF.FITS, seen=None, opens=None):
        asked.append(tuple(poses))
        if opens is not None:
            opens.update(WAYS)
        return ["fits"]
    monkeypatch.setattr(DF, "fits_at", fits_at)
    monkeypatch.setattr(FAR, "on", lambda: False)
    monkeypatch.delenv("HOST2_FITS_GOAL", raising=False)
    s, _ = _sess(monkeypatch)
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: {"type": "prismatic", "grip": {"c": np.zeros(3), "h": [0.011, 0.007, 0.005]}, "out": np.array([0.0, 0.0, 1.0]), "proud": 0.010, "gap": 0.0})
    P = NS(slide=True, axis=np.array([1.0, 0.0, 0.0]), v0=0.0, grip_i=None, hidden=None, boxes=lambda v: [(np.zeros(3), np.eye(3), np.array([0.1, 0.1, 0.005]))], opening=lambda v: 1.0)
    monkeypatch.setattr("rua.host2.labtask.stand_clear.grip_index", lambda p: 0)
    monkeypatch.delenv("HOST2_SLIDE_RUN", raising=False)
    assert SF.lines(s, P, 0.0, 0.15) == ["fits"] and asked == [tuple(DF.FITS)]
    monkeypatch.setenv("HOST2_SLIDE_RUN", "1")
    L = SF.lines(s, P, 0.0, 0.15)
    assert L[0] == "fits" and L[1].startswith("While a hand closes") and asked[1] == tuple(DF.FITS + SR.ACROSS)
