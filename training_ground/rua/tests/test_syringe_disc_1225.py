"""with HOST2_SYRINGE_PLUNGER=1 the plunger slides, so the disc is read where it stands: by the step's check of the fingers, by the text, by the reward.  No simulator."""
import types

import numpy as np
import pytest

from rua.host2 import syringe_now as SN, syringe_plunger as SPL
from rua.skills import _facts as F
from rua.tests.test_syringe_hand_1222 import DISC_S, TRAVEL, episode
from rua.tests.test_syringe_now_1225 import Draw, lab  # noqa: F401 - the fixture


@pytest.fixture
def slides(monkeypatch):
    out = {"m": 0.0}
    monkeypatch.setattr(SPL, "now", lambda _n: {"travel_m": out["m"]})
    return out


def close(d, ad, sess, s):
    """The left hand closed at the height s on the syringe's axis, 16 mm open, pressing on it."""
    ad.g["left"] = np.array([0.0, 0.0, 0.5 + s])
    sess.shape_cmd["left"], ad.w["left"], ad.on["left"] = -1.0, 0.016, "syr"
    d.sample()


def let_go(d, ad, sess):
    sess.shape_cmd["left"], ad.w["left"], ad.on["left"] = 1.0, 0.05, None
    d.sample()


def pull(d, ad, slides, to):
    ad.g["left"] = np.array([0.0, 0.0, 0.5 + DISC_S + to])
    slides["m"] = to
    d.sample()


def test_a_short_pull_and_a_second_one_from_where_the_disc_stands(slides):
    d, ad, sess, _st = episode()
    close(d, ad, sess, DISC_S)
    pull(d, ad, slides, 0.012)
    let_go(d, ad, sess)
    assert d.readout(False)["code"] == "PULL_SHORT" and d.disc_at() == pytest.approx(DISC_S + 0.012)
    close(d, ad, sess, DISC_S + 0.012)                                    # the real disc, 12 mm out: until 12-25 "height", not counted
    assert d.open and d.last_grip["along_axis_from_disc_mm"] == pytest.approx(0.0, abs=0.05)
    pull(d, ad, slides, TRAVEL)
    let_go(d, ad, sess)
    r = d.readout(False)
    assert r["success"] and [p["travel_mm"] for p in r["pulls"]] == [pytest.approx(12.0, abs=0.01), pytest.approx(1e3 * TRAVEL - 12.0, abs=0.01)]


@pytest.mark.parametrize("off,counts", ((-0.0102, False), (-0.0098, True), (0.0098, True), (0.0102, False), (-0.012, False)))
def test_the_tolerance_is_the_same_about_the_true_place(slides, off, counts):
    slides["m"] = 0.012
    d, ad, sess, _st = episode()
    close(d, ad, sess, DISC_S + 0.012 + off)                              # -0.012: the place where the disc was
    assert (d.open is not None) is counts and ("height" in d.last_grip["fails"]) is not counts


def test_without_a_plunger_of_its_own_as_before(monkeypatch):
    monkeypatch.setattr(SPL, "now", lambda _n: None)
    d, ad, sess, _st = episode()
    assert d.out_m() is None and d.disc_at() == d.disc_s == DISC_S
    close(d, ad, sess, DISC_S + 0.0098)
    assert d.open is not None


def test_the_reward_reads_it_there_too(slides):
    d, *_ = episode()
    a = d.disc_now()[0][2]
    slides["m"] = 0.012
    assert d.disc_now()[0][2] - a == pytest.approx(0.012)


def test_the_line_says_it(lab, slides, monkeypatch):  # noqa: F811
    monkeypatch.setenv(SN.ENV, "1")
    a = SN.now(lab, Draw())["is"]
    slides["m"] = 0.0144
    b = SN.now(lab, Draw())["is"]
    assert b["disc_at"][2] - a["disc_at"][2] == pytest.approx(0.0144, abs=2e-4) and a["out_mm"] == 0.0 and "(its plunger 14 mm out)" in SN.words(b, "syringe_10ml_4")
    monkeypatch.setattr(SPL, "now", lambda _n: None)
    assert "plunger" not in SN.words(SN.now(lab, Draw())["is"], "syringe_10ml_4")


@pytest.mark.parametrize("own", (True, False))
def test_the_start_says_whether_it_slides(monkeypatch, own):
    monkeypatch.setattr(SPL, "now", lambda _n: {"travel_m": 0.0144} if own else None)
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "way", lambda _s, v: [round(float(c), 2) for c in v])
    monkeypatch.delenv(SN.ENV, raising=False)
    d, _ad, sess, _st = episode()
    d.type_s, d.T.interior = "x", lambda _t: types.SimpleNamespace(floor=0.0, top=0.1, mouth_r=lambda: 0.01)
    s = " ".join(d.short_facts(sess))
    assert ("one rigid body" in s) is not own and ("Its plunger slides in the barrel: it stands 14 mm out now" in s) is own and ("as it stands then" in s) is own
    assert f"({1e3 * (DISC_S + (0.0144 if own else 0.0)):.0f} mm above the Luer tip end)" in s


def test_a_look_that_leaves_the_syringe_out_leaves_its_plunger_out(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import both_hands as BH
    from rua.host2 import bodies as HB
    room = ["/w/syr_1", "/w/syr_1_plunger", "/w/syr_2_plunger", "/w/vial_1"]
    f = types.SimpleNamespace(_room=lambda: types.SimpleNamespace(bodies=room), thing=lambda sc, k: room[sc.ids[k]][3:])
    sc = types.SimpleNamespace(n=4, ids=[0, 1, 2, 3], room=types.SimpleNamespace(name=lambda i: room[i]))
    monkeypatch.setattr(BH.MINE, "finder", lambda _s: f)
    ses = types.SimpleNamespace(_name=lambda p: p[3:])
    monkeypatch.setitem(SPL.STATE, "bodies", {})
    assert BH.paths_of(ses, ("syr_1", "syr_1_cap")) == ("/w/syr_1",) and list(HB.things_in(f, sc, ("syr_1",))) == [True, False, False, False]      # no sliding plunger in the room: as before
    monkeypatch.setitem(SPL.STATE, "bodies", {"syr_1": {}, "syr_2": {}})
    assert BH.paths_of(ses, ("syr_1", "syr_1_cap")) == ("/w/syr_1", "/w/syr_1_plunger") and list(HB.things_in(f, sc, ("syr_1",))) == [True, True, False, False]
    assert SPL.with_own(("vial_1",)) == ("vial_1",) and SPL.with_own(("syr_1", "syr_1_plunger")) == ("syr_1", "syr_1_plunger")


def test_the_line_says_whose_way_it_counts(lab, slides, monkeypatch):  # noqa: F811
    from rua.skills import _now as N
    monkeypatch.setenv(SN.ENV, "1")
    slides["m"] = 0.009
    tu = Draw()
    for mode, want in (("in the hands", "the pulling hand has gone 14 of 15 mm so far"), ("by the plunger", "14 of 15 mm drawn so far")):
        tu.mode = mode
        d = {"syringe": True, "name": "syringe_10ml_4", "asked_mm": 14.53, "part": 0.98, **SN.now(lab, tu)}
        assert N._t_tool(dict(d, part=0.98)).startswith(f"plunger of syringe_10ml_4: {want}")
