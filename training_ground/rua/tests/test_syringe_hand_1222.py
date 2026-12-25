"""the syringe draw with two hands (rua/host2/syringe_hand.py) - the pure parts and the episode on stand-ins."""
import types

import numpy as np
import pytest

from rua.host2 import syringe_hand as SH
from rua.isaac import syringe_rua as SY

SY2 = {"tip_z": 0.002, "barrel_z": (0.010, 0.072), "flange_top_z": 0.074, "flange_m": (0.022, 0.0105), "od_m": 0.0105, "bore_r_m": 0.00435,
       "tip_d_m": 0.004, "rod_m": (0.0075, 0.026), "disc_m": (0.008, 0.0015), "brim_m3": 3.0e-6}       # tool_specs.SYRINGES (2 mL Anton Paar)
DISC_S = 0.074 + 0.026 + 0.00075
TRAVEL = SY.travel_of(1.5e-6, 0.00435)


def test_the_builds_numbers_are_kept():
    assert SY.TRAVEL_TOL_M == 0.003 and SY.DISC_NARROW_M == 0.004 and SY.DISC_WIDE_M == 0.003      # nothing loosened here
    assert TRAVEL == pytest.approx(0.02523, abs=1e-5)


def test_plunger_grip_bands():
    g = SH.plunger_grip(0.016, DISC_S, 0.0, disc_s_m=DISC_S, disc_r_m=0.008)
    assert g["ok"] and g["opening_band_mm"] == [12.0, 19.0]
    assert SH.plunger_grip(0.0105, DISC_S, 0.0, disc_s_m=DISC_S, disc_r_m=0.008)["fails"] == ["narrow"]        # shut on the 7.5 mm rod
    assert SH.plunger_grip(0.022, DISC_S, 0.0, disc_s_m=DISC_S, disc_r_m=0.008)["fails"] == ["wide"]            # the 22 mm finger flange
    assert SH.plunger_grip(0.016, DISC_S - 0.02, 0.0, disc_s_m=DISC_S, disc_r_m=0.008)["fails"] == ["height"]   # on the rod, not the disc
    assert SH.plunger_grip(0.016, DISC_S, 0.02, disc_s_m=DISC_S, disc_r_m=0.008)["fails"] == ["beside"]


def P(mm, needle=True, end=True, held=True):
    return {"travel_m": mm / 1e3, "needle_ok": needle, "needle_end_ok": end, "barrel_held": held}


@pytest.mark.parametrize("kw, want", [
    (dict(pulls=[P(25.2)]), (True, "OK")),
    (dict(pulls=[P(12.0), P(13.5)]), (True, "OK")),                                   # pulls add up
    (dict(pulls=[P(28.3)]), (False, "PULL_OVER")),
    (dict(pulls=[P(22.1)]), (False, "PULL_SHORT")),
    (dict(pulls=[P(25.2, needle=False)]), (False, "NEEDLE_NOT_IN_LIQUID")),
    (dict(pulls=[P(25.2, end=False)]), (False, "NEEDLE_NOT_IN_LIQUID")),              # the whole syringe was lifted out of the liquid
    (dict(pulls=[]), (False, "PLUNGER_NOT_TAKEN")),
    (dict(pulls=[P(0.2)], ever_on=True), (False, "PULL_SHORT")),
    (dict(pulls=[P(25.2)], open_pull={"travel_m": 0.0}), (False, "PLUNGER_STILL_HELD")),
    (dict(pulls=[P(25.2)], syringe_ok=False), (False, "SYRINGE_DROPPED")),
])
def test_pull_code(kw, want):
    a = dict(open_pull=None, ever_on=bool(kw.get("pulls")), travel_m=TRAVEL, syringe_ok=True)
    a.update(kw)
    assert SH.pull_code(**a) == want


def test_off_by_default_and_only_for_two_hands(monkeypatch):
    monkeypatch.delenv("HOST2_SYRINGE_HAND", raising=False)
    assert SH.start(types.SimpleNamespace(), "pipette", {}, None) is None
    monkeypatch.setenv("HOST2_SYRINGE_HAND", "1")
    one = types.SimpleNamespace(ad=types.SimpleNamespace(hands=lambda bs: ["right"]), bs=None, inner=None)
    assert SH.start(one, "pipette", {"target": "syringe_2ml_1"}, None) is None
    assert SH.start(one, "pour", {}, None) is None


# ---------------------------------------------------------------- the episode on stand-ins: a syringe held upright, tip in the liquid
class Body:
    def __init__(self):
        self.g = {"left": np.array([0.0, 0.0, 0.5 + DISC_S]), "right": np.array([0.0, 0.0, 0.5 + 0.06])}
        self.w = {"left": 0.05, "right": 0.0105}
        self.on = {"left": None, "right": "syr"}

    def hands(self, bs):
        return ["left", "right"]

    def grasp_w(self, bs, h):
        return self.g[h]

    def opening(self, bs, h):
        return self.w[h]

    def holding(self, bs, h):
        return self.on[h] if h == "right" else None

    def gripped(self, bs, h):
        return self.on[h]


def episode(under_mm=5.0):
    ad = Body()
    st = {"z": 0.5, "under": under_mm}
    T = types.SimpleNamespace(quat_mat=lambda q: [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    inner = types.SimpleNamespace(
        pose=lambda o: ((0.0, 0.0, st["z"]), (0, 0, 0, 1)) if o == "syr" else ((0.0, 0.0, 0.4), (0, 0, 0, 1)),
        where=lambda o: ({"robot": "gripper"} if ad.on["right"] == "syr" else None, "", {}),
        _needle_in_liquid=lambda y, s, dp, full: {"ok": st["under"] - (st["z"] - 0.5) * 1e3 >= 1.5, "under_liquid_mm": st["under"] - (st["z"] - 0.5) * 1e3})
    sess = types.SimpleNamespace(ad=ad, bs=None, inner=inner, shape_cmd={"left": 1.0, "right": -1.0}, _o0=lambda: np.zeros(3))
    d = SH.HandDraw.__new__(SH.HandDraw)
    d.s, d.inner, d.ad, d.bs = sess, inner, ad, None
    d.error = d.err_code = None
    d.not_hosted = False
    d.events, d.mode, d.strokes = [], "in the hands", 1
    d.pulls, d.open, d.ever_on, d.last_grip = [], None, False, None
    d.T, d.sy, d.obj_y, d.obj_s, d.dst, d.src = T, SY2, "syr", "src", "syringe_2ml_1", "water"
    d.v, d.travel, d.disc_s, d.dp, d.full = 1.5e-6, TRAVEL, DISC_S, None, {}
    d.where_y0, d.p_s0, d.needle0 = None, (0.0, 0.0, 0.4), {}
    return d, ad, sess, st


def test_a_pull_counts_from_the_disc_to_the_opening_of_the_fingers():
    d, ad, sess, st = episode()
    d.sample()
    assert d.open is None                                               # the left hand is open
    sess.shape_cmd["left"], ad.w["left"], ad.on["left"] = -1.0, 0.016, "syr"
    d.sample()
    assert d.open and d.open["hand"] == "left" and d.open["hold"] == "right"
    for k in range(1, 6):                                               # the fingers leave the disc on the way: the pull goes on while they stay told to close
        ad.g["left"] = np.array([0.0, 0.0, 0.5 + DISC_S + k * TRAVEL / 5])
        ad.on["left"], ad.w["left"] = None, 0.0
        d.sample()
    assert d.readout(False)["code"] == "PLUNGER_STILL_HELD"
    sess.shape_cmd["left"] = 1.0
    r = d.readout(False)
    assert r["success"] and r["code"] == "OK" and r["plunger_travel_mm"] == pytest.approx(25.23, abs=0.01) and r["syringe_hand"] == "right"


def test_lifting_the_whole_syringe_draws_nothing():
    d, ad, sess, st = episode()
    sess.shape_cmd["left"], ad.w["left"], ad.on["left"] = -1.0, 0.016, "syr"
    d.sample()
    for k in range(1, 6):                                               # both hands and the syringe go up together
        dz = k * TRAVEL / 5
        st["z"] = 0.5 + dz
        ad.g["left"] = np.array([0.0, 0.0, 0.5 + DISC_S + dz])
        ad.g["right"] = np.array([0.0, 0.0, 0.56 + dz])
        d.sample()
    sess.shape_cmd["left"] = 1.0
    r = d.readout(False)
    assert not r["success"] and r["code"] == "PULL_SHORT" and abs(r["plunger_travel_mm"]) < 0.01


def test_a_tip_over_the_liquid_fails_and_a_barrel_in_no_hand_starts_nothing():
    d, ad, sess, st = episode(under_mm=0.5)
    sess.shape_cmd["left"], ad.w["left"], ad.on["left"] = -1.0, 0.016, "syr"
    d.sample()
    ad.g["left"] = np.array([0.0, 0.0, 0.5 + DISC_S + TRAVEL])
    d.sample()
    sess.shape_cmd["left"] = 1.0
    assert d.readout(False)["code"] == "NEEDLE_NOT_IN_LIQUID"
    d, ad, sess, st = episode()
    ad.on["right"] = None                                               # the syringe stands somewhere, no hand on its barrel
    sess.shape_cmd["left"], ad.w["left"], ad.on["left"] = -1.0, 0.016, "syr"
    d.sample()
    assert d.open is None and d.readout(False)["code"] == "PLUNGER_NOT_TAKEN"


# ---------------------------------------------------------------- the three ends: the syringe is the verb's tool, no bystander
def pulled(where_at_start=None):
    d, ad, sess, st = episode()
    d.where_y0 = where_at_start
    d.sample()
    sess.shape_cmd["left"], ad.w["left"], ad.on["left"] = -1.0, 0.016, "syr"
    d.sample()
    ad.g["left"] = np.array([0.0, 0.0, 0.5 + DISC_S + TRAVEL])
    d.sample()
    sess.shape_cmd["left"], ad.on["left"], ad.w["left"] = 1.0, None, 0.05
    d.sample()
    return d, ad


def test_end_in_the_hand_is_ok():
    d, ad = pulled({"place": "analysis_drawer", "position": "D2"})
    r = d.readout(False)
    assert r["success"] and r["code"] == "OK" and r["syringe_held"] and r["syringe_hand"] == "right"


def test_end_back_in_its_own_seat_is_ok():
    seat = {"place": "analysis_drawer", "position": "D2"}
    d, ad = pulled(seat)
    ad.on["right"] = None
    d.inner.where = lambda o: (dict(seat), "analysis_drawer:D2", {})
    r = d.readout(False)
    assert r["success"] and r["code"] == "OK" and not r["syringe_held"] and r["syringe_where"] == seat


@pytest.mark.parametrize("now", [None, {"place": "analysis_drawer", "position": "D1"}, {"place": "bench_pad", "position": "P1"}])
def test_end_lying_about_or_standing_somewhere_else_is_not_ok(now):
    d, ad = pulled({"place": "analysis_drawer", "position": "D2"})
    ad.on["right"] = None
    d.inner.where = lambda o: (now, "", {})
    r = d.readout(False)
    assert not r["success"] and r["code"] == "SYRINGE_DROPPED"


def test_the_judge_takes_only_this_syringe_out_of_the_bystanders():
    from rua.skills.pipette import judge as J

    d, ad = pulled({"place": "analysis_drawer", "position": "D2"})
    assert d.own_items() == ["syr"]
    ctx = {"tooluse": d, "collateral": {"syr": {"loc": {"place": "analysis_drawer", "position": "D2"}}, "syr_other": {"loc": 1}, "tube": {"loc": 2}}}
    r = J.check(d.inner, ctx)
    assert r["success"] and set(ctx["collateral"]) == {"syr_other", "tube"}
    d.error = "x"
    assert d.own_items() == []                                          # a draw that this scene does not host excuses nothing
    plain = types.SimpleNamespace(readout=lambda k: {"success": True})  # every other tool: the list as it was
    ctx = {"tooluse": plain, "collateral": {"syr": 1}}
    assert J.check(None, ctx) == {"success": True} and ctx["collateral"] == {"syr": 1}
