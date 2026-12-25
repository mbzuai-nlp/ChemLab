"""12-13 (amendment SY): the syringe draw as a RUA verb (rua/isaac/syringe_rua.py), its probe program and preflight mode - pure parts."""
import json
import math
import types

import pytest

from rua.isaac import syringe_rua as SY

SY2 = {"tip_z": 0.002, "barrel_z": (0.010, 0.072), "flange_top_z": 0.074, "flange_m": (0.022, 0.0105), "od_m": 0.0105, "bore_r_m": 0.00435,
       "tip_d_m": 0.004, "rod_m": (0.0075, 0.026), "disc_m": (0.008, 0.0015), "brim_m3": 3.0e-6}       # tool_specs.SYRINGES (2 mL Anton Paar)


def test_travel_is_volume_over_bore_area():
    assert SY.travel_of(1.5e-6, 0.00435) == pytest.approx(0.02523, abs=1e-5)
    assert SY.travel_of(1.0e-6, 0.00435) == pytest.approx(0.01682, abs=1e-5)


def test_disc_grip_check_bands():
    ok = SY.disc_grip_check(0.0160, (0.0, 0.0, 0.0), 0.008, 0.0015, 0.0255)
    assert ok["ok"] and ok["opening_band_mm"] == [12.0, 19.0]
    assert SY.disc_grip_check(0.0119, (0.0, 0.0, 0.0), 0.008, 0.0015, 0.0255)["fails"] == ["narrow"]      # shut past the disc
    assert SY.disc_grip_check(0.0220, (0.0, 0.0, 0.0), 0.008, 0.0015, 0.0255)["fails"] == ["wide"]        # the 22 mm finger flange
    assert SY.disc_grip_check(0.0160, (0.0, 0.0, 0.0250), 0.008, 0.0015, 0.0255)["fails"] == ["height"]   # disc not between the pads
    assert SY.disc_grip_check(0.0160, (0.0, 0.0, -0.0247), 0.008, 0.0015, 0.0255)["ok"]
    # the flange's narrow side (10.5 mm) and the rod (7.5 mm) are under the scene's own narrow limit for every syringe of the scene
    assert SY.disc_grip_check(0.0105, (0.0, 0.0, 0.0), 0.008, 0.0015, 0.0255)["fails"] == ["narrow"]
    assert SY.still_on_disc(0.0121, 0.008) and not SY.still_on_disc(0.0119, 0.008)


def test_pull_tracker_counts_hand_travel_from_the_close_to_the_open():
    tr = SY.PullTracker()
    n = []
    needle = lambda: n.append(1) or {"ok": True, "under_liquid_mm": 9.0}     # noqa: E731
    assert tr.update(False, False, 0.30, (0.0, 0.0), needle) is None
    assert tr.update(True, True, 0.30, (0.0, 0.0), needle) == "start"
    assert tr.update(True, True, 0.31, (0.0, 0.0), needle) == "keep"
    assert tr.update(False, True, 0.3252, (0.001, 0.0), needle) == "keep"         # past the pads: the pull goes on until opened
    assert tr.open_rec()["travel_m"] == pytest.approx(0.0252)
    assert tr.update(False, False, 0.3252, (0.001, 0.0), needle) == "end"
    assert len(n) == 1 and tr.ever_on and tr.open is None
    p = tr.pulls[0]
    assert p["travel_m"] == pytest.approx(0.0252) and p["needle_ok"] and p["lateral_m"] == pytest.approx(0.001)


def test_the_pull_ends_where_the_fingers_open_not_at_the_last_sample():
    tr = SY.PullTracker()
    tr.update(True, True, 0.281, (0.0, 0.0))
    tr.update(False, True, 0.304, (0.0, 0.0))          # the last sample inside a fast move
    tr.update(False, False, 0.3063, (0.0, 0.0))        # the opening: the hand is held where the move ended
    assert tr.pulls[0]["travel_m"] == pytest.approx(0.0253)


def test_draw_code():
    kw = dict(open_pull=None, ever_on=True, travel_m=0.0252, syringe_in_clamp=True, syringe_held=False)
    good = {"travel_m": 0.0250, "needle_ok": True}
    assert SY.draw_code(pulls=[good], **kw) == (True, "OK")
    assert SY.draw_code(pulls=[{"travel_m": 0.0221, "needle_ok": True}], **kw) == (False, "PULL_SHORT")     # 3.1 mm short
    assert SY.draw_code(pulls=[{"travel_m": 0.0283, "needle_ok": True}], **kw) == (False, "PULL_OVER")
    assert SY.draw_code(pulls=[{"travel_m": 0.0222, "needle_ok": True}], **kw) == (True, "OK")             # 3.0 - eps: inside (< 3 mm)
    assert SY.draw_code(pulls=[{"travel_m": 0.012, "needle_ok": True}, {"travel_m": 0.013, "needle_ok": True}], **kw) == (True, "OK")
    assert SY.draw_code(pulls=[{"travel_m": 0.0, "needle_ok": False}, good], **kw) == (True, "OK")          # a close that missed
    assert SY.draw_code(pulls=[dict(good, needle_ok=False)], **kw) == (False, "NEEDLE_NOT_IN_LIQUID")
    assert SY.draw_code(pulls=[], **dict(kw, ever_on=False)) == (False, "PLUNGER_NOT_TAKEN")
    assert SY.draw_code(pulls=[], **kw) == (False, "PULL_SHORT")
    assert SY.draw_code(pulls=[], **dict(kw, open_pull={"travel_m": 0.025})) == (False, "PLUNGER_STILL_HELD")
    assert SY.draw_code(pulls=[good], **dict(kw, syringe_in_clamp=False)) == (False, "SYRINGE_OUT_OF_CLAMP")
    assert SY.draw_code(pulls=[good], **dict(kw, syringe_held=True)) == (False, "SYRINGE_OUT_OF_CLAMP")


def test_rel_in_hand():
    R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]          # a top-down hand: its z points down
    assert SY.rel_in_hand(R, (0.5, 0.0, 0.3), (0.5, 0.0, 0.28)) == pytest.approx([0.0, 0.0, 0.02])


# ------------------------------------------------------------------ the episode with a stand-in scene
def _qmat(q):
    x, y, z, w = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


FT = types.SimpleNamespace(PAD_HALF_M=0.0255, quat_mat=_qmat,
                           add=lambda *v: tuple(sum(c) for c in zip(*v)),
                           mat_vec=lambda R, v: tuple(sum(R[i][k] * v[k] for k in range(3)) for i in range(3)),
                           col=lambda R, j: (R[0][j], R[1][j], R[2][j]))
FTS = types.SimpleNamespace(NEEDLE_BODIES={"n70": {"size": "0.90 x 70 mm", "cannula_z": (0.003, 0.073)}})
TOPDOWN = (1.0, 0.0, 0.0, 0.0)                     # x, y, z, w: half a turn about x -> z down


class _Inner:
    def __init__(self):
        self.width = 0.08
        self.tcp = (0.60, 0.10, 1.10)
        self.y_at = ((0.60, 0.10, 0.90), (0.0, 0.0, 0.0, 1.0))
        self.clamp_state = {"syr": {"station": "analysis", "stand": 0, "place": "analysis_syringe_stand", "position": "clamp", "q": TOPDOWN}}
        self.needle_ok = True
        self.calls = []
        self.rows = []
        self.susp = None
        self.syringe_needle = {"syr": "nd"}
        self.scene = types.SimpleNamespace(needle_objs={"nd": {"type": "n70"}})

    def _finger_width(self):
        return self.width

    def _ee_now(self):
        return self.tcp, TOPDOWN

    def pose(self, n):
        return self.y_at if n == "syr" else ((0.60, 0.10, 0.80), (0.0, 0.0, 0.0, 1.0))

    def _needle_in_liquid(self, y, s, dp, full):
        self.calls.append(self.tcp)
        return {"ok": self.needle_ok, "under_liquid_mm": 9.0 if self.needle_ok else -2.0, "over_floor_mm": 20.0, "radial_mm": 0.4,
                "r_in_mm": 12.0, "point_w": [0.6, 0.1, 0.81], "why": None if self.needle_ok else "the needle point is 2.0 mm over the liquid"}

    def held(self, n):
        return False

    def where(self, n):
        return ({"place": "analysis_syringe_stand", "position": "clamp" if n == "syr" else "base"}, "", {})

    def _suspend_container_holds(self, on, which=None):
        self.susp = ("on" if on else ("off", which))
        return ["ga"] if on else []


def _sd(**kw):
    s = object.__new__(SY.SyringeDraw)
    inner = _Inner()
    for k, v in kw.items():
        setattr(inner, k, v)
    s.s, s.inner = types.SimpleNamespace(closed_cmd=False), inner
    s.error, s.err_code, s.not_hosted, s.nh_success, s.events, s.mode, s.strokes = None, None, False, False, [], "in the stand's clamp", 1
    s.tr, s.last_grip, s.suspended, s._susp_on = SY.PullTracker(), None, ["ga"], True
    s.T, s.TS, s.sy = FT, FTS, SY2
    s.dst, s.src, s.obj_y, s.obj_s, s.type_y = "syr", "src", "syr", "src", "labware.antonpaar_syringe_2ml_luer_51974"
    s.v, s.travel = 1.5e-6, SY.travel_of(1.5e-6, SY2["bore_r_m"])
    s.full, s.dp, s.station = {}, None, "analysis"
    s.cs = inner.clamp_state["syr"]
    s.fp = types.SimpleNamespace(jaw_h=0.15, spot=types.SimpleNamespace(name="s1", u=0.42, z=0.857, v=0.36))
    s.where_y0 = inner.where("syr")[0]
    s.p_s0 = (0.60, 0.10, 0.80)
    s.needle0 = inner._needle_in_liquid("syr", "src", None, {})
    s.rows0 = 0
    return s


DISC_Z = 0.90 + 0.074 + 0.026 + 0.00075


def _pull(s, dz=None, width=0.016):
    dz = s.travel if dz is None else dz
    s.inner.tcp = (0.60, 0.10, DISC_Z)
    s.s.closed_cmd = True
    s.inner.width = width
    s.sample()
    s.inner.tcp = (0.60, 0.10, DISC_Z + dz)
    s.sample()
    s.s.closed_cmd = False
    s.inner.width = 0.08
    s.sample()


def test_a_pull_on_the_disc_draws_and_reads_ok():
    s = _sd()
    s.inner.tcp = (0.60, 0.10, DISC_Z + 0.05)       # closed over nothing: no pull
    s.s.closed_cmd = True
    s.inner.width = 0.0
    s.sample()
    assert s.tr.open is None and not s.tr.ever_on
    s.s.closed_cmd = False
    s.sample()
    _pull(s)
    r = s.readout(False)
    assert r["code"] == "OK" and r["success"] and r["plunger_travel_mm"] == pytest.approx(25.23, abs=0.01)
    assert r["pulls"][0]["needle_ok"] and not r["plunger_held"] and r["syringe_in_clamp"] and r["transfer"] == "ledger"
    assert s.inner.calls[1:] == [(0.60, 0.10, DISC_Z)]              # the needle test (after the one at the start) when the fingers took the disc
    assert s.actuate("x", "draw")["reason"] == "NO_TOOL"


def test_a_pull_past_the_pads_counts_until_the_fingers_open():
    s = _sd()
    s.inner.tcp = (0.60, 0.10, DISC_Z)
    s.s.closed_cmd, s.inner.width = True, 0.016
    s.sample()
    s.inner.tcp, s.inner.width = (0.60, 0.10, DISC_Z + s.travel), 0.0118      # the pads past the disc: the fingers settle narrower
    s.sample()
    s.s.closed_cmd = False
    s.sample()
    r = s.readout(False)
    assert r["code"] == "OK" and r["plunger_travel_mm"] == pytest.approx(25.23, abs=0.01)


def test_codes_of_a_short_pull_a_dry_needle_a_hand_still_on_the_disc():
    s = _sd()
    _pull(s, dz=0.010)
    assert s.readout(False)["code"] == "PULL_SHORT"
    s = _sd(needle_ok=False)
    _pull(s)
    r = s.readout(False)
    assert r["code"] == "NEEDLE_NOT_IN_LIQUID" and "over the liquid" in r["pulls"][0]["why"]
    s = _sd()
    s.inner.tcp = (0.60, 0.10, DISC_Z)
    s.s.closed_cmd, s.inner.width = True, 0.016
    s.sample()
    assert s.readout(False)["code"] == "PLUNGER_STILL_HELD"
    s = _sd()
    _pull(s, width=0.022)                           # closed on something wider (the flange): not the disc
    r = s.readout(False)
    assert r["code"] == "PLUNGER_NOT_TAKEN" and "wide" in r["last_close"]["fails"]


def test_a_gold_call_is_judged_by_the_scene_s_own_record():
    s = _sd()
    s.inner.rows = [{"verb": "pipette", "kind": "physical", "success": True,
                     "report": {"plunger_travel_mm": {"planned": 25.2, "hand": 25.0}, "at_pull": {"ok": True, "under_liquid_mm": 8.0}}}]
    r = s.readout(False)
    assert r["code"] == "OK" and r["ext_pulls"] == 1 and r["pulls"][0]["scripted"]


def test_finish_puts_the_hold_start_back_once():
    s = _sd()
    s.finish()
    assert s.inner.susp == ("off", ["ga"]) and not s._susp_on
    s.inner.susp = None
    s.finish()
    assert s.inner.susp is None


def test_not_hosted_and_refusals_read_out():
    s = _sd()
    s.not_hosted, s.nh_success, s.error = True, True, "pipette into syr: the draw at the syringe stand runs with the syringe in the hand"
    r = s.readout(False)
    assert r["code"] == "NOT_HOSTED" and r["success"] and r["transfer"] is None
    s = _sd()
    s.error, s.err_code = "3 mL do not fit", "UNREACHABLE"
    assert s.readout(False)["code"] == "UNREACHABLE" and "not available" in s.facts(lambda p, d=None: None)[0]


def _frames(p, d=None):
    w = [round(float(c), 4) for c in p]
    a = [round(float(c) - 0.5, 4) for c in p]
    return (w, a) if d is None else (w, a, [round(float(c), 4) for c in d], [round(float(c), 4) for c in d])


# ------------------------------------------------------------------ preflight (--syringe) and the commit account
TRACE = {"containers_touched": {"syr": {"type": "labware.antonpaar_syringe_2ml_luer_51974"}, "src": {"type": "labware.duran_bottle"}},
         "requests": [{"argv": ["chemlab", "robot", "goto", "analysis"], "exit": 0},
                      {"argv": ["chemlab", "robot", "place", "analysis_syringe_stand:clamp"], "exit": 0},
                      {"argv": ["chemlab", "robot", "pipette", "--from", "src", "--to", "syr", "--volume", "1.5mL"], "exit": 0},
                      {"argv": ["chemlab", "robot", "status"], "exit": 0},
                      {"argv": ["chemlab", "robot", "pick", "syr"], "exit": 0}],
         "trace": [{"verb": "pipette", "req": 2, "args": ["src", "syr", "1.5mL", None],
                    "pre_locations": {"syr": {"place": "analysis_syringe_stand", "position": "clamp"},
                                      "src": {"place": "analysis_syringe_stand", "position": "base"}}}],
         "robot_start": {"station": "bench"}}


def test_physical_account_of_a_syringe_draw():
    from robot_harness.executors import rua as R
    s = R.physical_account("pipette", {"syringe_draw": "in the stand's clamp", "plunger_travel_mm": 10.0, "travel_planned_mm": 25.2,
                                       "pulls": [{"travel_mm": 10.0, "needle_ok": True}], "plunger_held": False, "syringe": "syr",
                                       "syringe_in_clamp": True, "syringe_held": False})
    assert "plunger pulled 10.0 mm of 25.2 mm (1 pull(s))" in s and "in the stand's clamp" in s and "off the disc" in s
    assert R.physical_account("pipette", {"strokes_done": 1, "strokes_needed": 2, "tool": "p"}).startswith("strokes done 1 of 2")


def test_start_only_for_a_pipette_into_a_syringe(monkeypatch):
    T = types.SimpleNamespace(is_syringe=lambda t: t == "labware.antonpaar_syringe_2ml_luer_51974")
    monkeypatch.setattr(SY, "_mods", lambda: (None, T, None))
    made = []
    monkeypatch.setattr(SY, "SyringeDraw", lambda sess, plan, world: made.append(plan) or "draw")
    specs = {"syr": {"type": "labware.antonpaar_syringe_2ml_luer_51974"}, "tube": {"type": "labware.falcon_15ml"}}
    sess = types.SimpleNamespace(inner=types.SimpleNamespace(scene=types.SimpleNamespace(spec=types.SimpleNamespace(containers=specs))))
    assert SY.start(sess, "scrape", {"target": "syr"}, None) is None
    assert SY.start(sess, "pipette", {"target": "tube"}, None) is None
    assert SY.start(sess, "pipette", {"target": "syr"}, None) == "draw" and made == [{"target": "syr"}]
    assert math.isclose(SY.TRAVEL_TOL_M, 0.003) and "PULL_SHORT" in SY.CODES
