"""12-22, from the talks of labs 3 and 4: ways in from the side, a furnace's own tolerance, standing places and grips for the few places that need their own."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2.labtask import assist as AS, stands as SD
from rua.skills import _facts as F
from rua.tests.test_rl_reward_1222 import MISS, bottle, boxes, claw, run  # noqa: F401  (boxes: the made-up items' own fixture)

BODY = "unitree_g1d_dex3"
CRUCIBLE, NMR = "labware.haldenwanger_crucible_79mf6", "labware.norell_nmr_tube_5mm_7in"


# ------------------------------------------------------------------------------------------------ ways in from the side
def test_the_opening_in_a_side_wall_is_measured_round_the_thing():
    window = lambda x, z: -0.055 <= x <= 0.045 and -0.015 <= z <= 0.185                    # noqa: E731
    a, b, c, d = F.opening(window, (-0.3, -0.3), (0.3, 0.3))
    assert (round(a, 3), round(b, 3), round(c, 3), round(d, 3)) == (-0.05, 0.04, -0.01, 0.18)
    assert F.opening(lambda x, z: False, (-0.3, -0.3), (0.3, 0.3)) is None                 # shut at the thing's own height
    bar = lambda x, z: window(x, z) and not (x > 0.015 and z > 0.095)                      # noqa: E731   a corner is not free: drawn in until all of it is
    a, b, c, d = F.opening(bar, (-0.3, -0.3), (0.3, 0.3))
    assert all(bar(x, z) for x in np.arange(a, b + 1e-9, 0.01) for z in np.arange(c, d + 1e-9, 0.01)) and b - a > 0.05 and d - c > 0.05


@pytest.fixture
def chamber(monkeypatch):
    """A box round a pan at (0.65, 0.0, 1.0): front glass at x 0.58, lid at z 1.23, the left side a post with an opening from x 0.59 to 0.69 and from z 1.0 to 1.21, the right side shut."""
    from rua.host2 import manual
    from rua.isaac import clearance as CL, observe as OB

    def rays(p, d, reach):
        x, y, z = (float(c) for c in p)
        k = int(np.argmax(np.abs(d)))
        s = float(np.sign(d[k]))
        wall = {(0, -1): x - 0.58, (0, 1): 0.70 - x, (2, 1): 1.23 - z, (2, -1): z - 1.0}.get((k, s))
        if k == 1:
            wall = (0.09 if s < 0 else None if 0.59 <= x <= 0.69 and 1.0 <= z <= 1.21 else 0.09)
        return [(wall, "balance_01")] if wall is not None and 0.0 <= wall <= reach else []
    monkeypatch.setattr(OB, "env_origin", lambda inner: np.zeros(3))
    monkeypatch.setattr(OB, "T_world_base", lambda inner: np.eye(4))
    monkeypatch.setattr(CL, "_skip", lambda inner, names=(): set(names or ()))
    monkeypatch.setattr(CL, "_rays", rays)
    monkeypatch.setattr(CL, "first_other", lambda hits, skip: next(iter(hits), None))
    monkeypatch.setattr(manual, "agent_facts", lambda s: s)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])


def test_the_other_ways_name_what_is_open_and_what_is_shut(chamber):
    s = F.other_ways(NS(inner=None), [0.65, 0.0, 1.012], 1.012, 1.048, "the place")
    assert "from its left free over" in s and "from x 0.59 to 0.6" in s and "to 1.21" in s
    assert "from its right shut by balance_01 (at y -0.09)" in s and "from above shut by balance_01 (at z 1.23)" in s
    assert "move" not in s and "hand" not in s                                            # a fact, no recipe


# ------------------------------------------------------------------------------------------------ a furnace's slot
class Tongs:
    TX = NS(PLACE_TOL=(0.008, 0.004, 6.0))
    tg = "tongs_1"

    def tongs_state(self):
        return {"tongs_docked": True, "tongs_held": False}


def test_a_furnace_slot_says_its_own_check_and_no_way_to_do_it():
    assert F.furnace_slot(NS(), "c") is None and F.furnace_slot(NS(tongs=None), "c") is None
    s = F.furnace_slot(NS(tongs=Tongs()), "c")
    assert "tongs_1" in s and "there now" in s and "tongs or bare hand" in s
    assert not any(w in s for w in ("yaw", "xyz", "[", "Hand-over"))
    src = Path(F.__file__).read_text()
    body = src[src.index("\ndef place("):src.index("\ndef furnace_slot(")]
    assert "_tongs_lines, sess" not in body and "tg.PLACE_TOL" in body


def test_the_reward_of_a_furnace_place_uses_the_judges_tolerance():
    def phi(off, tongs):
        b = bottle(by=(off - 0.5, 0.6, 0.0))
        b.scene.target = lambda loc, cid: NS(kind="instrument", rest_w=(0.0, 0.6, 0.9), item_rot_w=None, grasp=None)
        ctx = {"tongs": tongs} if tongs else {}
        return run("place", b, [claw([0.0, 0.3, 1.2])], MISS, {}, container="bottle", plan={"to": {"at": [0.0, 0.6, 0.9]}}, **ctx)["phi"]
    assert phi(0.02, None) == phi(0.004, None) == pytest.approx(0.9)
    assert phi(0.02, Tongs()) < 0.6 < phi(0.004, Tongs())                                 # 20 mm off is MISPLACED there: it had paid 0.9


# ------------------------------------------------------------------------------------------------ the helper's grips
def test_a_grip_can_be_for_one_place_only():
    ids = lambda at, item=None: [g["id"] for g in AS.grips_for(BODY, CRUCIBLE, True, item, at)]                 # noqa: E731
    assert ids("desiccator_a2:P1-01")[0].startswith("crucible79mf6_pinch") and len(ids("desiccator_a2:P1-01")) == 4
    assert all("pinch" not in i for at in (None, "ws_furnace:P1", "bench_pad:P3") for i in ids(at)) and len(ids(None)) == 2
    assert {g["hand"] for g in AS.grips_for(BODY, CRUCIBLE, True, None, "desiccator_a2:P1-01")[:2]} == {"left", "right"}


def test_the_tube_hangs_from_two_pads_first():
    g = AS.grips_for(BODY, NMR, True)[0]
    assert g["id"] == "nmr5_tip_right" and g["shape"] == "tip"
    assert all(c["id"] != "nmr5_tip_left" for c in AS.grips_for(BODY, NMR, True))          # never tried: not in the table


# ------------------------------------------------------------------------------------------------ standing places of its own
def test_the_table_of_standing_places_holds_only_what_was_tried():
    T = SD.table(BODY)
    assert T and SD.table("no_such_body") == ()
    for e in T:
        assert set(e) <= {"verbs", "items", "places", "tasks", "first", "right", "left", "evidence", "env", "not_env", "if_free", "of_port", "stations", "into"} and e["evidence"] and e["places"] and ("right" in e or "left" in e)
        near = -0.06 if e["verbs"] == ["valve"] else 0.0          # a gas cabinet leaves the chassis room past the station's line, and the ester's wheel is out of reach from before it
        far = 0.7 if e.get("items") == ["pd_c_10"] and e["verbs"] == ["recap"] else 0.6      # the one place tried and played further out than 0.6 (evidence n8_1225/g33_f)
        assert all(-0.6 <= e[h][0] <= far and near <= e[h][1] <= 0.3 for h in ("right", "left") if h in e)
        assert set(e["verbs"]) <= {"pick", "place", "pour", "uncap", "recap", "swirl", "scrape", "base", "connect", "disconnect", "valve", "pipette"} and e.get("first", "right" if "right" in e else "left") in e         # (a place only one hand gets to has that hand alone)
    assert SD.find(BODY, "pick", "crucible_1", "mt_xpr204e:pan") is SD.find(BODY, "place", "hs_vial_20ml_1", "mt_xpr204e:pan") is not None
    assert SD.find(BODY, "place", "x", "bench_pad:P1") is None and SD.find(BODY, "press", "x", "mt_xpr204e:pan") is None and SD.find(BODY, "pick", "x", None) is None


def test_a_place_is_named_as_the_texts_name_it():
    assert SD.key_of({"instrument": "mt_xpr204e", "slot": "pan"}) == "mt_xpr204e:pan" and SD.key_of({"place": "hood_pad", "position": "P6"}) == "hood_pad:P6"
    assert SD.key_of({"robot": "gripper"}) is None and SD.key_of(None) is None


def port(where, held=None):
    ad = NS(name=BODY, HANDS=("left", "right"), gripped=lambda bs, h: (held or {}).get(h), holding=lambda bs, h: None)
    inner = NS(scene=NS(containers={"c": "c_n", "w": "w_n"}), where=lambda n: (where.get(n), "", {}))
    return NS(_inner=lambda: inner, SC=NS(STATE={"adapter": ad}), body=[None])


def test_the_hand_that_has_the_item_decides_the_side(monkeypatch):
    from rua.host2.labtask import stand_clear as SC_

    monkeypatch.setattr(SC_, "stand_at", lambda port, station, st, u, v, info: dict(info, u=u, v=v))
    pan = {"instrument": "mt_xpr204e", "slot": "pan"}
    pick, place = {"verb_class": "pick", "item": "c"}, {"verb_class": "place", "item": "c", "target": "mt_xpr204e:pan"}
    r = SD.begin(port({"c_n": pan}), pick, "s", {})
    assert r["hand"] == "right" and r["u"] > 0.3
    assert SD.begin(port({"c_n": pan}, {"right": "x_n"}), pick, "s", {})["hand"] == "left"                  # the right hand is full
    left = SD.begin(port({}, {"left": "c_n"}), place, "s", {})
    assert left["hand"] == "left" and left["u"] < -0.3
    assert SD.begin(port({"c_n": {"place": "bench_pad", "position": "P1"}}), pick, "s", {}) is None
    assert SD.begin(port({"c_n": pan}), {"verb_class": "press", "item": "c"}, "s", {}) is None


def test_a_cap_is_laid_down_only_when_the_clamps_jaws_stand_still():
    """Laid between closing jaws it was pushed onto the tube's own place (lab 4, the start of a stretch of the task)."""
    torch = pytest.importorskip("torch")

    class Jaws:
        def __init__(self):
            self.x, self.t = 0.030, 0.0

        @property
        def data(self):
            return NS(joint_pos=torch.tensor([[self.x, self.x]]))
    j = Jaws()

    class Inner:
        env = NS(scene={"clamp": j})

        def hold(self, s):
            j.t, j.x = j.t + s, min(0.067, j.x + 0.054 * s)
    i = Inner()
    assert AS._jaws_shut(i, ["tube"]) == 0.0                                               # no clamp at work
    i.dclamps = {"clamp": {"name": "clamp", "obj": "other", "closing": True}}
    assert AS._jaws_shut(i, ["tube"]) == 0.0 and j.x == 0.030
    i.dclamps = {"clamp": {"name": "clamp", "obj": "tube", "closing": True}}
    assert 0.7 < AS._jaws_shut(i, ["tube"]) < 1.5 and j.x == 0.067
    assert AS._jaws_shut(i, ["tube"]) < 0.5                                                # already shut: two looks


def test_a_hinge_without_a_range_takes_the_simulators_stops():
    """The photometer's lid: the description says "continuous" (0 .. 0); 0 deg was called fully open, and it is shut."""
    torch = pytest.importorskip("torch")

    def sess(a, b):
        art = NS(joint_names=["lid"], data=NS(joint_pos_limits=torch.tensor([[[a, b]]])))
        return NS(inner=NS(env=NS(scene={"unit": art})))
    none = {"type": "continuous", "lower": 0.0, "upper": 0.0}
    assert F.joint_range(none, sess(0.0, 1.5708), "unit", "lid") == pytest.approx((0.0, 1.5708))
    assert F.joint_range(none, sess(-3.4e38, 3.4e38), "unit", "lid") == (None, None)             # no stop anywhere
    assert F.joint_range(none, sess(0.0, 1.0), "other", "lid") == (None, None)
    assert F.joint_range({"lower": -1.42, "upper": 0.0}, sess(0.0, 9.0), "unit", "lid") == (-1.42, 0.0)      # a range of its own stays


def test_every_parts_open_end_is_where_the_labs_open_command_goes():
    """All doors, lids, sashes and covers of the instruments in the lab's own table: 0 = shut and the larger number = open in the texts, and the lab's command moves it the same way."""
    import json
    P = Path(__file__).resolve().parents[1] / "isaac/overlay/pt1214phys/parts"
    if not (P / "sync/phys1214_sync.json").exists():
        pytest.skip("no overlay tables here")
    rows, stops = json.loads((P / "sync/phys1214_sync.json").read_text())["rows"], json.loads((P / "limits/phys1214_limits.json").read_text())["assets"]
    n, none, ends = 0, [], []
    for r in rows:
        if r.get("state") is None or r.get("scale") is None or not any(w in r["joint"].lower() for w in F.MOVABLE):
            continue
        ji = dict(zip(("lower", "upper"), (r.get("range") or [None, None])))
        lim = stops.get(r["asset"], {}).get("joints", {}).get(r["joint"], {})
        sc = NS(joint_names=[r["joint"]], data=NS(joint_pos_limits=np.array([[[lim.get("lower", np.nan), lim.get("upper", np.nan)]]])))
        lo, hi = F.joint_range(ji, NS(inner=NS(env=NS(scene={"u": sc}))), "u", r["joint"])
        assert lo is not None, r["iid"]
        if ji["lower"] is None:
            none.append(r["iid"])
        full = hi if abs(hi) >= abs(lo) else lo                                             # what parts_of calls fully open
        assert full * float(r["scale"]) > 0, (r["iid"], r["joint"])                         # the command's larger opening is on the same side
        w = r.get("pt1213_writer") or r.get("writer") or {}
        if w.get("state_hi") is not None:
            a, b = (float(w.get(k) or 0.0) * float(r["scale"]) + float(r.get("offset") or 0.0) for k in ("state_lo", "state_hi"))
            if abs(b - full) > 0.05 * abs(full) or abs(a) > 0.05 * abs(full):
                ends.append(r["iid"])
        n += 1
    assert n > 130 and sorted(none) == ["agilent_hplc1260", "agilent_hs8697", "hach_dr6000", "jasco_ftir4700"]
    assert sorted(ends) == ["retsch_as200", "thinky_are310s"]      # the sieve cover rests 0.1 m up (its 0); the mixer's command says 1.7 rad, its hinge stops at 1.5


def test_a_cap_lies_behind_its_bottle_only_when_nothing_else_is_free(monkeypatch):
    """Behind it the hand has to come over the open bottle (lab 4's waste bottle, 110 mm behind; free bench 250 mm beside it)."""
    import sys
    spec = {"b": {"base_offset_m": 0.0, "cap": "c", "radius_m": 0.05, "height_m": 0.2}, "c": {"radius_m": 0.03}}
    X = NS(asset_spec=lambda a: spec[a])
    for name, mod in (("matterix_tasks", NS()), ("matterix_tasks.chemlab_embodied", NS(crosswalk=X)), ("matterix_tasks.chemlab_embodied.crosswalk", X)):
        monkeypatch.setitem(sys.modules, name, mod)
    inner = NS(scene=NS(assets={"bottle": "b"}), env=NS(scene=NS(rigid_objects={})), pose=lambda n: ((0.5, 0.0, 0.9), None))
    port = NS(_inner=lambda: inner, body=(0, 0, "bench"), SC=NS(stations=lambda i: {"bench": {"direction_xy": (0.0, 1.0), "facing_yaw": 0.0}}, env_origin=lambda i: (0.0, 0.0, 0.0)))

    def spots(free):
        monkeypatch.setattr(AS, "_flat", lambda x, y, z, r, **k: 0.9 if free(x - 0.5, y) else None)
        monkeypatch.setattr(AS, "_hand_room", lambda *a, **k: True, raising=False)                              # a look for room round it needs the simulator
        monkeypatch.setattr(AS, "_walled", lambda *a, **k: False)                                                # and an earlier check's look for a wall between
        monkeypatch.setattr(AS, "_walled", lambda *a, **k: False, raising=False)                               # ... and an earlier check's look for a wall between
        return [s[1] for s in AS._beside(port, "bottle")]
    assert spots(lambda x, y: True)[0].startswith("beside it, 110 mm") and not any(s.startswith("behind") for s in spots(lambda x, y: True)[:8])
    assert spots(lambda x, y: x > 0.05 or y > 0.24)[0].startswith("beside it, 250 mm")
    assert spots(lambda x, y: x > 0.05 and abs(y) < 0.01)[0].startswith("behind it, 110 mm")                       # nothing else: there it is


def test_the_seat_of_an_instrument_and_how_near_it_takes_hold(monkeypatch):
    """An Autosorb tube let go 6 mm beside its port fell 325 mm; the facts and the reward spoke of 40 mm."""
    import rua.host2.scene as SC
    from rua.skills.place import facts as PF, reward as PR

    class Sa:
        object_names, slot_names, _holds = ["tube", "vial"], ["port_1", "pan"], [True, False]
        cfg = NS(objects={"tube": {"base_offset_m": 0.1, "fits": None}, "vial": {"base_offset_m": 0.0, "fits": ["pan"]}})
        _seat_tol = [[0.005, 0.010, math.cos(math.radians(10.0))]] * 2

        def slot_pose_w(self, k):
            return [[10.6 + 0.3 * k, 0.2, 1.3]], [[0.0, 0.0, 0.0, 1.0]]                    # one scene, its origin at x 10

        def _anchor_offset(self, k, spec):
            return spec["base_offset_m"]
    monkeypatch.setattr(SC, "semantics_of", lambda env, name: [Sa()] if name == "SlotAttach" else [])
    inner = NS(env=NS(scene=NS(env_origins=[[10.0, 0.0, 0.0]])))
    q = PF.seat_of(inner, "tube", NS(rest_w=(0.601, 0.2, 1.3)))
    assert (q["across"], q["along"], round(q["deg"], 3)) == (0.005, 0.010, 10.0)
    assert abs(q["off"] - 0.001) < 1e-9 and [round(c, 4) for c in q["at"]] == [0.6, 0.2, 1.3]
    assert PF.seat_of(inner, "tube", NS(rest_w=(0.9, 0.2, 1.3))) is None                    # the pan is a surface: it holds nothing
    assert PF.seat_of(inner, "vial", NS(rest_w=(0.601, 0.2, 1.3))) is None                  # does not fit there
    ctx = {"mem": {}}
    assert PR.seat_at(inner, ctx, "tube", NS(rest_w=(0.601, 0.2, 1.3), key="i:port_1"))["across"] == 0.005
    monkeypatch.setattr(SC, "semantics_of", lambda env, name: 1 / 0)
    assert PR.seat_at(inner, ctx, "tube", NS(key="i:port_1"))["across"] == 0.005 and PR.seat_at(inner, ctx, "tube", NS(key="other")) is None


@pytest.mark.parametrize("off, there", ((0.004, True), (0.008, False), (0.03, False)))
def test_a_tube_beside_its_port_is_not_there_yet(off, there, monkeypatch):
    from rua.skills.place import reward as PR
    monkeypatch.setattr(PR, "seat_at", lambda *a: {"across": 0.005, "along": 0.010, "deg": 10.0, "off": 0.0})
    b = bottle(by=(off - 0.5, 0.6, 0.0))
    p = run("place", b, [claw([0.0, 0.3, 1.2])], MISS, {}, container="bottle", plan={"to": {"at": [0.0, 0.6, 0.9]}})["phi"]
    assert (p >= 0.8) == there


@pytest.mark.parametrize("off, says", ((0.0, "10 deg of that, and of nothing further off."), (0.008, "10 deg of its own point, base centre at [0.6, 0.2, 1.3], and of nothing further off.")))
def test_the_seat_line_names_the_seats_point_where_it_is_not_the_places(off, says, monkeypatch):
    from rua.isaac import clearance as CL, observe as OB
    from rua.skills import _facts as F
    from rua.skills.place import facts as PF
    monkeypatch.setattr(PF, "seat_of", lambda *a: {"across": 0.005, "along": 0.010, "deg": 10.0, "off": off, "at": [0.6, 0.2, 1.3]})
    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "robot_root", lambda sess: [])
    monkeypatch.setattr(OB, "env_origin", lambda inner: [0.0, 0.0, 0.0])
    monkeypatch.setattr(CL, "_skip", lambda inner, names: [])
    monkeypatch.setattr(CL, "_rays", lambda p, u, far: [(0.004, "bench", "bench")])
    monkeypatch.setattr(CL, "first_other", lambda hs, sk: hs[0])
    s = F.seat_line(NS(inner=NS(), tongs=None), NS(), "tube_1", {"n": "tube", "spec": {"radius_m": 0.01}}, np.array([0.6, 0.2, 1.3]))
    assert s.startswith("What holds tube_1 there is the instrument: once the hand lets go it takes hold of a thing within 5 mm sideways, 10 mm in height and ") and s.endswith(says)
    monkeypatch.setattr(CL, "_rays", lambda p, u, far: [(0.327, "bench", "bench")])
    assert F.seat_line(NS(inner=NS(), tongs=None), NS(), "tube_1", {"n": "tube", "spec": {"radius_m": 0.01}}, np.array([0.6, 0.2, 1.3])).endswith("; under it there is nothing for 327 mm.")


@pytest.mark.parametrize("cap_at, met", ((0.205, "shelf"), (None, None), (0.9, None)))
def test_what_a_held_jar_meets_with_its_cap_is_named(cap_at, met, monkeypatch):
    """A jar pressed with its cap against a shelf: the outcome line named neither the shelf nor the spot (its outline ended 11 mm lower)."""
    import types
    from rua.isaac import clearance as CL, observe as OB
    from rua.skills import _facts as F, _reward as RW
    box = {"jar": (np.array([0.0, 0.0, 0.1]), np.eye(3), np.array([0.045, 0.045, 0.1]))}
    if cap_at is not None:
        box["jar_cap"] = (np.array([0.0, 0.0, cap_at]), np.eye(3), np.array([0.03, 0.03, 0.01]))
    monkeypatch.setattr(RW, "item_box", lambda inner, n: box.get(n))
    monkeypatch.setattr(F, "tool_axis_points", lambda sess, n: None)
    monkeypatch.setattr(F, "robot_root", lambda sess: [])
    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(OB, "env_origin", lambda inner: [0.0, 0.0, 0.0])
    monkeypatch.setattr(CL, "_skip", lambda inner, names: ["/jar"])
    shelf = NS(rigid_body="", collision="shelf")
    q = NS(overlap_sphere=lambda near, p, rep, any_: rep(shelf) if abs(p[2] - 0.218) <= near and abs(p[0]) < 0.05 else None)       # the shelf's underside at z 0.218
    om, ph = types.ModuleType("omni"), types.ModuleType("omni.physx")
    ph.get_physx_scene_query_interface = lambda: q
    om.physx = ph
    monkeypatch.setitem(sys.modules, "omni", om), monkeypatch.setitem(sys.modules, "omni.physx", ph)
    r = F.held_met(NS(inner=NS(), bs=NS()), "jar")
    assert r.get("contact_with") == met and (met is None or r["contact_at"][2] > 0.2)
