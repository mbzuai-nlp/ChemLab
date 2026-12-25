"""what a hand holds when the thing has its own cap, where the thin pinch takes a thing, the carried item over a new verb and in
the route's radius, and the doable rows of the picks, places and pours.  Offline (no Isaac)."""
import json
import math
import os
import types
from pathlib import Path

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2.labtask import doable as DO

REPO = Path(__file__).resolve().parents[2]
VERBS = REPO / "rua/host2/checks/room/lab1_gc_ester_verbs_v2.json"
ROWS = REPO / "rua/rl_lab/doable/unitree_g1d_dex3.json"


# ---------------------------------------------------------------- a thing and its own cap are one thing in the hand
LINKS = ["left_hand_palm_link", "left_hand_thumb_2_link", "left_hand_index_1_link", "left_hand_middle_1_link"]


def _session(names, on, support):
    """A Session with only its contact tables: on = {(link row, object): force of the object on the link}, support = {object: what else presses on it}."""
    s = object.__new__(SM.Session)
    s.obj_names, s.si = list(names), {n: k for k, n in enumerate(LINKS)}
    s.sense_links = {"left": list(LINKS), "right": []}
    s.finger_links = {"left": {"thumb": [LINKS[1]], "index": [LINKS[2]], "middle": [LINKS[3]]}, "right": {"thumb": [], "index": [], "middle": []}}
    s.f_mat = np.zeros((len(LINKS), len(names), 3))
    for (link, o), f in on.items():
        s.f_mat[link, names.index(o)] = f
    s.f_net = s.f_mat.sum(1)
    # what the contact engine reports for an object: every contact on it = the hand's part (the reaction) and the rest
    s.f_obj = np.array([np.asarray(support.get(o, (0, 0, 0)), float) - s.f_mat[:, k].sum(0) for k, o in enumerate(names)])
    s.f_raw = (s.f_net, s.f_mat, s.f_obj)
    s.RA = np.eye(3)
    s.wc = types.SimpleNamespace(pairs=lambda: [])
    return s


# measured on the acetic acid bottle taken from above (slot 19): the hand presses on the bottle and harder on the cap, the cap passes 12 N on
CAPPED = {(1, "acid"): (0, 7.8, 0), (2, "acid"): (0, -12.7, 0), (3, "acid"): (0, -16.9, 0),
          (1, "acid_cap"): (0, 39.8, 0), (2, "acid_cap"): (0, -17.2, 0), (3, "acid_cap"): (0, -26.6, 0)}


def _acid(extra=(0, 0, 0)):
    """Hanging free in the hand: what the cap presses on the bottle is what the bottle presses back (the bottle's weight aside)."""
    f = np.array([0.0, 12.0, 0.0])
    return _session(["acid", "acid_cap"], CAPPED, {"acid": f + np.asarray(extra, float), "acid_cap": -f})


def test_a_capped_bottle_hanging_in_the_hand_is_held():
    s = _acid()
    assert s._holding_now("left") == "acid"                      # was None: 12 N of its own cap counted as something else carrying it
    assert s._gripped_now("left") == "acid"                      # was the cap (the harder grip): the bottle then counted as the world


def test_a_bottle_that_still_stands_is_not_held():
    s = _acid(extra=(0, 0, 1.4))                                 # its weight carried by the shelf
    assert s._holding_now("left") is None and s._gripped_now("left") == "acid"
    assert np.linalg.norm(s._outside("acid", s.f_mat, s.f_obj)) == pytest.approx(1.4)


def test_the_own_cap_is_no_outside_force_and_a_real_touch_is():
    s = _acid()
    assert np.linalg.norm(s.ext_force("left", "acid")) == pytest.approx(0.0, abs=1e-9)
    s = _acid(extra=(20.0, 0, 0))                                # the held bottle runs into something
    assert np.linalg.norm(s.ext_force("left", "acid")) == pytest.approx(20.0)
    assert s.contact_where("left", "acid") == "held acid"


def test_a_cap_gripped_alone_is_the_cap():
    s = _session(["acid", "acid_cap"], {(1, "acid_cap"): (0, 5.0, 0), (2, "acid_cap"): (0, -5.0, 0)}, {})
    assert s._gripped_now("left") == s._holding_now("left") == "acid_cap"


# measured on the sulfuric acid bottle hanging in the left hand at the cabinet (slot 19): the thumb on the cap alone, two fingers behind the shoulder
THUMB_ON_CAP = {(2, "acid"): (0, -13.99, 0), (3, "acid"): (0, -13.59, 0), (1, "acid_cap"): (0, 57.38, 0), (2, "acid_cap"): (0, -12.0, 0), (3, "acid_cap"): (0, -17.8, 0)}


def test_thumb_on_the_cap_and_fingers_on_the_bottle_hold_the_bottle():
    f = np.array([0.0, -27.58, 0.0])                             # hanging free: the cap passes on to the bottle what the two fingers press
    s = _session(["acid", "acid_cap"], THUMB_ON_CAP, {"acid": f, "acid_cap": -f})
    assert s._holding_now("left") == s._gripped_now("left") == "acid"            # was None: "the hand holds nothing" for a bottle in the air
    s = _session(["acid", "acid_cap"], THUMB_ON_CAP, {"acid": f + [0, 0, 3.0], "acid_cap": -f})       # the same hand while the bottle still stands
    assert s._holding_now("left") is None and s._gripped_now("left") == "acid_cap"


def test_a_hand_that_turns_the_cap_of_a_bottle_in_the_other_hand_grips_the_cap():
    names = ["acid", "acid_cap"]
    right = [n.replace("left", "right") for n in LINKS]
    s = _session(names, {}, {})
    s.si.update({n: len(LINKS) + k for k, n in enumerate(right)})
    s.sense_links["right"] = right
    s.finger_links["right"] = {"thumb": [right[1]], "index": [right[2]], "middle": [right[3]]}
    s.f_mat = np.zeros((2 * len(LINKS), 2, 3))
    for (l, k), f in {(1, 0): (0, 9.0, 0), (2, 0): (0, -9.0, 0),                 # the left hand holds the bottle
                      (5, 1): (0, 6.0, 0), (6, 1): (0, -6.0, 0), (6, 0): (0, -0.5, 0)}.items():      # the right one has the cap, a finger brushes the bottle
        s.f_mat[l, k] = f
    s.f_obj = -s.f_mat.sum(0) + [[0, -0.5, 0], [0, 0.5, 0]]
    s.f_obj[0] += [0, 0.5, 0]
    s.f_obj[1] -= [0, 0.5, 0]
    assert s._gripped_now("right") == "acid_cap" and s._gripped_now("left") == "acid"


def test_a_thing_without_a_cap_is_as_before():
    s = _session(["flask"], {(1, "flask"): (0, 5.0, 0), (2, "flask"): (0, -5.0, 0)}, {"flask": (0, 0, 0.2)})
    assert s._holding_now("left") == "flask"
    s = _session(["flask"], {(1, "flask"): (0, 5.0, 0), (2, "flask"): (0, -5.0, 0)}, {"flask": (0, 0, 2 * S.HOLD_SUPPORT_N)})
    assert s._holding_now("left") is None and s._gripped_now("left") == "flask"


# ---------------------------------------------------------------- the thin pinch
def _hand(shape, side="left", yaw=0.0, pitch=0.0):
    s = object.__new__(SM.Session)
    s.shape, s.M = {side: shape}, {side: np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])}
    R = SM.hand_rotation(yaw, pitch, 0.0) @ s.M[side]
    s.hand_pose = lambda sd, local=None: (np.array([0.5, 0.1, 1.0]) + R @ (np.array([S.GRASP_X_M, 0, 0]) if local is None else np.asarray(local, float)), R)
    return s


def test_tip_reports_the_point_where_it_takes_a_thing():
    assert set(S.GRIP_AT) <= set(S.SHAPES) and "tip" in S.GRIP_AT
    x, y, z = S.GRIP_AT["tip"]
    assert (_hand("tip").grip_centre("left") - [0.5, 0.1, 1.0]) == pytest.approx([x, y, z])
    assert (_hand("tip", "right").grip_centre("right") - [0.5, 0.1, 1.0]) == pytest.approx([x, -y, z])          # the right hand is the mirror image
    a = math.radians(15.0)                                       # pitched 15 deg down: the numbers of the picks in the lab (65 ahead, 27 beside, 101.5 below the palm)
    p = _hand("tip", pitch=15.0).grip_centre("left") - [0.5, 0.1, 1.0]
    assert p == pytest.approx([x * math.cos(a) + z * math.sin(a), y, -x * math.sin(a) + z * math.cos(a)])
    assert p * 1e3 == pytest.approx([65.0, -27.0, -101.5], abs=0.3)


def test_tip_opens_wide_enough_for_the_vials_and_shuts_on_them():
    tab = S.SHAPES["tip"]["aperture"]
    assert tab[0][1] > 0.024 + 0.02                              # the 20 ml vial (22.8 mm) with 10 mm free on both sides
    assert tab[-1][1] < 0.0109                                   # the 2 ml vial's glass
    assert S.OPPOSING["tip"] == ("index",)                       # the middle finger is folded away: no part in the opening or the grip point


def test_tip_squeezes_lightly():
    """A 2 ml vial between two round pads is pushed out sideways the harder they press: at 5 N a finger it stayed, at 13 N not always (slots 17 + 18)."""
    n = lambda shape: S.GRIP_LEAD_OF.get(shape, S.GRIP_LEAD_RAD) * S.FINGER_STIFFNESS
    assert set(S.GRIP_LEAD_OF) == {"tip", "nip"} and n("tip") < 0.4 * n("pinch") and n("nip") < 0.6 * n("pinch")
    assert "S.GRIP_LEAD_OF.get(shape, S.GRIP_LEAD_RAD)" in Path(SM.__file__).read_text()


def test_the_finger_skin_is_a_setting_that_is_off():
    assert S.FINGER_SKIN_ENV not in os.environ or os.environ[S.FINGER_SKIN_ENV] in ("0", "1")
    src = Path(SM.__file__).read_text()
    assert 'os.environ.get(S.FINGER_SKIN_ENV, "0") == "1"' in src


# ---------------------------------------------------------------- the carried item over a new verb and on the way
def test_a_new_verb_keeps_the_session_and_the_squeeze(monkeypatch):
    from rua.host2.room import port as P

    made = []
    ad = types.SimpleNamespace(HANDS=("left", "right"), gripped=lambda ses, hand: "vial" if hand == "right" else None,
                               rewatch=lambda ses, objs: made.append(("rewatch", ses, sorted(objs))), make_session=lambda *a, **k: made.append(("session",)))
    sc = types.SimpleNamespace(STATE={"adapter": ad}, stations=lambda inner: {"bench": {"origin_xy": (1.0, 2.0)}}, objects=lambda inner, station_x=None: {"flask": ("asset", "/w/flask")})
    old = types.SimpleNamespace(objects={"vial": "/w/vial", "vial_cap": "/w/vial_cap"})
    port = types.SimpleNamespace(SC=sc, body=[old, None, "bench", None, "before"])
    inner = types.SimpleNamespace(env=types.SimpleNamespace(scene={"vial": "v", "vial_cap": "c"}))
    out = P.RoomPort._rewatch(port, inner)
    assert made == [("rewatch", old, ["flask", "vial", "vial_cap"])]             # the same session; what the hand holds stays watched, its cap too
    assert out["session"] == "kept" and out["held_kept"] == ["vial", "vial_cap"] and port.body[4] == "bench"


def test_the_radius_counts_a_carried_item_where_it_is_now():
    src = (REPO / "rua/host2/room/route.py").read_text()
    body = src[src.index("def measure_radius"):]
    end = body.find("\ndef ", 10)
    body = body if end < 0 else body[:end]
    assert "body_pose_w(" in body                                # the simulated pose: the prim's own pose in the stage is where the item stood at the start

# ---------------------------------------------------------------- the stand takes a tool back when the hand is off it, not before
class _Stand:
    """The build's rule in short (skills_tools._dock_hook): a tool near its place that nothing holds is the stand's again."""

    def __init__(self):
        self.tool_list, self.docked, self.grip, self.width, self.near = ["pip"], {"pip": True}, False, 0.017, True
        self.held = lambda t: self.grip

    def _dock_hook(self):
        for t in self.tool_list:
            self.docked[t] = not self.held(t) and (self.docked[t] or self.near)


def _stand(off_s, monkeypatch):
    from rua.host2 import session as HS

    monkeypatch.setattr(HS.TwoHandSession, "TOOL_OFF_S", off_s)
    s = object.__new__(HS.TwoHandSession)
    s.inner, s.proxy, s.bs, s.bridges = _Stand(), types.SimpleNamespace(n=0), None, {}
    s.ad = types.SimpleNamespace(hands=lambda bs: ["left", "right"], opening=lambda bs, h: s.inner.width if h == "left" else 0.1 * s.proxy.n,
                                 gripped=lambda bs, h: "pip" if h == "left" and s.inner.grip else None, holding=lambda bs, h: None)
    s._bridge_stand()
    return s


def _docked(s, looks, step=8):
    """(is it gripped, the fingers' opening in mm) at each look of the stand's rule, one per lab step (8 physics steps) -> has the stand the tool."""
    out = []
    for grip, mm in looks:
        s.proxy.n += step
        s.inner.grip, s.inner.width = grip, mm / 1000
        s.inner._dock_hook()
        out.append(s.inner.docked["pip"])
    return out


def test_a_grip_that_reads_empty_for_a_look_leaves_the_tool_in_the_closed_hand(monkeypatch):
    """Measured (slot 17, 16:39:00): 11 looks with a grip, one without during the lift, and the stand had the tool: 224 N on the arm."""
    s = _stand(0.2, monkeypatch)
    held = s.inner.held
    assert _docked(s, [(1, 17.4), (1, 17.5), (0, 17.5), (1, 17.3), (0, 17.9), (0, 17.6), (1, 17.4)]) == [False] * 7
    assert s.inner.held is held and held("pip") is s.inner.grip        # what the verbs and the judges read is as it was
    assert _docked(s, [(0, 17.4)] * 4) == [False, False, True, True]   # without a grip for 0.2 s: nobody holds it


def test_fingers_that_opened_or_closed_on_nothing_have_let_go_at_once(monkeypatch):
    s = _stand(0.2, monkeypatch)
    assert _docked(s, [(1, 17.4), (0, 24.0)]) == [False, True]
    assert _docked(s, [(1, 17.4), (0, 9.0)]) == [False, True]          # squeezed out of the fingers, still near its place
    s.inner.near = False
    assert _docked(s, [(1, 17.4), (0, 30.0), (0, 59.0)]) == [False] * 3        # let go away from its place: not the stand's
    s = _stand(0.2, monkeypatch)
    assert _docked(s, [(0, 60.0), (0, 60.0)]) == [True, True]          # never gripped


def test_the_stand_as_before_when_the_time_is_set_to_nothing(monkeypatch):
    s = _stand(0.0, monkeypatch)
    assert "_dock_hook" not in s.inner.__dict__
    assert _docked(s, [(1, 17.4), (0, 17.4), (1, 17.4)]) == [False, True, False]


# ---------------------------------------------------------------- a stand can be turned in the room
def test_a_thing_turned_about_its_middle_takes_its_places_along():
    from rua.host2.room import place as P
    from rua.host2.room import spots as SP

    t = SP.Thing("stand", P.T(np.eye(3), np.array([1.0, 2.0, 0.0])), [], [(np.array([0.9, 1.9]), np.array([1.1, 2.1]))], [[1.0, 1.92, 0.3]], [])
    a = {"facing_yaw": 0.0, "origin_xy": [1.0, 2.0]}
    q = t.turned(a, dict(a, facing_yaw=math.radians(-60)))
    assert np.allclose(q.seats[0], [1.0 - 0.08 * math.sin(math.radians(60)), 2.0 - 0.08 * math.cos(math.radians(60)), 0.3])
    assert np.allclose(np.asarray(q.base.t, float), [1.0, 2.0, 0.0])


def test_the_pipettes_of_the_ester_room_hang_clear_of_the_walls():
    """Measured walls: the hood's side at y 0.838, the gas chromatograph's side at y 4.286 (x up to 0.717).  A pipette hangs 80 mm from its stand's
    middle; the 10 mL one stood 7 mm inside the hood's wall, 34 mm from the chromatograph's side."""
    inv = json.loads((REPO / "rua/host2/room/inventories/l6_lab1_gc_monitored_ester.tools.json").read_text())
    at = {k: v for st in inv["arrange"].values() for k, v in st.get("at", {}).items()}
    assert at["tools fume_hood"][1] - 0.08 - 0.838 > 0.10
    assert 4.286 - (at["tools storage"][1] + 0.08) > 0.06


# ---------------------------------------------------------------- the rows of rua/rl_lab/doable
def _hand_verbs(classes=("pick", "place", "pour")):
    d = json.loads(VERBS.read_text())
    return [v for c in d["commands"] for v in c.get("verbs") or [] if v["verb_class"] in classes]


def test_every_pick_place_and_pour_of_the_task_has_a_row_with_evidence():
    rows = {k: v for k, v in json.loads(ROWS.read_text()).items() if k.split("|")[0] in ("pick", "place", "pour")}
    assert rows
    for k, r in rows.items():
        assert r["state"] in ("shown", "not_shown", "impossible") and r["note"], k
        if r["state"] == "shown":
            assert r["evidence"] and r["calls"] > 0 and r["sim_s"] > 0 and r["wall_s"] > 0, k
    missing = [v["instruction"] for v in _hand_verbs() if not any(DO.match(k, v) for k in rows)]
    assert not missing, missing[:5]


def test_every_pipetting_of_the_task_has_a_row():
    rows = {k: v for k, v in json.loads(ROWS.read_text()).items() if k.split("|")[0] == "pipette"}
    got = [next((r["state"] for k, r in rows.items() if DO.match(k, v)), None) for v in _hand_verbs(("pipette",))]
    assert len(got) == 19 and None not in got and "impossible" not in got
    assert got.count("shown") == 15                               # the four out of the Mya 4 are open (k 185, 218, 251, 284)
