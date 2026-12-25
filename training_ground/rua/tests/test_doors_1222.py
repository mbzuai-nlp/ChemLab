"""push_n (how hard a motion may press), the latch of a door that a button opens, and the doable rows of the door-like verbs."""
import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from rua.bodies._twohand import contract as TC
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2.labtask import doable as DO
from rua.skills.door import latch as L
from rua.skills.door import scene as DS

REPO = Path(__file__).resolve().parents[2]
VERBS = REPO / "rua/host2/checks/room/lab1_gc_ester_verbs_v2.json"
ROWS = REPO / "rua/rl_lab/doable/unitree_g1d_dex3.json"


# ---------------------------------------------------------------- push_n in the contract
MOTIONS = [{"control": "move", "hand": "left", "xyz": [0.4, 0.1, 1.0]},
           {"control": "move_both", "left": {"xyz": [0.4, 0.1, 1.0]}, "right": {"xyz": [0.4, -0.1, 1.0]}},
           {"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": 20}]


@pytest.mark.parametrize("a", MOTIONS, ids=lambda a: a["control"])
def test_push_n_is_a_field_of_the_three_motions(a):
    assert "push_n" not in TC.validate_action(dict(a), S.SPEC)                      # left out: nothing in the action, the 14 N rule as before
    assert TC.validate_action(dict(a, push_n=40), S.SPEC)["push_n"] == 40.0
    for bad in (S.PUSH_RANGE_N[0] - 0.1, S.PUSH_RANGE_N[1] + 1, "much", True):
        with pytest.raises(TC.ContractError):
            TC.validate_action(dict(a, push_n=bad), S.SPEC)


def test_a_body_without_a_push_range_refuses_the_field():
    import dataclasses

    other = dataclasses.replace(S.SPEC, push_range_n=())
    with pytest.raises(TC.ContractError):
        TC.validate_action(dict(MOTIONS[0], push_n=20), other)


# ---------------------------------------------------------------- push_n in the contact rule
def _session(readings, level=None):
    """A Session with only what _contact_check needs; readings: {side: [force per physics step]} (N, along x)."""
    s = object.__new__(SM.Session)
    s.push_level = {} if level is None else {"left": level}
    it = {k: iter(v) for k, v in readings.items()}
    s.ext_force = lambda side, held, raw=False: np.array([next(it[side]), 0.0, 0.0])
    s.contact_where = lambda side, held: "hand_index_1"
    s._arm_partner = lambda side, held: None
    s.touching = lambda side: []
    s._contact_hit = lambda c0, held: None
    return s


def _run(s, n):
    c0, f0 = {}, {"left": np.zeros(3), "right": np.zeros(3)}
    for k in range(n):
        r = s._contact_check(c0, f0, {"left": 0.0, "right": 0.0})
        if r is not None:
            return k + 1, r[1]
    return None


def test_without_push_n_one_step_over_the_level_stops_as_before():
    f = [0.0, 2.0, S.CONTACT_STOP_N + 1, 0.0]
    assert _run(_session({"left": f, "right": [0.0] * 4}), 4)[0] == 3


def test_with_push_n_the_mean_reading_counts_and_only_for_that_arm():
    one = [0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0]                       # the first touch of a moving hand: one step of 60 N (measured on a door bar)
    assert _run(_session({"left": one, "right": [0.0] * 8}, level=40.0), 8) is None
    k, hit = _run(_session({"left": [60.0] * 8, "right": [0.0] * 8}, level=40.0), 8)
    assert hit["contact_by"] == "left" and hit["contact_limit"] == 40.0 and k <= S.PUSH_MEAN_STEPS
    k, hit = _run(_session({"left": [0.0] * 8, "right": [0.0, 20.0] * 4}, level=40.0), 8)
    assert hit["contact_by"] == "right" and hit["contact_limit"] == S.CONTACT_STOP_N and k == 2


def test_push_range_is_above_the_doors_need_and_below_the_arms_strength():
    # cabinet and fridge hinges give at 6 .. 7 N m (measured), pulled at a bar 0.5 m from the hinge: 14 N; the sash at 10 .. 12 N
    assert S.PUSH_RANGE_N[1] >= 2 * 14.0
    assert S.PUSH_RANGE_N[0] < S.CONTACT_STOP_N < S.PUSH_RANGE_N[1]


# ---------------------------------------------------------------- the latch
class Art:
    """An articulation with a door and its button: the drive writes are kept, the joints are moved by the test."""
    joint_names = ["oven_door_joint", "oven_door_button_joint", "other_joint"]

    def __init__(self, door=0.0):
        self.data = types.SimpleNamespace(joint_pos=torch.tensor([[door, 0.0, 0.0]]), joint_stiffness=torch.zeros(1, 3),
                                          joint_pos_limits=torch.tensor([[[0.0, 1.92], [0.0, 0.002], [0.0, 1.0]]]))
        self.drive = None

    def write_joint_stiffness_to_sim_index(self, stiffness, joint_ids, env_ids):
        assert joint_ids == [0]
        self.k = float(stiffness[0, 0])

    def set_joint_position_target_index(self, target, joint_ids, env_ids):
        self.t = float(target[0, 0])

    def write_data_to_sim(self):
        self.drive = (self.k, self.t)

    def put(self, door=None, button=None):
        if door is not None:
            self.data.joint_pos[0, 0] = door
        if button is not None:
            self.data.joint_pos[0, 1] = button


ROW = L.DOORS["oven_door_joint"]


def test_latch_holds_the_shut_door_until_the_button_goes_down():
    a = Art()
    d = L.DoorLatch(a, "oven_door_joint", ROW)
    assert d.state == "latched" and a.drive == (L.LATCH_NM_PER_RAD, 0.0)
    a.put(button=0.0005)                                                  # a touch: a quarter of the travel
    d.sample()
    assert d.state == "latched"
    a.put(button=0.0012)
    d.sample()
    assert d.state == "spring" and a.drive == pytest.approx((ROW["spring_nm_per_rad"], ROW["ajar_rad"]))
    a.put(door=0.1, button=0.0)                                           # the finger has left: the spring goes on
    d.sample()
    assert d.state == "spring"
    a.put(door=0.195)
    d.sample()
    assert d.state == "free" and a.drive == (0.0, 0.0)
    a.put(door=1.9)
    d.sample()
    a.put(door=0.004)                                                     # pushed shut: held again
    d.sample()
    assert d.state == "latched" and d.record()["released"] == 1
    d.finish()
    assert a.drive == (0.0, 0.0)
    a.put(door=0.0, button=0.002)                                         # after the step the button is the instrument's own again
    d.sample()
    assert d.state == "over" and a.drive == (0.0, 0.0)


def test_latch_leaves_an_open_door_alone():
    a = Art(door=1.2)
    d = L.DoorLatch(a, "oven_door_joint", ROW)
    a.put(button=0.002)
    d.sample()
    assert d.state == "free" and a.drive is None


def test_latch_only_with_its_setting_and_only_on_such_a_door(monkeypatch):
    run = types.SimpleNamespace(_art=lambda iid: Art())
    g = {"joint": "oven_door_joint"}
    monkeypatch.delenv(L.SETTING, raising=False)
    assert L.install(run, "agilent_gc8890b", g) is None
    monkeypatch.setenv(L.SETTING, "1")
    assert L.install(run, "agilent_gc8890b", g).state == "latched"
    assert L.install(run, "fridge_4c", {"joint": "door_joint"}) is None


def test_door_step_begins_as_before_without_the_setting(monkeypatch):
    monkeypatch.delenv(L.SETTING, raising=False)
    runner = types.SimpleNamespace(joint_value=lambda iid, j: 0.25, _art=None)
    sess = types.SimpleNamespace(step={"gesture": {"joint": "oven_door_joint"}, "instrument": "gc"}, _mirror_release=lambda iid, g: ["row"],
                                 inner=types.SimpleNamespace(attach_gestures=lambda: types.SimpleNamespace(runner=runner)))
    ctx = {}
    DS.begin(sess, ctx, None, None, None, [])
    assert ctx == {"door_v0": 0.25, "door_seen": {}, "mirror_released": ["row"]} and not hasattr(sess, "door_latch")


def test_latch_facts_name_the_button_only_for_such_a_door(monkeypatch):
    from rua.host2.vision import names as N
    from rua.skills import _facts as F

    face = {"c": np.array([0.4, -0.1, 0.92]), "n": np.array([-1.0, 0.0, 0.0]), "hu": 0.012, "hv": 0.012, "travel": 0.002}
    monkeypatch.setattr(N, "key_faces", lambda sess, iid, only=None: {"oven_door_button": face})
    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(x), 3) for x in p])
    monkeypatch.setattr(F, "way", lambda sess, d: [round(float(x), 2) + 0.0 for x in d])
    val = {"v": 0.0}
    runner = types.SimpleNamespace(joint_value=lambda iid, j: val["v"])
    sess = types.SimpleNamespace(inner=types.SimpleNamespace(attach_gestures=lambda: types.SimpleNamespace(runner=runner)))
    monkeypatch.delenv(L.SETTING, raising=False)
    assert L.lines(sess, "agilent_gc8890b", "oven_door_joint") == []       # without the setting nothing links the two: nothing is said
    monkeypatch.setenv(L.SETTING, "1")
    assert L.lines(sess, "fridge_4c", "door_joint") == []
    t = " ".join(L.lines(sess, "agilent_gc8890b", "oven_door_joint"))
    assert "[0.4, -0.1, 0.92]" in t and "[1.0, 0.0, 0.0]" in t and "24 mm across" in t and "11 deg" in t
    val["v"] = 1.9
    assert "button" not in " ".join(L.lines(sess, "agilent_gc8890b", "oven_door_joint"))


# ---------------------------------------------------------------- the hook goes behind a door's bar
def test_hook_fits_the_gap_behind_the_bars():
    """The labs' door bars leave 27 mm (35 mm from the bar's axis to the leaf, bar 16 mm): the bent finger ends, 17.7 mm thick, must stand square."""
    from rua.bodies.unitree_g1d_dex3 import kin as K

    m, order = K.Kin(), ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
    for side in ("left", "right"):
        q = {f"{side}_hand_{j}_joint": c * g for j, c, g in zip(order, S.SHAPES["hook"]["open"], S.CURL_SIGN[side])}
        T, _ = m.fk(q, [f"{side}_hand_palm_link", f"{side}_hand_index_1_link", f"{side}_hand_middle_1_link"])
        R0, p0 = T[f"{side}_hand_palm_link"]
        for f in ("index", "middle"):
            link, tip = S.TIP_POINTS[f]
            R, p = T[f"{side}_hand_{link}_link"]
            root, end = R0.T @ (p - p0), R0.T @ (p + R @ np.array(tip) - p0)
            assert abs(end[0] - root[0]) + 0.0177 < 0.027                  # how deep the bent end is, along the hand
            assert np.linalg.norm(end - root) > 0.05 and 0.030 < root[0] - S.GRASP_X_M < 0.037


# ---------------------------------------------------------------- the doable rows
def _verbs():
    return [v for c in json.loads(VERBS.read_text())["commands"] for v in c.get("verbs") or [] if v["verb_class"] in ("door", "valve")]


def test_every_door_like_verb_of_the_task_has_a_row_with_evidence():
    rows = json.loads(ROWS.read_text())
    vs = _verbs()
    assert len(vs) == 43
    for v in vs:
        mine = [rows[k] for k in rows if DO.match(k, v)]
        assert mine, v["instruction"]
        assert not {"shown", "impossible"} <= {r["state"] for r in mine}, v["instruction"]        # shown once = never "impossible"
        for r in mine:
            assert r["state"] in ("shown", "not_shown", "impossible") and r["evidence"] and r["note"]
            if r["state"] == "shown":
                assert 0 < r["calls"] <= 60 and 0 < r["sim_s"] <= 900 and r["wall_s"] > 0
