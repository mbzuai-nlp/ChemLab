"""HOST2_WALK_PLACE (a training walk is not driven; rua/host2/room/route.py, carry.py), offline: the rigid motion of
what the hands hold, the closure over caps and slot occupants, and the walk's order (placed at the approach point, then the body's
own move in) with its fall-backs to the driven walk."""
from __future__ import annotations

import math
import types

import numpy as np
import pytest
import torch

from rua.host2.room import carry as CY
from rua.host2.room import nav as N
from rua.host2.room import route as RT
from rua.tests.test_host2_room_1220 import FP, FollowBody, OutcomeSes, _fake_act, occ, room  # noqa: F401 - fixtures


class Obj:
    def __init__(self, pose):
        self.data = types.SimpleNamespace(root_link_pose_w=torch.tensor([pose], dtype=torch.float32))
        self.writes = []

    def write_root_link_pose_to_sim_index(self, root_pose, env_ids):
        self.data.root_link_pose_w = root_pose.clone()
        self.writes.append("pose")

    def write_root_link_velocity_to_sim_index(self, root_velocity, env_ids):
        assert not root_velocity.any()
        self.writes.append("vel")


def _yaw_q(yaw):
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def _T(pose):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = CY.q2R(pose[3:7]), pose[:3]
    return M


def test_quaternion_round_trip():
    rng = np.random.default_rng(3)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q2 = CY.R2q(CY.q2R(q))
        assert min(np.linalg.norm(q2 - q), np.linalg.norm(q2 + q)) < 1e-9


def test_move_keeps_every_pose_relative_to_the_body():
    root0 = [1.0, 2.0, 0.5, *_yaw_q(math.radians(30))]
    root1 = [4.0, -1.0, 0.5, *_yaw_q(math.radians(120))]
    q = np.array([0.1, -0.2, 0.3, 0.9])
    q /= np.linalg.norm(q)
    objs = {"bottle": Obj([1.3, 2.2, 1.1, *q]), "cap": Obj([1.3, 2.2, 1.25, *_yaw_q(0.4)])}
    before = {n: np.linalg.inv(_T(root0)) @ _T(o.data.root_link_pose_w[0].numpy().astype(float)) for n, o in objs.items()}
    assert CY.move(objs, root0, root1) == ["bottle", "cap"]
    for n, o in objs.items():
        after = np.linalg.inv(_T(root1)) @ _T(o.data.root_link_pose_w[0].numpy().astype(float))
        assert np.allclose(after, before[n], atol=2e-6) and o.writes == ["pose", "vel"]


def _env(objs):
    return types.SimpleNamespace(scene=types.SimpleNamespace(rigid_objects=objs))


def _sems(monkeypatch, caps, slots):
    from rua.host2 import scene as SC

    monkeypatch.setattr(SC, "semantics_of", lambda env, name: {"ScrewCap": caps, "SlotAttach": slots}[name])


def test_movers_take_caps_that_are_on_and_slot_occupants(monkeypatch):
    names = ("bottle", "bottle_cap", "other", "other_cap", "rack", "tube1", "tube1_cap", "tube2", "open_bottle", "open_cap")
    o = {n: Obj([0, 0, 0, 0, 0, 0, 1]) for n in names}
    cap = lambda parent, c, on: types.SimpleNamespace(parent_asset=o[parent], _cap=o[c], on=torch.tensor([on]))  # noqa: E731
    caps = [cap("bottle", "bottle_cap", True), cap("other", "other_cap", True), cap("tube1", "tube1_cap", True),
            cap("open_bottle", "open_cap", False)]
    slots = [types.SimpleNamespace(parent_asset=o["rack"], _objects=[o["tube1"], o["tube2"]], attached=torch.tensor([[0, -1]]))]
    _sems(monkeypatch, caps, slots)
    assert sorted(CY.movers(_env(o), ["bottle"])) == ["bottle", "bottle_cap"]
    assert sorted(CY.movers(_env(o), ["rack"])) == ["rack", "tube1", "tube1_cap"]            # tube2 is not in a slot of the rack
    assert sorted(CY.movers(_env(o), ["open_bottle"])) == ["open_bottle"]                    # its cap is off
    assert CY.movers(_env(o), []) == {}
    assert CY.movers(_env(o), ["not_a_rigid_object"]) is None


class PlaceBody(FollowBody):
    HANDS = ("h1", "h2")

    def __init__(self, held=None):
        super().__init__()
        self.held, self.placed, self.moved = held or {}, [], None

    def gripped(self, ses, hand):
        return self.held.get(hand)

    def place_base(self, ses, a, act, carry):
        self.placed.append(a["station"])
        r = act(ses, a)
        r["outcome"]["placed"] = True
        self.moved = carry([0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1], None)
        return r


def _setup(room, occ, ad):
    tab = {k: v for k, v in N.stations_for_body(room, occ, ad, 0.32, footprint=FP).items() if v is not None}
    ses = OutcomeSes(tab["flammables_cabinet"]["approach_xy"])
    ses.stations = dict(tab)
    return tab, ses


def _walk(ad, ses, tab, occ, env):
    return RT.walk(ad, ses, {"control": "base", "station": "pads_fume_hood", "u_m": 0.2, "v_m": 0.1}, occ=occ, radius=0.32, table=tab,
                   to_room=lambda xy: xy, act=_fake_act(), footprint=FP, env=env)


def test_placed_walk_is_one_placement_then_the_station_move(room, occ, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HOST2_WALK_PLACE", "1")
    o = {"bottle": Obj([0, 0, 1, 0, 0, 0, 1]), "bottle_cap": Obj([0, 0, 1.1, 0, 0, 0, 1])}
    _sems(monkeypatch, [types.SimpleNamespace(parent_asset=o["bottle"], _cap=o["bottle_cap"], on=torch.tensor([True]))], [])
    ad = PlaceBody(held={"h1": "bottle"})
    tab, ses = _setup(room, occ, ad)
    n0 = len(ses.stations)
    r = _walk(ad, ses, tab, occ, _env(o))
    out = r["outcome"]
    assert ad.followed == [] and ad.placed == [RT.VIA + "place"] and ses.calls == [RT.VIA + "place", "pads_fume_hood"]
    assert out["status"] == "reached" and ses.station == "pads_fume_hood" and len(ses.stations) == n0
    rt = out["route"]
    assert rt["placed"] is True and rt["moved_with"] == ["bottle", "bottle_cap"] and rt["path_m"] > 5.0
    assert [leg.get("mode") for leg in rt["legs"]] == ["place", None]
    assert ad.moved == ["bottle", "bottle_cap"] and float(o["bottle"].data.root_link_pose_w[0, 0]) == pytest.approx(1.0)
    want, _v = N.approach_at(occ, ad, tab["pads_fume_hood"], 0.2, 0.32, FP)                 # placed at the asked u's approach point
    ln, v = RT.via_line(ad, want, tab["pads_fume_hood"]["facing_yaw"])
    assert np.allclose(ad.frame_from_front(*ln["origin_xy"], 0.0, v, ln["facing_yaw"], ln["direction_xy"]), want)


def test_the_walk_is_driven_when_the_setting_is_off_or_cannot_apply(room, occ, monkeypatch):  # noqa: F811
    _sems(monkeypatch, [], [])
    ad = PlaceBody()
    tab, ses = _setup(room, occ, ad)
    monkeypatch.delenv("HOST2_WALK_PLACE", raising=False)
    _walk(ad, ses, tab, occ, _env({}))
    assert ad.placed == [] and len(ad.followed) == 1                                        # default: the driven walk
    monkeypatch.setenv("HOST2_WALK_PLACE", "1")
    ad = PlaceBody(held={"h2": "something the scene cannot move"})
    tab, ses = _setup(room, occ, ad)
    _walk(ad, ses, tab, occ, _env({}))
    assert ad.placed == [] and len(ad.followed) == 1
    ad = FollowBody()                                                                       # a body without place_base
    tab, ses = _setup(room, occ, ad)
    _walk(ad, ses, tab, occ, _env({}))
    assert len(ad.followed) == 1
    ad = PlaceBody()                                                                        # no env handed in
    tab, ses = _setup(room, occ, ad)
    _walk(ad, ses, tab, occ, None)
    assert ad.placed == [] and len(ad.followed) == 1


def test_a_refused_placement_ends_the_walk(room, occ, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HOST2_WALK_PLACE", "1")
    _sems(monkeypatch, [], [])

    class Refusing(PlaceBody):
        def place_base(self, ses, a, act, carry):
            return {"outcome": {"status": "refused", "reason": "ARMS_NOT_CLEAR", "steps": 0}}

    ad = Refusing()
    tab, ses = _setup(room, occ, ad)
    out = _walk(ad, ses, tab, occ, _env({}))["outcome"]
    assert out["status"] == "refused" and out["station"] is None and out["route"]["stopped_at_leg"] == 0 and ses.calls == []
    assert not any(k.startswith(RT.VIA) for k in ses.stations)
