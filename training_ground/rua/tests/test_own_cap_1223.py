"""HOST2_OWN_CAP: what the hands hold, with its cap, does not stand in the robot's own way when a walk is set down."""
import types

import numpy as np
import pytest

from rua.host2.room import route as R
from rua.host2.room import setdown as SD

TUBE = "/World/envs/env_0/RigidObjects_Labware_tube_1"
CAP = TUBE + "_cap"
OTHER = "/World/envs/env_0/RigidObjects_Labware_tube_10_cap"          # another tube's cap, its name begins alike


class Room:
    """Two loose caps as 2 cm cubes, one 0.1 m to the left of where the body stands, one further left."""
    joints = [("PhysicsFixedJointX", TUBE, CAP), ("PhysicsFixedJointX", OTHER, OTHER)]
    bodies = [CAP, OTHER]
    body = np.array([0, 1])
    _jointed = {0, 1}

    def __init__(self, other=(0.0, 5.0, 1.0)):
        self.at = np.array([[0.1, 0.1, 1.0], other], float)

    def poses(self):
        return np.stack([np.eye(3)] * 2), self.at

    def near(self, R_, t, lo, hi):
        return [k for k in (0, 1) if all(lo[i] <= t[k][i] <= hi[i] for i in range(3))]

    def name(self, k):
        return self.bodies[k]

    def points(self, k):
        return np.array([[x, y, z] for x in (-.01, .01) for y in (-.01, .01) for z in (-.01, .01)])


BOX = (-0.3, 0.3, -0.3, 0.3)
PLAN = {"tube_1": types.SimpleNamespace(cfg=types.SimpleNamespace(prim_path="/World/envs/env_.*/RigidObjects_Labware_tube_1")),
        "tube_1_cap": types.SimpleNamespace(cfg=types.SimpleNamespace(prim_path="/World/envs/env_.*/RigidObjects_Labware_tube_1_cap"))}


def test_the_switch(monkeypatch):
    monkeypatch.delenv("HOST2_OWN_CAP", raising=False)
    assert R.own_things(PLAN) == ()
    monkeypatch.setenv("HOST2_OWN_CAP", "1")
    assert R.own_things(PLAN) == (TUBE, CAP) and R.own_things({}) == ()


def test_the_cap_in_the_own_hand_is_no_obstacle():
    room = Room()
    assert SD.meets(room, (0, 0), 0.0, BOX) == [CAP]
    assert SD.meets(room, (0, 0), 0.0, BOX, (TUBE, CAP)) == []


def test_another_tubes_cap_still_is():
    """Only the very thing that comes along: a name that begins alike does not count as it."""
    room = Room(other=(0.0, -0.1, 1.0))
    assert SD.meets(room, (0, 0), 0.0, BOX, (TUBE, CAP)) == [OTHER]


@pytest.mark.parametrize("skip, v, met", [((), None, [CAP]), ((TUBE, CAP), 0.1, [])])
def test_the_place_is_the_asked_one_not_further_back(skip, v, met):
    occ = types.SimpleNamespace(clearance=lambda p: 1.0, box_free=lambda p, yaw, fp: True)
    ad = types.SimpleNamespace(frame_from_front=lambda ox, oy, u, v, yaw, d: (0.02 * v, 0.0))        # the way back leads nowhere: the cap comes along
    line = {"origin_xy": (0.0, 0.0), "facing_yaw": 0.0, "direction_xy": (0.0, 1.0), "env_minus_room": (0.0, 0.0)}
    p, v1, inside = SD.place_at(Room(), occ, ad, line, 0.0, BOX, 0.3, (0.0, 0.0), 0.1, 0.05, skip)
    assert v1 == v and inside == met
