"""12-23: the helper's own set-down (HOST2_SET_INTO) does not step back from what the robot has in its hands (HOST2_OWN_CAP, as the walk does since carry_pose): a capped tube brought to its place
put the robot 0.10 to 0.15 m too far back, 6 of 6 times."""
import types

import numpy as np
import pytest

from rua.host2.labtask import assist as AS
from rua.host2.room import setdown as SD

ROOT = "/World/envs/env_0/RigidObjects_Labware_"
CAP, OTHER = ROOT + "tube_1_cap", ROOT + "tube_10_cap"           # another tube's cap, its name begins alike


class Room:
    """Two caps as 2 cm cubes, both 0.1 m ahead of the middle of the body at its place: the own one, another tube's far off (or beside it)."""
    joints, bodies, body, _jointed = [], [CAP, OTHER], np.array([0, 1]), {0, 1}

    def __init__(self, other=(0.0, 5.0, 1.0)):
        self.at = np.array([[0.1, 0.1, 1.0], other], float)

    def poses(self):
        return np.stack([np.eye(3)] * 2), self.at

    def near(self, R_, t, lo, hi):
        return [k for k in (0, 1) if all(lo[i] <= t[k][i] <= hi[i] for i in range(3))]

    def name(self, k):
        return self.bodies[k]

    def points(self, k):
        return np.array([[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01) for z in (-0.01, 0.01)])


def _backs(room, skip=()):
    return SD.free_backs(room, (-0.2, 0.2, -0.2, 0.2), 0.0, lambda dv: (-dv, 0.0), (0.0, 0.05, 0.10, 0.15, 0.20), lambda dv: True, None, skip)


def test_the_own_cap_is_not_in_the_way_another_is():
    assert _backs(Room())[0][0] > 0.0 and _backs(Room())[1] == [CAP]                    # as it was: 0.15 m back from the cap in the robot's own hand
    assert _backs(Room(), (CAP,)) == ((0.0, 0.05, 0.10, 0.15, 0.20), [])
    good, met = _backs(Room(other=(0.1, -0.1, 1.0)), (CAP,))
    assert good[0] > 0.0 and met == [OTHER]


@pytest.mark.parametrize("on,want", [(None, ()), ("0", ()), ("1", (ROOT + "tube_1", CAP, ROOT + "tube_1_insert"))])
def test_what_counts_as_the_robots_own(monkeypatch, on, want):
    monkeypatch.delenv("HOST2_OWN_CAP", raising=False)
    if on is not None:
        monkeypatch.setenv("HOST2_OWN_CAP", on)
    names = ("tube_1", "tube_1_cap", "tube_1_insert", "tube_10", "tube_10_cap")

    class Scene:
        rigid_objects = {n: None for n in names}

        def __getitem__(self, n):
            return types.SimpleNamespace(cfg=types.SimpleNamespace(prim_path="/World/envs/env_.*/RigidObjects_Labware_" + n))
    port = types.SimpleNamespace(_inner=lambda: types.SimpleNamespace(env=types.SimpleNamespace(scene=Scene())))
    monkeypatch.setattr(AS, "hands_hold", lambda _p: ["tube_1"])
    monkeypatch.setattr(AS, "_riding", lambda _i, held: {"tube_1_cap", "tube_1_insert"})
    assert AS._in_hand_paths(port) == want
