"""a placed walk never sets the body down in an open door leaf (rua/host2/room/setdown.py)."""
import math

import numpy as np

from rua.bodies._twohand.roomshapes import RoomShapes
from rua.host2.room import setdown as SD

FP = (-0.2653, 0.2727, -0.2625, 0.2625)           # the G1-D's chassis outline, x ahead
FRONT = 1.0                                       # the station's front line: x = 1, the cabinet behind it


def leaf_room(deg, slide=None):
    """A cabinet (fixed, body 0) with a leaf 0.45 m wide hinged at its left front edge (body 1), its bar fixed to it (body 2); deg: how far it is open."""
    a = math.radians(deg)
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = 0.02, 0.225, 0.8                     # half sizes of a cube of size 2
    m[3, :3] = [0.0, -0.225, 0.9]
    bar = np.eye(4)
    bar[0, 0], bar[1, 1], bar[2, 2], bar[3, :3] = 0.01, 0.01, 0.1, [-0.05, -0.41, 1.0]
    box = np.eye(4)
    box[0, 0], box[1, 1], box[2, 2], box[3, :3] = 0.25, 0.5, 0.9, [FRONT + 0.27, 0.0, 0.9]
    cube = {"axis": 2, "r": 0.0, "h": 0.0, "a": 1.0}
    I3, z = np.eye(3), np.zeros(3)
    Q = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1.0]])          # opens toward -x
    t = np.array([FRONT, 0.45, 0.0])
    names = ("/World/cab/base", "/World/cab/door", "/World/cab/handle")
    r = RoomShapes.of_rows([(names[0] + "/c", 0, "Cube", cube, box), (names[1] + "/c", 1, "Cube", cube, m), (names[2] + "/c", 2, "Cube", cube, bar)], names, [(I3, z), (Q, t), (Q, t)],
                           [("PhysicsFixedJoint", "", names[0], 2, (I3, z), (I3, z), 0, 0), ("PhysicsRevoluteJoint", names[0], names[1], 2, (I3, t), (I3, z), 0, 1.57),
                            ("PhysicsFixedJoint", names[1], names[2], 2, (I3, z), (I3, z), 0, 0)])
    return r


class Occ:
    """The floor map: free in front of the line, the cabinet behind it."""

    def clearance(self, p):
        return FRONT - p[0]

    def box_free(self, p, yaw, fp, margin=0.0):
        return p[0] + fp[1] <= FRONT + 1e-9 and p[0] > -2.0


class Body:
    v_default = 0.06

    def frame_from_front(self, ox, oy, u, v, yaw, d):
        return ox + u * d[0] - (v + FP[1]) * math.cos(yaw), oy + u * d[1] - (v + FP[1]) * math.sin(yaw)


LINE = {"origin_xy": (FRONT, 0.0), "direction_xy": (0.0, -1.0), "facing_yaw": 0.0, "env_minus_room": (0.0, 0.0)}


def place(room, u=0.0, v0=0.21, ask=None):
    b = Body()
    return SD.place_at(room, Occ(), b, LINE, u, FP, 0.3, b.frame_from_front(FRONT, 0.0, u, v0, 0.0, (0.0, -1.0)), v0, ask)


def test_a_shut_door_changes_nothing():
    p, v, met = place(leaf_room(0.0))
    assert v == 0.21 and met == [] and abs(p[0] - (FRONT - 0.21 - FP[1])) < 1e-9


def test_an_open_leaf_sends_it_further_back():
    for deg, u in ((30, -0.1), (60, -0.1), (90, -0.3)):          # (at 90 deg it stands straight out at y = 0.45: only a robot there is in it)
        room = leaf_room(deg)
        xy = Body().frame_from_front(FRONT, 0.0, u, 0.21, 0.0, (0.0, -1.0))
        assert "/World/cab/door" in SD.meets(room, xy, 0.0, FP), deg
        p, v, met = place(room, u=u)
        assert v > 0.21 and "/World/cab/door" in met and SD.meets(room, p, 0.0, FP) == []
    p, v, _m = place(leaf_room(90.0), u=-0.3)
    assert 0.40 <= v <= 0.60                                       # the leaf reaches 0.45 m out


def test_beside_the_leaf_it_stays():
    assert place(leaf_room(90.0), u=0.30)[1:] == (0.21, [])        # the leaf stands at y = 0.45, the outline ends at -0.04


def test_asked_further_back_it_goes_there_at_once():
    p, v, met = place(leaf_room(0.0), ask=0.45)
    assert v == 0.45 and met == [] and abs(p[0] - (FRONT - 0.45 - FP[1])) < 1e-9
    assert place(leaf_room(0.0), ask=0.10)[1] == 0.21              # nearer: the map's point, then it drives in


def test_no_room_or_no_outline_is_as_before():
    assert place(None)[1:] == (0.21, [])


def test_only_what_a_joint_moves_counts():
    room = leaf_room(60.0)
    assert SD.moved_by_joints(room) == {1, 2}
    xy = (FRONT + 0.1, 0.0)                                       # in the middle of the cabinet: the map's affair
    assert all("base" not in n for n in SD.meets(room, xy, 0.0, FP))
