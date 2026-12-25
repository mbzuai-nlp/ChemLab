"""a body is never left standing in something (HOST2_SET_INTO): the helper's set-down asks where doors stand, a placed walk that ends pressed into something is put back and refused."""
import math

import numpy as np
import pytest

from rua.bodies._twohand.worldcontact import WorldContact
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2.room import setdown as SD
from rua.tests.test_setdown_1222 import FP, FRONT, LINE, Body, leaf_room

BACKS = (0.0, 0.05, 0.10, 0.15, 0.20)


def backs(room, floor=lambda dv: True, shapes=None, tries=BACKS):
    b = Body()
    return SD.free_backs(room, FP, 0.0, lambda dv: b.frame_from_front(*LINE["origin_xy"], 0.0, b.v_default + dv, 0.0, LINE["direction_xy"]), tries, floor, shapes)


def test_a_shut_door_leaves_the_distances_as_they_are():
    """Its bar stands out over the station's line at hand height: the outline alone says no there, the body's own shapes (a low chassis under it) say yes."""
    assert backs(leaf_room(0.0), shapes=lambda dv: True) == (BACKS, [])
    assert backs(leaf_room(0.0))[1] == ["/World/cab/handle"]


def test_an_open_leaf_drops_the_places_it_stands_in():
    good, met = backs(leaf_room(45.0))
    assert good and min(good) > 0.0 and "/World/cab/door" in met
    b = Body()
    for dv in good:
        xy = b.frame_from_front(*LINE["origin_xy"], 0.0, b.v_default + dv, 0.0, LINE["direction_xy"])
        assert not SD.meets(leaf_room(45.0), xy, 0.0, FP)


def test_no_floor_behind_means_no_place():
    good, met = backs(leaf_room(45.0), floor=lambda dv: False, tries=(0.0,))
    assert good == () and met


def test_a_place_the_bodys_own_shapes_fit_in_stays():
    good, met = backs(leaf_room(45.0), shapes=lambda dv: dv == 0.0)
    assert good[0] == 0.0


def test_without_a_picture_of_the_room_all_is_as_before():
    assert SD.free_backs(None, FP, 0.0, None, BACKS, None) == (BACKS, [])


class Robot:
    def __init__(self):
        self.data = type("D", (), {})()
        self.data.root_link_pose_w = np.array([[0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0]])
        self.poses = []

    def write_root_pose_to_sim_index(self, root_pose):
        self.poses.append([float(v) for v in root_pose[0]])
        self.data.root_link_pose_w = np.asarray(root_pose, float)

    def write_root_velocity_to_sim_index(self, root_velocity):
        pass


def body(push, after=0, held=None):
    """A session that is pressed with push N on its chassis wherever x > 0.5, from the settling step `after` on."""
    torch = pytest.importorskip("torch")
    s = object.__new__(SM.Session)
    s._torch, s.robot, s.n, s.carried_along = torch, Robot(), 0, []
    s._hold, s._cmd, s.f_body = [0.0, 0.0, 0.0], [0.0, 0.0], np.zeros((1, 3))
    s.gripped = lambda side: held if side == "left" else None
    s.on_place = lambda a, b, h: s.carried_along.append((a[0], b[0]))
    at = lambda: s.robot.data.root_link_pose_w[0][0]  # noqa: E731

    def step(k=1):
        s.n += k
        s.root_p = np.asarray(s.robot.data.root_link_pose_w[0][:3], float)
        s.f_body = np.array([[push if at() > 0.5 and s.n > after else 0.0, 0.0, 0.0]])
    s._step = step
    s._world_pairs = lambda grip=(): [{"link": "AGV_link", "other": "/W/cab/door", "force": s.f_body[0].copy(), "force_n": float(s.f_body[0][0]), "at": None}] if s.f_body[0][0] else []
    s._name = lambda p: p.rsplit("/", 1)[-1]
    s._outcome = lambda c, st, n, **k: dict(control=c, status=st, steps=n, **k)
    s._wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    s.yaw, s.dt = 0.0, S.DT
    return s


def test_switch_off_is_as_before(monkeypatch):
    monkeypatch.delenv("HOST2_SET_INTO", raising=False)
    s = body(5000.0)
    o = s._place([1.0, 0.0], 0.0)
    assert o["status"] == "reached" and s.n == S.RELOCATE_SETTLE_STEPS and len(s.robot.poses) == 1


@pytest.mark.parametrize("push, steps", [(5000.0, 1), (60.0, S.RELOCATE_SETTLE_STEPS)])
def test_pressed_it_goes_back_and_says_into_what(monkeypatch, push, steps):
    monkeypatch.setenv("HOST2_SET_INTO", "1")
    s = body(push, held="bottle")
    o = s._place([1.0, 0.0], 0.0)
    assert o["status"] == "refused" and o["reason"] == "SET_INTO" and o["message"].startswith("refused, set into door: ")
    assert s.robot.poses[-1][:2] == [0.0, 0.0] and s._hold == [0.0, 0.0, 0.0]
    assert s.carried_along == [(0.0, 1.0), (1.0, 0.0)]                       # what is held goes there and back
    assert o["steps"] == steps + S.RELOCATE_SETTLE_STEPS and o["set_into"]["force_n"] == push


@pytest.mark.parametrize("push", [0.0, 10.0])
def test_a_light_touch_is_no_reason(monkeypatch, push):
    monkeypatch.setenv("HOST2_SET_INTO", "1")
    s = body(push)
    o = s._place([1.0, 0.0], 0.0)
    assert o["status"] == "reached" and o["placed"] and s.n == S.RELOCATE_SETTLE_STEPS and len(s.robot.poses) == 1


def test_the_level_is_the_one_that_stops_a_driven_motion():
    assert WorldContact.by_link([{"link": "a", "force": np.array([S.CONTACT_STOP_N, 0, 0])}])["a"][0] == 14.0 and S.BASE_PUSH["push_n"] == 188.0
