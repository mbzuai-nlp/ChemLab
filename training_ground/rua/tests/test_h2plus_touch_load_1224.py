"""HOST2_H2PLUS_TOUCH_LOAD: the load of the standing H2 Plus added up from its contacts."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_h2plus import session as H2, spec as S, touch_load as TL

NS, ROBOT = types.SimpleNamespace, "/W/Robot"


def pt(f, at):
    return NS(impulse=tuple(np.asarray(f, float) * 0.01), position=tuple(at))


def head(a, b, d=(0, 0), k=(0, 0)):
    return NS(actor0=a, actor1=b, contact_data_offset=d[0], num_contact_data=d[1], friction_anchors_offset=k[0], num_friction_anchors_data=k[1])


def read(heads, data, anchors):
    return TL.rows(heads, data, anchors, lambda a: a, lambda p: p.startswith(ROBOT + "/"), {"left_ankle_pitch_link"}, 0.01)


def test_straight_and_friction_each_once_and_with_the_right_sign():
    f, at = ROBOT + "/right_index_DP", (0.6, -0.2, 1.1)
    data, anchors = [pt((-10, 0, 0), at), pt((0, 7, 0), at)], [pt((0, 0, 3), at), pt((0, 0, 4), at)]
    # two headers of the same two actors (measured: every finger on a vial), one with the robot second
    r = read([head(f, "/W/door", (0, 1), (0, 1)), head(f, "/W/door", (0, 0), (1, 1)), head("/W/door", f, (1, 1))], data, anchors)
    F, M = TL.total(r, np.zeros(3), np.eye(3), np.asarray)
    assert F == pytest.approx([-10, -7, 7]) and M == pytest.approx(np.cross(at, [-10, -7, 7]))


def test_feet_itself_and_the_rest_of_the_room_are_out():
    a = [pt((0, 0, 500), (0, 0, 0))]
    assert read([head(ROBOT + "/left_ankle_pitch_link", "/W/floor", (0, 1)), head(ROBOT + "/a", ROBOT + "/b", (0, 1)), head("/W/cup", "/W/bench", (0, 1))], a, []) == []


def test_a_list_shorter_than_its_header_says_is_no_fault():
    assert len(read([head(ROBOT + "/a", "/W/door", (0, 1), (6, 2))], [pt((1, 0, 0), (0, 0, 0))], [])) == 1


def session(monkeypatch, last):
    s = H2.Session.__new__(H2.Session)
    s.bodies = ["pelvis", "left_ankle_pitch_link"]
    s.bidx, s.mass = {n: i for i, n in enumerate(s.bodies)}, np.array([70.0, 7.24])
    s.watch, s.net, s.bnet, s._foot_ids = ["right_hand_C_MC"], np.array([[50.0, 0, 0]]), np.zeros((2, 3)), [1]
    s.base, s.pose, s.com_w = (0.0, 0.0, 0.0), np.array([[0, 0, 1.04, 0, 0, 0, 1], [0, .1, .05, 0, 0, 0, 1.0]]), np.array([[0.0, 0, 1.0], [0, .1, 0]])
    s._rg = H2.RG.edges(S.STAND["rim"])
    s.wc = NS(pairs=lambda: [])
    s.robot = NS(root_view=NS(get_link_incoming_joint_force=lambda: np.array([[-88.0, 54, 596, 0, 0, 0], [0] * 6])))       # the false number, with nothing touched
    s._touch_reader = NS(last=last, error=None)
    return s


def test_the_session_reads_it_only_when_it_is_on(monkeypatch):
    at = np.array([0.55, -0.2, 1.1])
    s = session(monkeypatch, [(np.array([60.0, 0, 0]), at)])
    monkeypatch.delenv(TL.ENV, raising=False)
    old = s._gives_load()
    assert old["n"] > 180                                    # as measured: far more than the hand has
    monkeypatch.setenv(TL.ENV, "1")
    q = s._gives_load()
    assert q["n"] == pytest.approx(60.0) and q["why"] == "tips"
    assert q["share"] == pytest.approx(60 * 1.1 / (9.81 * 77.24 * (S.FOOT_X_M[1] - 0.0)), rel=1e-3)
    s._touch_reader.last = []
    assert s._gives_load()["share"] < 1e-9
