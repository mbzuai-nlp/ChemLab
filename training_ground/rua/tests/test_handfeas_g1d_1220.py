"""12-20 handfeas: the G1-D contact rule counts a held container's screw cap (its own rigid body '<object>_cap', kept on the
container by the lab's thread rule) as part of what the hand holds, not as the world.  Found in the room: carrying a capped
bottle_100ml_1 in a side grasp, every move was stopped by 'the left arm met ...bottle_100ml_1_cap' (the index finger on the cap)."""
import numpy as np

from rua.bodies.unitree_g1d_dex3 import session as SM


def test_rides_on_names_the_held_objects_cap_only():
    assert SM.rides_on("/World/envs/env_0/post_place_bottle_100ml_1_cap", "bottle_100ml_1")
    assert SM.rides_on("/World/envs/env_0/bottle_100ml_1_cap/collisions", "bottle_100ml_1")
    assert not SM.rides_on("/World/envs/env_0/bottle_100ml_10_cap", "bottle_100ml_1")
    assert not SM.rides_on("/World/envs/env_0/hs_vial_20ml_1_cap", "bottle_100ml_1")
    assert not SM.rides_on("/World/envs/env_0/bottle_100ml_1", "bottle_100ml_1")
    assert not SM.rides_on("/World/envs/env_0/post_place_pan_mt_xpr204e", "bottle_100ml_1")


class _WC:
    def __init__(self, pairs):
        self._p = pairs

    def pairs(self):
        return self._p


def _fake(pairs):
    s = object.__new__(SM.Session)
    s.sense_links = {"left": ["left_hand_index_1_link", "left_hand_palm_link"], "right": ["right_hand_palm_link"]}
    s.si = {"left_hand_index_1_link": 0, "left_hand_palm_link": 1, "right_hand_palm_link": 2}
    s.obj_names = ["bottle_100ml_1"]
    f_net = np.array([[0.0, 0.0, 30.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])       # index: 30 N from the cap; palm: 2 N grip
    f_mat = np.zeros((3, 1, 3))
    f_mat[1, 0] = [0.0, 2.0, 0.0]
    f_obj = np.array([[0.0, -2.0, 0.0]])
    s.f_net, s.f_mat, s.f_obj = f_net, f_mat, f_obj
    s.f_raw = (f_net, f_mat, f_obj)
    s.RA = np.eye(3)
    s.wc = _WC(pairs)
    s.objects = {"bottle_100ml_1": "/World/envs/env_0/bottle_100ml_1"}
    s.base_mode = "carried"
    return s


def test_cap_contact_is_not_outside_force_on_the_arm():
    cap = {"link": "left_hand_index_1_link", "other": "/World/envs/env_0/post_place_bottle_100ml_1_cap", "force": np.array([0.0, 0.0, 30.0]),
           "force_n": 30.0, "at": None}
    s = _fake([cap])
    assert np.linalg.norm(s.ext_force("left", "bottle_100ml_1", raw=True)) < 1e-9
    # holding nothing: the same touch is the world's
    assert np.linalg.norm(s.ext_force("left", None, raw=True)) > 29.0
    # the cap of another container stays the world's
    s2 = _fake([dict(cap, other="/World/envs/env_0/hs_vial_20ml_1_cap")])
    s2.f_net = s.f_net
    assert np.linalg.norm(s2.ext_force("left", "bottle_100ml_1", raw=True)) > 29.0


def test_body_links_ignore_the_held_cap():
    cap = {"link": "torso_link", "other": "/World/envs/env_0/bottle_100ml_1_cap", "force": np.array([0.0, 0.0, 30.0]), "force_n": 30.0, "at": None}
    wall = {"link": "torso_link", "other": "/World/envs/env_0/bench", "force": np.array([0.0, 0.0, 5.0]), "force_n": 5.0, "at": None}
    s = _fake([cap, wall])
    assert [e["other"] for e in s._world_pairs(["bottle_100ml_1"])] == ["/World/envs/env_0/bench"]
    assert len(s._world_pairs([])) == 2


def _pads(curl, side="right"):
    from rua.bodies.unitree_g1d_dex3 import kin as K, spec as S
    m = K.Model() if hasattr(K, "Model") else [getattr(K, n) for n in dir(K) if isinstance(getattr(K, n), type) and hasattr(getattr(K, n), "fk")][0]()
    names = [f"{side}_hand_{j}_joint" for j in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
    T, _ = m.fk({n: c * s for n, c, s in zip(names, curl, S.CURL_SIGN[side])})
    R0, p0 = T[f"{side}_hand_palm_link"]
    out = {}
    for f, (ln, pt) in S.PAD_POINTS.items():
        pt = np.array(pt, float)
        if side == "right":
            pt[1] = -pt[1]
        R, p = T[f"{side}_hand_{ln}_link"]
        out[f] = R0.T @ (R @ pt + p - p0)
    return out


def test_manual_finger_spread_and_thumb_swing_match_the_model():
    """The manual's pinch sentence: index / middle FINGER_Z_M either side of the centre line, the closed pinch's thumb on the
    line, and thumb_0 = THUMB0_TO_INDEX_RAD puts the thumb pad on the index's line (robot model, both hands)."""
    from rua.bodies.unitree_g1d_dex3 import manual as M, spec as S
    text = M.parts()[2]
    assert f"{S.FINGER_Z_M * 1000:.1f} mm either side" in text and f"thumb_0 {S.THUMB0_TO_INDEX_RAD:.1f} rad" in text
    for side in ("left", "right"):
        closed = list(S.SHAPES["pinch"]["closed"])
        p = _pads(closed, side)
        assert abs(abs(p["index"][2]) - S.FINGER_Z_M) < 1e-3 and abs(abs(p["middle"][2]) - S.FINGER_Z_M) < 1e-3
        assert abs(p["thumb"][2]) < 1e-3
        closed[0] = S.THUMB0_TO_INDEX_RAD
        q = _pads(closed, side)
        assert abs(q["thumb"][2] - q["index"][2]) < 0.003 and abs(q["thumb"][2] - q["middle"][2]) > 0.05
