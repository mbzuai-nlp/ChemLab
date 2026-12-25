"""12-21 h2room (H2 Plus): the hand interface's grasp point is where the hand holds (the pads' centre from the live finger poses, as
the G1-D's body2 fix), and actuate's thumb stroke (a free thumb pushes while the other fingers hold), both on the H2 Plus pack."""
import types

import numpy as np

from rua.bodies.unitree_h2plus import session as SM
from rua.bodies.unitree_h2plus import spec as S
from rua.bodies.unitree_h2plus.model import kin as K


def _fake_hand(side, shape, opening, touch=None):
    """A Session with only what grip_centre needs: finger link poses from the URDF model at the shape's opening, palm frame = action frame."""
    M = K.Model()
    s = object.__new__(SM.Session)
    q = SM.Session.shape_goal(s, side, shape, SM.Session.s_of_opening(shape, opening) if shape in S.APERTURE_TABLE else 1.0)
    palm = S.PALM_LINK.format(side=side)
    T = M.fk(q, links=[palm] + [f"{side}_{f}_DP" for f in S.FINGERS])

    def rp(n):
        R, p = T[n]
        return np.asarray(R).reshape(-1, 3, 3)[0], np.asarray(p).reshape(-1, 3)[0]

    R0, p0 = rp(palm)
    s._body_b = lambda n: (R0.T @ rp(n)[0], R0.T @ (rp(n)[1] - p0))
    s.hand = {side: {"shape": shape, "value": None}}
    t = {f: False for f in S.FINGERS}
    t.update(touch or {})
    s._finger_contact = lambda sd: dict(t)
    return s


def test_grip_point_is_the_pads_centre_not_the_palm_point():
    side = "right"
    for shape, opening in (("pinch", 0.03), ("tripod", 0.03), ("power", 0.06)):
        s = _fake_hand(side, shape, opening)
        g = s.grip_centre(side)
        th = s._pad(side, "thumb")
        opp = np.mean([s._pad(side, f) for f in S.OPPOSING[shape]], axis=0)
        assert np.allclose(g, 0.5 * (th + opp))
        assert abs(float(np.linalg.norm(th - opp)) - opening) < 0.004            # the shape's opening table
        # the palm GRASP_POINT lies 35-42 mm from where the pads close: more than the cap rule's 19 / 25 mm window
        assert float(np.linalg.norm(g - np.array(S.GRASP_POINT[side]))) > 0.03
    # power with the index and ring touching: the thumb pad and the mean of those two pads
    s = _fake_hand(side, "power", 0.06, {"index": True, "ring": True})
    assert np.allclose(s.grip_centre(side), 0.5 * (s._pad(side, "thumb") + 0.5 * (s._pad(side, "index") + s._pad(side, "ring"))))
    # a shape whose thumb does not oppose the fingers: the palm grasp point
    s = _fake_hand(side, "point", 0.0)
    assert np.allclose(s.grip_centre(side), S.GRASP_POINT[side])


def test_adapter_grasp_w_and_pose_read_the_grip_point():
    from rua.host2 import bodies as B

    ad = B.H2Plus.__new__(B.H2Plus)
    ad.SM = SM
    ses = types.SimpleNamespace(base=[1.0, 2.0, 0.0], grip_centre=lambda h: np.array([0.1, 0.2, 0.3]),
                                _hand_meas=lambda h: (np.zeros(3), SM.R_REF.copy()))
    assert np.allclose(ad.grasp_w(ses, "left"), [1.1, 2.2, 0.3])
    p, R, ax = ad.grasp_pose_w(ses, "left")
    assert np.allclose(p, [1.1, 2.2, 0.3]) and np.allclose(R, np.eye(3)) and np.allclose(ax, [1.0, 0.0, 0.0])


def test_actuate_motion_h2_makes_the_thumb_stroke():
    from rua.host2 import bodies as B

    ad = B.H2Plus.__new__(B.H2Plus)
    ses = types.SimpleNamespace(thumb_stroke=lambda h, n: {"hand": h, "steps": n})
    assert ad.actuate_motion(ses, {"hand": "right"}, 100) == {"thumb_stroke": {"hand": "right", "steps": 100}}


def test_thumb_stroke_goes_and_comes_back_other_fingers_kept():
    side = "left"
    s = object.__new__(SM.Session)
    names = [f"{side}_{k}" for k in S.FINGER_LIMIT_RAD]
    s.idx = {n: i for i, n in enumerate(names)}
    q0 = SM.Session.shape_goal(s, side, "power", 0.4)
    s.q_cmd = np.array([q0[n] for n in names])
    t0 = s.q_cmd.copy()
    seen = []
    s._tick = lambda *a, **k: seen.append(s.q_cmd.copy())
    s._grp_force = lambda sd, grp, minus=None: np.array([0.0, 0.0, 1.5 if grp == "thumb" else 0.0])
    s.gripped = {side: "pipette"}
    s.finger_cmd = {side: False}
    r = s.thumb_stroke(side, 100)                 # 100 physics steps = 25 control steps
    assert r["gripped_before"] == "pipette" and r["thumb_peak_n"] == 1.5 and r["steps"] == 26 * S.SUBSTEPS
    D = np.array(seen) - t0
    js = [s.idx[f"{side}_{j}"] for j in S.THUMB_STROKE_JOINTS]
    for j in js:
        assert abs(float(np.max(D[:, j])) - S.THUMB_PRESS_RAD) < 0.005 and float(np.min(D[:, j])) >= -1e-9
    others = [k for k in range(len(names)) if k not in js]
    assert np.allclose(D[:, others], 0.0)         # every other finger joint keeps its target
    assert np.allclose(s.q_cmd, t0) and s.finger_cmd[side] is False


def test_manual_states_grip_point_and_thumb_stroke():
    from rua.bodies.unitree_h2plus import manual as MAN

    text = str(MAN.parts())
    for k in ("grip_xyz (where the hand", "thumb pushes on what it touches", "thumb_MCP_FE and thumb_IP"):
        assert k in text, k
    assert "always refused here" not in text and "which this body refuses" not in text


def test_a_pinned_link_may_turn_its_force_but_not_press_harder():
    g = SM.Session._grown
    stop = S.CONTACT_STOP_N
    f0 = np.array([300.0, 0.0, 0.0])                       # pinned when the motion began
    assert g(np.array([290.0, 60.0, 0.0]), f0) == 0.0 or g(np.array([290.0, 60.0, 0.0]), f0) < stop    # turned, size ~ same
    assert abs(g(np.array([330.0, 0.0, 0.0]), f0) - 30.0) < 1e-9                                       # pressed harder: the rise
    assert g(np.array([250.0, 0.0, 0.0]), f0) == 0.0                                                   # eased
    # a link free at the start keeps the vector rule
    assert abs(g(np.array([0.0, 25.0, 0.0]), np.array([0.0, 0.0, 5.0])) - float(np.linalg.norm([0.0, 25.0, -5.0]))) < 1e-9


def test_h2_gives_a_footprint_that_covers_feet_and_tucked_arms():
    from rua.host2 import bodies as B

    ad = B.H2Plus.__new__(B.H2Plus)
    ad.S = S
    x0, x1, y0, y1 = ad.footprint_m(None)
    assert x0 <= -S.FOOT_X_M[0] * 0 - 0.08 and x1 == S.TUCK_X_MAX_M >= S.FOOT_X_M[1]
    assert y0 <= -S.FOOT_Y_OUTER_M and y1 >= S.FOOT_Y_OUTER_M and y0 == -y1


def test_h2_place_starts_from_the_standing_pose_and_keeps_the_hold():
    import torch

    from rua.host2 import bodies as B

    ad = B.H2Plus.__new__(B.H2Plus)
    ad.S, ad.SM = S, SM
    n = 6
    written = {}
    data = types.SimpleNamespace(joint_pos=torch.tensor([[0.5] * n]), default_joint_pos=torch.tensor([[0.1] * n]))
    robot = types.SimpleNamespace(data=data, write_joint_state_to_sim_index=lambda position, velocity: written.update(q=position.numpy()[0].copy()))
    ses = types.SimpleNamespace(robot=robot, hold_ids=[4, 5], q_cmd=np.full(n, 0.5), _hold_q=lambda: np.array([7.0, 8.0]), _tick=lambda: None,
                                _body_b=lambda name: (np.eye(3), np.zeros(3)), const={"pelvis_height_standing": 1.0388}, h_cmd=0.6, h_user=0.6, hip_cmd=0.3, back_cmd=0.1, lift=0.02)
    ad.place(ses, 1.0, 2.0, 0.0, 0.0, "bench")
    assert ses.h_cmd == ses.h_user == 1.0388 and ses.hip_cmd == ses.back_cmd == ses.lift == 0.0      # 12-22: a pelvis lowered in the step before pressed the feet into the floor
    assert np.allclose(written["q"], [0.1, 0.1, 0.1, 0.1, 7.0, 8.0])        # standing pose, the hold at the new place
    assert np.allclose(ses.q_cmd, written["q"]) and ses.base == [1.0, 2.0, 0.0]
