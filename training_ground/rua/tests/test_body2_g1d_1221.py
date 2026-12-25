"""12-21 body2 (G1-D): the hand interface's grasp point is where the hand holds (the pads' centre from the live finger poses), the
actuate thumb stroke, and the whole-body contact rule for a link that is already pressed when a motion begins (pinned)."""
import math
import types

import numpy as np

from rua.bodies.unitree_g1d_dex3 import kin as K
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S

ORDER = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")


def _model():
    return K.Kin()


def _fake_hand(side, curl, forces=None):
    """A Session with only what grip_centre needs: link poses from the URDF model at the given curl, palm frame = action frame."""
    m = _model()
    q = {f"{side}_hand_{j}_joint": c * g for j, c, g in zip(ORDER, curl, S.CURL_SIGN[side])}
    T, _ = m.fk(q, [f"{side}_hand_palm_link"] + [f"{side}_hand_{j}_link" for j in ORDER])
    R0, p0 = T[f"{side}_hand_palm_link"]
    s = object.__new__(SM.Session)
    s.palm = {side: f"{side}_hand_palm_link"}
    s.grasp_local = np.array([S.GRASP_X_M, 0.0, 0.0])
    s.link_pose = lambda name: (R0.T @ T[name][0], R0.T @ (T[name][1] - p0))
    s.shape = {side: "pinch"}
    f = dict(thumb=0.0, index=0.0, middle=0.0, **(forces or {}))
    s.finger_force = lambda sd: dict(f)
    return s


def test_grip_point_is_the_pads_centre_and_reaches_the_cap_window():
    side = "right"
    t = S.aperture_to_t("pinch", 0.058)                      # a pinch opened to a 58 mm cap
    s = _fake_hand(side, S.shape_curl("pinch", t))
    g = s.grip_centre(side)
    th, ix, md = (s._pad(side, f) for f in ("thumb", "index", "middle"))
    assert np.allclose(g, 0.5 * (th + 0.5 * (ix + md)))
    assert abs(float(np.linalg.norm(th - 0.5 * (ix + md))) - 0.058) < 0.004    # the table's opening
    old = s.hand_pose(side)[0]
    # the old grasp point (palm axis) lies far from where the pads close: more than the cap rule's 19 / 25 mm window
    assert float(np.linalg.norm(g - old)) > 0.05
    # only the index touches: the grip point is midway between the thumb pad and the index pad
    s.finger_force = lambda sd: {"thumb": 2.0, "index": 1.0, "middle": 0.0}
    assert np.allclose(s.grip_centre(side), 0.5 * (th + ix))
    # a shape whose thumb does not oppose the fingers: the palm grasp point
    s.shape = {side: "point"}
    assert np.allclose(s.grip_centre(side), old)


def test_adapter_grasp_w_reads_the_grip_point():
    from rua.host2 import bodies as B

    ad = B.G1D.__new__(B.G1D)
    ses = types.SimpleNamespace(RA=np.eye(3), oA=np.array([1.0, 2.0, 0.0]), grip_centre=lambda h: np.array([0.1, 0.2, 0.3]),
                                hand_pose=lambda h: (np.zeros(3), np.eye(3)), M={"left": np.eye(3)})
    assert np.allclose(ad.grasp_w(ses, "left"), [1.1, 2.2, 0.3])
    p, R, ax = ad.grasp_pose_w(ses, "left")
    assert np.allclose(p, [1.1, 2.2, 0.3]) and np.allclose(R, np.eye(3))


def test_actuate_motion_default_holds_and_g1d_makes_the_thumb_stroke():
    from rua.host2 import bodies as B

    held = []
    base = B.HandBody()
    base.hold = lambda ses, n: held.append(n)
    assert base.actuate_motion(None, {"hand": "left"}, 60) == {} and held == [60]
    ad = B.G1D.__new__(B.G1D)
    ses = types.SimpleNamespace(thumb_stroke=lambda h, n: {"hand": h, "steps": n})
    assert ad.actuate_motion(ses, {"hand": "right"}, 60) == {"thumb_stroke": {"hand": "right", "steps": 60}}


def test_thumb_stroke_goes_and_comes_back_other_fingers_kept():
    side = "left"
    s = object.__new__(SM.Session)
    names = [f"{side}_hand_{j}_joint" for j in ORDER]
    s.J = {n: i for i, n in enumerate(names)}
    s.tgt = np.array([S.shape_joint_q(side, "power", 0.4)[n] for n in names])
    s.lo, s.hi = np.full(7, -3.0), np.full(7, 3.0)
    t0 = s.tgt.copy()
    seen = []
    s._step = lambda n=1: seen.append(s.tgt.copy())
    s.finger_force = lambda sd: {"thumb": 1.0, "index": 0.5, "middle": 0.5}
    s.gripped = lambda sd: "pipette"
    r = s.thumb_stroke(side, 20)
    assert r["steps"] == 20 and r["gripped_before"] == "pipette" and r["thumb_peak_n"] == 1.0
    D = np.array(seen) - t0
    j1, j2 = s.J[f"{side}_hand_thumb_1_joint"], s.J[f"{side}_hand_thumb_2_joint"]
    assert abs(float(np.max(np.abs(D[:, j1]))) - S.THUMB_PRESS_RAD) < 0.02
    others = [k for k in range(7) if k not in (j1, j2)]
    assert np.allclose(D[:, others], 0.0)                     # index, middle and thumb_0 keep their targets
    assert np.allclose(s.tgt, t0)                             # back where it started


def test_a_pinned_link_may_retreat_but_not_press_harder():
    s = object.__new__(SM.Session)
    s.body_links = ["head_link"]
    s.objects, s.base_mode = {}, "carried"
    head = lambda f: {"link": "head_link", "other": "/World/envs/env_0/cabinet", "force": np.array(f, float), "force_n": float(np.linalg.norm(f)),
                      "at": None}
    c0 = {"net": np.array([[300.0, 0.0, 0.0]]), "world": {"head_link": np.array([300.0, 0.0, 0.0])}, "peak": 0.0}
    s._name = lambda p: p.split("/")[-1]
    s.to_action = lambda p: p
    # retreat: the force turns and falls a little (the vector changes by > 14 N, its size does not grow): not a stop
    f = [290.0, 40.0, 0.0]
    s.f_body = np.array([f])
    s.wc = types.SimpleNamespace(pairs=lambda: [head(f)])
    assert s._contact_hit(dict(c0), {}) is None
    # pressing harder: the size grows by more than the level: a stop
    f = [320.0, 0.0, 0.0]
    s.f_body = np.array([f])
    s.wc = types.SimpleNamespace(pairs=lambda: [head(f)])
    hit = s._contact_hit(dict(c0), {})
    assert hit is not None and hit["link"] == "head_link" and abs(hit["grow_n"] - 20.0) < 1e-6
    # a link that was free when the motion began keeps the vector rule
    c1 = {"net": np.zeros((1, 3)), "world": {}, "peak": 0.0}
    f = [0.0, 15.0, 0.0]
    s.f_body = np.array([f])
    s.wc = types.SimpleNamespace(pairs=lambda: [head(f)])
    assert s._contact_hit(c1, {}) is not None


def test_manual_states_grip_point_thumb_stroke_and_pinned_rule():
    from rua.bodies.unitree_g1d_dex3 import manual as MAN

    text = str(MAN.parts())
    for k in ("grip_xyz", "thumb pushes on what it touches", "SIZE of that force", "the lean is moved only when", "not the held object"):
        assert k in text, k
    assert math.isclose(S.ACTUATE_STEPS * S.DT, 0.5)
