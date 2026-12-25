"""hands that are solid for each other (HOST2_HANDS_COLLIDE): what the state and the feedback say of one arm on the other, and the way finder with the
other arm in the way (standing, riding along with the torso, or moving too).  The real robot model, no simulator."""
import itertools
import math

import numpy as np
import pytest

from rua.bodies._twohand import worldcontact as W

LEFT, RIGHT = "left_hand_index_1_link", "right_hand_thumb_2_link"


def test_which_parts_meet_and_what_they_are_called():
    names = [f"{s}_{x}_link" for s in ("left", "right") for x in ("shoulder_pitch", "elbow", "wrist_roll", "wrist_yaw", "hand_palm", "hand_thumb_2", "hand_middle_1")] + ["torso_link", "head_link", "pelvis"]
    for a, b in itertools.combinations(names, 2):
        side = lambda n: n.split("_")[0]  # noqa: E731
        low = lambda n: side(n) in ("left", "right") and any(f"_{w}_" in n for w in ("elbow", "wrist", "hand"))  # noqa: E731
        body = lambda n, m: "_hand_" in n and m in ("torso_link", "head_link")  # noqa: E731
        want = (low(a) and low(b) and side(a) != side(b)) or body(a, b) or body(b, a)
        assert W.solid_pair(a, b) is bool(want) is W.solid_pair(b, a), (a, b)
    assert W.solid_pair("left_index_PP_link", "right_hand_C_MC_link") and W.solid_pair("right_ring_DP_link", "head_yaw_link")        # the other body's names
    assert W.own_part(LEFT) == "the left hand" and W.own_part("right_elbow_link") == "the right forearm" and W.own_part("torso_link") == "the robot's torso" and W.own_part("beaker") == ""
    assert W.short_name("/World/envs/env_0/Robot/right_wrist_yaw_link") == "the right forearm" and W.short_name("/World/envs/env_0/vial_1/geometry") == "vial_1"


def pair(link, other, n):
    return {"link": link, "other": f"/World/envs/env_0/Robot/{other}", "force_n": n, "force": np.zeros(3)}


def test_contact_of_one_arm_on_the_other_is_told_for_each_hand():
    P = [pair(LEFT, RIGHT, 8.0), pair(RIGHT, LEFT, 8.0), pair("left_hand_palm_link", RIGHT, 4.0), pair(RIGHT, "left_hand_palm_link", 4.0), pair(LEFT, "torso_link", 2.0),
         pair("right_elbow_link", "left_hand_palm_link", 1.0), {"link": LEFT, "other": "/World/envs/env_0/bottle", "force_n": 9.0}]
    own = W.own_contacts(P)
    assert [(c["hand"], c["part"], c["on"], c["n"]) for c in own] == [("left", "hand", "the right hand", 12.0), ("right", "hand", "the left hand", 12.0), ("left", "hand", "the robot's torso", 2.0),
                                                                        ("right", "forearm", "the left hand", 1.0)]
    assert own[0]["links"] == {LEFT: 8.0, "left_hand_palm_link": 4.0}
    from rua.host2 import step_session as SS

    v = {"xyz": [0.4, 0.1, 1.0], "holding": "vial_1", "touches_robot": [{"part": "hand", "on": "the right hand", "force_n": 12.0}, {"part": "forearm", "on": "the right hand", "force_n": 1.2}]}
    line = SS.state_line({"hands": {"left": v, "right": {"xyz": [0.4, -0.1, 1.0]}}})
    assert "holding vial_1, touches the right hand (12 N), its forearm touches the right hand (1 N)" in line and line.count("touches") == 2
    assert SS.compact_state({"hands": {"left": v}})["hands"]["left"]["touches_robot"] == v["touches_robot"]
    out = {"status": "stopped", "reason": "contact", "contact_by": "left", "contact_on": "left_hand_index_1", "contact_with": W.short_name(P[0]["other"]), "contact_force_n": 16.0, "hands": {}}
    assert "met the right hand with 16 N" in SS.say({"control": "move", "hand": "left", "xyz": [0, 0, 0]}, out)
    shut = {"status": "stopped", "fingers_stopped": {"thumb": True, "index": True}, "stopped_on": {"thumb": "vial_1", "index": "the right hand"}, "hands": {}}
    assert "index stopped on the right hand" in SS.say({"control": "hand", "hand": "left", "shape": "nip", "value": -1}, shut)


def test_the_hosts_session_reads_it_from_the_body(monkeypatch):
    from types import SimpleNamespace as N

    from rua.host2 import bodies as B
    from rua.host2.session import TwoHandSession as Session

    class Hand(B.HandBody):
        HANDS = ("left", "right")
    wc = N(hands=True, pairs=lambda: [pair(LEFT, RIGHT, 8.0), pair(RIGHT, LEFT, 8.0)])
    assert [c["on"] for c in Hand().self_contacts(N(wc=wc))] == ["the right hand", "the left hand"]
    wc.hands = False
    assert Hand().self_contacts(N(wc=wc)) is None and Hand().self_contacts(N()) is None         # they pass through each other: nothing is said
    wc.hands = True
    s = N(ad=Hand(), bs=N(wc=wc))
    s._self_contacts = lambda: Session._self_contacts(s)
    from rua.skills import _reward as RW

    monkeypatch.setattr(RW, "touches_of", lambda s_: lambda: [{"hand": "left", "item": "vial_1", "n": 3.0, "link": "left_hand_thumb_2_link"}, {"hand": "left", "item": "vial_1", "n": 2.0, "link": LEFT}])
    assert Session._stopped_on(s, "left", {"thumb": True, "index": True, "middle": False}) == {"thumb": "vial_1", "index": "the right hand"}


# ------------------------------------------------------------------------------------------------ the way finder: the other arm is in the way
pytest.importorskip("warp")
from rua.bodies._twohand import around as AR  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import around as AW  # noqa: E402
from rua.tests import test_around_1222 as T  # noqa: E402

FAR = T.box("/r/post", -1, (3.0, 3.0, 0.5), (0.1, 0.1, 1.0))


@pytest.fixture
def solid(monkeypatch):
    monkeypatch.setenv("HOST2_HANDS_COLLIDE", "1")


def balls(F, mv, Fr, links):
    """Balls of links at the arm poses of Fr (root frame): (B, n, 3), r."""
    c, r = [], []
    for l in links:
        f, R, p = mv.link[l]
        s = F.b["spheres"][l]
        x = s[:, :3] @ R.T + p
        c.append(np.einsum("nij,kj->nki", Fr[0][f], x) + Fr[1][f][:, None] if f >= 0 else np.repeat(x[None], len(Fr[0][0]), 0))
        r.append(s[:, 3])
    return np.concatenate(c, 1), np.concatenate(r)


def arms_apart(F, q, joints, X):
    """The least distance of the two arms (elbow down) at arm poses X, by hand."""
    mv = T.mover(F, q, joints)
    Fr = mv.fk(np.atleast_2d(X))
    L = {s: [n for n in F.b["spheres"] if n.startswith(s) and W._zone(n) in ("hand", "forearm")] for s in ("left", "right")}
    (a, ra), (b, rb) = (balls(F, mv, Fr, L[s]) for s in ("left", "right"))
    return np.array([(np.linalg.norm(x[:, None] - y[None], axis=2) - ra[:, None] - rb[None]).min() for x, y in zip(a, b)])


def test_the_kernels_agree_with_plain_geometry_for_the_two_arms(solid):
    F = T.finder([FAR])
    J = list(F.b["torso"]) + F.b["arms"]["left"] + F.b["arms"]["right"]
    q = T.rest()
    mv, sc = F.picture(J, q, T.ROOT, lead=["left"])
    rng, X = np.random.default_rng(3), []
    while len(X) < 60:                                       # arm poses with the hands near each other
        x = np.array([q[n] for n in J])
        for s, y in (("left", 0.08), ("right", -0.08)):
            p = [0.38 + rng.normal() * 0.04, y + rng.normal() * 0.05, 1.05 + rng.normal() * 0.05]
            try:
                a, _g, _R = T.solve(F, q, s, p, F.b["arms"][s])
            except AssertionError:
                break
            x[[J.index(n) for n in F.b["arms"][s]]] = a
        else:
            X.append(x)
    X = np.array(X)
    D = sc.pairs(X)
    rows, cols = np.nonzero(sc.solid)
    own = np.array([sc.ids[c] for c in cols])
    arm = np.array([W.own_part(o).startswith("the right") for o in own])
    assert sc.rides.sum() == len(sc.links) and all(sc.links[r].startswith("left") for r, m in zip(rows, arm) if m)        # the hand that goes is the one that meets
    want = arms_apart(F, q, J, X)
    got = D[:, rows[arm], cols[arm]].min(1)
    near = want < 0.055
    assert near.sum() > 10 and (want < 0).any() and (want > 0.005).any() and np.abs(got[near] - want[near]).max() < 1e-4
    t = np.full(sc.solid.shape, -1.0)
    t[sc.solid] = 0.01
    v, l, p = sc.clear(X, sc.req(t), stop=False)
    k = want < 0.01
    assert np.abs(v[k] - (np.minimum(want, D[:, rows, cols].min(1))[k] - 0.01)).max() < 1e-4 and all(sc.solid[a, b] for a, b in zip(l[k], p[k]))


def test_a_hand_goes_around_the_other_arm_that_stands(solid, monkeypatch):
    A, B = (0.40, 0.28, 0.95), (0.46, -0.10, 1.05)           # from the left to the right of the right hand
    F = T.finder([FAR])
    q = T.with_hand_at(F, "right", (0.46, 0.05, 1.05))
    q.update({n: v for n, v in T.with_hand_at(F, "left", A).items() if n.startswith("left")})
    w, J, x, g = T.go(F, q, "left", B)
    assert w is not None and "the right hand" in w.info["in_the_way"], w
    X0 = T.swing(np.array([q[n] for n in J]), x)
    assert arms_apart(F, q, J, X0).min() < -0.02             # as planned it goes through it
    d = arms_apart(F, q, J, F._dense(T.mover(F, q, J), w.Q, np.array([F.b["lever"][n] for n in J]))[0])
    assert d.min() > 0.001 and w.info["went_around"][0].startswith("the right"), (d.min(), w.info)
    p, _R = T.mover(F, q, J).at(T.mover(F, q, J).fk(w.Q[[-1]]), *F.b["palms"]["left"])
    assert np.linalg.norm(p[0] - g) < 0.002                  # ... and ends where it was sent (the arm may stand otherwise there)
    monkeypatch.setenv("HOST2_HANDS_COLLIDE", "0")
    F0 = T.finder([FAR])
    assert T.go(F0, q, "left", B)[0] is None                 # off: they pass through each other, nothing is said


def test_the_other_arm_that_rides_with_the_torso_is_seen_too(solid):
    F = T.finder([FAR])
    q = T.with_hand_at(F, "right", (0.46, 0.05, 1.05))
    q.update({n: v for n, v in T.with_hand_at(F, "left", (0.40, 0.28, 0.95)).items() if n.startswith("left")})
    w, J, x, g = T.go(F, q, "left", (0.46, -0.10, 1.05), whole=True)
    assert w is not None and any(n.startswith("the right") for n in w.info["in_the_way"]), w and w.info
    d = arms_apart(F, q, list(w.joints), F._dense(T.mover(F, q, list(w.joints)), w.Q, np.array([F.b["lever"][n] for n in w.joints]))[0])
    assert d.min() > 0.001, (d.min(), w.info)


def test_two_hands_that_change_places_are_seen(solid):
    F = T.finder([FAR])
    P = {"left": (0.40, 0.16, 1.05), "right": (0.40, -0.16, 1.05)}
    q = T.rest()
    for s in P:
        q.update({n: v for n, v in T.with_hand_at(F, s, P[s]).items() if n.startswith(s)})
    J = F.b["arms"]["left"] + F.b["arms"]["right"]
    end, goals = dict(q), []
    for s, p in (("left", (0.40, -0.06, 1.05)), ("right", (0.40, 0.06, 1.05))):
        x, g, R = T.solve(F, q, s, p, F.b["arms"][s])
        end.update(zip(F.b["arms"][s], x))
        goals.append((s, g, R))
    Q = T.swing(np.array([q[n] for n in J]), np.array([end[n] for n in J]))
    assert arms_apart(F, q, J, Q).min() < -0.02
    w = F.way(J, q, Q, goals, T.ROOT, limit_s=1.0)
    assert w is not None and any(n.startswith(("the right", "the left")) for n in w.info["in_the_way"]) and w.info["goal_inside"]["thing"].startswith("the ")
    apart = [(s, p, F2) for (s, p, F2) in goals]             # and side by side they go straight
    end2, goals2 = dict(q), []
    for s, p in (("left", (0.48, 0.14, 1.10)), ("right", (0.48, -0.14, 1.10))):
        x, g, R = T.solve(F, q, s, p, F.b["arms"][s])
        end2.update(zip(F.b["arms"][s], x))
        goals2.append((s, g, R))
    assert apart and F.way(J, q, T.swing(np.array([q[n] for n in J]), np.array([end2[n] for n in J])), goals2, T.ROOT, limit_s=1.0) is None


def test_a_contact_stop_names_the_other_hand():
    from types import SimpleNamespace

    from rua.bodies._twohand.worldcontact import WorldContact
    from rua.bodies.unitree_g1d_dex3 import session as BS

    wc = WorldContact("/World/envs/env_0/robot_twohand", 1 / 120, hands=False)
    wc.hands = True
    s = SimpleNamespace(wc=wc, name_of_path=lambda p: "robot_twohand", obj_names=[])
    assert BS.Session._name(s, "/World/envs/env_0/robot_twohand/right_hand_thumb_2_link") == "the right hand"
    assert BS.Session._name(s, "/World/envs/env_0/robot_twohand/x/left_wrist_pitch_link") == "the left forearm"
    assert BS.Session._name(s, "/World/envs/env_0/other") == "robot_twohand"           # everything else: the scene's own name, as before
