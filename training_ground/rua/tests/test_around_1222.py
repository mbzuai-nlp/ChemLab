"""the arm's way finder (rua/bodies/_twohand/around.py, roomshapes.py, around_warp.py) and its G1-D side, without a simulator:
a made-up room of boxes, cylinders and a triangle wall, the real robot model."""
import math

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import around as AR  # noqa: E402
from rua.bodies._twohand import contract as C  # noqa: E402
from rua.bodies._twohand import roomshapes as RS  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import around as AW  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import kin as KM  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402

K = KM.Kin()
ROOT = (np.eye(3), np.zeros(3))
Z0 = S.FLOOR_BELOW_ORIGIN_M                                  # action-frame z of the root's origin


def at(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[3, :3] = x, y, z - Z0
    return m


def box(name, body, xyz, size):
    m = at(*xyz)
    m[0, 0], m[1, 1], m[2, 2] = size
    return (name, body, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m)


def rod(name, body, xyz, r, h):
    return (name, body, "Cylinder", {"axis": 2, "r": r, "h": h / 2, "a": 0.0}, at(*xyz))


def room(rows, bodies=(), joints=()):
    return RS.RoomShapes.of_rows(rows, bodies, [(np.eye(3), np.zeros(3))] * len(bodies), joints)


def finder(rows, bodies=(), joints=()):
    r = room(rows, bodies, joints)
    return AR.Finder(AW.body_of(K, KM.ROOT), lambda: r, name=lambda p: p.split("/")[-1])


def rest():
    q = {n: 0.0 for n in K.joints}
    for s in ("left", "right"):
        q.update({f"{s}_{x}": float(v) for x, v in zip(S.ARM_JOINT_SUFFIXES, S.TUCKED_ARM_RAD[s])})
    return q


def palm_down(side, yaw=0.0):
    a = math.radians(yaw)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]) @ np.array(S.PALM_IN_HAND[side])


def mover(F, q, joints):
    lim = F.b["limits"]
    return AR.Moving(F.b["tree"], q, joints, [lim[n][0] for n in joints], [lim[n][1] for n in joints])


def solve(F, q, side, xyz, joints, R=None):
    """An arm pose with the grip point at xyz (action frame): from the first seed that has one."""
    R = palm_down(side) if R is None else R
    mv, h = mover(F, q, joints), F.b["palms"][side]
    g = np.asarray(xyz, float) - [0, 0, Z0]
    cost = np.array([F.b["cost"].get(n, 1.0) for n in joints])
    for sd in [{}] + list(F.b["seeds"]):
        x, ok = mv.solve(np.array([[sd.get(n, q[n]) for n in joints]]), [h], [(g[None], R[None])], cost, iters=100)
        if ok[0]:
            return x[0], g, R
    raise AssertionError(f"no joint solution at {xyz}")


def swing(a, b, n=30):
    return np.array([a + (b - a) * i / n for i in range(n + 1)])


def go(F, q, side, xyz, whole=False, **kw):
    """The finder's word on a joint swing from q to the grip point at xyz."""
    torso = list(F.b["torso"]) if whole else []
    joints = torso + F.b["arms"][side]
    x, g, R = solve(F, q, side, xyz, F.b["arms"][side])
    x = np.concatenate([[q[n] for n in torso], x])
    x0 = np.array([q[n] for n in joints])
    return F.way(joints, q, swing(x0, x), [(side, g, R)], ROOT, limit_s=4.0, **kw), joints, x, g


def with_hand_at(F, side, xyz):
    """The rest pose with one hand at xyz."""
    q = rest()
    J = F.b["arms"][side]
    x, _g, _R = solve(F, q, side, xyz, J)
    q.update(zip(J, x))
    return q


def least(F, q, joints, Q, held=None, palm_w=None, but=()):
    """The least distance of anything of the robot to anything of the room along a joint path."""
    mv, sc = F.picture(joints, q, ROOT, held, palm_w)
    D = sc.pairs(Q)
    D[:, :, sc.own] = 1.0
    for b in but:
        D[:, :, [i for i in range(sc.n) if F.thing(sc, i) == b]] = 1.0
    return float(D.min())


A, B = (0.40, 0.38, 1.00), (0.40, 0.12, 1.00)                # two places of the left hand over a bench
BENCH = box("/r/bench", -1, (0.75, 0.0, 0.40), (0.60, 2.0, 0.80))
WALL = box("/r/wall", -1, (0.62, 0.25, 0.95), (0.60, 0.02, 0.50))              # a board across the way from A to B, 1.20 m high


# ------------------------------------------------------------------ geometry

def test_the_two_kernels_agree_with_plain_geometry():
    n = 60
    tri = {"pts": np.array([[0.7, -1, 0.0], [0.7, 1, 0.0], [0.7, 1, 1.5], [0.7, -1, 1.5]]) - [0, 0, Z0], "tris": np.array([[0, 1, 2], [0, 2, 3]])}
    F = finder([BENCH, rod("/r/rod", -1, (0.5, 0.2, 1.0), 0.03, 0.3), ("/r/ball", -1, "Sphere", {"axis": 2, "r": 0.05, "h": 0.0, "a": 0.0}, at(0.45, 0.45, 1.1)),
                ("/r/glass", -1, "Mesh", tri, np.eye(4))])
    q, J = rest(), F.b["arms"]["left"]
    mv, sc = F.picture(J, q, ROOT)
    X = mv.lo + (mv.hi - mv.lo) * np.random.default_rng(1).random((n, 7))
    D = sc.pairs(X)
    names = [F.thing(sc, i) for i in range(sc.n)]
    assert {n for i, n in enumerate(names) if not sc.own[i]} == {"ball", "bench", "glass", "rod"}
    Fr = mv.fk(X)
    b, g = names.index("ball"), names.index("glass")
    for l in range(len(sc.links)):                           # the ball and the glass by hand: distance to its middle - radii; |x - 0.7| - radius
        k = slice(sc.first[l], sc.first[l] + sc.count[l])
        c, r = np.einsum("nij,kj->nki", Fr[0][sc.lf[l]], sc.sc[k]) + Fr[1][sc.lf[l]][:, None], sc.sr[k]
        d = (np.linalg.norm(c - [0.45, 0.45, 1.1 - Z0], axis=2) - r).min(1) - 0.05
        near = d < 0.05
        assert np.abs(D[near, l, b] - d[near]).max(initial=0.0) < 1e-4, sc.links[l]
        d = (np.abs(c[..., 0] - 0.7) - r).min(1)
        near = (d < 0.05) & (c[..., 2].min(1) > 0.1 - Z0) & (c[..., 2].max(1) < 1.4 - Z0) & (np.abs(c[..., 1]).max(1) < 0.9)
        assert np.abs(D[near, l, g] - d[near]).max(initial=0.0) < 1e-4, sc.links[l]
    T = np.full(D.shape[1:], 0.012)
    v, l, p = sc.clear(X, sc.req(T), stop=False)
    w = (D - 0.012).reshape(n, -1).min(1)
    bad = w < 0
    assert (v[bad] < 0).all() and (v[~bad] >= 0).all()
    assert np.abs(v[bad] - w[bad]).max() < 1e-4
    f = mv.link["left_hand_palm_link"][0]                    # the hand alone at the pose the arm gives it = the same links in clear()
    T[np.asarray(sc.lf) != f] = -5.0
    v2 = np.array([sc.clear_at(f, Fr[0][f][i], Fr[1][f][i][None], sc.req(T))[0] for i in range(n)])
    v1 = sc.clear(X, sc.req(T), stop=False)[0]
    assert ((v1 < 0) == (v2 < 0)).all()


def test_a_wrong_pair_of_files_is_said_not_run(monkeypatch):
    from rua.bodies._twohand import around_warp as KW

    monkeypatch.setattr(AR, "_K", None)
    monkeypatch.setattr(KW, "KERNELS", -1)
    with pytest.raises(ImportError):
        AR._kernels()


# ------------------------------------------------------------------ ways

def test_a_free_way_is_left_alone():
    F = finder([BENCH])
    w, *_ = go(F, with_hand_at(F, "left", A), "left", B)
    assert w is None


def test_a_wall_in_the_way_is_gone_around():
    F = finder([BENCH, WALL])
    q = with_hand_at(F, "left", A)
    w, joints, _x, g = go(F, q, "left", B)
    assert w is not None and w.Q is not None and w.goals is None, w and w.info
    assert w.info["went_around"][0] == "wall" and w.info["extra_m"] > 0.05 and not w.info.get("goal_inside")
    assert np.allclose(w.Q[0], [q[n] for n in joints])
    mv = mover(F, q, joints)
    p, _R = mv.at(mv.fk(w.Q[[-1]]), *F.b["palms"]["left"])
    assert np.linalg.norm(p[0] - g) < 0.002                  # it ends at the goal
    assert least(F, q, joints, w.Q) > 0.002                  # and nothing of the robot met anything
    assert np.abs(np.diff(w.Q, axis=0)).max() < 0.25 and (np.diff(w.cum) >= 0).all() and len(w.cum) == len(w.Q)


def test_with_the_torso_too_and_the_other_hand_minds_the_room():
    F = finder([BENCH, WALL])
    q = with_hand_at(F, "left", A)
    w, joints, *_ = go(F, q, "left", B, whole=True, idle="right")
    assert w is not None and w.Q is not None and w.goals is None
    assert set(joints) <= set(w.joints) and least(F, q, w.joints, w.Q) > 0.002


def test_the_head_is_not_raised_into_a_sash():
    """12-21 k 185: a whole-body move raised the column and the head met the sash; the hand's goal has poses with the column where it is."""
    F = finder([box("/r/sash", -1, (0.12, 0.0, 1.43), (0.12, 1.6, 0.10))])
    q = with_hand_at(F, "left", A)
    torso, J = list(F.b["torso"]), F.b["arms"]["left"]
    joints = torso + J
    up = {n: 0.09 for n in S.COLUMN_JOINTS}                  # the session's own solution: 0.18 m higher, the arm reaching down; the head's top is at 1.32 now
    q2 = dict(q, **up)
    x, g, R = solve(F, q2, "left", B, J, None)
    x1 = np.concatenate([[q2[n] for n in torso], x])
    w = F.way(joints, q, swing(np.array([q[n] for n in joints]), x1), [("left", g, R)], ROOT, limit_s=4.0)
    assert w is not None and "sash" in w.info["in_the_way"] and w.Q is not None and w.goals is None, w and w.info
    assert least(F, q, w.joints, w.Q) > 0.0
    p, _R = mover(F, q, w.joints).at(mover(F, q, w.joints).fk(w.Q[[-1]]), *F.b["palms"]["left"])
    assert np.linalg.norm(p[0] - g) < 0.002


def test_a_goal_inside_something_fixed_ends_clear_of_it():
    F = finder([BENCH, box("/r/oven", -1, (0.75, 0.12, 1.05), (0.50, 0.40, 0.50))])
    q = with_hand_at(F, "left", (0.34, 0.30, 1.05))
    w, joints, _x, g = go(F, q, "left", (0.52, 0.12, 1.05))
    i = w.info["goal_inside"]
    assert i["thing"] == "oven" and i["part"].startswith("left_") and i["depth_mm"] > 10
    assert w.goals and w.Q is not None and least(F, q, joints, w.Q) > -0.001
    short = float(np.linalg.norm(np.asarray(w.goals[0][1]) - g))
    assert i["depth_mm"] / 1e3 - 0.03 < short < 0.25


def test_the_start_of_a_press_is_the_goal_or_nothing():
    F = finder([BENCH, box("/r/oven", -1, (0.75, 0.12, 1.05), (0.50, 0.40, 0.50))])
    w, *_ = go(F, with_hand_at(F, "left", (0.34, 0.30, 1.05)), "left", (0.52, 0.12, 1.05), exact=True)
    assert w is not None and not w.goals and w.info["goal_inside"]["thing"] == "oven"      # as before (and it says what stands there), never beside it
    F = finder([BENCH, WALL])
    w, _j, _x, g = go(F, with_hand_at(F, "left", A), "left", B, exact=True)
    assert w is not None and w.Q is not None and not w.goals                               # a free goal behind a wall: around it, to the goal


def test_a_loose_thing_at_the_goal_is_touched_as_before():
    F = finder([BENCH, rod("/r/bottle/glass", 0, (0.40, 0.12, 0.92), 0.03, 0.24)], ["/r/bottle"])
    w, *_ = go(F, with_hand_at(F, "left", A), "left", B)
    assert w is not None and w.Q is None and w.info["way"] == "straight" and w.info["goal_inside"]["thing"] == "bottle"


def test_a_door_gives_way_to_the_hand_not_to_a_tuck():
    R, p = np.eye(3), np.array([0.62, -0.05, 1.0 - Z0])
    leaf = box("/r/door", 0, (0.62, 0.25, 1.00), (0.40, 0.02, 0.30))
    hinge = ("PhysicsRevoluteJoint", "", "/r/door", 2, (R, p + [-0.2, 0.3, 0]), (R, p + [-0.2, 0.3, 0]), -2.0, 2.0)
    F = finder([BENCH, leaf], ["/r/door"], [hinge])
    q = with_hand_at(F, "left", A)
    w, *_ = go(F, q, "left", B)
    assert w is None or "door" not in str(w.info.get("goal_inside"))
    t, *_ = go(F, q, "left", B, fixed=True)
    assert t is not None and "door" in t.info["in_the_way"]


def test_the_torso_alone_brings_the_head_under_a_low_edge():
    F = finder([box("/r/sash", -1, (0.42, 0.0, 1.55), (0.02, 1.4, 0.70))])          # its lower edge at z 1.20
    torso = list(F.b["torso"])
    q = with_hand_at(F, "left", A)
    pitch = S.WAIST_PITCH_JOINT
    q0 = [q[n] for n in torso]
    q1 = [math.radians(60.0) if n == pitch else v for n, v in zip(torso, q0)]
    Q = np.array([np.array(q0) + (np.array(q1) - np.array(q0)) * k / 20 for k in range(21)])
    mv, _sc = F.picture(torso, q, ROOT, over=Q)
    p, R = mv.at(mv.fk(Q[[-1]]), *F.b["palms"]["left"])
    w = F.way(torso, q, Q, [("left", p[0], R[0])], ROOT, fixed=True)
    assert w is not None and "sash" in w.info["in_the_way"] and w.Q is not None and w.goals          # stops before it, not at it


def test_fingers_held_back_now_are_looked_at_where_they_go():
    low = box("/r/board", -1, (0.62, 0.25, 0.84), (0.60, 0.02, 0.11))          # its top 6 cm under the grip point's way: free for the curled fingers only
    F = finder([BENCH, low])
    q = with_hand_at(F, "left", A)
    curl = {n: v for n, v in zip([f"left_hand_{x}_joint" for x in ("index_0", "index_1", "middle_0", "middle_1")], (-1.2, -1.2, -1.2, -1.2)) if n in K.joints}
    assert len(curl) == 4
    J = F.b["arms"]["left"]
    x, *_ = solve(F, q, "left", B, J)
    X = swing(np.array([q[n] for n in J]), x)
    _mv, one = F.picture(J, q, ROOT)
    _mv, two = F.picture(J, q, ROOT, q_to=curl)
    n = {l: (int(one.count[one.links.index(l)]), int(two.count[two.links.index(l)])) for l in ("left_hand_index_1_link", "left_hand_palm_link")}
    assert n["left_hand_index_1_link"][1] == 3 * n["left_hand_index_1_link"][0] and n["left_hand_palm_link"][0] == n["left_hand_palm_link"][1]
    tip = "left_hand_index_1_link"
    a, b = one.pairs(X)[:, one.links.index(tip)][:, ~one.own].min(1), two.pairs(X)[:, two.links.index(tip)][:, ~two.own].min(1)
    assert (b <= a + 1e-6).all() and b.min() < a.min() - 0.005


def test_a_way_that_grazes_something_is_not_free():
    y = 0.25                                                 # a shelf edge 1 mm over the elbow's or hand's way: found by lowering it until the way stops being free
    free = None
    for z in np.arange(1.30, 1.10, -0.004):
        F = finder([BENCH, box("/r/edge", -1, (0.40, y, float(z) + 0.05), (0.30, 0.06, 0.10))])
        q = with_hand_at(F, "left", A)
        w, joints, x, _g = go(F, q, "left", B)
        x0 = np.array([q[n] for n in joints])
        d = least(F, q, joints, swing(x0, x, 200))
        if w is None:
            free = d
        else:
            assert d < AR.PASS_M + 0.002 and w.info["in_the_way"] == ["edge"]
            break
    assert free is not None and free >= AR.PASS_M - 0.001


def test_a_fixed_end_stays_and_the_way_goes_around():
    F = finder([BENCH, WALL])
    q = with_hand_at(F, "left", A)
    w, joints, x, _g = go(F, q, "left", B, fixed=True)
    assert w is not None and w.Q is not None and np.allclose(w.Q[-1], x, atol=1e-6)


def test_what_the_hand_holds_is_part_of_the_arm():
    low = box("/r/board", -1, (0.62, 0.25, 0.82), (0.60, 0.02, 0.20))          # low enough for the hand, not for a bottle hanging in it
    F = finder([BENCH, low, rod("/r/bottle/glass", 0, (0.40, 0.38, 0.93), 0.02, 0.20)], ["/r/bottle"])
    q = with_hand_at(F, "left", A)
    mv = mover(F, q, F.b["arms"]["left"])
    f = mv.link["left_hand_palm_link"]
    T = mv.fk(np.array([[q[n] for n in F.b["arms"]["left"]]]))
    p, R = mv.at(T, "left_hand_palm_link", (0.0, 0.0, 0.0))
    kw = dict(held={"left": ["/r/bottle"]}, palm_w={"left": (R[0], p[0])})
    assert f is not None
    empty, *_ = go(F, q, "left", B)
    full, joints, *_ = go(F, q, "left", B, **kw)
    assert full is not None and "board" in full.info["in_the_way"]
    assert empty is None or empty.info["in_the_way"] != full.info["in_the_way"] or "bottle" in empty.info["in_the_way"]
    if full.Q is not None:
        assert least(F, q, joints, full.Q, **kw) > -0.004    # (what is held is taken 3 mm smaller)


def test_nothing_rides_in_a_pipette(monkeypatch):
    """a 25 mL bottle whose middle lies in the box of the pipette in it was taken as held too ("the held alpha terpinene 25ml would be 30 mm inside the hood")."""
    P = (0.45, 0.25, 1.05)
    rows = [rod("/r/tool_pipette_fume_hood/shaft", 0, P, 0.013, 0.264), box("/r/terpinene_25ml/glass", 1, (P[0], P[1], P[2] - 0.10), (0.034, 0.034, 0.10))]
    F = finder(rows, ["/r/tool_pipette_fume_hood", "/r/terpinene_25ml"])
    q = with_hand_at(F, "left", P)
    js = F.b["arms"]["left"]
    p, R = (v[0] for v in mover(F, q, js).at(mover(F, q, js).fk(np.array([[q[n] for n in js]])), "left_hand_palm_link", (0.0, 0.0, 0.0)))
    kw = dict(held={"left": ["/r/tool_pipette_fume_hood"]}, palm_w={"left": (R, p)})
    n = {}
    for v in ("0", "1"):
        monkeypatch.setenv("HOST2_PIPETTE_BARE", v)
        _mv, sc = F.picture(js, q, ROOT, **kw)
        n[v] = int(np.sum(sc.is_held))
    assert 0 < n["1"] < n["0"], n


def test_no_way_is_said():
    sides = (((0.45, 0.10, 1.30), (0.68, 0.36, 0.02)), ((0.45, 0.28, 1.05), (0.68, 0.02, 0.5)), ((0.45, -0.08, 1.05), (0.68, 0.02, 0.5)), ((0.79, 0.10, 1.05), (0.02, 0.36, 0.5)),
             ((0.11, 0.10, 1.05), (0.02, 0.36, 0.5)))
    cage = [box(f"/r/cage{i}", -1, c, s) for i, (c, s) in enumerate(sides)]
    F = finder([BENCH] + cage)
    w, *_ = go(F, with_hand_at(F, "left", (0.35, 0.39, 1.00)), "left", B)
    assert w is not None and (w.Q is None or w.goals) and w.info["in_the_way"] and not w.info.get("went_around")


def test_a_full_hand_stays_when_the_way_is_shut_at_once(monkeypatch):
    """a carried pipette was driven into the hot plate (22 N, turned 35 deg in the grip) though no way around was found, because the plate was met in the
    first centimetres.  A full hand stays; an empty one goes on until the contact, as before; a full one that only rubs along something goes on too."""
    P = (0.45, 0.25, 1.05)                                   # a rod hangs from the hand, its end 8 mm beside a plate
    plate = box("/r/plate", -1, (P[0], P[1] - 0.016 - 0.15, P[2] - 0.17), (0.30, 0.30, 0.06))
    F = finder([plate, rod("/r/rod/glass", 0, (P[0], P[1], P[2] - 0.12), 0.008, 0.16)], ["/r/rod"])

    def none(mv, sc, joints, X, goals, Ds, held, lever, info, *a, **k):
        info["way"] = "none found"
        return None, {}
    monkeypatch.setattr(F, "_search", none)
    q = with_hand_at(F, "left", P)
    js = F.b["arms"]["left"]
    p, R = (v[0] for v in mover(F, q, js).at(mover(F, q, js).fk(np.array([[q[n] for n in js]])), "left_hand_palm_link", (0.0, 0.0, 0.0)))
    kw = dict(held={"left": ["/r/rod"]}, palm_w={"left": (R, p)})
    full, joints, *_ = go(F, q, "left", (P[0], P[1] - 0.20, P[2]), **kw)          # the rod's end is led 13 cm into the plate
    assert full is not None and full.Q is not None and full.goals and full.info["way"] == "part of it" and full.info["in_the_way"] == ["plate"], full and full.info
    x0 = np.array([q[n] for n in joints])
    assert np.abs(np.asarray(full.Q) - x0).max() < 0.05 and len(full.Q) == len(full.cum) >= 2 and not full.info.get("went_around")          # it stays where it is
    mv, sc = F.picture(js, q, ROOT, **kw)                    # 10 mm into its edge and no deeper is rubbing along: until the contact, as before
    lever = np.array([F.b["lever"][n] for n in js])
    for dy, deep in ((0.018, False), (0.060, True)):
        X, _seg = F._dense(mv, swing(np.array([q[n] for n in js]), solve(F, q, "left", (P[0], P[1] - dy, P[2]), js)[0]), lever)
        k = int(np.nonzero(sc.pairs(X)[:, sc.is_held].min((1, 2)) < 0.0)[0][0])
        assert F._runs_into(sc, X, k, sc.pairs(X[[0]])[0]) is deep, dy
    monkeypatch.setattr(AR, "SHUT_IN_M", 9.0)                # (whatever is met counts as met at once)
    empty, *_ = go(F, q, "left", (P[0], P[1] - 0.20, P[2] - 0.12))
    assert empty is None or empty.Q is None, empty and empty.info


# ------------------------------------------------------------------ arguments and words

class _Ses:
    def __init__(self, straight=False, push=None):
        self.go_straight, self.push_level = straight, push or {}


def test_straight_and_push_look_at_nothing(monkeypatch):
    monkeypatch.setenv(AR.ENV, "1")
    assert AW.look(_Ses(True), [], [], {}, None, None) is None and AW.look(_Ses(push={"left": 30}), [], [], {}, None, None) is None
    monkeypatch.setenv(AR.ENV, "0")
    assert AW.look(_Ses(), [], [], {}, None, None) is None and AW.fold(_Ses()) is None and AW.warm(_Ses()) is None


def test_the_words_of_an_outcome():
    done = lambda **k: dict({"control": "move", "status": "reached", "message": ""}, **k)  # noqa: E731
    went = AW.tell(done(), AR.Way({"in_the_way": ["wall"], "went_around": ["wall"], "extra_m": 0.21, "goal_inside": None}, np.zeros((2, 7)), np.zeros(2)))
    assert went["status"] == "reached" and went["message"] == "went around wall (+0.21 m)"
    inside = AW.tell(done(), AR.Way({"in_the_way": ["oven"], "goal_inside": {"part": "left_hand_palm_link", "thing": "oven", "depth_mm": 30}}, np.zeros((2, 7)), np.zeros(2), [("left", 0, 0)]))
    assert (inside["status"], inside["reason"]) == ("stopped", "goal_inside") and "30 mm inside oven; it stopped clear of it" in inside["message"]
    none = AW.tell(done(), AR.Way({"in_the_way": ["cage"], "goal_inside": None, "way": "part of it"}, np.zeros((2, 7)), np.zeros(2), [("left", 0, 0)]))
    assert (none["status"], none["reason"]) == ("stopped", "in_the_way") and "no way around was found" in none["message"]
    assert {"goal_inside", "in_the_way"} <= set(C.STOP_REASONS)


def test_the_model_reads_it_in_one_line():
    from rua.host2 import step_session as SS

    o = {"control": "move", "status": "stopped", "reason": "in_the_way", "in_the_way": ["cage"], "goal_inside": None, "message": "in the way: cage; no way around was found; it stopped clear of it"}
    assert SS._way(o) == "; in its way: cage; no way around was found: it stopped clear of it"
    assert "message" not in repr(SS.Outcome(o))


def test_the_path_argument():
    a = C.normalize({"control": "move", "hand": "left", "xyz": [0.5, 0.2, 1.0], "path": "straight"}) if hasattr(C, "normalize") else None
    assert a is None or a["path"] == "straight"
    assert "path" in C.FIELDS["move"] and "path" in C.FIELDS["move_both"] and "path" in C.FIELDS["tuck"] and "path" not in C.FIELDS["press"]
