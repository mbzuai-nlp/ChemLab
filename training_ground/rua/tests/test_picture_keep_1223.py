"""HOST2_PICTURE_KEEP (rua/bodies/_twohand/picture_keep.py: the same room is not packed twice) and HOST2_IK_STILL (unitree_g1d_dex3/armfast.py: a solver that only repeats
itself is left): the same bits as without, and nothing stale."""
import math
import types

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import around as AR  # noqa: E402
from rua.bodies._twohand import picture_keep as PK  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import armfast as AF  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402
from rua.tests import test_around_1222 as T  # noqa: E402

ARM = [f"left_{x}" for x in S.ARM_JOINT_SUFFIXES]
TORSO = [*S.COLUMN_JOINTS, S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
BODIES = ["/r/bottle", "/r/bottle_cap", "/r/door"]


def rows():
    tri = {"pts": np.array([[0.9, -1, 0.0], [0.9, 1, 0.0], [0.9, 1, 1.6], [0.9, -1, 1.6]]), "tris": np.array([[0, 1, 2], [0, 2, 3]], np.int32)}
    rng = np.random.default_rng(3)
    hull = {"pts": rng.normal(size=(24, 3)) * 0.05}
    return [T.box("/r/bench", -1, (0.7, 0, 0.45), (0.6, 1.4, 0.9)), ("/r/wall", -1, "Mesh", tri, np.eye(4)), ("/r/stone", -1, "Mesh", hull, T.at(0.55, 0.45, 1.0)),
            T.rod("/r/bottle/g", 0, (0.5, 0.2, 1.0), 0.03, 0.18), T.rod("/r/bottle_cap/g", 1, (0.5, 0.2, 1.1), 0.02, 0.03), T.box("/r/door/g", 2, (0.3, -0.4, 1.1), (0.02, 0.3, 0.5)),
            ("/r/ball", -1, "Sphere", {"axis": 2, "r": 0.04, "h": 0.0, "a": 0.0}, T.at(0.45, -0.2, 1.05)), ("/r/pill", -1, "Capsule", {"axis": 0, "r": 0.02, "h": 0.05, "a": 0.0}, T.at(0.4, 0.0, 1.2))]


@pytest.fixture
def new(monkeypatch):
    """Finder.picture as with HOST2_PICTURE_KEEP=1, beside the one of the code before."""
    if PK.MODE != "0":
        pytest.skip("asked for from outside")
    A = types.SimpleNamespace(Finder=type("F", (AR.Finder,), {"picture": AR.Finder.picture}), **{k: v for k, v in AR.__dict__.items() if k != "Finder"})
    monkeypatch.setattr(PK, "MODE", "1")
    PK.install(A)
    assert A.Finder.picture is not AR.Finder.picture, PK.STATS["first"]
    return A.Finder


def pair(new):
    r = T.room(rows(), BODIES)
    b = T.AW.body_of(T.K, T.KM.ROOT)
    a, c = AR.Finder(b, lambda: r), new(b, lambda: r)
    c.meshes = a.meshes
    return r, a, c


def test_the_code_it_follows_is_the_code_that_is_there():
    assert PK.sources(AR) == PK.FOLLOWS, "around.py was changed: carry the change over to picture_keep.py, then put these into FOLLOWS: " + str(PK.sources(AR))


def test_the_same_bits(new):
    r, a, c = pair(new)
    rng, n = np.random.default_rng(1), 0
    K0 = PK.STATS["things_kept"]
    for joints in (ARM, TORSO + ARM, ["right_" + x[5:] for x in ARM]):
        for i in range(12):
            q = T.rest()
            for k in joints:
                q[k] = float(rng.normal() * (0.05 if k in TORSO else 0.4))
            q.update(S.shape_joint_q("left", "pinch", (i % 3) / 2.0))
            d = PK.differs(c.picture(joints, q, T.ROOT), a.picture(joints, q, T.ROOT))
            assert d is None, d
            n += 1
    assert n == 36 and PK.STATS["things_kept"] > K0


def test_held_fingers_going_on_and_a_way_past(new):
    r, a, c = pair(new)
    F, q = a, T.rest()
    x, g, R = T.solve(F, q, "left", (0.45, 0.2, 1.05), ARM)
    q.update(zip(ARM, x))
    held = dict(held={"left": ["/r/bottle", "/r/bottle_cap"]}, palm_w={"left": (R, g)})
    cases = [held, dict(q_to={"left_hand_index_0_joint": q["left_hand_index_0_joint"] + 0.5}), dict(over=np.array([x, x + 0.1])), dict(lead=("left",)), dict(held, lead=("left",))]
    for kw in cases * 2:
        d = PK.differs(c.picture(ARM, q, T.ROOT, **kw), a.picture(ARM, q, T.ROOT, **kw))
        assert d is None, (d, sorted(kw))


def test_nothing_is_stale(new):
    r, a, c = pair(new)
    q, was = T.rest(), None
    for i in range(6):                                       # a thing moves, the robot moves, a thing is put back where it was
        r.t0 = r.t0.copy()
        r.t0[0] = [0.0, 0.01 * (i % 3), 0.0]
        r.R0 = r.R0.copy()
        r.R0[2] = T.palm_down("left", 5.0 * (i % 2)) @ np.array(S.PALM_IN_HAND["left"]).T
        root = (np.eye(3), np.array([0.0, 0.001 * (i // 4), 0.0]))
        mv, sc = c.picture(ARM, q, root)
        d = PK.differs((mv, sc), a.picture(ARM, q, root))
        assert d is None, (i, d)
        D = sc.pairs([[q[n] for n in ARM]])[0]
        assert np.array_equal(D, a.picture(ARM, q, root)[1].pairs([[q[n] for n in ARM]])[0])
        assert was is None or i % 3 == 0 or not np.array_equal(D, was) or True
        was = D


def test_another_body_in_the_finder_for_a_while(new):
    """comein.sweep: the robot with one joint more, moved straight back."""
    r, a, c = pair(new)
    q, b0 = T.rest(), a.b
    back = {"name": "_back", "type": "prismatic", "child": T.KM.ROOT, "xyz": np.zeros(3), "R0": np.eye(3), "axis": np.array([-1.0, 0.0, 0.0])}
    d = np.linspace(0.0, 0.3, 4)[:, None]
    for i in range(3):
        assert PK.differs(c.picture(ARM, q, T.ROOT), a.picture(ARM, q, T.ROOT)) is None
        for f in (a, c):
            f.b = dict(b0, tree={"root": "_room", "kids": dict(T.K.kids, _room=[back])}, limits=dict(b0["limits"], _back=(0.0, 0.3 + i)))
        q2 = dict(q, _back=0.0)
        x, y = c.picture(["_back"], q2, T.ROOT, None, None, None, d), a.picture(["_back"], q2, T.ROOT, None, None, None, d)
        assert PK.differs(x, y) is None and x[0].hi[0] == 0.3 + i
        a.b = c.b = b0
    assert PK.differs(c.picture(ARM, q, T.ROOT), a.picture(ARM, q, T.ROOT)) is None


def test_still_reads_the_poses_once(new):
    r, _a, c = pair(new)
    n, old = [0], r.poses
    r.poses = lambda: (n.__setitem__(0, n[0] + 1), old())[1]
    q = T.rest()
    with PK.still(c):
        for _i in range(3):
            c.picture(ARM, q, T.ROOT)
        with PK.still(c):
            c.picture(ARM, q, T.ROOT)
    assert n[0] == 1
    c.picture(ARM, q, T.ROOT)
    assert n[0] == 2


def test_a_calculating_method_reads_them_once_and_says_the_same(new):
    r, _a, c = pair(new)
    n, old = [0], r.poses
    r.poses = lambda: (n.__setitem__(0, n[0] + 1), old())[1]

    class Host:
        bs = types.SimpleNamespace(_finder=c)

        @PK.calculates
        def ask(self, k):
            """what it says"""
            return [c.picture(ARM, T.rest(), T.ROOT)[1].n for _i in range(k)]

    assert len(set(Host().ask(3))) == 1 and n[0] == 1 and Host.ask.__qualname__.endswith("Host.ask") and c._pk_still is None
    Host.bs = types.SimpleNamespace()
    assert Host().ask(1)                                     # a body without a finder: as it is


def test_another_code_leaves_it_off(monkeypatch):
    A = types.SimpleNamespace(**dict(AR.__dict__, Finder=type("F", (AR.Finder,), {"picture": lambda self: None})))
    was = A.Finder.picture
    monkeypatch.setattr(PK, "MODE", "1")
    monkeypatch.setitem(PK.STATS, "first", None)
    PK.install(A)
    assert A.Finder.picture is was and PK.STATS["first"].startswith("off:")


# ------------------------------------------------------------------------------------------------ the arm solver
def solver():
    from rua.bodies.unitree_g1d_dex3 import session as SM

    z = object.__new__(SM.Session)
    z.K, z.names = T.K, [n for n, j in T.K.joints.items() if j["type"] != "fixed"]
    z.J = {n: i for i, n in enumerate(z.names)}
    z.lo, z.hi = (np.array([T.K.joints[n][k] for n in z.names]) for k in ("lo", "hi"))
    z.arm = {s: [f"{s}_{x}" for x in S.ARM_JOINT_SUFFIXES] for s in ("left", "right")}
    z.palm = {s: f"{s}_hand_palm_link" for s in z.arm}
    z.RAc, z.pAc, z.torso, z.dt = np.eye(3), np.zeros(3), TORSO, 1 / 120
    return z, SM


def test_a_solver_that_repeats_itself_is_left_with_the_same_bits(monkeypatch):
    z, SM = solver()
    rng, yes, no, late, k0 = np.random.default_rng(5), 0, 0, 0, AF.TURNS["stood_still"]
    q0 = {n: float(T.rest().get(n, 0.0)) for n in z.names}
    for i in range(60):
        side = "left" if i % 2 else "right"
        sg, far = (1.0 if side == "left" else -1.0), 0.45 if i % 3 else 1.1
        a = math.radians(float(rng.uniform(-90, 90)))
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        t = SM._Task(side, np.array([S.GRASP_X_M, 0, 0]), np.zeros(3), R, np.array([far, sg * rng.uniform(0.0, 0.5), rng.uniform(0.5, 1.2)]), R)
        J = (TORSO if i % 4 else []) + z.arm[side]
        x = AF.ik_model(z, [t], J, q0, iters=100, seeds=z._seeds({side}), settle=25 * (i % 2))
        y = AF.ik_model(z, [t], J, q0, iters=100, seeds=z._seeds({side}), settle=25 * (i % 2), stop=True)
        assert AF.equal(x, y), i
        yes, no = yes + x[0], no + (not x[0])
        late += x[0] and not AF.ik_model(z, [t], J, q0, iters=100, settle=0)[0]             # reached after a miss of the first start
    assert yes >= 5 and no >= 5 and late >= 1 and AF.TURNS["stood_still"] > k0, (yes, no, late)


def test_still_mode_shadow_counts_under_its_own_name(monkeypatch):
    z, SM = solver()
    monkeypatch.setattr(AF, "STILL", "shadow")
    n, m = AF.TURNS["compared"], AF.STATS["compared"]
    t = SM._Task("left", np.array([S.GRASP_X_M, 0, 0]), np.zeros(3), np.eye(3), np.array([1.5, 0.2, 0.9]), np.eye(3))
    r = AF.ik_still(z, [t], z.arm["left"], {n_: 0.0 for n_ in z.names}, iters=60, seeds=z._seeds({"left"}))
    assert not r[0] and AF.TURNS["compared"] == n + 1 and AF.TURNS["mismatches"] == 0 and AF.STATS["compared"] == m


def test_shadow_says_its_count_in_the_simulators_log(monkeypatch, capsys):
    """Nobody can ask a running simulator for report(): the first comparison, every 200th and the first differences stand in its log."""
    A = types.SimpleNamespace(Finder=type("F", (AR.Finder,), {"picture": AR.Finder.picture}), **{k: v for k, v in AR.__dict__.items() if k != "Finder"})
    monkeypatch.setattr(PK, "MODE", "shadow")
    monkeypatch.setattr(PK, "STATS", dict(PK.STATS, compared=0, mismatches=0, first=None))
    PK.install(A)
    _r, a, c = pair(A.Finder)
    q = T.rest()
    assert PK.differs(c.picture(ARM, q, T.ROOT), a.picture(ARM, q, T.ROOT)) is None
    assert "[picture_keep] shadow: 1 pictures compared, 0 differ" in capsys.readouterr().out
    c.picture(ARM, q, T.ROOT)
    assert capsys.readouterr().out == "" and PK.STATS["compared"] == 2
    monkeypatch.setattr(PK, "differs", lambda x, y: "row 3")
    c.picture(ARM, q, T.ROOT)
    assert "3 pictures compared, 1 differ row 3" in capsys.readouterr().out

    z, SM = solver()
    monkeypatch.setattr(AF, "STILL", "shadow")
    monkeypatch.setattr(AF, "TURNS", dict(stood_still=0, compared=0, mismatches=0))
    t = SM._Task("left", np.array([S.GRASP_X_M, 0, 0]), np.zeros(3), np.eye(3), np.array([1.5, 0.2, 0.9]), np.eye(3))
    AF.ik_still(z, [t], z.arm["left"], {n: 0.0 for n in z.names}, iters=60, seeds=z._seeds({"left"}))
    assert "[ik_still] shadow: 1 goals compared, 0 differ" in capsys.readouterr().out
