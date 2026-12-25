"""HOST2_WALL_FREE=1: between which heights a vessel's own wall is free, which hand gets there, whether both hands have room at once: one at the cap, one at the wall."""
import math
import types

import numpy as np
import pytest

from rua.bodies._twohand import around as AR
from rua.bodies._twohand.roomshapes import RoomShapes
from rua.bodies.unitree_g1d_dex3 import around as AW
from rua.bodies.unitree_g1d_dex3 import both_hands as B
from rua.bodies.unitree_g1d_dex3 import closing as CL
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2.manual import OTHER_BODY_WORDS, body_neutral
from rua.skills import _facts as F
from rua.skills import _levels as LV
from rua.skills import _wall as WL
from rua.tests.test_talk_caps_1222 import scene

K = KM.Kin()


def test_the_wall_as_wide_as_at_its_widest():
    """a bottle: 80 mm of wall 56 mm across, then a shoulder; what holds it takes the lower 30"""
    zs = [0.001 * i for i in range(100)]
    r = [0.028 if z < 0.080 else 0.014 for z in zs]
    w = WL.barrel(zs, r, 0.030, 0.078)
    assert (round(w["lo"], 3), round(w["hi"], 3), w["wide"]) == (0.030, 0.078, 0.056)
    assert round(WL.barrel(zs, r, 0.030, 0.095)["hi"], 3) == 0.079                 # the shoulder is not its wall
    assert WL.barrel(zs, r, 0.072, 0.078) is None and WL.barrel(zs, [0.0] * 100, 0.0, 0.1) is None
    w = WL.barrel([0.0, 0.01, 0.02, 0.03, 0.04, 0.05], [0.03, 0.03, 0.02, 0.03, 0.03, 0.03], 0.0, 0.05)       # a waist in it: the longer stretch
    assert (w["lo"], w["hi"]) == (0.03, 0.05)


def test_the_outline_of_a_mesh():
    """a cone frustum: its radius falls with the height"""
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    P = np.concatenate([np.column_stack([0.02 * np.cos(a), 0.02 * np.sin(a), 0 * a]), np.column_stack([0.01 * np.cos(a), 0.01 * np.sin(a), 0 * a + 0.1])])
    E = [(i, i + 24) for i in range(24)]
    r = B.profile(P, E, [0.0, 0.05, 0.1, 0.2])
    assert np.allclose(r[:3], [0.02, 0.015, 0.01], atol=1e-6) and r[3] == 0.0


def test_the_rows_at_a_wall_stay_under_the_cap():
    """of each way and opening three to five heights, thumb and finger both on the wall, no digit on the cap"""
    q = WL.wall_rows(CL, LV, 0.90, 0.98, 0.03, (0.985, 1.0, 0.002))
    top = lambda rows: max(z for w, _p, _r, s, z in rows if (w, s) == ("palm sideways", "pinch"))                  # noqa: E731
    assert top(q) <= 0.985 - WL.edge(0.002) - 0.027 + 0.001 and top(WL.wall_rows(CL, LV, 0.90, 0.98, 0.03)) > top(q) + 0.015   # its upper finger ends 27 mm over the grip point
    assert q and {w for w, *_ in q} >= {"palm sideways"} and not any("straight down" in w for w, *_ in q)
    for w, p, r, s, z in q:
        far = CL.meets(s, 30.0, 400.0, tuple(CL.up_in_hand(p, r)))["rows"][0]
        assert not any(v and z + 1e-3 * max(v[0], v[2]) > 0.985 - WL.edge(0.002) and z + 1e-3 * min(v[0], v[2]) < 0.999 for v in far.values()), (w, s, z, far)
    z = sorted(z for w, _p, _r, s_, z in q if (w, s_) == ("palm sideways", "nip"))
    assert max(b - a for a, b in zip(z, z[1:])) <= 0.0021                                     # every 2 mm: which of them have room is asked of the hand


def test_of_the_heights_with_room_the_lowest_and_the_highest():
    c = [dict(hand="left", shape="nip", way="w", yaw=0, z=0.9 + 0.002 * i) for i in range(20)]
    ok = np.array([i >= 6 for i in range(20)])
    got = np.nonzero(B.thin(c, ok))[0].tolist()
    assert got[0] == 6 and got[-1] == 19 and len(got) == 5
    assert B.thin(c, np.zeros(20, bool)).sum() == 0 and B.thin(c[:1], np.array([True])).tolist() == [True]


def test_how_near_to_the_cap():
    """a round end of 8 mm: beside a cap no wider than the wall it may press up to its edge; 1 mm wider: 3.9 mm under it; 2 mm: 5.3; much wider: 8"""
    assert WL.edge(-0.001) == 0.0 and [round(1e3 * WL.edge(o), 1) for o in (0.001, 0.002, 0.02)] == [3.9, 5.3, 8.0]


# ---------------------------------------------------------------------------------------------------------------- a robot and a bench, no simulator
def robot(rows, bodies, frames):
    z = object.__new__(SM.Session)
    z.K, z.names = K, [n for n, j in K.joints.items() if j["type"] != "fixed"]
    z.J = {n: i for i, n in enumerate(z.names)}
    z.lo, z.hi = (np.array([K.joints[n][k] for n in z.names]) for k in ("lo", "hi"))
    free = z.lo >= z.hi
    z.lo[free], z.hi[free] = -1e3, 1e3
    z.arm = {x: [f"{x}_{j}" for j in S.ARM_JOINT_SUFFIXES] for x in SM.SIDES}
    z.torso = list(S.COLUMN_JOINTS) + [S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
    z.palm, z.M = {x: f"{x}_hand_palm_link" for x in SM.SIDES}, {x: np.array(S.PALM_IN_HAND[x]) for x in SM.SIDES}
    z.grasp_local, z.dt, z.speed_cap, z.log = np.array([S.GRASP_X_M, 0, 0]), 1 / 120, None, lambda *a: None
    z.RA, z.oA, z.root_R, z.root_p, z.RAc, z.pAc = np.eye(3), np.zeros(3), np.eye(3), np.zeros(3), np.eye(3), np.zeros(3)
    z.shape, z.objects, z.push_level, z.go_straight = {x: "open" for x in SM.SIDES}, {}, {}, False
    z._name = lambda p: str(p).rsplit("/", 1)[-1]
    z.gripped, z.on_fixed, z.held_loads = lambda x: None, lambda x: False, lambda: []
    z.q = np.zeros(len(z.names))
    z.q[[z.J[n] for n in S.COLUMN_JOINTS]] = 0.10
    for x in SM.SIDES:
        z.q[[z.J[n] for n in z.arm[x]]] = S.TUCKED_ARM_RAD[x]
    z.tgt = z.q.copy()
    z.hand_pose = lambda x, local=None: z._model_pose(z.qdict(), x, z.grasp_local if local is None else local)[:2]
    T, _ = K.fk(z.qdict())
    pts = [T[n][1][:2] for n in T if "Wheel_Link" in n]
    z.model_margin = lambda q, loads=True: SM.support_margin(pts, K.com(K.fk(q)[0], [])[0][:2])
    room = RoomShapes.of_rows(rows, bodies, frames)
    z._finder = AR.Finder(AW.body_of(K, KM.ROOT), lambda: room, name=z._name, log=z.log)
    return z


BENCH, X, Y = 0.90, 0.55, 0.0


def _stand(wide, tall, cap, more=()):
    """a round vessel with its cap on a bench in front of the robot: (session, the cap's scene, paths)"""
    r, (cw, ch) = 0.5 * wide, cap
    at = lambda x, y, zz: (np.eye(3), np.array([x, y, zz]))                                          # noqa: E731
    box = lambda h: ("Cube", {"a": 1.0, "axis": 2, "r": 0.0, "h": 0.0}, np.diag([*h, 1.0]))                # noqa: E731
    rows = [("/w/bench", 0, *box((0.35, 0.7, 0.02))), ("/w/vial", 1, "Cylinder", {"axis": 2, "r": r, "h": tall / 2, "a": 0.0}, np.eye(4)),
            ("/w/vial_cap", 2, "Cylinder", {"axis": 2, "r": cw / 2, "h": ch / 2, "a": 0.0}, np.eye(4))]
    bodies, frames = ["/w/bench", "/w/vial", "/w/vial_cap"], [at(0.75, 0.0, BENCH - 0.02), at(X, Y, BENCH + tall / 2), at(X, Y, BENCH + tall + ch / 2)]
    for i, (path, half, p) in enumerate(more):
        rows.append((path, 3 + i, *box(half)))
        bodies.append(path)
        frames.append(at(*p))
    return robot(rows, bodies, frames), dict(scene(cw, ch, True, lambda d: BENCH, z=BENCH + tall)), ("/w/vial", "/w/vial_cap")


@pytest.fixture(scope="module")
def tall_bottle():
    z, k, paths = _stand(0.056, 0.170, (0.058, 0.027))
    wall = dict(lo=BENCH, hi=BENCH + 0.165, wide=0.056, holder=None)
    return z, k, paths, wall, WL.ask(CL, B, z, k, wall, (X, Y), paths, 600.0)


def _said(name, r, wall, k, on=True):
    return WL.text(name, dict(r, wall_is=wall, k=k, xy=[X, Y], cap_on=on))


def test_both_hands_at_a_tall_bottle(tall_bottle):
    """170 mm of wall under the cap: one hand low on it, the other on the cap, both at once"""
    z, k, paths, wall, r = tall_bottle
    assert r["pairs"], {q: r[q] for q in ("tried", "met", "asked", "why", "cut", "cap", "wall") if q in r}
    i, j, gap, deg, _first = r["pairs"][0]
    a, b = r["cap_places"][i], r["wall_places"][j]
    assert a["hand"] != b["hand"] and gap >= 0.0 and deg > 0
    assert BENCH < b["z"] < a["z"]
    s = _said("bottle", r, wall, k)
    assert "own wall is free from z 0.900 (its foot) to 1.065, 56 mm across" in s and "there is room, and the planner finds a way for each from here" in s, s
    assert s.count("xyz [0.550, 0.000, ") == 2 and s.count("yaw_deg ") == s.count("pitch_deg ") == s.count("roll_deg ") == 2                      # in move()'s own words
    assert body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []
    assert not any(w in s.lower() for w in ("hold it", "should", "must", "use the", "better", "first grip"))                                   # a fact, no advice


def test_the_pair_is_one_two_moves_bring_about(tall_bottle):
    """the joints of the pair: both hands where they were asked, by the model alone"""
    z, k, paths, wall, r = tall_bottle
    i, j, _g, _t, first = r["pairs"][0]
    a, b = r["cap_places"][i], r["wall_places"][j]
    q, why = B.two_moves(z, *((b, a) if first == "wall" else (a, b)), paths)
    assert why == "" and q is not None
    for c in (a, b):
        p, R = z._model_pose(q, c["hand"], z.grasp_local)[:2]
        assert np.linalg.norm(p - np.asarray(c["p"])) < 0.008, (c["hand"], p, c["p"])


def test_one_full_pose_of_each_hand_at_the_cap(tall_bottle, monkeypatch):
    """cap_hands: what the last line of an uncap may name: the grip point on the cap's axis, the turn, the opening; the hand has room there and the arm gets it there"""
    z, k, paths, _wall, _r = tall_bottle
    monkeypatch.setattr(LV, "_scene", lambda s_, d_: k)
    monkeypatch.setattr(WL, "body", lambda s_: B)
    monkeypatch.setattr(F, "closing", lambda s_: CL)
    monkeypatch.setattr(F, "at", lambda s_, p: [float(x) for x in p])
    monkeypatch.setattr(z, "_name", lambda p: str(p).rsplit("/", 1)[-1], raising=False)
    q = WL.cap_hands(types.SimpleNamespace(bs=z), {"n": "vial", "cap": {"lo": (X, Y, k["lo"]), "hi": (X, Y, k["hi"])}})
    assert sorted(c["hand"] for c in q) == ["left", "right"]
    named = {w: {s: (a, b) for s, a, b in g} for w, g in LV.ways(CL, k)[0]}
    for c in q:
        assert c["xyz"][:2] == [X, Y] and any(c["shape"] in g and g[c["shape"]][0] - 1e-6 <= c["xyz"][2] <= g[c["shape"]][1] + 1e-6 for g in named.values()), c      # one of the heights the text names


def test_a_small_vial_takes_one_hand_after_the_other():
    """a 2 mL vial (24 mm of wall, 11.6 mm across): each hand gets to cap and wall, no two at once: the hands meet"""
    z, k, paths = _stand(0.0116, 0.0245, (0.012, 0.006))
    wall = dict(lo=BENCH, hi=BENCH + 0.024, wide=0.0116, holder=None)
    r = WL.ask(CL, B, z, dict(k, rim=k["lo"]), wall, (X, Y), paths, 600.0)
    assert r["cap"] and r["wall"] and not r["pairs"] and r["met"] == r["tried"] > 0
    s = _said("vial", r, wall, k)
    assert "the two hands meet in every one" in s and "One after the other each of them gets there" in s, s


def test_something_beside_it_takes_the_wall_away():
    """boxes 5 mm from the bottle all round up to the cap's edge: the cap has room for a hand, the wall has none"""
    e, h = 0.028 + 0.005 + 0.03, 0.085
    more = [("/w/a", (0.03, 0.09, h), (X + e, Y, BENCH + h)), ("/w/b", (0.03, 0.09, h), (X - e, Y, BENCH + h)), ("/w/c", (0.09, 0.03, h), (X, Y + e, BENCH + h)), ("/w/d", (0.09, 0.03, h), (X, Y - e, BENCH + h))]
    z, k, paths = _stand(0.056, 0.170, (0.058, 0.027), more)
    wall = dict(lo=BENCH, hi=BENCH + 0.165, wide=0.056, holder=None)
    r = WL.ask(CL, B, z, dict(k, level=lambda d: BENCH + 0.170), wall, (X, Y), paths, 600.0)
    assert not r["wall"] and not r["pairs"]
    assert "either hand nowhere." in _said("bottle", r, wall, k)


def test_words_without_a_wall_and_without_a_place():
    k = dict(lo=1.0, hi=1.01, wide=0.02)
    assert "less than 10 mm of it is free" in WL.text("v", dict(wall_is=None, k=k))
    r = dict(wall_is=dict(lo=0.9, hi=0.99, wide=0.02, holder="quant_rack"), k=k, xy=[0.5, 0.1], wall_places=[], cap_places=[], wall=[], cap=[], pairs=[], tried=0, met=0, least=None)
    s = WL.text("v", r)
    assert "from z 0.900 (the top of quant_rack) to 0.990, 20 mm across" in s and s.endswith("both press on it.")


# ---------------------------------------------------------------------------------------------------------------- where it is said
def test_off_nothing_is_asked(monkeypatch):
    monkeypatch.delenv("HOST2_WALL_FREE", raising=False)
    monkeypatch.setattr(WL, "look", lambda *a, **k: pytest.fail("asked"))
    assert WL.line(object(), "v", {}) is None
    monkeypatch.setenv("HOST2_WALL_FREE", "1")
    monkeypatch.setattr(WL, "look", lambda *a, **k: None)
    assert WL.line(object(), "v", {}) is None


def test_a_vessel_in_a_hand_or_leaning_has_no_such_line(monkeypatch):
    ses = types.SimpleNamespace(ad=types.SimpleNamespace(holding=lambda b, h: None, gripped=lambda b, h: "v" if h == "left" else None), bs=None)
    d = dict(n="v", cap=dict(on=True), held=False, tilt=0.0)
    monkeypatch.setattr(WL, "body", lambda s: pytest.fail("went on"))
    assert WL.scene(ses, d) is None                                                  # a hand is on it already
    assert WL.scene(ses, dict(d, tilt=20.0)) is None and WL.scene(ses, dict(d, held=True)) is None and WL.scene(ses, dict(d, cap=None)) is None


def _fake(monkeypatch, cap_z, on, held_by=None):
    """a 30 mm tube on x .55, 104 mm tall, foot at z .90, its cap's seat 102 mm over the foot, in a rack that reaches to .964"""
    d = dict(n="t", p=np.array([0.55, 0.1, 0.90]), axis=np.array([0.0, 0.0, 1.0]), base=np.array([0.55, 0.1, 0.90]), top=np.array([0.55, 0.1, 1.004]), r=0.015, h=0.104, held=False, tilt=0.0,
             cap=dict(on=on, r=0.017, h=0.014, p=np.array([0.55, 0.1, cap_z]), axis=np.array([0.0, 0.0, 1.0]), lo=np.array([0.55, 0.1, cap_z]), hi=np.array([0.55, 0.1, cap_z + 0.014])))
    seen, mod = [], types.SimpleNamespace(paths_of=lambda b, n: tuple(f"/w/{x}" for x in n), outline=lambda b, p, zs: seen.append(p) or [0.015 if 0.0 < z < 0.094 else 0.012 for z in zs])
    monkeypatch.setattr(WL, "body", lambda s_: mod)
    monkeypatch.setattr(F, "at", lambda s_, p: [float(x) for x in p])
    monkeypatch.setattr(F, "holder", lambda s_, n: held_by if n == "t_cap" else None)
    monkeypatch.setattr(F, "holder_top", lambda *a: {"name": "quant_rack", "z": 0.964})
    monkeypatch.setattr(LV, "_scene", lambda s_, d_: None)
    ses = types.SimpleNamespace(bs=None, inner=types.SimpleNamespace(P=lambda n: types.SimpleNamespace(cfg=types.SimpleNamespace(seat_pos=(0.0, 0.0, 0.102))), pose=lambda n: ((0, 0, 0), (0.0, 0.0, 0.0, 1.0))))
    return ses, d, seen


@pytest.mark.parametrize("on,cap_z", ((True, 1.002), (False, 0.905)))
def test_the_wall_between_rack_and_cap(monkeypatch, on, cap_z):
    """the same heights with the cap on and with the cap lying beside it: up to the shoulder at 94 mm, from the rack's top"""
    ses, d, seen = _fake(monkeypatch, cap_z, on)
    k, w, xy, _B = WL.scene(ses, d)
    assert seen == ["/w/t"] and (round(w["lo"], 3), round(w["hi"], 3), w["wide"], w["holder"]) == (0.965, 0.994, 0.030, "quant_rack")
    assert round(k["lo"], 3) == 1.002 and round(k["hi"], 3) == 1.016 and xy == [0.55, 0.1]
    assert k["level"](0.03) == 0.964 and k["stands_in"] == "quant_rack"


def test_a_vessel_in_a_holder_is_asked_only_once_it_turns_along(monkeypatch):
    ses, d, _seen = _fake(monkeypatch, 1.002, True)
    asked = []
    monkeypatch.setattr(WL, "held_place", lambda *_a: None)
    monkeypatch.setattr(F, "closing", lambda s_: None)
    monkeypatch.setattr(WL, "ask", lambda *a, **k: asked.append(1) or {})
    assert WL.look(ses, d) is None and not asked
    assert WL.look(ses, d, turns_along=True)["wall_is"]["holder"] == "quant_rack" and len(asked) == 1
    monkeypatch.setattr(F, "holder_top", lambda *a: None)                    # it stands free
    assert WL.look(ses, d)["k"]["stands_in"] is None and len(asked) == 2


def test_the_quick_table_never_calls_a_pair_apart_that_meets(tall_bottle):
    """least <= the exact gap <= most, for places at the cap and on the wall as they come"""
    z, k, paths, wall, r = tall_bottle
    cap, wal = r["cap_places"], r["wall_places"]
    A, rng = B.Apart(z, cap, wal, (X, Y)), np.random.default_rng(0)
    ii = [int(i) for i in rng.permutation([i for i, c in enumerate(cap) if c["hand"] == "right"])[:12]]
    jj = [int(j) for j in rng.permutation([j for j, c in enumerate(wal) if c["hand"] == "left"])[:12]]
    low, high = A.table(ii, jj)
    for a, i in enumerate(ii):
        for b, j in enumerate(jj):
            W = B._put(A.balls(wal[j], 1.0), B._palm(z, wal[j]))
            exact = min(B.between(B._put(A.balls(cap[i], u), B._palm(z, cap[i])), W) for u in (0.0, 1.0))
            assert abs(A.gap(i, j) - exact) < 1e-5 and low[a, b] - 1e-6 <= exact <= high[a, b] + 1e-6


def test_the_facts_of_uncap_and_recap_ask_for_it():
    from pathlib import Path
    s = Path(F.__file__).read_text().split("def cap(sess, ctx, cls):")[1].split("\ndef ")[0]      # (the file: F.cap itself may be wrapped by another switch's module)
    assert "safe(L, WL.line, sess, cid, d)" in s
    import importlib.util
    has = importlib.util.find_spec("rua.bodies.unitree_h2plus.both_hands") is not None                  # (an earlier check has written one for the other body)
    assert (WL.body(types.SimpleNamespace(ad=types.SimpleNamespace(name="unitree_h2plus"), bs=None)) is not None) == has


def test_what_was_not_followed_is_not_said_to_fail():
    """12-23, offline count: three recaps of a 15 mL tube ended on the clock with 0 of 1846 pairs followed, and the line said that one hand does not get there in all of them"""
    wall = {"lo": 0.92, "hi": 1.01, "wide": 0.017, "foot": 0.90, "holder": None}
    pl = [{"hand": h, "shape": "nip", "z": 0.99, "ypr": (0.0, 0.0, 0.0)} for h in ("left", "right")]
    r = {"wall_is": wall, "k": {"lo": 1.012}, "xy": (0.4, 0.1), "wall_places": pl, "cap_places": pl, "wall": [0, 1], "cap": [0, 1], "pairs": [], "tried": 11820, "met": 9974, "apart": 1846, "least": 0.0231, "asked": 0, "looked": 144, "cut": True}
    s = WL.text("tube", r)
    assert "open: of 11820 pairs" in s and "the 144 with the most room were looked at, and in none does each hand by itself get to its place; the rest was not asked" in s and "does not get there" not in s, s
    s = WL.text("tube", dict(r, asked=6))
    assert "not found: " in s and "the 6 followed to the end fail" in s and "the rest was not asked" in s, s
    s = WL.text("tube", dict(r, asked=6, cut=False))
    assert " no: of 11820" in s and "the 6 followed to the end fail" in s and "not asked" not in s, s
    s = WL.text("tube", dict(r, cut=False))
    assert "there is none in which each hand by itself gets to its place" in s, s
    s = WL.text("tube", dict(r, met=11820, apart=0, least=-0.0084))
    assert "no, in none of 11820 pairs of places asked, the two hands meet in every one (in the best by 8 mm)" in s, s
