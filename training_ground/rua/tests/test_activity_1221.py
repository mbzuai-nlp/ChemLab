"""Host activity scheduling against the original bridge and the lab's own rules."""
import copy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rua.host2 import activity, bodies, fastpaths_rules, scene, session
from rua.tests import test_perf4_1220 as batch
from rua.tests import test_rest_skip_1219 as lab


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for setting in ("HOST2_FAST", "HOST2_FAST_SHADOW", "HOST2_ASSET_SLEEP"):
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.setattr(activity, "STATS", dict.fromkeys(activity.STATS, 0))
    original = set(sys.modules)
    monkeypatch.setattr(fastpaths_rules, "R4", copy.deepcopy(fastpaths_rules.R4))
    for key in ("moved_test", "slot_poses"):
        fastpaths_rules.R4[key] = dict.fromkeys(fastpaths_rules.R4[key], 0)
    monkeypatch.setattr(session.CapHand, "TURN_STATS", dict.fromkeys(session.CapHand.TURN_STATS, 0))
    monkeypatch.setattr(activity, "NOTES", [])
    monkeypatch.setattr(session.CapHand, "_HANDS", {})
    monkeypatch.setattr(session.CapHand, "TURN_MEMO", True)
    monkeypatch.setattr(session.CapHand, "HAND_MEMO", True)
    monkeypatch.setattr(session.CapHand, "NEAR_M", .30)
    yield
    activity._known.cache_clear()
    for k in set(sys.modules) - original:
        if k.startswith("lab_rs_"):
            del sys.modules[k]


class Hands(bodies.HandBody):
    HANDS = ("a", "b")
    physics_dt = 1/120

    def __init__(self):
        self.p = np.array([[0., 0., 1.], [0., 1., 1.]])
        self.R = np.eye(3)
        self.grip = None

    def grasp_w(self, bs, hand):
        return self.p[int(hand == "b")]

    def grasp_pose_w(self, bs, hand):
        return self.grasp_w(bs, hand), self.R, self.R[:, 0]

    def gripped(self, bs, hand):
        return self.grip if hand == "a" else None


def readers(ad, xyz, clock, index=None):
    bs = object()
    I = np.eye(3)
    out = []
    for i in range(len(xyz)):
        ch = session.CapHand(ad, bs, str(i), 0., lambda i=i: (xyz[i], I),
                             lambda: (I[:, 2], I[:, 0]), lambda: clock.n, ad.physics_dt)
        ch._activity = index
        out.append(ch)
    return out


def snapshot(ch):
    hist = [(k, st["theta"], st["Rlast"].tobytes()) for k, st in ch._h.items()]
    return (ch._n, ch.closed, ch.switched, ch.hand, ch.turn_rad, hist,
            *(a.tobytes() for a in (ch._g, ch.p, ch.v, ch.w, ch.E)))


@pytest.mark.parametrize("shadow", [False, True])
def test_grid_matches_every_read_and_history(shadow):
    rng = np.random.default_rng(118)
    xyz = rng.uniform([-3., -3., .8], [3., 3., 1.2], (35, 3))
    xyz[0] = (0., 0., 1.)
    xyz[1] = (-.6, -.6, 1.)
    clock, ad = SimpleNamespace(n=0), Hands()
    base = readers(ad, xyz, clock)
    index = activity.CapActivity(.30, shadow)
    live = readers(ad, xyz, clock, index)
    for n in range(121):
        clock.n = n
        ad.p = rng.uniform([-2., -2., .9], [2., 2., 1.1], (2, 3))
        ad.R = session._rot(rng.normal(size=3), .01*n)
        if n in (1, 2, 3):
            ad.p[0] = (.30 + (n-2)*1e-12, 0., 1.)
            ad.p[1] = (1., 1., 1.)
        if 5 <= n <= 9:
            ad.p[0] = (0., 0., 1.)
        ad.grip = "0" if 6 <= n <= 13 else None
        if n in (28, 55):
            # The live rule (or a direct read) moves a cap into a new cell
            # after another cap has already queried the grid in this step.
            xyz[11] = ad.p[1]
        for i, (old, new) in enumerate(zip(base, live)):
            if n % 10 == 0 or (n in (28, 55) and i == 11):
                old.update()
                new.update()
            old.idle_update()
            new.idle_update()
            assert snapshot(old) == snapshot(new), (n, i)
        if n in (1, 2, 3):
            assert (live[0]._n == n) == (n == 1)
        if 7 <= n <= 13:
            assert live[0].closed and live[0]._n == n
    assert activity.STATS["far_reads"] > 1000
    assert activity.STATS["shared_frames"] > 0
    assert activity.STATS["mismatches"] == 0
    assert bool(activity.STATS["compared"]) == shadow


def test_mode_and_bad_index_are_observable(monkeypatch):
    monkeypatch.setenv("HOST2_ASSET_SLEEP", "shadow")
    assert activity.mode() == "shadow"
    monkeypatch.setenv("HOST2_FAST", "0")
    assert activity.mode() == "off"
    monkeypatch.delenv("HOST2_FAST")
    monkeypatch.setenv("HOST2_FAST_SHADOW", "1")
    assert activity.mode() == "shadow"
    clock, index = SimpleNamespace(n=0), activity.CapActivity(.30, True)
    ch, = readers(Hands(), np.array([[0., 0., 1.]]), clock, index)
    ch.update()
    index.grid.clear()
    clock.n = 1
    ch.idle_update()
    assert ch._n == 1 and activity.STATS["mismatches"] == 1


@pytest.mark.parametrize("n,hold_only", [(1, False), (2, False), (1, True)])
@pytest.mark.parametrize("batched", [False, True])
def test_live_slot_bridge_vs_full_rule(n, hold_only, batched, monkeypatch, capsys):
    A, _, RS = lab._lab(lab.NEW, "lab_rs_activity")
    ad, clock = Hands(), SimpleNamespace(n=0)
    def run(setting, lab_mode):
        RS.set_mode(lab_mode)
        monkeypatch.setenv("HOST2_ASSET_SLEEP", setting)
        def before(t, rules):
            clock.n = t
            ad.grip = "item7" if t in (3, 4) else None
            if t == 0:
                if batched and setting != "0":
                    items = rules[0]._objects
                    raw = batch._FakeRaw(items + [r.parent_asset for r in rules], n)
                    batch._install(fastpaths_rules, A, RS, raw, lab_mode == "shadow")
                obj = session.TwoHandSession.__new__(session.TwoHandSession)
                obj.ad, obj.proxy, obj.bs = ad, clock, object()
                obj.inner, obj.bridges = SimpleNamespace(env=rules[0].env), {}
                monkeypatch.setattr(scene, "semantics_of", lambda env, kind: rules)
                obj._bridge_slots()
            if 22 <= t <= 45:
                # External motion far away, including values right at the rest threshold.
                b = rules[0]._objects[0]
                b.pose[:, 1] += .1
                b.vel[:, 0] = [0., .002, .003][t % 3]
            if t == 49:
                rules[0]._objects[0].pose[0, :3] = lab.torch.tensor([.1, .0, 1.02])
            if t == 77:
                # The item holds still while the slot moves to it.
                r = rules[0]
                r.slot_offset[0, 0, :2] = r._objects[1].pose[0, :2]
            if t == 78:
                rules[0].slot_offset.zero_()
        got, _ = lab._slot_run(A, n, grasp_hold_only=hold_only, before=before)
        return got, capsys.readouterr().out
    want = run("0", "off")
    for setting, lab_mode in (("1", "on"), ("shadow", "on"), ("1", "shadow")):
        got = run(setting, lab_mode)
        assert want == got, (setting, lab_mode)
        assert activity.STATS["slot_far"] and activity.STATS["slot_holds"]
        assert not activity.STATS["fallbacks"], activity.report()
    assert activity.STATS["compared"] and not activity.STATS["mismatches"]
    assert RS.STATS["compared"] and not RS.STATS["mismatches"], RS.report()
    if batched:
        assert activity.STATS["slot_raw"] > 0
    if batched:
        stats = fastpaths_rules.R4["moved_test"]
        assert stats["compared"] and stats["batched"] and not stats["mismatches"]


def test_arbitrary_axes_exact_rotation():
    rng = np.random.default_rng(993)
    for i in range(3000):
        v, k, ref = rng.normal(size=(3, 3))
        if i % 5 == 0:
            v = k.copy()
        assert np.float64(session._azimuth(v, k, ref)).tobytes() == np.float64(
            session._azimuth(v, k, ref, True)).tobytes()


def test_caps_through_build_and_session(monkeypatch):
    _, C, RS = lab._lab(lab.NEW, "lab_rs_cap_activity")
    RS.set_mode("on")
    def run(setting):
        monkeypatch.setenv("HOST2_ASSET_SLEEP", setting)
        env, cont, caps, sems, pins = lab._cap_world(C, 1, RS)
        obj = session.TwoHandSession.__new__(session.TwoHandSession)
        obj.ad, obj.bs, obj.proxy = Hands(), object(), SimpleNamespace(n=0)
        obj.inner, obj.bridges = SimpleNamespace(env=env), {}
        monkeypatch.setattr(scene, "semantics_of", lambda env, kind: sems)
        obj._bridge_caps()
        results = []
        for n in range(200):
            obj.proxy.n = n
            if n == 50:
                pins.add(("c1", 0))
            if n == 52:
                pins.clear()
            if n == 60:
                # An unrelated collision shifts both cap and container.
                cont[2].pose[:, 0] = caps[2].pose[:, 0] = -.15
                cont[2].pose[:, 3:7] = lab.torch.tensor([.1, .1, .7, .7])
            if n == 95:
                sems[4].set_value(SimpleNamespace(value={"action": "open"}, env_ids=None))
            if n == 123:
                sems[4].set_value(SimpleNamespace(value={"action": "close"}, env_ids=None))
            if n == 150:
                sems[2].reset(lab.torch.arange(1))
            obj.ad.p[0] = [0., 0., 1.1] if n < 100 else [n*.035 - 4.5, .02, 1.1]
            obj.ad.grip = "c0_cap" if 4 <= n < 80 else None
            obj.ad.R = session._rot(np.array([0., 0., 1.]), .08*n)
            for ch in obj.cap_hands.values():
                ch.idle_update()
            if n % 2 == 0:
                for sem in sems:
                    sem.step()
            results.append(([snapshot(ch) for ch in obj.cap_hands.values()],
                            [[lab._bits(getattr(s, k)) for k in lab.CAP_KEYS] for s in sems],
                            [(lab._bits(b.pose), lab._bits(b.vel), list(b.writes)) for b in cont+caps],
                            [list(c.permanent_wrench_composer.calls) for c in cont]))
        assert sems[0].opened.item() > 0
        obj._unbridge()
        assert all(ch._activity is None and ch._cell is None for ch in obj.cap_hands.values())
        return results
    reference = run("0")
    assert run("1") == reference
    assert run("shadow") == reference
    assert activity.STATS["far_reads"] and activity.STATS["shared_frames"]
    assert activity.STATS["compared"] and not activity.STATS["mismatches"]
