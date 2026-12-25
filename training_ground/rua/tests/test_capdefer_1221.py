"""Owed cap hand reads (rua/host2/capdefer.py) against the code before, on the lab build's own cap rule and rest skip."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rua.host2 import activity, capdefer, scene, session
from rua.host2.diag.bench_activity import FreshHands as Hands
from rua.tests import test_rest_skip_1219 as lab
from rua.tests.test_activity_1221 import snapshot

VISIBLE = tuple(k for k in lab.CAP_KEYS if k != "_last_yaw")     # _last_yaw of an idle cap: read by nothing until its reads are made


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for setting in ("HOST2_FAST", "HOST2_FAST_SHADOW", "HOST2_ASSET_SLEEP", "HOST2_CAP_DEFER"):
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.setattr(session.CapHand, "TRUE_TURN", False)      # its row would be the outermost step (line "steps_before")
    monkeypatch.setattr(capdefer, "STATS", dict.fromkeys(capdefer.STATS, 0))
    monkeypatch.setattr(capdefer, "NOTES", [])
    monkeypatch.setattr(activity, "STATS", dict.fromkeys(activity.STATS, 0))
    monkeypatch.setattr(activity, "NOTES", [])
    monkeypatch.setattr(session.CapHand, "TURN_STATS", dict.fromkeys(session.CapHand.TURN_STATS, 0))
    monkeypatch.setattr(session.CapHand, "_HANDS", {})
    monkeypatch.setattr(session.CapHand, "TURN_MEMO", True)
    monkeypatch.setattr(session.CapHand, "HAND_MEMO", True)
    monkeypatch.setattr(session.CapHand, "NEAR_M", .30)
    original = set(sys.modules)
    yield
    capdefer._known.cache_clear()
    activity._known.cache_clear()
    for k in set(sys.modules) - original:
        if k.startswith("lab_rs_"):
            del sys.modules[k]


def isolated_again(monkeypatch):
    monkeypatch.setattr(capdefer, "STATS", dict.fromkeys(capdefer.STATS, 0))
    monkeypatch.setattr(session.CapHand, "_HANDS", {})
    monkeypatch.setattr(session.CapHand, "TURN_MEMO", True)
    monkeypatch.setattr(session.CapHand, "HAND_MEMO", True)
    monkeypatch.setattr(session.CapHand, "NEAR_M", .30)


def _session(monkeypatch, env, sems):
    obj = session.TwoHandSession.__new__(session.TwoHandSession)
    obj.ad, obj.bs, obj.proxy = Hands(), object(), SimpleNamespace(n=0)
    if hasattr(env.scene, "_host2_rule_raw"):
        obj.proxy.env = env
        obj.proxy.fast = {"settings": {"idle_batch": env.scene.raw_mode}}
    obj.inner, obj.bridges = SimpleNamespace(env=env), {}
    monkeypatch.setattr(scene, "semantics_of", lambda env, kind: sems)
    obj._bridge_caps()
    return obj


def _run(monkeypatch, RS, C, defer, sleep="1", sync=lambda n: False, steps=200, twice=False, again=False):
    """The scripted scene of test_activity_1221 (a grip and unscrew, pins, a knocked container, API open / close, a reset, a hand
    sweeping past every cap).  -> per step: (what anything can read now, everything after the owed reads are made or None)."""
    monkeypatch.setenv("HOST2_CAP_DEFER", defer)
    monkeypatch.setenv("HOST2_ASSET_SLEEP", sleep)
    env, cont, caps, sems, pins = lab._cap_world(C, 1, RS)
    obj = _session(monkeypatch, env, sems)
    assert (obj.cap_defer is not None) == (defer != "0")
    out = []
    for n in range(steps):
        obj.proxy.n = n
        if n == 50:
            pins.add(("c1", 0))
        if n == 52:
            pins.clear()
        if n == 60:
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
            for _ in range(2 if twice else 1):
                for sem in sems:
                    sem.step()
        if again:                                                # the host's order: the idle read of a physics step comes at the
            for ch in obj.cap_hands.values():                    # step number the rule's pass before it had
                ch.idle_update()
        seen = ([[lab._bits(getattr(s, k)) for k in VISIBLE] + [s._grip is s.held and s.held is s._last_held] for s in sems],
                [(lab._bits(b.pose), lab._bits(b.vel), list(b.writes)) for b in cont + caps],
                [list(c.permanent_wrench_composer.calls) for c in cont],
                [ch.closed for ch in obj.cap_hands.values()])
        full = None
        if defer != "1" or sync(n):
            if obj.cap_defer is not None:
                obj.cap_defer.flush_all()
            full = ([snapshot(ch) for ch in obj.cap_hands.values()], [lab._bits(s._last_yaw) for s in sems])
        out.append((seen, full))
    assert sems[0].opened.item() > 0
    steps_before = [s.__dict__.get("step") for s in sems]
    obj._unbridge()
    assert obj.cap_defer is None and all(ch._defer is None and ch._owed is session._NOT_OWING for ch in obj.cap_hands.values())
    assert all(getattr(s.step, "_rest_skip", False) and not getattr(s.step, "_cap_defer", False) for s in sems)
    assert all(getattr(f, "_cap_defer", False) for f in steps_before) == (defer != "0")
    return out


def _same(got, ref):
    for n, ((seen, full), (seen0, full0)) in enumerate(zip(got, ref)):
        assert seen == seen0, n
        if full is not None:
            assert full == full0, n
    assert len(got) == len(ref)


@pytest.mark.parametrize("sleep", ["1", "0"])
def test_scripted_scene_equals_the_code_before(monkeypatch, sleep):
    _, C, RS = lab._lab(lab.NEW, "lab_rs_capdefer_" + sleep)
    RS.set_mode("on")
    ref = _run(monkeypatch, RS, C, "0", sleep)
    skipped0 = RS.STATS["cap_skipped"]
    for sync in (lambda n: n == 199, lambda n: n % 7 == 3, lambda n: n in (49, 59, 61, 94, 96, 149, 151), lambda n: True):
        k0 = dict(capdefer.STATS)
        s0 = RS.STATS["cap_skipped"]
        _same(_run(monkeypatch, RS, C, "1", sleep, sync), ref)
        assert RS.STATS["cap_skipped"] - s0 == skipped0          # the build's own counter: every idle answer counted as before
        assert capdefer.STATS["started"] > k0["started"] and capdefer.STATS["woken"] > k0["woken"]
        assert capdefer.STATS["mismatches"] == 0, capdefer.NOTES
    assert capdefer.STATS["replayed"] and capdefer.STATS["deferred"] > 500
    assert not any("not deferred" in s for s in capdefer.NOTES), capdefer.NOTES


def test_rule_asked_twice_in_one_physics_step(monkeypatch):
    _, C, RS = lab._lab(lab.NEW, "lab_rs_capdefer_twice")
    RS.set_mode("on")
    ref = _run(monkeypatch, RS, C, "0", twice=True)
    _same(_run(monkeypatch, RS, C, "1", sync=lambda n: n % 5 == 0, twice=True), ref)
    assert capdefer.STATS["deferred"] and not capdefer.STATS["mismatches"]


@pytest.mark.parametrize("raw_mode", ["1", "shadow"])
def test_batch_reads_wake_on_new_pose(monkeypatch, raw_mode):
    from rua.tests.test_perf4_1220 import _FakeRaw

    _, C, RS = lab._lab(lab.NEW, "lab_rs_cap_raw")
    RS.set_mode("on")
    ref = _run(monkeypatch, RS, C, "0")
    make = lab._cap_world

    def with_raw(*args):
        world = make(*args)
        env, cont, caps, _, _ = world
        env.scene._host2_rule_raw = _FakeRaw(cont + caps, 1)
        env.scene.raw_mode = raw_mode
        return world

    monkeypatch.setattr(lab, "_cap_world", with_raw)
    _same(_run(monkeypatch, RS, C, "1", sync=lambda n: n % 5 == 0), ref)
    assert capdefer.STATS["raw_checks"] > 0
    assert bool(capdefer.STATS["raw_compared"]) == (raw_mode == "shadow")
    assert capdefer.STATS["raw_mismatches"] == 0


def test_idle_read_at_the_step_of_the_rule_pass_does_not_wake(monkeypatch):
    """Seen in the room: before each physics step the hold code's idle read comes with the step number of the rule's pass
    before it; update() returns at once there, so the cap stays deferred."""
    _, C, RS = lab._lab(lab.NEW, "lab_rs_capdefer_again")
    RS.set_mode("on")
    ref = _run(monkeypatch, RS, C, "0", again=True)
    for sync in (lambda n: n == 199, lambda n: n % 7 == 3):
        _same(_run(monkeypatch, RS, C, "1", sync=sync, again=True), ref)
    assert capdefer.STATS["deferred"] > 2 * capdefer.STATS["woken"] and capdefer.STATS["replayed"] and not capdefer.STATS["mismatches"]
    monkeypatch.setattr(capdefer, "STATS", dict.fromkeys(capdefer.STATS, 0))
    _same(_run(monkeypatch, RS, C, "shadow", again=True), ref)
    assert capdefer.STATS["compared"] > 50 and capdefer.STATS["deferred"] > 100 and not capdefer.STATS["mismatches"]


def test_proof_mode_compares_and_keeps_the_code_before(monkeypatch):
    _, C, RS = lab._lab(lab.NEW, "lab_rs_capdefer_shadow")
    RS.set_mode("on")
    ref = _run(monkeypatch, RS, C, "0")
    _same(_run(monkeypatch, RS, C, "shadow"), ref)
    assert capdefer.STATS["compared"] > 50 and capdefer.STATS["deferred"] > 100
    assert capdefer.STATS["mismatches"] == 0, capdefer.NOTES
    # a wrong kept hand is seen: the copy's replay no longer equals the code before
    real = capdefer.CapDefer._entry

    def bent(self, n, ch):
        names = real(self, n, ch)
        if n in self.log and n > 20:
            e = self.log[n]
            for k in list(e):
                if isinstance(k, tuple) and k[0] == "grasp_pose_w":
                    p, R, ax = e[k]
                    e[k] = (p, R @ session._rot(np.array([0., 0., 1.]), 1e-9), ax)
        return names

    monkeypatch.setattr(capdefer.CapDefer, "_entry", bent)
    _same(_run(monkeypatch, RS, C, "shadow"), ref)             # the code before is the one kept
    assert capdefer.STATS["mismatches"] > 0


def test_off_on_another_build_and_without_the_settings(monkeypatch):
    _, C, RS = lab._lab(lab.NEW, "lab_rs_capdefer_other")
    RS.set_mode("on")
    env, cont, caps, sems, pins = lab._cap_world(C, 1, RS)
    monkeypatch.setitem(capdefer._KNOWN, "caps.py", "0" * 64)
    capdefer._known.cache_clear()
    obj = _session(monkeypatch, env, sems)
    assert obj.cap_defer is None and obj.bridges["cap_defer"] == "off"
    assert not any(getattr(s.step, "_cap_defer", False) for s in sems)
    obj._unbridge()
    monkeypatch.undo()
    capdefer._known.cache_clear()
    for attr, value in (("TURN_MEMO", False), ("HAND_MEMO", False), ("NEAR_M", 0.0)):
        monkeypatch.setattr(session.CapHand, attr, value)
        monkeypatch.setattr(scene, "semantics_of", lambda env, kind: sems)
        obj = session.TwoHandSession.__new__(session.TwoHandSession)
        obj.ad, obj.bs, obj.proxy = Hands(), object(), SimpleNamespace(n=0)
        obj.inner, obj.bridges = SimpleNamespace(env=env), {}
        obj._bridge_caps()
        assert obj.cap_defer is None, attr
        obj._unbridge()
        monkeypatch.undo()


def test_many_resting_caps_are_not_read(monkeypatch):
    """94 caps, a hand passing far from all of them: after the first step no hand read is made, and the reads made at the end
    give the code before's state."""
    from rua.host2.diag import bench_activity as B

    monkeypatch.undo()                                          # (bench fixture: its own patches)
    isolated_again(monkeypatch)
    _, C, RS = lab._lab(lab.NEW, "lab_rs_capdefer_many")
    RS.set_mode("on")
    reads = {"n": 0}
    real = session.CapHand._read

    def counted(self, n, kept=None):
        reads["n"] += kept is None
        return real(self, n, kept)

    monkeypatch.setattr(session.CapHand, "_read", counted)
    finals = []
    for defer in ("0", "1"):
        reads["n"] = 0
        step, final, obj = B.cap_world(C, RS, 94, True, "1", defer)
        for n in range(1, 31):
            for _ in step(n):
                pass
        made = reads["n"]
        if obj.cap_defer is not None:
            obj.cap_defer.flush_all()
        finals.append(final())
        assert made == (94 * 30 if defer == "0" else 94), made
    assert finals[0] == finals[1]
    assert capdefer.STATS["deferred"] == 94 * 29 and capdefer.STATS["replayed"] == 94 * 29 and not capdefer.STATS["mismatches"]
