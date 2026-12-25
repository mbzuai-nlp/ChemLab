"""CPU microbenchmarks of the host's activity selection, with synthetic poses.

Run from repo root with the lab Python: python -B -m rua.host2.diag.bench_activity
The slot timing includes the actual SlotAttach rule. Cap timings measure the
per-physics-step idle reads and per-env-step full hand refresh separately.
No simulator, task rollout, contact solver or synthetic speedup extrapolation.
"""
from __future__ import annotations

import contextlib
import json
import os
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np

from rua.host2 import activity, scene, session
from rua.tests import test_rest_skip_1219 as lab
from rua.tests.test_activity_1221 import Hands, readers, snapshot


def paired(off, on, steps, cases):
    times = {case: [[], []] for case in cases}
    for n in range(-4, steps):
        for i in ((0, 1) if n % 2 else (1, 0)):
            for case, us in (off, on)[i](n):
                if n >= 0:
                    times[case][i].append(us)
    out = {}
    for k, (a, b) in times.items():
        old, new = statistics.mean(a), statistics.mean(b)
        out[k] = dict(off_us=round(old, 2), on_us=round(new, 2),
                      saved_pct=round(100 * (1 - new / old), 1), samples=len(a))
    return out


def caps(count, steps, distinct=False):
    rng = np.random.default_rng(7)
    positions = rng.uniform([-5., 1.6, .9], [5., 4., 1.1], (count, 3))
    positions[0] = [0., 0., 1.]
    clock, ad = SimpleNamespace(n=0), Hands()
    groups = [readers(ad, positions, clock, index) for index in (None, activity.CapActivity(.30))]
    if distinct:
        for a, b in zip(*groups):
            R = session._rot(rng.normal(size=3), .03)
            a.seat_fn = b.seat_fn = lambda R=R: (R[:, 2], R[:, 0])
    def run(chs):
        def step(n):
            clock.n = n
            ad.p[0, 0] = .8*np.sin(.02*n)
            ad.R = session._rot(np.array([0., 0., 1.]), .005*n)
            start = time.perf_counter_ns()
            for c in chs:
                c.idle_update()
            yield "idle", (time.perf_counter_ns()-start)/1000.
            if n % 10 == 0:
                start = time.perf_counter_ns()
                for c in chs:
                    c.update()
                yield "refresh", (time.perf_counter_ns()-start)/1000.
        return step
    out = paired(*map(run, groups), steps, ("idle", "refresh"))
    assert all(snapshot(a) == snapshot(b) for a, b in zip(*groups))
    return out


def slots(A, count, moving, steps):
    import torch
    from unittest.mock import patch

    def world(on):
        env, _, _, rules = lab._slot_world(A, 1)
        cfg = rules[0].cfg
        names = [f"obj{i}" for i in range(count)]
        cfg.objects = {name: dict(base_offset_m=.02, height_m=.1) for name in names}
        objs = [lab._Body([i*.07, 2., 1.02], 1) for i in range(count)]
        for name, obj in zip(names, objs):
            env.scene[name] = obj
            obj.semantic_list.append(lab._Hold(obj, 1))
        rule = A.SlotAttach(env, cfg, rules[0].parent_asset, "bench")
        rule.init()
        obj = session.TwoHandSession.__new__(session.TwoHandSession)
        obj.ad, obj.proxy, obj.bs = Hands(), SimpleNamespace(n=0), object()
        obj.inner, obj.bridges = SimpleNamespace(env=env), {}
        with patch.object(scene, "semantics_of", return_value=[rule]), patch.dict(os.environ, HOST2_ASSET_SLEEP=str(on)):
            obj._bridge_slots()
        def step(n):
            obj.proxy.n = n
            for b in objs[:moving]:
                b.pose[0, 1] += .002
                b.vel[0, 0] = .01 if n % 2 else 0.
            start = time.perf_counter_ns()
            rule.step()
            yield "slot", (time.perf_counter_ns()-start)/1000.
        return step, rule
    (off, a), (on, b) = world(0), world(1)
    out = paired(off, on, steps, ("slot",))
    assert all(torch.equal(getattr(a, k), getattr(b, k)) for k in lab.SLOT_KEYS if torch.is_tensor(getattr(a, k)))
    return out["slot"]


class FreshHands(Hands):
    """As the bodies' adapters: every read gives a new array (the fixture's own gives a view of the array the script moves)."""

    def grasp_w(self, bs, hand):
        return super().grasp_w(bs, hand).copy()

    def grasp_pose_w(self, bs, hand):
        return self.grasp_w(bs, hand), self.R.copy(), self.R[:, 0].copy()


def cap_world(C, RS, count, distinct, sleep, defer):
    """94-cap style fixture: full ScrewCap.step and the real host hand bridge; only rigid body data is synthetic.
    -> (step generator, final snapshot, session)."""
    from unittest.mock import patch

    GF, CL = lab._emb()

    def world():
        env, sems = lab._env(1), []
        for i in range(count):
            pos = [float(i % 12) * .3, 2. + (i // 12) * .4, 1.]
            cont, cap = lab._Body(pos, 1), lab._Body([*pos[:2], 1.1], 1)
            if distinct:
                a = .01 * i
                cont.pose[0, 4] = cap.pose[0, 4] = float(np.sin(a))
                cont.pose[0, 6] = cap.pose[0, 6] = float(np.cos(a))
            hold = lab._Hold(cont, 1)
            cont.semantic_list.append(hold)
            name = f"jar{i}"
            env.scene[name], env.scene[name + "_cap"] = cont, cap
            predicates = env.semantic_manager.full_semantic_predicates
            predicates[name + "/GraspAttach"] = hold
            cfg = C.ScrewCapCfg()
            cfg.cap, cfg.seat_pos, cfg.verbose = name + "_cap", (0., 0., .1), False
            sem = C.ScrewCap(env, cfg, cont, name + "/ScrewCap")
            sem.init()
            predicates[sem.name] = sem
            CL._no_write_at_rest(sem, env, None)
            sems.append(sem)
        assert GF.gate_caps(env) == count
        assert RS.install_caps(env, sems)["wrapped_now"] == count
        obj = session.TwoHandSession.__new__(session.TwoHandSession)
        obj.ad, obj.proxy, obj.bs = FreshHands(), SimpleNamespace(n=0), object()
        obj.inner, obj.bridges = SimpleNamespace(env=env), {}
        with patch.object(scene, "semantics_of", return_value=sems), \
                patch.dict(os.environ, HOST2_ASSET_SLEEP=str(sleep), HOST2_CAP_DEFER=str(defer)):
            obj._bridge_caps()
        def step(n):
            obj.proxy.n = n * 10
            obj.ad.p[0, 0] = .05*n
            obj.ad.R = session._rot(np.array([0., 0., 1.]), .012*n)
            start = time.perf_counter_ns()
            for sem in sems:
                sem.step()
            yield "cap_rule", (time.perf_counter_ns()-start)/1000.
        def final():
            return [(snapshot(ch), [lab._bits(getattr(s, k)) for k in lab.CAP_KEYS], s._cap.writes)
                    for s, ch, _ in obj._cap_saved]
        return step, final, obj
    return world()


def cap_rules(C, RS, count, steps, distinct, off=(0, 0), on=(1, 0)):
    """Paired timing of two (asset_sleep, cap_defer) settings; the end states are compared after the owed reads are made."""
    (f0, a, o0), (f1, b, o1) = cap_world(C, RS, count, distinct, *off), cap_world(C, RS, count, distinct, *on)
    result = paired(f0, f1, steps, ("cap_rule",))
    for o in (o0, o1):
        if getattr(o, "cap_defer", None) is not None:
            o.cap_defer.flush_all()
    assert a() == b()
    return result["cap_rule"]


def main():
    A, C, RS = lab._lab(lab.NEW, "lab_rs_bench")
    RS.set_mode("on")
    session.CapHand.TURN_MEMO = True
    results = {"lab_build": lab.NEW, "timing": "paired mean, CPU, synthetic poses, microseconds per pass",
               "caps_94": caps(94, 400), "caps_94_distinct_axes": caps(94, 400, True), "caps_376": caps(376, 200)}
    results["cap_rule_94"] = cap_rules(C, RS, 94, 45, False)
    results["cap_rule_94_distinct_axes"] = cap_rules(C, RS, 94, 45, True)
    # cap_defer (capdefer.py): against the row above's "on" (asset_sleep on), and against everything of 12-21 off
    results["cap_rule_94_defer"] = cap_rules(C, RS, 94, 45, False, (1, 0), (1, 1))
    results["cap_rule_94_distinct_axes_defer"] = cap_rules(C, RS, 94, 45, True, (1, 0), (1, 1))
    results["cap_rule_94_distinct_axes_both"] = cap_rules(C, RS, 94, 45, True, (0, 0), (1, 1))
    results["cap_rule_376_distinct_axes_both"] = cap_rules(C, RS, 376, 20, True, (0, 0), (1, 1))
    for n, moving in ((8, 0), (160, 0), (160, 12), (160, 40)):
        results[f"slot_{n}_moving_{moving}"] = slots(A, n, moving, 80)
    results["counters"] = activity.report()
    from rua.host2 import capdefer

    results["cap_defer_counters"] = capdefer.report()
    return results


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        results = main()
    print(json.dumps(results, indent=2))
