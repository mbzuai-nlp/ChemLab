"""Driver of the model-free lab-physics check (rua/physcheck): reset each task's start scene on an RUA host that serves the
/rua/x/phys/* routes (rua/isaac/host_phys.py), run settle / record / surface / joint-hold / drop on it, write one JSONL per test and a
summary.  See rua/physcheck/__init__.py for the command lines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rua.physcheck import scenes as SC  # noqa: E402
from rua.physcheck import verdict as V  # noqa: E402

BREAK_LADDER = (0.2, 0.5, 1, 2, 3, 4, 5, 6, 6.5, 7, 8, 10, 12, 15, 20, 30, 50)   # N or N.m, 0.5 s each
TRACES_DEFAULT = Path(__file__).resolve().parents[1] / "results" / "1207_2000" / "hosts" / "traces_r3"


def scene_kind(task: str, traces=None) -> tuple:
    """What the host builds for `task` (robot_harness/envs/embodied/host.py build(): spawn = trace containers_touched, or the whole
    inventory when there is no world_trace_<task>.json or its containers_touched is empty) -> (kind, n_touched)."""
    tp = Path(traces or TRACES_DEFAULT) / f"world_trace_{task}.json"
    if not tp.exists():
        return "whole_inventory", None
    try:
        ct = json.loads(tp.read_text()).get("containers_touched") or {}
    except Exception:  # noqa: BLE001
        return "unknown", None
    return ("trace", len(ct)) if ct else ("whole_inventory", 0)


_GOLD = {}


def gold_slot_families(traces=None) -> dict:
    """{instrument:slot: {family: [[task, step_i, verb], ...]}} - which container family the gold trajectories place into each instrument
    slot (trace steps with an instrument to_location; the family from the trace's containers_touched)."""
    key = str(traces or TRACES_DEFAULT)
    if key in _GOLD:
        return _GOLD[key]
    M = {}
    for f in sorted(Path(key).glob("world_trace_*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            continue
        ct = d.get("containers_touched") or {}
        for st in d.get("trace") or []:
            tl = st.get("to_location")
            if not isinstance(tl, dict) or "instrument" not in tl:
                continue
            cid = st.get("holding_before") or ((st.get("args") or [None])[0])
            fam = (ct.get(cid) or {}).get("family") or str(cid).rstrip("0123456789").rstrip("_")
            M.setdefault(f"{tl['instrument']}:{tl.get('slot')}", {}).setdefault(fam, []).append([d.get("task"), st.get("i"), st.get("verb")])
    _GOLD[key] = M
    return M


def start_slot_families(traces=None) -> dict:
    """{instrument:slot: {family: n_tasks}} of the containers that START in an instrument slot."""
    key = ("start", str(traces or TRACES_DEFAULT))
    if key not in _GOLD:
        M = {}
        for f in sorted(Path(key[1]).glob("world_trace_*.json")):
            try:
                ct = json.loads(f.read_text()).get("containers_touched") or {}
            except Exception:  # noqa: BLE001
                continue
            for c, v in ct.items():
                l = (v or {}).get("location") or {}
                if "instrument" in l:
                    d = M.setdefault(f"{l['instrument']}:{l.get('slot')}", {})
                    fam = v.get("family") or _stem(c)
                    d[fam] = d.get(fam, 0) + 1
        _GOLD[key] = M
    return _GOLD[key]


def _stem(s: str) -> str:
    return str(s).rstrip("0123456789").rstrip("_")


def task_families(task: str, traces=None) -> dict:
    """{cid: family} from the task's own trace (containers_touched)."""
    tp = Path(traces or TRACES_DEFAULT) / f"world_trace_{task}.json"
    try:
        return {c: (v or {}).get("family") or _stem(c) for c, v in (json.loads(tp.read_text()).get("containers_touched") or {}).items()}
    except Exception:  # noqa: BLE001
        return {}


TESTS = ("build", "settle", "record", "surface", "joint", "drop", "slot", "cycle", "slide", "grip", "breakaway", "handset")
SLOT_KINDS = ("slot", "ring", "seat")
# guard slots 2-13; any FREE guard slot, except the named slots of other agents
# a slot held by a live host is refused by the guard anyway.
ALLOWED_SLOTS = set(range(2, 65)) - set(range(30, 38)) - set(range(48, 58))
FIX_AGENT_SLOTS = set(range(30, 34))
OUT_DEFAULT = REPO / "rua" / "results" / "1214_physsweep" / "dyn"


def call(url, route, body=None, timeout=3600.0):
    from rua.isaac.pool import call as _call

    return _call(url, route, body, timeout=timeout)


def inv_fingerprint(inv: dict) -> str:
    key = json.dumps({"i": inv.get("instruments"), "c": inv.get("containers"), "a": sorted(a["name"] for a in inv.get("articulations") or []),
                      "p": sorted(p["key"] for p in inv.get("places") or [])}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


class Sweep:
    def __init__(self, out_dir, *, tests=TESTS, settle_s=5.0, hold_s=3.0, nudge_s=2.0, drop_s=1.5, drop_h=0.03, max_per_joint=2,
                 max_per_kind=6, max_drops_scene=6, joints_filter=None, kinds_filter=None, dedupe=True, log=print, picks_of=None, open_mode="rh", break_frac=(0.5,), traces=None,
                 handset_frac=(0.8,), handset_verb="goto", handset_bodies=()):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tests = tuple(tests)
        self.break_frac = tuple(break_frac)
        self.handset_frac, self.handset_verb, self.handset_bodies = tuple(handset_frac), handset_verb, list(handset_bodies)
        self.traces = Path(traces).resolve() if traces else TRACES_DEFAULT
        self._tl = threading.local()
        self.p = dict(settle_s=settle_s, hold_s=hold_s, nudge_s=nudge_s, drop_s=drop_s, drop_h=drop_h)
        self.max_per_joint, self.max_per_kind, self.max_drops_scene = max_per_joint, max_per_kind, max_drops_scene
        self.joints_filter = set(joints_filter or ()) or None
        self.kinds_filter = set(kinds_filter or ()) or None
        self.dedupe = dedupe
        self.open_mode = open_mode
        self.epkey = "rh_ep" if open_mode == "rh" else "ep"      # constant per sweep (shared by the host threads)
        self.picks_of = picks_of or (lambda task: (SC.start_steps().get(task) or {}).get("picks") or [])
        self.lock = threading.Lock()
        self.joint_seen, self.kind_seen, self.fp_seen = {}, {}, {}
        self.slot_seen, self.grip_seen, self.slide_seen, self.cycle_seen = set(), {}, set(), set()
        self.max_slots_scene, self.max_per_grip = 12, 1
        self.log = log

    # ---------------------------------------------------------------- output
    def write(self, name, rows):
        if not rows:
            return
        kind = getattr(self._tl, "kind", None)
        if kind:
            for r in rows:
                r.setdefault("scene_kind", kind)
        with self.lock:
            with open(self.out / f"{name}.jsonl", "a") as f:
                for r in rows:
                    f.write(json.dumps(r, default=str) + "\n")

    # ---------------------------------------------------------------- one scene
    def scene(self, url: str, task: str, step_id: str, host_tag=None) -> dict:
        meta = {"task": task, "step": step_id, "host": host_tag or url, "t0": time.strftime("%Y-%m-%dT%H:%M:%S")}
        kind, n_touched = scene_kind(task, self.traces)
        self._tl.kind = kind
        meta.update(scene_kind=kind, trace_containers=n_touched, traces=str(self.traces))
        t0 = time.time()
        if self.open_mode == "rh":         # the host's own /reset: scene built + world attached, no gold turn
            r = call(url, "/reset", {"task_id": task, "gold_shim": True}, timeout=7200)
            if r.get("error"):
                raise RuntimeError(f"/reset {task}: {r.get('error')}")
            ep, epkey = r["ep"], "rh_ep"
            meta["reset"] = {k: v for k, v in ((r.get("info") or {}).get("embodied") or {}).items() if k != "instruments"}
            nc = (meta["reset"] or {}).get("containers")
            if kind == "trace" and n_touched is not None and isinstance(nc, int) and nc > max(2 * n_touched, n_touched + 20):
                meta["scene_kind"] = self._tl.kind = "whole_inventory?"     # host built more than the trace: its trace dir differs
        else:                              # a RUA step reset of the task's first step (gold replay up to call 1)
            r = call(url, "/rua/reset", {"step_task": step_id, "split": "train"}, timeout=7200)
            ep, epkey = r["ep"], "ep"
            meta["reset"] = r.get("reset")
        meta["reset_wall_s"] = round(time.time() - t0, 1)
        meta["open"] = self.open_mode
        counts = {}
        try:
            inv = call(url, "/rua/x/phys/inventory", {self.epkey: ep})
            fp = inv_fingerprint(inv)
            meta.update(fingerprint=fp, physics_dt_s=inv.get("physics_dt_s"), step_dt_s=inv.get("step_dt_s"),
                        decimation=inv.get("decimation"), n_bodies=len(inv.get("bodies") or []),
                        n_articulations=len(inv.get("articulations") or []), n_places=len(inv.get("places") or []),
                        instruments=inv.get("instruments"))
            with self.lock:
                dup = self.fp_seen.get(fp)
                if dup is None:
                    self.fp_seen[fp] = task
            (self.out / "inventory").mkdir(exist_ok=True)
            (self.out / "inventory" / f"{task}.json").write_text(json.dumps(inv, default=str))
            if dup is not None and self.dedupe:
                meta["duplicate_of"] = dup
                return meta
            sc = task
            def guarded(name, fn):
                try:
                    fn()
                except Exception as exc:  # noqa: BLE001 - one test's error never loses the scene's other tests
                    err = {"test": name, "scene": task, "object": None, "verdict": "error", "why": f"{type(exc).__name__}: {exc}"[:400]}
                    self.write("errors", [err])
                    meta.setdefault("test_errors", {})[name] = err["why"]
                    if isinstance(exc, RuntimeError) and "UNREACHABLE" in str(exc):
                        raise

            state, not_tested = {}, {}

            def t_slide():
                if "flat" not in state:
                    state["flat"] = V.flat_containers(call(url, "/rua/x/phys/record", {self.epkey: ep}))
                rows = self._slides(url, ep, sc, inv, state.get("flat"))
                self.write("slide", rows)
                counts["slide"] = rows

            def t_breakaway():                  # only for the --joints keys (certifying runs), both directions, from mid travel
                rows = []
                for a in inv.get("articulations") or []:
                    for j in a.get("joints") or []:
                        key = f"{a['name']}:{j['joint']}"
                        if not self.joints_filter or key not in self.joints_filter:
                            continue
                        for frac, sign in [(f, s) for f in self.break_frac for s in (1.0, -1.0)]:
                            res = call(url, "/rua/x/phys/breakaway", {self.epkey: ep, "articulation": a["name"], "joint": j["joint"],
                                                                      "frac": frac, "efforts": [sign * f for f in BREAK_LADDER],
                                                                      "seconds": 0.5})
                            rows.append(V._row("breakaway", sc, key, "info" if not res.get("error") else "skip",
                                               res.get("error") or f"frac {frac} direction {'+' if sign > 0 else '-'}: holds up to {res.get('held_up_to')}, "
                                               f"moves at {res.get('breakaway')} (solver friction {res.get('solver_friction_static_dynamic_viscous')})",
                                               joint_type=j.get("type"), **{k: v for k, v in res.items() if k != "error"}))
                self.write("breakaway", rows)
                counts["breakaway"] = rows

            def t_handset():                    # only for the --joints keys / --handset_bodies: hand-set, one verb, read back
                rows = []
                for a in inv.get("articulations") or []:
                    for j in a.get("joints") or []:
                        key = f"{a['name']}:{j['joint']}"
                        if not self.joints_filter or key not in self.joints_filter or j.get("lo") is None or j.get("hi") is None:
                            continue
                        lo, hi = j["lo"], j["hi"]
                        if abs(lo) > 1e6 or abs(hi) > 1e6:
                            lo, hi = 0.0, 1.5708
                        for frac in self.handset_frac:
                            res = call(url, "/rua/x/phys/handset_verb", {self.epkey: ep, "articulation": a["name"], "joint": j["joint"],
                                                                         "q": lo + frac * (hi - lo), "verb": self.handset_verb})
                            rows += V.handset_rows(sc, res, frac=frac, rng=hi - lo)
                for b in self.handset_bodies:
                    res = call(url, "/rua/x/phys/handset_verb", {self.epkey: ep, "body": b["body"], "pos": b.get("pos"),
                                                                 "quat": b.get("quat"), "verb": self.handset_verb})
                    rows += V.handset_rows(sc, res)
                self.write("handset", rows)
                counts["handset"] = rows

            def t_build():
                rows = V.build_rows(sc, inv)
                self.write("build", rows)
                counts["build"] = rows

            def t_settle():
                rec0 = call(url, "/rua/x/phys/record", {self.epkey: ep})
                res = call(url, "/rua/x/phys/settle", {self.epkey: ep, "seconds": self.p["settle_s"]})
                state["flat"] = V.flat_containers(rec0)
                rows = V.settle_rows(sc, res, flat=state["flat"], rec=rec0)
                meta["settle_wall_s"] = res.get("wall_s")
                self.write("settle", rows)
                counts["settle"] = rows

            def t_record():
                rows = V.record_rows(sc, call(url, "/rua/x/phys/record", {self.epkey: ep}))
                self.write("record", rows)
                counts["record"] = rows

            kinds = {p["key"]: V.support_kind(p) for p in inv.get("places") or []}

            def t_surface():
                pts = [[p["key"], p["rest_w"][0], p["rest_w"][1], p["rest_w"][2]] for p in inv["places"] if not p.get("item_rot")]
                rows = V.surface_rows(sc, call(url, "/rua/x/phys/surface", {self.epkey: ep, "points": pts}), kinds)
                self.write("surface", rows)
                counts["surface"] = rows

            def t_joint():
                rows = []
                for a in inv.get("articulations") or []:
                    for j in a.get("joints") or []:
                        key = f"{a['name']}:{j['joint']}"
                        if not V.is_part(j["joint"]) or (self.joints_filter and key not in self.joints_filter):
                            continue
                        if j.get("lo") is None or j.get("hi") is None or not (j["hi"] > j["lo"]):
                            not_tested.setdefault("joint", {})[key] = "no finite travel"
                            continue
                        with self.lock:
                            if self.joint_seen.get(key, 0) >= self.max_per_joint:
                                not_tested.setdefault("joint", {})[key] = "tested in another scene of this run"
                                continue
                            self.joint_seen[key] = self.joint_seen.get(key, 0) + 1
                        # the same three points on every overlay: the far end used to follow the start pose, so a joint whose start pose
                        # a repair changed had no partner row
                        for frac in (0.5, 0.1, 0.9):
                            res = call(url, "/rua/x/phys/joint_hold", {self.epkey: ep, "articulation": a["name"], "joint": j["joint"], "frac": frac,
                                                                        "hold_s": self.p["hold_s"], "nudge_v": V.nudge_speed(j),
                                                                        "nudge_s": self.p["nudge_s"]})
                            for x in V.joint_rows(sc, res):
                                x["joint_type"] = j.get("type")
                                rows.append(x)
                self.write("joint", rows)
                counts["joint"] = rows

            def t_drop():
                rows = self._drops(url, ep, sc, inv, kinds)
                self.write("drop", rows)
                counts["drop"] = rows

            def t_slot():
                rows = self._slots(url, ep, sc, inv)
                self.write("slot", rows)
                counts["slot"] = rows

            def t_grip():                                   # last: it leaves the item in the hand at another station
                rows = self._grip(url, ep, sc, task, inv)
                self.write("grip", rows)
                counts["grip"] = rows

            def t_cycle():
                rows = self._cycles(url, ep, sc, inv, not_tested)
                self.write("cycle", rows)
                counts["cycle"] = rows

            for name, fn in (("build", t_build), ("settle", t_settle), ("record", t_record), ("surface", t_surface), ("joint", t_joint), ("drop", t_drop),
                             ("slot", t_slot), ("cycle", t_cycle), ("slide", t_slide), ("grip", t_grip), ("breakaway", t_breakaway), ("handset", t_handset)):
                if name in self.tests and (name != "surface" or inv.get("places")):
                    guarded(name, fn)
            # a requested test that left no row says so itself (a missing row is not a pass)
            meta["no_row"] = [t for t in self.tests if t not in ("build",) and not counts.get(t) and t not in (meta.get("test_errors") or {})]
            if "record" in counts and not any(r["test"] == "record_joint" for r in counts["record"]):
                meta["no_row"].append("record_joint")
            if not_tested:
                meta["not_tested"] = not_tested
        finally:
            t1 = time.time()
            try:
                if epkey == "rh_ep":
                    call(url, "/finish", {"ep": ep}, timeout=3600)
                else:
                    call(url, "/rua/close", {"ep": ep}, timeout=3600)
            except Exception as exc:  # noqa: BLE001
                meta["close_error"] = str(exc)[:200]
            meta["close_wall_s"] = round(time.time() - t1, 1)
            meta["wall_s"] = round(time.time() - t0, 1)
            meta["rows"] = {k: len(v) for k, v in counts.items()}
            meta["fails"] = {k: sum(1 for x in v if x["verdict"] == "fail") for k, v in counts.items()}
        return meta

    def _drops(self, url, ep, sc, inv, kinds) -> list:
        bodies = V.drop_bodies(inv)
        if not bodies:
            return [V._row("drop", sc, None, "skip", "no small loose body in the scene")]
        pos = {b["name"]: b["pos"] for b in inv.get("bodies") or []}
        rows, n = [], 0
        by_kind = {}
        for p in inv.get("places") or []:
            if p.get("item_rot"):
                continue
            by_kind.setdefault(kinds[p["key"]], []).append(p)
        for kind, ps in sorted(by_kind.items()):
            if kind in ("clamp", "instrument_slot", "rack"):     # not support surfaces: the slot test covers them
                continue
            if self.kinds_filter and kind not in self.kinds_filter:
                continue
            with self.lock:
                if self.kind_seen.get(kind, 0) >= self.max_per_kind:
                    continue
            body = bodies[0]
            free = [p for p in ps if not any(abs(q[0] - p["rest_w"][0]) < 0.06 and abs(q[1] - p["rest_w"][1]) < 0.06
                                             and -0.05 < q[2] - p["rest_w"][2] < 0.4 for n_, q in pos.items() if n_ != body)]
            if not free:
                continue
            res = None
            for p in free[:8]:                      # a place whose station is not built answers an error: try the next one
                res = call(url, "/rua/x/phys/drop", {self.epkey: ep, "body": body, "x": p["rest_w"][0], "y": p["rest_w"][1],
                                                     "height_m": self.p["drop_h"], "seconds": self.p["drop_s"], "support_hint": p["key"],
                                                     "z_rest": p["rest_w"][2]})
                if not res.get("error"):
                    break
            if res is None or res.get("error"):
                continue
            for x in V.drop_rows(sc, res, kind):
                x["place"] = p["key"]
                rows.append(x)
            with self.lock:
                self.kind_seen[kind] = self.kind_seen.get(kind, 0) + 1
            n += 1
            if n >= self.max_drops_scene:
                break
        return rows

    def _slots(self, url, ep, sc, inv) -> list:
        """One container per instrument slot, of a family that the gold trajectories place into that slot, that starts there, or that does
        so in a sibling slot (pos_0 ~ pos_29); set down by sim.seat_place, whose own fit rule may still refuse it."""
        G, S0 = gold_slot_families(self.traces), start_slot_families(self.traces)
        fam_of = task_families(sc, self.traces) or {c: _stem(c) for c in inv.get("containers") or []}
        pos = {b["name"]: (b["pos"], b.get("container")) for b in inv.get("bodies") or []}
        rows, n = [], 0
        for p in inv.get("places") or []:
            loc = p.get("world_loc") or {}
            if p.get("kind") not in SLOT_KINDS or "instrument" not in loc or n >= self.max_slots_scene:
                continue
            with self.lock:
                if p["key"] in self.slot_seen:
                    continue
            inst, slot = p["key"].split(":", 1)
            sib = {f for M in (G, S0) for k, v in M.items() if k.split(":", 1)[0] == inst and _stem(slot)
                   and _stem(k.split(":", 1)[1]) == _stem(slot) for f in v}
            acc, how = next(((set(a), h) for a, h in ((G.get(p["key"]), "gold"), (S0.get(p["key"]), "start"), (sib, "sibling")) if a), (set(), None))
            extra = dict(place_kind=p.get("kind"), families=sorted(acc), family_from=how,
                         gold_steps=[x for v in (G.get(p["key"]) or {}).values() for x in v][:5])
            cands = sorted(c for c in inv.get("containers") or [] if fam_of.get(c) in acc)
            if not cands:
                rows.append(V._row("slot", sc, p["key"], "skip", f"no {'/'.join(sorted(acc))} in this scene" if acc else
                                   "no container family known for this slot", **extra))
                continue
            if any(abs(q[0] - p["rest_w"][0]) < 0.03 and abs(q[1] - p["rest_w"][1]) < 0.03 and -0.05 < q[2] - p["rest_w"][2] < 0.3 and c not in cands
                   for q, c in pos.values()):
                rows.append(V._row("slot", sc, p["key"], "skip", "occupied", **extra))
                continue
            res = {}
            for c in cands[:6]:
                res = call(url, "/rua/x/phys/seat_place", {self.epkey: ep, "cid": c, "loc": loc, "seconds": self.p["drop_s"]})
                if not res.get("error"):
                    break
            if not res.get("error"):
                with self.lock:
                    self.slot_seen.add(p["key"])
                n += 1
            got = V.slot_rows(sc, res, p["key"])
            if "did not come down" in got[0]["why"]:
                # occupant_follow pins an item at rest up to 12 mm over a moving link's seat (DY-19): let it go from above that range
                res2 = call(url, "/rua/x/phys/seat_place", {self.epkey: ep, "cid": res["cid"], "loc": loc, "seconds": self.p["drop_s"], "lift_m": 0.03})
                got = V.slot_rows(sc, res2, p["key"])
                got[0].update(pinned_in_air_mm=res["off_mm"][2], lift_mm=30.0)
            for x in got:
                x.update(extra)
                rows.append(x)
        return rows

    def _cycles(self, url, ep, sc, inv, not_tested) -> list:
        """Every part the instruments' own state moves, once per run: to the far end of its travel (a speed for a rotor / stirrer) and back,
        with a fitting item on up to three of the seats that ride on it.  Parts with an instrument order (bridge sequence) go together."""
        parts = call(url, "/rua/x/phys/parts", {self.epkey: ep}).get("parts") or []
        groups = {}
        for p in parts:
            if self.joints_filter and f"{p['articulation']}:{p['joint']}" not in self.joints_filter:
                continue
            k = (p["articulation"], "sequence" if p.get("sequence_rank") is not None else min([p["joint"], *(p.get("geared") or {})]))
            groups.setdefault(k, []).append(p)
        G, S0 = gold_slot_families(self.traces), start_slot_families(self.traces)
        fam_of = task_families(sc, self.traces) or {c: _stem(c) for c in inv.get("containers") or []}
        rows = []
        for (art, what), ps in sorted(groups.items()):
            key = f"{art}:{what}"
            with self.lock:
                if key in self.cycle_seen:
                    not_tested.setdefault("cycle", {})[key] = "tested in another scene of this run"
                    continue
                self.cycle_seen.add(key)
            moves = V.cycle_group(ps)
            if any(v is None for v in moves.values()):
                not_tested.setdefault("cycle", {})[key] = "no target value"
                continue
            loads, used = [], set()
            ride = {s for p in ps for s in p.get("seats") or []}
            at = {str(q.get("frame")).removeprefix("slot_").removeprefix("place_"): q for q in inv.get("places") or [] if q.get("scene_obj") == art
                  and (q.get("world_loc") or {}).get("slot")}           # the part's seat boat_00 is the place pos_1: matched by its frame
            # the first seats that the gold trajectories (or a start scene) fill with a family this scene has
            for sl in sorted(ride & set(at)):
                wl = at[sl]["world_loc"]
                fam = {f for M in (G, S0) for k in M if k.split(":", 1)[0] == art and _stem(k.split(":", 1)[1]) == _stem(wl["slot"]) for f in M[k]}
                c = next((c for c in sorted(inv.get("containers") or []) if fam_of.get(c) in fam and c not in used), None)
                sp = at[sl].get("rest_w") or [0, 0, 0]
                if any(abs(b["pos"][0] - sp[0]) < 0.02 and abs(b["pos"][1] - sp[1]) < 0.02 and abs(b["pos"][2] - sp[2]) < 0.1 and b.get("container")
                       for b in inv.get("bodies") or []):
                    continue                                        # something stands there already
                if c is not None and len(loads) < 3:
                    used.add(c)
                    loads.append({"cid": c, "loc": wl})
            res = call(url, "/rua/x/phys/instrument_cycle", {self.epkey: ep, "articulation": art, "moves": moves, "loads": loads})
            got = V.cycle_rows(sc, res, {"articulation": art, "moves": moves})
            for x in got:
                x.update(seats=[s for p in ps for s in p.get("seats") or []][:12], part_kinds={p["joint"]: p.get("kind") for p in ps})
            rows += got
        return rows

    def _slides(self, url, ep, sc, inv, flat) -> list:
        """Kinetic friction on flat places: one low upright container per type per sweep (<= 4 per scene), pushed away from its
        nearest neighbour."""
        import math as _m

        if flat is None:
            return []
        B = inv.get("bodies") or []
        rows = []
        for b in sorted(B, key=lambda b: b["name"]):
            if len(rows) >= 4:
                break
            s = b.get("size_m")
            if b.get("container") not in flat or not s or (b.get("tilt_deg") or 0) > 5 or s[2] > 2.5 * max(s[0], s[1], 1e-3):
                continue
            typ = b["name"].rstrip("0123456789").rstrip("_")
            with self.lock:
                if typ in self.slide_seen:
                    continue
                self.slide_seen.add(typ)
            p = b["pos"]
            near = min((o for o in B if o is not b), key=lambda o: (o["pos"][0] - p[0]) ** 2 + (o["pos"][1] - p[1]) ** 2, default=None)
            d = (1.0, 0.0)
            if near is not None:
                dx, dy = p[0] - near["pos"][0], p[1] - near["pos"][1]
                n = _m.hypot(dx, dy)
                if n > 1e-6:
                    d = (dx / n, dy / n)
            res = call(url, "/rua/x/phys/slide", {self.epkey: ep, "body": b["name"], "v0": 0.6, "seconds": 2.0, "direction": list(d)})
            for x in V.slide_rows(sc, res):
                x.update(type=typ, size_m=s, mass_kg=b.get("mass_kg"))
                rows.append(x)
        return rows

    def _grip(self, url, ep, sc, task, inv) -> list:
        cands = self.picks_of(task)
        have = set(inv.get("containers") or [])
        for cid in cands:
            typ = cid.rstrip("0123456789").rstrip("_")
            with self.lock:
                if self.grip_seen.get(typ, 0) >= self.max_per_grip or cid not in have:
                    continue
                self.grip_seen[typ] = self.grip_seen.get(typ, 0) + 1
            res = call(url, "/rua/x/phys/grip_hold", {self.epkey: ep, "container": cid, "hold_s": 2.0})
            out = V.grip_rows(sc, res)
            for x in out:
                x["type"] = typ
            return out
        return []

    # ---------------------------------------------------------------- many scenes on many hosts
    def run(self, hosts: list, jobs: list, on_dead=None) -> list:
        """hosts: [(url, tag)]; jobs: [(task, step_id)].  One worker thread per host."""
        q = list(jobs)
        metas = []

        def worker(url, tag):
            while True:
                with self.lock:
                    if not q:
                        return
                    task, sid = q.pop(0)
                try:
                    m = self.scene(url, task, sid, tag)
                except Exception as exc:  # noqa: BLE001
                    m = {"task": task, "step": sid, "host": tag, "error": f"{type(exc).__name__}: {exc}"[:400],
                         "trace": traceback.format_exc()[-800:]}
                    if on_dead is not None and not on_dead(url, tag, m):
                        with self.lock:
                            q.append((task, sid))
                        return
                with self.lock:
                    metas.append(m)
                    with open(self.out / "scenes.jsonl", "a") as f:
                        f.write(json.dumps(m, default=str) + "\n")
                self.log(f"[physcheck] {tag} {task}: {m.get('error') or m.get('duplicate_of') and 'dup of ' + m['duplicate_of'] or m.get('fails')} "
                         f"wall {m.get('wall_s')} s")

        th = [threading.Thread(target=worker, args=h, daemon=True) for h in hosts]
        for t in th:
            t.start()
        for t in th:
            t.join()
        return metas

    def summary(self) -> dict:
        out = {"tests": {}, "scenes": {}}
        for name in ("build", "settle", "record", "surface", "joint", "drop", "slot", "cycle", "grip"):
            f = self.out / f"{name}.jsonl"
            if not f.exists():
                continue
            c = {}
            with open(f) as fh:
                lines = fh.readlines()
            for ln in lines:
                r = json.loads(ln)
                k = r["test"]
                e = c.setdefault(k, {"rows": 0, "pass": 0, "fail": 0, "warn": 0, "skip": 0})
                e["rows"] += 1
                e[r["verdict"]] = e.get(r["verdict"], 0) + 1
            out["tests"].update(c)
        sf = self.out / "scenes.jsonl"
        if sf.exists():
            with open(sf) as fh:
                ms = [json.loads(x) for x in fh]
            nr = {}
            for m in ms:
                for t in m.get("no_row") or []:
                    nr.setdefault(t, []).append(m.get("task"))
            out["no_row"] = {t: {"scenes": len(v), "first": v[:5]} for t, v in nr.items()}
            out["scenes"] = {"rows": len(ms), "tested": sum(1 for m in ms if not m.get("error") and not m.get("duplicate_of")),
                             "duplicates": sum(1 for m in ms if m.get("duplicate_of")), "errors": sum(1 for m in ms if m.get("error")),
                             "distinct_fingerprints": len({m.get("fingerprint") for m in ms if m.get("fingerprint")}),
                             "wall_s_median": sorted(m.get("wall_s") or 0 for m in ms)[len(ms) // 2] if ms else None,
                             "physics_dt_s": sorted({m.get("physics_dt_s") for m in ms if m.get("physics_dt_s")}),
                             "step_dt_s": sorted({m.get("step_dt_s") for m in ms if m.get("step_dt_s")})}
        out["thresholds"] = V.THR
        (self.out / "summary.json").write_text(json.dumps(out, indent=1, default=str))
        return out


def plan_jobs(tasks=None, pilot=False, grouping=None) -> list:
    """[(task, first step id)] of the train tasks to sweep: one per distinct offline scene (grouping file of scenes.py) when given,
    else every train task (the inventory fingerprint de-duplicates online)."""
    from rua.isaac import pool as P

    steps = SC.start_steps()
    excl = P.test_exclusions()
    if tasks:
        sel = list(tasks)
    elif grouping:
        g = json.loads(Path(grouping).read_text()).get("groups") or {}
        sel = sorted({e["representative"] for e in g.values() if e.get("representative")})
    else:
        sel = sorted(t for t, e in steps.items() if e["split"] == "train")
    out = []
    for t in sel:
        e = steps.get(t)
        if e is None or e["split"] != "train" or t in excl or e["first"] in excl:
            continue
        out.append((t, e["first"]))
    return out


PILOT = ("l4_freeze_dry_1",            # freezer drawers (freezer_m20c D1-D3)
         "l4_acid_assay_ph_1",         # XPR balance with its draft shield doors
         "l4_aox_water_1",             # fume hood (sash, hood floor)
         "l4_dry_and_melt_1",          # Binder drying oven door
         "l4_centrifuge_clarify_2",    # vials / tubes in a rack
         "l4_acid_insoluble_2",        # hood + rack + balance in one scene
         "l4_hot_filtration_2",
         "l4_distill_fractionate_1")


def main(argv=None):
    ap = argparse.ArgumentParser(description="model-free lab-physics check (rua/physcheck)")
    ap.add_argument("--out", default=str(OUT_DEFAULT / time.strftime("%m%d_%H%M")))
    ap.add_argument("--url", default="", help="comma list of running hosts serving /rua/x/phys (no host is started)")
    ap.add_argument("--start-hosts", type=int, default=0, help="start this many hosts through the pool (guard) - needs --slots")
    ap.add_argument("--slots", default="", help="guard slots, e.g. 2-13 or 2,3 (only 2..13 are accepted)")
    ap.add_argument("--cards", default="4,5,6,7")
    ap.add_argument("--owner", default="PHYS")
    ap.add_argument("--pin_offset", type=int, default=None, help="core-slot index of the first host (pool.core_slot); default slot - 2, "
                    "so slots 2..13 own core slots 0..11 and two separate runs never share cores")
    ap.add_argument("--overlay", default=None, help="RUA_OVERLAY name for rua/isaac/launch.sh (e.g. pt1213, pt1214phys; 'none' = plain freeze)")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the hosts' environment (e.g. EB_PHYS1214=jointdyn); repeatable")
    ap.add_argument("--snap", default=None, help="RH_SNAP: an explicit snapshot / overlay directory (wins over --overlay)")
    ap.add_argument("--tasks", default="", help="comma list of tasks (default: every train task, or the --grouping representatives)")
    ap.add_argument("--pilot", action="store_true", help="the 8 pilot scenes (PILOT)")
    ap.add_argument("--grouping", default="", help="scenes.py output: sweep one representative per distinct scene")
    ap.add_argument("--tests", default=",".join(TESTS))
    ap.add_argument("--joints", default="", help="only these articulation:joint keys")
    ap.add_argument("--kinds", default="", help="only these support kinds for the drop")
    ap.add_argument("--settle_s", type=float, default=5.0)
    ap.add_argument("--hold_s", type=float, default=2.0)
    ap.add_argument("--nudge_s", type=float, default=1.5)
    ap.add_argument("--max_per_joint", type=int, default=1)
    ap.add_argument("--traces", default=str(TRACES_DEFAULT), help="RH_TRACES for started hosts and the scene_kind rule (default traces_r3: "
                    "the tasks' real start scenes; a task without a trace there gets the whole inventory)")
    ap.add_argument("--handset_frac", default="0.8", help="handset: joint left at these fractions of its travel")
    ap.add_argument("--handset_verb", default="goto", choices=("goto", "wait"), help="handset: the one verb run after the hand-set")
    ap.add_argument("--handset_bodies", default="", help='handset: JSON list [{"body": n, "pos": [x,y,z] (env frame), "quat": [x,y,z,w]}]')
    ap.add_argument("--break_frac", default="0.5", help="breakaway start points as fractions of the travel, e.g. 0.5,0.9")
    ap.add_argument("--max_per_kind", type=int, default=6)
    ap.add_argument("--no_dedupe", action="store_true")
    ap.add_argument("--open", default="rh", choices=("rh", "step"), help="rh: the host's own /reset of the task (scene as built, no gold "
                    "turn; default); step: a RUA reset of the task's first step (gold replay up to call 1)")
    a = ap.parse_args(argv)
    jobs = plan_jobs(list(PILOT) if a.pilot else [t for t in a.tasks.split(",") if t], grouping=a.grouping or None)
    sw = Sweep(a.out, tests=[t for t in a.tests.split(",") if t], settle_s=a.settle_s, hold_s=a.hold_s, nudge_s=a.nudge_s,
               max_per_joint=a.max_per_joint, traces=a.traces, handset_frac=[float(x) for x in a.handset_frac.split(",") if x],
               handset_verb=a.handset_verb, handset_bodies=json.loads(a.handset_bodies) if a.handset_bodies else [], break_frac=[float(x) for x in a.break_frac.split(",") if x],
               max_per_kind=a.max_per_kind, joints_filter=[j for j in a.joints.split(",") if j], kinds_filter=[k for k in a.kinds.split(",") if k],
               dedupe=not a.no_dedupe, open_mode=a.open)
    (Path(a.out) / "run.json").write_text(json.dumps({"argv": sys.argv, "jobs": len(jobs), "overlay": a.overlay, "snap": a.snap, "env": a.env,
                                                       "t": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    pool = None
    if a.url:
        hosts = [(u, u) for u in a.url.split(",") if u]
    elif a.start_hosts:
        from rua.isaac import pool as P

        slots = []
        for part in a.slots.split(","):
            if "-" in part:
                x, y = part.split("-")
                slots += list(range(int(x), int(y) + 1))
            elif part:
                slots.append(int(part))
        bad = [s for s in slots if s not in ALLOWED_SLOTS or s in FIX_AGENT_SLOTS]
        if bad or len(slots) < a.start_hosts:
            raise SystemExit(f"slots {slots}: only {sorted(ALLOWED_SLOTS)} may be used (30-33 are the fix agent's)")
        env = {"RUA_HOST_SCRIPT": "host_phys.py"}
        for kv in a.env:
            k, _, v_ = kv.partition("=")
            if not k or k.startswith("RUA_GUARD"):
                raise SystemExit(f"--env {kv!r}: not allowed")
            env[k] = v_
        if a.overlay:
            env["RUA_OVERLAY"] = a.overlay
        if a.snap:
            env["RH_SNAP"] = a.snap
        snap = a.snap or str(WH.SNAPSHOT)
        if not Path(snap, "run_frozen.py").exists():
            raise SystemExit(f"snapshot {snap}: run_frozen.py not readable (dangling overlay?) - nothing started")
        pool = P.Pool(a.start_hosts, out_dir=Path(a.out) / "pool", slots=slots[:a.start_hosts], cards=[int(c) for c in a.cards.split(",")],
                      owner=a.owner, env_extra=env, traces=str(Path(a.traces).resolve()), pin_offset=(slots[0] - 2) if a.pin_offset is None else a.pin_offset)
        pool.start()
        hosts = [(h.url, f"slot{h.slot}") for h in pool.hosts if h.ok]
        if not hosts:
            pool.stop()
            raise SystemExit("no host came up")
    else:
        raise SystemExit("give --url (running hosts) or --start-hosts N --slots ...")

    def on_dead(url, tag, m):
        """An infrastructure error: True = the job's error row stands and the worker goes on; False = host dead, job requeued."""
        from rua.isaac import pool as P

        if P.healthy(url):
            return True
        if pool is not None:
            h = next((x for x in pool.hosts if x.url == url), None)
            if h is not None:
                try:
                    pool.restart(h, m.get("error", ""))
                    return True
                except Exception:  # noqa: BLE001
                    return False
        return False

    try:
        sw.run(hosts, jobs, on_dead=on_dead)
    finally:
        if pool is not None:
            pool.stop()
    print(json.dumps(sw.summary(), indent=1, default=str))


if __name__ == "__main__":
    main()
