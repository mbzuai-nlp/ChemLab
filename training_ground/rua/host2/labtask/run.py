"""The lab-task driver: one whole lab-level task = one rollout, no step index.

    python -m rua.host2.wholetask labtask --port P --task l6_lab1_gc_monitored_ester --model MODEL --out DIR
                                          [--terminal gold | planner:MODULE:FACTORY] [--turns T] [--max-commands N]
                                          [--on-fail refuse | stop | assist] [--start-command C | --start-verb N]
                                          [--doable BODY | FILE.json | off]
                                          [--gate GATE_DIR]          (rounds, one long-lived process: gate.py)

The chemlab terminal runs the task's text world (robot_harness Session, the L6 lab inventory, world seed 101 as l6_eval).  The
terminal source types the commands: 'gold' = the task's recorded gold command list (planning done; RUA carries out every robot
verb), 'planner:MODULE:FACTORY' = a planning model at the terminal (hook only: FACTORY(task, session) -> an object with
start(intro) and act(observation) -> {'tool': 'bash', 'command': ...} | {'tool': 'submit'}, the protocol of chemlab's
rl/l6_eval.GoldAgent; nothing here runs a model).  Each command that needs the robot is expanded live (expand.py) and every
verb goes to the host as one step: /rua/labtask/verb -> the step session (step_session.StepSession, the same text, controls and
caps as every step) -> /rua/labtask/end_verb (the pack's physical verdict) -> the text world commits it or refuses the command.
After the last command: the task is judged (chemlab's milestones), the end read-out of the physical milestones is fed in
(milestones.py), /rua/labtask/finish (TASK_FINISHED) and /rua/close.  Record: OUT/labtask.json."""
from __future__ import annotations

import importlib
import json
import os
import threading
import time
from pathlib import Path

from rua.host2 import step_session as SS

L6_SEED = 101
SK_BASE_S = 600.0                  # a command's wall time outside robot verbs (robot_harness's own per-command value)
SK_VERB_CAP_S = 3600.0             # one robot verb's wall cap (generous: the host caps a verb at 60 primitives / 900 s of primitive time)
SHELL_LIMIT_LIFTED_S = 30 * 86400  # the shell's own fixed limit, lifted: the CommandWatch above is the limit


def verdict_signal(reward, end, turns):
    """The verb's last signal is the one read WITH the verdict.  The turn's own reading comes before the half second the judge
    waits: something let go that then falls over, or a last reading that failed, kept the better value of before.  In place: [{turn, phi, ..}]."""
    if not reward or not isinstance(end, dict) or end.get("phi") is None:
        return
    last, t = dict(end, turn=int(turns or 0)), int(turns or 0)
    if int(reward[-1].get("turn") or 0) >= t:
        reward[-1] = last
    else:
        reward.append(last)


class HostRunner:
    """The executor's runner on a live host: one step session per robot verb.  marks(spec, ctx, start) -> what the model's kept calls
    are marked with (round, ep, key, k ...): given to the model once per verb when it takes them (model.context(**marks)).
    beside: the scene (minutes) opens in the background while the text world goes on to the place the model starts at; the first
    call that needs the scene waits for it (ready).  on_open(ep): called when it is open."""

    def __init__(self, client, model_for, *, turns=SS.TURNS, out_dir=None, log=print, start_station=None, split=None, marks=None, beside=False,
                 start_seed=None, hand_over=True, near=None, earlier=None, stop=None):
        self.stop = stop                               # (hopeless.py, training only): .watch(spec, start, step, begun) -> what ends this try when it is as good as lost | None
        self.earlier = earlier                         # (earlier.py, training only): .before(spec, start) -> what this try is told of an earlier one | None; .after(spec, start, items, told)
        self.start_seed, self.near = start_seed, near  # near(spec, ctx) -> "held" | "near2" | "near1" | None: where the verb begins (12-22 nearstart.py; training only)
        self.hand_over = bool(hand_over)               # an item no hand holds after a failed pick is set into the hand by the helper (assist.give)
        try:                                           # 12-22: HOST2_HAND_PARTS of the simulator (expand.py); a host that does not say: this process's own setting
            self.hand_parts = client.get("/rua/health").get("hand_parts")
        except Exception:  # noqa: BLE001 - a stand-in host
            self.hand_parts = None
        try:                                           # HOST2_AUTOSORB_COLLAR of the simulator (rua/host2/collar.py), the same way
            self.collar = client.get("/rua/health").get("collar")
        except Exception:  # noqa: BLE001 - a stand-in host
            self.collar = None
        try:                                           # 12-22 gc_sampler: HOST2_GC_SAMPLER of the simulator (rua/host2/gc_sampler.py), the same way
            self.gc_sampler = client.get("/rua/health").get("gc_sampler")
        except Exception:  # noqa: BLE001 - a stand-in host
            self.gc_sampler = None
        try:                                           # the lids the simulator has on (rua/host2/lid_holds.py), the same way
            self.lids = client.get("/rua/health").get("lids")
            self.covers = client.get("/rua/health").get("covers")      # (rua/host2/cover_repairs.py), the same way
        except Exception:  # noqa: BLE001 - a stand-in host
            self.lids = self.covers = None
        try:                                           # HOST2_PARTS_TOLD of the simulator (labtask/told.py), the same way
            h = client.get("/rua/health")
            self.right_leaf = h.get("right_leaf", "0" if "hand_parts" in h else None)      # (leaves.py) the same way
            self.parts_told = h.get("parts_told", "0" if "hand_parts" in h else None)      # a simulator of an older code knows the parts but not this: not told
            self.atr_sample = h.get("atr_sample", "0" if "hand_parts" in h else None)      # (HOST2_ATR_SAMPLE, rua/host2/room/atr_unit.py) the same way
            self.ika_knobs = h.get("ika_knobs", "0" if "hand_parts" in h else None)        # (HOST2_IKA_KNOBS, rua/host2/ika_knobs.py) the same way: a simulator of an older code presses the Menu key
        except Exception:  # noqa: BLE001 - a stand-in host
            self.parts_told = self.right_leaf = self.ika_knobs = self.atr_sample = None
        self.marks, self.beside, self.on_open, self._opening, self._open_error = marks, bool(beside), None, None, None
        self.c, self.model_for, self.turns, self.out_dir, self.log = client, model_for, int(turns), out_dir, log
        self.ep, self.info, self.rows, self.split, self.start_station = None, None, [], split, start_station
        self.manuals = {}

    def start(self, task_id, world, start_station):
        def go():
            r = self.c.post("/rua/labtask/open", {"task": task_id, "start_station": self.start_station or start_station,
                                                  **({"split": self.split} if self.split else {}),
                                                  **({"start_seed": self.start_seed, "vary": _vary()} if self.start_seed is not None else {})})
            self.info = self.c.get("/rua/info")
            self.ep, self.opened = r["ep"], r
            if self.on_open is not None:
                self.on_open(self.ep)
            return r
        if not self.beside:
            return go()

        def job():
            try:
                go()
            except Exception as exc:  # noqa: BLE001 - raised where the scene is needed first (ready)
                self._open_error = exc
        self._opening = threading.Thread(target=job, daemon=True, name="labtask-open")
        self._opening.start()
        return {"opening": True}

    def ready(self):
        if self._opening is not None:
            self._opening.join()
            self._opening = None
        if self._open_error is not None:
            raise self._open_error

    def run(self, spec, ctx):
        from rua.host2.client import HostError
        self.ready()
        near = self.near(spec, ctx) if self.near is not None else None
        try:
            start = self.c.post("/rua/labtask/verb", {"ep": self.ep, "spec": spec, **({"near": near} if near else {}), **({"trains": True} if getattr(self.near, "trains", None) and self.near.trains() else {})})
        except HostError as e:
            body = e.body if isinstance(e.body, dict) else {}
            return {"success": False, "code": body.get("error") or "HOST_ERROR", "message": str(body.get("message") or e)[:600],
                    "infra": True}
        link = SS.HostLink(self.c, self.ep)
        if start.get("already"):                       # 12-23 (HOST2_ALREADY_THERE, already.py): no session, no model, no verdict
            return {"success": False, "code": "ALREADY_THERE", "by": "lab", "already": start["already"], **({"other_leaf": start["other_leaf"]} if start.get("other_leaf") else {})}
        cls = start.get("verb_class")
        man = self.manuals.get(cls)
        if man is None:            # 12-20 round 2: the body's manual is the same text for every verb of a class (host2.manual.text(body,
            man = self.manuals[cls] = link.manual(cls)        # class, info)): fetched once per class, not once per verb
        model = self.model_for(start)
        if self.marks is not None and callable(getattr(model, "context", None)):
            model.context(**self.marks(spec, ctx, start))
        waited = float(getattr(model, "waited_s", 0.0) or 0.0)            # the model client's own waiting for a server that was away
        one = f"{str(start.get('step_task') or '').partition('/')[0]}:{spec.get('k')}"       # RUA_TURNS may name one step of one task: "pipette=24,l6_lab1_gc_monitored_ester:166=36"
        if one in SS.turns_by_class()[1]:
            start["turns_as"] = one
        ses = SS.StepSession(link, start, model, turns=self.turns, out_dir=self.out_dir, log=self.log, info=self.info,
                             manual=man)
        told = self.earlier.before(spec, start) if self.earlier is not None else None
        if told:
            ses.earlier = told["text"]
        if self.stop is not None:
            ses.watch = self.stop.watch(spec, start, ctx.step, "again" if told else "far")
        if hasattr(model, "session"):                  # an outside trainer's model (rua/rl_lab/env.py) reads the turns' rewards from it
            model.session = ses
        r = ses.run()
        if self.earlier is not None:
            self.earlier.after(spec, start, ses.items, told)
        row = {"k": spec.get("k"), "step_task": start.get("step_task"), "verb_class": spec.get("verb_class"), "station": spec.get("station"),
               "instruction": start.get("instruction"), "session": {k: v for k, v in r.items() if k not in ("timing",)}}
        self.rows.append(row)
        if r.get("error"):
            try:
                self.c.post("/rua/labtask/end_verb", {"ep": self.ep})
            except HostError:
                pass
            return {"success": False, "code": "HOST_ERROR", "message": r["error"], "infra": True, "end": "infra_error",
                    "ep_step": start.get("step_task")}
        try:
            out = self.c.post("/rua/labtask/end_verb", {"ep": self.ep})
        except HostError as e:
            return {"success": False, "code": "HOST_ERROR", "message": str(e)[:600], "infra": True, "ep_step": start.get("step_task")}
        ro = out.get("readout") or {}
        row["verdict"] = out.get("verdict")
        verdict_signal(r.get("reward"), out.get("reward"), r.get("turns"))
        hands = {s: h["holding"] for s, h in ((start.get("state") or {}).get("hands") or {}).items() if isinstance(h, dict) and h.get("holding")}
        return {"success": bool(ro.get("success")), "code": ro.get("code") or ("OK" if ro.get("success") else "SKILL_FAILED"),
                "message": ro.get("message") or ro.get("detail"), "progress": ro.get("progress"), "by": "host", "end": r.get("end"), "in_hands": hands,
                **({"infra": True} if ro.get("infra") else {}),          # the judge itself failed: no verdict, not the model's
                "ep_step": start.get("step_task"), "sim_s": out.get("sim_s"), "host_wall_s": out.get("wall_s"),
                **{k: start[k] for k in ("start", "near", "opening", "varied", "cap_along") if start.get(k)}, **({"start": "again", "earlier": told["by"]} if told else {}), **(ses.watch.rows() if ses.watch is not None else {}), **({"other_leaf": out["other_leaf"]} if out.get("other_leaf") else {}),      # (leaves.py)
                "reward": r.get("reward") or [], "turns": r.get("turns"), "turn_cap": r.get("turn_cap"), "old_turns": r.get("old_turns"),
                "timing": [dict({"turn": i + 1}, **{k: t.get(k) for k in ("rejected", "error", "n_prims", "prim_s", "model_s", "not_run") if t.get(k) is not None})
                           for i, t in enumerate(r.get("timing") or [])],
                "controls": [f"{(a.get('action') or {}).get('control')}:{a.get('status')}" for a in r.get("actions") or []],
                "model_waited_s": round(float(getattr(model, "waited_s", 0.0) or 0.0) - waited, 1), "strayed": getattr(model, "strayed", None)}      # strayed (rl_lab/policy.py): another policy than the try counts for answered

    def walk(self, spec, ctx):
        """12-22 (--walk auto): a verb of class base by the host itself (/rua/labtask/walk), judged like any verb; no model."""
        from rua.host2.client import HostError
        self.ready()
        try:
            out = self.c.post("/rua/labtask/walk", {"ep": self.ep, "spec": spec})
        except HostError as e:
            body = e.body if isinstance(e.body, dict) else {}
            return {"success": False, "code": body.get("error") or "HOST_ERROR", "message": str(body.get("message") or e)[:600], "infra": True}
        ro, last = out.get("readout") or {}, (out.get("outcomes") or [{}])[-1]
        return {"success": bool(ro.get("success")), "code": ro.get("code") or ("OK" if ro.get("success") else "SKILL_FAILED"), "by": "auto",
                "message": ro.get("message") or (last.get("message") if last.get("status") != "reached" else None), "end": last.get("status"),
                "ep_step": out.get("step_task"), "sim_s": out.get("sim_s"), "host_wall_s": out.get("wall_s"), "touched": out.get("touched"),
                "arrival": out.get("arrival"), "arrival_hands": out.get("arrival_hands"), **({"infra": True} if ro.get("infra") else {})}

    def assist(self, specs, holding=None, mirror=None) -> dict:
        """12-22: the host's helper (/rua/labtask/assist, assist.py): one verb, or a stretch of the task with its instrument calls."""
        self.ready()
        one = len(specs) == 1 and mirror is None
        body = {"ep": self.ep, "holding": holding, "hand_over": self.hand_over, **({"spec": specs[0]} if one else {"specs": list(specs), "mirror": list(mirror or [])})}
        return self.c.post("/rua/labtask/assist", body)

    def readout(self, names):
        self.ready()
        return self.c.post("/rua/labtask/readout", {"ep": self.ep, "names": list(names)}).get("readout") or {}

    def mirror(self, calls, advance_s=0.0):
        """12-21 (mirror1): the lab time that passed and the instrument calls the lab task's text world completed, applied to the host
        scene's world (its runtime -> the build's joint mirror).  An old host without the route: reported, nothing else changes."""
        from rua.host2.client import HostError
        self.ready()
        try:
            return self.c.post("/rua/labtask/mirror", {"ep": self.ep, "calls": list(calls), "advance_s": float(advance_s)})
        except HostError as e:
            return {"error": str(e)[:300]}

    def finish(self):
        return {"verbs_run": len(self.rows)}


# ------------------------------------------------------------------------------------------------ terminal sources
class GoldTerminal:
    """The task's recorded gold command list, one top-level command per turn, then submit (chemlab rl/l6_eval.GoldAgent)."""
    name = "gold"

    def __init__(self, task, session):
        from chemlab.rl.l6_eval import GoldAgent
        from rua.host2.room.gold import room_gold
        self.g = GoldAgent(room_gold(task, getattr(session, "task_id", None)), session.ep)       # the places this room has

    def start(self, intro):
        self.g.start(intro)

    def act(self, observation):
        return self.g.act(observation)


def text_world_places(inv, world) -> dict:
    """a room variant's inventory ('text_world_places': {place: {"station": the text world's zone, "spot": the room station}}) names the room
    station a place of the text world stands at in this room, e.g. a decapping clamp beside the reactor its samples come from.  Only this world is told
    (the station table is shared between worlds: a copy); a verb there then walks to, and is planned from, that station.  {} without the field."""
    out, T = {}, getattr(world, "lab_stations", None)
    for pid, w in (inv.get("text_world_places") or {}).items():
        if T is None or pid not in world.places or w["spot"] not in T.stations:
            raise RuntimeError(f"text_world_places: {pid} -> {w}: no such place or room station")
        if "places" not in out:
            import copy

            T = world.lab_stations = copy.copy(T)
            T.places, out["places"] = dict(T.places), {}
        out["places"][pid] = [[world.places[pid].get("station"), T.places.get(pid)], [w["station"], w["spot"]]]
        world.places[pid] = {**world.places[pid], "station": w["station"]}
        T.places[pid] = w["spot"]
    return out


def text_world_spots(inv, world) -> dict:
    """as text_world_places, for ONE position of a place ('text_world_spots': {"hood_pad:P5": room station}): the task's own pad stands at another station of the same zone,
    e.g. beside the filter flask at the pump, where the flask the crystals go into is set down.  Only this world is told.  {} without the field."""
    rows, T = inv.get("text_world_spots") or {}, getattr(world, "lab_stations", None)
    if not rows:
        return {}
    import copy

    from chemlab.world import lab_stations as LS

    for key, spot in rows.items():
        pid, _, pos = key.partition(":")
        if T is None or pos not in (world.places.get(pid) or {}).get("positions", ()) or spot not in T.stations:
            raise RuntimeError(f"text_world_spots: {key} -> {spot}: no such position or room station")
    world.lab_stations = T = copy.copy(T)
    T.spots = dict(rows)
    if not hasattr(LS.spot_of, "by_position"):
        real = LS.spot_of

        def spot_of(world, loc, _depth=0):
            s = getattr(LS.table(world), "spots", None)
            k = f"{(loc or {}).get('place')}:{(loc or {}).get('position')}" if s else None
            return s[k] if s and k in s else real(world, loc, _depth)
        spot_of.by_position = True
        LS.spot_of = spot_of
        named = LS._loc_of_token                          # a robot's argument "hood_pad:P5" names the place only: with its position where the room gives that position a station of its own

        def _loc_of_token(world, t):
            loc, s = named(world, t), getattr(LS.table(world), "spots", None)
            return {**loc, "position": t.partition(":")[2]} if s and loc and loc.get("place") and t in s else loc
        LS._loc_of_token = _loc_of_token
    return {"spots": {k: [None, v] for k, v in rows.items()}}


def _vary() -> int:
    from rua.host2.room import vary as VY
    return VY.level()


def text_world_start(task_id, world) -> dict:
    """12-21 room round 4: the lab task's room inventory (rua/host2/room/inventories/<task>.json, 'text_world_start') names, for
    containers whose text-world start place the room does not have (lab 1's glassware cabinet), the bench spot where they physically
    stand; the text world is told so before the first command (the container's location; nothing else of the world changes), so the
    text world, where(), the facts and the end read-out name the same place.  -> {cid: [old, new]} of what was moved."""
    if world is None:
        return {}
    try:
        from rua.host2.room.port import inventory
        moves = (inventory(task_id) or {}).get("text_world_start") or {}
    except Exception:  # noqa: BLE001 - no room inventory: nothing to move
        return {}
    out = {}
    try:                                                 # an inventory's own text-world containers and holder items (rua/host2/paper.py; none without its fields)
        from rua.host2 import paper as _PP
        out.update(_PP.world_start(inventory(task_id) or {}, world))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"text_world_add / text_world_holds: {type(e).__name__}: {e}")
    out.update(text_world_places(inventory(task_id) or {}, world))
    out.update(text_world_spots(inventory(task_id) or {}, world))
    for cid, loc in moves.items():
        try:
            c = world.container(cid)
        except Exception:  # noqa: BLE001
            c = None
        if c is None or not isinstance(loc, dict) or not loc.get("place"):
            continue
        occ = world.occupant(dict(loc))
        occ = getattr(occ, "id", occ)
        if occ not in (None, cid) and (occ in out or occ not in moves):        # (two that change places: the other one moves in its turn)
            raise RuntimeError(f"text_world_start: {cid} -> {loc} is taken by {occ}")
        old = dict(c.location or {})
        c.location = dict(loc)
        out[cid] = [old, dict(loc)]
    return out


def terminal_factory(spec: str):
    """'gold' -> GoldTerminal; 'planner:MODULE:FACTORY' -> FACTORY (a planning model's adapter; loaded, never run here)."""
    if spec in (None, "", "gold"):
        return GoldTerminal
    if spec.startswith("planner:"):
        mod, _, fn = spec.split(":", 1)[1].rpartition(":")
        if not mod or not fn:
            raise ValueError("planner terminal: planner:MODULE:FACTORY")
        return getattr(importlib.import_module(mod), fn)
    raise ValueError(f"unknown terminal source {spec!r} (gold | planner:MODULE:FACTORY)")


def _verb_budget(n, inner=None):
    """A gate that lets n verbs be asked of the model, then stops the episode ('max_verbs')."""
    seen = [0]

    def gate(ex, spec, ctx):
        if seen[0] >= n:
            ex.stopping = "max_verbs"
            return False
        seen[0] += 1
        return inner(ex, spec, ctx) if inner is not None else True
    return gate


# ------------------------------------------------------------------------------------------------ one whole lab task
def agreement(w, verbs, readout, hand_parts=None, lids=None, covers=None) -> dict:
    """12-22: after the last command, what the scene shows against the lab's record for everything the task's verbs touched: where every
    item stands, upright and capped as recorded (not one still in a hand), every door / lid / sash / valve as its last done verb left it.
    12-23, with hand parts on (hand_parts: the simulator's setting): such a part is compared with the lab's record of it, by its joint's value
    (expand.recorded_joint): its last hand verb is not its end where the instrument moves it afterwards, and a lid that lifts 30 mm is open."""
    from . import expand as EXP
    from . import milestones as MS
    from .scene_port import part_of

    want, items, joints, hp = {}, set(), {}, EXP.hand_parts_on(hand_parts)
    for v in verbs:
        if not (v["verdict"].get("success") or (v.get("assist") or {}).get("done")):
            continue
        part = part_of(v)
        if part is not None:
            want[part[0]] = part[1]
            g = v.get("gesture") or {}
            if hp and g.get("joint") and isinstance(g.get("target"), (int, float)):
                joints[part[0]] = (v.get("instrument"), str(g["joint"]))
        elif v["verb_class"] in ("pick", "place", "uncap", "recap") and v.get("item") in w.containers:
            want[v["item"]] = None
    held = {v.get("item") for v in verbs[-1:] if v["verb_class"] == "pick"}
    for c in [c for c, x in want.items() if x is None]:
        items.add(c)
        want[c] = dict(MS.container_fact(w, c), upright=True)
    want = {k: x for k, x in want.items() if k not in held}
    got = readout(sorted(want)) if want else {}
    none = sorted(k for k in want if k not in items and (got.get(k) or {}).get("missing"))       # a valve this scene has no body for
    for k, x in want.items():
        if k in items and (got.get(k) or {}).get("capped", 0) is None:                           # so has the stopper of some vessels
            x["capped"] = None
    want = {k: x for k, x in want.items() if k not in none}
    near = {}
    for k, (iid, joint) in joints.items():
        r, h = EXP.recorded_joint(w, iid, joint, lids, covers), (got.get(k) or {}).get("joint")
        h = h.get(joint) if isinstance(h, dict) else h
        if k in want and r is not None and isinstance(h, (int, float)) and not isinstance(h, bool):
            near[k] = [] if abs(float(h) - r[0]) <= r[1] else [f"joint: lab record {r[0]:.4f}, scene {float(h):.4f}"]
    differ = {k: d for k, x in want.items() if (d := (near[k] if k in near else MS._agree(x, got.get(k))))}
    return {"checked": len(want), "agree": len(want) - len(differ), "differ": differ, **({"no_body": none} if none else {})}


def refs_dir(out, log=print, code=None) -> str:
    """Where a task's reference (its gold played once in the text world, for the budgets) is kept.  RUA_REFS_DIR not set: with the episode, played anew each time (the calcination: 4 to 5 minutes).
    Set: one folder for all simulators of a run, but only for the code that filled it: the folder's CODE_ID must be that of this tree (an empty folder gets it); else it is not used."""
    own, d = str(Path(out) / "_refs"), os.environ.get("RUA_REFS_DIR")
    if not d:
        return own
    d, f = Path(d), Path(code or Path(__file__).resolve().parents[3]) / "CODE_ID"
    mine = f.read_text().strip() if f.is_file() else ""
    if not mine:
        log(f"RUA_REFS_DIR {d}: this tree has no CODE_ID: not used")
        return own
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "CODE_ID").is_file() and not any(d.glob("*/gold_ref.json")):
        t = d / f".CODE_ID.{os.getpid()}"
        t.write_text(mine)
        os.replace(t, d / "CODE_ID")
    have = (d / "CODE_ID").read_text().strip() if (d / "CODE_ID").is_file() else "none"
    if have != mine:
        log(f"RUA_REFS_DIR {d}: filled by code {have}, this is {mine}: not used")
        return own
    return str(d)


def run_labtask(client, task_id, model_for, *, out_dir, terminal="gold", turns=SS.TURNS, stop_on_fail=False, max_commands=None,
                budgets=None, runner=None, on_start=None, log=print, timing_aid_commit_failed=False, cmd_timeout_s=None,
                verb_cap_s=None, on_fail=None, start_command=0, start_verb=0, stop_verb=0, impossible=None, gate=None, on_verb=None, max_verbs=None, walk="auto",
                host_runner=None, start_seed=None, hand_over=True) -> dict:
    """-> the record (also OUT/labtask.json).  The terminal's per-command wall limit is a driver budget derived from the command's
    work (shellkeep.CommandWatch): cmd_timeout_s = the time a command may spend OUTSIDE robot verbs (default 600 s, the harness
    value), verb_cap_s = the wall cap of one robot verb (default 3600 s); the shell's own fixed limit is lifted, and a command
    stopped for any reason never leaves the shell without the session's functions / variables (shellkeep.ShellKeeper).  runner: a HostRunner by default (tests may pass another runner with the same methods
    and a readout(names)); on_start(session): called once the text world is up (a no-simulator stand-in mirrors it).
    12-22: on_fail (refuse | stop | assist), start_command, start_verb, impossible, gate, on_verb: executor.py; max_verbs: the episode
    ends after so many verbs asked of the model; walk: 'auto' (verbs of class base are the driver's own, CONTRACT.md section 2a) |
    'model'; host_runner: more arguments of the HostRunner; start_seed: the task's own glassware dealt anew among its start places
    (rua/host2/room/starts.py; None = as the inventory writes them), the same on the host and here; hand_over: after a pick the robot did not
    manage the helper sets the item into its hand (executor.py; off = the item stays with the helper, as before 12-22 16:00)."""
    from robot_harness.core.paths import setup_chemlab
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    setup_chemlab()                                        # chemlab resolves its data relative to its root (cwd)
    from robot_harness.core.budgets import budgets_for
    from robot_harness.core.session import Session
    from robot_harness.envs.text.env import load_task

    from . import milestones as MS
    from .executor import LabTaskExecutor

    t0 = time.time()
    rec = {"task": task_id, "terminal": terminal if isinstance(terminal, str) else getattr(terminal, "name", "custom"),
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "end": None, "commands": [], "verbs": []}

    def save():
        rec["wall_s"] = round(time.time() - t0, 1)
        (out / "labtask.json").write_text(json.dumps(rec, indent=1, default=str))

    task = load_task(task_id)
    b = budgets_for(task, refs_dir(out, log), dict({"wall_s": None}, **(budgets or {})))
    rec["budgets"] = b
    runner = runner or HostRunner(client, model_for, turns=turns, out_dir=str(out / "sessions"), log=log,
                                  **dict({"beside": max(int(start_command or 0), int(start_verb or 0)) > 1, "start_seed": start_seed, "hand_over": hand_over}, **(host_runner or {})))
    from rua.host2.room.starts import set_start_seed
    set_start_seed(task_id, start_seed)
    rec["start_seed"] = start_seed
    if max_verbs is not None:
        gate = _verb_budget(int(max_verbs), gate)
    ex = LabTaskExecutor(runner=runner, stop_on_fail=stop_on_fail, log=log, timing_aid_commit_failed=timing_aid_commit_failed,
                         on_fail=on_fail, start_command=start_command, start_verb=start_verb, stop_verb=stop_verb, impossible=impossible, gate=gate,
                         on_verb=on_verb, walk=walk)
    stop_on_fail = ex.stop_on_fail
    rec["timing_aid_commit_failed"] = bool(timing_aid_commit_failed)
    rec["hand_over"] = bool(getattr(runner, "hand_over", hand_over))
    rec["on_fail"], rec["walk"], rec["start_command"], rec["start_verb"] = ex.on_fail, ex.walk, ex.start_command, ex.start_verb
    s = Session(task_id, str(out / "chemlab"), ex, budgets=b, world_seed=L6_SEED if task_id.startswith("l6_") else None)
    from . import shellkeep as SK
    watch = SK.CommandWatch(s, ex, base_s=float(cmd_timeout_s or SK_BASE_S), verb_cap_s=float(verb_cap_s or SK_VERB_CAP_S))
    keeper = SK.ShellKeeper(s, log=log)
    rec["cmd_limit"] = {"outside_verbs_s": watch.base_s, "per_verb_s": watch.verb_cap_s, "shell_limit": "lifted (driver budget)"}
    term_cls = terminal_factory(terminal) if isinstance(terminal, str) or terminal is None else terminal
    reason = None
    try:
        intro = s.start()
        rec["text_world_start"] = text_world_start(task_id, s.world)
        rec["ep"] = getattr(runner, "ep", None)
        if on_start is not None:
            on_start(s)
        term = term_cls(task, s)
        term.start(intro)
        obs = None
        while True:
            reason = s.over_budget()
            if reason:
                break
            if max_commands is not None and len(rec["commands"]) >= int(max_commands):
                reason = "max_commands"
                break
            a = term.act(obs)
            if a.get("tool") == "submit":
                reason = "submit"
                break
            n_trace = len(ex.trace)
            keeper.before()
            watch.start()
            try:
                turn = s.act({"tool": "bash", "command": a.get("command") or "", "timeout_s": SHELL_LIMIT_LIFTED_S})
            finally:
                stopped = watch.stop()
            note = keeper.after(turn.get("exit") if isinstance(turn, dict) else None)
            s.record()
            ex.mirror_time(len(rec["commands"]) + 1)          # 12-21 (mirror1): the command's lab time into the scene's world
            obs = turn["observation"]
            if stopped:
                obs = f"{obs}\n[the command was stopped: {stopped}]"
            if note:
                obs = f"{obs}\n[{note}]"
            verbs = [v for t in ex.trace[n_trace:] for v in t["verbs"]]
            rec["commands"].append({"i": len(rec["commands"]) + 1, "command": (a.get("command") or "")[:300], "exit": turn["exit"],
                                    "verbs": len(verbs), "failed": [{"k": v["k"], "verb_class": v["verb_class"], "code": v["verdict"].get("code")}
                                                                     for v in verbs if not v["verdict"].get("success")],
                                    **({"stopped": stopped} if stopped else {}), **({"shell_restored": note} if note else {})})
            if ex.stopping:
                reason = ex.stopping
                break
            if (ex.failed and stop_on_fail) or (ex.infra and not timing_aid_commit_failed):
                reason = "infra_error" if ex.infra else "verb_failed"
                break
            save()
    except Exception as exc:  # noqa: BLE001 - judged on the lab as it is
        import traceback
        reason, rec["error"] = "driver_error", traceback.format_exc()[-3000:]
    res = s.finish(reason, b.get("ref_lab_s"))
    check = json.loads((out / "chemlab" / "run" / "check.json").read_text()) if (out / "chemlab" / "run" / "check.json").is_file() else {}
    w = s.world
    names = MS.readout_names(task_id, w) if w is not None else []
    try:
        ro = runner.readout(names) if names and hasattr(runner, "readout") else {}
        rec["end_readout"] = ro
    except Exception as exc:  # noqa: BLE001
        ro, rec["end_readout_error"] = None, f"{type(exc).__name__}: {exc}"
    if w is not None and hasattr(runner, "readout") and not ex.infra:
        try:
            rec["agreement"] = agreement(w, [v for t in ex.trace for v in t["verbs"]], runner.readout, getattr(runner, "hand_parts", None), getattr(runner, "lids", None), getattr(runner, "covers", None))
        except Exception as exc:  # noqa: BLE001 - a report, never the episode's end
            rec["agreement"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    rec["milestone_kinds"] = MS.kinds(task_id)
    rec["score"] = MS.score(task, check, w, ro) if check else None
    rec["chemlab"] = {k: res.get(k) for k in ("passed", "score", "phi", "reward", "lab_time_s", "failure_codes", "executor_codes",
                                               "gates_failed", "checks_failed")}
    rec["verbs"] = [dict({k: v.get(k) for k in ("k", "verb_class", "verb", "item", "target", "station", "instruction", "source")},
                         step=t["step"], verdict=v.get("verdict"), wall_s=v.get("wall_s"),
                         **{k: v[k] for k in ("assisted", "because", "assist", "by", "event", "arrival", "from_place") if k in v}) for t in ex.trace for v in t["verbs"]]
    rec["failed_at"], rec["infra_at"] = ex.failed, ex.infra
    rec["assists"], rec["ahead"] = dict(ex.assists), ex.ahead_done
    # a score with any assistance is not the task done by the robot (CONTRACT.md section 4)
    rec["assisted_verbs"] = sum(1 for v in rec["verbs"] if (v.get("assisted") or v.get("assist")) and v.get("by") != "auto" and v.get("because") != "already there")
    rec["walks"] = {"auto": sum(1 for v in rec["verbs"] if v.get("by") == "auto"), "put_right": sum(1 for v in rec["verbs"] if v.get("event"))}
    if ex.failed is not None:
        cmd = next((c for c in rec["commands"] if c["i"] == ex.failed.get("step")), None)
        rec["failed_at"] = dict(ex.failed, command=(cmd or {}).get("command"))
    finished = reason == "submit"
    rec["end"] = ("task_finished" if finished else reason) if reason != "verb_failed" else "verb_failed"
    hc = getattr(runner, "c", None)
    try:
        getattr(runner, "ready", lambda: None)()       # stopped before the scene was up: it is waited for, then closed
    except Exception as e:  # noqa: BLE001
        rec["open_error"] = f"{type(e).__name__}: {e}"[:400]
    rec["ep"] = getattr(runner, "ep", None)
    if hc is not None and rec["ep"]:
        try:
            if finished:
                rec["finish"] = hc.post("/rua/labtask/finish", {"ep": runner.ep})
            closed = hc.post("/rua/close", {"ep": runner.ep})
            rec["host_steps"], rec["task_finished"] = closed.get("steps"), closed.get("task_finished")
            rec["task_success"] = bool(rec["task_finished"]) and not rec["assisted_verbs"] and bool(rec["chemlab"].get("passed"))
        except Exception as e:  # noqa: BLE001 - a host that is gone has nothing to close
            rec["close_error"] = getattr(e, "body", None) or f"{type(e).__name__}: {e}"[:300]
    else:
        rec["task_finished"] = finished
    save()
    return rec
