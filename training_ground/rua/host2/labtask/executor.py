"""LabTaskExecutor: the chemlab world's robot hook for a lab-level task - no step index.

    chemlab validates a robot verb / an instrument operation -> WorldHook -> LabTaskExecutor.execute / .instrument
        -> expand.Expander: the robot verbs it becomes (explicit base moves where the room station changes)
        -> runner.run(spec, ctx) for each verb in order: the verdict of the verb's own skill pack (a physical read-out)
        -> all verbs succeeded: ok (the text world applies the command's effect); a verb failed: the command is refused with that
           verb's code (the text world applies nothing of it), the rest of its verbs are not run

What happens after a failed verb (on_fail; rua/rl_lab/CONTRACT.md section 4):
    refuse   as above (the default)          stop     the task's later verbs are refused too, the driver ends the episode
    assist   the verb stays failed in every record; the runner's helper (runner.assist, host route /rua/labtask/assist, assist.py)
             puts the scene into the verb's finished state and the command goes on.  An item the robot did not get into its hand is
             set into the hand by the helper (HostRunner(hand_over=True), the driver's --hand-over on; assist.give: a recorded grip, held
             by the fingers alone): the pick stays failed, the verbs after it are asked as ever.  Where no grip fits, or with hand-over
             off, the item stays with the helper: the verbs that need it in the hand are assisted without asking (assisted: true,
             because: k of that verb).  Also not asked: verbs of a class the body cannot do (impossible(spec)) and every verb before the start
             (start_command, or start_verb = its place in the task's verb list): answered at once, put into the scene in one go
             before the first asked verb.
An assisted verb is never a success.
Walks (verbs of class base) are the driver's own (walk = 'auto', the default; CONTRACT.md section 2a): runner.walk carries them out through
the host's routes and the base pack judges them; no model call.  They are marked by: 'auto'; one that fails is the environment's doing,
never the model's: put right by the helper in every on_fail mode (event: 'walk_failed').  One that lost what the hand held (event:
'item_dropped'): the helper sets it into the hand again, else keeps it (the verbs that need it are assisted, because: k of the walk).

Runners (one object with start / run / finish): RecordRunner (every verb recorded and answered success - the worklist compile, no
robot), StandInRunner (tests: answers from a function), run.HostRunner (a live host2 host: one step session per verb).
The executor never names a robot; the runner decides who carries a verb out."""
from __future__ import annotations

import math
import time

from robot_harness.executors.base import Executor, Result

from . import expand as EXP
from . import places as PL
from . import leaves as LV
from . import told as TD
from .assist import PRESS_PART


class RecordRunner:
    """Every verb recorded and answered success (no robot): the text world goes on exactly as in text mode."""

    def __init__(self):
        self.verbs = []

    def start(self, task_id, world, start_station):
        return {"start_station": start_station}

    def run(self, spec, ctx):
        self.verbs.append(spec)
        return {"success": True, "code": "OK", "by": "record"}

    def finish(self):
        return {}


class StandInRunner(RecordRunner):
    """Tests / no-robot smokes: verdict(spec) -> True | False | dict (a failure's code / message)."""

    def __init__(self, verdict):
        super().__init__()
        self.verdict = verdict

    def run(self, spec, ctx):
        self.verbs.append(spec)
        v = self.verdict(spec)
        if v is True or v is None:
            return {"success": True, "code": "OK", "by": "standin"}
        if v is False:
            return {"success": False, "code": "SKILL_FAILED", "by": "standin"}
        return dict({"success": False, "code": "SKILL_FAILED", "by": "standin"}, **v)


ON_FAIL = ("refuse", "stop", "assist")


class LabTaskExecutor(Executor):
    name = "labtask"
    hooks_instruments = True

    def __init__(self, runner=None, stop_on_fail=False, gesture_planner=None, log=print, timing_aid_commit_failed=False, on_fail=None,
                 start_command=0, start_verb=0, stop_verb=0, impossible=None, gate=None, on_verb=None, walk="auto", **_):
        """on_fail / start_command / start_verb / impossible / walk: module doc.  gate: called gate(ex, spec, ctx) before every verb that
        is asked of the model (it may wait: rounds, rua/rl_lab/CONTRACT.md section 5) -> False: the driver is told to stop, nothing
        more is done.  on_verb(entry): called at once after every verb."""
        if walk not in ("auto", "model"):
            raise ValueError(f"walk is 'auto' or 'model', not {walk!r}")
        self.walk = walk
        self.stop_verb = int(stop_verb or 0)           # the episode ends before this verb of the task's list (evaluation: one stretch per simulator)
        self.on_fail = on_fail or ("stop" if stop_on_fail else "refuse")
        if self.on_fail not in ON_FAIL:
            raise ValueError(f"on_fail is one of {', '.join(ON_FAIL)}, not {on_fail!r}")
        stop_on_fail = self.on_fail == "stop"
        self.start_command, self.start_verb = int(start_command or 0), int(start_verb or 0)
        self.impossible, self.gate, self.on_verb = impossible, gate, on_verb
        self.stopping = None           # why the driver must stop (the gate said so)
        self.in_hand = None            # the item the text world has in the hand now, followed verb by verb
        self.helper = None             # {item, because}: the helper has that item, the robot's hands do not
        self.ahead = {"specs": [], "mirror": []}   # verbs / instrument calls answered but not yet put into the scene
        self.assists = {"after_fail": 0, "not_asked": 0, "not_done": 0, "handed": 0, "not_handed": 0}
        self.n_verb = 0                # every verb so far, asked or not (the place in the task's verb list)
        self.places = None             # 12-23: places.Places of the task's list: the count follows the list also where a refused command's verbs never happened
        self.paused_since, self.paused_s = None, 0.0        # waiting between rounds: the CommandWatch leaves it out
        self.runner = runner if runner is not None else RecordRunner()
        # TIMING AID ONLY (not a mode the training uses): a failed verb is recorded, the command's other verbs still run and
        # the command is committed in the text world, so one rollout reaches and times every verb of the task
        self.timing_aid = bool(timing_aid_commit_failed)
        self.stop_on_fail = bool(stop_on_fail)
        self.gesture_planner = gesture_planner
        self.log = log
        self.trace = []                # one entry per hooked call: {step, call, verbs: [spec + verdict], status}
        self.failed = None             # the first failed verb: {step, k, verb_class, code, ...}
        self.infra = None              # the first verb the host could not serve: {step, k, n, code, message}
        self.ahead_done = None         # how the commands before the start command were put into the scene
        self.ex = None
        self.world = None
        self.verb_since = None         # wall clock of the verb in flight (the driver's CommandWatch reads these two)
        self.verb_wall_s = 0.0         # wall seconds of all verbs run so far
        self._door_call = None         # 12-21 (mirror1): (iid, capability) of the call in flight whose verbs include a door verb
        self._door_parts = {}          # {joint: where that call leaves it} of the parts its verbs gave to a hand
        self.told = TD.on()            # (HOST2_PARTS_TOLD, told.py): the scene's world is told of them too
        self._queue_mirror = False
        self.mirrored = []             # 12-21 (mirror1): one entry per completed instrument call: pushed to the host scene or why not

    # ---------------------------------------------------------------- life cycle
    def start_episode(self, task_id, world, episode_dir, info):
        self.task_id, self.world, self.trace, self.failed = task_id, world, [], None
        # 12-22 (HOST2_HAND_PARTS): the simulator's setting holds for its driver (HostRunner.hand_parts); a runner without one: this process's own
        self.ex = EXP.Expander(world, gesture_planner=self.gesture_planner, hand_parts=getattr(self.runner, "hand_parts", None),
                               collar=getattr(self.runner, "collar", None),      # HOST2_AUTOSORB_COLLAR: the same way
                               gc_sampler=getattr(self.runner, "gc_sampler", None), told=getattr(self.runner, "parts_told", None),      # (told.py): the same way
                               covers=getattr(self.runner, "covers", None),      # (rua/host2/cover_repairs.py): the same way
                               leaves=LV.units(task_id, getattr(self.runner, "right_leaf", None)),      # (leaves.py): the same way
                               atr_sample=getattr(self.runner, "atr_sample", None),      # (HOST2_ATR_SAMPLE, rua/host2/room/atr_unit.py): the same way
                               ika_knobs=getattr(self.runner, "ika_knobs", None),      # (HOST2_IKA_KNOBS, rua/host2/ika_knobs.py): the same way
                               lids=getattr(self.runner, "lids", None))      # (rua/host2/lid_holds.py): the same way      # 12-22 gc_sampler (HOST2_GC_SAMPLER): the same way
        self.told = TD.on(getattr(self.runner, "parts_told", None))      # the simulator's word holds for its driver
        self.start = self.runner.start(task_id, world, self.ex.start_station)
        self._t_sync = self._now()         # 12-21 (mirror1): the text world's lab time last passed to the scene's world

    def end_episode(self, summary):
        out = {"executor": self.name, "verbs": sum(len(t["verbs"]) for t in self.trace), "failed": self.failed,
               "symbolic_ops": len(self.ex.symbolic) if self.ex else 0, "unexpanded": list(self.ex.unexpanded) if self.ex else [],
               "mirrored": self.mirrored, "on_fail": self.on_fail, "assists": dict(self.assists), "ahead": self.ahead_done}
        try:
            out["runner"] = self.runner.finish()
        except Exception as exc:  # noqa: BLE001
            out["runner_error"] = f"{type(exc).__name__}: {exc}"
        return out

    # ---------------------------------------------------------------- the helper (on_fail = assist)
    def is_ahead(self, step) -> bool:
        """Is the next verb of command ``step`` before the place the model starts at?"""
        return int(step or 0) < self.start_command or self.n_verb + 1 < self.start_verb

    def not_asked(self, spec):
        """-> why this verb is not asked of the model: k of the verb after which the helper has the item it needs, 'impossible: KEY'
        (rua/rl_lab/doable), or None (it is asked)."""
        if self.on_fail != "assist" and not (self.helper or {}).get("event"):
            return None
        if self.helper is not None and self.helper["item"] in (spec.get("item"), spec.get("held"), spec.get("target")) \
                and spec["verb_class"] not in ("base", "door", "press"):
            return self.helper["because"]
        key = self.impossible(spec) if self.impossible is not None and self.on_fail == "assist" else None
        return f"impossible: {key}" if key else None

    def _helped(self, spec, because) -> dict:
        """The runner's scene put into the verb's finished state -> the helper's answer; who has the item afterwards is kept."""
        f = getattr(self.runner, "assist", None)
        t0 = time.time()
        if f is None:
            a = {"done": False, "why_not": "this runner has no helper"}
        else:
            try:
                a = dict(f([spec], holding=self.in_hand if self.helper is None else None) or {})
            except Exception as exc:  # noqa: BLE001 - the scene could not be reached: the command is refused, the record says why
                a = {"done": False, "infra": True, "why_not": f"{type(exc).__name__}: {exc}"[:400]}
        a["wall_s"] = round(time.time() - t0, 3)
        if a.get("done") and a.get("helper"):
            self.helper = {"item": a["helper"], "because": because}
        if a.get("handed"):                            # the item set into the robot's hand (assist.give), or why it was not
            self.assists["handed" if a["handed"].get("ok") else "not_handed"] += 1
        if not a.get("done"):
            self.assists["not_done"] += 1
        return a

    def _hand(self, spec):
        """What the text world has in the hand once this verb is committed."""
        if spec["verb_class"] == "pick":
            self.in_hand = spec.get("item")
        elif spec["verb_class"] == "place":
            self.in_hand = None
        if self.in_hand is None or (self.helper is not None and self.helper["item"] != self.in_hand):
            self.helper = None

    def flush_ahead(self):
        """The commands before the start command, put into the scene in one call (their net effect: assist.net)."""
        q, self.ahead = self.ahead, {"specs": [], "mirror": []}
        if not q["specs"] and not q["mirror"]:
            return None
        f = getattr(self.runner, "assist", None)
        t0 = self.paused_since = time.time()           # not the command's time (shellkeep.CommandWatch): the scene may still be opening
        try:
            getattr(self.runner, "ready", lambda: None)()
            t1 = time.time()
            a = dict(f(q["specs"], holding=None, mirror=q["mirror"]) or {}) if f is not None else {"done": False, "why_not": "this runner has no helper"}
        except Exception as exc:  # noqa: BLE001
            a, t1 = {"done": False, "infra": True, "why_not": f"{type(exc).__name__}: {exc}"[:400]}, t0
        finally:
            self.paused_s, self.paused_since = self.paused_s + time.time() - t0, None
        a["scene_waited_s"], a["wall_s"] = round(t1 - t0, 3), round(time.time() - t1, 3)
        if self.in_hand and a.get("held") != self.in_hand:
            self.helper = {"item": self.in_hand, "because": "start_command"}
        self.ahead_done = {"verbs": len(q["specs"]), "calls": sum(len(m["calls"]) for m in q["mirror"]), **a}
        return self.ahead_done

    # ---------------------------------------------------------------- the verbs
    def _run(self, ctx, call, specs) -> Result:
        entry = {"step": ctx.step, "call": call, "verbs": [], "status": "ok", "t_lab_s": ctx.t_lab_s}
        self.trace.append(entry)
        broken = self.infra is not None and not self.timing_aid
        if (self.stopping or broken or (self.failed is not None and self.stop_on_fail)) and specs:
            entry["status"] = "TASK_STOPPED"
            return Result.failure("TASK_STOPPED", "the driver was stopped; nothing moved." if self.stopping or broken else
                                  "the task stopped at an earlier failed robot verb; nothing moved.")
        ahead = self.is_ahead(ctx.step)
        for spec in specs:
            if self.places is not None:
                self.places.set(self, spec, ctx.step)
            if self.stop_verb and self.n_verb + 1 >= self.stop_verb:
                self.stopping, entry["status"] = "stop_verb", "TASK_STOPPED"
                return Result.failure("TASK_STOPPED", "the driver was stopped; nothing moved.")
            ahead = self.is_ahead(ctx.step)
            if not ahead:
                self.flush_ahead()
            why = "start_command" if ahead else self.not_asked(spec)
            auto = why is None and self.walk == "auto" and spec["verb_class"] == "base" and callable(getattr(self.runner, "walk", None))
            if why is None and not auto and self.gate is not None and self.gate(self, spec, ctx) is False:
                self.stopping = self.stopping or "gate"
                entry["status"] = "TASK_STOPPED"
                return Result.failure("TASK_STOPPED", "the driver was stopped; nothing moved.")
            t0 = time.time()
            self.verb_since = t0
            help_ = event = None
            try:
                if auto:
                    v = self.runner.walk(spec, ctx) or {}
                    if not v.get("success") and not v.get("infra"):
                        event = "item_dropped" if v.get("code") == "CARRY_LOST" else "walk_failed"
                        help_ = self._helped(spec, spec["k"])
                        if self.helper is not None and self.helper["because"] == spec["k"]:
                            self.helper["event"] = event
                elif why is None:
                    v = self.runner.run(spec, ctx) or {}
                    if v.get("already"):               # (already.py): the part stands where the step wants it: the command goes on, nobody's verb
                        why, help_ = "already there", {"done": True, "how": f"already there: {v['already'].get('part')} stands at {v['already'].get('value')}"}
                        self.assists["already_there"] = self.assists.get("already_there", 0) + 1
                    elif not v.get("success") and not v.get("infra") and self.on_fail == "assist":
                        self.assists["after_fail"] += 1
                        help_ = self._helped(spec, spec["k"])
                else:
                    v = {"success": False, "code": "ASSISTED", "by": "helper"}
                    self.assists["not_asked"] += 1
                    if ahead:
                        self.ahead["specs"].append(spec)
                        help_ = {"done": True, "queued": True}
                    else:
                        help_ = self._helped(spec, why if not str(why).startswith("impossible") else spec["k"])
            except Exception as exc:  # noqa: BLE001 - the runner could not serve the verb: infra, the robot's state unknown
                v = {"success": False, "code": "EXECUTOR_ERROR", "infra": True, "message": f"{type(exc).__name__}: {exc}"[:600]}
            finally:
                self.verb_wall_s += time.time() - t0
                self.verb_since = None
            self.n_verb += self.places is None or spec["k"] <= PL.OUT        # a verb that is not in the list takes no place in it
            e = dict(spec, verdict={k: v.get(k) for k in ("success", "code", "message", "progress", "by", "infra", "end", "ep_step", "sim_s",
                                                                                      "host_wall_s")
                                    if k in v}, wall_s=round(time.time() - t0, 3), n=self.n_verb)
            if why is not None:
                e.update(assisted=True, because=why)
            if auto:
                src = help_ if help_ is not None else v     # where the hands wait at the station (CONTRACT.md 2a): ready | carry | tucked
                e.update(by="auto", **({"event": event} if event else {}), **{k: v[k] for k in ("touched",) if v.get(k)},
                         **{k: src[k] for k in ("arrival", "arrival_hands") if src.get(k)})
            if help_ is not None:
                e["assist"] = {k: help_.get(k) for k in ("done", "how", "why_not", "wall_s", "helper", "held", "handed", "queued", "arrival")
                               if help_.get(k) is not None}
            if v.get("other_leaf"):                         # (HOST2_OTHER_LEAF, leaves.py): what the helper did after the verdict
                e["other_leaf"] = v["other_leaf"]
                self.assists["other_leaf"] = self.assists.get("other_leaf", 0) + 1
            entry["verbs"].append(e)
            if self.on_verb is not None:
                self.on_verb(dict(e, step=ctx.step, t0=t0, **{k: v[k] for k in ("reward", "turns", "turn_cap", "old_turns", "model_waited_s", "timing", "controls", "in_hands", "start", "near", "opening", "varied", "cap_along", "earlier", "stop", "stop_at", "strayed") if v.get(k) is not None}))
            ok = bool(v.get("success")) or bool(help_ and help_.get("done"))
            if ok:
                self._hand(spec)
            if not v.get("success") and why is None and self.failed is None and not (auto and ok):
                self.failed = {"step": ctx.step, "k": spec["k"], "verb_class": spec["verb_class"], "verb": spec["verb"],
                               "item": spec.get("item"), "station": spec.get("station"), "code": str(v.get("code") or "SKILL_FAILED"),
                               "infra": bool(v.get("infra")), "instruction": spec.get("instruction")}
            if v.get("infra") and self.infra is None:      # the first verb the simulator broke at: there the task goes on (gate.drive)
                self.infra = {"step": ctx.step, "k": spec["k"], "n": self.n_verb, "message": v.get("message"), "code": v.get("code")}
            if not ok:
                code = str(v.get("code") or "SKILL_FAILED")
                if why is not None:
                    code, v = "ASSIST_FAILED", dict(v, message=(help_ or {}).get("why_not"))
                entry["status"] = code
                if self.timing_aid:
                    continue
                self._where_now(spec, v)
                delta, facts = (None, []) if v.get("infra") else self.physical_after(specs[:specs.index(spec) + 1])
                res = Result.failure(code, refusal_message(spec, code, v.get("message"))[:800], world_delta=delta)
                res.details.update(labtask={"k": spec["k"], "verb_class": spec["verb_class"], "infra": bool(v.get("infra")),
                                            "readout": facts})
                entry["after_failure"] = {"world_delta": delta, "readout": facts, "station": self.ex.station if self.ex is not None else None}
                return res
        if not specs and call.get("verb") in ("fit-needle", "remove-needle") and __import__("os").environ.get("HOST2_NEEDLE_STEP", "0") == "1":
            # 12-23 (rua/host2/needle_step.py): the text world's own needle step is told to the scene in its order (before a start command: with
            # the verbs before it); no robot verb, nothing judged.  Off (default): as before, the scene is not told
            self._queue_mirror = ahead
            entry["mirror"] = [{"robot_verb": call["verb"], "host": self._push([{"robot_verb": call["verb"], "args": [str(a) for a in call.get("args") or []] + [x for k_, v_ in (call.get("kwargs") or {}).items() for x in ("--" + str(k_), str(v_))]}])}]
        if not specs and call.get("verb") in ("person-load", "person-unload"):
            # the lab's person moves a vessel (no robot, nothing judged): the scene is told, in order with the verbs before it
            args = [str(a) for a in call.get("args") or []]
            if ahead and len(args) > 1:                 # its net effect: the vessel at that place (assist.net)
                self.ahead["specs"].append({"k": None, "verb_class": "place", "verb": call["verb"], "item": args[0], "target": args[1]})
            else:
                self._queue_mirror = False
                entry["mirror"] = [{"robot_verb": call["verb"], "host": self._push([{"robot_verb": call["verb"], "args": args}])}]
        return Result.success(details={"labtask_verbs": len(specs)})

    # ---------------------------------------------------------------- text world -> scene (12-21 mirror1)
    MIRROR_OPS = ("invoke", "write")
    OK_STATUSES = ("succeeded", "accepted", "running")

    def _mirror_after(self, iid, request, ctx):
        """An instrument call the text world completed (the 'after' phase: the runtime answered; a refused 'before' never gets here,
        so a failed verb pushes nothing) is sent to the host, which applies the same call to its scene's world through the evaluator
        (chemlab's instrument_call effect, principal 'evaluator'): the scene's runtime changes as the text world's did and the
        build's joint mirror (BridgedJointSync) moves the parts, as in the index path where the scene's own world ran the command.
        Not sent: a call whose verbs include a door verb (the robot moved that part itself; the mirror must not move it again; with
        HOST2_PARTS_TOLD=1 it is sent marked by_hand, and moves nothing: told.py), a
        cancel (the operation ids are the text world's), a call the runtime did not take."""
        req = dict(request or {})
        cap = req.get("capability")
        resp = req.get("response") or {}
        door, self._door_call = self._door_call, None
        parts, self._door_parts = self._door_parts, {}
        self._queue_mirror = self.is_ahead(getattr(ctx, "step", 0))
        e = {"step": getattr(ctx, "step", None), "instrument": iid, "capability": cap, "arguments": req.get("arguments") or {},
             "status": resp.get("status")}
        if req.get("op", "invoke") not in self.MIRROR_OPS or not cap:
            e["skipped"] = f"op {req.get('op')!r} not mirrored"
        elif resp.get("status") not in self.OK_STATUSES:
            e["skipped"] = "the runtime did not take it"
        elif door == (iid, cap) and self.told and parts:
            e["by_hand"] = parts
            e["host"] = self._push([{"instrument": iid, "capability": cap, "arguments": e["arguments"], "by_hand": parts}])
        elif door == (iid, cap):
            e["skipped"] = "door verb: the robot moved the part"
        else:
            e["host"] = self._push([{"instrument": iid, "capability": cap, "arguments": e["arguments"]}])
        self.mirrored.append(e)
        if self.trace:
            self.trace[-1].setdefault("mirror", []).append({k: v for k, v in e.items() if k != "arguments"})

    def _now(self):
        try:
            return float(self.world.backend.now())
        except Exception:  # noqa: BLE001
            return None

    def _push(self, calls):
        """calls + the lab time since the last push -> the runner's scene (runner.mirror); None when the runner has no scene."""
        send = getattr(self.runner, "mirror", None)
        if send is None:
            return None
        now, last = self._now(), getattr(self, "_t_sync", None)
        adv = max(0.0, now - last) if now is not None and last is not None else 0.0
        if self._queue_mirror:                           # before the start command: goes with the verbs (flush_ahead)
            self.ahead["mirror"].append({"calls": list(calls), "advance_s": round(adv, 6), "after": len(self.ahead["specs"])})      # after: the verbs queued before it (told.StartDoors)
            self._t_sync = now
            return {"queued": True}
        self.flush_ahead()
        try:
            out = send(calls, advance_s=round(adv, 6))
        except Exception as exc:  # noqa: BLE001 - the text world goes on; the record says the scene was not told
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if now is not None and not (isinstance(out, dict) and out.get("error")):
            self._t_sync = now
        return out

    def mirror_time(self, step=None):
        """After a command (text-only ones and waits included): the lab time it took, passed to the scene's world, so the runtimes
        there finish what they were doing as the text world's did (a door drive, a warm-up).  Nothing when no time passed."""
        self._queue_mirror = self.is_ahead(step)
        now, last = self._now(), getattr(self, "_t_sync", None)
        if now is None or last is None or now - last <= 1e-6 or getattr(self.runner, "mirror", None) is None:
            return None
        e = {"step": step, "time_only": True, "advance_s": round(now - last, 3), "host": self._push([])}
        self.mirrored.append(e)
        return e

    # ---------------------------------------------------------------- after a failed verb (12-20 round 2)
    def _where_now(self, spec, v):
        """Where the body stands after a failed verb, for the next expansion: a failed non-base verb at one station leaves it there;
        after a failed base move (or a verb spanning stations) it is not known -> None, so the next verb that needs a station gets
        an explicit base move (the base pack drives from wherever the body is)."""
        if self.ex is None:
            return
        if spec["verb_class"] == "base" or spec.get("spans_stations") or v.get("infra"):
            self.ex.station = None
        else:
            self.ex.station = spec.get("station") or self.ex.station

    def physical_after(self, specs_run) -> tuple:
        """The failed command applies nothing in the text world, but the objects are where the robot left them: the containers the
        command's verbs worked on are read out physically and the text world is told where they really are (chemlab's failure
        effect, world/executor.py apply_effect: 'containers' -> location / posture).  -> (world_delta or None, read-out facts)."""
        w = self.world
        reader = getattr(self.runner, "readout", None)
        if w is None or reader is None:
            return None, []
        names = []
        for s in specs_run:
            for n in (s.get("item"), s.get("held"), s.get("target")):
                if isinstance(n, str) and n in (getattr(w, "containers", None) or {}) and n not in names:
                    names.append(n)
        part = part_of(specs_run[-1]) if specs_run else None        # 12-21 (labtask3): the failed door / press verb's moving part
        if part is not None:
            names.append(part["read"])
        if not names:
            return None, []
        try:
            ro = reader(names) or {}
        except Exception as exc:  # noqa: BLE001 - no read-out: nothing is applied (the text world keeps what it had)
            return None, [{"error": f"{type(exc).__name__}: {exc}"[:300]}]
        from robot_harness.executors.rua import loc_text
        conts, facts = {}, []
        delta = {}
        for n in names:
            f = ro.get(n) or {}
            facts.append(dict(f, name=n))
            if f.get("missing"):
                continue
            if part is not None and n == part["read"]:
                n = len(delta.get("instrument_call") or [])
                part_effect(w, part, f, delta, told=(getattr(self.ex, "lids", None), getattr(self.ex, "covers", None)) if self.told else None)
                new = (delta.get("instrument_call") or [])[n:]
                if self.told and new:                  # where the hand left it: to the scene's own world too, which moves nothing for it
                    self._queue_mirror = False
                    v = _joint_value(f, part["joint"])
                    e = {"step": self.trace[-1]["step"] if self.trace else None, "failed_verb": specs_run[-1].get("k"), "instrument": part["iid"],
                         "capability": new[-1]["capability"], "arguments": new[-1]["arguments"], "by_hand": {part["joint"]: v}}
                    e["host"] = self._push([{"instrument": c["instrument"], "capability": c["capability"], "arguments": c["arguments"], "by_hand": {part["joint"]: v}}
                                            for c in new])
                    self.mirrored.append(e)
                continue
            c = w.containers[n]
            sub = {}
            loc = physical_location(f)
            if loc is not None and _norm_place(loc_text(c.location)) != _norm_place(f.get("place") if not f.get("held") else "hand"):
                sub["location"] = loc
            if f.get("upright") is False and c.info.get("posture") != "lying":
                sub["posture"] = "lying"
            elif f.get("upright") is True and c.info.get("posture") == "lying":
                sub["posture"] = "upright"
            if sub:
                conts[n] = sub
        if conts:
            delta["containers"] = conts
        if not delta.get("facts"):
            delta.pop("facts", None)
        return (delta or None), facts

    def execute(self, verb, args, ctx) -> Result:
        specs = self.ex.flush_goto() + self.ex.robot_verb(verb, args, ctx.kwargs, ctx.plan, ctx.holding)
        return self._run(ctx, {"verb": verb, "args": list(args), "kwargs": dict(ctx.kwargs or {})}, specs)

    def instrument(self, iid, phase, request, ctx):
        if phase == "after":
            self._mirror_after(iid, request, ctx)
            return None
        if phase != "before":
            return None
        self._door_call, self._door_parts = None, {}
        n_sym = len(self.ex.symbolic)
        specs = self.ex.flush_goto() + self.ex.instrument_op(iid, dict(request))
        sym = self.ex.symbolic[n_sym:]             # calls with no gesture: text-only, recorded where they happened (one entry each)
        for s in sym:
            self.trace.append({"step": ctx.step, "call": {"verb": "instrument", "instrument": iid, "capability": (s.get("capabilities") or
                                                          [request.get("capability")])[0], "op": request.get("verb")}, "verbs": [],
                               "status": "symbolic", "notes": s.get("notes"), "t_lab_s": ctx.t_lab_s})
        if any(s.get("verb_class") == "door" for s in specs):
            self._door_call = (iid, request.get("capability"))      # the robot moves this call's part itself: not mirrored after it
            self._door_parts = TD.of_specs(specs, iid)              # (HOST2_PARTS_TOLD: told, by_hand)
        if not specs:
            return None
        return self._run(ctx, {"verb": "instrument", "instrument": iid, "capability": request.get("capability"),
                               "op": request.get("verb")}, specs)


# ---------------------------------------------------------------------------------------------- refusal text / read-out places
def refusal_message(spec, code, pack_message=None) -> str:
    """What the terminal shows for a failed verb: what was asked, that it was not achieved, the judge's code and its own factual
    message - never how to do it."""
    asked = str(spec.get("instruction") or f"{spec.get('verb_class')} {' '.join(map(str, spec.get('args') or []))}").strip()
    out = f"not achieved: {asked.rstrip('.')} (the robot's {spec.get('verb_class')} step was judged {code})."
    if pack_message:
        out += f" {str(pack_message).strip()}"
    return out


# ---------------------------------------------------------------------------------------------- 12-21 (labtask3): a failed door / press
# A failed door or press verb may leave the part partly moved.  After the failure the part's joint is read out physically and the
# text world is told the value (chemlab's failure effect: an instrument's own state through an evaluator instrument_call, as
# world/executor.py apply_effect does for a measured part; a storage unit's door angle through part_moves_world.apply_measured,
# chemlab's own 'where the hand really left the part').  The joint -> text value maps are the build's own (instrument_ops):
#   sash_joint = sash.height_m * k (instrument_ops._sash, k read from that function), oven_door_joint = lid.angle_rad (_door_to),
#   door_<side>_joint = door.<side>.opening_m (_xpr_set_door; the door keys toggle that door: _xpr_door), storage door joints in rad
#   = the text world's door angle in degrees (lab_stations door open_deg <-> the swing gesture's target).
# Thresholds below which nothing is said are the build functions' own no-op bands (_sash 0.005 m, _door_to 0.02 rad).
PART_TEXT = {
    ("esco_efa5uduvw", "sash_joint"): {"obs": "sash.height_m", "cap": "sash.set", "arg": "height_m", "scale": "sash", "band": 0.005,
                                       "unit": "m"},
    ("agilent_gc8890b", "oven_door_joint"): {"obs": "lid.angle_rad", "cap": "lid.set_angle", "arg": "angle_rad", "scale": 1.0,
                                             "band": 0.02, "unit": "rad"},
    ("mt_xpr204e", "door_left_joint"): {"obs": "door.left.opening_m", "cap": "scene.set_door", "arg": "opening_m", "scale": 1.0,
                                        "band": 0.005, "unit": "m", "extra": {"side": "left"}, "max": 0.109},
    ("mt_xpr204e", "door_right_joint"): {"obs": "door.right.opening_m", "cap": "scene.set_door", "arg": "opening_m", "scale": 1.0,
                                         "band": 0.005, "unit": "m", "extra": {"side": "right"}, "max": 0.109},
}
STORAGE_BAND_DEG = math.degrees(0.02)          # the _door_to no-op band (0.02 rad) in the text world's degrees


def part_of(spec):
    """The moving part a door / press verb works on -> {kind, read (the read-out name), ...}; None for other verbs and for keys with
    no moving part (standby, tare: their state is the instrument's own)."""
    cls = spec.get("verb_class")
    iid = spec.get("instrument")
    if not iid:
        return None
    if cls == "door" and spec.get("verb") in ("open-door", "close-door"):
        return {"kind": "storage", "unit": iid, "read": iid}
    if cls == "door":
        j = (spec.get("gesture") or {}).get("joint")
        if not j:
            return None
        return {"kind": "instrument", "iid": iid, "joint": j, "read": f"{iid}:{j[:-6] if j.endswith('_joint') else j}"}
    if cls == "press":
        g = spec.get("gesture") or {}
        j = PRESS_PART.get((iid, g.get("key") or spec.get("item")))
        if not j:
            return None
        return {"kind": "instrument", "iid": iid, "joint": j, "read": f"{iid}:{j[:-6]}"}
    return None


def _joint_value(fact, joint=None):
    """A read-out fact's joint value: {'joint': {name: v}} (the room) or {'joint': v}; the named joint, else the largest magnitude."""
    j = fact.get("joint")
    if isinstance(j, dict):
        if not j:
            return None
        if joint and joint in j:
            return float(j[joint])
        return float(max(j.values(), key=lambda x: abs(float(x))))
    return None if j is None else float(j)


def _sash_k():
    import sys
    IO = sys.modules.get("matterix_tasks.chemlab_embodied.instrument_ops")
    if IO is None:
        EXP.lab_planner()
        IO = sys.modules["matterix_tasks.chemlab_embodied.instrument_ops"]
    return float(IO._sash({"height_m": 1.0}, {})[0]["goal"])


def part_effect(w, part, fact, delta, told=None):
    """Compare the physical part with the text world's value; when they differ beyond the build's no-op band, add the failure
    effect to delta (instrument_call / facts) or, for a storage door, apply chemlab's measured door angle.  told (HOST2_PARTS_TOLD: the
    simulator's lids, covers): a part of expand.HAND_PARTS has its value recorded too, by its own command (expand.measured_call)."""
    v = _joint_value(fact, part.get("joint"))
    if v is None:
        return
    facts = delta.setdefault("facts", [])
    if part["kind"] == "storage":
        from chemlab.world import part_moves_world as PMW
        unit = part["unit"]
        deg = math.degrees(abs(v))
        was = PMW.door_deg(w, unit)
        if abs(deg - was) > STORAGE_BAND_DEG:
            PMW.apply_measured(w, f"{unit}:door", round(deg, 1))
            facts.append(f"the door{'s' if isinstance(fact.get('joint'), dict) and len(fact['joint']) > 1 else ''} of {unit} "
                         f"physically stand{'' if isinstance(fact.get('joint'), dict) and len(fact['joint']) > 1 else 's'} at "
                         f"{deg:.0f} deg (read out after the failed verb)")
        return
    t = PART_TEXT.get((part["iid"], part["joint"]))
    if t is None:
        facts.append(f"{part['read']} physically reads {v:.4f} (read out after the failed verb)")
        c = EXP.measured_call(w, part["iid"], part["joint"], v, *told) if told is not None else None
        if c is not None:
            delta.setdefault("instrument_call", []).append(dict(c, principal="evaluator"))
        return
    scale = _sash_k() if t["scale"] == "sash" else float(t["scale"])
    val = v / scale
    if t.get("max") is not None:                    # the XPR's doors slide 0.150 m as the real ones (host2/balance_repairs.py); its runtime's door numbers end at 0.109 = wholly open
        from rua.host2 import balance_repairs as _BR

        val = min(float(t["max"]), val / _BR.scale(part["iid"], part["joint"]))
    obs = ((w.backend.evaluator_read(part["iid"]) or {}).get("observations") or {}).get(t["obs"])
    obs = obs.get("value") if isinstance(obs, dict) else obs
    if obs is not None and abs(float(obs) - val) <= t["band"]:
        return
    args = dict(t.get("extra") or {}, **{t["arg"]: round(val, 4)})
    delta.setdefault("instrument_call", []).append({"instrument": part["iid"], "capability": t["cap"], "arguments": args,
                                                    "principal": "evaluator"})
    facts.append(f"{part['read']} physically stands at {val:.3f} {t['unit']} (read out after the failed verb)")


def _norm_place(p):
    p = (str(p) if p is not None else "").strip()
    if p in ("hand", "the gripper", "gripper"):
        return "hand"
    if p in ("floor", "the floor") or p.startswith("floor_"):
        return "floor"
    return p


def physical_location(fact):
    """A read-out fact {place, held, ...} (scene_port.readout) -> a chemlab effect location, None when the place is not known."""
    if fact.get("held") or _norm_place(fact.get("place")) == "hand":
        return {"robot": "gripper"}
    p = _norm_place(fact.get("place"))
    if not p:
        return None
    if p == "floor":
        return "floor"
    if p == "loose":
        return {"loose": {}}
    return p

