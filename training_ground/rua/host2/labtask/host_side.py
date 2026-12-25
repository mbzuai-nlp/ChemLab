"""The host's lab-task routes: a whole lab task on the room scene, one robot verb after another, with NO step index.

    POST /rua/labtask/open     {task, start_station?, split?}   the lab-task episode on the room scene (scene_port.open) -> {ep, ...}
    POST /rua/labtask/verb     {ep, spec}                       the verb's step opens on the LIVE scene (the open one, if any, is judged
                                                                first) -> the start reply of a step (instruction, facts, state, class)
    POST /rua/act, /rua/check, /rua/observe                     the core's routes on the open verb's session, unchanged
    POST /rua/labtask/end_verb {ep}                             the open verb judged by its own skill pack -> {readout, verdict}
    POST /rua/labtask/readout  {ep, names}                      physical facts of named things now (scene_port.readout)
    POST /rua/labtask/mirror   {ep, calls, advance_s}           (12-21 mirror1) between verbs: the text world's lab time and the
                                                                instrument calls it completed, applied to the scene's world (port.
                                                                apply_calls) so the build's joint mirror moves the parts
    POST /rua/labtask/walk     {ep, spec} a verb of class base carried out by the host itself, no model: the
                                                                verb's step opens, arms tucked, the body placed at the station with what
                                                                it holds, the base pack judges it -> end_verb's answer + the outcomes
    POST /rua/labtask/assist   {ep, spec | specs, holding?, mirror?}
                                                                (assist.py) between verbs: the scene is put into the finished
                                                                state of a verb that failed (or was not asked), or of a whole stretch of
                                                                the task (specs + the text world's instrument calls of it: mirror)
                                                                -> {done, how, why_not, held, helper, ...}
    POST /rua/labtask/finish   {ep}                             the task's last command is done: later verbs -> TASK_FINISHED
    POST /rua/close            {ep}                             (host2's close sends a lab-task episode here) ends it, the record

Body-neutral: the spec is the task side's verb (expand.py); the session is the scene port's; nothing names a robot.  The episode is
kept in the core's episode table (EP) as kind 'verb' (so the core's idle watch and its 'no diagnostics on a whole-task verb' rule
apply unchanged); between verbs EP['sess'] is an idle placeholder whose close reports nothing done.  UNINDEXED_ROBOT_CALL / NOT_FIRST_STEP
never apply: there is no index here.  Pure Python: host.py binds it to its EP / lock / errors; the tests bind it to a dict."""
from __future__ import annotations

import functools
import json
import os
import re
import time
import uuid
from pathlib import Path

from . import scene_port as SP
from rua.host2 import balance_repairs as BR
from . import stand_clear as STC

KIND = "verb"


def index_form(row, port=None) -> dict:
    """12-21 (labtask3): a lab-task verb in the form an index step of the same class has, so the pack's begin / facts / judge read
    the same fields (an index step: base args [station]; pick / uncap / recap / swirl args [container] + container; place args
    [target] + container; valve args [cylinder, open|close]; pour plan container / source / target; door / press: the instrument
    is the live scene's key).  Fills only what is missing, from the verb's own item / target / station; never a new value."""
    r = dict(row)
    cls, item, tgt = r.get("verb_class"), r.get("item"), r.get("target")
    args, plan = list(r.get("args") or []), dict(r.get("plan") or {})
    if cls == "base" and not args and r.get("station"):
        args = [r["station"]]
    elif cls in ("pick", "uncap", "recap", "swirl") and item:
        args = args or [item]
        r.setdefault("container", item)
    elif cls == "place" and item:
        args = args or ([tgt] if tgt else [])
        r.setdefault("container", item)
        plan.setdefault("container", item)
    elif cls == "valve" and not args and item:
        args = [item] + ([str(tgt)] if tgt is not None else [])
    elif cls == "pour" and item:
        plan.setdefault("container", item)
        plan.setdefault("source", item)
        if tgt:
            plan.setdefault("target", tgt)
        r.setdefault("container", item)
    elif cls in ("pipette", "scrape") and item:
        plan.setdefault("source", item)
        plan.setdefault("container", item)
        if tgt:
            plan.setdefault("target", tgt)
    if cls in ("door", "press") and r.get("instrument") and port is not None:
        g = dict(r.get("gesture") or {})
        if cls == "door" and g.get("kind") == "swing" and not g.get("unit") and r.get("verb") in ("open-door", "close-door"):
            g["unit"] = r["instrument"]
        key = SP.scene_key(port, r["instrument"])
        if key and key != r["instrument"]:
            g.setdefault("unit", r["instrument"])
            r["instrument"] = key
        r["gesture"] = g or r.get("gesture")
    r["args"], r["plan"] = [str(a) for a in args], plan
    return r


def lost_at_set_down(verdict, outs) -> dict:
    """HOST2_SET_DOWN_LOST (room/route.py _lost_there): the words for the row of a walk that lost its load as the robot was set down; {} = the verdict says already where, nothing was lost, or the switch is off."""
    gone = next((g for g in ((x.get("route") or {}).get("lost_at_set_down") for x in outs) if g), None)
    return {"message": f"{', '.join(gone)} came out of the hand when the robot was set down."} if gone and verdict.get("code") == "CARRY_LOST" and not verdict.get("message") else {}


class _Idle:
    """EP['sess'] between two verbs of a lab-task episode."""

    log, over = [], None

    def close(self):
        return {"readout": {"success": None, "code": "NO_VERB_OPEN", "final": True}, "primitives": 0, "primitive_counts": {},
                "sim_s": 0.0, "wall_s": 0.0}

    def check(self):
        return {"readout": {"success": None, "code": "NO_VERB_OPEN", "final": False}}

    def observe(self):
        return {"state": {}}

    def act(self, action):
        from rua.bodies._twohand import contract as TC
        raise TC.ContractError("no verb is open in this lab-task episode: /rua/labtask/verb first")


class LabTaskRoutes:
    def __init__(self, EP, lock, err, *, out_dir, body, record=lambda row: None, log=print, classes=None, port=None):
        """EP: the core's episode table; lock: its lock; err(code, message) -> an exception the host answers with its HTTP status."""
        self.EP, self.lock, self.err, self.out, self.body = EP, lock, err, Path(out_dir), body
        self.record, self.log, self._port = record, log, port
        if classes is None:
            from rua import api as A
            classes = A.RUA_CLASSES
        self.classes = tuple(classes)

    def port(self):
        return self._port if self._port is not None else SP.get()

    # ---------------------------------------------------------------- helpers
    def _lt(self, req):
        if self.EP.get("id") is None:
            raise self.err("NO_EPISODE", "no open episode")
        if req.get("ep") != self.EP["id"]:
            raise self.err("NO_EPISODE", f"episode {req.get('ep')!r} is not the open one")
        lt = self.EP.get("labtask")
        if not lt or lt.get("ep") != self.EP["id"]:
            raise self.err("CONTRACT", "this route is for a lab-task episode (/rua/labtask/open)")
        self.EP["t_last"] = time.time()
        return lt

    def _end_open(self, lt, how):
        """Judge the open verb (its session's close = the pack's read-out), record it; -> the entry or None."""
        row = lt.get("open")
        if row is None:
            return None
        s = self.EP.get("sess")
        t0 = time.time()
        try:
            out = s.close() or {}
        except Exception as exc:  # noqa: BLE001 - an infra failure of the judge: recorded, the verb gets no verdict
            out = {"readout": {"success": False, "code": "HOST_ERROR", "message": f"{type(exc).__name__}: {exc}"[:600], "infra": True}}
        ro = out.get("readout") or {}
        acts = [{"i": x.get("i"), "action": x.get("action"), "status": (x.get("outcome") or {}).get("status")}
                for x in list(getattr(s, "log", []) or [])]
        e = {"n": row["n"], "id": row["id"], "verb_class": row["verb_class"], "station": row.get("station"), "item": row.get("item"),
             "instruction": row.get("instruction"), "verdict": {"success": bool(ro.get("success")), "code": ro.get("code"),
                                                                 "progress": ro.get("progress"), "message": ro.get("message")},
             "readout": ro, "actions": acts, "primitives": out.get("primitives"), "sim_s": out.get("sim_s"), "ended_by": how,
             "wall_s": round(time.time() - float(lt.get("t_verb") or t0), 2), "infra": bool(ro.get("infra"))}
        # 12-20 round 2: where the verb's host wall time went (timing only): the route parts (session build, facts, state, judge) and
        # the session's main-thread jobs by name (phase_timer.timed sessions; absent for other sessions)
        tm = dict(lt.pop("_t_parts", None) or {}, close_s=round(time.time() - t0, 4))
        if getattr(s, "phase_s", None):
            tm["jobs_s"], tm["jobs_n"] = dict(s.phase_s), dict(getattr(s, "phase_n", {}) or {})
        e["timing"] = tm
        lt["verbs"].append(e)
        if ro.get("success"):                      # HOST2_CONTENT_MASS=1: what the verb moved weighs in the other vessel now
            from rua.host2.room import content_mass as CMA

            if CMA.on() and row["verb_class"] in CMA.MOVES:
                try:
                    p = self.port()
                    e["weighs_g"] = p.Q.submit(lambda: CMA.passed(p._inner(), [row], p.body[0]), timeout=60.0)
                except Exception as exc:  # noqa: BLE001
                    e["weighs_g"] = f"{type(exc).__name__}: {exc}"[:200]
        lt["open"], lt["_reward_end"] = None, getattr(s, "reward_end", None)
        self.EP.update(sess=_Idle(), step={"id": f"{lt['task']}/idle"})
        if ro.get("success") and row["verb_class"] == "door":      # HOST2_OTHER_LEAF=1 (leaves.py): judged; now the cupboard's other leaf, by the helper
            from . import leaves as LV

            f = LV.follow(self.port(), row)
            if f:
                e["other_leaf"] = f
        t1 = time.time()
        self._append(lt, e)
        self._write(lt, full=False)
        e["timing"]["record_s"] = round(time.time() - t1, 4)
        return e

    WRITE_EVERY_S = 20.0      # 12-20 round 2: the whole labtask.json is rewritten at most this often during a run (and always at
    #                           open / finish / close); each verb's entry is appended to verbs.jsonl at once.  The final file is the
    #                           same; a per-verb rewrite grew with the run (O(n^2) over 364 verbs)

    def _append(self, lt, e):
        d = Path(lt["dir"])
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "verbs.jsonl", "a") as f:
            f.write(json.dumps(e, default=str) + "\n")

    def _write(self, lt, full=True):
        now = time.time()
        if not full and now - float(lt.get("_t_write") or 0.0) < self.WRITE_EVERY_S:
            return
        lt["_t_write"] = now
        d = Path(lt["dir"])
        d.mkdir(parents=True, exist_ok=True)
        (d / "labtask.json").write_text(json.dumps({k: v for k, v in lt.items() if k != "open" and not k.startswith("_")}, indent=1,
                                                   default=str))

    # ---------------------------------------------------------------- routes
    def r_open(self, req):
        with self.lock:
            if self.EP.get("id") is not None:
                raise self.err("BUSY", f"episode {self.EP['id']} is open; close it first")
            task = req.get("task")
            if not task or not str(task).startswith("l6_"):
                raise self.err("CONTRACT", "/rua/labtask/open needs a lab-level task id (task: 'l6_...')")
            room = os.environ.get("HOST2_SCENE") or ""
            if re.fullmatch(r"room:lab\d+", room) and re.match(r"l6_lab\d+_", task) and not task.startswith(f"l6_{room[5:]}_"):
                raise self.err("CONTRACT", f"{task} is a task of another lab than this simulator's room ({room}); start it with HOST2_SCENE=room:{task.split('_')[1]}")
            ep = "L" + uuid.uuid4().hex[:11]
            d = self.out / "rua_episodes" / ep
            t0 = time.time()
            from rua.host2.room.starts import set_start_seed
            set_start_seed(task, req.get("start_seed"))        # where the task's own glassware starts; None: as written
            from rua.host2.room import vary as VY
            if req.get("start_seed") is not None and "vary" in req and (int(req["vary"] or 0) >= 2) != (VY.level() >= 2):      # a seed deals other places where only one of the two varies the room
                raise self.err("CONTRACT", f"HOST2_VARY is {VY.level()} in this simulator and {req['vary']} in the driver: with a start seed both need the same")
            VY.begin(req.get("start_seed"))                    # HOST2_VARY=2: and where the things of its stations stand on their benches
            try:
                info = self.port().open(task, req.get("start_station")) or {}
            except Exception as exc:  # noqa: BLE001
                raise self.err("SCENE_BUILD_FAILED", f"room scene not opened: {type(exc).__name__}: {exc}"[:600]) from None
            info["warm_s"] = self._warm()
            self.port().lab_task = task                                # the port knows its task (cap_spot.stands_of, HOST2_CAP_FROM_STAND)
            if req.get("start_seed") is not None:
                info["start_seed"] = req["start_seed"]
                if VY.packs():
                    info["varied_mm"] = dict(VY.STATE["record"])
            lt = {"ep": ep, "task": task, "body": self.body, "dir": str(d), "start_station": req.get("start_station"), "open_info": info,
                  "open_wall_s": round(time.time() - t0, 2), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "verbs": [], "open": None,
                  "finished": False, "k": 0}
            self.EP.update(id=ep, sess=_Idle(), gold=None, step={"id": f"{task}/idle"}, split=req.get("split") or "train",
                           t_last=time.time(), reset=None, t0=time.time(), kind=KIND, labtask=lt)
            self._write(lt)
            self.log(f"labtask open {task} ep={ep} ({self.body}) at {req.get('start_station')}: {str(info)[:300]}")
            return {"ep": ep, "task": task, "body": self.body, "kind": "labtask", "scene": info, "split": self.EP["split"]}

    def _warm(self):
        """12-22: where every handled thing of the room may stand is worked out once per scene, by the first look at the room (70-90 s): done
        here, so that it is not a verb's time."""
        q = getattr(self.port(), "Q", None)
        if q is None:
            return None
        from rua.isaac import checks as CH
        t0 = time.time()
        try:
            q.submit(lambda: CH.snapshot(self.port()._inner(), skip=[]), timeout=1200)
        except Exception as exc:  # noqa: BLE001 - then the first verb pays for it
            self.log(f"labtask open: warm-up failed ({type(exc).__name__}: {exc})"[:300])
        try:                                                 # the arm's way finder reads the room once a session (5 s)
            q.submit(lambda: getattr(self.port().body[0], "warm", lambda: None)(), timeout=600)
        except Exception as exc:  # noqa: BLE001 - then the first motion does it
            self.log(f"labtask open: way finder not warm ({type(exc).__name__}: {exc})"[:300])
        return round(time.time() - t0, 1)

    def r_verb(self, req):
        with self.lock:
            lt = self._lt(req)
            if lt["finished"]:
                raise self.err("TASK_FINISHED", f"the last command of {lt['task']} is done; /rua/close ends the episode")
            spec = dict(req.get("spec") or {})
            cls = spec.get("verb_class")
            if cls not in self.classes:
                raise self.err("CONTRACT", f"verb class {cls!r} has no skill pack on this host ({', '.join(self.classes)})")
            self._end_open(lt, "next_verb")
            lt["k"] += 1
            n = lt["k"]
            row = {"id": f"{lt['task']}/v{n}/{cls}", "task": lt["task"], "n": n, "verb_class": cls,
                   "call": "goto" if cls == "base" else ("instrument" if spec.get("verb") == "instrument" else "execute"),
                   **{k: spec.get(k) for k in ("verb", "args", "item", "instrument", "target", "gesture", "station", "stations",
                                               "held", "plan", "instruction", "source", "k")}}
            row["args"] = list(row.get("args") or [])
            row["plan"] = dict(row.get("plan") or {})
            nx = self._next_places(lt, [spec], before=cls != "pick")
            if nx and cls == "pick":
                row["plan"]["next_place"] = nx
            sub = Path(lt["dir"]) / f"verb_{n:04d}_{cls}"
            from . import already as AT, assist as AS
            from . import tube_at_rest as TR
            from .. import light_bodies as LBW
            from . import varystart as VS                  # HOST2_VARY=1 (a training's tries only): the things near the robot off the middle of their places
            vary = VS.V.level() > 0 and cls != "base" and bool(req.get("trains") or VS.V.in_exams())
            varied = {"things": VS.begin_things(self.port(), VS.key_of(lt, spec, req.get("trains")), spec)} if vary else None
            brought = AS.cap_along(self.port(), spec)      # HOST2_CAP_ALONG=1: a recap whose cap lies at another bench: beside the container
            LBW.before_verb(self.port(), spec)             # HOST2_LIGHT_BODY_WHEN=1: the many solver passes of the 2 mL vials only in a step that takes one up
            rested = TR.before_verb(self.port(), spec, lt.setdefault("_rested", {}))      # HOST2_TUBE_AT_REST=1: a gas tube the verb names stands as it stays, before anything is measured
            snap = self._snapshot(lt)              # 12-22: what the helper puts back when this verb fails (assist.py); not a physics step
            lt["_snap_k"] = spec.get("k")
            t0 = time.time()
            try:
                row = index_form(row, self.port())
                BR.verb_row(row)                               # HOST2_BALANCE_REPAIR=1: a balance door's goal in metres of its real travel, the sentence with it
                there = AT.ask(self.port(), row)               # HOST2_ALREADY_THERE=1: a door or valve that stands where the step wants it: nothing to do
                if there:
                    from . import leaves as LV

                    lt["k"] -= 1
                    f = LV.follow(self.port(), row) if cls == "door" else None      # HOST2_OTHER_LEAF=1
                    return {"ep": lt["ep"], "verb_class": cls, "instruction": row.get("instruction"), "already": there, "labtask": True, **({"other_leaf": f} if f else {})}
                stood = STC.before_verb(self.port(), row)      # HOST2_STAND_CLEAR=1: clear of the swing of the door it is to work
                if vary and not req.get("near"):
                    varied["stand"] = VS.begin_stand(self.port(), row, stood, VS.key_of(lt, spec, req.get("trains")))      # and the robot a little beside the end of its walk, its empty hands a little elsewhere
                sess = self.port().session(row, str(sub))
                if req.get("trains") and not any(brought.get(w) for w in ("along_m", "crowded", "astray")):      # HOST2_CAP_NO_WAY=1: a recap whose cap lies where no hand can take it
                    brought = AS.cap_no_way(self.port(), dict(row, item=spec.get("item") or row.get("item")), sess) or brought
                near = self._near(row, req.get("near"), sess) if req.get("near") else None      # 12-22 nearstart.py (training only): the hand already near
                opening = self._opening(lt, row, sess) if req.get("trains") and (near is None or near.get("start") == "far") else None      # HOST2_START_OPENING: the empty hands not wide open
            except Exception as exc:  # noqa: BLE001
                lt["k"] -= 1
                raise self.err("SCENE_BUILD_FAILED", f"the verb's session was not built: {type(exc).__name__}: {exc}"[:600]) from None
            t1 = time.time()
            lt["open"], lt["t_verb"] = row, t1
            self.EP.update(sess=sess, step=row, t_last=time.time())
            try:
                with SP.facts_context(self.port(), dict(getattr(sess, "step", None) or row), sess):
                    facts = sess.facts()
            except Exception as exc:  # noqa: BLE001
                facts = f"- (facts not available: {type(exc).__name__})"
            if near and near.get("says"):                      # (mishapstart.py): which place "where it stood" means, when the container lay as the step began
                facts = f"{facts}\n{near['says']}"
            t2 = time.time()
            state = sess.state()
            t3 = time.time()
            # timing only (12-20 round 2): the start's jobs are on the session (phase_s) from here on; the route parts go to the entry
            lt["_t_parts"] = {"snapshot_s": snap, "session_s": round(t1 - t0, 4), "facts_s": round(t2 - t1, 4), "state_s": round(t3 - t2, 4),
                              "start_jobs_s": dict(getattr(sess, "phase_s", None) or {})}
            return {"ep": lt["ep"], "step_task": row["id"], "verb_class": cls, "instruction": row.get("instruction"), "facts": facts,
                    "state": state, "n": n, "body": self.body, "split": self.EP.get("split"), "cameras": {}, "labtask": True,
                    "station": row.get("station"), "verbs_done": len(lt["verbs"]), **({"stood": stood} if stood else {}),
                    **({"cap_along": brought} if brought.get("along_m") or brought.get("crowded") or brought.get("astray") or brought.get("no_way") or brought.get("error") else {}),
                    **({"turns_as": sess.ctx["turns_as"]} if (getattr(sess, "ctx", None) or {}).get("turns_as") else {}),      # a kind within the class (rua/host2/step_session.py turn_budget)
                    **({"start": near["start"], "near": near} if near else {}), **({"opening": opening} if opening else {}), **({"varied": varied} if varied else {}), **({"rested": rested} if rested else {})}

    def _opening(self, lt, row, sess):
        """A training try whose empty hands begin in another opening than wide open (openstart.py); None: off, not drawn, or no simulator."""
        from . import openstart as OS_

        port = self.port()
        if OS_.share() <= 0.0 or getattr(port, "Q", None) is None:
            return None
        seed = (lt.get("open_info") or {}).get("start_seed")
        key = f"{lt['ep'] if seed is None else seed}|{lt['task']}|{row.get('k')}|{row.get('n')}"

        def job():
            import torch

            with torch.inference_mode():
                return OS_.begin(port, row, sess, key)
        return port.Q.submit(job, timeout=600.0)

    def _next_places(self, lt, specs, before=False) -> dict | None:
        """(skills/_next_place.py; both settings off: nothing): the port knows from here on where the task sets a thing down behind the last of these verbs (before: from that verb
        on), for the grips the helper hands over and the hand a pick begins with; -> that place of the last verb's own item (a pick's fact, HOST2_NEXT_PLACE_FACT=1 only)."""
        from rua.skills import _next_place as NP

        from rua.host2 import syringe_plunger as SPL                    # what the task does next with a syringe (SPL.next_act)

        port = self.port()
        if not (NP.on(NP.GRIP) or NP.on(NP.FACT) or SPL.on()) or not hasattr(port, "__dict__"):
            return None
        last = max((s for s in specs if isinstance(s.get("k"), int)), key=lambda s: s["k"], default={})
        k = last["k"] - bool(before) if last and NP.same(lt["task"], last, getattr(port, "other_step", None)) else None          # (a number of another list: nothing is said)
        port.next_task, port.next_k = lt["task"], k
        if not (NP.on(NP.GRIP) or NP.on(NP.FACT)):
            return None
        port.next_for = functools.partial(NP.next_of, lt["task"], k)
        return NP.next_of(lt["task"], k, last.get("item")) if NP.on(NP.FACT) else None

    def _near(self, row, level, sess) -> dict:
        """The body put where a later stage of the verb begins, after the verb's contact sensing was made and before its facts and state are read."""
        from . import nearstart as NS

        port = self.port()
        if getattr(port, "Q", None) is None:
            return {"start": "far", "asked": level, "why_not": "no simulator"}

        def job():
            import torch

            from .. import let_fall as LF

            with torch.inference_mode():
                try:
                    return NS.begin(port, row, level, sess)
                finally:
                    LF.anew(sess)                                          # HOST2_FALL_ANEW: what the start itself let go is no fall of this try
        return port.Q.submit(job, timeout=600.0)

    def r_end_verb(self, req):
        with self.lock:
            lt = self._lt(req)
            e = self._end_open(lt, "end_verb")
            if e is None:
                raise self.err("CONTRACT", "no verb is open")
            return {"ep": lt["ep"], "readout": e["readout"], "verdict": e["verdict"], "n": e["n"], "primitives": e["primitives"],
                    "sim_s": e.get("sim_s"), "wall_s": e.get("wall_s"), "reward": lt.pop("_reward_end", None), **({"other_leaf": e["other_leaf"]} if e.get("other_leaf") else {})}

    # ---------------------------------------------------------------- 12-22: automatic walks (CONTRACT.md section 2a)
    WALK_BACK_M = (0.0, 0.05, 0.10, 0.15)      # further from the bench when the placed body touches something standing there

    def r_walk(self, req):
        from ..room import carry as CY
        with CY.walking():
            return self._walk(req)

    def _walk(self, req):
        """The verb through the same session, contract and judge as any verb: the arms into the walking pose with what the hands hold,
        then the base control, both placed, not driven (HandBody.walk_pose, else the body's own tuck; route.walk_whole).  Something the
        placed body pushed is put back and the body stands further from the bench."""
        from . import assist as AS
        spec = dict(req.get("spec") or {})
        if spec.get("verb_class") != "base":
            raise self.err("CONTRACT", "/rua/labtask/walk is for verbs of class base")
        t0 = time.time()
        self.r_verb(req)
        with self.lock:
            lt = self._lt(req)
            s, outs, touched = self.EP["sess"], [], {}
            bs = getattr(s, "bs", None)
            try:
                if bs is not None:
                    bs.walk_whole, bs.walk_to = True, spec["station"]      # walk_to: a body may hold what it carries where the station has room for it
                o = AS.walk_pose(self.port()) if bs is not None else None
                if o is None:
                    o = s.act({"control": "tuck"})["outcome"]
                outs.append(o)
                try:                                   # a station whose middle is no place to arrive at (rua/bodies/<body>/stands.json, verb "base"; behind the row's own setting)
                    from . import stands as _ST
                    ws = _ST.walk(getattr(self.port().SC.STATE["adapter"], "name", None), spec["station"], lt.get("task"))
                except Exception:  # noqa: BLE001 - then the middle of the line, as always
                    ws = None
                if ws is None and o.get("status") == "reached":        # HOST2_WALK_ASIDE: a door of the station that stands open hangs into the middle of its line
                    try:
                        pt = self.port()                               # as one job: asked from this thread there is no stage and every shape counted as "not free" (lab 4)
                        if getattr(pt, "Q", None) is not None:       # no simulator (the stand-in): no door and no shape to ask
                            ws = pt.Q.submit(lambda: AS.walk_aside(pt, spec["station"]), timeout=600.0)
                    except Exception as exc:  # noqa: BLE001 - then the middle of the line, as always
                        print(f"[host2] walk aside: {type(exc).__name__}: {exc}", flush=True)
                for back in self.WALK_BACK_M if o.get("status") == "reached" else ():
                    a = {"control": "base", "station": spec["station"], "u_m": 0.0 if ws is None else ws[0]}
                    if back or ws is not None:
                        v = getattr(getattr(s, "ad", None), "v_default", None) if ws is None else ws[1]
                        if v is None:
                            break
                        a["v_m"] = round(float(v) + back, 3)
                    o = s.act(a)["outcome"]
                    outs.append(o)
                    if o.get("status") != "reached":
                        break
                    moved = AS.pushed(self.port(), lt.get("_snap"), spec["station"])
                    if not moved:
                        break
                    touched[f"{back:.2f}"] = moved[:6]
            except Exception as exc:  # noqa: BLE001 - judged as the scene stands; the driver then has the helper
                outs.append({"control": "walk", "status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:300]})
            finally:
                if bs is not None:
                    bs.walk_whole, bs.walk_to = False, None
            if outs and outs[-1].get("status") == "reached":
                s.final_hold_s = 0.0                   # the placement ended with its own settling steps
            e = self._end_open(lt, "walk")
            said = lost_at_set_down(e["verdict"], outs)
            e["verdict"], e["readout"] = dict(e["verdict"], **said), dict(e["readout"], **said)
            arr = {}
            if e["verdict"].get("success"):            # judged where it stands; then the hands go where a hand step starts (HandBody.ready_pose)
                try:
                    arr = AS.arrive(self.port())
                except Exception as exc:  # noqa: BLE001 - the hands stay as the walk left them
                    arr = {"arrival": "tucked", "error": f"{type(exc).__name__}: {exc}"[:300]}
                    self.log(f"labtask: no ready posture: {arr['error']}")
                lost = arr.pop("lost", None)
                if lost:                               # held to the station and gone now: for the driver as lost on the walk
                    bad = {"success": False, "code": "CARRY_LOST", "message": f"{', '.join(lost)} came out of the hand when the arms went to their waiting posture."}
                    e["verdict"], e["readout"] = dict(e["verdict"], **bad), dict(e["readout"], **bad)
            keep = ("control", "status", "reason", "message", "steps")
            return {"ep": lt["ep"], "readout": e["readout"], "verdict": e["verdict"], "n": e["n"], "step_task": e["id"], "sim_s": e.get("sim_s"),
                    "wall_s": round(time.time() - t0, 3), "outcomes": [{k: x.get(k) for k in keep if x.get(k) is not None} for x in outs],
                    **({"arrival": arr.pop("arrival"), "arrival_hands": arr} if arr.get("arrival") else {}), **({"touched": touched} if touched else {})}

    def r_readout(self, req):
        lt = self._lt(req)
        names = [str(n) for n in req.get("names") or []]
        try:
            return {"ep": lt["ep"], "readout": self.port().readout(names)}
        except Exception as exc:  # noqa: BLE001
            raise self.err("HOST_ERROR", f"read-out failed: {type(exc).__name__}: {exc}"[:600]) from None

    def r_mirror(self, req):
        """12-21 (mirror1): {ep, calls: [{instrument, capability, arguments}]} - instrument calls the lab task's text world completed,
        applied to the scene's world by the port (apply_calls); between verbs only (no verb session open)."""
        with self.lock:
            lt = self._lt(req)
            if lt.get("open") is not None:
                raise self.err("CONTRACT", "a verb is open: end it before the text world's calls are mirrored")
            calls = [dict(c) for c in req.get("calls") or [] if isinstance(c, dict)]
            adv = float(req.get("advance_s") or 0.0)
            f = getattr(self.port(), "apply_calls", None)
            t0 = time.time()
            if not callable(f):
                out = {"skipped": "the scene port has no apply_calls"}
            else:
                try:
                    out = f(calls, advance_s=adv) or {}
                except Exception as exc:  # noqa: BLE001
                    out = {"error": f"{type(exc).__name__}: {exc}"[:600]}
            e = {"after_verb": len(lt["verbs"]), "calls": calls, "advance_s": adv, "result": out, "wall_s": round(time.time() - t0, 3)}
            lt.setdefault("mirror", []).append(e)
            return {"ep": lt["ep"], **e}

    # ---------------------------------------------------------------- 12-22: the helper (assist.py)
    def _snapshot(self, lt):
        """Where everything stands when a verb opens -> seconds it took (None: this port has no scene to read)."""
        from . import assist as AS
        t0 = time.time()
        lt["_snap"] = None
        try:
            lt["_snap"] = AS.take_snapshot(self.port())
        except Exception as exc:  # noqa: BLE001 - no snapshot: a failed verb's disturbance then stays (the record says so)
            self.log(f"labtask: no snapshot before the verb: {type(exc).__name__}: {exc}"[:300])
        return round(time.time() - t0, 4)

    def r_assist(self, req):
        """{ep, spec | specs, holding, hand_over, mirror: [{calls, advance_s}, ...]} - see the module doc and assist.py.  Never judged, never a
        success: the driver marks the verb assisted."""
        from . import assist as AS
        with self.lock:
            lt = self._lt(req)
            if lt["finished"]:
                raise self.err("TASK_FINISHED", f"the last command of {lt['task']} is done; /rua/close ends the episode")
            if lt.get("open") is not None:
                raise self.err("CONTRACT", "a verb is open: /rua/labtask/end_verb judges it first, then the helper may act")
            one = req.get("spec") is not None
            specs = [dict(req["spec"])] if one else [dict(s) for s in req.get("specs") or []]
            for s_ in specs:                                   # the helper sets a balance door where the verb's (real) goal is
                if isinstance(s_.get("gesture"), dict):
                    s_["gesture"] = dict(s_["gesture"])
                    BR.verb_row(s_)
            self._next_places(lt, specs)
            from .. import light_bodies as LBW
            LBW.before_verb(self.port(), {"args": [req.get("holding")], "plan": {"specs": specs}})      # the helper that takes up or hands over one of these vials works with their passes too
            t0 = time.time()
            # the picture belongs to the verb that was opened last: only its own disturbance is undone.  A verb nobody was asked to do (an earlier check,
            # 12-22) found what the helper itself had just placed, or a lid an instrument call had moved, "disturbed" and put it back
            snap = lt.get("_snap") if one and lt.get("_snap_k") is not None and lt["_snap_k"] == specs[0].get("k") else None
            try:
                out = AS.assist(self.port(), specs, snap=snap, holding=req.get("holding"),
                                mirror=req.get("mirror") or [], hand_over=bool(req.get("hand_over")))
            except Exception as exc:  # noqa: BLE001 - said, the driver decides (it refuses the command then)
                import traceback
                out = {"done": False, "why_not": f"{type(exc).__name__}: {exc}"[:600], "error": traceback.format_exc()[-1500:]}
            self.EP["t_last"] = time.time()
            e = {"after_verb": len(lt["verbs"]), "n_specs": len(specs), "verb_class": specs[0].get("verb_class") if one else None,
                 "instruction": specs[0].get("instruction") if one else None, "wall_s": round(time.time() - t0, 3), **out}
            lt.setdefault("assists", []).append(e)
            d = Path(lt["dir"])
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "assists.jsonl", "a") as f:
                f.write(json.dumps(e, default=str) + "\n")
            return {"ep": lt["ep"], **out, "wall_s": e["wall_s"]}

    def r_finish(self, req):
        with self.lock:
            lt = self._lt(req)
            self._end_open(lt, "finish")
            lt["finished"] = True
            self._write(lt)
            return {"ep": lt["ep"], "task_finished": True, "code": "TASK_FINISHED", "verbs": len(lt["verbs"])}

    def summary(self, lt):
        return [{"n": e["n"], "id": e["id"], "verb_class": e["verb_class"], "station": e.get("station"),
                 "success": e["verdict"]["success"], "code": e["verdict"]["code"], "primitives": e.get("primitives")} for e in lt["verbs"]]

    def is_labtask(self, req) -> bool:
        lt = self.EP.get("labtask")
        return bool(lt) and lt.get("ep") == self.EP.get("id") and req.get("ep") == self.EP.get("id")

    def r_close(self, req):
        with self.lock:
            lt = self._lt(req)
            try:
                self._end_open(lt, "closed")
            except Exception as exc:  # noqa: BLE001 - a verb that cannot be read any more must not keep the host busy for ever (reward)
                lt["open"], lt["end_error"] = None, f"{type(exc).__name__}: {exc}"[:400]
                self.log(f"labtask close: the open verb could not be read: {lt['end_error']}")
            try:
                closed = self.port().close() or {}
            except Exception as exc:  # noqa: BLE001
                closed = {"error": f"{type(exc).__name__}: {exc}"}
            lt["closed"] = time.strftime("%Y-%m-%d %H:%M:%S")
            lt["port_close"] = closed
            self._write(lt)
            self.record({"ep": lt["ep"], "kind": "labtask", "task": lt["task"], "body": self.body, "verbs": self.summary(lt),
                         "task_finished": lt["finished"], "t": time.strftime("%Y-%m-%d %H:%M:%S")})
            self.EP.update(id=None, sess=None, gold=None, step=None, split=None, t_last=None, reset=None, t0=None, kind=None)
            self.EP.pop("labtask", None)
            return {"ep": lt["ep"], "kind": "labtask", "steps": self.summary(lt), "task_finished": lt["finished"],
                    "readout": (lt["verbs"][-1]["readout"] if lt["verbs"] else None)}

    def routes(self) -> dict:
        return {"/rua/labtask/open": self.r_open, "/rua/labtask/verb": self.r_verb, "/rua/labtask/end_verb": self.r_end_verb,
                "/rua/labtask/readout": self.r_readout, "/rua/labtask/finish": self.r_finish, "/rua/labtask/mirror": self.r_mirror,
                "/rua/labtask/assist": self.r_assist, "/rua/labtask/walk": self.r_walk}
