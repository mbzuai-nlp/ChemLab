"""Rounds without closing the episode (rua/rl_lab/CONTRACT.md section 5): the lab-task driver of one simulator is one long-lived
process that works off a quota of verbs per round of the training loop and goes on with the same task, in the same scene, in the next.

    python -m rua.host2.wholetask labtask --port P --task T --model rl:OUT --out OUT --gate GATE_DIR --on-fail assist
                                          [--start-command C | --start-verb N]

GATE_DIR/gate.json (the loop writes it, atomically)  {"round": k, "quota_verbs": q, "state": "run" | "stop"}
        optional: "quota_calls": the round also ends for a driver after so many model calls (whichever comes first)
        optional: "ahead": a: a driver that has done its quota of round k goes on at once with the first a verbs of round k+1 instead of
        waiting for the slowest one.  They ARE round k+1 (its own counter, its rows, its samples_r file): every driver does q verbs per round, so
        the drivers that share a start still do the same verbs in the same round.  0 = it waits
        optional: "pool": N (loop.py --pool-calls): nobody waits: a driver goes on for as long as the run does, the loop closes the round when the model calls of all drivers
        together reach N.  A verb that is under way then goes on; its row says the round it ENDED in ("round") and the one it began in ("began", whose samples_r file holds its calls)
        optional: "frozen": {"policy": "it_0001", "share": s}: that share of the tries, by lot (simulator, episode, verb, round), is played by that older
        policy instead of the newest: the comparison inside the run.  Their calls and rows say "frozen": name; nothing is learned from them (rua/rl_lab/reward.py)
        GATE_DIR/stop.json (rua/rl_lab/stopplan.py, only with "stop_hopeless" in RUN/control.json): the table by which a try that is as good as lost ends early (hopeless.py)
        optional: "earlier": {"share": x | {class: x}, "tol": mm} (loop.py --earlier-share): that share of the tries is told how an earlier try from the same start began and what the
        robot answered, where one is on record (rua/host2/labtask/earlier.py); such a row's "start" is "again"
GATE_DIR/rest.json (optional; rua/rl_lab/curriculum.py)  {"rounds": {"<round>": {task: [n, ..]}}}: verbs (their places in the task's verb list) that rest
        in that round: the helper does them, the model is asked for the others ("impossible: resting" in the record)
        A driver whose env RL_BOOK_BODY names a body (rua/rl_lab/bodybook.py: another robot than the run's own) goes by the entry "<task>@<body>"
        optional (rua/rl_lab/chains.py): "chains": {"<round>": {task: [[n, ..], ..]}}, "chain_fail": "go" | "end": verbs that are asked one after the other.  A driver that has begun
        a chain does it to its end by the list it began it with, also when the round turns meanwhile; "end": from the first verb of it that the model did not do itself the rest of it rests, for this driver
GATE_DIR/near.json (optional; rua/rl_lab/nearstart.py; "mishap" beside the stages: rua/host2/labtask/mishapstart.py)  {"rounds": {"<round>": {class: {"held": share, "near2": share, "near1": share}}}}: in that round this share
        of the class's verbs begins with the hand already near (rua/host2/labtask/nearstart.py); drawn by (task, verb, round), so every driver
        that does the same verb in the same round begins it the same way.  No file, or a round without an entry: every verb begins as usual ("far")
        With RL_BOOK_BODY: the entry "bodies": {<body>: {"rounds": ..}} instead
OUT/progress.json (this driver, atomically)          {"round", "state", "verbs_in_round", "assisted_in_round", "calls_in_round", "verbs_total",
        "walks_in_round", "episode", "ep", "command", "n", "key", "pid", "port", "t", "t_verb" ...}.  state: "opening" (scene opens), "running", "waiting"
        (the round's quota is done; the next round starts it again), "no_host" (waiting for its simulator), "stopped", "done", "failed"
OUT/verbs.jsonl   one row per verb, appended when it is judged: {"round", ("body": RL_BOOK_BODY, when set), "key", "ep", "episode", "n" (its place in the task's verb list), "k",
        "command", "verb_class", "instruction", "item", "target", "station", "start": "far" | "near1" | "near2" | "held" (how the try began; "near": what was asked and
        why it began far all the same), "verdict": {success, code, ...}, "reward": [per turn, CONTRACT section 1],
        "turns", "assisted": true + "because" (not asked of the model), "assist": {done, how | why_not} (what the helper did, also after a failed
        verb), "by": "auto" (a walk the driver made itself) + "event": "walk_failed", "timing": [per turn {turn, rejected, error, n_prims,
        prim_s}], "controls": ["tuck:reached", ...], "t0", "wall_s", "sim_s", "step_task"}; when an episode ends one more row: {"kind": "episode",
        "round", "ep", "episode", "end", "score", "milestones", ...} (a verb's row has no "kind")
OUT/episodes.jsonl   one row per episode: how it ended, its score, verbs asked / assisted / succeeded
OUT/ep_0001/ ...     each episode's own record (labtask.json, sessions/, chemlab/)

quota_verbs counts the verbs the model was asked to do; automatic walks and assisted verbs run in between without using it up.  A verb the
simulator failed on (infra) is not counted and is done again.  When the task ends it starts again from its first command in a fresh
episode; after a simulator failure a fresh episode starts at the verb where it broke (the ones before it by assistance).  A driver
started again on the same OUT goes on where its progress.json stands."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from . import places as PL, startpass as SP

ALIVE_S = 240.0            # the host closes an episode nobody asked for 20 min
HOST_WAIT_S = 1800.0       # how long the driver waits for its simulator to come back (fleet.py ensure restarts it)
AJAR = ("ajar70", "ajar45", "ajar20")      # stages of a hinged door that is to be opened (ajarstart.py)
ASIDE = ("aside",)                         # the stage of a place whose thing came in a grip that fits nowhere there (asidestart.py)
MAX_BROKEN = 6             # episodes in a row that broke without one judged verb: the driver gives up


def opened(instruction):
    """The instrument whose hinged part this sentence asks to be opened ("Open the door of fridge_4c to 1.571 rad." -> "fridge_4c"), else None."""
    m = re.match(r"Open the \S+ of (\S+) to \S+ rad\b", str(instruction or ""))
    return m.group(1) if m else None


def write_json(path, obj):
    """Whole or not at all: a reader never sees half a file."""
    p = Path(path)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, p)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


class Gate:
    KEEP = ("round", "verbs_in_round", "assisted_in_round", "walks_in_round", "calls_in_round", "verbs_total", "assisted_total", "walks_total",
            "calls_total", "episode")
    body = ""                                            # 12-23 rua/rl_lab/bodybook.py: another robot than the run's own (env RL_BOOK_BODY): its rests, near starts and rows are booked by themselves

    def __init__(self, gate_dir, out_dir, *, port=None, poll_s=0.5, log=print):
        self.file, self.out, self.poll_s, self.log = Path(gate_dir) / "gate.json", Path(out_dir), float(poll_s), log
        self.out.mkdir(parents=True, exist_ok=True)
        self.body = os.environ.get("RL_BOOK_BODY") or ""
        self.drawn = None                                # (ep, k, the frozen policy that plays this try | None)
        self.chain = None                                # the chain under way {ep, ns, end, broke, frozen}
        self.uncapped = set()                            # (ep, vessel) the model itself has uncapped; its recap is not ended early (hopeless.py)
        self.passes, self.thrown = None, None            # (HOST2_PASS_ANEW, startpass.py): the helper's passes before a start; the one that was not done, for which this run ends
        self.broke = False                               # this run has a verb the host called DIVERGED: none after it can count (12-23: slot 33 played 79 minutes on for nothing)
        old = read_json(self.out / "progress.json") or {}
        self.p = {"round": None, "state": "opening", **{k: 0 for k in self.KEEP if k != "round"}, **{k: old[k] for k in self.KEEP if k in old},
                  "pid": os.getpid(), "port": port, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.resumed_at = old.get("n") if old else None             # the place in the verb list the last driver on this folder was at
        self.lock = threading.Lock()
        self.save()

    # ---------------------------------------------------------------- progress.json
    def save(self, **kw):
        with self.lock:
            self.p.update(kw, t=round(time.time(), 1))
            write_json(self.out / "progress.json", self.p)

    def gate(self):
        return read_json(self.file) or {}

    def counts_in(self):
        """The round in which a verb or an episode that ends now counts: the driver's own; in a pool the one that runs."""
        g, mine = self.gate(), self.p["round"]
        return max(mine, int(g.get("round") or 0)) if g.get("pool") and mine is not None else mine

    def quota_done(self, g) -> bool:
        """This driver has done a round's quota in the round it is in."""
        if g.get("pool"):                                # a pool has no quota of one driver
            return False
        q, c = g.get("quota_verbs"), g.get("quota_calls")
        return (q is not None and self.p["verbs_in_round"] >= int(q)) or (c is not None and self.p["calls_in_round"] >= int(c))

    def full(self, g) -> bool:
        """Nothing more to do for this driver until the gate moves: the quota of the gate's round is done, and so is what it may do of the next."""
        k, mine, a = g.get("round"), self.p["round"], int(g.get("ahead") or 0)
        if k is None or mine is None or mine not in (k, k + 1):
            return False
        return self.quota_done(g) and not a if mine == k else self.quota_done(g) or self.p["verbs_in_round"] >= a

    def enter(self, k):
        self.save(round=k, state="running", verbs_in_round=0, assisted_in_round=0, walks_in_round=0, calls_in_round=0, t_round=round(time.time(), 1))

    def coming(self):
        """The round the next verb belongs to if the model is asked for it."""
        g = self.gate()
        k, mine = g.get("round"), self.p["round"]
        return k if k is None or mine not in (k, k + 1) else mine + 1 if self.quota_done(g) else mine

    def rests(self, task):
        """-> f(spec) -> "resting" | None: the verbs the helper does in this round (rest.json, read again when it changes; a round that is
        not in it: the last one before it that is; no file: none)."""
        file, kept = self.file.with_name("rest.json"), {"t": None, "rounds": {}, "chains": {}, "end": False}
        task = f"{task}@{self.body}" if self.body else task

        def say(spec):
            try:
                t = file.stat().st_mtime_ns
            except OSError:
                return None
            if t != kept["t"]:
                d = read_json(file)
                if d is not None:
                    kept.update(t=t, rounds={int(r): {str(x): frozenset(int(n) for n in ns) for x, ns in v.items()} for r, v in (d.get("rounds") or {}).items()},
                                chains={int(r): v for r, v in (d.get("chains") or {}).items()}, end=d.get("chain_fail") == "end")
            now = self.coming()
            at = [r for r in kept["rounds"] if now is None or r <= now]
            if (kept["chains"] or self.chain) and spec.get("verb_class") != "base":
                its = self.linked(spec, kept["chains"].get(max(at), {}).get(task) or () if at else (), kept["rounds"][max(at)].get(task, ()) if at else (), kept["end"])
                if its is not None:
                    return "resting" if its else None
            return "resting" if at and spec.get("verb_class") != "base" and spec.get("k") in kept["rounds"][max(at)].get(task, ()) else None
        return say

    def linked(self, spec, chains, resting, end):
        """a verb of the chain under way, or of one that begins with it -> does it rest (True | False)?  None: it is in no chain, the round's list decides.
        A verb between two of a chain that is not in it (a key press the helper does) leaves the chain as it is."""
        n, ep, c = spec.get("k"), self.p.get("ep"), self.chain
        if c and (c["ep"] != ep or n is None or not c["ns"][0] <= n <= c["ns"][-1] and n < PL.OUT):
            c = self.chain = None
        if c is None:
            ns = None if n in resting else next((x for x in chains if n in x), None)
            c = self.chain = {"ep": ep, "ns": sorted(ns), "end": end, "broke": False} if ns else None
        return c["broke"] and c["end"] if c and n in c["ns"] else None

    def follows(self, spec) -> bool:
        """a later verb of the chain under way, every one before it done by the model itself: it begins from what the model left, no thing is moved for it before (mishap, aside)."""
        c, n = getattr(self, "chain", None), spec.get("k")
        return bool(c and c["ep"] == self.p.get("ep") and n in c["ns"][1:] and not c["broke"])

    def near(self, task):
        """-> f(spec, ctx) -> "held" | "near2" | "near1" | (doors) "ajar70" | "ajar45" | "ajar20" | None: where this round's try of the verb begins (near.json, read again when it changes; exactly this
        round's entry - a round nobody decided about begins far)."""
        file, kept = self.file.with_name("near.json"), {"t": None, "rounds": {}}
        task = f"{task}@{self.body}" if self.body else task

        def say(spec, ctx=None):
            try:
                t = file.stat().st_mtime_ns
            except OSError:
                return None
            if t != kept["t"]:
                d = read_json(file)
                if d is not None:
                    d = (d.get("bodies") or {}).get(self.body) or {} if self.body else d
                    kept.update(t=t, rounds={int(r): v for r, v in (d.get("rounds") or {}).items()})
            k = self.p["round"]
            now = kept["rounds"].get(k) or {}
            share = now.get(spec.get("verb_class")) or {}
            if any(w in share for w in AJAR):                    # a door that is to be opened, by its own share where it has one; no other verb of the class
                unit = opened(spec.get("instruction"))
                share = (now.get(f"door:{unit}") or share) if unit else {}
            own = self.follows(spec)
            stages = [(w, float(share.get(w) or 0.0)) for w in ("held", "near2", "near1") + AJAR + (() if own else ASIDE)]
            if own and spec.get("verb_class") == "recap":        # "held" takes the cap anew, and what the model left of it is gone: the open hand round the cap as it lies instead
                stages = [("near2", stages[0][1] + stages[1][1])] + stages[2:]

            def stage():
                if sum(v for _w, v in stages) <= 0.0:
                    return None
                u = int(hashlib.sha256(f"{task}|{spec.get('k')}|{spec.get('instruction')}|{k}".encode()).hexdigest()[:8], 16) / 16 ** 8
                for w, v in stages:
                    if u < v:
                        return w
                    u -= v
                return None
            m = float(share.get("mishap") or 0.0)                # a share of its own, drawn beside the stages and before them; no such share: nothing is drawn (labtask/mishapstart.py)
            if m > 0.0 and not own:
                h = int(hashlib.sha256(f"{task}|{spec.get('k')}|{spec.get('instruction')}|{k}|mishap".encode()).hexdigest()[:14], 16)
                if h % 10 ** 6 / 1e6 < m:
                    return f"mishap:{h // 10 ** 6}" + (f"+{w}" if (w := stage()) else "")
            return stage()
        say.trains = lambda: file.is_file()                  # a training's gate folder has the file, an exam's never
        return say

    def stopped(self) -> bool:
        return self.gate().get("state") == "stop"

    # ---------------------------------------------------------------- the executor's two calls
    def __call__(self, ex, spec, ctx) -> bool:
        """Before a verb is asked of the model: waits until a round has room for it.  False = stop."""
        if self.passes is not None:
            self.thrown = self.thrown or self.passes.judge(ex, self.p["episode"], (self.p.get("start") or {}).get("start_verb"))
            if self.thrown:
                ex.stopping = "infra_error" if self.thrown.get("infra") else SP.END      # the scene this run begins in is not the one its first step needs: no model call, the start is drawn anew (drive)
                self.save(n=self.thrown["step"])         # (where a run after a broken pass begins again)
                return False
        self.save(key=f"{ctx.step}|{spec.get('instruction')}", command=ctx.step, n=ex.n_verb + 1)
        ex.paused_since = time.time()
        try:
            while True:
                g = self.gate()
                if g.get("state") == "stop":
                    ex.stopping = "gate_stop"
                    return False
                if g.get("state") == "run" and g.get("round") is not None:
                    k, mine = g["round"], self.p["round"]
                    if self.broke and (mine not in (k, k + 1) or self.quota_done(g) or self.full(g)):
                        ex.stopping = "diverged"         # this driver's round break: the run ends, the next one begins at this verb (drive)
                        return False
                    if mine not in (k, k + 1):
                        self.enter(k)
                    elif mine == k and int(g.get("ahead") or 0) > 0 and self.quota_done(g):
                        self.enter(k + 1)            # ahead of the gate; when it opens k + 1 this driver just goes on
                    if not self.full(g):
                        self.save(state="running", t_verb=round(time.time(), 1))
                        return True
                if self.p["state"] != "waiting":
                    self.save(state="waiting")
                time.sleep(self.poll_s)
        finally:
            ex.paused_s += time.time() - ex.paused_since
            ex.paused_since = None

    def verb(self, e):
        """After a verb (executor.on_verb): its row, then the count."""
        walk, helped = e.get("by") == "auto", bool(e.get("assisted"))
        asked = not walk and not helped
        row = {"round": self.p["round"] if self.p["round"] is not None else self.gate().get("round"), **({"body": self.body} if self.body else {}), "key": f"{e.get('step')}|{e.get('instruction')}", "ep": self.p.get("ep"), "episode": self.p["episode"],
               "n": PL.number(e.get("k"), e.get("n")), "k": e.get("k"), "command": e.get("step"), "command_index": e.get("step"),
               **{k: e.get(k) for k in ("verb_class", "instruction", "item", "instrument", "target", "station")},
               "verdict": {k: v for k, v in (e.get("verdict") or {}).items() if k in ("success", "code", "progress", "message", "infra", "end")},
               "end": (e.get("verdict") or {}).get("end"), "reward": e.get("reward") or [], "turns": e.get("turns"), "assisted": helped,
               **({"frozen": self.drawn[2]} if asked and self.drawn and self.drawn[2] and self.drawn[:2] == (self.p.get("ep"), e.get("k")) else {}),
               **({"start": e.get("start") or "far"} if asked else {}), **{k: e[k] for k in ("near", "opening", "varied", "cap_along", "earlier", "stop", "stop_at", "because", "assist", "by", "event", "touched", "arrival", "arrival_hands", "timing", "controls", "in_hands", "turn_cap", "old_turns") if e.get(k)},
               "t0": round(float(e.get("t0") or time.time()), 2), "wall_s": e.get("wall_s"), "sim_s": (e.get("verdict") or {}).get("sim_s"),
               "model_waited_s": e.get("model_waited_s") or 0.0, "step_task": (e.get("verdict") or {}).get("ep_step")}
        c, k = self.chain, e.get("k")
        if c and c["ep"] == row["ep"] and k is not None:
            if k in c["ns"]:
                row["chain"] = {"head": c["ns"][0], "at": c["ns"].index(k) + 1, "of": len(c["ns"])}
            if not row["verdict"].get("infra") and (k in c["ns"] and not (asked and row["verdict"].get("success")) and e.get("because") != "already there" or e.get("event") == "item_dropped"):
                c["broke"] = True                        # what the next one begins from is the helper's: a verb not done, not asked, or its thing lost on the walk and set into the hand again
            elif k in c["ns"] and asked and row["verdict"].get("success") and not c["end"]:
                c["broke"] = False                       # "go": the model did this one itself after a miss was put right: the next one begins from its own step again
        if asked and row["verb_class"] == "uncap" and row["verdict"].get("success"):
            self.uncapped.add((row["ep"], row["item"]))
        now = self.counts_in() if self.p["round"] is not None else row["round"]      # (before its first asked verb a driver has no round of its own: the row has the gate's)
        if now != row["round"]:
            row.update(round=now, began=row["round"])      # the round it began in is closed, perhaps scored already: it counts in the one that runs
        if e.get("because") == "start_command":
            return                                   # the stretch before the start command is not part of any round (it is in labtask.json)
        broken = row["verdict"].get("infra")
        if asked and e.get("strayed"):               # 12-23 (rl_lab/policy.py): partly answered by another policy than it counts for: played to its end, the scene is good, but it counts for none of them
            row["strayed"], row["verdict"]["infra"] = e["strayed"], True
        with open(self.out / "verbs.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        p, calls = self.p, int(e.get("turns") or 0)
        self.broke = self.broke or row["verdict"].get("code") == "DIVERGED"
        if broken:
            return
        self.save(verbs_in_round=p["verbs_in_round"] + asked, verbs_total=p["verbs_total"] + asked, assisted_in_round=p["assisted_in_round"] + helped,
                  assisted_total=p["assisted_total"] + helped, walks_in_round=p["walks_in_round"] + walk, walks_total=p["walks_total"] + walk,
                  calls_in_round=p["calls_in_round"] + calls, calls_total=p["calls_total"] + calls, n=int(e.get("n") or 0) + 1,
                  **({"last": row["key"], "last_ok": bool(row["verdict"].get("success"))} if asked else {}))
        if asked and self.full(self.gate()):
            self.save(state="waiting")               # said at once: what the terminal does until the next verb is not the round's time

    def marks(self, spec, ctx, start) -> dict:
        """What every model call of this verb is marked with (policy.py meta)."""
        f, k = self.gate().get("frozen") or {}, spec.get("k")
        if f.get("policy") or self.drawn:                # (once drawn, every later try says None: the client keeps its marks)
            u = int(hashlib.sha256(f"{self.out.name}|{self.p.get('ep')}|{k}|{self.p['round']}|frozen".encode()).hexdigest()[:8], 16) / 16 ** 8
            self.drawn = (self.p.get("ep"), k, f.get("policy") if u < float(f.get("share") or 0.0) else None)
            c = self.chain
            if c and c["ep"] == self.p.get("ep") and k in c["ns"]:      # one policy plays the whole chain, the one its first asked verb drew
                self.drawn = self.drawn[:2] + (c.setdefault("frozen", self.drawn[2]),)
        return {**({"frozen": self.drawn[2]} if self.drawn else {}), "round": self.p["round"], "ep": self.p.get("ep"), "key": f"{ctx.step}|{spec.get('instruction')}", "k": spec.get("k"),
                "command": ctx.step, "item": spec.get("item"), "target": spec.get("target")}


# ------------------------------------------------------------------------------------------------ the long-lived driver
class _Alive:
    """Asks the host for nothing now and then, so its idle watch does not close an episode that waits for a round or for the model server."""

    def __init__(self, client, every_s=ALIVE_S):
        self.c, self.every, self.ep, self._stop = client, float(every_s), None, threading.Event()
        threading.Thread(target=self._loop, daemon=True, name="labtask-alive").start()

    def _loop(self):
        while not self._stop.wait(self.every):
            if self.ep:
                try:
                    self.c.post("/rua/labtask/readout", {"ep": self.ep, "names": []})
                except Exception:  # noqa: BLE001 - the verb in flight finds out itself
                    pass

    def stop(self):
        self._stop.set()


def wait_host(client, gate, wait_s=HOST_WAIT_S) -> bool:
    """Until the simulator answers and has no open episode (one left by a driver that died is closed).  False: stop, or it never came."""
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if gate.stopped():
            return False
        try:
            h = client.get("/rua/health")
        except Exception:  # noqa: BLE001 - not up (yet)
            h = None
        if h and h.get("ok"):
            if not h.get("ep"):
                return True
            try:
                client.post("/rua/close", {"ep": h["ep"]})
            except Exception as exc:  # noqa: BLE001
                gate.log(f"episode {h['ep']} left on the host not closed: {exc}"[:200])
        elif gate.p.get("state") != "no_host":
            gate.save(state="no_host")
        time.sleep(5.0)
    return False


def drive(client, task_id, model_for, *, out_dir, gate_dir, on_fail="assist", start_command=0, start_verb=0, impossible=None, log=print,
          port=None, run=None, alive_s=ALIVE_S, episodes=None, **kw) -> dict:
    """The loop over episodes (module doc) until the gate says stop, or after so many episodes that were not broken by the simulator
    (evaluation: 1 -> state "done").  run: run.run_labtask (tests may pass their own); kw: its arguments."""
    from . import run as LR

    run = run or LR.run_labtask
    out = Path(out_dir).resolve()
    g = Gate(gate_dir, out, port=port, log=log)
    alive = _Alive(client, alive_s) if hasattr(client, "url") else None
    start = {"start_verb": int(g.resumed_at)} if g.resumed_at else {"start_command": int(start_command or 0), "start_verb": int(start_verb or 0)}
    broken, last_break, whole, ended = 0, None, 0, "stopped"
    rests, cannot = g.rests(task_id), impossible
    if on_fail == "assist":
        impossible = lambda spec: (cannot(spec) if cannot is not None else None) or rests(spec)              # noqa: E731

    def opened(s):
        """The text world is up and the host has the episode."""
        r = s.executor.runner if hasattr(s, "executor") else None
        if r is not None:
            s.executor.places = PL.of_task(task_id, log)        # a verb's number is its place in the list (places.py)

        def up(ep):
            g.save(ep=ep, state="running")
            if alive is not None:
                alive.ep = ep
        if getattr(r, "ep", None) is None and hasattr(r, "on_open"):
            r.on_open = up                             # the scene is still opening beside the text world
        if getattr(r, "ep", None) is not None or not hasattr(r, "on_open"):
            up(getattr(r, "ep", None))
        if kw_on_start is not None:
            kw_on_start(s)
    kw_on_start = kw.pop("on_start", None)
    from .earlier import Teller
    from .hopeless import Stopper
    hr = dict(kw.pop("host_runner", None) or {}, marks=g.marks, near=g.near(task_id), earlier=Teller(g, task_id), stop=Stopper(g, task_id))
    own_seed = kw.get("start_seed")
    if SP.level() and on_fail == "assist" and (getattr(hr["near"], "trains", None) or bool)():      # HOST2_PASS_ANEW: in a training only; an exam's stretch stays where it is
        g.passes = SP.Passes(task_id, out, Path(gate_dir).resolve().parent, log)
    try:
        while not g.stopped():
            if getattr(client, "url", None) and not wait_host(client, g):
                ended = "stopped" if g.stopped() else "failed"
                break
            g.broke, g.thrown = False, None
            if g.passes is not None:
                start = g.passes.start(start, lambda: getattr(PL.of_task(task_id, log), "verbs", None))
            g.save(episode=g.p["episode"] + 1, state="opening", ep=None, start=start, n=start.get("start_verb") or None)
            asked0, t0 = g.p["verbs_total"], time.time()
            d = out / f"ep_{g.p['episode']:04d}"
            from rua.host2.room import vary as VY
            if VY.level() >= 2 and own_seed is None and (VY.in_exams() or (getattr(hr["near"], "trains", None) or bool)()):
                kw["start_seed"] = VY.episode_seed(*(("exam", task_id, 0) if VY.in_exams() else (Path(gate_dir).resolve(), out.name, g.p["episode"])))      # HOST2_VARY=2: another room for each episode of a training
            try:
                rec = run(client, task_id, model_for, out_dir=str(d), on_fail=on_fail, impossible=impossible, gate=g, on_verb=g.verb,
                          on_start=opened, host_runner=hr, log=log, **start, **kw)
            except Exception as exc:  # noqa: BLE001 - e.g. the host refused to open: counted as a broken episode
                import traceback
                rec = {"end": "driver_error", "error": traceback.format_exc()[-2000:], "why": f"{type(exc).__name__}: {exc}"[:300]}
            if alive is not None:
                alive.ep = None
            end, passed = rec.get("end"), g.p["verbs_total"] - asked0
            vs = rec.get("verbs") or []
            row = {"episode": g.p["episode"], "ep": rec.get("ep"), "end": SP.end_of(g.thrown) if end == SP.END and g.thrown else end, "start": start, "commands": len(rec.get("commands") or []),
                   "verbs_asked": passed, "verbs_ok": sum(1 for v in vs if (v.get("verdict") or {}).get("success") and v.get("by") != "auto"),
                   "verbs_assisted": sum(1 for v in vs if v.get("assisted")), "helped_after_fail": sum(1 for v in vs if v.get("assist") and not v.get("assisted") and v.get("by") != "auto"),
                   "walks": rec.get("walks"),
                   "score": None if g.thrown else (rec.get("score") or {}).get("score"), "assisted": bool(rec.get("assisted_verbs")), "wall_s": round(time.time() - t0, 1),
                   "round": g.gate().get("round") if g.thrown and g.p["round"] is None else g.counts_in(), **({"start_seed": kw["start_seed"]} if kw.get("start_seed") is not None else {}), "infra_at": rec.get("infra_at"), "error": (rec.get("error") or rec.get("why") or (g.thrown or {}).get("why") or "")[-300:] or None}
            with open(out / "episodes.jsonl", "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            with open(out / "verbs.jsonl", "a") as f:
                f.write(json.dumps(dict(row, kind="episode", milestones=(rec.get("score") or {}).get("milestones")), default=str) + "\n")
            log(f"episode {row['episode']} ended: {end}, {passed} verbs asked, {row['wall_s']} s")
            if end == "gate_stop":
                break
            if end == SP.END and g.thrown:
                start = {"start_verb": g.thrown["step"]}
            elif end == "diverged":
                start, broken, last_break = {"start_verb": int(g.p.get("n") or 1)}, 0, None
            elif end in ("infra_error", "driver_error"):
                at = int((rec.get("infra_at") or {}).get("n") or g.p.get("n") or 1)
                broken = broken + 1 if not passed else 0
                start = {"start_verb": at + 1 if last_break == at else at}       # the same verb broke it twice: the next one
                last_break = at
                if broken >= MAX_BROKEN:
                    ended = "failed"
                    break
                time.sleep(min(60.0, 5.0 * (broken + 1)) if getattr(client, "url", None) else 0.0)
            else:
                start, broken, last_break, whole = {"start_command": 0}, 0, None, whole + 1
                if episodes and whole >= int(episodes):
                    ended = "done"
                    break
    finally:
        if alive is not None:
            alive.stop()
        g.save(state=ended, ep=None)
    return dict(g.p)
