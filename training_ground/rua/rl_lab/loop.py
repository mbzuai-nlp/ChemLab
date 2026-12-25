"""loop.py - the rounds of the RL training: the drivers work off a quota, their calls are scored, the policy is updated and swapped in.

    python loop.py --run RUN --policy URL[,URL] --train-cards 5,7 [--quota-verbs 4] [--rounds N] [--until HH:MM] [--lr 2e-5] ...

Round k, with the default overlap (every step looks first whether its result is already on disk, so a loop started again on the same RUN
goes on where it was, whatever killed it):
  open    RUN/gate/gate.json says round k; the drivers (one long-lived process per simulator, rua/host2/labtask/gate.py) start on it at once
  score   rua/rl_lab/reward.py turns round k-1 into RUN/round_<k-1>/{samples.jsonl, stats.json}
  update  train_ppo.py on ALL its rows (good and bad ones): RUN/it_<k>, from the last good adapter and its optimizer
  swap    the servers load it beside the running one (serving.py, ~1 s) and prove that they compute what the trainer computed; calls in
          flight end on the policy they began with, the next ones use the new one
  wait    until the live drivers have done their quota; the last few are not waited for (--enough, --grace-s), dead ones not at all
The simulators therefore keep running while the update is computed.  The first part of round k is sampled by the policy before the
update: sound, because every row holds the log-probs of the policy that sampled it and the loss uses the ratio to them; never more than
one update old.  --no-overlap: a round opens only when its policy is loaded.

fleet.py ensure is started every --ensure-s seconds and repairs simulators and drivers.  A policy server that stops answering is started
again by serve_policy.sh with its old settings.  Every other process this loop starts ends with it, however it ends.

Guard: a round (the policy that sampled it) or an update that runs away - reply length, entropy, replies without code, cut replies, the
reward area's shortcut figures, KL - is taken back: once the loop goes back to the policy before and on with half the learning rate, the second time within
5 updates it stops: the last good adapter is loaded again, RUN/HALTED.json says why, RUN/ALERT has one line, the drivers finish their quota and wait.  Go on after
looking: remove HALTED.json (control.json may hold other settings), start again.  An update that fails twice costs its round only; what else goes wrong (a server
that does not come back, three failed updates in a row) ends this program with code 3, and keep_loop.sh starts it again a minute later, at the same round.
With --on-bad hold no policy that ran away ends the run: the second time it goes back to a policy that three rounds have proved, the third time that one plays on
and nothing is learned until control.json says "hold_over": the round the hold began (way_back below; next to it the guard's entropy_top judges the round itself).

Is it learning?  After every scoring progress.py compares each verb with its own earlier tries (RUN/learning.json, one line per class in
loop.log), and every update says whether it moved the policy toward the better replies of rows it had not seen (`learned`: gain, z).
The learning rate follows the KL when --kl-aim is set: after an update lr is multiplied by sqrt(aim / kl_last), at most x 1.4 or x 0.5.

Which verbs?  With --focus S < 1 curriculum.py says before every round which verbs the model is asked for (the share S of a task's hand verbs whose
tries came out most differently, and some of the others by lot, --explore); the helper does the rest meanwhile (RUN/gate/rest.json).
With --chains S > 0 the share S of the same number of calls goes to verbs that belong together, asked one after the other (chains.py).

Where a verb begins?  With --near-share P > 0 this share of the training tries of a hand verb begins with the hand already near (nearstart.py: which
verbs, and the rule that takes the share back per class as they succeed; RUN/gate/near.json).  S and every rate speak of the others; exams never use it.

How much a row is used?  With --rows-rounds 2 an update holds the rows of the last two rounds: each is trained on twice, one update apart (the ratio to the log-probs of
the policy that sampled it stays right; `learned` and the KL the rate follows count only the new ones).  --words-weight below 1: what a reply says before its code block
weighs less in the gradient than the code.  --lost-weight below 1: the answers a try gives after it has lost ground (progress fell .1 under its best) weigh less, good and bad credits alike.  --kl-rule tail: the rate follows the mean over the last third of an update's steps, not the last step alone, and does not
rise after an update whose new rows were for more than half of the policy's own making (they had less time to move away).

--pg weight: the plain policy gradient with the importance ratio as weight in place of PPO's clip, which pulls rows of an earlier policy back toward it (train_ppo.weighted_loss).

RUN/control.json, read between rounds: any of pg, weight_cap, rows_rounds, kl_rule, lr_max, words_weight, lost_weight, floors {class: share asked in any case}, near_share (a number, or {class: share}), near_stage, near_classes, mishap_share ({class: share}: tries that begin after a mishap, nearstart.py), lr, kl_aim, credit, lam, next_gamma, lying_pick, wrong_done, turn_clock, blocked_grip, focus, explore, chains, chain_len, chain_fail, keep_share, prompt_grad, fade, clip, epochs, ref_kl, target_kl, ent, rows_per_step, max_rows, max_tokens (longer prompts are not learned from: said after every update), first_layer, max_grad_norm,
quota_verbs, quota_calls, pool_calls (a round = so many model calls of all drivers together, nobody waits; the quotas and ahead are not asked then; null = off), ahead (verbs of round k+1 a driver may do while others still work on round k), overlap, enough, grace_s, rounds, until, train_cards, ask (every Nth version is asked the same recorded questions, ask.py), guard {limit: value}, stop true.
RUN/state.json (this program's), RUN/loop.log, RUN/rounds.jsonl (one line per round, for plots)."""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import serving  # noqa: E402

PY_SIM = WH.SIM_PY
PY_TRAIN = WH.TRAIN_PY
BASE = "it_0000"                        # an adapter that changes nothing: the base model
TRAIN_KEYS = ("lr", "clip", "epochs", "ref_kl", "ref_frac", "target_kl", "ent", "agg", "rows_per_step", "max_rows", "keep_share", "prompt_grad", "fade", "first_layer", "group_tokens", "mem_gb", "warmup", "max_grad_norm", "words_weight", "lost_weight", "pg", "weight_cap", "max_tokens")
CONTROL = TRAIN_KEYS + ("on_bad", "rows_rounds", "kl_rule", "lr_max", "floors", "kl_aim", "credit", "lam", "next_gamma", "lying_pick", "wrong_done", "turn_clock", "blocked_grip", "held_end", "next_thing", "cap_up", "lost_pay", "way_pay", "own_write", "stop_hopeless", "stop_under", "stop_frozen", "focus", "explore", "chains", "chain_len", "chain_fail", "chain_plan", "step_worth", "quota_verbs", "quota_calls", "pool_calls", "ahead", "overlap", "enough", "grace_s", "round_max_s", "rounds", "until", "train_cards", "near_share", "near_stage", "near_classes", "mishap_share", "earlier_share", "earlier_tol", "frozen_share", "carry_base", "habits", "ask")
MIN_JUDGED = 40                                          # verbs (run2 asks 160 a round): a round with fewer says nothing about its policy
# how far a round may move away from the run's first round (the policy the run began with)
GUARD = {"length_max": 2.5, "length_min": 0.35,             # reply length, each verb class against itself (the 27B begins with 120 tokens: several calls in one block are no run-away)
         "no_code": 0.10, "cut": 0.15,                      # share of replies without a code block / cut by the token cap: rise
         "no_try": 0.25, "one_turn": 0.30,                  # share of hand verbs given up without a hand control / after one turn: rise
         "wrong_done": 0.25, "no_try_paid": 0.10,           # ... ended by a done() that was not true; given up more often WHILE the score rises
         "entropy_max": 1.6, "entropy_min": 0.3,            # per token, mean over an update's steps, against the first update
         "kl_update": 0.15, "ref_kl": 0.5,                  # per token: one update / away from the base model
         "entropy_watch": None,                             # the same measure as the next two: over it ONE line in RUN/ALERT, nothing is done (.7)
         "entropy_top": None, "entropy_low": None}          # per token, a ROUND's answers as they were sampled, absolute (1.0 and .08); with entropy_top the two above are not asked: they
#                                                             hang on how sharp the start policy was (run4 .19, run2 .57), and an update's number belongs to the policy it starts from


def write_json(path, obj):
    p = Path(path)
    tmp = p.with_name(f".{p.name}.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, p)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def die_with_parent():
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL), 0, 0, 0)          # PR_SET_PDEATHSIG
    if os.getppid() == 1:
        os._exit(1)


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


# ------------------------------------------------------------------------------------------------ figures and limits (pure functions)
def reply_figures(rows):
    """What the replies of a round look like, per verb class."""
    out = {}
    for r in rows:
        m = r.get("meta") or {}
        d = out.setdefault(str(m.get("verb_class")), {"n": 0, "tokens": 0, "cut": 0, "no_code": 0})
        d["n"] += 1
        d["tokens"] += int(m.get("tokens_out") or len(r.get("reply_ids") or ()))
        d["cut"] += bool(m.get("cut") or m.get("finish") == "length")
        d["no_code"] += "```" not in (r.get("reply") or "")
    return {c: {"n": d["n"], "tokens": round(d["tokens"] / d["n"], 1), "cut": round(d["cut"] / d["n"], 4), "no_code": round(d["no_code"] / d["n"], 4)}
            for c, d in sorted(out.items())}


def enough_verbs(stats):
    """A handful of verbs says nothing about a policy (12-22: 1 of 2 verbs ended by a wrong done(), and the base model was condemned against itself)."""
    return (stats or {}).get("asked", MIN_JUDGED) >= MIN_JUDGED


def judge_round(fig, stats, ref_fig, ref_stats, lim=GUARD):
    """-> (figures against the run's first round, [what ran away]).  Classes are compared with themselves: another mix of verbs is no drift.
    A round of fewer than MIN_JUDGED verbs gets its figures and no verdict."""
    both = [c for c in fig if c in (ref_fig or {}) and fig[c]["n"] >= 5 and ref_fig[c]["n"] >= 5]
    n = sum(fig[c]["n"] for c in both)
    if not n:
        return {}, []

    def mean(f, key):
        return sum(fig[c]["n"] * f[c][key] for c in both) / n
    sc, rs = stats.get("shortcuts") or {}, ref_stats.get("shortcuts") or {}

    def rise(key):
        return None if sc.get(key) is None or rs.get(key) is None else sc[key] - rs[key]
    r = {"length": round(mean(fig, "tokens") / max(1.0, mean(ref_fig, "tokens")), 3), "no_code": round(mean(fig, "no_code") - mean(ref_fig, "no_code"), 4),
         "cut": round(mean(fig, "cut") - mean(ref_fig, "cut"), 4), "no_try": rise("hand_verbs_ended_without_a_try"), "one_turn": rise("one_turn_verbs"),
         "wrong_done": rise("ended_by_a_wrong_done"), "S": None if stats.get("S") is None or ref_stats.get("S") is None else round(stats["S"] - ref_stats["S"], 4)}
    bad = []
    if r["length"] > lim["length_max"] or r["length"] < lim["length_min"]:
        bad.append(f"reply length {r['length']} x the first round's")
    for key, what in (("no_code", "replies without code"), ("cut", "cut replies"), ("no_try", "verbs given up without a try"), ("one_turn", "verbs of one turn"),
                      ("wrong_done", "verbs ended by a wrong done()")):
        if r[key] is not None and r[key] > lim[key]:
            bad.append(f"{what}: share up by {r[key]:.2f}")
    if (r["S"] or 0) > 0.02 and (r["no_try"] or 0) > lim["no_try_paid"]:
        bad.append(f"the score rises by {r['S']} while verbs given up without a try rise by {r['no_try']:.2f}: a shortcut is paid")

    def giving_up_pays(x):
        first, up = x.get("return_of_a_first_call"), x.get("return_of_giving_up_at_once")
        return first is not None and up is not None and first <= up
    if giving_up_pays(sc) and not giving_up_pays(rs):
        bad.append(f"giving up at once returns {sc['return_of_giving_up_at_once']}, a first try {sc['return_of_a_first_call']}")
    return r, bad if enough_verbs(stats) and enough_verbs(ref_stats) else []


def unsure(rows):
    """Mean -log p a token of a round's answers, as they were sampled; None: not written in the rows."""
    n = sum(len(r.get("reply_lp") or ()) for r in rows)
    return round(-sum(sum(r.get("reply_lp") or ()) for r in rows) / n, 4) if n else None


def judge_unsure(e, stats, lim=GUARD) -> list:
    top, low = lim.get("entropy_top"), lim.get("entropy_low")
    if e is None or not enough_verbs(stats):
        return []
    return [f"entropy {e} a token, over {top}"] if top and e > top else [f"entropy {e} a token, under {low}"] if low and e < low else []


def judge_update(log, ref_entropy, lim=GUARD):
    bad = []
    if log.get("stopped") == "not finite":
        bad.append("the update is not finite")
    if (log.get("kl") or 0) > lim["kl_update"]:
        bad.append(f"KL of one update {log['kl']}")
    if (log.get("ref_kl") or 0) > lim["ref_kl"]:
        bad.append(f"KL to the base model {log['ref_kl']}")
    e = log.get("entropy") or log.get("entropy_first")           # the mean over the steps: one step is some 60 calls of few verbs
    if ref_entropy and e is not None and not lim.get("entropy_top"):
        x = e / ref_entropy
        if x > lim["entropy_max"] or x < lim["entropy_min"]:
            bad.append(f"entropy {x:.2f} x the first update's")
    return bad


def pool_over(P, k, calls, base, opened, now, max_s):
    """--pool-calls: the round is over when the drivers have made so many model calls together since it opened (base: {slot: calls_total then}); nobody is waited for.
    -> as round_over.  A driver whose folder began anew counts from 0."""
    n = {s: int(p.get("calls_total") or 0) - int(base.get(s) or 0) for s, (p, _alive) in P.items()}
    n = {s: x if x >= 0 else int(P[s][0].get("calls_total") or 0) for s, x in n.items()}
    c = {"planned": len(P), "live": sum(1 for p, alive in P.values() if alive and p.get("state") == "running"), "calls": sum(n.values()), "of": calls, "least": min(n.values(), default=0), "most": max(n.values(), default=0)}
    if now - opened >= max_s:
        return True, "longest time", None, c
    return (True, "enough calls", None, c) if c["calls"] >= calls else (False, None, None, c)


def round_over(P, k, quota, quota_calls, opened, now, enough, grace_s, max_s, since_enough):
    """P: {slot: (progress, alive)}.  -> (over?, why, when `enough` was reached, counts).  Only drivers that are alive and in the round are
    waited for (not one whose simulator is being repaired or still opens its scene); the last few get grace_s; no round without the
    quota of half the planned drivers, unless it has lasted max_s.  A driver that is already in round k+1 (gate.json "ahead") has done round k."""
    done, live, verbs = 0, 0, 0
    for p, alive in P.values():
        here, ahead = p.get("round") == k, p.get("round") == k + 1
        verbs += int(p.get("verbs_in_round") or 0) if here else int(quota or 1) if ahead else 0
        full = ahead or here and (p.get("state") == "waiting" or (quota and int(p.get("verbs_in_round") or 0) >= quota) or (quota_calls and int(p.get("calls_in_round") or 0) >= quota_calls))
        done += bool(full)
        live += bool(full or (alive and here and p.get("state") == "running"))
    c = {"planned": len(P), "live": live, "done": done, "verbs": verbs}
    if now - opened >= max_s:                                    # whatever is there: with every driver down it would wait for ever
        return True, "longest time", since_enough, c
    if not live or not verbs:
        return False, None, None, c
    if done == live and done >= max(1, len(P) // 2):
        return True, "all live drivers done", since_enough, c
    since_enough = (since_enough or now) if done >= enough * live and done >= max(1, len(P) // 2) else None
    if since_enough and now - since_enough >= grace_s:
        return True, f"{live - done} not waited for", since_enough, c
    return False, None, since_enough, c


# ------------------------------------------------------------------------------------------------ the loop
TOO_LONG_SHARE, TOO_LONG_NAMED = 0.01, 12     # of the rows: from here on the line is a WARNING; so many steps are named, all of them stand in rounds.jsonl


def said_too_long(name, t) -> list:
    """loop.log's lines on the rows an update left out because their prompt is longer than max_tokens (train_ppo.too_long): one after every update, also when there were none, and a WARNING when they
    are more than TOO_LONG_SHARE of the rows or a step lost every row of its last turns.  No line in RUN/ALERT: run6 would have had one after 31 of its 45 updates, over whatever stood there."""
    if not t:                                                                    # the log of an older trainer
        return []
    if not t["rows"]:
        return [f"{name}: no row left out for its length, longest prompt {t['longest']} tokens, " + (f"max_tokens {t['limit']}" if t["limit"] else "no limit")]
    word = lambda s, v: f"{s} {v['rows']} of {v['of']} (turns {v['turns'][0]} to {v['turns'][1]})"          # noqa: E731
    steps, share = list(t["steps"].items()), t["rows"] / max(1, t["of"])
    out = [f"{name}: {t['rows']} of {t['of']} rows ({100 * share:.1f} %) left out, prompt over max_tokens {t['limit']} (longest {t['longest']}): " + ", ".join(word(s, v) for s, v in steps[:TOO_LONG_NAMED])
           + (f" and {len(steps) - TOO_LONG_NAMED} more steps" if len(steps) > TOO_LONG_NAMED else "")]
    late = [f"{s} (from turn {v['turns'][0]} on)" for s, v in steps if v["all_late"]]
    why = [f"{100 * share:.1f} % of the rows were left out for their length"] * (share > TOO_LONG_SHARE) + ([f"nothing was learned from the last turns of {', '.join(late[:TOO_LONG_NAMED])}"
                                                                                                           + (f" and {len(late) - TOO_LONG_NAMED} more steps" if len(late) > TOO_LONG_NAMED else "")] if late else [])
    return out + ([f"WARNING {name}: {'; '.join(why)}: max_tokens {t['limit']} is too small for them (loop.py --max-tokens, or control.json)"] if why else [])


class Halt(Exception):
    """Something the loop cannot mend (a server, a program): it ends with HALTED.json, keep_loop.sh starts it again a minute later, some times."""


class BadPolicy(Halt):
    """The policy itself ran away (judge_round, judge_update): once the loop goes back to the policy before and on with half the learning rate; the
    second time within AGAIN updates it stays halted, with one line in RUN/ALERT for whoever watches."""


AGAIN, FAILS = 5, 3            # updates; updates in a row that may fail before the loop halts
PROVED = 3                     # --on-bad hold: a policy whose own round and the two after it were judged and good
UNTIL_MORE_S = 900             # how long after --until the round that runs may still last


class Loop:
    def __init__(self, a):
        self.a, self.run = a, Path(a.run).resolve()
        for d in ("", "gate", "drivers"):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        self.lock = open(self.run / "loop.lock", "w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"a loop already runs on {self.run}")
        self.lock.write(str(os.getpid()))
        self.lock.flush()
        self.logf = open(self.run / "loop.log", "a")
        self.children, self.ensuring, self.t_ensure, self.t_server, self.down, self.starting = [], None, 0.0, 0.0, {}, {}
        self.urls = [u for u in a.policy.split(",") if u]
        self.guard = dict(GUARD)
        self.s = read_json(self.run / "state.json") or {"round": 0, "good": None, "serving": None, "skipped": {}, "reference": None, "entropy0": None, "opened": {}, "rows": {}}
        if a.kl_aim and self.s.get("lr_now"):
            a.lr = self.s["lr_now"]
        signal.signal(signal.SIGTERM, self.on_signal)
        signal.signal(signal.SIGINT, self.on_signal)

    # ---- small things
    def log(self, msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def save(self, **kw):
        self.s.update(kw)
        write_json(self.run / "state.json", dict(self.s, pid=os.getpid(), t=time.time()))

    def on_signal(self, sig, _frm):
        self.log(f"stopped by signal {sig}")
        self.kill_children()
        sys.exit(128 + sig)

    def kill_children(self):
        for p in self.children:
            if p.poll() is None:
                p.kill()

    def child(self, cmd, out, env=None):
        """Started from the main thread only: the kernel ties the child's life to the thread that made it."""
        f = open(out, "a")
        p = subprocess.Popen([str(c) for c in cmd], cwd=str(REPO), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, preexec_fn=die_with_parent,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO), **(env or {})))
        f.close()
        self.children = [c for c in self.children if c.poll() is None] + [p]
        return p

    def finish(self, p, timeout):
        t0 = time.time()
        while p.poll() is None:
            if time.time() - t0 > timeout:
                p.kill()
                return "timeout"
            self.tick()
            time.sleep(0.5)
        return p.returncode

    def it(self, k):
        return self.run / f"it_{k:04d}"

    def rd(self, k):
        return self.run / f"round_{k:04d}"

    def own_policy(self, u):
        """The server's policy must be this run's: it may have been restarted without it, and an earlier run leaves its adapters there under the same names."""
        have, name = serving.folders(u), self.s.get("serving") or BASE
        if not (have.get(name) == str(self.run / name) and list(have)[-1] == name):
            s = serving.load(u, self.run / name, self.a.keep, self.pinned())
            self.log(f"{u} held {have or 'no adapter'}: {name} of this run loaded in {s} s")
        for n in self.pinned():
            try:
                s = serving.pin(u, self.run / n) if have.get(n) != str(self.run / n) else None
                if s is not None:
                    self.log(f"{u}: {n} stays loaded for the comparison ({s} s)")
                self.alert(None, "frozen")
            except Exception as exc:                             # noqa: BLE001 - no reason to stop or to start a server again: without it the tries go to the newest policy
                self.alert(f"{u} does not take {n}: {str(exc)[:200]}; the tries of the comparison go to the newest policy meanwhile", "frozen")

    def frozen(self):
        """The policy the run began with: --frozen-share of the tries are played by it, nothing is learned from them, and lead.py compares."""
        return self.it(1).name if (self.it(1) / "started_from").is_file() else BASE

    def pinned(self) -> tuple:
        return (self.frozen(),) if getattr(self.a, "frozen_share", 0) and (self.run / self.frozen() / "adapter_srv").is_dir() else ()

    def first_policy(self):
        """--start-from FOLDER (an it_00NN of another run on the same model): the run begins at round 1 with that policy as its it_0001, with its optimizer when it is there.
        it_0000 stays the base model: a server starts with it and would go on serving it under that name.  Only before the first round; it_0001/started_from names the folder."""
        src, dst = Path(self.a.start_from).resolve(), self.it(1)
        if (dst / "started_from").is_file():
            if not self.s["good"]:                               # killed between the two steps below
                self.save(round=1, first=1, good=dst.name, before=dst.name, serving=dst.name)
            return
        if self.s["good"] or self.s["round"] or self.s["opened"] or dst.exists():
            raise SystemExit(f"--start-from {src}: {self.run} has begun already without it")
        if not (src / "adapter" / "adapter_model.safetensors").is_file():
            raise SystemExit(f"--start-from {src}: no adapter there")
        tmp = self.run / f".start.{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        shutil.copytree(src / "adapter", tmp / "adapter")
        if (src / "optimizer.pt").is_file():
            shutil.copy2(src / "optimizer.pt", tmp / "optimizer.pt")
        if (src / "adapter_srv" / "adapter_model.safetensors").is_file():
            shutil.copytree(src / "adapter_srv", tmp / "adapter_srv")
        elif self.finish(self.child([PY_TRAIN, "-B", HERE / "server_adapter.py", "--adapter", tmp / "adapter", "--out", tmp / "adapter_srv"], self.run / "zero.out"), 600) != 0:
            raise SystemExit(f"--start-from {src}: the server's copy could not be made, see {self.run}/zero.out")
        (tmp / "started_from").write_text(f"{src}\n")
        os.rename(tmp, dst)
        self.save(round=1, first=1, good=dst.name, before=dst.name, serving=dst.name)
        self.log(f"the run begins at round 1 with the policy {src} as {dst.name}" + (" and its optimizer" if (dst / "optimizer.pt").is_file() else ", a fresh optimizer"))

    def begin(self):
        """Before the first round of this process: the base model as an adapter, and every server on this run's policy."""
        if self.a.start_from:
            self.first_policy()
        if not (self.run / BASE / "adapter_srv").is_dir():
            self.finish(self.child([PY_TRAIN, "-B", HERE / "serving.py", "zero", self.run / BASE], self.run / "zero.out"), 600)
        for u in self.urls:
            t0 = time.time()
            while True:
                try:
                    self.own_policy(u)
                    break
                except Exception as exc:                                                    # noqa: BLE001
                    if time.time() - t0 > self.a.server_patience_s:
                        raise Halt(f"{u} does not take this run's policy: {str(exc)[:200]}") from exc
                    self.log(f"{u}: {str(exc)[:160]} - trying again")
                    self.finish_wait(self.a.retry_s)

    # ---- upkeep, called from every waiting loop
    def tick(self):
        now = time.time()
        if self.a.ensure and now - self.t_ensure > self.a.ensure_s and (self.ensuring is None or self.ensuring.poll() is not None):
            self.t_ensure = now
            # it starts simulators and drivers that must outlive this loop: it runs in its own session, and only it is tied to us
            self.ensuring = self.child(["bash", "-c", self.a.ensure], self.run / "ensure.out")
        if now - self.t_server > 20:
            self.t_server = now
            for u in self.urls:
                if u in self.starting:                                                      # its start takes minutes: everything else goes on
                    if self.starting[u].poll() is None:
                        continue
                    self.log(f"policy server {u}: restart rc {self.starting.pop(u).returncode}")
                    self.down[u] = now
                try:
                    self.own_policy(u)
                    self.down.pop(u, None)
                except Exception as exc:                                                    # noqa: BLE001
                    first, pid = self.down.setdefault(u, now), read_text(self.server_dir(u) / "server.pid")
                    if now - first > self.a.server_dead_s or (pid and not pid_alive(pid)) or isinstance(exc, serving.Stuck):          # silent for long, its process is gone, or it takes no adapter any more
                        self.restart_server(u, exc)

    def server_dir(self, url):
        return self.run / f"server_{serving.host(url).rsplit(':', 1)[-1]}"

    def restart_server(self, url, why):
        d = self.server_dir(url)
        port = d.name.split("_")[1]
        card, pid = (read_text(d / "server.card"), read_text(d / "server.pid"))
        if not card:
            raise Halt(f"policy server {url} does not answer ({str(why)[:120]}) and was not started from this run folder")
        self.log(f"policy server {url} (pid {pid}) does not answer: {str(why)[:120]} - starting it again on card {card}")
        env = {k: v for k, v in (x.split("=", 1) for x in read_text(d / "server.env").splitlines() if "=" in x)}
        env.update(RL_CKPT=str(self.run), QWEN_PORT=port)
        cmd = f"rua/rl_lab/serve_policy.sh stop; rua/rl_lab/serve_policy.sh start {card} {self.run / self.s['serving'] if self.s.get('serving') else ''}"
        self.starting[url] = self.child(["bash", "-c", cmd], d / "restart.out", env)

    def control(self):
        c = read_json(self.run / "control.json") or {}
        for key in CONTROL:
            if key == "lr" and self.a.kl_aim and c.get("lr") == self.s.get("lr_said"):          # said before: since then it follows the KL
                continue
            if key == "lr" and "lr" in c:
                self.s["lr_said"] = c["lr"]
            if key in ("lam", "credit") and key in c and getattr(self.a, key) != c[key] and (why := lam_too_low(c.get("credit", self.a.credit), c.get("lam", self.a.lam))):
                if self.s.get("lam_said") != [c.get("credit"), c.get("lam")]:
                    self.s["lam_said"] = [c.get("credit"), c.get("lam")]
                    self.log(f"control: {key} {c[key]} not taken: {why}")
                continue
            if key in c and getattr(self.a, key) != c[key]:
                self.log(f"control: {key} {getattr(self.a, key)} -> {c[key]}")
                setattr(self.a, key, c[key])
        for key, v in (c.get("guard") or {}).items():
            if key in self.guard and self.guard[key] != v:
                self.log(f"control: guard {key} {self.guard[key]} -> {v}")
                self.guard[key] = v
        return bool(c.get("stop"))

    # ---- the steps
    def rest(self, k):
        """Which verbs rest in round k (curriculum.py), written before the first driver enters it; once for a round."""
        f = self.run / "gate" / "rest.json"
        have = (read_json(f) or {}).get("rounds") or {}
        if str(k) in have or (self.a.focus or 1) >= 1 and not any(have.values()):          # (never used: no file)
            return
        rc = self.finish(self.child([PY_SIM, "-B", HERE / "curriculum.py", "plan", "--run", self.run, "--round", k, "--share", self.a.focus or 1, "--explore", self.a.explore or 0,
                                     *(["--from", self.a.focus_from] if self.a.focus_from else []), *(["--floors", ",".join(f"{c}={x}" for c, x in floors_of(self.a.floors).items())] if self.a.floors else []),
                                     *(["--chains", self.a.chains, *(["--chain-len", self.a.chain_len] if self.a.chain_len else []), *(["--chain-fail", self.a.chain_fail] if self.a.chain_fail else [])] if self.a.chains else []),
                                     *(["--chain-plan", json.dumps(p) if isinstance(p, dict) else p] if (p := getattr(self.a, "chain_plan", None)) else []),
                                     *(["--step-worth", json.dumps(q) if isinstance(q, dict) else q] if (q := getattr(self.a, "step_worth", None)) else [])], self.run / "curriculum.out"), 300)
        asked = ((read_json(f) or {}).get("asked") or {}).get(str(k))
        grown = ((read_json(f) or {}).get("chain_plan") or {}).get(str(k)) if getattr(self.a, "chain_plan", None) else None      # (chainplan.py)
        if grown:
            from rua.rl_lab import chainplan as CP
            self.log(f"round {k}, chains: {CP.say(grown)}")
        elif getattr(self.a, "chain_plan", None):
            self.log(f"round {k}: chain_plan NOT taken, chains {self.a.chains} as they stand: see curriculum.out")
        if getattr(self.a, "step_worth", None):                             # (stepworth.py)
            now = ((read_json(f) or {}).get("step_worth") or {}).get(str(k))
            if now != "":
                self.log(f"round {k}, step_worth: {now}" if now else f"round {k}: step_worth NOT taken: see curriculum.out")
        self.log(f"round {k} asks for " + ("; ".join(f"{t}: " + ", ".join(f"{c} {x[0]}/{x[1]}" for c, x in cl.items()) for t, cl in asked.items()) if asked else f"every verb (curriculum.py rc {rc}, see curriculum.out)"))

    def near(self, k):
        """Which share of round k's tries begins near the goal (nearstart.py), written before the first driver enters it; once for a round."""
        f = self.run / "gate" / "near.json"
        d = (read_json(self.run / "fleet.json") or {}).get("driver") or {}
        said = self.a.near_share if self.a.near_share is not None else d.get("near_share")
        only = getattr(self.a, "near_classes", None) or d.get("near_classes") or ""
        late = getattr(self.a, "mishap_share", None)
        late = d.get("mishap_share") if late is None else late                             # {class: share}; none: nothing of it
        if not said and not late and not any(((read_json(f) or {}).get("rounds") or {}).values()):      # (never used: no file)
            return
        from rua.rl_lab import nearstart as NS
        try:
            o = NS.plan(self.run, k, NS.share_word(said or 0.0), self.a.near_stage or d.get("near_stage") or "near2", [c.strip() for c in only.split(",") if c.strip()] if isinstance(only, str) else only, **({"mishap": late} if late else {}))
        except Exception as exc:  # noqa: BLE001 - then the round begins far everywhere
            return self.log(f"round {k}: no near starts, {type(exc).__name__}: {exc}"[:300])
        self.s["rows"].setdefault(str(k), {})["near"] = (o.get("rounds") or {}).get(str(k))
        for w in [w for w in o.get("said") or [] if w.startswith(f"round {k} ")]:
            self.log("near starts, " + w)

    def stops(self, k):
        """The table by which a try of round k that is as good as lost ends early (stopplan.py -> RUN/gate/stop.json): from all rounds scored so far, made anew when one has come to it or the word has changed."""
        mode = self.a.stop_hopeless or "off"
        sig = (mode, self.a.stop_under, self.a.stop_frozen, k, len(list(self.run.glob("round_*/turns.json"))))
        if mode == "off" and not (self.run / "gate" / "stop.json").is_file() or sig == getattr(self, "stops_sig", None):
            return
        from rua.rl_lab import stopplan as SP
        try:
            o = SP.plan(self.run, k, mode, [x for x in (self.a.focus_from or "").split(",") if x], under=self.a.stop_under, frozen=self.a.stop_frozen)
        except Exception as exc:  # noqa: BLE001 - then nobody is ended by it
            (self.run / "gate" / "stop.json").unlink(missing_ok=True)
            return self.log(f"round {k}: no stop of hopeless tries, {type(exc).__name__}: {exc}"[:300])
        finally:
            self.stops_sig = sig
        self.log(f"round {k}: stop of hopeless tries {mode}" + (f", a table of {o['tries']} tries, under {o['under']} from turn {o['first']} on, {o['go_on']:.0%} go on, chances x {o['true']}" if o else ""))

    def open(self, k):
        for r in (k, k + 1):                                   # a driver that goes ahead needs the next round's list too
            self.near(r)                                       # first: the list asks for more of a class that begins near (curriculum.near_floors)
            self.rest(r)
        self.stops(k)
        g = read_json(self.run / "gate" / "gate.json") or {}
        ahead = 0 if not self.a.overlap else self.a.quota_verbs if self.a.ahead is None else self.a.ahead
        want = {"round": k, "quota_verbs": self.a.quota_verbs, "state": "run", **({"quota_calls": self.a.quota_calls} if self.a.quota_calls else {}), "ahead": ahead,
                **({"frozen": {"policy": self.frozen(), "share": self.a.frozen_share}} if self.a.frozen_share else {}), **({"pool": self.a.pool_calls} if self.a.pool_calls else {}),
                **({"earlier": {"share": self.a.earlier_share, **({"tol": self.a.earlier_tol} if self.a.earlier_tol else {})}} if self.a.earlier_share else {})}      # (labtask/earlier.py)
        if self.a.pool_calls and str(k) not in self.s["opened"]:
            self.s["pool_from"] = {n: (read_json(self.run / "drivers" / n / "progress.json") or {}).get("calls_total") or 0 for n in self.names()}
        if {x: g.get(x) for x in want} != want:
            write_json(self.run / "gate" / "gate.json", dict(want, t=time.time()))
        if str(k) not in self.s["opened"]:
            self.s["opened"][str(k)] = time.time()
            self.save()
            self.log(f"round {k} open: {f'{self.a.pool_calls} calls of all together' if self.a.pool_calls else f'{self.a.quota_verbs} verbs per simulator'}, policy {self.s.get('serving') or 'base'}")

    def score(self, k):
        d = self.rd(k)
        if not (d / "stats.json").is_file():
            d.mkdir(exist_ok=True)
            t0 = time.time()
            how = ["--credit", self.a.credit] + (["--lam", self.a.lam] if self.a.lam is not None else []) + (["--next-gamma", self.a.next_gamma] if self.a.next_gamma is not None else [])
            for key in ("lying_pick", "wrong_done", "turn_clock", "blocked_grip", "held_end"):
                how += ["--" + key.replace("_", "-"), getattr(self.a, key)] if getattr(self.a, key) is not None else []
            how += ["--next-thing", self.a.next_thing] if self.a.next_thing is not None else []
            how += ["--cap-up", self.a.cap_up] if self.a.cap_up is not None else []
            how += ["--lost-pay", self.a.lost_pay] if self.a.lost_pay is not None else []
            how += ["--way-pay", self.a.way_pay] if self.a.way_pay else []
            how += ["--own-write", self.a.own_write] if self.a.own_write else []
            for _ in range(2):
                rc = self.finish(self.child([PY_SIM, "-B", HERE / "reward.py", "score", "--run", self.run, "--round", k, "--out", d, *how], d / "score.out"), 1200)
                if rc == 0 and (d / "stats.json").is_file():
                    break
                self.log(f"scoring round {k}: rc {rc}, {read_text(d / 'score.out')[-300:]!r}")
            else:                                             # the same rows would fail again after a new start: this round is lost, not the night
                fails, why = self.s.get("unscored", 0) + 1, f"scoring round {k} failed twice (rc {rc}), see {d}/score.out"
                self.s["skipped"][str(k + 1)] = why
                self.save(unscored=fails)
                self.alert(why, "score")
                if fails >= FAILS:
                    self.save(unscored=0)
                    raise Halt(f"{why}, the {fails}. in a row")
                return 0, []
            self.s["unscored"] = 0
            self.alert(None, "score")
            self.s["rows"].setdefault(str(k), {})["score_s"] = round(time.time() - t0, 1)
            self.compare(k)
            self.lead(k)
        st = read_json(d / "stats.json") or {}
        rows = [json.loads(x) for x in open(d / "samples.jsonl", encoding="utf-8") if x.strip()] if (d / "samples.jsonl").is_file() else []
        fig = reply_figures(rows)
        n = sum(f["n"] for f in fig.values())
        if self.s["reference"] is None and n >= self.a.min_rows and enough_verbs(st):
            self.save(reference={"round": k, "replies": fig, "stats": {"S": st.get("S"), "shortcuts": st.get("shortcuts"), **({"asked": st["asked"]} if "asked" in st else {})}})
        ref = self.s["reference"] or {}
        drift, bad = judge_round(fig, st, ref.get("replies"), ref.get("stats") or {}, self.guard)
        drift["entropy"] = unsure(rows)
        bad = bad + judge_unsure(drift["entropy"], st, self.guard)
        watch, seen = self.guard.get("entropy_watch"), read_text(self.run / "ALERT").split(" ")[2:3]
        if watch and drift["entropy"] is not None and enough_verbs(st) and seen in ([], ["unsure:"]):      # never over another line: those ask for something to be done
            self.alert(f"round {k}: the answers' spread is {drift['entropy']} a token, over {watch}; only a line, nothing was done" if drift["entropy"] > watch else None, "unsure")
        row = self.s["rows"].setdefault(str(k), {})
        by = {str(p): sum(1 for r in rows if str(r["meta"].get("policy")) == p) for p in sorted({str(r["meta"].get("policy")) for r in rows})}
        row.update(round=k, policies=by, rows=n, S=st.get("S"), ok=st.get("ok"), asked=st.get("asked"), own_share=st.get("own_share"), costly=st.get("costly"),
                   **({"by_start": st["by_start"]} if st.get("by_start") else {}), **({"by_body": st["by_body"]} if st.get("by_body") else {}),
                   by_class={c: {x: v.get(x) for x in ("asked", "ok", "rate", "R", "phi_start", "phi_end", "turns")} for c, v in (st.get("by_class") or {}).items()},
                   begins_lost=len(st.get("begins_lost") or []), not_available=sum((st.get("not_available") or {}).values()),
                   replies=fig, shortcuts=st.get("shortcuts"), walks=st.get("walks_automatic"), events=st.get("events"), drift=drift, guard=bad)
        self.save()
        self.log(f"round {k} scored: {n} rows by {by}, S {st.get('S')}, verbs {st.get('ok')}/{st.get('asked')}, calls that cost something {st.get('costly')}, drift {drift}"
                 + "".join(f"; {b}: S {x['S']}, verbs {x['ok']}/{x['asked']}" for b, x in (st.get("by_body") or {}).items()))      # several robots (bodybook.py): each by itself
        if st.get("blocked_grips"):
            self.log(f"round {k}: own picks by whether the hand fits at the next place: {st['blocked_grips']}")
        if st.get("lost_for_good"):
            self.log(f"round {k}: tries that end lost for good [how many, what was taken from them]: {st['lost_for_good']}")
        if st.get("caps_open_side_up"):
            self.log(f"round {k}: own done uncaps whose cap lies open side up, of all own done uncaps: {st['caps_open_side_up']}")
        if st.get("next_thing"):
            self.log(f"round {k}: own picks and uncaps, and what became of their thing's next step: {st['next_thing']}")
        if (self.a.stop_hopeless or "off") != "off":
            from rua.rl_lab import stopplan as SP
            if said := SP.line(read_json(d / "turns.json") or [], self.a.stop_hopeless):
                self.log(f"round {k}: {said}")
        for x in st.get("begins_lost") or []:                      # said aloud: a fault of a start must not hide behind "not asked"
            self.log(f"round {k}: NOT ASKED, it began without its thing in the hand, or spilled: {x['driver']} {x.get('task') or ''} k {x['k']} {x['cls']} {str(x['verb']).split('|')[-1]} (stage {x['was']}, the judge says {x['now']})")
        foreign = [p for p in by if p[:3] == "it_" and int(p[3:]) > k]
        if foreign:
            self.log(f"round {k} holds calls of {foreign}: this run has not made them, somebody else loads adapters into its server")
        blind = [x for x, v in drift.items() if v is None]
        if blind:
            self.log(f"round {k}: the guard is blind on {blind}: stats.json (or the first round's) does not hold these figures")
        return n, bad

    def compare(self, k):
        """The same verbs early and late (progress.py) -> RUN/learning.json, one line per class in the log.  Only a report: nothing hangs on it."""
        if not (HERE / "progress.py").is_file():
            return
        base = ["--carry-base", self.a.carry_base] if getattr(self.a, "carry_base", None) else []      # (carry.py)
        ways = ["--habits", self.run / "habits_rows.json"] if getattr(self.a, "habits", None) else []               # (habits.py)
        rc = self.finish(self.child([PY_SIM, "-B", HERE / "progress.py", self.run, "--json", self.run / "learning.json", *base, *ways], self.run / "progress.out"), 300)
        rep = read_json(self.run / "learning.json") or {}
        g = rep.get("groups") or {}
        tasks = [n for n in g if n.startswith("task ") and " / " not in n]
        what = {n.split(" ", 1)[1] if " " in n else n: v for n, v in g.items() if n == "all" or n.startswith("class ") or (n in tasks and len(tasks) > 1) or (n.startswith("body ") and " / " not in n)}
        self.log(f"the same verbs over rounds 0-{k}, change of R per 10 rounds (verbs tried again): "
                 + ("; ".join(f"{n} {v['R']['per_10_rounds']:+.3f} +- {v['R']['err']:.3f} ({v['R']['repeated']})" for n, v in what.items() if v["R"]["per_10_rounds"] is not None) or f"nothing yet (rc {rc})"))
        if base:
            self.log(str(rep.get("carry") or f"own steps: nothing said (rc {rc}), see {self.run}/progress.out")[:900])
        if ways:
            self.log(str(rep.get("habits") or f"habits: nothing said (rc {rc}), see {self.run}/progress.out")[:1500])

    def ask(self, new):
        """--ask N: after every Nth update the same recorded questions go to the new version and to the policy the run began with (ask.py).  Its own child, nobody waits for it; what it found stands
        in the log at the next update.  Only a report: nothing hangs on it, and nothing that goes wrong with it is more than a line here."""
        if not getattr(self.a, "ask", 0) or not (HERE / "ask.py").is_file():
            return
        try:
            d = self.run / "ask"
            d.mkdir(exist_ok=True)
            was = read_json(d / "line.json") or {}
            if was.get("line") and was.get("version") != self.s.get("ask_said"):
                self.s["ask_said"] = was["version"]
                self.log(str(was["line"])[:1800])
            if int(new[3:]) % int(self.a.ask):
                return
            if not self.pinned():
                return self.log("ask: the servers hold the policy the run began with only with --frozen-share: not asked")
            p = self.child(["bash", HERE / "nocard.sh", PY_SIM, "-B", HERE / "ask.py", "go", self.run, "--policy", ",".join(self.urls), "--version", new, "--start", self.frozen()], d / "ask.out",
                       dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1"))
            self.children.remove(p)                              # never killed in the middle of a question (SGLang would count its policy as in use for ever): when this loop goes it ends by itself after the answer
        except Exception as exc:                                 # noqa: BLE001
            self.log(f"ask: {type(exc).__name__}: {exc}"[:300])

    def lead(self, k):
        """--frozen-share: one line a round, does the training teach?  (lead.py)  Only a report: nothing hangs on it.  Loud (RUN/ALERT) when the lead of all rounds so far over the
        policy the run began with is still below its error at the 25th round, or below minus its error from the 10th on: before that a run that learns looks the same too often."""
        if not self.a.frozen_share or not (HERE / "lead.py").is_file():
            return
        rc = self.finish(self.child([PY_SIM, "-B", HERE / "lead.py", self.run, "--round", k, "--json", self.run / "lead.json"], self.run / "lead.out"), 300)
        r = read_json(self.run / "lead.json") or {}
        if rc != 0 or r.get("round") != k:
            return self.log(f"lead.py rc {rc}, see {self.run}/lead.out")
        self.log(r["line"])
        self.alert(r["line"] if r["loud"] else None, "no-lead")

    def follow_kl(self, log):
        """The next update's learning rate from this one's KL (--kl-aim): at most x 1.4 up and x 0.5 down; never up after an update that held
        warm-up steps, whose KL says nothing about the full rate."""
        tail = getattr(self.a, "kl_rule", None) == "tail" and log.get("kl_tail")
        kl, lr = log["kl_tail"] if tail else log.get("kl_last"), self.a.lr
        if not self.a.kl_aim or not kl or log.get("stopped") == "not finite":
            return
        up = 1.0 if (log.get("opt_steps_total") or 99) - (log.get("steps_done") or 0) < (self.a.warmup or 10) or (tail and (log.get("tail_own_share") or 0) > 0.5) else 1.4
        self.a.lr = float(f"{min(self.a.lr_max, (self.s.get('lr_cap') or {}).get('lr') or self.a.lr_max, max(self.a.lr_min, lr * min(up, max(0.5, (self.a.kl_aim / kl) ** 0.5)))):.3g}")
        self.s["lr_now"] = self.a.lr
        if self.a.lr != lr:
            self.log(f"lr {lr} -> {self.a.lr} (kl_{'tail' if tail else 'last'} {kl}, aim {self.a.kl_aim})")

    def samples_for(self, k) -> list:
        """The rows of update k: round k-1's, and with --rows-rounds N those of the N-1 rounds before it (not of a round that was taken back or could not be scored)."""
        old = [self.rd(r) / "samples.jsonl" for r in range(k - 2, max(-1, k - 1 - int(self.a.rows_rounds or 1)), -1) if str(r + 1) not in self.s["skipped"]]
        files = [self.rd(k - 1) / "samples.jsonl"] + [f for f in old if f.is_file() and f.stat().st_size]
        return [self.kept(f) for f in files] if self.s.get("condemned") else files

    def kept(self, f):
        """The rows of a round without those that a condemned policy wrote (--on-bad hold: after a way back over several updates the open round is mostly theirs); the file itself when there are none."""
        bad = set(self.s.get("condemned") or ())
        if not bad:
            return f
        lines = [x for x in open(f, encoding="utf-8") if x.strip()]
        left = [x for x in lines if str((json.loads(x).get("meta") or {}).get("policy")) not in bad]
        if len(left) == len(lines):
            return f
        out = f.with_name("samples_kept.jsonl")
        out.write_text("".join(left), encoding="utf-8")
        return out

    def update(self, k):
        """it_<k> from round k-1's rows (samples_for).  -> its name, or None when there is nothing to learn from."""
        out = self.it(k)
        if str(k) in self.s["skipped"]:
            return None
        if not (out / "train_log.json").is_file():
            t0, src = time.time(), self.rd(k - 1)
            cmd = [PY_TRAIN, "-B", HERE / "train_ppo.py", "--samples", ",".join(map(str, self.samples_for(k))), "--out", out, "--cards", self.a.train_cards, "--seed", k]
            if self.s["good"] and self.s["good"] != BASE:
                cmd += ["--init", self.run / self.s["good"]]
            for key in TRAIN_KEYS:
                if getattr(self.a, key) is not None:
                    cmd += [f"--{key.replace('_', '-')}", getattr(self.a, key)]
            rc = self.finish(self.child(cmd, src / "train.out"), self.a.train_max_s)
            if rc != 0:                                       # once more: a card may have been short of memory for a moment
                self.log(f"update {k}: rc {rc}, tried again; {read_text(src / 'train.out')[-300:]!r}")
                rc = self.finish(self.child(cmd, src / "train.out"), self.a.train_max_s)
            if rc != 0:                                       # its rows are lost, the training is not
                fails = self.s.get("failed", 0) + 1
                self.s["skipped"][str(k)] = f"the trainer failed twice (rc {rc})"
                self.save(failed=fails)
                if fails >= FAILS:
                    self.save(failed=0)
                    raise Halt(f"update {k} failed twice (rc {rc}), the {fails}. in a row, see {src}/train.out")
                self.log(f"update {k} failed twice (rc {rc}), see {src}/train.out: the round's calls are left out, the loop goes on")
                if fails > 1:
                    self.alert(f"{fails} updates in a row failed (last {k}, rc {rc}), see {src}/train.out", "trainer")
                return None
            self.s["failed"] = 0
            self.alert(None, "trainer")
            self.s["rows"].setdefault(str(k - 1), {})["train_s"] = round(time.time() - t0, 1)
        log = read_json(out / "train_log.json")
        if self.s["entropy0"] is None:
            self.s["entropy0"] = log.get("entropy") or log.get("entropy_first")
        new = self.s.get("followed") != out.name
        if new:                                                                  # (not twice, when a loop started again passes here again)
            self.follow_kl(log)
            self.s["followed"] = out.name
        keep = ("rows_used", "learned", "phases_s", "steps_done", "opt_steps_total", "stopped", "ratio", "clip_share", "kl", "kl_last", "kl_tail", "tail_own_share", "rows_older", "kl_first_same", "entropy_first", "entropy_last", "ref_kl", "grad_norm", "pull_back",
                "lr", "reply_len_mean", "adv_by_class", "left_out", "too_long", "samples_per_s", "train_s", "wall_s", "peak_gb", "cards")
        self.s["rows"].setdefault(str(k - 1), {})["update"] = {"name": out.name, **{x: log.get(x) for x in keep}}
        self.save()
        self.log(f"{out.name}: {json.dumps({x: log.get(x) for x in keep if x not in ('adv_by_class', 'left_out', 'too_long', 'learned')})}")
        for x in said_too_long(out.name, log.get("too_long")):
            self.log(x)
        if log.get("learned"):
            self.log(f"{out.name}, rows not seen before: " + "; ".join(f"{c} gain {v['gain']} z {v['z']}" + (f", clean {v['clean']} z {v['z_clean']}" if v.get("clean") is not None else "") + f" ({v['rows']})" for c, v in log["learned"].items()))
        bad = judge_update(log, self.s["entropy0"], self.guard)
        if self.a.on_bad == "hold" and log.get("stopped") == "not finite":          # no policy ran away, a number did: this update is left out, the training goes on
            os.rename(out, out.with_name(f"{out.name}.bad_{time.strftime('%H%M%S')}"))
            fails, self.s["skipped"][str(k)] = self.s.get("not_finite", 0) + 1, "the update was not finite"
            self.save(followed=None, not_finite=fails)
            self.log(f"{out.name} is not finite: left out ({fails} in a row)")
            if fails >= FAILS:
                self.save(not_finite=0)
                raise Halt(f"{out.name}: the {fails}. update in a row that is not finite")
            return None
        self.s["not_finite"] = 0
        if bad:
            os.rename(out, out.with_name(f"{out.name}.bad_{time.strftime('%H%M%S')}"))          # it is computed anew, with other settings
            self.s["followed"] = None
            raise BadPolicy(f"{out.name}: " + "; ".join(bad))
        return out.name

    def swap(self, name):
        t0, res = time.time(), {}
        self.save(serving=name)                                  # from now on a server that comes back gets this one
        for u in self.urls:
            refused, t1 = 0, time.time()
            while True:
                try:
                    if serving.adapters(u)[-1:] != [name]:
                        serving.load(u, self.run / name, self.a.keep, self.pinned())
                    if (self.run / name / "probe.json").is_file():
                        res[u] = serving.check(u, self.run / name)
                    break
                except serving.Stuck as exc:                     # it answers its calls and would never take an adapter again: a new one starts with `name`
                    refused += 1
                    if refused >= 3:
                        raise Halt(f"{name} could not be loaded into {u}: {str(exc)[:200]}") from exc
                    if u not in self.starting:
                        self.restart_server(u, exc)
                    while u in self.starting and time.time() - t1 < self.a.server_patience_s:
                        self.finish_wait(2)
                except Exception as exc:                                                    # noqa: BLE001
                    try:
                        serving.adapters(u)
                        refused += 1                             # it answers, but does not take the adapter
                    except Exception:                            # noqa: BLE001  it is away: tick() starts it again meanwhile
                        pass
                    if refused >= 3 or time.time() - t1 > self.a.server_patience_s:
                        raise Halt(f"{name} could not be loaded into {u}: {str(exc)[:200]}") from exc
                    self.log(f"{u}: {str(exc)[:160]} - trying {name} again")
                    self.finish_wait(self.a.retry_s)
        self.log(f"{name} serves after {time.time() - t0:.1f} s: {json.dumps(list(res.values()))}")
        if any(not r["ok"] for r in res.values()):
            raise Halt(f"the servers do not compute what the trainer computed for {name}: {res}")
        return round(time.time() - t0, 1), res

    def prune(self, k, keep=3):
        """Every adapter stays (0.3 GB each); the optimizer states and the server's copies only of the last updates and of the two one can go back to."""
        for d in self.run.glob("it_[0-9][0-9][0-9][0-9]"):
            if int(d.name[3:]) <= k - keep and d.name not in (BASE, self.s.get("good"), self.s.get("before"), self.s.get("serving"), *self.pinned()):
                (d / "optimizer.pt").unlink(missing_ok=True)
                shutil.rmtree(d / "adapter_srv", ignore_errors=True)

    def finish_wait(self, s):
        t0 = time.time()
        while time.time() - t0 < s:
            self.tick()
            time.sleep(0.5)

    def names(self) -> list:
        """The planned drivers' folders."""
        slots = sorted((read_json(self.run / "fleet.json") or {}).get("slots") or {}, key=int)
        return [f"slot{s}" for s in slots] or sorted(p.name for p in (self.run / "drivers").glob("slot*"))

    def wait(self, k):
        opened, enough_at, said, nobody = self.s["opened"][str(k)], None, time.time(), None
        while True:
            self.tick()
            names = self.names()
            P = {}
            for n in names:
                p = read_json(self.run / "drivers" / n / "progress.json") or {}
                P[n] = (p, pid_alive(p.get("pid")))
            now = time.time()
            if self.a.until and now > until_time(self.a.until, self.s).timestamp() + UNTIL_MORE_S:
                over, why, c = True, "--until is over", pool_over(P, k, self.a.pool_calls, self.s.get("pool_from") or {}, opened, now, 1e9)[3] if self.a.pool_calls else round_over(P, k, self.a.quota_verbs, self.a.quota_calls, opened, now, 1.0, 1e9, 1e9, None)[3]
            elif self.a.pool_calls:
                over, why, enough_at, c = pool_over(P, k, self.a.pool_calls, self.s.get("pool_from") or {}, opened, now, self.a.round_max_s)
            else:
                over, why, enough_at, c = round_over(P, k, self.a.quota_verbs, self.a.quota_calls, opened, now, self.a.enough, self.a.grace_s, self.a.round_max_s, enough_at)
            nobody = None if c["live"] else nobody or now
            if nobody and now - nobody > 900:
                self.alert(f"no simulator works since {time.strftime('%H:%M', time.localtime(nobody))} (round {k}, {c})", "simulators")
            elif not nobody:
                self.alert(None, "simulators")
            if over:
                self.s["rows"].setdefault(str(k), {}).update(rollout_s=round(now - opened, 1), drivers=dict(c, over=why))
                self.save()
                self.log(f"round {k} over after {now - opened:.0f} s: {why}, {c}")
                return
            if now - said > 300:
                said = now
                self.log(f"round {k}: {c}")
            if (read_json(self.run / "control.json") or {}).get("stop"):
                raise Halt("control: stop")
            time.sleep(self.a.poll_s)

    def line(self, k):
        row = self.s["rows"].pop(str(k), None)
        if row and k > self.s.get("lined", -1):              # not twice, when a loop started again passes here again
            self.s["lined"] = k
            row["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(self.run / "rounds.jsonl", "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            self.save()

    # ---- the whole thing
    def go(self):
        h = read_json(self.run / "HALTED.json")
        if h is not None:
            self.log(f"halted before: {json.dumps(h)[:400]} - remove HALTED.json to go on")
            return 4 if h.get("kind") == "policy" else 3
        self.alert(None)
        self.log(f"loop on {self.run}: from round {self.s['round']}, good {self.s['good']}, serving {self.s['serving']}, servers {self.urls}, trainer on {self.a.train_cards}")
        try:
            self.begin()
            if self.s.get("todo"):                               # killed on a way back: the same way on
                self.go_back()
            while True:
                try:
                    if self.one():
                        return 0
                except BadPolicy as h:
                    self.step_back(str(h))
        except Halt as h:
            return self.halt(str(h), "policy" if isinstance(h, BadPolicy) else "trouble")
        finally:
            self.kill_children()

    def one(self) -> bool:
        """One turn of the loop: score the round before, learn from it, swap, wait for the round that runs.  -> True when nothing is left to do."""
        a, k = self.a, self.s["round"]
        stop = self.control()
        held = self.held()
        last = stop or (a.rounds is not None and k >= a.rounds) or (a.until and dt.datetime.now() >= until_time(a.until, self.s))
        if a.overlap and not last:
            self.open(k)
        if k > self.s.get("first", 0):
            n, bad = self.score(k - 1)
            if not bad:
                self.fine(k - 1)
            if held:
                self.s["skipped"][str(k)] = "hold"
                if not last:
                    self.alert(f"HOLD since round {held['round']} ({held['why'][:200]}): {self.s['good']} plays on, nothing is learned until \"hold_over\": {held['round']} is written into control.json (round {k - 1}: S "
                               f"{(self.s['rows'].get(str(k - 1)) or {}).get('S')}{', judged bad: ' + '; '.join(bad) if bad else ''})", "policy", again=True)
            elif bad and k - 1 > self.s.get("pardoned", -1):       # the policies that sampled round k-1; the last one of them is `good` by now
                self.save(pardoned=k)                    # not judged again, and nothing is learned from it; round k was begun by the same policy: not judged either
                self.s["skipped"][str(k)] = "the round was judged bad"
                raise BadPolicy(f"round {k - 1}: " + "; ".join(bad))
            if self.s.get("condemned") and not last and str(k) not in self.s["skipped"]:
                f = self.kept(self.rd(k - 1) / "samples.jsonl")
                n = sum(1 for x in open(f, encoding="utf-8") if x.strip()) if f.is_file() else 0
            if not last and n >= a.min_rows:
                new = self.update(k)
                if new and self.s["good"] != new:
                    t, res = self.swap(new)
                    self.s["rows"].setdefault(str(k - 1), {}).update(swap_s=t, served=list(res.values()))
                if new:
                    self.save(before=self.s["good"] if self.s["good"] != new else self.s.get("before"), good=new)
                    self.prune(k)
                    self.ask(new)
            elif not last:
                self.s["skipped"][str(k)] = f"{n} rows"
                self.save()
                self.log(f"no update from round {k - 1}: {n} rows")
            self.line(k - 1)
        if last:
            self.log("control: stop" if stop else "last round done")
            return True
        self.open(k)
        self.wait(k)
        self.save(round=k + 1)
        return False

    def alert(self, why, kind="loop", again=False):
        """RUN/ALERT: one line for whoever watches the run; no file = nothing to look at.  None takes the line of its kind away again."""
        f = self.run / "ALERT"
        if why is None:
            if kind == "loop" or read_text(f).split(" ")[2:3] == [kind + ":"]:
                f.unlink(missing_ok=True)
        elif again or read_text(f).split(" ")[2:3] != [kind + ":"]:
            f.write_text(f"{time.strftime('%m-%d %H:%M:%S')} {kind}: {why}\n")
            self.log(f"ALERT {kind}: {why}")

    def back(self, why):
        """The policy that was measured last and passed goes back into the servers: a bad round condemns the newest policy that sampled it."""
        back, cand = None, ([self.s.get("before") or BASE] if why.startswith("round ") else []) + [self.s.get("good") or BASE]
        for n in cand:
            if (self.run / n / "adapter_srv").is_dir():
                back = n
                break
        for u in self.urls:
            try:
                if back:
                    serving.load(u, self.run / back, 1, self.pinned())
                self.log(f"{u} serves {serving.adapters(u)}")
            except Exception as exc:                                                        # noqa: BLE001
                self.log(f"{u}: {str(exc)[:200]}")
        self.save(good=back, serving=back)                       # (a server that did not answer gets it from tick())
        return back

    # ---- --on-bad hold (12-23 the five points).  run4's ladder went back to the policy the bad number belonged to, read it again six minutes later and halted for good.
    def fine(self, r):
        """Round r was judged and is good."""
        done = self.s.get("fine") or []
        if r in done:
            return
        self.s["fine"] = (done + [r])[-200:]
        cap = self.s.get("lr_cap")
        if cap and r > cap["round"]:
            cap["fine"] += 1
            if cap["fine"] >= AGAIN:
                self.s["lr_cap"] = None
                self.log(f"{AGAIN} good rounds since the way back: the rate may rise to {self.a.lr_max} again")
                if not self.s.get("hold"):
                    self.alert(None, "policy")
        self.save()

    def proved(self) -> str:
        """The newest policy whose own round and the two after it were judged and good; the one the run began with when there is none."""
        fine, bad = set(self.s.get("fine") or ()), set(self.s.get("condemned") or ())
        for d in sorted(self.run.glob("it_[0-9][0-9][0-9][0-9]"), reverse=True):
            n = int(d.name[3:])
            if d.name not in bad and all(n + i in fine for i in range(PROVED)) and (d / "adapter").exists():
                return d.name
        return self.frozen()

    def way_back(self, why):
        """What to do with a policy that ran away.  1: back to the one before it (an update that went too far in itself is made again from where it began), half the rate.  2, within AGAIN updates of
        the last time: back to the newest proved one, half the rate again.  3: there too, and hold: it plays on, nothing is learned until somebody writes "hold_over": the round the hold began into control.json."""
        k, last = self.s["round"], self.s.get("last_bad")
        step = min(3, int(self.s.get("bad_step") or 0) + 1) if last is not None and k - last < AGAIN else 1
        own = why.startswith("it_") and "KL to the base" not in why      # (that number belongs to the policy the update started from)
        to = self.proved() if step > 1 else (self.s.get("good") if own else self.s.get("before")) or BASE
        lr = self.a.lr if step == 3 else max(self.a.lr_min, 0.5 * self.a.lr)
        self.save(bad_at=(self.s.get("bad_at") or []) + [k], last_bad=k, bad_step=step, todo={"why": why, "step": step, "to": to, "lr": lr, "round": k})
        self.log(f"BAD POLICY ({step}. time): {why}")
        self.go_back()

    def go_back(self):
        t = self.s["todo"]
        d, n = self.run / t["to"], int(t["to"][3:])
        if not (d / "adapter_srv").is_dir():                     # (prune keeps the servers' copies of the last updates only)
            tmp = d / ".adapter_srv"
            shutil.rmtree(tmp, ignore_errors=True)
            if self.finish(self.child([PY_TRAIN, "-B", HERE / "server_adapter.py", "--adapter", d / "adapter", "--out", tmp], self.run / "zero.out"), 600) != 0 or not tmp.is_dir():
                raise Halt(f"the way back to {t['to']} is shut: the server's copy could not be made, see {self.run}/zero.out")
            os.rename(tmp, d / "adapter_srv")
        gone = {p.name for p in self.run.glob("it_[0-9][0-9][0-9][0-9]") if int(p.name[3:]) > n}
        for u in self.urls:
            try:
                serving.load(u, d, 1, self.pinned())
                self.log(f"{u} serves {serving.adapters(u)}")
            except Exception as exc:                                                        # noqa: BLE001  (a server that does not answer gets it from tick())
                self.log(f"{u}: {str(exc)[:200]}")
        self.a.lr = self.s["lr_now"] = t["lr"]
        self.s["lr_cap"] = {"lr": t["lr"], "round": t["round"], "fine": 0}
        if t["step"] == 3:
            self.s["hold"] = {"round": t["round"], "why": t["why"], "t": time.time()}
        say = f"{t['why']} | back to {t['to']}, " + ("HOLD: it plays on, nothing is learned until \"hold_over\": {t['round']} is written into control.json" if t["step"] == 3 else f"on with the rate {t['lr']:.3g}, no more for {AGAIN} good rounds")
        self.save(condemned=sorted(set(self.s.get("condemned") or ()) | gone), good=t["to"], before=t["to"], serving=t["to"], followed=None, todo=None)
        self.alert(say[:600], "policy", again=True)

    def held(self):
        """What the loop holds for, None: it learns.  It ends by the round it began, "hold_over": 31: a word left in the file from an older hold does not end a new one."""
        h = self.s.get("hold")
        if h and (read_json(self.run / "control.json") or {}).get("hold_over") == h["round"]:
            self.save(hold=None, last_bad=None, bad_step=0)
            self.log(f"control: hold_over {h['round']}: learning again")
            self.alert(None, "policy")
            h = None
        return h

    def step_back(self, why):
        """A policy that ran away: once back to the one before and on with half the learning rate, the second time within AGAIN updates the halt stands."""
        if self.a.on_bad == "hold":
            return self.way_back(why)
        k, seen = self.s["round"], self.s.get("bad_at") or []
        self.save(bad_at=seen + [k])
        if any(k - x < AGAIN for x in seen):
            raise BadPolicy(f"{why} (the second time within {AGAIN} updates: rounds {seen[-3:] + [k]})")
        self.log(f"BAD POLICY: {why}")
        name = self.back(why)
        self.a.lr = max(self.a.lr_min, 0.5 * self.a.lr)
        self.s["lr_now"] = self.a.lr
        self.save()
        self.log(f"back to {name}, on with half the learning rate: {self.a.lr}")

    def halt(self, why, kind="trouble"):
        if why == "control: stop":
            self.log(why)
            return 0
        self.log(f"HALT: {why}")
        back = self.back(why)
        write_json(self.run / "HALTED.json", {"why": why, "kind": kind, "round": self.s["round"], "good": back, "t": time.strftime("%Y-%m-%d %H:%M:%S")})
        if kind == "policy":
            self.alert(f"halted, the policy ran away: {why}"[:400])
        return 4 if kind == "policy" else 3


def read_text(p):
    try:
        return Path(p).read_text(errors="replace").strip()
    except OSError:
        return ""


def floors_of(said) -> dict:
    """{class: share} from {"recap": 0.4} or "recap=0.4,scrape=0"."""
    return {c: float(x) for c, x in (said.items() if isinstance(said, dict) else (w.split("=", 1) for w in str(said or "").split(",") if "=" in w))}


def until_time(hhmm, state):
    """The next HH:MM after the loop's first start (kept in the state, so a restart after midnight means the same moment)."""
    key = state.setdefault("until", {})
    if hhmm not in key:
        h, m = (int(x) for x in hhmm.split(":"))
        now = dt.datetime.now()
        t = now.replace(hour=h, minute=m, second=0, microsecond=0)
        key[hhmm] = (t if t > now else t + dt.timedelta(days=1)).isoformat()
    return dt.datetime.fromisoformat(key[hhmm])


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", required=True, help="the policy servers, e.g. http://127.0.0.1:18980/v1,http://127.0.0.1:18981/v1")
    ap.add_argument("--train-cards", required=True)
    ap.add_argument("--rounds", type=int, help="number of rounds (the last one is only measured)")
    ap.add_argument("--until", help="HH:MM: no round is opened after it")
    ap.add_argument("--quota-verbs", type=int, default=4, help="verbs asked of the model, per simulator and round")
    ap.add_argument("--quota-calls", type=int, help="... or so many model calls, whichever comes first")
    ap.add_argument("--ahead", type=int, help="so many verbs of the next round may a driver do that has done its quota while others still work (default: a whole quota; 0: it waits)")
    ap.add_argument("--no-overlap", dest="overlap", action="store_false")
    ap.add_argument("--pool-calls", type=int, help="a round is over when all drivers together have made so many model calls: nobody waits for the slowest (gate.py \"pool\"); the quotas, --ahead, --enough and --grace-s are not asked then")
    ap.add_argument("--enough", type=float, default=0.9, help="share of the live drivers after which the rest gets only --grace-s")
    ap.add_argument("--grace-s", type=float, default=180, help="... this long: a verb may take 24 turns of 10 s; who is done works for the next round meanwhile (--ahead)")
    ap.add_argument("--round-max-s", type=float, default=3600)
    ap.add_argument("--min-rows", type=int, default=64, help="fewer rows: no update from this round")
    ap.add_argument("--train-max-s", type=float, default=5400)
    ap.add_argument("--keep", type=int, default=2, help="adapters kept on a server")
    ap.add_argument("--ensure", default=None, help="command that repairs simulators and drivers (default: fleet.py ensure --run RUN; '' = none)")
    ap.add_argument("--ensure-s", type=float, default=30)
    ap.add_argument("--server-dead-s", type=float, default=90, help="a policy server that is silent for so long is started again (at once when its process is gone)")
    ap.add_argument("--server-patience-s", type=float, default=1800, help="how long a swap waits for a server that is away")
    ap.add_argument("--retry-s", type=float, default=15)
    ap.add_argument("--poll-s", type=float, default=2.0)
    ap.add_argument("--stop-hopeless", choices=("off", "shadow", "on"), default="off", help="a training try that is as good as lost ends early (stopplan.py, labtask/hopeless.py); shadow: nothing is ended, rows and log say what would have been")
    ap.add_argument("--stop-frozen", type=int, default=1, help="1: with --stop-hopeless on the frozen policy's tries end by the same table and a lot of their own, else trained minus frozen measures the rule; 0: they are only noted")
    ap.add_argument("--stop-under", type=float, help="with --stop-hopeless: the chance of being done under which a try is as good as lost (default 0.05)")
    ap.add_argument("--blocked-grip", type=float, help="how much less the end of a done pick pays whose hand does not stand clear where the next step, by its own first text, sets the thing down (default 0)")
    ap.add_argument("--lost-pay", type=float, help="the most a try adds up to that ends where its task cannot go on, taken from the answer that lost it (default: paid as before; 0 = nothing)")
    ap.add_argument("--way-pay", type=float, help="so many times what the way of the hand (hand, turn, tilt, palm, height, order) earned in this thing in the last 25 rounds, beyond the whole kind, is added to an answer's credit (default 0 = nothing; waypay.py)")
    ap.add_argument("--own-write", type=int, choices=(0, 1), default=0, help="1: a done pick whose thing stood still in the hand and is lost at a write of the walk right after it is kept out of the learner: no row, no price (reward.our_losses; default 0)")
    ap.add_argument("--cap-up", type=float, help="what a done uncap pays whose cap lies open side up (default 1, as any other; not together with --next-thing)")
    ap.add_argument("--lying-pick", type=float, help="what the end of a done pick pays whose thing lies in the hand (default 1, as an upright one)")
    ap.add_argument("--on-bad", choices=("halt", "hold"), default="halt", help="a policy that ran away the second time within 5 updates: halt = the loop ends for good; hold = back to the last policy that three rounds have proved, and the third time that one plays on and nothing is learned until control.json says \"hold_over\": the round it began")
    ap.add_argument("--held-end", type=float, help="what is left of the share for getting nearer when a place runs out of turns with its thing still in the hand (default 1)")
    ap.add_argument("--next-thing", type=float, help="share a done pick or uncap gets of its thing's next step (place; recap), when the model did that too, above how often that step is done (default 0)")
    ap.add_argument("--turn-clock", choices=("turns", "actions"), help="what the discount of a later turn goes by: turns (default) or robot actions, so that a longer block is no saving (reward.units)")
    ap.add_argument("--wrong-done", type=float, help="what is left of the share for getting nearer when the model says done() and it is not (default 1)")
    ap.add_argument("--next-gamma", type=float, help="share a done verb gets of what the next hand verbs of its command got (default: reward.NEXT_GAMMA, .5; 0 = nothing)")
    ap.add_argument("--credit", choices=("gae", "gae2", "gae3", "returns"), default="gae", help="how a call's advantage is made: a state's value and a share of what follows (advantage.py; gae2: the value knows a verb that is done; gae3: it reads the words of the start and of the last outcome too, textvalue.py) | full return minus the other tries' mean")
    ap.add_argument("--lam", type=float, help="credit gae: how far a call answers for what follows it (default: advantage.LAMBDA)")
    ap.add_argument("--focus", type=float, default=1.0, help="share of a task's hand verbs the model is asked for in a round: those whose tries came out most differently (curriculum.py); 1 = all")
    ap.add_argument("--explore", type=float, default=0.2, help="with --focus: each of the other verbs is asked all the same with this probability, drawn anew every round")
    ap.add_argument("--floors", default=None, help="with --focus: the share of a class that is asked in any case, by class: recap=0.4,scrape=0 (others: curriculum.FLOOR, NEAR_FLOOR); 0 = only what the spread or the lot brings; "
                                                   "-1 = the class is left to the helper")
    from rua.rl_lab.nearstart import mishap_word, share_word, stage_word
    ap.add_argument("--mishap-share", type=mishap_word, default=None, help="so many of a class's training tries begin after a mishap a person would put right (nearstart.py, labtask/mishapstart.py): pick=0.1,place=0.1 (default none)")
    ap.add_argument("--earlier-share", type=share_word, default=None, help="this share of the training tries (of a class: pick=0.25,door=0.25) is told how an earlier try from the same start began and what the robot answered, where one "
                                                                          "is on record whose first move did not get there (labtask/earlier.py); default none")
    ap.add_argument("--earlier-tol", type=float, default=None, help="with --earlier-share: mm the thing may stand elsewhere than in the try that is told of (default 5; about 70 with HOST2_VARY)")
    ap.add_argument("--near-share", type=share_word, default=None, help="this share of the training tries of a hand verb begins with the hand already near (nearstart.py; 0 = off; not given: near_share in fleet.json's driver block); "
                                                                        "one number, or by class: recap=1,pipette=0.8 (classes not named: 0)")
    ap.add_argument("--near-stage", type=stage_word, default=None, help="with --near-share: where they begin at first: held (the first grip made; classes without it near2) | near2 (default) | near1 "
                                                       "(8 cm further back), or by class: uncap=held,recap=held,pick=near2; doors also door=ajar70 | ajar45 | ajar20: the leaf stands that far open (nearstart.py)")
    ap.add_argument("--near-classes", default=None, help="with --near-share: only these classes, separated by commas (default: pick, uncap, recap, door, valve, press, pipette)")
    ap.add_argument("--chains", type=float, default=0.0, help="with --focus: this share of a round's calls goes to hand verbs that belong together (take, open, pour, close, put back), asked one after the other, so that a verb begins from "
                                                              "what the model itself left (chains.py); the number of calls stays what --focus, --explore and --floors come to; 0 = verb by verb")
    ap.add_argument("--chain-len", type=int, help="with --chains: about so many verbs a chain (chains.LENGTH, 5)")
    ap.add_argument("--chain-fail", choices=("go", "end"), help="with --chains: after a verb the model did not do itself the chain goes on from what the helper put right, or the rest of it is the helper's (default)")
    ap.add_argument("--chain-plan", help="with --focus: chains whose share and length grow with the run, by the round or by each task's own success, in place of the three above: \"share=.4-.8,len=5-20,by=own,at=.65-.85\" "
                                              "(chainplan.py; in control.json a dict); none = the three above")
    ap.add_argument("--step-worth", help="with --focus: how often a step is asked follows what it gives a row of own steps in the whole task, floors kept, at most so many times the planner's own share, set anew every so many rounds: "
                                               "\"top=4,every=10,first=.5\" (stepworth.py; in control.json a dict); none = the planner's own choice")
    ap.add_argument("--carry-base", help="one line a round, how far the model's own steps carry beside an earlier run: the file `carry.py base RUN --out FILE` made; none = no line")
    ap.add_argument("--habits", type=int, default=0, help="1: one line a round, what the newest policy versions do differently from the policy the run began with, ten behaviours counted from the answers (habits.py); 0 = no line")
    ap.add_argument("--ask", type=int, default=0, help="N: after every Nth update the same 200 recorded questions are put to the new version and to the policy the run began with, beside the drivers' calls: what does it do "
                                                       "differently? (ask.py, RUN/ask; needs --frozen-share); 0 = off")
    ap.add_argument("--focus-from", default="", help="with --focus: earlier runs (folders, comma) whose tries count too")
    ap.add_argument("--frozen-share", type=float, default=0.0, help="this share of the tries, by lot, is played by the policy the run began with: the comparison inside the run (lead.py, RUN/lead.json); nothing is learned from them")
    ap.add_argument("--start-from", default="", help="the run begins with this policy (an it_00NN folder of another run on the same model) and not with the base model")
    ap.add_argument("--kl-aim", type=float, default=0.0, help="the learning rate follows: aim at this kl_last (0: lr stays as it is)")
    ap.add_argument("--kl-rule", choices=("last", "tail"), default="last", help="with --kl-aim: the KL the rate follows: the last step's | the mean of the last third of the steps over rows not seen before, and no rise after an update "
                                                                               "whose new rows were for more than half sampled by the very policy it began with")
    ap.add_argument("--rows-rounds", type=int, default=1, help="the rows of so many of the last rounds are in every update (each is trained on so many times, one update apart)")
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--lr-max", type=float, default=5e-4)
    for key, t, d in (("lr", float, 5e-5), ("clip", float, 0.2), ("epochs", int, 1), ("ref_kl", float, 0.01), ("ref_frac", float, None), ("target_kl", float, 0.05), ("ent", float, 0.0), ("agg", str, None),
                      ("rows_per_step", int, 64), ("max_rows", int, 0), ("keep_share", float, None), ("prompt_grad", int, None), ("fade", float, None), ("first_layer", int, None), ("group_tokens", int, None), ("mem_gb", float, None),
                      ("warmup", int, None), ("max_grad_norm", float, None), ("words_weight", float, None), ("lost_weight", float, None), ("pg", str, None), ("weight_cap", float, None)):
        ap.add_argument(f"--{key.replace('_', '-')}", type=t, default=d, help="train_ppo.py")
    ap.add_argument("--max-tokens", type=int, help="a call whose prompt is longer is not learned from (default: train_ppo.py's 32000; 0 = no limit): the last turns of long steps.  loop.log says after every update how many "
                                                   "rows that were and of which steps; the larger it is, the more memory one row needs on the trainer's card (GUIDE.md)")
    return ap


LAM_LEAST = 0.85


def lam_too_low(credit, lam) -> str:
    """Why this lam is not taken, or ''.  Left out, advantage.py's old .3 would be taken without a word: run2 was paid so, and its credit went to letting a thing go
    before looking (-.56 +- .11 for looking first, 877 first carries; the same rows with .85: +.25 +- .12)."""
    if not str(credit or "").startswith("gae") or lam is not None and float(lam) >= LAM_LEAST:
        return ""
    return (f"lam {'is not given (.3 would be taken)' if lam is None else f'{lam} is below {LAM_LEAST}'}: with .3 run2's credit taught letting go before looking (12-23); "
            f"give --lam {LAM_LEAST} or more, or have the pairs counted first and change LAM_LEAST in rua/rl_lab/loop.py")


def main(argv=None):
    a = parser().parse_args(argv)
    if (why := lam_too_low(a.credit, a.lam)):
        print(why, file=sys.stderr, flush=True)
        if Path(a.run).is_dir():
            (Path(a.run) / "ALERT").write_text(f"{time.strftime('%m-%d %H:%M:%S')} loop: not started: {why}\n")
        return 4                                                 # (keep_loop.sh does not try again)
    if a.ensure is None:
        a.ensure = f"{PY_SIM} -B rua/rl_lab/fleet.py ensure --run {Path(a.run).resolve()} --owner {os.getpid()}"
    return Loop(a).go()


if __name__ == "__main__":
    sys.exit(main())
