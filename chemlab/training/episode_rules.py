"""The rules of an episode that do not need the lab, in plain Python, so their tests run anywhere (tests/rules.py).  Used by
turn_reward_env.py (the workers), env_server.py (curriculum, which episodes count) and chemlab_agent_loop.py (short old turns).

  outcome            0.5 q + 0.5 pass; an episode that was ended from outside (turn cap, time cap, replies without a command,
                     loop) is still graded, and a pass counts x 0.8
  RepeatTracker      a small cost only for (i) a read-only query repeated with an unchanged reply, (ii) a command sent again
                     word for word after the same command was refused or failed
  LoopDetector       the same command 5 times in a row, equal replies (lab-time stamps left out), no lab time passing, waiting
                     commands exempt: the episode is ended
  StallCounter       env server --stall-turns, off by default, training episodes only: N turns in a row without a new best
                     progress P: the same ending (done_reason 'stall')
  safety_notice      'lab notice: <rule> (<container or instrument> at <place> - <note>): <reason; numbers>; see chemlab safety'
                     for the minor safety events and spills of a turn
  TaskCurriculum     pass rates per (task, start): easy tasks retire, earlier starts unlock, a task that always fails is drawn
                     less, one that passes 10 to 90 % is drawn more, the progress reward goes off above 30 %; kept as JSON
  record_half        the history of first-half groups (env server --half-share: from scratch, ended where the later expert
                     start would begin), kept apart from (task, start)
"""
import json
import os
import random
import re

# ------------------------------------------------------------------ outcome
W_Q, W_PASS = 0.5, 0.5


def outcome(q, passed, forced, forced_scale=0.8):
    """Outcome reward of an L4 episode: 0.5 q + 0.5 pass (x forced_scale when the episode did not end on the agent's own
    submit).  q None (no adapter) counts as 0."""
    q = 0.0 if q is None else max(0.0, min(1.0, float(q)))
    return W_Q * q + W_PASS * (1.0 if passed else 0.0) * (forced_scale if forced else 1.0)


# ------------------------------------------------------------------ text helpers
_FOOTER = re.compile(r"\[exit (\S+) \| lab time [^\]]*\]")
_HMS = re.compile(r"\b\d{1,3}:\d{2}:\d{2}(?:\.\d+)?\b")


def strip_lab_time(text):
    """A reply with its lab-time stamps removed: the footer's 'lab time X of Y' and any h:mm:ss clock reading."""
    text = _FOOTER.sub(lambda m: "[exit %s]" % m.group(1), text or "")
    return _HMS.sub("<t>", text)


_CHEMLAB_SUB = re.compile(r"(?:^|[;&|(]\s*)chemlab\s+([\w-]+)")
READ_ONLY_SUBS = {"help", "describe", "list", "status", "log", "history", "safety", "security"}
_WAIT = re.compile(r"(?:^|[;&|(]\s*)chemlab\s+wait\b|\s--wait\b")


def is_read_only(cmd):
    """Every chemlab call in the command is a query (help / describe / list / status / log / history / safety) or --help."""
    if not cmd:
        return False
    subs = _CHEMLAB_SUB.findall(cmd)
    return bool(subs) and all(x in READ_ONLY_SUBS or " --help" in cmd for x in subs)


def is_wait(cmd):
    return bool(cmd) and bool(_WAIT.search(cmd))


# ------------------------------------------------------------------ repeats
class RepeatTracker:
    """repeat_kind(cmd, obs, exit) after each turn: 'ro' / 'refused' / None.  Normal repetition (pipetting again, chemlab wait
    on a job) costs nothing."""

    def __init__(self):
        self.ro_seen = {}         # read-only command -> its last reply (lab time stripped)
        self.last_exit = {}       # command -> exit code of its last attempt

    def repeat_kind(self, cmd, obs, exit_code):
        if not cmd:
            return None
        kind = None
        prev_exit = self.last_exit.get(cmd)
        if prev_exit is not None and str(prev_exit) not in ("0", "None"):
            kind = "refused"
        if is_read_only(cmd):
            s = strip_lab_time(obs)
            if kind is None and self.ro_seen.get(cmd) == s:
                kind = "ro"
            self.ro_seen[cmd] = s
        # a verb whose built-in wait ended early at a lab event (refused/WAIT_ENDED_EARLY, exit 3)
        # was not refused for anything the agent did wrong: sending it again is not a 'refused' repeat
        self.last_exit[cmd] = 0 if 'WAIT_ENDED_EARLY' in (obs or '') else exit_code
        return kind


# ------------------------------------------------------------------ loops
class LoopDetector:
    """feed(cmd, obs, dt_lab_s) -> True on the turn that makes `n` identical turns in a row (same command, same reply after
    stripping lab-time stamps, no lab-time advance, not a wait-type command)."""

    def __init__(self, n=5):
        self.n = int(n)
        self.key = None
        self.run = 0

    def feed(self, cmd, obs, dt_lab_s):
        try:
            moved = abs(float(dt_lab_s or 0.0)) > 1e-9
        except (TypeError, ValueError):
            moved = False
        if not cmd or moved or is_wait(cmd):
            self.key, self.run = None, 0
            return False
        key = (cmd, strip_lab_time(obs))
        if key == self.key:
            self.run += 1
        else:
            self.key, self.run = key, 1
        return self.n > 0 and self.run >= self.n


# ------------------------------------------------------------------ stall stop (training only)
def parse_stall(spec):
    """--stall-turns 'LEVEL:N[,LEVEL:N]...[@TAG[,TAG]...]' -> ({level: N}, {long tags it also covers}).  '' -> ({}, set())."""
    spec = (spec or '').strip()
    if not spec:
        return {}, set()
    levels, _, tags = spec.partition('@')
    out = {}
    for x in levels.split(','):
        if x.strip():
            a, b = x.split(':')
            if int(b) <= 0:
                raise ValueError('--stall-turns: N must be > 0 (%r)' % x)
            out[int(a)] = int(b)
    return out, {t.strip() for t in tags.split(',') if t.strip()}


def stall_applies(tag, level, stall, stall_tags, long_tags):
    """N for an episode of (tag, level), or 0: training episodes only (tag 'train*'); never validation ('dev*'); the long
    from-scratch tags (--long-tags) only when the --stall-turns option names them after '@'."""
    tag = str(tag or '')
    if not stall or not tag.startswith('train') or (tag in long_tags and tag not in stall_tags):
        return 0
    try:
        return int(stall.get(int(level), 0))
    except (TypeError, ValueError):
        return 0


class StallCounter:
    """feed(P) after each agent turn -> True on the turn that makes `n` agent turns in a row without a new best milestone
    progress P (P is the progress gain since the hand-over, 0 there; expert-prefix turns never reach the counter)."""

    def __init__(self, n):
        self.n = int(n)
        self.best = 0.0
        self.run = 0
        self.turns = 0

    def feed(self, p):
        self.turns += 1
        try:
            p = float(p)
        except (TypeError, ValueError):
            p = self.best
        if p > self.best + 1e-9:
            self.best, self.run = p, 0
        else:
            self.run += 1
        return self.n > 0 and self.run >= self.n


# ------------------------------------------------------------------ safety notices
def _num_text(x, digits=3):
    try:
        return ("%%.%dg" % digits) % float(x)
    except (TypeError, ValueError):
        return None


def _event_facts(e):
    """The facts an event carries beyond its rule : what happened and the numbers, from its own fields - the
    reason (reason / cause / why / detail) and a load against its limit, an overpressure, a spilled volume.  No advice."""
    facts = []
    for k in ("reason", "cause", "why", "detail"):
        v = e.get(k)
        if isinstance(v, str) and v.strip() and len(v) < 160:
            facts.append(v.strip())
            break
    load, cap = _num_text(e.get("load_ml_h")), _num_text(e.get("capacity_ml_h"))
    if load and cap:
        p = e.get("pressure_pa")
        facts.append("load %.0f mL/h exceeds the limit %.0f mL/h%s" % (float(e["load_ml_h"]), float(e["capacity_ml_h"]),
                                                                     " at %.0f mbar" % (float(p) / 100.0) if isinstance(p, (int, float)) else ""))
    for k, lim in (("load_N", "max_N"), ("load_kg", "max_kg"), ("pressure_pa", "limit_pa"), ("p_pa", "rating_pa")):
        if k == "pressure_pa" and load:
            continue
        a, b = _num_text(e.get(k)), _num_text(e.get(lim))
        if a and b:
            facts.append("%s %s exceeds the limit %s" % (k, a, b))
    if e.get("overpressure_pa") is not None and _num_text(e.get("overpressure_pa")) and not any("overpressure" in f for f in facts):
        facts.append("overpressure %s kPa" % _num_text(float(e["overpressure_pa"]) / 1000.0))
    if _num_text(e.get("volume_ml")):
        facts.append("about %s mL" % _num_text(e["volume_ml"], 2))
    return facts


def safety_notice(events, minor_desc):
    """Notice lines for the minor safety / spill events of one turn.  events: world event dicts (kind safety / spill, rule,
    container, instrument, and where available where / where_note / cause / why / detail / numbers); minor_desc: world/safety.py
    MINOR (rule -> description).  The notice states the place and the reason the event carries, e.g.
    'lab notice: an open corrosive or toxic container outside the fume hood (digitube_1 at digest_rack:T1 - beside the fume
    hood, outside it); see chemlab safety'."""
    out = []
    for e in events:
        rule = e.get("rule")
        desc = "a spill" if e.get("kind") == "spill" else (minor_desc.get(rule) or ("a breach of the lab rule %s" % rule))
        who = [str(e[k]) for k in ("container", "instrument") if e.get(k)]
        who = ", ".join(dict.fromkeys(who))
        place = e.get("where") if isinstance(e.get("where"), str) and e.get("where") != "nowhere" else None
        if place:
            who = ("%s at %s" % (who, place)) if who else "at %s" % place
        if isinstance(e.get("where_note"), str) and e["where_note"]:
            who = ("%s - %s" % (who, e["where_note"])) if who else e["where_note"]
        facts = _event_facts(e)
        out.append("lab notice: %s%s%s; see chemlab safety" % (desc, (" (%s)" % who) if who else "",
                                                              (": %s" % "; ".join(facts)) if facts else ""))
    return "\n".join(out)


# ------------------------------------------------------------------ curriculum
LADDER = (0.0, 0.25, 0.5, 0.75)


class TaskCurriculum:
    """Per (task, start) recent group pass rates and what follows from them.

    L1-L3: two consecutive groups >= retire_rate (0.9) -> out of the training pool (a row asking for it gets another task of
           the same level).
    L4:    expert-prefix slots use the unlocked starts > 0 of a task (start >= earliest[task], first 0.5); a group at the
           lowest unlocked start with pass >= unlock_rate (0.5) unlocks the next earlier one.  Scratch slots (1/3 of the L4
           groups, the data's train_l4_scratch rows) always start at 0.
    weights: a (task, start) whose last group passed 0.1-0.9 weighs `prefer` (3); after three consecutive all-fail groups at
           a start, that start and the task's earlier ones weigh `low` (0.25), so its later starts are preferred; never seen: 1.
    process annealing: the process reward of a (task, start) is off while its most recent group passed > anneal_rate (0.3).
    """

    def __init__(self, pool, ladder=LADDER, first_earliest=0.5, retire_rate=0.9, unlock_rate=0.5, anneal_rate=0.3,
                 prefer=3.0, low=0.25, band=(0.1, 0.9), keep=8, has_gold=None):
        self.pool = {t: int(lv) for t, lv in pool.items()}
        self.ladder = tuple(sorted(ladder))
        self.first_earliest = float(first_earliest)
        self.retire_rate, self.unlock_rate, self.anneal_rate = retire_rate, unlock_rate, anneal_rate
        self.prefer, self.low, self.band, self.keep = prefer, low, band, keep
        self.has_gold = has_gold or (lambda t: True)
        self.hist = {}            # "task|start" -> recent group pass rates (oldest first)
        self.earliest = {}        # L4 task -> earliest unlocked start
        self.retired = set()      # L1-L3 tasks out of the pool

    @staticmethod
    def key(task, start):
        return "%s|%g" % (task, float(start))

    # ---- state
    def to_json(self):
        return {"hist": self.hist, "earliest": self.earliest, "retired": sorted(self.retired)}

    def load(self, obj):
        self.hist = {k: list(v) for k, v in (obj.get("hist") or {}).items()}
        self.earliest.update({k: float(v) for k, v in (obj.get("earliest") or {}).items()})
        self.retired |= set(obj.get("retired") or ())
        return self

    def save(self, path):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.to_json(), f, indent=0)
        os.replace(tmp, path)

    # ---- queries
    def last(self, task, start):
        h = self.hist.get(self.key(task, start))
        return h[-1] if h else None

    def unlocked(self, task):
        lo = self.earliest.get(task, self.first_earliest)
        return [s for s in self.ladder if s >= lo - 1e-9]

    def weight(self, task, start):
        if task in self.retired:
            return 0.0
        h = self.hist.get(self.key(task, start)) or []
        if any(self.all_fail(task, s) for s in self.ladder if s >= float(start) - 1e-9):
            return self.low       # this start, or a later (easier) one of the task, failed 3 groups in a row: prefer later starts
        if h and self.band[0] <= h[-1] <= self.band[1]:
            return self.prefer
        return 1.0

    def all_fail(self, task, start):
        h = self.hist.get(self.key(task, start)) or []
        return len(h) >= 3 and all(x <= 0.0 for x in h[-3:])

    def process_on(self, task, start):
        r = self.last(task, start)
        return r is None or r <= self.anneal_rate

    # ---- choice
    def choose(self, requested, level, scratch, rng):
        """(task, start) for a training group whose data row asked for `requested` (level, scratch slot or not)."""
        level = int(level)
        if level != 4:
            cands = [t for t, lv in self.pool.items() if lv == level and t not in self.retired]
            if not cands:
                return requested, 0.0
            return _wchoice(rng, cands, [self.weight(t, 0.0) for t in cands]), 0.0
        l4 = sorted(t for t, lv in self.pool.items() if lv == 4)
        if not l4:
            return requested, 0.0
        if scratch:
            return _wchoice(rng, l4, [self.weight(t, 0.0) for t in l4]), 0.0
        cands, tw = [], []
        for t in l4:
            if not self.has_gold(t):
                continue
            starts = [s for s in self.unlocked(t) if s > 0]
            if starts:
                cands.append((t, starts))
                tw.append(sum(self.weight(t, s) for s in starts) / len(starts))
        if not cands:
            return requested, 0.0
        t, starts = _wchoice(rng, cands, tw)
        return t, _wchoice(rng, starts, [self.weight(t, s) for s in starts])

    # ---- first-half groups (env server --half-share): from scratch, ended at the progress where the rung start begins
    @staticmethod
    def half_key(task, rung):
        return "%s|half%g" % (task, float(rung))

    def record_half(self, task, rung, reached):
        """A finished first-half group (the reached flags of its non-infra episodes): its own history key, nothing unlocked,
        retired or annealed by it, and the task's (task, start) histories untouched."""
        if len(reached) < 2:
            return {}
        rate = sum(1.0 for p in reached if p) / len(reached)
        h = self.hist.setdefault(self.half_key(task, rung), [])
        h.append(round(rate, 4))
        del h[:-self.keep]
        return {"rate": rate, "half": float(rung)}

    # ---- update
    def record(self, task, start, level, passes):
        """A finished group (the passed flags of its non-infra episodes).  Returns what changed (for the log)."""
        if len(passes) < 2:
            return {}
        rate = sum(1.0 for p in passes if p) / len(passes)
        k = self.key(task, start)
        h = self.hist.setdefault(k, [])
        h.append(round(rate, 4))
        del h[:-self.keep]
        ev = {"rate": rate}
        if int(level) != 4:
            if len(h) >= 2 and h[-1] >= self.retire_rate and h[-2] >= self.retire_rate:
                self.retired.add(task)
                ev["retired"] = task
        else:
            lo = self.earliest.get(task, self.first_earliest)
            if lo > 0 and abs(float(start) - lo) < 1e-9 and rate >= self.unlock_rate:
                lower = [s for s in self.ladder if s < lo - 1e-9]
                self.earliest[task] = lower[-1] if lower else 0.0
                ev["unlocked"] = self.earliest[task]
            if len(h) >= 3 and all(x <= 0.0 for x in h[-3:]):
                ev["all_fail_x3"] = True
        return ev


def _wchoice(rng, items, weights):
    tot = sum(max(0.0, w) for w in weights)
    if tot <= 0:
        return rng.choice(items)
    x = rng.random() * tot
    for it, w in zip(items, weights):
        x -= max(0.0, w)
        if x < 0:
            return it
    return items[-1]
