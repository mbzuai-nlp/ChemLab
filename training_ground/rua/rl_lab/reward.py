"""reward.py - from what the robot did to what each model call earned (CONTRACT.md section 2): the only place with weights.

    reward.py score   --run RUN --round K [--out RUN/round_000K] [--credit gae|gae2|gae3|returns] [--lam L] [--next-gamma G] [--lying-pick X] [--wrong-done X] [--blocked-grip X]
                                                                     RUN/drivers/*/{verbs,episodes}.jsonl + samples_r000K.jsonl
                                                                     -> samples.jsonl (section 6: adv, ret) + stats.json + turns.json
    reward.py rescore OLD_ROUND ...                                  rounds of the 12-21 pilot (only the judge's final progress)

The signal phi (0..1, 1 = the judge says done) of a verb is read after every turn (rua/skills/<class>/reward.py); this file adds it up:
  turn     r_t = w (phi_t - phi_t-1), minus what the turn cost: nothing ran; something was knocked over, dropped, spilled (EVENT); the verb was
           ended by done() though it is not done (WRONG_DONE, times what is missing); no hand was used in the whole verb (NO_TRY)
  verb     1 when the judge says done, else PARTIAL (phi_end - phi_start): walking up to a thing and leaving it is worth little
  call     the later turns of its verb and the verb's outcome (TURN_GAMMA per turn), and, when the model did the verb itself, a share of
           what the next hand verbs of the same command got (NEXT_GAMMA per verb): a grasp that makes the pour possible is a better one.
           What a turn COST counts for its own call only.  Passed back, every further turn is a risk: scored that way, the rounds 0-8 of
           the 12-21 pilot give an honest first try -0.15 .. 0.00 on average and an immediate done() 0, so giving up would have been
           the best answer; and in its round 12 84 % of the hand verbs ended without a try, most by looking until the turns were used up
  episode  S = sum(w R) / sum(w) over the task's fixed list of hand verbs: a verb that was skipped, refused, never reached, done by the
           helper, or already done when it began counts 0 and stays in the sum below; the task's own final score enters with the share
           of the verbs the model did itself (END_SHARE)
Walks (class base) are done by the driver: no weight, no rows, not in S (section 2a).
advantage = (return - baseline) / scale of the verb's class (halfway between the round's spread and the class's own, class_scales).  Baseline of a call: the mean return of the other tries of the same verb that
reached the same turn, drawn toward the class's mean at that turn when there are few of them.  That is `--credit returns`; `--credit gae` (what
loop.py asks for) compares with a value of the state instead and gives a call less and less of what follows it: advantage.py."""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rua.host2.labtask.hopeless import worth  # noqa: E402
from rua.rl_lab import bodybook as BB  # noqa: E402

WEIGHT = {"base": 0.0}               # per verb class; every hand verb 1.0
PARTIAL = 0.5
TURN_GAMMA, NEXT_GAMMA = 0.95, 0.5
CALL, USUAL = 0.5, 1.9                                             # --turn-clock actions: the model's answer in robot actions, and the actions of a usual turn (run3's first policy)
END_SHARE = 0.2                      # share of the task's own final score in the episode's return
NOTHING_RAN = 0.05                   # a turn whose reply had no code block, refused code, or code that stopped before its first control
CUT = 0.10                           # ... because the reply was cut by the token cap
EVENT = {"dropped": 0.15, "knocked_over": 0.15, "spilled": 0.15, "pushed_away": 0.05, "wrong_key": 0.05, "wrong_port": 0.05}      # what rua/skills/_reward.py events_of reports; no judge has a limit on force, so force has no price
EVENT_MAX = 0.30                     # all events of one verb together
IN_PHI = {"pick": ("dropped", "knocked_over"), "place": ("dropped", "knocked_over"), "uncap": ("dropped", "knocked_over"), "recap": ("dropped", "knocked_over"),
          "swirl": ("dropped", "knocked_over"), "pour": ("dropped", "knocked_over", "spilled"), "pipette": ("spilled",), "scrape": ("spilled",)}
WRONG_DONE = 0.15                    # done() called on a verb that is not done, times what is missing (1 - phi)
NO_TRY = 0.10                        # each call of a verb that ended, not done, without one hand control: looking first is free, only looking is not
ALMOST = 0.95                        # phi at the end of a verb the judge did not pass
MIN_SPREAD, ADV_MAX, PRIOR_N = 0.05, 3.0, 1.0
LYING_DEG = 45.0                      # as checks.TOPPLE_DEG: from here on a thing lies
STILL_MM, STILL_DEG, HAND_STILL_MM = 0.3, 0.4, 0.6      # (--own-write) a held thing stands still in the hand: twice what the 20 still ones moved that were lost on walks of run5 and run6 (0.14 mm, 0.22 deg); the one that slipped turned 1.2 deg
OUR_WRITES = ("is not in the hand any more", "came out of the hand when the robot was set down", "came out of the hand when the arms went to their waiting posture")      # a walk's three writes: arms, base, arms at the arrival
OPEN_UP_DEG = 135.0                   # a screw cap tilted this far from how it sits on its bottle lies with its open side up
CLASS_SHARE, CLASS_MIN_N = 0.5, 20   # advantage scale: 0 = the round's spread for all classes, 1 = each class its own (fewer rows than this: the round's)
HAND_CONTROLS = {"move", "move_both", "hand", "fingers", "press", "turn", "actuate", "circle"}      # a control that works with a hand = a try (circle: 12-24, HOST2_CIRCLE)


def weight(cls) -> float:
    return WEIGHT.get(cls, 1.0)


# ------------------------------------------------------------------------------------------------ one verb
def parse_reply(text) -> tuple:
    """(has a code block that can run, names of the functions its code calls)."""
    from rua.host2.sandbox import extract_code

    try:
        tree = ast.parse(extract_code(text or ""))
    except (ValueError, SyntaxError, MemoryError, RecursionError, OverflowError):          # as rua/host2/sandbox.py: one reply of 9000 minus signs stopped the round's scoring
        return False, set()
    return True, {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def price(e, row) -> float:
    """What a harmful event costs beside phi.  Harm to the verb's OWN thing that its phi already falls by (the bottle to be picked up lies: half;
    it is on the floor: nothing) is not charged a second time.  12-22: charged twice, run1's picks, uncaps and recaps that touched their thing
    came out at -0.08, -0.13, -0.13 on average and those that kept away from it at +0.02 .. +0.08: the reward taught not to touch it."""
    item, own = str(e.get("item")), row.get("item")
    mine = bool(e.get("own")) or own is not None and item in (str(own), f"{own}_cap")
    return 0.0 if mine and e.get("kind") in IN_PHI.get(row.get("verb_class"), ()) else EVENT.get(e.get("kind"), 0.0)


def verb_of(row) -> dict:
    """A driver's verbs.jsonl row -> what the sums need: phi per turn (phi[0] = the start), new events per turn, the outcome."""
    vd, sig = row.get("verdict") or {}, [s for s in row.get("reward") or [] if isinstance(s, dict) and s.get("phi") is not None and math.isfinite(float(s["phi"]))]      # (a NaN made +3 of every call of its class)
    ok = bool(vd.get("success"))
    asked = not (row.get("assisted") or row.get("by") == "auto")
    turns = int(row.get("turns") or 0)
    if sig:
        by = {int(s.get("turn") or 0): s for s in sig}
        turns = max(turns, max(by))
        phi, last, ev, known = [], None, [], set()
        for t in range(turns + 1):
            s = by.get(t)
            last = float(s["phi"]) if s else (last if last is not None else 0.0)
            phi.append(last)
            new = [e for e in (s or {}).get("events") or [] if (e.get("kind"), str(e.get("item"))) not in known]
            known |= {(e.get("kind"), str(e.get("item"))) for e in new}
            ev.append(new)
    else:                                                          # no signal: the judge's own final progress, at the last turn
        try:
            p = 1.0 if ok else min(ALMOST, max(0.0, float(vd.get("progress") or 0.0)))
        except (TypeError, ValueError):
            p = 0.0
        phi, ev = [0.0] * turns + [p] if turns else [0.0], [[] for _ in range(turns + 1)]
    given = bool(sig) and phi[0] >= 1.0                            # nothing was left to do when it began
    blind = [str(s["lost"]) for s in row.get("reward") or [] if isinstance(s, dict) and s.get("lost")]      # 12-22: the signal of a turn could not be read: its values are not known, no training row
    gone = bool(sig) and sig[0].get("stage") == "not_available"    # the scene lacks the thing: nobody's failure, no training row, 0 in S
    if turns:
        phi[-1] = 1.0 if ok else min(phi[-1], ALMOST)
    fee = [sum(price(e, row) for e in t) for t in ev]
    lost = min(EVENT_MAX, sum(fee[1:]))                            # (what is listed before the first turn is not the policy's)
    w = 0.0 if given else weight(row.get("verb_class"))
    out = 0.0 if given or not asked else (1.0 if ok else PARTIAL * max(0.0, phi[-1] - phi[0]))
    stop, of_done, counts = row.get("stop") if asked else None, 0.0, float(ok and asked)      # counts: what the try is in a count of done ones
    if stop and not stop.get("goes_on") and not ok and not given and turns:      # (labtask/hopeless.py): ended because it was as good as lost: neither a loss nor a success, its chance of being done is its end value
        p = float(stop.get("worth", stop.get("p")) or 0.0)
        counts, of_done, out = p, p * (2.0 - phi[-1]), worth(p, phi[0], phi[-1], PARTIAL)
    return {"ep": row.get("ep"), "k": row.get("k"), "n": row.get("n"), "key": row.get("key"), "command": row.get("command"), "item": row.get("item"),
            "cls": row.get("verb_class"), "asked": asked, "auto": row.get("by") == "auto", "ok": ok and asked, "judged_ok": ok, "given": given, "infra": bool(vd.get("infra")) or gone or bool(blind) or vd.get("code") == "DIVERGED", "gone": gone, "begins": sig[0].get("was") if gone else None, "blind": blind[:1],
            "code": vd.get("code"), "turns": turns, "phi": phi, "events": ev, "fee": fee, "w": w, "outcome": out, "R": out if ok else out - lost,
            "helped": bool(row.get("assist")), **({"frozen": row["frozen"]} if row.get("frozen") else {}), "start": row.get("start") or "far", "counts": counts, **({"stop": stop, "of_done": of_done} if stop else {}), **({"stop_at": row["stop_at"]} if row.get("stop_at") else {}), "signal": bool(sig), "lying": row.get("verb_class") == "pick" and ok and lies(row), "cap_up": row.get("verb_class") == "uncap" and ok and open_side_up(row), "lost": lost_for_good(row) if asked else None, "timing": row.get("timing") or [], "held": holds(row), "end": row.get("end") or vd.get("end"),
            "controls": [str(c).split(":")[0] for c in row.get("controls") or []], **({"still": rests(row)} if row.get("verb_class") == "pick" and ok else {}), **({"our_write": w_} if (w_ := at_our_write(row)) else {})}


def rests(row) -> bool | None:
    """(--own-write) Did a picked thing stand still in the hand while the hand itself stood still, over the last answer (as a rule the closing done())?  By the lab's own readings before and after it: the thing's height
    and tilt.  None: it cannot be read (one reading, no hand on it, the hand moved)."""
    now = [s["now"] for s in row.get("reward") or [] if isinstance(s, dict) and isinstance(s.get("now"), dict) and s["now"].get("name") == row.get("item") and row.get("item")]
    grip = [next((h["grip"] for h in n.get("hands") or [] if h.get("on") and h.get("grip")), None) for n in now[-2:]]
    if len(now) < 2 or None in grip or any(n.get(k) is None for n in now[-2:] for k in ("up_mm", "tilt")) or max(abs(a - b) for a, b in zip(*grip)) * 1000.0 > HAND_STILL_MM:
        return None
    a, b = now[-2:]
    return abs(b["up_mm"] - a["up_mm"]) <= STILL_MM and abs(b["tilt"] - a["tilt"]) <= STILL_DEG


def at_our_write(row) -> str | None:
    """(--own-write) The words of an automatic walk that lost what a hand held at one of the walk's own writes; None: no such loss, or the record does not say where."""
    v = row.get("verdict") or {}
    m = str(v.get("message") or "")
    return m if row.get("verb_class") == "base" and row.get("by") == "auto" and v.get("code") == "CARRY_LOST" and any(w in m for w in OUR_WRITES) else None


def our_losses(drivers) -> list:
    """(--own-write) The done picks of the model whose thing stood still in the hand and is gone at a write of the walk right after it.  The walk is set, not driven, and every write of a pose makes the
    physics engine forget the friction between finger and thing: the lab's fault, not the grip's.  What moved in the hand before, or cannot be read, stays the pick's own loss."""
    out = []
    for _name, vs, _es, _f in drivers:
        for ep in {v["ep"] for v in vs}:
            es = sorted((v for v in vs if v["ep"] == ep and v["k"] is not None), key=lambda v: v["k"])
            out += [a for a, b in zip(es, es[1:]) if a["cls"] == "pick" and a["asked"] and a["ok"] and not a["given"] and a.get("still") and str(a["item"]) in re.split(r"[ ,]+", b.get("our_write") or "")]
    return out


def holds(row) -> bool:
    """Is a place's thing still in the hand by the signal's last reading?"""
    t = [s["terms"] for s in row.get("reward") or [] if isinstance(s, dict) and s.get("terms")]
    return row.get("verb_class") == "place" and bool(t and t[-1].get("in_hand"))


def lies(row) -> bool:
    """Does a picked thing end up lying in the hand: LYING_DEG more tilted than when the verb began (the signal's own reading)?"""
    t = [s["terms"]["tilt_deg"] for s in row.get("reward") or [] if isinstance(s, dict) and (s.get("terms") or {}).get("tilt_deg") is not None]
    return len(t) > 1 and t[-1] - t[0] > LYING_DEG


def open_side_up(row) -> bool:
    """Does the cap an uncap took off lie with its open side up at the end (the state's own last reading)?  One that lies on its side does not count: it stands again when the next step begins."""
    now = next((s["now"] for s in reversed(row.get("reward") or []) if isinstance(s, dict) and isinstance(s.get("now"), dict)), {})
    return now.get("kind") == "uncap" and now.get("on") is False and not now.get("hand") and float(now.get("tilt") or 0.0) >= OPEN_UP_DEG


def lost_for_good(row) -> tuple | None:
    """(the answer, what) of a try that is not done and ends where its task cannot go on in this lab, by the simulator's own readings; else None.  "spilled": more than a drop ran out (it stays out, whatever is set
    up again); "floor": the step's thing or its cap lies there; "open": the vessel of an uncap or recap lies with its cap off ("lying" is the signal's word when it knows that nothing ran out: no loss).  The answer
    is the one from which on it stayed so.  What was so before the first answer is not the policy's.  NOT lost: a closed thing that lies on the bench, a neighbour that fell, a tool let go, a cap on the bench."""
    sig = [s for s in row.get("reward") or [] if isinstance(s, dict) and s.get("phi") is not None]
    if len(sig) < 2 or (row.get("verdict") or {}).get("success"):
        return None
    own = lambda s: {(e.get("kind"), str(e.get("item"))) for e in s.get("events") or [] if e.get("own")}
    had = own(sig[0])

    def state(s):
        now = s["now"] if isinstance(s.get("now"), dict) else {}
        of = now["of"] if isinstance(now.get("of"), dict) else {}
        new, where = {k for k, _ in own(s) - had}, {now.get("how"), of.get("how")}
        return {"spilled": "spilled" in new or s.get("stage") == "spills" or bool(now.get("spill")),
                "floor": "floor" in where or (where == {None} and "dropped" in new and s.get("stage") in ("let_go", "fallen", "lost")),      # (a pour's reading has no "how")
                "open": row.get("verb_class") in ("uncap", "recap") and now.get("on") is False and of.get("how") == "lying" and s.get("stage") != "lying"}
    at, found = [state(s) for s in sig], []
    for what in at[-1]:
        t = len(at)
        while t and at[t - 1][what]:
            t -= 1
        if what == "spilled":                                      # what ran out stays out: the first time it is read
            t = next((i for i, a in enumerate(at) if a[what]), len(at)) if at[-1][what] else len(at)
        if 0 < t < len(at):
            found.append((int(sig[t].get("turn") or t), what))
    return min(found) if found else None


def lost_prices(drivers, most) -> tuple:
    """(--lost-pay) ({id(verb): (index of the answer, what is taken from it)}, {class and kind: [how many, all that is taken]}): what a try that ends lost for good adds up to (its way there and its end) above `most`.
    So a loss is counted once however much the signal itself fell with it.  And a done pick of the model's whose thing is not in the hand any more on the walk right after it: by the answer that made the pick."""
    out, n = {}, defaultdict(lambda: [0, 0.0])
    for _name, vs, _es, _f in drivers:
        nxt = {}
        for ep in {v["ep"] for v in vs}:
            es = sorted((v for v in vs if v["ep"] == ep and v["k"] is not None), key=lambda v: v["k"])
            nxt.update({id(a): b for a, b in zip(es, es[1:])})
        for v in vs:
            if not v["asked"] or v["w"] <= 0.0 or v["infra"] or v["given"] or not v["turns"] or v.get("frozen"):
                continue
            b = nxt.get(id(v))
            if v["lost"] is not None:
                t, what = min(v["turns"], v["lost"][0]) - 1, v["lost"][1]
            elif v["ok"] and v["cls"] == "pick" and b is not None and b["cls"] == "base" and b["code"] == "CARRY_LOST":
                t, what = max((t for t in range(v["turns"]) if v["phi"][t] < 1.0), default=v["turns"] - 1), "on the walk"
            else:
                continue
            less = max(0.0, v["w"] * (v["phi"][-1] - v["phi"][0] + v["outcome"] - float(most)))
            out[id(v)] = (t, less)
            n[f"{v['cls']}, {what}"][0] += 1
            n[f"{v['cls']}, {what}"][1] += less
    return out, {k: [a, round(b, 3)] for k, (a, b) in sorted(n.items())}


def tried(v, calls=None):
    """Was a hand used at all in this verb (what ran; else what the replies asked for)?  None: not known."""
    ran = v.get("controls") or [(a.get("action") or {}).get("control") for a in v.get("actions") or []]
    if ran:
        return bool(HAND_CONTROLS & set(ran))
    asked = [c["try"] for c in (calls or {}).values() if "try" in c]
    return any(asked) if asked else None


def turn_costs(v, calls) -> list:
    """Cost of every turn 1..T (index 0 = turn 1): a turn that ran nothing, the events it brought (all of a verb at most EVENT_MAX), and the
    done() that ended a verb that is not done."""
    cost, left = [], EVENT_MAX
    for t in range(1, v["turns"] + 1):
        c, tm = calls.get(t) or {}, (v["timing"][t - 1] if t - 1 < len(v["timing"]) else {})
        idle = tm.get("rejected") or (tm.get("error") and not tm.get("n_prims")) or ("code" in c and not c["code"])
        x = (CUT if c.get("cut") else NOTHING_RAN) if idle else 0.0
        e = min(left, v["fee"][t]) if t < len(v["fee"]) else 0.0
        left -= e
        cost.append(x + e)
    if cost and v["end"] and not v["ok"]:                          # (a verb still open has no end: env.py asks turn by turn)
        if v["end"] == "done":
            cost[-1] += WRONG_DONE * (1.0 - v["phi"][-1])
        if tried(v, calls) is False:
            cost = [c + NO_TRY for c in cost]
    return cost


def units(v) -> list:
    """The time of every turn in units of a usual one (--turn-clock actions): (CALL + its robot actions) / (CALL + USUAL).  With a discount by the turn, six actions in one block
    cost as little as one: run3's blocks grew from 1.9 to 3.1 actions in three updates, its calls from 12 to 26 s, and no more verbs were done.  Actions and not seconds: a simulated
    second takes 1.8 to 2.6 s with the machine's load, an action 2.0 to 2.8 simulated seconds in all rounds of run2 and run3; the model's answer (3.4 s) is about half an action."""
    n = [float((v["timing"][t] if t < len(v["timing"]) else {}).get("n_prims") or 0) for t in range(v["turns"])]
    if n and v["end"] == "done" and n[-1]:                         # (done() is counted as an action and takes no time)
        n[-1] -= 1.0
    return [(CALL + x) / (CALL + USUAL) for x in n]


def call_returns(v, calls, after=0.0) -> list:
    """Return of the call of each turn 1..T of verb v; after = what the next hand verbs of its command are worth to it."""
    T, cost = v["turns"], turn_costs(v, calls)
    g, res = v["w"] * v["outcome"] + after, [0.0] * T
    for t in range(T, 0, -1):
        g = v["w"] * (v["phi"][t] - v["phi"][t - 1]) + (g if t == T else TURN_GAMMA * g)
        if v.get("units"):
            g *= TURN_GAMMA ** (v["units"][t - 1] - 1.0)
        res[t - 1] = g - cost[t - 1]
    return res


def next_share(verbs, gamma=None) -> dict:
    """{id(verb): what the following hand verbs of the same command give it}: only to a verb the model did itself, and only as far as the
    model did every verb between them (after a failed one the helper sets the scene - an item of a failed pick into the hand - so what
    follows is not its doing); walks are stepped over.  gamma: NEXT_GAMMA, or what --next-gamma says (12-23: 0 in 79 .. 89 % of the done tries of run2 and
    run3, because no other verb of the model's follows in the command and the round; the rest is the next verb's luck: 8 % of all squared advantage, first turns 7 %)."""
    gamma, share, groups = NEXT_GAMMA if gamma is None else float(gamma), {}, defaultdict(list)
    for v in verbs:
        if weight(v["cls"]) > 0.0 and not v["infra"]:
            groups[(v["ep"], v["command"])].append(v)
    for vs in groups.values():
        g = 0.0
        for v in reversed(vs):
            share[id(v)] = gamma * g if v["ok"] else 0.0
            g = v["w"] * v["R"] + (gamma * g if v["ok"] else 0.0)
    return share


# ------------------------------------------------------------------------------------------------ an episode
def seats(hand, lst) -> dict:
    """{(key, k) of a driven verb: its place k in the fixed list}.  By the verb's key ("command|instruction"), not by its number alone: where a refused command
    is never expanded (the strict exam) the driver's numbers fall behind the list's, and a hand verb stood on the number of a walk or of another verb (12-22,
    found by an earlier check: 1-2 of 10 successes were lost, more of them after the training than before).  The same key at several places: its own number if the list
    has it there, else the next free one; none free = the task was begun again after a simulator failure (the numbers go on): the same places once more, the
    later try counts.  The same instruction under another command (a refused command left it to the next one): a place of it nobody has.  A list without
    keys: by number.  Not in the list: no place."""
    at, same, seat = {f.get("k"): f for f in lst}, defaultdict(list), {}
    for f in lst:
        same[f.get("key")].append(f.get("k"))
    for v in hand:
        f = at.get(v["k"])
        if f is not None and (f.get("key") is None or v["key"] is None or f["key"] == v["key"]):
            seat[(v["key"], v["k"])] = v["k"]
    used, again = set(seat.values()), defaultdict(int)
    for v in hand:
        places = same[v["key"]] if v["key"] is not None and (v["key"], v["k"]) not in seat else []
        if places:
            free = [k for k in places if k not in used]
            seat[(v["key"], v["k"])] = free[0] if free else places[again[v["key"]] % len(places)]
            again[v["key"]] += not free
            used.add(seat[(v["key"], v["k"])])
    says = lambda key: str(key).split("|", 1)[-1]
    for v in hand:
        if (v["key"], v["k"]) not in seat and v["key"] is not None:
            free = [f.get("k") for f in lst if f.get("key") is not None and says(f["key"]) == says(v["key"]) and f.get("k") not in used]
            if free:
                seat[(v["key"], v["k"])] = free[0]
                used.add(free[0])
    return seat


def episode_return(verbs, fixed=None, score=None) -> dict:
    """S over the fixed list of hand verbs ([{k, verb_class}] of the task, or the verbs passed when not given), and the episode's return with
    the task's own final score (0..1) by the share of the verbs the model did itself.  verbs: rows of verb_of."""
    hand = [v for v in verbs if weight(v["cls"]) > 0.0 and (not v["infra"] or (v.get("blind") and v["ok"]))]      # (a lost reading of phi makes no training row; the judge's OK stands all the same)
    lst = [f for f in fixed if weight(f.get("verb_class")) > 0.0] if fixed is not None else None
    den = sum(weight(f["verb_class"]) for f in lst) if lst is not None else sum(weight(v["cls"]) for v in hand)
    best, ks = {}, bool(lst) and all(f.get("k") is not None for f in lst)
    seat = seats(hand, lst) if ks else {}
    for v in hand:                                                 # a verb done twice (after a simulator failure) counts once: with a list, whatever
        if ks and v["k"] is not None:                              # the episode is called (an opened-anew room has a new name); what is not in it not at all
            if (v["key"], v["k"]) in seat:
                best[seat[(v["key"], v["k"])]] = v
        else:
            best[(v["ep"], v["k"] if v["k"] is not None else v["key"])] = v
    num, own = sum(v["w"] * v["R"] for v in best.values()), sum(v["w"] for v in best.values() if v["ok"] and not v["given"])
    S, share = (num / den, own / den) if den else (0.0, 0.0)
    r = {"S": round(S, 5), "own_share": round(share, 5), "verbs": len(lst) if lst is not None else len(hand)}
    if score is not None:
        r.update(score=score, ret=round((1.0 - END_SHARE) * S + END_SHARE * share * float(score), 5))
    return r


# ------------------------------------------------------------------------------------------------ a round
def read_jsonl(p):
    if isinstance(p, (list, tuple)):
        for x in p:
            yield from read_jsonl(x)
        return
    p = Path(p)
    if p.is_file():
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError:                             # a line being written while the round is read
                        continue


def new_round(run, k):
    """[(driver name, verbs of round k, episodes that ended in it, file of its calls)] of a gated run (section 5)."""
    res, f = [], Path(run) / "fleet.json"
    plan = json.loads(f.read_text()) if f.is_file() else {}
    of = {f"slot{s}": ((v or {}).get("driver") or {}).get("task") for s, v in (plan.get("slots") or {}).items() if isinstance(v, dict)}      # a run on several tasks
    for d in sorted((Path(run) / "drivers").glob("*")):
        if not d.is_dir():
            continue
        task = of.get(d.name) or (plan.get("driver") or {}).get("task")
        rows = [r for r in read_jsonl(d / "verbs.jsonl") if r.get("verb_class") and r.get("round") is not None and int(r["round"]) <= int(k)]      # (the file also has a row per ended episode)
        vs = [dict(verb_of(r), task=BB.book(task, r.get("body"))) for r in rows if r.get("round") == k]      # (another robot than the run's own is booked by itself: bodybook.py)
        es = [e for e in read_jsonl(d / "episodes.jsonl") if e.get("round") == k]
        for e in es:                                               # an episode lasts many rounds: its score is owed to all of its verbs, not to the last round's
            if e.get("score"):
                e["own_share"] = episode_return([verb_of(r) for r in rows if r.get("ep") == e.get("ep")])["own_share"]
        began = {int(r["began"]) for r in rows if r.get("round") == k and r.get("began") is not None}      # gate.json "pool": a verb counts in the round it ended in, its calls are in the file of the one it began in
        files = [d / f"samples_r{i:04d}.jsonl" for i in sorted(began | {int(k)})]
        res.append((d.name, vs, es, files[0] if len(files) == 1 else files))
    return res


def old_round(rnd):
    """The same from a round folder of the 12-21 pilot (ep_*/labtask.json): no signal, walks were the model's."""
    res = []
    for d in sorted(Path(rnd).glob("ep_*")):
        f = d / "labtask.json"
        rec = json.loads(f.read_text()) if f.is_file() else {}
        if rec.get("end") is None:
            continue
        vs = []
        for i, v in enumerate(rec.get("verbs") or []):
            step = str((v.get("verdict") or {}).get("ep_step") or "")
            s = d / "sessions" / (step.replace("/", "__") + ".json")
            ses = json.loads(s.read_text()) if step and s.is_file() else {}
            vs.append(verb_of(dict(v, ep=d.name, n=i, k=v.get("k") if v.get("k") is not None else i, key=f"{v.get('step')}|{v.get('instruction')}", command=v.get("step"),
                                   turns=ses.get("turns"), timing=ses.get("timing"), end=ses.get("end"))) | {"step_task": step, "actions": ses.get("actions") or []})
        res.append((d.name, vs, [{"ep": d.name, "score": (rec.get("score") or {}).get("score")}], d / "samples.jsonl"))
    return res


def first_text(row) -> str:
    """The text of the first message to the model of a call."""
    c = next((m.get("content") for m in row.get("messages") or [] if m.get("role") == "user"), "") or ""
    return c if isinstance(c, str) else "\n".join(x.get("text") or "" for x in c if isinstance(x, dict))


def call_facts(row) -> dict:
    code, names = parse_reply(row.get("reply"))
    m = row.get("meta") or {}
    cut = bool(m.get("cut", m.get("finish") == "length"))
    return {"code": code, "cut": cut, "try": bool(names & HAND_CONTROLS), "tokens": m.get("tokens_out"), "chars": len(row.get("reply") or "")}


BLOCKED = re.compile(r"(?:Its base centre at exactly that point, upright in the \w+ hand as it is held now: |Held as now the (?:left|right) hand does not get there: )[^\n]*")
FITS = re.compile(r"when that hand's xyz is \[|takes the (?:left|right) hand to xyz \[")


def grip_blocked(text):
    """What a place's start facts (rua/skills/_facts.py hand_at; in RUA_FIRST_TEXT's words: rua/host2/first_text.py _place) say of the hand that holds the thing: True = it does not stand clear with the thing at its place, turned as held or at any other
    turn, and no clear pose over the place is named either; False = a pose is named; None = neither sentence is there."""
    m = BLOCKED.search(text or "")
    if m:
        return "above that point the hand stands clear" not in m[0]
    return False if FITS.search(text or "") else None


def blocked_grips(verbs, starts, fitted=None) -> tuple:
    """(--blocked-grip): the picks the model did itself whose thing is set down next (nothing was done with it in between) from a grip that does not fit there: ([those verbs],
    counts).  starts: {episode: [(k, item, grip_blocked of the first message of that place, that place's name)]}.  fitted: the places where some grip was read to fit, in this
    round or an earlier one; a place where none ever did says nothing about the grip (the robot's stand, the room: 30 of 79 in run3 and run4), so its pick is left as it is.  The grip decides the next place and earned nothing for it: run2 (rounds 30 on) and run3,
    places from such grips 3 of 66 done, the same places from other own grips .47 to .82 more; both picks were paid alike."""
    found, n, by = [], Counter(), defaultdict(list)
    for v in verbs:
        by[(v["ep"], v["item"])].append(v)
    for v in verbs:
        if v["cls"] != "pick" or not v["asked"] or not v["ok"] or v["given"] or v["infra"] or v["item"] is None or v["k"] is None:
            continue
        n["picks"] += 1
        nxt = min(((k, b, at) for k, item, b, at in starts.get(v["ep"], ()) if item == v["item"] and k > v["k"]), default=None, key=lambda x: x[0])
        if nxt is None or any(u["k"] is not None and v["k"] < u["k"] < nxt[0] for u in by[(v["ep"], v["item"])]):
            continue
        n["then placed"] += 1
        none_yet = bool(nxt[1]) and fitted is not None and nxt[2] not in fitted
        n["unread" if nxt[1] is None else "blocked, as every grip there so far" if none_yet else "blocked" if nxt[1] else "fits"] += 1
        if nxt[1] and not none_yet:
            found.append(v)
    return found, dict(n)


def thing_shares(verbs, gamma, history=(), misfits=None) -> tuple:
    """(--next-thing): what a done pick or uncap of the model's gets of the NEXT step on the same thing, when the model did that one too: ({id(verb): gamma x (done or not, less how often
    that very step is done)}, counts).  Two pairs only, where run4 shows that the first step decides the second: a pick -> the place of the thing (nothing by the helper in between, walks and key presses aside: it is still in
    that hand), an uncap -> the recap (from far: the cap lies as the model left it).  The mean is that step's own (task and words), over this round's other tries and the earlier rounds', so a step that is
    seldom done charges nobody; a few tries lean on the class (4 of its mean).  A next step that has not ended yet, or was never asked: nothing.  S and the counts of done do not change.
    misfits: {(driver, ep, k)} of the places whose own first text said that the hold does not fit there, at a place where another hold was read to fit.  A place outside them says nothing of its pick, done or lost: what became of it was
    not the hold's doing as far as is known (run5: 37 of 58 lost ones), and paying its luck alone would be lopsided.  None: every place counts."""
    name = lambda v: f"{v.get('task')}|{v['key']}"
    known, cls, by, n, out = defaultdict(list), defaultdict(list), defaultdict(list), Counter(), {}
    judged = lambda v: v["asked"] and v["w"] > 0.0 and not v["infra"] and not v["given"] and v["turns"] and v["end"] and not v.get("frozen") and v["start"] == "far"
    for x in [x for _, h in history for x in h] + [dict(cls=v["cls"], verb=name(v), done=v["ok"]) for v in verbs if judged(v)]:      # (a try that began near or held has "|start" behind its words: another name)
        if x["cls"] in ("place", "recap"):
            known[x["verb"]].append(float(x["done"]))
            cls[x["cls"]].append(float(x["done"]))
    for v in verbs:
        if v["cls"] != "base" and v["k"] is not None:
            by[(v.get("driver"), v["ep"])].append(v)
    for vs in by.values():
        vs.sort(key=lambda v: v["k"])
        for i, v in enumerate(vs):
            if v["cls"] not in ("pick", "uncap") or not v["ok"] or not judged(dict(v, start="far")) or v["item"] is None:
                continue
            n[v["cls"]] += 1
            if v["cls"] == "pick":
                b = next((u for u in vs[i + 1:] if u["cls"] != "press"), None)      # (the balance's keys, pressed in between, leave the hold as it was)
                b = b if b is not None and b["cls"] == "place" and b["item"] == v["item"] else None
            else:
                b = next((u for u in vs[i + 1:] if u["item"] == v["item"] and u["cls"] in ("recap", "uncap")), None)
                b = b if b is not None and b["cls"] == "recap" else None
            if b is None or not judged(b):
                continue
            if misfits is not None and b["cls"] == "place" and (v.get("driver"), v["ep"], b["k"]) not in misfits:
                n["pick, no word against its hold"] += 1
                continue
            m, xs = sum(cls[b["cls"]]) / len(cls[b["cls"]]), known[name(b)]
            mean = (sum(xs) - float(b["ok"]) + 4.0 * m) / (len(xs) + 3.0)
            out[id(v)] = float(gamma) * v["w"] * (float(b["ok"]) - mean)
            n[f"{v['cls']}, next done" if b["ok"] else f"{v['cls']}, next lost"] += 1
    return out, dict(n)


def turn_record(v, calls, after=0.0, thing=0.0, lost=None) -> dict:
    """A verb as advantage.py wants it: what every turn earned by itself (the verb's outcome and what it is worth to the next ones in its last), and cost."""
    r = [v["w"] * (v["phi"][t] - v["phi"][t - 1]) for t in range(1, v["turns"] + 1)]
    r[-1] += v["w"] * v["outcome"] + after
    if thing:                                                      # to the answer that made the step done, not to the done() that followed it
        r[max((t for t in range(len(r)) if v["phi"][t] < 1.0), default=len(r) - 1)] += thing
    if lost:                                                       # (--lost-pay) from the answer that lost it
        r[lost[0]] -= lost[1]
    return {"id": id(v), "cls": v["cls"], "verb": f"{v.get('task')}|{v['key']}" + ("" if v["start"] == "far" else f"|{v['start']}"), "phi": v["phi"], "r": r, "cost": turn_costs(v, calls), "done": v["ok"], **({"units": v["units"]} if v.get("units") else {}), **{x: v[x] for x in ("stop", "stop_at") if v.get(x)}}


def score(drivers, out=None, write=True, extra=None, credit="returns", lam=None, history=(), next_gamma=None, lying_pick=None, wrong_done=None, turn_clock=None, blocked_grip=None, held_end=None, next_thing=None, cap_up=None, lost_pay=None, way_pay=None, own_write=None, fitted=()) -> dict:
    """drivers = new_round(...) or old_round(...) -> stats; writes OUT/samples.jsonl and OUT/stats.json.  credit, lam, history: advantage.py; next_gamma: next_share.
    lying_pick (None = 1, as before): what the end of a done pick pays whose thing lies in the hand.  In run2 and run3 it was thrown over first and taken as it lay in 9 of 10
    of them (12 .. 20 % of all done picks) and cost nothing; the model's next place with it then earned 0.41 less (126 against 626 upright ones: done 43 % and 65 %).
    wrong_done (None = 1, as before): what is left of PARTIAL's share for a try the model ended itself with a done() while the last reading said not done (one that was
    done and slipped at the done() keeps it).  A cap off and still in the hand: done() paid .4 there; of 43 such ends in run3 about 33 said the step was finished, and tries that went on from the same place were done in 52 of 100.  S and the counts do not change.
    held_end (None = 1, as before): what is left of PARTIAL's share for a place that ran out of turns, not done, with its thing still in the hand.  In run2 a place whose carry
    was refused or over 50 mm short and that held on to the end got .23 more than one that let go and missed (same step, today's pay), and such ends rose from 0 to 54 % of these places.
    next_thing (None or 0 = nothing): thing_shares.
    cap_up (None = 1, as before): what a done uncap pays whose cap lies open side up; what is missing is laid on the answer that let the cap go, not on the done() after it.  In run4 150 of
    1,012 done uncaps ended so and were paid in full; a recap that began with such a cap was done in 2 of 65 (cap standing: 93 of 217) and earned .29 +- .06 less at the same step.  The policy
    lets the cap fall from higher and higher (over 6 cm: 30 % of the uncaps of rounds 0 to 9, 69 % of 50 to 59), and the higher, the more often it lands so.  Not together with next_thing: the same loss twice.
    lost_pay (None = off, as before): the most a try may add up to that ends where its task cannot go on (lost_for_good, lost_prices); 0 = nothing, as a thing on the floor
    already gets in a pick and a place.  What is over it is taken from the answer that lost it.  run4 rounds 41 to 61 and run5 rounds 1 to 12: 383 of 1,908 failed tries, paid .15 of 2 on average, but a cap on the
    floor .54, an open vessel lying .18 to .44, spilled in a pick .23; and 48 of 1,776 done picks whose thing fell on the walk after them, paid 2 of 2.
    way_pay (None = off, as before): a waypay.Ways of the rounds before: what the way of the hand an answer takes earned in this thing beyond the whole kind is added to its credit.
    Values, returns and turns.json are not touched; the row's meta says how much ("way_pay"), OUT/ways.jsonl keeps the ways and the credits without it."""
    ours = our_losses(drivers) if own_write else []                # own_write (None or 0 = off, as before): such a pick is nobody's try: no row, no price, not counted as done or lost (our_losses)
    for v in ours:
        v["infra"] = v["ours"] = True
    calls, where = {}, {}                                          # (driver, verb id) -> {turn: facts of the call}
    verbs = []
    for name, vs, _es, f in drivers:
        at = {}
        for v in vs:
            v["driver"] = name
            verbs.append(v)
            calls[id(v)] = {}
            at[(v["ep"], v["k"])] = at[(v["ep"], v["key"])] = v
            if v.get("step_task"):
                at[v["step_task"]] = v
        where[name] = at

    def verb_for(name, m):
        at = where[name]
        return at.get((m.get("ep"), m.get("k"))) if m.get("k") is not None else (at.get((m.get("ep"), m.get("key"))) or at.get(m.get("step_task")))

    starts, grips = defaultdict(lambda: defaultdict(list)), Counter()      # driver -> episode -> [(k, item, does the grip fit there)] of the places the model was asked (--blocked-grip)
    fitted = set(fitted)                                           # the places (lab and step) where some grip was read to fit: this round's and those given
    left, said = Counter(), defaultdict(dict)                      # said (gae3): verb -> {turn: the words of its texts}
    from rua.rl_lab import textvalue as TV
    for name, _vs, _es, f in drivers:
        for r in read_jsonl(f):
            v, m = verb_for(name, r.get("meta") or {}), r.get("meta") or {}
            if (blocked_grip is not None or next_thing) and m.get("verb_class") == "place" and int(m.get("turn") or 1) == 1 and m.get("k") is not None:      # (also of a place that has not ended yet)
                gone = v is not None and v["start"] == "aside"      # the thing was set down for the model because the hand fits nowhere there (labtask/asidestart.py): the sentence is gone from the text
                at, no = f"{str(m.get('step_task')).split('/')[0]}|{m.get('key')}", gone or grip_blocked(first_text(r))
                starts[name][m.get("ep")].append((m["k"], m.get("item"), no, at))
                if no is False:
                    fitted.add(at)
            if v is not None:
                m = r["meta"]
                t = int(m.get("turn") or 1)
                calls[id(v)][t] = call_facts(r)
                if credit == "gae3":
                    said[id(v)][t] = TV.words(r.get("messages") or [], t, m.get("item"), m.get("target"), facts=not said[id(v)])
    if turn_clock == "actions":                                   # (None = every turn counts the same, as before)
        for v in verbs:
            v["units"] = units(v) if v["turns"] else None
    if lying_pick is not None:
        for v in verbs:
            if v["lying"]:
                v["outcome"] *= float(lying_pick)
    if blocked_grip is not None:                                  # (0: counted and logged, paid as before) never below what a try gets that stopped just short of done
        for name, vs, _es, _f in drivers:
            found, n = blocked_grips(vs, starts[name], fitted)
            grips.update(n)
            for v in found:
                v["outcome"] = min(v["outcome"], max(PARTIAL, v["outcome"] - float(blocked_grip)))
    if wrong_done is not None:
        for v in verbs:
            if v["end"] == "done" and not v["ok"] and v["turns"] and v["phi"][-2] < 1.0:
                v["outcome"] *= float(wrong_done)
    if held_end is not None:
        for v in verbs:
            if v["held"] and not v["ok"] and v["end"] != "done":
                v["outcome"] = v.get("of_done", 0.0) + (v["outcome"] - v.get("of_done", 0.0)) * float(held_end)      # (of a try that was ended early: only what a failed one gets is less)
    share, ends = next_share(verbs, next_gamma), {}
    misfits = {(name, ep, k) for name, eps in starts.items() for ep, ps in eps.items() for k, _item, no, at in ps if no and at in fitted}
    thing, things = thing_shares(verbs, next_thing, history, misfits) if next_thing else ({}, {})
    for v in verbs if cap_up is not None else ():
        if v["cap_up"]:
            thing[id(v)] = thing.get(id(v), 0.0) - v["w"] * (1.0 - float(cap_up))
    gone, lost_n = lost_prices(drivers, lost_pay) if lost_pay is not None else ({}, {})
    for i in gone:                                                 # (a pick lost on the walk has no share in a place that began with the thing put back into the hand)
        thing.pop(i, None)
    for _name, vs, es, _f in drivers:
        for e in es:                                               # the task's own score, by the share of its verbs the model did itself
            own = [v for v in vs if v["ep"] == e.get("ep")]
            if e.get("score") and own:
                ends[(e["ep"])] = END_SHARE * float(e["score"]) * (e["own_share"] if e.get("own_share") is not None else episode_return(own)["own_share"])
    G, after = {}, {}
    for v in verbs:
        if v["asked"] and v["w"] > 0.0 and not v["infra"] and v["turns"] and not v.get("frozen"):      # 12-23: a try of the frozen policy (gate.py) is for the comparison: no row, no value
            after[id(v)] = share.get(id(v), 0.0) + (ends.get(v["ep"], 0.0) if v["ok"] else 0.0)
            G[id(v)] = call_returns(v, calls[id(v)], after[id(v)] + thing.get(id(v), 0.0))
            if id(v) in gone:
                at, less = gone[id(v)]
                G[id(v)] = [g - less * TURN_GAMMA ** (at - t) if t <= at else g for t, g in enumerate(G[id(v)])]
    turns = [turn_record(v, calls[id(v)], after[id(v)], thing.get(id(v), 0.0), gone.get(id(v))) for v in verbs if id(v) in G]
    if credit in ("gae", "gae2", "gae3"):
        from rua.rl_lab import advantage as AD
        for rec in turns if credit == "gae3" else ():
            rec["words"] = [said[rec["id"]].get(t) for t in range(1, len(rec["r"]) + 1)]
        above, base = AD.estimate(turns, history, **({} if lam is None else {"lam": float(lam)}), gae2=credit in ("gae2", "gae3"), words=credit == "gae3")
    else:
        base = baselines(verbs, G)
        above = {(id(v), t): g - base[(id(v), t)] for v in verbs if id(v) in G for t, g in enumerate(G[id(v)], 1)}
    sd, scale = class_scales({v["cls"]: [] for v in verbs if id(v) in G}, [(v["cls"], above[(id(v), t)]) for v in verbs if id(v) in G for t in range(1, v["turns"] + 1)])
    n, more = 0, {}
    if way_pay is not None:
        from rua.rl_lab import waypay as WP
        ways = []
        for name, _vs, _es, f in drivers:
            for r in read_jsonl(f):
                v, t = verb_for(name, r.get("meta") or {}), int((r.get("meta") or {}).get("turn") or 1)
                if v is not None and id(v) in G and t <= v["turns"] and (r.get("reply") or "").strip():
                    ways.append(((id(v), t), WP.line_of(r, max(-ADV_MAX, min(ADV_MAX, above[(id(v), t)] / scale[v["cls"]])))))
        more = {i: x for (i, _), x in zip(ways, way_pay.extras([w for _, w in ways])) if x}
        if out is not None and write:
            Path(out).mkdir(parents=True, exist_ok=True)
            WP.keep(out, [w for _, w in ways if w])
    if out is not None and write:
        Path(out).mkdir(parents=True, exist_ok=True)
        tmp = Path(out) / ".samples.jsonl.part"
        with open(tmp, "w", encoding="utf-8") as w:
            for name, _vs, _es, f in drivers:
                for r in read_jsonl(f):
                    m = r.get("meta") or {}
                    v = verb_for(name, m)
                    t = int(m.get("turn") or 1)
                    if v is None and isinstance(f, (list, tuple)) and m.get("round") is not None and f"samples_r{int(m['round']):04d}.jsonl" != Path(f[-1]).name:
                        continue                                    # a pool: this file is read again for the verbs that began in it and ended now; its other calls belong to that round
                    if v is None or id(v) not in G or t > v["turns"]:
                        left["walk" if v is not None and v["w"] == 0.0 and not v["given"] else "already done at the start" if v is not None and v["given"]
                             else "frozen policy" if v is not None and v.get("frozen") else "lost at our own write" if v is not None and v.get("ours") else "verb not judged"] += 1
                        continue
                    if not (r.get("reply") or "").strip():
                        left["empty reply"] += 1
                        continue
                    g = G[id(v)][t - 1]
                    r["adv"], r["ret"] = round(max(-ADV_MAX, min(ADV_MAX, above[(id(v), t)] / scale[v["cls"]])), 5), round(g, 5)
                    if (id(v), t) in more:
                        r["adv"] = round(max(-ADV_MAX, min(ADV_MAX, r["adv"] + more[(id(v), t)])), 5)
                    m.update(driver=name, key=v["key"], phi_before=round(v["phi"][t - 1], 4), phi_after=round(v["phi"][t], 4), verb_ok=v["ok"], verb_code=v["code"],
                             verb_return=round(v["w"] * v["R"], 4), baseline=round(base[(id(v), t)], 4), **({"way_pay": more[(id(v), t)]} if (id(v), t) in more else {}))
                    r["meta"] = m
                    w.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n += 1
        tmp.replace(Path(out) / "samples.jsonl")
    st = stats([v for v in verbs if not v.get("frozen")], calls, G, share, drivers)
    st.update(samples=n, left_out=dict(left), adv_spread=round(sd, 4), adv_scale={c: round(x, 4) for c, x in sorted(scale.items())}, credit=credit, history=len(history), **({"way_pay": way_pay.stats(n)} if way_pay is not None else {}), **({"caps_open_side_up": [sum(v["cap_up"] for v in verbs if id(v) in G), sum(v["cls"] == "uncap" and v["ok"] for v in verbs if id(v) in G)]} if cap_up is not None else {}), **({"lost_for_good": lost_n} if lost_pay is not None else {}), **({"lost_at_our_write": sorted(f"{v['driver']} k {v['k']} {v['item']}" for v in ours)} if own_write else {}), **({"blocked_grips": dict(grips)} if blocked_grip is not None else {}), **({"grip_fits_at": sorted(fitted)} if blocked_grip is not None or next_thing else {}), **({"next_thing": things} if next_thing else {}),
              costly=round(sum(c > 0 for t in turns for c in t["cost"]) / max(1, sum(len(t["cost"]) for t in turns)), 4), **(extra or {}))      # calls that cost something (refused, an error, ..)
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        if write:
            from rua.rl_lab import advantage as AD
            AD.keep(Path(out) / "turns.json", turns)
        (Path(out) / "stats.json").write_text(json.dumps(st, indent=1))
    return st


def class_scales(by, raw) -> tuple:
    """(the round's spread, {class: what its advantages are divided by}).  With one scale for all, the classes that already end done or not done
    decide the update: in the rounds 0-2 of run1 the 12 press verbs of the list made 65 % of the squared advantage, the 74 cap verbs 3 %,
    because a verb that only gets nearer earns tenths where a verb that is done earns 1.  Halfway to the class's own spread both count."""
    for c, x in raw:
        by[c].append(x)
    rms = lambda xs: math.sqrt(sum(x * x for x in xs) / len(xs))
    sd = max(MIN_SPREAD, rms([x for _, x in raw])) if raw else 1.0
    return sd, {c: sd ** (1.0 - CLASS_SHARE) * max(MIN_SPREAD, rms(xs)) ** CLASS_SHARE if len(xs) >= CLASS_MIN_N else sd for c, xs in by.items()}


def baselines(verbs, G) -> dict:
    """{(verb id, turn): baseline}: the mean return of the OTHER tries of the same verb that reached this turn, with PRIOR_N tries' weight of
    the class's mean at the turn (again of the others; 0 when there are none).  Tries that began near are held only against tries that began as near.  By turn, not by verb: late turns only exist in verbs that are
    going badly, and one baseline per verb would punish looking again."""
    same, cls = defaultdict(lambda: [0, 0.0]), defaultdict(lambda: [0, 0.0])
    late = lambda t: min(t, 6)
    vs = [v for v in verbs if id(v) in G]
    for v in vs:
        for t, g in enumerate(G[id(v)], 1):
            for d, k in ((same, (v.get("task"), v["key"], v["start"], t)), (cls, (v["cls"], BB.body_in(v.get("task")), v["start"], late(t)))):
                d[k][0] += 1
                d[k][1] += g
    res = {}
    for v in vs:
        for t, g in enumerate(G[id(v)], 1):
            n, s = same[(v.get("task"), v["key"], v["start"], t)]
            nc, sc = cls[(v["cls"], BB.body_in(v.get("task")), v["start"], late(t))]
            prior = (sc - g) / (nc - 1) if nc > 1 else 0.0
            res[(id(v), t)] = (s - g + PRIOR_N * prior) / (n - 1 + PRIOR_N)
    return res


def stats(verbs, calls, G, share, drivers) -> dict:
    """What the round looked like, with the figures that show a policy taking a shortcut."""
    hand = [v for v in verbs if weight(v["cls"]) > 0.0 and not v["infra"]]
    walks = [v for v in verbs if weight(v["cls"]) == 0.0 and not v["infra"]]
    every = [v for v in hand if v["asked"] and not v["given"]]
    c_all = [(v, t, c) for v in every for t, c in calls[id(v)].items()]
    # S, the rates and the guard's figures speak of the tries that began as every verb begins; those that began near (12-22 nearstart.py) stand in by_start
    hand, asked = [v for v in hand if v["start"] == "far"], [v for v in every if v["start"] == "far"]
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    no_try = lambda vs: mean([float(not x and not ok) for x, ok in ((tried(v, calls[id(v)]), v["ok"]) for v in vs) if x is not None])
    by = {}
    for c in sorted({v["cls"] for v in hand}):
        L, A = [v for v in hand if v["cls"] == c], [v for v in asked if v["cls"] == c]
        by[c] = {"passed": len(L), "asked": len(A), "ok": sum(v["ok"] for v in A), "rate": mean([float(v["ok"]) for v in A]), "R": mean([v["R"] for v in A]),
                 "phi_start": mean([v["phi"][0] for v in A if v["signal"]]), "phi_end": mean([v["phi"][-1] for v in A if v["signal"]]), "turns": mean([v["turns"] for v in A]),
                 "no_try": no_try(A), "codes": dict(Counter(v["code"] for v in A).most_common(6))}
    tasks = {}
    for t in sorted({str(v.get("task")) for v in hand}):
        A = [v for v in asked if str(v.get("task")) == t]
        tasks[t] = {"passed": sum(str(v.get("task")) == t for v in hand), "asked": len(A), "ok": sum(v["ok"] for v in A), "R": mean([v["R"] for v in A])}
    robots = {}                                                    # a run with several robots (12-23 bodybook.py): S and the counts of each by itself; "own" = the run's own
    for b in sorted({BB.body_in(v.get("task")) for v in hand}):
        L, A = [v for v in hand if BB.body_in(v.get("task")) == b], [v for v in asked if BB.body_in(v.get("task")) == b]
        robots[b or "own"] = {"passed": len(L), "asked": len(A), "ok": sum(v["ok"] for v in A), "R": mean([v["R"] for v in A]), "S": episode_return(L)["S"]}
    parts = Counter()
    for v in asked:
        cost = turn_costs(v, calls[id(v)])
        parts.update(progress=v["w"] * (v["phi"][-1] - v["phi"][0]) if v["turns"] else 0.0, outcome=v["w"] * v["outcome"], next_verbs=share.get(id(v), 0.0), costs=-sum(cost))
    cmds = defaultdict(list)
    for v in hand:
        cmds[(v["ep"], v["command"])].append(v)
    ep = episode_return(hand)
    near = {}
    for v in every:
        if v["start"] != "far":
            near.setdefault(v["start"], {}).setdefault(v["cls"], []).append(v)
    near = {s: {c: {"asked": len(vs), "ok": sum(v["ok"] for v in vs), "phi_start": mean([v["phi"][0] for v in vs if v["signal"]]), "phi_end": mean([v["phi"][-1] for v in vs if v["signal"]]),
                    "furthest": mean([max(v["phi"]) for v in vs if v["signal"]]), "turns": mean([v["turns"] for v in vs]), "no_try": no_try(vs)} for c, vs in sorted(by_c.items())} for s, by_c in sorted(near.items())}
    gone = Counter(v["key"] for v in verbs if v["gone"])
    lost = [{"driver": v.get("driver"), "ep": v["ep"], "k": v["k"], "cls": v["cls"], "verb": v["key"], "task": v.get("task"), "was": v["begins"], "now": v["code"]} for v in verbs if v.get("begins")]      # step_session.begins_lost
    return {"not_available": dict(gone.most_common(20)), "begins_lost": lost, "signal_lost": dict(Counter(v["blind"][0][:120] for v in verbs if v.get("blind")).most_common(5)), "verbs": len(hand), "asked": len(asked), "ok": sum(v["ok"] for v in asked), "S": ep["S"], "own_share": ep["own_share"],
            "mean_R_asked": mean([v["R"] for v in asked]), "mean_phi_gain": mean([v["phi"][-1] - v["phi"][0] for v in asked if v["signal"]]),
            "commands": len(cmds), "commands_done_by_itself": sum(all(v["ok"] for v in vs) for vs in cmds.values()),
            "by_class": by, **({"by_start": near} if near else {}), **({"by_task": tasks} if len(tasks) > 1 else {}), **({"by_body": robots} if set(robots) - {"own"} else {}), "reward_parts": {k: round(x, 3) for k, x in parts.items()},
            "events": dict(Counter(e.get("kind") for v in asked for t in v["events"] for e in t)),
            "shortcuts": {"hand_verbs_ended_without_a_try": no_try(asked),
                          "turns_without_code": mean([float(not c["code"]) for _v, _t, c in c_all]), "replies_cut": mean([float(c["cut"]) for _v, _t, c in c_all]),
                          "mean_reply_tokens": mean([c["tokens"] for _v, _t, c in c_all if c["tokens"]]), "mean_reply_chars": mean([c["chars"] for _v, _t, c in c_all]),
                          "assisted_share": mean([float(not v["asked"]) for v in hand]), "already_done_at_start": sum(v["given"] for v in hand),
                          "one_turn_verbs": mean([float(v["turns"] <= 1 and not v["ok"]) for v in asked]), "ended_by_a_wrong_done": mean([float(v["end"] == "done" and not v["ok"]) for v in asked]),
                          "return_of_a_first_call": mean([G[id(v)][0] for v in asked if id(v) in G and tried(v, calls[id(v)])]),
                          "return_of_giving_up_at_once": mean([-NO_TRY - WRONG_DONE * (1.0 - v["phi"][0]) for v in asked]),
                          "return_of_only_looking": -NO_TRY},
            "walks_automatic": {"n": sum(v["auto"] for v in walks), "needed_help": sum(v["auto"] and not v["judged_ok"] for v in walks),
                                "by_the_model": sum(not v["auto"] for v in walks)},
            "groups": len({(v.get("task"), v["key"], v["start"], t) for v in every for t in range(1, v["turns"] + 1)}), "calls": len(c_all), "drivers": len(drivers),
            "episodes_ended": [{"driver": name, "ep": e.get("ep"), "end": e.get("end"), "score": e.get("score")} for name, _v, es, _f in drivers for e in es][:64]}


def score_round(run, k, out=None, credit="returns", lam=None, next_gamma=None, lying_pick=None, wrong_done=None, turn_clock=None, blocked_grip=None, held_end=None, next_thing=None, cap_up=None, lost_pay=None, way_pay=None, own_write=None) -> dict:
    """Round k of a run -> OUT/samples.jsonl + OUT/stats.json (OUT = RUN/round_000k); the stats."""
    out = Path(out) if out else Path(run) / f"round_{int(k):04d}"
    from rua.rl_lab import advantage as AD
    fitted = set()                                                 # (--blocked-grip, --next-thing) every round's stats keep the list so far; a round that was not scored with it has none
    for j in range(int(k) - 1, -1, -1) if blocked_grip is not None or next_thing else ():
        try:
            fitted = set(json.loads((out.parent / f"round_{j:04d}" / "stats.json").read_text(encoding="utf-8"))["grip_fits_at"])
            break
        except (OSError, ValueError, KeyError):
            continue
    if way_pay:
        from rua.rl_lab import waypay as WP
    return score(new_round(run, int(k)), out, own_write=own_write, way_pay=WP.before(run, k, way_pay) if way_pay else None, extra={"round": int(k)}, credit=credit, lam=lam, next_gamma=next_gamma, lying_pick=lying_pick, wrong_done=wrong_done, turn_clock=turn_clock, blocked_grip=blocked_grip, held_end=held_end, next_thing=next_thing, cap_up=cap_up, lost_pay=lost_pay, fitted=fitted,
                 history=AD.past(run, int(k), AD.ROUNDS2 if credit in ("gae2", "gae3") else AD.ROUNDS, words=credit == "gae3") if credit != "returns" else ())


def main(argv=None):
    ap = argparse.ArgumentParser(description="returns and advantages of a round")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("score")
    a.add_argument("--run", required=True)
    a.add_argument("--round", type=int, required=True)
    a.add_argument("--out")
    a.add_argument("--credit", choices=("gae", "gae2", "gae3", "returns"), default="gae", help="how a call's advantage is made (advantage.py)")
    a.add_argument("--lying-pick", type=float, help="what the end of a done pick pays whose thing lies in the hand (default 1)")
    a.add_argument("--blocked-grip", type=float, help="how much less the end of a done pick pays whose hand, by the next step's own first text, does not stand clear where the thing is set down next; 0: counted in stats.json and loop.log, paid as before (default: neither)")
    a.add_argument("--wrong-done", type=float, help="what is left of the share for getting nearer when the model says done() and it is not (default 1)")
    a.add_argument("--held-end", type=float, help="what is left of the share for getting nearer when a place runs out of turns with its thing still in the hand (default 1)")
    a.add_argument("--next-thing", type=float, help="share a done pick or uncap gets of its thing's next step (place; recap), when the model did that too, above how often that step is done (default 0)")
    a.add_argument("--cap-up", type=float, help="what a done uncap pays whose cap lies open side up, taken from the answer that let it go (default 1; not together with --next-thing)")
    a.add_argument("--lost-pay", type=float, help="the most a try adds up to that ends where its task cannot go on (thing or cap on the floor, spilled, open vessel lying, a picked thing lost on the walk after it), what is over it taken from the answer that lost it (default: paid as before)")
    a.add_argument("--way-pay", type=float, help="so many times what the way of the hand earned in this thing in the rounds before, beyond the whole kind, is added to an answer's credit (default 0; rua/rl_lab/waypay.py)")
    a.add_argument("--own-write", type=int, choices=(0, 1), help="1: a done pick whose thing stood still in the hand and is gone at a write of the walk right after it (arms or robot set, not driven) is kept out: no row, no price, not counted (default 0)")
    a.add_argument("--turn-clock", choices=("turns", "actions"), help="what the discount of a later turn goes by: turns (default) or the robot actions done until then (units)")
    a.add_argument("--next-gamma", type=float, help=f"share a done verb gets of what the next hand verbs of its command got (default {NEXT_GAMMA})")
    a.add_argument("--lam", type=float, help="gae: how far a call answers for what follows it, 0 = its own step only, 1 = everything")
    b = sub.add_parser("rescore")
    b.add_argument("rounds", nargs="+")
    b.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "score":
        st = score_round(a.run, a.round, a.out, a.credit, a.lam, a.next_gamma, a.lying_pick, a.wrong_done, a.turn_clock, a.blocked_grip, a.held_end, a.next_thing, a.cap_up, a.lost_pay, a.way_pay, a.own_write)
        print(json.dumps({k: st[k] for k in ("round", "S", "asked", "ok", "samples", "calls", "adv_spread", "shortcuts", "walks_automatic", "events")}))
        return
    res = {}
    for r in a.rounds:
        res[Path(r).name] = score(old_round(r), write=False)
        s = res[Path(r).name]
        print(json.dumps({"round": Path(r).name, **{k: s[k] for k in ("S", "asked", "ok", "mean_R_asked", "shortcuts")}, "by_class": {c: (x["asked"], x["ok"], x["R"]) for c, x in s["by_class"].items()}}))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
