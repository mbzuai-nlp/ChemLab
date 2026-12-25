"""HOST2_HELD_LOSS=1: a thing that slips out of a hand belongs to the verb in which it slips, and the call says so.

What was wrong (exam 12-23, icp k 161, 162).  The left hand pressed a key while the right hand carried a tube; the tube's grip opened by 4 mm and it began to slide.  The scene stands 0.5 s before
a verdict; the tube was then still sliding, upright, out of the hand by the lab's reading, off the floor: "set down", no charge, verdict OK, and no word of it in the call.  It fell a moment
later, and the next verb was judged KNOCKED for it.
What it does.  (1) Before the verdict: when a thing that a hand carried at the verb's start (a bystander: not the verb's own item) is out of the hand and has not come to rest, the scene stands on
until it lies or stands still, at most WAIT_S.  Then the lab judges by its own rule, unchanged: standing on something = set down, no charge; fallen = DROPPED, by its name.  (2) The outcome of a call
names a thing that left a hand during it, unless that hand was told to open.  (3) At a verb's start, when a thing beside a hand is already falling or sliding (k 162: the helper had just given
the tube back, and it slipped out again), the scene stands until it rests, at most START_S, before the lab writes down how things stand: this verb did not drop it.  0 = as before."""
from __future__ import annotations

import math
import os

ENV = "HOST2_HELD_LOSS"
SLICE_S, STILL_M, STILL_DEG, WAIT_S = 0.25, 0.0004, 0.2, 6.0      # still: less than this in a slice, twice (1.6 mm/s; the tube of k 161 slid out over about 2 s)

FELT_N, BEFORE_S, GONE_S, NAME_S = 0.3, 0.5, 0.1, 0.05             # Felt: pressed on (as holding()'s own line), how long before the loss, how long out of the grip is out, how often the name is asked

START_S, BESIDE_M, MOVES_M_S = 3.0, 0.6, 0.05                     # what moves this fast (the lab's own line, checks.COLLAT_REST_V_M_S) this near a hand (across the floor)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def words_on() -> bool:
    """HOST2_HELD_WORDS=1 (default 0): two sentences of a call about what a hand holds.  (1) "no longer holds X" only when that hand does not grip it either: holding() is also no while
    something else pushes on X with 0.3 N; in run3's first rounds 24 of about 270 such sentences were about a thing the state behind them had in the hand (a tube whose lip touched the bottle's rim:
    the model believed it, opened the hand and lost 31 mL).  (2) A turn that the arm's joints ended says "in one grip (regrip was False)": not where nothing but this hand carries the thing; 9 of
    the 13 vessels dropped in the air by regrip=True (155 pours) were dropped right after that sentence."""
    return os.environ.get("HOST2_HELD_WORDS", "0") == "1"


def grips(sess) -> dict:
    """{hand: the thing it grips} now, whatever else touches it; {} without the setting."""
    out = {}
    for h in sess.ad.hands(sess.bs) if words_on() else ():
        try:
            n = sess.ad.gripped(sess.bs, h)
        except Exception:  # noqa: BLE001 - a body without that reading
            n = None
        if n:
            out[h] = str(n)
    return out


def by_on() -> bool:
    """HOST2_HELD_LOSS_BY=1 (12-23 an earlier check for the project; default 0; with HOST2_HELD_LOSS=1): a call that lost a thing says too what pressed on that thing just before it left the hand (Felt)."""
    return on() and os.environ.get("HOST2_HELD_LOSS_BY", "0") == "1"


class Felt:
    """What presses on the things in the hands during a call, but the robot itself (read every step of the scene, from the body's step loop).  Why: run4, rounds 11 to 16: 9 of 22 dropped pours lost their
    vessel in a move or turn that "reached"; the answer said "no longer holds nmr_tube_2" and never that the tube had met anything."""

    def __init__(self, sess, had: dict):
        self.sess, self.had, self.rows, self.last = sess, dict(had), {n: [] for n in had.values()}, {n: float(sess.sim_s) for n in had.values()}
        self.lost, self.named = {}, {}

    def sample(self):
        ad, bs, t = self.sess.ad, self.sess.bs, float(self.sess.sim_s)
        for h, n in self.had.items():
            if self.lost.get(n):                       # out of the hand for GONE_S: what it falls on is not the cause
                continue
            try:
                if ad.gripped(bs, h) == n:
                    self.last[n] = t
                elif t - self.last[n] > GONE_S:
                    self.lost[n] = True
                    continue
                f = [float(c) for c in ad.pushed_by_else(bs, n)]
                if math.hypot(*f) < FELT_N:
                    continue
                if t - self.named.get(n, (-9.0, ()))[0] >= NAME_S:
                    from rua.skills import _in_hand as IH
                    self.named[n] = (t, tuple(IH.beside(self.sess, n, f)))
                self.rows[n] = [r for r in self.rows[n] if r[0] >= t - BEFORE_S] + [(t, math.hypot(*f), self.named[n][1])]
            except Exception:  # noqa: BLE001 - a reading for a sentence
                self.lost[n] = True

    def before(self, n) -> dict | None:
        """{"by": [names], "n": N} of the last BEFORE_S in which a hand still gripped n; None: nothing pressed on it then, or what did has no name."""
        r = [x for x in self.rows.get(n) or [] if self.last[n] - BEFORE_S <= x[0] <= self.last[n] + 1e-9]
        by = list(dict.fromkeys(k for x in sorted(r, key=lambda x: -x[1]) for k in x[2]))[:2]
        return {"by": by, "n": round(max(x[1] for x in r), 2)} if by else None


def by_words(d, called=str) -> str:
    """': just before, waste_org_1 pressed on it with up to 2.1 N'"""
    return f" (in the last {BEFORE_S:g} s in which the hand still gripped it, {' and '.join(called(k) for k in d['by'])} pressed on it with up to {d['n']:.1f} N)" if d and d.get("by") else ""


def in_hands(sess) -> dict:
    """{hand: the thing it holds} now."""
    out = {}
    for h in sess.ad.hands(sess.bs):
        try:
            n = sess.ad.holding(sess.bs, h)
        except Exception:  # noqa: BLE001 - a reading for a fact
            n = None
        if n:
            out[h] = str(n)
    return out


def alone(sess, n: str, hand: str) -> bool:
    """Would n fall if this hand opened?  HOST2_CAP_REGRIP_WORD=1 (default 0: always yes, as before): a cap on its thread, its container standing or in the other hand, does not: there the
    turn that the arm's joints ended is told "in one grip (regrip was False)" again.  Run4, round 1: that sentence was missing at 6 of 7 such turns (run3: said at 25 of 25), an NMR tube's cap stood at
    86 of 90 deg for 18 turns."""
    if os.environ.get("HOST2_CAP_REGRIP_WORD", "0") != "1" or not str(n).endswith("_cap"):
        return True
    try:
        from rua.skills import _now as NW
        if sess.inner.cap_on(bare(n)) is not True:
            return True
        d = NW._thing(sess, bare(n))
        return bool(d.get("by_cap")) or (d.get("hand") == hand if d.get("hand") else bool(d.get("held")))
    except Exception:  # noqa: BLE001 - a reading for a sentence: as before
        return True


def shut(sess, had: dict) -> set:
    """Of the things in the hands (X or X_cap): the vessels X whose cap is on its thread: X and X_cap are one thing in the hand.  Empty without the setting."""
    out = set()
    for n in {bare(n) for n in had.values()} if words_on() else ():
        try:
            if sess.inner.cap_on(n) is True:
                out.add(n)
        except Exception:  # noqa: BLE001 - a thing without a cap
            pass
    return out


def bare(n) -> str:
    return str(n).removesuffix("_cap")


def left(before: dict, now: dict, a: dict, grip: dict | None = None, closed=()) -> dict:
    """{hand: thing} that this call lost.  Pure.  grip: what the hands still grip (grips()): not lost.  closed: the vessels whose cap is on (shut()): the same hand has X now where it had X_cap
    before, by the finger that presses: not lost (35 of 702 such sentences of run3).  Not: a hand the call opened, a thing the other hand has now, a call that lets go by its nature (actuate)."""
    if a.get("control") in ("actuate", "done"):
        return {}
    opened = a.get("hand") if a.get("control") in ("hand", "fingers") else None
    same = lambda h, n: bare(n) in closed and bare(n) in {bare(x) for x in (now.get(h), (grip or {}).get(h)) if x}      # noqa: E731
    return {h: n for h, n in before.items() if h != opened and n not in now.values() and n not in (grip or {}).values() and not same(h, n)}


def carried(sess) -> list:
    """The bystanders that were in a hand when the verb began (the lab's own baseline) and are in none now."""
    now = set(in_hands(sess).values())
    return [n for n, a in ((sess.ctx or {}).get("collateral") or {}).items() if isinstance(a, dict) and a.get("loc") == {"robot": "gripper"} and n not in now]


def settle(sess) -> dict | None:
    """The scene stands until what slipped out of a hand is at rest.  -> {"items", "waited_s", "still"} or None (nothing slipped)."""
    names = carried(sess)
    if not names:
        return None
    dt, n, t, quiet = float(sess.ad.physics_dt), None, 0.0, 0
    n = max(1, int(round(SLICE_S / dt)))

    def at():
        return {k: ([float(c) for c in sess.inner.pose(k)[0]], float(sess.inner.tilt_deg(sess.inner.pose(k)[1]))) for k in names}
    was = at()
    while t < WAIT_S - 1e-9 and quiet < 2:
        sess.ad.hold(sess.bs, n)
        t += SLICE_S
        now = at()
        quiet = quiet + 1 if all(math.dist(now[k][0], was[k][0]) < STILL_M and abs(now[k][1] - was[k][1]) < STILL_DEG for k in names) else 0
        was = now
    return {"items": names, "waited_s": round(t, 2), "still": quiet >= 2}


def before(sess) -> dict | None:
    """At a verb's start, before the lab's baseline: the scene stands until what falls or slides beside a hand is at rest.  -> {"items", "waited_s"} or None (nothing moves)."""
    inner, dt = sess.inner, float(sess.ad.physics_dt)
    n, t, seen = max(1, int(round(SLICE_S / dt))), 0.0, []

    def moving():
        held = set(in_hands(sess).values())
        pts = [[float(c) for c in p] for h in sess.ad.hands(sess.bs) for p in [sess.ad.grasp_w(sess.bs, h) - sess._o0()]]
        out = []
        for k in dict.fromkeys((getattr(inner.scene, "containers", None) or {}).values()):
            p = inner.pose(k)[0]
            if k not in held and any(math.hypot(float(p[0]) - q[0], float(p[1]) - q[1]) < BESIDE_M for q in pts) and _speed(inner, k) > MOVES_M_S:
                out.append(k)
        return out
    now = moving()
    while now and t < START_S - 1e-9:
        seen += [k for k in now if k not in seen]
        sess.ad.hold(sess.bs, n)
        t += SLICE_S
        now = moving()
    return {"items": seen, "waited_s": round(t, 2)} if seen else None


def _speed(inner, k) -> float:
    try:
        v = inner.env.scene[k].data.root_link_lin_vel_w
        v = v.torch if hasattr(v, "torch") else v
        return math.sqrt(sum(float(c) ** 2 for c in v[int(getattr(inner, "env_index", 0))].tolist()))
    except Exception:  # noqa: BLE001 - no body of its own
        return 0.0
