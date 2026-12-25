"""Is a thing in a hand - for the judges whose text says "in the hand" or "out of the hand" (pick, place, swirl, pour, uncap, recap).

12-22 (decided by the project): held ends as soon as the support carries 0.3 N of the thing, so a vial set down on its place and still squeezed with
4.5 N from both sides was a done place.  Out of the hand = neither held (carried by nothing else) nor gripped by the body's own grip rule, by any hand.
inner.hand_grips () -> the scene names the hands grip: set by the session of a body that has such a rule (rua/host2/session.py); without it held decides alone.
Not in rua/isaac/checks.py: the files of rua/isaac are part of the host's identity (step_reset.host_identity), which kept states are compared by."""
from __future__ import annotations

import math
import os
from collections import deque

OUT_OF_HAND = os.environ.get("RUA_OUT_OF_HAND", "grip") != "held"     # "held" = the rule before (in the hand only while nothing else carries it)


def in_a_hand(inner, *names) -> bool:
    """names: the body asked about first, then what counts with it (its cap)."""
    held = getattr(inner, "held", None)
    if held is not None and held(names[0]):
        return True
    g = inner.__dict__.get("hand_grips") if OUT_OF_HAND and hasattr(inner, "__dict__") else None
    return bool(g is not None and set(names) & set(g()))


# 12-23 (the project; HOST2_HELD_STEADY=1, default 0 = one reading of held(), as before): what a pick or a place is judged by, asked after any call and at done() alike.
# held() takes one reading of the contacts and asks whether anything else pushes on the thing with 0.3 N, whatever it weighs and from whichever side.  A vial or an NMR
# tube weighs less than that and was "held" as soon as two fingers closed on it where it stood (22 of run2's 625 done picks ended with the thing 0 to 4 mm up), and a
# tube in the air that leaned on a rack's wire was not (7 failed picks).  Here, for the greater part of the last WINDOW_S: a hand grips it (the body's grip rule) and
# carries the greater part of its weight (HandBody.bears: what pushes it UP from elsewhere is less than half of it); and nothing is right under it any more (_clear:
# fingers can take the weight of 6 g without lifting it).
# By hand, 12-23 01:22, icp k 127, a 15 mL tube of 0.055 N: gripped, standing: 1.6 N up from the rack; lifted, leaning on the rack's wire: up to 0.71 N sideways,
# 0.000 N up: held() said no at 22, 25 and 41 mm and yes at 73 mm.
STEADY = os.environ.get("HOST2_HELD_STEADY", "0") == "1"
# 12-23: pick and place are shown by hand, the other four (swirl, pour, uncap, recap) are not: these with HOST2_HELD_STEADY_ALL=1 besides
ALL = os.environ.get("HOST2_HELD_STEADY_ALL", "0") == "1"
# 12-23 (HOST2_HELD_ALONE=1, needs HELD_STEADY; the pick only; default 0 = what it touches from the side does not matter): and nothing but the robot touches it.
# A 15 mL tube 64 mm up between two finger tips leaned on its rack's wire 10 cm below the grip (0.30 to 0.35 N): a done pick, and it fell out of the fingers at the next motion of the arm.  In
# run2's 1124 done picks something else pushed on the thing with 0.05 N or more at the last call in 39 (0.05 to 0.3 N, or more and not held() either): of the 34 that walked on 17 were lost on the
# walk; of the 1016 others 50.
ALONE = STEADY and os.environ.get("HOST2_HELD_ALONE", "0") == "1"
ALONE_N = 0.05            # N on the thing from anything that is not this robot (its own cap is a part of it): in the air the contacts read 0.00 to 0.02
WINDOW_S = 0.5            # the time the scene stands still before a verdict (rua/host2/session.py final_hold_s), which the rule states
LEFT_MM = 5.0             # it has left what it stood on: the lab's own measure of a thing that was moved (rua/isaac/checks.py KNOCK_MOVE_MM)
# with the setting on: the pick's rule, and the last sentence of the place's (the packs' success, host2/manual.py)
IN = (" the named thing is in a hand: for the greater part of that 0.5 s the hand grips it and carries more than half of its weight, and its lowest point is 5 mm or more above where it stood, "
      "or it is 5 mm or more away from there with as much air under it. What it touches from the side does not matter; a thing the fingers grip, tilt or push along while it still stands on something is not in the hand.")
if ALONE:
    IN = (" the named thing is in a hand: for the greater part of that 0.5 s the hand grips it, carries more than half of its weight and is all that touches it (no wall or wire of the rack it came out of, "
          "no neighbour, no edge pushes on it with {alone:g} N or more), and its lowest point is 5 mm or more above where it stood, or it is 5 mm or more away from there with as much air under it. "
          "A thing the fingers grip, tilt or push along while it still stands on something or leans on something is not in the hand.").replace("{alone:g}", f"{ALONE_N:g}")
# 12-23 (HOST2_HELD_AT_END=1, needs HELD_STEADY; the pick only; default 0 = the greater part of the 0.5 s is enough): and a hand still grips it at the end: now, when the verdict
# is read.  One flicker of the contacts does not lose a good pick: a grip at one of the last END_N readings (0.08 s apart) is enough while the thing is less than LEFT_MM lower than it was then.
# Of run2's to run4's 1,971 done picks 3 ended with the thing in no hand, 17 to 46 mm lower than a turn before: it was falling, for 0.06 to 0.10 s.  (First written as "a grip at one of the last three
# readings" alone: in the simulator a cuvette falling out of the fingers got the old rule's answer at every one of 21 moments.)
AT_END, END_N = STEADY and os.environ.get("HOST2_HELD_AT_END", "0") in ("1", "2"), 3
# 2: no grace: the reading at the verdict itself is a grip.  Of 4,510 counted picks (run4, run5, exam 2) 6 ended without one: 5 of them were gone when the next step began, one (a 15 mL
# tube) was carried on.  With 1 two of run5's 583 passed: 1.3 N of 19.6 left and 5 mm sunk; .3 N left and 6 deg turned in the last call.
STRICT = AT_END and os.environ.get("HOST2_HELD_AT_END") == "2"
if AT_END:
    IN += " A hand still grips it at the end of the 0.5 s: what slips out of the fingers in that time is not in the hand."
# 12-23 (HOST2_HELD_STEADY_ALL=1, 02:42: one meaning of "in the hand" in every verb): the same reading for swirl (its path counts while the hand has it, and its end), pour (DROPPED), uncap
# (the cap and the container) and recap.  With it the uncap's older line for a two-finger gripper is not asked (the hand nearest the container within 50 mm of the cap and
# open less than 35 mm): a hand shut beside a cap it has let go has no cap (4 of run2's 13 CAP_IN_HAND: nothing of a hand touched the cap).
OUT = " Out of the hand: for the greater part of the last 0.5 s no hand grips it."
HAS = (" In the hand: for the greater part of 0.5 s the hand grips it and carries more than half of its weight, and (if it stood when the step began) its lowest point is 5 mm or more above where it "
       "stood, or it is 5 mm or more away from there with as much air under it. What it touches from the side does not matter.")
RULE = {"pick": "Success: after 'done' and a 0.5 s hold with ${still_hold}," + IN, "place": OUT, "swirl": HAS + OUT, "pour": HAS, "uncap": OUT, "recap": OUT}
LAID = (" A cap no hand has is put down only when it lies still on something that is no hand: while a hand still touches it and there is more than 5 mm of air under it, it is in that hand "
        "(CAP_IN_HAND); while it still falls or rolls it is not put down yet (CAP_MOVING).")
SHORT = {**RULE, "pick": "Success: at the end (after done() and 0.5 s of holding still)" + IN}


def on(cls) -> bool:
    """Is this class of step judged by the last WINDOW_S?"""
    return STEADY and (ALL or cls in ("pick", "place"))


class HoldWatch:
    """One thing and the robot's hands over the last WINDOW_S of the scene's time (called from the body's step loop)."""
    ALONE_N = ALONE_N

    def __init__(self, sess, n, names=None, alone=False, at_end=False):
        self.sess, self.n, self.rows, self.alone, self.at_end = sess, n, deque(), alone, at_end
        self.names = tuple(names or (n, f"{n}_cap"))       # a grip on any of these is a grip on it (a hand on its cap has the container by it)
        self.low0, self.at0 = self._low(), self._at()
        self.sample()
        self.had = self.rows[0][2]                         # in the hand when the step began (a place): it need not leave its place first

    def _at(self) -> list:
        return [float(c) for c in self.sess.inner.pose(self.n)[0][:3]]

    def _low(self) -> float:
        from rua.skills import _reward as RW

        return RW.low_z(self.sess.inner, self.n)

    def _clear(self) -> bool:
        """It has left its place: its lowest point has risen by LEFT_MM, or (taken from a shelf and lowered, or out of a port it hung in) it is LEFT_MM away and that much air is between it and
        what is straight under it."""
        from rua.isaac import checks as CH

        low = self._low()
        if 1e3 * (low - self.low0) >= LEFT_MM:
            return True
        at = self._at()
        if 1e3 * math.dist(at, self.at0) < LEFT_MM:            # a tube that hangs in its port has air under it all the time
            return False
        s = CH.support_under(self.sess.inner, self.n, at, low)
        return s is not None and (s[0] is None or 1e3 * (low - s[0]) >= LEFT_MM)

    def _read(self) -> tuple:
        ad, bs, grips, bears = self.sess.ad, self.sess.bs, False, False
        free = not self.alone or math.hypot(*self.push()) < ALONE_N
        for h in ad.hands(bs):
            g = ad.gripped(bs, h)
            grips = grips or g in self.names
            bears = bears or (g == self.n and ad.bears(bs, h, self.n))
        return grips, bears, free

    def push(self) -> list:
        """The force on it now from anything but this robot (N, world frame)."""
        return [float(c) for c in self.sess.ad.pushed_by_else(self.sess.bs, self.n)]

    def sample(self):
        t = float(self.sess.sim_s)
        self.rows.append((t, *self._read(), self._at()[2] if self.at_end else None))
        while self.rows[0][0] < t - WINDOW_S:
            self.rows.popleft()

    def _mostly(self, i) -> bool:
        return 2 * sum(r[i] for r in self.rows) > len(self.rows)

    def gripped(self) -> bool:
        return self._mostly(1)

    def carried(self) -> bool:
        return self._mostly(2) and not self.touched() and (self.had or self._clear()) and (not self.at_end or self._kept())

    def _kept(self) -> bool:
        """HOST2_HELD_AT_END: a hand grips it now, or did at one of the last END_N readings and it has not sunk by LEFT_MM since."""
        if self._read()[0]:
            return True
        if STRICT:
            return False
        had = [r[4] for r in list(self.rows)[-END_N:] if r[1]]
        return bool(had) and 1e3 * (had[-1] - self._at()[2]) < LEFT_MM

    def touched(self) -> bool:
        """HOST2_HELD_ALONE: something else than the robot has touched it for the greater part of the time."""
        return self.alone and not self._mostly(3)

    def by(self) -> list:
        """Names (scene keys) of what pushes on it now besides the robot; [] when nothing does or none is found (asked for the text only)."""
        f = self.push()
        return beside(self.sess, self.n, f) if math.hypot(*f) >= ALONE_N else []


def with_it(sess, n) -> tuple:
    """HOST2_FITTED_IS_ONE=1, default 0: the pieces that go with the thing in the hand (a reflux tube screwed on its flask, a funnel in its flask's neck: the body's own rule, bs.fitted).
    What "still touches" a flask lifted out of its stirrer read "reflux_tube_1 (5.83 N)": its own tube, which hangs on it and leans on the stirrer.  Three tries at this step (acetanilide k 127), none done;
    two ended with done(), "the attached tube moves as one piece, so it's not an external support"."""
    if os.environ.get("HOST2_FITTED_IS_ONE", "0") != "1":
        return ()
    try:
        return tuple(m for m in sess.bs.fitted(n) if m in sess.inner.env.scene.keys())
    except Exception:  # noqa: BLE001 - a body without that rule
        return ()


def beside(sess, n, f, less_m=0.001, by_m=0.003) -> list:
    """What pushes on the thing with the force f: the colliders its own box, less_m smaller on every side, runs into by_m against that push (PhysX scene query), without itself, its cap and the robot:
    the wire it leans on, not the bench it is 2 mm above."""
    import numpy as np
    from rua.isaac import checks as CH

    try:
        from omni.physx import get_physx_scene_query_interface

        inner, hits, fit = sess.inner, [], with_it(sess, n)
        own = [(getattr(inner.env.scene[m].cfg, "prim_path", "") or "").replace("env_.*", "env_0").replace(".*", "0") for m in (n, f"{n}_cap", *fit) if m in inner.env.scene.keys()]
        for one in (n, *fit):
            c = np.asarray(CH._local_corners(inner, one), float).reshape(-1, 3)
            p, q = inner.pose(one)
            w, v = float(q[3]), np.asarray([float(x) for x in q[:3]])
            lo, hi, mid = c.min(0), c.max(0), 0.5 * (c.min(0) + c.max(0))
            at = np.asarray([float(x) for x in p]) + mid + 2.0 * np.cross(v, np.cross(v, mid) + w * mid)
            at = at - by_m * np.asarray(f, float) / math.hypot(*f)
            get_physx_scene_query_interface().overlap_box(tuple(map(float, np.maximum(0.5 * (hi - lo) - less_m, 5e-4))), tuple(map(float, at)), tuple(float(x) for x in q), lambda h: hits.append(str(h.collision)) or True, False)
    except Exception:  # noqa: BLE001 - no scene query here
        return []
    out = []
    for h in hits:
        if "robot" in h.lower() or any(o and (h == o or h.startswith(o.rstrip("/") + "/")) for o in own):
            continue
        k = str((sess._key_of_path(h) if hasattr(sess, "_key_of_path") else None) or "/".join(h.split("/")[-3:]))
        if k not in out:
            out.append(k)
    return out


# (HOST2_UNCAP_TOUCH=1, default 0 = near and shut is enough; the uncap only): the uncap's older line ("the hand nearest the container has the cap within 50 mm and is
# open less than 35 mm") asks besides that this hand has touched the cap within WINDOW_S, or holds another thing that may carry it.  Run3 k 98: the cap lay on the rack, 48 mm from a shut hand that
# touched nothing: CAP_IN_HAND.  Of run2's and run3's 61 such verdicts 7 had no force of a hand on the cap at all.  It takes verdicts away, it never adds one.
TOUCH = os.environ.get("HOST2_UNCAP_TOUCH", "0") == "1"
# (HOST2_CAP_RESTS=1, default 0 = "in no hand" is enough; the uncap only): a cap that no hand grips or holds is put down only when it lies still on something that is no
# hand.  9 of run2's to run4's 361 done uncaps ended with the cap 12 to 362 mm over anything and a hand pressing on it (2 to 46 N; eight of them a 50 mL tube's):
# it falls when that hand goes.  At the end of all the 352 others no hand touched the cap.  It takes verdicts away, it never adds one.
RESTS = os.environ.get("HOST2_CAP_RESTS", "0") == "1"
AIR_MM = LEFT_MM          # a cap a hand touches with as much air under it does not lie on what is under it
STILL_M_S = 0.05          # faster than this it moves (rua/isaac/checks.py COLLAT_REST_V_M_S): it falls, rolls or slides
JUST_S = 0.1              # touched as late as this: one flicker of the contacts is no letting go
TOUCH_N = 5e-4            # N of any finger or the palm on it: next to nothing (an NMR tube's cap weighs 0.0015 N, a tube's cap that hung on two finger tips read 0.01); no contact reads 0


class TouchWatch:
    """When each hand last touched one thing (called from the body's step loop)."""

    def __init__(self, sess, n):
        self.sess, self.n, self.last = sess, n, {}
        self.sample()

    def force(self, hand) -> float:
        """N: the strongest push of one part of this hand on it now."""
        f = self.sess.ad.part_forces_w(self.sess.bs, hand, self.n)
        return max([math.hypot(*(float(c) for c in v)) for v in f.values()] or [0.0])

    def _on(self, hand) -> bool:
        return self.force(hand) > TOUCH_N

    def just(self) -> list:
        """[hands that touch it now or did within JUST_S]"""
        t = float(self.sess.sim_s)
        return [h for h in self.sess.ad.hands(self.sess.bs) if self._on(h) or t - self.last.get(h, -9.0) <= JUST_S]

    def sample(self):
        for h in self.sess.ad.hands(self.sess.bs):
            if self._on(h):
                self.last[h] = float(self.sess.sim_s)

    def has(self, hand) -> bool:
        """This hand touches it now, has within WINDOW_S, or grips something else (which may carry it)."""
        t = self.last.get(hand)
        return self._on(hand) or (t is not None and float(self.sess.sim_s) - t <= WINDOW_S) or self.sess.ad.gripped(self.sess.bs, hand) not in (None, self.n)


def not_resting(inner, w, n, air_m) -> dict | None:
    """HOST2_CAP_RESTS: why the cap n, which no hand grips or holds, is not put down (w: its TouchWatch; air_m: the air between its lowest point and what is under it, None: the scene cannot say):
    {hand, n, air_mm}: a hand still touches it and nothing is under it; {moves_m_s}: it is not still yet.  None: it lies on something."""
    if not RESTS or w is None:
        return None
    by = w.just() if air_m is not None and 1e3 * air_m > AIR_MM else []
    if by:
        h = max(by, key=w.force)
        return {"hand": h, "n": round(w.force(h), 2), "air_mm": round(1e3 * air_m, 1)}
    v = speed(inner, n)
    return {"moves_m_s": round(v, 3)} if v is not None and v > STILL_M_S else None


def speed(inner, n):
    """m/s of a thing of the scene now, None: it has no such reading"""
    try:
        import torch

        with torch.inference_mode():
            v = inner.env.scene[n].data.root_link_lin_vel_w
            v = v.torch if hasattr(v, "torch") else v
            return math.sqrt(sum(float(c) ** 2 for c in v[int(getattr(inner, "env_index", 0))]))
    except Exception:  # noqa: BLE001 - no such body, no simulator
        return None


def touch(sess, n):
    """The step's TouchWatch of n, or None: the settings are off, or this body's hands do not feel n (no such body in the scene): the older line alone."""
    if not (TOUCH or RESTS) or any(sess.ad.part_forces_w(sess.bs, h, n) is None for h in sess.ad.hands(sess.bs)):
        return None
    return TouchWatch(sess, n)


class Watches(tuple):
    """More than one HoldWatch of a step (uncap: the container and its cap), sampled together."""

    def sample(self):
        for w in self:
            w.sample()


def shares(w):
    """HOST2_HOLD_SHARES=1 (default 0): for the verdict's record only, never for a text: what the window held when the verdict was read.  Shares of its readings: gripped (a
    hand grips it), carried (that hand has more than half of its weight), touched (something else pushes on it; None where the step does not ask); push_n now; cleared (it has left its place)."""
    if os.environ.get("HOST2_HOLD_SHARES", "0") != "1" or w is None:
        return None
    if isinstance(w, tuple):
        return [x for x in map(shares, w) if x] or None
    try:
        k = len(w.rows)
        if not k:
            return None
        part = lambda i: round(sum(bool(r[i]) for r in w.rows) / k, 2)  # noqa: E731
        return {"name": w.n, "readings": k, "gripped": part(1), "carried": part(2), "touched": round(1.0 - part(3), 2) if w.alone else None,
                "push_n": round(math.hypot(*w.push()), 3) if w.alone else None, "cleared": bool(w.had or w._clear())}
    except Exception as exc:  # noqa: BLE001 - a record; the verdict stands without it
        return {"error": f"{type(exc).__name__}: {exc}"[:120]}


def watch(sess, n, names=None, cls="pick"):
    """The step's HoldWatch, or None: the setting is off, a tool holds the thing (tweezers, tongs), or it is a tool of the lab's own stand rule."""
    tool = getattr(sess, "boat", None) is not None or getattr(sess, "tongs", None) is not None or n in (getattr(sess.inner, "tool_list", None) or ())
    if not on(cls) or not n or tool:
        return None
    try:
        sess.inner.pose(n)
    except Exception:  # noqa: BLE001 - no such body in this scene (a container whose cap has none of its own): the reading before
        return None
    return HoldWatch(sess, n, names, alone=ALONE and cls == "pick" and hasattr(sess.ad, "pushed_by_else"), at_end=AT_END and cls == "pick")


def _where_let_go(inner, n) -> tuple:
    """where() of a thing no hand has."""
    d = inner.__dict__
    had, old = "held" in d, d.get("held")
    inner.held = lambda _o: False
    try:
        return inner.where(n)
    finally:
        if had:
            inner.held = old
        else:
            d.pop("held", None)


def where_now(inner, n, ctx) -> tuple:
    """inner.where(n), with "in the gripper" as the step's HoldWatch has it (none: held()'s one reading, as before)."""
    a, w = inner.where(n), ctx.get("hold_watch")
    if w is None or w.carried() == (a[0] == {"robot": "gripper"}):
        return a
    return ({"robot": "gripper"}, "in the robot gripper", {}) if w.carried() else _where_let_go(inner, n)


def still_in_hand(inner, n, ctx, key="hold_watch", names=None) -> bool:
    """For every "out of the hand": is the thing (names: or what counts with it, by itself its cap) still in a hand, carried or only gripped."""
    w = ctx.get(key)
    return in_a_hand(inner, *(names or (n, f"{n}_cap"))) if w is None else w.gripped() or w.carried()
