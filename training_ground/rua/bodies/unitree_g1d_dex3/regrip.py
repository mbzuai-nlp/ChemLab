"""turn(..., regrip=True): turn what the hand grips by more than one grip's reach.

What a person does with a screw cap: turn as far as the arm goes, open the fingers, swing the open hand back round the same axis, close
again, go on.  Nothing new is driven: every stretch is the turn control's own motion (Session._servo: its speeds, its contact rule, its
arc tolerance), every opening and closing the fingers' own motion (Session._run_fingers).  Before anything moves the arc is solved on the
body model: how far this arm can carry the hand round the axis from where it is, in each direction, with the elbow free (an arm of seven
joints can hold the same hand pose with the elbow in many places; the one with the longest arc is used and the elbow goes there first
while the hand stays).  What the room does to the arc is found by touching it: a stretch that meets something ends there and the next
strokes stay inside.  The body does not know what it turns: no thread, no count, no object is asked."""
from __future__ import annotations

import math
import os

import numpy as np

from rua.host2 import cap_other_hand as OTH, grip_again as GA, lets_go as LG, screw_upright as SU, swing_clear as SC, turn_follows as TD, turn_to_closed as TC, turn_to_free as TF

from . import kin as KM, on_arc as OA, regrip_trunk as RT, spec as S, thing_felt as FELT


FIXED = "a fixed part"


def told() -> bool:
    """HOST2_TURN_ROOM=1 (default 0): the state says of a hand that grips a vessel's cap, and the outcome of a turn with regrip, how far it can turn there in one grip.
    215 of 1,507 turns of the training were made from places with less than 30 deg: 8 deg a grip, 24 of the 39 that used up all their grips."""
    return os.environ.get("HOST2_TURN_ROOM", "0") == "1"


def closes_told() -> bool:
    """HOST2_TURN_CLOSES=1 (default 0; needs HOST2_TURN_ROOM=1): and how many of these degrees close the cap from where the hand stands, before it has to let go: "from here the hand can turn
    52 deg a grip" was all, and of the 52 between 0 and 35 lay on the closing side in the four NMR turns of round_h5 in which a cap that stood upright came off as the hand let go."""
    return os.environ.get("HOST2_TURN_CLOSES", "0") == "1"


def closes(ses, side):
    """deg of room()'s arc on the closing side (about the upright axis, clockwise from above) of how the hand stands now; None: not told, or room() has nothing.  After room() only."""
    was = getattr(ses, "_turn_room", {}).get(side)
    return was[2] if closes_told() and was is not None and len(was) > 2 else None


def last_degrees() -> bool:
    return os.environ.get("HOST2_LAST_DEGREES", "0") == "1"


def keeps() -> bool:
    return os.environ.get("HOST2_TURN_KEEPS", "0") == "1"


SINKS_M = 0.006                                                  # up to this high over the place where it stood when the verb began a capped vessel is let go to be gripped again
LET_GO_M = 0.012                                                 # up to this high over its seat a cap over its mouth is let go to be gripped again (seen: 8.8 mm, gripped again 3 of 3)


def falls(ses, side, held, holding) -> bool:
    """HOST2_TURN_KEEPS=1 (default 0): opened now, this hand would let fall what it grips: nothing else carries it (holding: what this hand carries alone, the body's own rule), and it
    is not a cap that stands on its thread (own_bottle.py cap_on_thread, there with HOST2_OWN_BOTTLE=1; without it caps are let go as before).
    What was wrong: a turn with regrip opened the hand wherever the arm's arc ended.  A recap in the training begins with the cap in the hand 30 mm over the mouth, the hand at one end of its arc
    (15 of 20 in run3: 0 deg of room the way the turn was asked): the hand opened at once in the air, the cap fell, "closing again the hand grips nothing" (hand 10 mm and more too high at the
    first turn: 28 of 34 caps lost, against 23 of 74).  Nobody opens the hand round a cap in the air to grip it again."""
    if not keeps() or held == FIXED or holding != held:
        return False
    if not str(held).endswith("_cap"):                          # (stood.py): a capped vessel lifted a hair in its place by the fingers on its cap (a tube in a rack) sinks back there
        shut, over = getattr(ses, "cap_on_thread", None), getattr(ses, "over_place", None)
        up = over(held) if over is not None and shut is not None and shut(f"{held}_cap") else None
        return up is None or up > SINKS_M
    on, h = getattr(ses, "cap_on_thread", None), getattr(ses, "cap_height", None)
    if on is None or on(held):
        return False
    r = h(held) if h is not None else None                       # (turn_follows.py) lifted a little off its thread by the closing fingers: let go it sinks back there and the hand grips it again
    return r is None or r[3] > TD.NEAR_M or r[0] - r[1][2] > LET_GO_M


def kept_words(side, held, last) -> tuple:
    """(reason, message).  last: how the stroke ended (None: there was none); what it met is told first (a contact was hidden behind "joint_limit")."""
    kept = f"nothing but this hand carries {held}: it was not opened to grip again"
    if last is not None and last.get("status") != "reached":
        return last.get("reason") or "no_progress", f"{last.get('message') or last.get('msg') or ''}; {kept}"
    return "joint_limit", f"the {side} arm turns the hand no further that way in one grip; {kept}"


def none_left(last, side) -> tuple:
    """(reason, message) of a turn whose next stroke would be shorter than one worth a grip: what ended the last stroke, or the arm's own end.  The hand stays closed."""
    if last is not None and last.get("status") != "reached":
        return last.get("reason") or "no_progress", str(last.get("message") or last.get("msg") or "")
    return "joint_limit", f"the {side} arm turns the hand no further that way in one grip"


def least(left) -> tuple:
    """(rad an arc must have for the grip to go on, rad within which the turn is done) with `left` rad still to turn.  A grip that turns less than 15 deg is not worth opening the hand
    for, and within 3 deg a turn is done; that held also when less was asked for.  A cap at 359 of 360 deg: turn(6) and turn(1) with regrip were refused, "the joints allow only 10 deg",
    which was only how far the arc is reckoned for a short turn (what is asked + 4 deg each way), and the bottle fell with the cap still on (exam 12-23, calcination k 299).
    HOST2_LAST_DEGREES=1: what is left counts where it is less (the H2 Plus has always counted the arc so), done is within a quarter of what was asked.  0 = as before."""
    a, b = math.radians(S.REGRIP_MIN_STROKE_DEG), math.radians(S.REGRIP_TOL_DEG)
    return (min(a, left), min(b, 0.25 * left)) if last_degrees() else (a, b)


def as_asked(axis, upright) -> np.ndarray:
    """HOST2_TURN_OVER=1: a turn is asked about the upright axis; the arc about the axis of a cap that leans 4 deg in the grip is 4 deg longer or shorter in 8 of 27: "20 deg a grip" was told
    and the turn refused with 12.  0: the cap's own axis, as before."""
    near = os.environ.get("HOST2_TURN_OVER", "0") == "1" and float(np.dot(axis, upright)) > math.cos(math.radians(20.0))
    return np.asarray(upright if near else axis, float)


def room(ses, side, task_cls):
    """How far (deg) this hand can turn the cap it grips in one grip from where it stands, as turn() reckons it (the arm's longest arc about the cap's own axis);
    None: no cap on its vessel in this hand.  Reckoned once for a pose of the robot (about 0.5 s on the model)."""
    from . import around as AW
    from .session import _np

    cap = ses.gripped(side)
    if not str(cap or "").endswith("_cap") or cap not in ses.obj_names or cap[:-4] not in ses.obj_names or not AW._cap_sits(ses, cap[:-4]):
        return None
    key = (cap, *(round(float(q), 2) for q in ses.tgt))
    was = getattr(ses, "_turn_room", {}).get(side)
    if was is None or was[0] != key:
        t = np.asarray(_np(ses.rv_obj.get_transforms()), float).reshape(-1, 7)[ses._rperm][ses.obj_names.index(cap)]
        p0, R0 = ses.hand_pose(side)
        task, up, at = task_cls(side, ses.grasp_local, p0, R0, p0.copy(), R0.copy()), ses.RA.T @ KM.quat_to_mat(t[3:7])[:, 2], ses.turn_centre(side, cap)
        up = as_asked(up, ses.RA.T @ np.array([0.0, 0.0, 1.0]))
        arc = _Arc(ses, side, task, up, at)
        got = arc.best(1.0, 2 * math.pi)
        A = (RT.longer(ses, side, task, up, at, (arc, got), 1.0, 2 * math.pi)[1] if RT.on() else got)[0]
        was = (key, round(math.degrees(float(max(A) - min(A)))), max(0, round(math.degrees(-float(min(A))))))
        ses._turn_room = {**getattr(ses, "_turn_room", {}), side: was}
    return was[1]


def has(ses, side):
    """What this hand grips: the name of a loose thing; FIXED: a knob or a wheel of something that stands (12-22: a regulator's knob and a valve's handwheel are turned by several
    grips as a cap is; it was refused NOT_GRIPPING); None: nothing."""
    g = ses.gripped(side)
    return g if g is not None else FIXED if ses.on_fixed(side) else None


def lost_words(grips, hand_rad, thing_rad) -> str:
    """What is said of a stroke in which the thing turned too little.  It is ended by that measure, not by the grip, and said "no longer gripped" also where the hand still had it (an earlier check: 6 of the 168
    turns of run4 that can be compared, and the knob of the rehearsal's lab 5 k 81: 149 of 150 deg done).  HOST2_COLD_READ=1: the grip at that moment decides the words; the end of the turn is the same."""
    if grips and os.environ.get("HOST2_COLD_READ", "0") == "1":
        return f"in its last grip the hand turned {abs(math.degrees(hand_rad)):.0f} deg and what it holds {max(0.0, math.degrees(thing_rad)):.0f} deg; the hand still grips it: "
    return "the hand turned but no longer gripped what it held: "


def _pull(x, lo, hi):
    """Null-space step away from the joints' ends (nothing in the middle of the range, strong near an end)."""
    half = 0.5 * (hi - lo)
    return -S.REGRIP_CENTRE * ((x - 0.5 * (lo + hi)) / half) ** 5 * half


class _Arc:
    """The arm's joint angles for the hand's start pose turned by an angle about an axis through a point."""

    def __init__(self, ses, side, task, axis, centre):
        self.ses, self.side, self.task, self.axis, self.c = ses, side, task, axis, centre
        self.p0, self.R0 = task.p0.copy(), task.R0.copy()
        self.joints, self.watch = list(ses.arm[side]), (side,)          # (regrip_trunk.py: with the trunk both arms are watched)
        ids = [ses.J[n] for n in self.joints]
        self.lo, self.hi, self.w = ses.lo[ids] + S.JOINT_END_RAD, ses.hi[ids] - S.JOINT_END_RAD, ses._cost(self.joints)
        self.q = ses.qdict(ses.tgt)
        self.x0 = np.clip(np.array([self.q[n] for n in self.joints]), self.lo, self.hi)

    off = None                                                   # m aside (lets_go.py Upright)
    dz = 0.0                                                     # m lower (turn_follows.py): the whole arc, in the action frame's z

    def pose(self, ang):
        Rs = KM.rot_axis(self.axis, ang)
        p = self.c + Rs @ (self.p0 - self.c)
        if self.off is not None:                                 # HOST2_TURN_LETS_GO=3: the hand gives way so that the cap stays where it stood
            p = p + self.off
        return (p if self.dz == 0.0 else p + np.array([0.0, 0.0, self.dz])), Rs @ self.R0

    moved = False                                                # (turn_follows.py) the arc goes round another point than the one it was solved for

    def about(self, ang, c):
        """From its place at `ang` on the hand goes round c: the axis of the cap as it lies in the grip now.  Round the point of the call's begin the hand carried cap and bottle in circles
        (4 to 18 mm over the bench in a call), and the open hand, swinging back, brushed the cap open again (once 125 deg in one swing)."""
        d = np.asarray(c, float) - self.c
        d = d - self.axis * float(d @ self.axis)
        if float(np.linalg.norm(d)) > 0.0005:
            Rs, c1 = KM.rot_axis(self.axis, ang), self.c + d
            p = self.c + Rs @ (self.p0 - self.c)
            self.p0, self.c, self.moved = c1 + Rs.T @ (p - c1), c1, True

    def round_cap(self, A, Q, at, lo, hi, c):
        """The arc round the cap as it lies now, with the joints for it: -> (angles, joints, lo, hi), or as they were when the arm would reach less than 3/4 of the way there."""
        was = (self.p0, self.c, self.moved)
        self.about(at, c)
        if self.c is was[1]:
            return A, Q, lo, hi
        A1, Q1, lo1, hi1 = self.table(A, Q, at, lo, hi)
        if float(A1[-1] - A1[0]) < 0.75 * (hi - lo):
            self.p0, self.c, self.moved = was
            return A, Q, lo, hi
        return A1, Q1, lo1, hi1

    def table(self, A, Q, at, lo, hi):
        """The joints for the arc as it lies now, solved from where the arm stands (at) to both sides as far as it goes within lo..hi -> (angles, joints, lo, hi)"""
        o = np.argsort(A)
        As, Qs = np.asarray(A)[o], np.asarray(Q)[o]
        x0 = np.array([self.ses.tgt[self.ses.J[n]] for n in self.joints])
        got = {at: x0}
        for way in (1, -1):
            x = x0
            for i in (range(len(As)) if way > 0 else range(len(As) - 1, -1, -1)):
                if way * (As[i] - at) <= 1e-6 or not lo - 1e-6 <= As[i] <= hi + 1e-6:
                    continue
                y, ok = self.solve(x + np.clip(Qs[i] - x, -S.REGRIP_JUMP_RAD, S.REGRIP_JUMP_RAD), float(As[i]), pull=False)
                if not ok or float(np.max(np.abs(y - x))) > S.REGRIP_JUMP_RAD:
                    break
                got[float(As[i])] = x = y
        a = sorted(got)
        return np.array(a), np.array([got[k] for k in a]), max(lo, a[0]), min(hi, a[-1])

    def solve(self, x, ang, iters=S.PLAN_ITERS, pull=True):
        pr, Rr = self.pose(ang)
        ses, q = self.ses, self.q
        for it in range(iters):
            q.update(zip(self.joints, map(float, x)))
            pm, Rm, T, F = ses._model_pose(q, self.side, self.task.local)
            dp, dw = pr - pm, KM.rotvec(Rr @ Rm.T)
            if it > 0 and float(np.linalg.norm(dp)) < S.PLAN_POS_M and math.degrees(float(np.linalg.norm(dw))) < S.PLAN_ROT_DEG:
                return x, True
            R, p = T[ses.palm[self.side]]
            Jc = ses.K.jac(F, ses.palm[self.side], p + R @ self.task.local, self.joints)
            J = np.vstack([ses.RAc @ Jc[:3], ses.RAc @ Jc[3:]])
            dq = ses._solve(J, np.concatenate([dp, dw]), self.w, 0.004, np.maximum(self.lo - x, -0.2), np.minimum(self.hi - x, 0.2),
                            null=_pull(x, self.lo, self.hi) if pull else None)
            x = np.clip(x + dq, self.lo, self.hi)
        return x, False

    def march(self, x, sign, most):
        """Joint angles at even steps (PLAN_STEP_DEG or a little less) along the arc from x at angle 0: -> (angles, joints) up to the first point not reached."""
        n = max(1, int(math.ceil(most / math.radians(S.PLAN_STEP_DEG))))
        A, Q = [0.0], [x.copy()]
        for i in range(1, n + 1):
            a = sign * most * i / n
            y, ok = self.solve(Q[-1].copy(), a)
            if not ok or float(np.max(np.abs(y - Q[-1]))) > S.REGRIP_JUMP_RAD:
                break
            A.append(a)
            Q.append(y)
        return A, Q

    def swivel(self, x1, m=16):
        """A joint path from x0 to x1 that keeps the hand where it is; None when the model finds none."""
        Q, x = [self.x0.copy()], self.x0.copy()
        for i in range(1, m + 1):
            y, ok = self.solve(x + (x1 - x) / (m - i + 1), 0.0, pull=False)
            if not ok or float(np.max(np.abs(y - x))) > S.REGRIP_JUMP_RAD:
                return None
            Q.append(y)
            x = y
        return np.array(Q) if float(np.max(np.abs(x - x1))) < 0.15 else None

    def starts(self):
        mir = np.array([1.0, 1, 1, 1, 1, 1, 1]) if self.side == "left" else np.array([1.0, -1, -1, 1, -1, 1, -1])
        return [self.x0] + [np.array(s) * mir for s in S.REGRIP_ARM_SEEDS]

    def best(self, sign, need, far=None):
        """(angles, joints, swivel path or None): the arm posture whose arc is longest (enough for `need` at once: the first such).  far: reckoned this far (a turn that may go past `need`)."""
        most = min(far or need, 2 * math.pi) + math.radians(S.PLAN_STEP_DEG)
        out = None
        for k, s0 in enumerate(self.starts()):
            path = None
            if k:
                x, ok = self.solve(np.clip(s0, self.lo, self.hi), 0.0, iters=60)
                if not ok or any(float(np.max(np.abs(x - y))) < 0.1 for y in seen):
                    continue
                path = self.swivel(x)
                if path is None:
                    continue
            else:
                x, ok = self.solve(self.x0.copy(), 0.0)
                if not ok:
                    x = self.x0.copy()
                seen = []
            seen.append(x)
            Af, Qf = self.march(x, sign, most)
            Ab, Qb = self.march(x, -sign, min(most, 2 * math.pi - abs(Af[-1])))
            A, Q = np.array(Ab[::-1] + Af[1:]), np.array(Qb[::-1] + Qf[1:])
            reach = abs(A[-1] - A[0])
            if out is None or reach > out[0] + math.radians(5.0):
                out = (reach, A, Q, path)
            if abs(Af[-1]) >= need - 1e-9:
                out = (reach, A, Q, path)
                break
        return out[1:]


def arc_path(ses, side, task, axis, centre, ang):
    """For a plain turn whose straight solution (the elbow kept) ends early: the same arc with the elbow giving way.  -> (Q, share of ang)"""
    arc = _Arc(ses, side, task, axis, centre)
    A, Q = arc.march(arc.x0.copy(), 1.0 if ang >= 0 else -1.0, abs(ang))
    return np.array(Q), abs(A[-1]) / max(1e-9, abs(ang))


def _stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, free=None, down=None, ticks=1.0, upright=None):
    """The hand carried from angle a to angle b of the arc along the solved joints.  -> (outcome, angle reached measured from the start)
    free (turn_to_free.py): it ends where the thread of the cap lets go.  down (turn_follows.py): with the cap in the grip the arc goes down with it."""
    lo, hi = min(a, b), max(a, b)
    o = np.argsort(A)                                            # a clockwise arc is solved from its high end down: always by angle, or the hand runs
    inner = [i for i in o if lo + 1e-6 < A[i] < hi - 1e-6]       # to the far end, back and forth again with the grip closed (12-22: every recap did)
    th = np.array([a] + [A[i] for i in (inner if b > a else inner[::-1])] + [b])
    P = np.stack([np.interp(th, A[o], Q[o, j]) for j in range(Q.shape[1])], axis=1)
    if getattr(arc, "dz", 0.0) != 0.0 or getattr(arc, "moved", False):                                            # the same arc, that much lower: the joints for it, or the hand would start each stroke at the old height
        for i in range(1, len(th)):
            P[i] = arc.solve(P[i].copy(), float(th[i]), pull=False)[0]
    P[0] = [ses.tgt[ses.J[n]] for n in arc.joints]
    places = len(th)
    if OA.on():                                                  # HOST2_TURN_ON_ARC: between two places a swinging elbow took the hand up to 5 mm off the arc
        th, P = OA.fill(arc, th, P)
    idx = np.arange(len(th))
    st = {"at": a, "R": ses.hand_pose(arc.side)[1], "held": 0.0}

    def ref(_t, s):
        return arc.pose(float(np.interp(s * (len(th) - 1), idx, th)))

    def tick(k, s):
        p, R = ses.hand_pose(arc.side)
        d = KM.step_about(R @ st["R"].T, arc.axis)
        st["at"], st["R"] = st["at"] + d, R
        if watch_turn is not None and has(ses, arc.side) == watch_turn:
            st["held"] += d
        if free is not None and free.gone():
            return ("stopped", *getattr(free, "END", ("thread_let_go", "the thread let go of the cap")))
        if down is not None and watch_turn is not None:
            arc.dz = down.tick(lambda: ses.ext_force(arc.side, watch_turn)[2])
        if upright is not None and has(ses, arc.side) == watch_turn:          # (only what the hand still has)
            arc.off = upright.tick(ses.turn_centre(arc.side, watch_turn))
            if isinstance(upright, SU.Keep):                      # no further ahead than the arm follows
                arc.off = upright.as_far_as(arc, down, p, st["at"])
            d = upright.leans(st["held"]) if isinstance(upright, SU.Keep) else LG.leans(lambda: _up_of(ses, watch_turn), upright.up0, st["held"])               # (value 4)
            if d is not None:
                st["leans"] = d
                return ("stopped", LG.LEANS, f"it leans {d:.0f} deg")
        pr, _ = ref(None, s)
        if float(np.linalg.norm(p - pr)) > S.TURN_ARC_TOL_M:
            return ("stopped", "no_progress", f"the hand is more than {S.TURN_ARC_TOL_M * 1000:.0f} mm off the arc")
        if abs(math.degrees(float(np.interp(s * (len(th) - 1), idx, th)) - st["at"])) > S.TURN_LAG_DEG:
            return ("stopped", "no_progress", f"the hand is more than {S.TURN_LAG_DEG:.0f} deg behind the turn")
        return None

    n = max(ticks, math.degrees(abs(b - a)) / (speed * ses.dt))
    if len(th) != places:                                        # every piece takes the same time: what was put in takes longer, the rest is no faster than it was
        n *= (len(th) - 1) / max(1, places - 1)
    cum = ses._timing([], arc.joints, P, (1.0, 1.0), min_total=n)
    out = ses._servo("turn", [arc.task], arc.joints, int(cum[-1]) + S.REGRIP_EXTRA_STEPS, watch=getattr(arc, "watch", (arc.side,)), path=P, ref_fn=ref, on_tick=tick, n_path=cum)
    if "leans" in st:
        out = dict(out, leans=st["leans"])
    return out, st["at"], st["held"]


def _settle(ses, arc, at, down) -> int:
    """(turn_follows.py): the hand has closed on a cap; before it turns it goes down until the cap sits on its thread.  -> physics steps"""
    x = np.array([ses.tgt[ses.J[n]] for n in arc.joints])

    def tick(k, s):
        arc.dz = down.tick(lambda: ses.ext_force(arc.side, down.cap)[2])
        return ("reached", None, "") if down.sits else None

    return ses._servo("turn", [arc.task], arc.joints, TD.SETTLE_STEPS, watch=getattr(arc, "watch", (arc.side,)), path=np.stack([x, x]), ref_fn=lambda _t, _s: arc.pose(at), on_tick=tick, n_path=TD.SETTLE_STEPS)["steps"]


RISE_PIECES = 6                                                  # ours (24 Dec): 18 mm in one go land on other joints, over REGRIP_JUMP_RAD away, in 7 of 110 places; 3 mm at a time in none


def _up_of(ses, name) -> np.ndarray:
    """The upright axis of a thing (action frame), measured, as Session.obj_com its middle"""
    from .session import _np
    q = _np(ses.rv_obj.get_transforms()).reshape(-1, 7).astype(float)[ses._rperm][ses.obj_names.index(name)][3:7]
    return ses.RA.T @ KM.quat_to_mat(q)[:, 2]


def _joints_at(A, Q, at):
    """The arc's own joints at the angle `at`"""
    o = np.argsort(A)
    return np.array([np.interp(at, np.asarray(A)[o], np.asarray(Q)[o, j]) for j in range(np.shape(Q)[1])])


def _above(ses, arc, A, Q, a, b):
    """HOST2_TURN_LETS_GO=2: the joints of the raised arc from a to b, each place solved from the one before and the way the lower arc's joints go between the two.  Solved from the lower arc's
    joints, 18 mm in one go, some places landed on another elbow: the open hand left its arc by 30 mm on the way back (15 mL tube, the sixth swing).  -> (angles, joints); None: it does not go up there"""
    lo, hi = min(a, b), max(a, b)
    th = [a] + sorted((float(x) for x in A if lo + 1e-6 < x < hi - 1e-6), reverse=b < a) + [b]
    X, was = [np.array([ses.tgt[ses.J[n]] for n in arc.joints], float)], _joints_at(A, Q, a)
    for x in th[1:]:
        q = _joints_at(A, Q, x)
        y, ok = arc.solve(X[-1] + q - was, x, pull=False)
        if not ok or float(np.max(np.abs(y - X[-1] - (q - was)))) > ASTRAY_UP_RAD:
            return None
        X.append(y)
        was = q
    return None if float(np.max(np.abs(X[-1] - was))) > S.REGRIP_JUMP_RAD else (np.array(th), np.array(X))


ASTRAY_UP_RAD = 0.30                                             # 24 Dec, 290 whole returns: near its stretch the raised arm needs up to 0.25 rad more elbow in 4 deg than the low one; another elbow: 0.44
CARRY_RADS = 2.0                                                 # ours: no joint faster than this on the way up and down


def _carry(ses, arc, at, speed_ms, turned=0.0, dz0=0.0, to=None):
    """HOST2_TURN_LETS_GO=2: the hand straight from where it is to the arc's place at `at` (the arc was raised or lowered: it was dz0 high), turning by `turned` on the way.
    to: the joints it is to end with (the lower arc's own, which the next stroke goes on from).  -> the outcome; None: the arm does not reach it, nothing moved"""
    x0 = np.array([ses.tgt[ses.J[n]] for n in arc.joints])
    P, dz, astray = [x0], arc.dz, ASTRAY_UP_RAD + 2.0 * abs(turned) / RISE_PIECES
    for i in range(1, RISE_PIECES + 1):
        u = i / RISE_PIECES
        arc.dz = dz0 + u * (dz - dz0)
        g = P[-1] if to is None else x0 + u * (np.asarray(to, float) - x0)
        x, ok = arc.solve(g.copy(), at - (1.0 - u) * turned, pull=False)
        if not ok or float(np.max(np.abs(x - g))) > astray:
            arc.dz = dz
            return None
        P.append(x)
    arc.dz = dz
    pa, _R = ses.hand_pose(arc.side)
    pb, Rb = arc.pose(at)
    n = max(1.0, float(np.linalg.norm(pb - pa)) / (speed_ms * ses.dt), abs(math.degrees(turned)) / (S.REGRIP_BACK_DEGS * ses.dt),
            RISE_PIECES * float(np.max(np.abs(np.diff(np.stack(P), axis=0)))) / (CARRY_RADS * ses.dt))
    return ses._servo("turn", [arc.task], arc.joints, int(n) + S.REGRIP_EXTRA_STEPS, watch=getattr(arc, "watch", (arc.side,)), path=np.stack(P), ref_fn=lambda _t, s: (pa + s * (pb - pa), KM.rot_axis(arc.axis, -(1.0 - s) * turned) @ Rb), n_path=n)


def _down(ses, arc, A, Q, at, up):
    """The open hand from the raised arc down to the arc at `at`: onto the arc's own joints there, or, where that is no straight way for the arm, by the nearest joints from where it is.  -> _carry's"""
    o = _carry(ses, arc, at, LG.RISE_MS, dz0=up, to=_joints_at(A, Q, at))
    return _carry(ses, arc, at, LG.RISE_MS, dz0=up) if o is None else o


def _up(ses, arc, at, back, sign):
    """The open hand up to the raised arc: straight up, or, where the arm's reach ends (a stroke ends at the end of a joint), up while it already swings back by 10, 20 or 30 deg, no further than `back`.
    -> (the outcome, the angle it is at); (None, at): nothing moved"""
    R0 = ses.hand_pose(arc.side)[1]
    for d in (0.0, 10.0, 20.0, 30.0):
        to = at - sign * math.radians(d)
        if sign * (to - back) < -1e-6:
            break
        o = _carry(ses, arc, to, LG.RISE_MS, to - at)
        if o is not None:
            return o, to if o["status"] == "reached" else at + KM.step_about(ses.hand_pose(arc.side)[1] @ R0.T, arc.axis)
    return None, at


def _over_words(ses, arc, at) -> str:
    """Of an open hand whose call ends before it has come down round the cap again: how far over its grip it stands.  "" at its height"""
    was, arc.dz = arc.dz, 0.0
    up = 1e3 * float(ses.hand_pose(arc.side)[0][2] - arc.pose(at)[0][2])
    arc.dz = was
    return "" if up < 3.0 else f"; the open hand stands {up:.0f} mm over the height it gripped at"


def _not_down(ses, arc, at, o) -> tuple:
    """(reason, words) of a call that ends with the open hand on its way down round the cap; o: that motion's outcome, None: no way for the arm"""
    return ("no_progress" if o is None else o.get("reason"), "bringing the open hand down over the cap again: " + ("out of the arm's reach" if o is None else str(o.get("message") or "")) + _over_words(ses, arc, at))


def _clear(ses, arc, A, Q, a, b, speed):
    """The open hand from angle a to b, the joints straight to the arc's own ones at b (not through the arc's places between: next to a, these lie in what was met).  -> (reached?, angle, steps)"""
    o = np.argsort(A)
    q = np.array([np.interp(b, A[o], Q[o, j]) for j in range(Q.shape[1])])
    r, at, _h = _stretch(ses, arc, np.array([a, b]), np.stack([q, q]), a, b, speed)
    return r["status"] == "reached", at, r["steps"]


def turn(ses, a, task_cls):
    side, axis = a["hand"], np.array(a["axis"], float)
    total = math.radians(a["angle_deg"])
    sign = 1.0 if total >= 0 else -1.0
    closed = {n: float(ses.tgt[ses.J[n]]) for f in S.FINGERS.values() for n in (f"{side}_hand_{x}_joint" for x in f)}
    way = {n: (S.CURL_SIGN[side][S.FINGER_ORDER.index(j)] if j in ("thumb_1", "index_0", "middle_0") else 0.0)      # +: this way closes the finger
           for j in S.FINGER_ORDER for n in (f"{side}_hand_{j}_joint",)}
    before = dict(closed)

    def tighten(closed, thing, feel=None):
        """Close on, 2 mm at the pads at a time, until the hand grips (thing: that thing; None: anything).  The same finger places hold a little
        less or nothing when the thing or the arm stands a millimetre elsewhere.  -> (finger targets, steps)"""
        n = 0
        most, step_rad = OTH.tighten(ses, side, thing, S)        # (HOST2_CAP_OTHER_HAND: a cap at the mouth of a vessel in the other hand: smaller steps; else REGRIP_TIGHTEN_MAX, _RAD)
        for _ in range(most):
            g = has(ses, side)
            if g is not None and thing in (None, g):
                break
            closed = {k: float(np.clip(v + step_rad * way[k], ses.lo[ses.J[k]], ses.hi[ses.J[k]])) for k, v in closed.items()}
            o = ses._run_fingers("turn", side, closed)
            n += o["steps"]
            if feel is not None and feel.saw(o):                 # HOST2_SCREW_UPRIGHT it pushes the vessel over
                break
        return closed, n

    def shut(closed):
        """One closing of the hand that has swung back -> (finger targets, steps, the outcome that pushed the vessel over or None)"""
        # with HOST2_CLOSE_AT_TOUCH=1 the closing of every stroke feels too: a digit that meets the cap waits for the other (a 100 ml bottle was pushed over in the 4th grip)
        with SU.Feel(ses, held, down, FELT, side) as feel:             # (HOST2_SCREW_UPRIGHT); off: nothing is felt, as before
            o = ses._run_fingers("turn", side, closed, rate=rate, **({"close_to_stop": True, "shape": shape} if getattr(ses, "AT_TOUCH", False) and shape in S.GRIP_AT_PADS_SHAPES else {}))
            if feel.saw(o):
                return closed, o["steps"], feel.pushed
            more, n_ = tighten(closed, held, feel)
            return more, o["steps"] + n_, feel.pushed

    steps = 0
    if has(ses, side) is None and any(f > 0.05 for f in ses.finger_force(side).values()):
        closed, steps = tighten(closed, None)
    held = has(ses, side)
    other = OTH.has_it(ses, side, held, S.HOLD_FINGER_N)            # HOST2_CAP_OTHER_HAND: the other hand's fingers have the vessel of this cap
    if held is None:
        if steps:                                                # nothing there after all: the fingers back where the caller had them
            ses._run_fingers("turn", side, before)
        return ses._refuse("turn", "NOT_GRIPPING", f"turn with regrip goes on with what the {side} hand grips, and it grips nothing now (thumb and one "
                           "more finger pressing on one thing)")
    p0, R0 = ses.hand_pose(side)
    c = np.array(a["center"], float) if "center" in a else ses.turn_centre(side, held)
    task = task_cls(side, ses.grasp_local, p0, R0, p0.copy(), R0.copy())
    arc = _Arc(ses, side, task, axis, c)
    # HOST2_TURN_TO_FREE: a cap on its thread that is asked all it still needs: until the thread lets go, and no further.  None: what was asked, as before
    free = TF.begin(ses, held, sign * float(axis[2]) / float(np.linalg.norm(axis)), abs(total))
    shut_at = TC.begin(ses, side, held, sign * float(axis[2]) / float(np.linalg.norm(axis)), S.HOLD_FINGER_N) if free is None else None      # 12-25 (HOST2_TURN_TO_CLOSED): the vessel in the other hand: it ends where the thread is closed
    A, Q, path = arc.best(sign, abs(total), **({} if free is None else {"far": free.most}))
    if RT.on():                                                  # HOST2_REGRIP_TRUNK: next to no arc with the arm alone: column, lean and waist help, as in a plain turn
        arc, (A, Q, path) = RT.longer(ses, side, task, axis, c, (arc, (A, Q, path)), sign, abs(total), None if free is None else free.most)
    lo, hi = float(min(A)), float(max(A))                        # how far the arc goes each way, narrowed by what the hand meets
    reach = (round(math.degrees(lo), 1), round(math.degrees(hi), 1))
    tol = least(abs(total))[1]
    if hi - lo < least(abs(total))[0]:
        return ses._refuse("turn", "IK_UNREACHABLE", f"the {side} arm's joints allow only {math.degrees(hi - lo):.0f} deg of turning about that axis from this pose",
                           reachable_deg=round(math.degrees(hi - lo), 1))
    at, done, grips, log, last, ended = 0.0, 0.0, 1, [], None, None
    opened = dict(closed)
    for j in ("thumb_1", "index_0", "middle_0"):
        n = f"{side}_hand_{j}_joint"
        k = S.CURL_SIGN[side][S.FINGER_ORDER.index(j)]
        opened[n] = float(np.clip(min(k * closed[n], k * ses.q[ses.J[n]]) - S.REGRIP_OPEN_RAD, *sorted((k * ses.lo[ses.J[n]], k * ses.hi[ses.J[n]])))) * k
    shape = ses.shape.get(side)
    rate = None
    if shape in S.REGRIP_SMALL_SHAPES:                           # a small light thing between two fingertips: both tips open and close along the shape's own
        opened.update(S.shape_joint_q(side, shape, S.aperture_to_t(shape, ses.opening(side) + S.REGRIP_OPEN_M)))   # curve (they arrive together), slowly
        rate = S.REGRIP_SMALL_RADS
    lets = LG.on(shape, held) and LG.falls(ses, side, shape, held) and not LG.goes_on(shape, held, sign * float(axis[2]))             # HOST2_TURN_LETS_GO: let go where it stands, taken again where it stands
    middle = LG.Middle(arc, ses.turn_centre(side, held)) if lets else None
    begin = (arc.p0.copy(), np.array(arc.c, float), np.asarray(ses.turn_centre(side, held), float).copy(), np.asarray(ses.grip_centre(side), float).copy()) if other else None      # (only for a cap whose vessel the other hand has)
    wide0 = ses.opening(side) if other else None
    lets = lets and GA.near(arc, middle.cap)                     # (a turn about another line than the cap's: as asked)
    upright = LG.upright(arc, middle.cap, ses.dt, shape) if lets and not other else None      # (HOST2_CAP_OTHER_HAND: the other hand keeps it, not this one's giving way)
    if upright is not None:
        upright.up0 = LG.stood(lambda: _up_of(ses, held), arc.axis)
    if path is not None:                                         # the elbow first, the hand where it is
        st = ses._timing([], arc.joints, path, (1.0, 1.0), joint_rate=S.REGRIP_SWIVEL_RADS)
        o = ses._servo("turn", [task], arc.joints, int(st[-1]) + S.REGRIP_EXTRA_STEPS, watch=arc.watch, path=path, ref_fn=lambda t, s: (p0, R0), n_path=st)
        steps += o["steps"]
        if o["status"] != "reached":
            arc.x0 = np.array([ses.tgt[ses.J[n]] for n in arc.joints])
            Af, Qf = arc.march(arc.x0, sign, min(abs(total) if free is None else free.most, 2 * math.pi))
            Ab, Qb = arc.march(arc.x0, -sign, 2 * math.pi - abs(Af[-1]))
            A, Q = np.array(Ab[::-1] + Af[1:]), np.array(Qb[::-1] + Qf[1:])
            lo, hi = float(min(A)), float(max(A))
    if other:                                  # (HOST2_CAP_OTHER_HAND)
        lo, hi = OTH.across(ses, side, arc, lo, hi)
    room = lambda: (hi - at) if sign > 0 else (at - lo)          # noqa: E731
    down = TD.begin(ses, side, held, sign * float(axis[2]) / float(np.linalg.norm(axis)))          # HOST2_TURN_FOLLOWS: None = as before
    mine = SU.mine(ses, held, down) and GA.near(arc, ses.turn_centre(side, held))                  # HOST2_SCREW_UPRIGHT: a cap going onto a vessel that stands free
    if mine and SU.part("stroke"):
        middle, upright = SU.Middle(arc, ses.turn_centre(side, held), (A, Q, lo, hi)), SU.keep(ses, arc, held, _up_of)
    rest = (lambda: abs(total) - done) if free is None else (lambda: free.rest(done))          # noqa: E731
    slip, tol = tol, tol if free is None else 1e-9
    missed, leant, askew, idle = 0, [], [], 0                     # askew: (HOST2_SCREW_UPRIGHT)
    full, cut = (A, Q, lo, hi), (lo, hi)

    def follow():
        """HOST2_CAP_OTHER_HAND: the open hand over the cap as it stands; -> physics steps"""
        nonlocal A, Q, lo, hi, full, cut
        full = (full[0], full[1], lo if lo != cut[0] else full[2], hi if hi != cut[1] else full[3])          # (what a stroke met since narrows it for good)
        r = OTH.over(ses, side, arc, begin, at, ses.turn_centre(side, held), full, lambda n, t: _stretch(ses, arc, t[0], t[1], at, at, a["speed_deg_s"], ticks=float(n))[0]["steps"])
        if r is None:
            return 0
        n, A, Q, lo, hi = r
        cut = (lo, hi)
        return n
    if other and OTH.beside(arc, begin) > OTH.CENTRED_M:          # taken once more, the tips on both sides of the cap's middle
        steps += ses._run_fingers("turn", side, {n: float(ses.q[ses.J[n]]) for n in closed}, rate=rate)["steps"]
        if shape in S.REGRIP_SMALL_SHAPES:                       # (as between two strokes: the shape's own open place, 10 mm wider)
            opened = {**{n: float(ses.q[ses.J[n]]) for n in closed}, **S.shape_joint_q(side, shape, S.aperture_to_t(shape, wide0 + OTH.OPEN_M))}
        steps += ses._run_fingers("turn", side, opened, rate=rate)["steps"]
        steps += follow()
        closed, n_, _p = shut(closed)
        steps += n_
        if has(ses, side) != held:
            return ses._outcome("turn", "stopped", steps, reason="grip_lost", message=f"closing on the middle of the cap the {side} hand grips {has(ses, side) or 'nothing'}, not what it held", turned_deg=0.0, grips=1, holding=ses.gripped(side))
    while True:
        left = rest()
        if left <= tol:
            break
        go = min(left, max(0.0, room()))
        if go >= math.radians(S.REGRIP_MIN_STROKE_DEG) or go >= left - 1e-6:
            if down is not None:
                steps += _settle(ses, arc, at, down)
                A, Q, lo, hi = middle.round(arc, A, Q, at, lo, hi, ses.turn_centre(side, held)) if mine and SU.part("stroke") else arc.round_cap(A, Q, at, lo, hi, ses.turn_centre(side, held))
                go = min(go, max(0.0, room()))
            o, at1, h = _stretch(ses, arc, A, Q, at, at + sign * go, a["speed_deg_s"], watch_turn=held, **({} if free is None and shut_at is None else {"free": free or shut_at}), **({} if down is None else {"down": down}),
                                 **({} if upright is None or down is not None and not isinstance(upright, SU.Keep) else {"upright": upright}))
            steps += o["steps"]
            leaned = o.get("reason") == LG.LEANS                 # (value 4: nothing was met; it is let go, stands up and is taken again)
            if leaned:
                o = dict(o, status="reached", reason=None)
                (askew if getattr(upright, "skew", False) else leant).append((math.degrees(abs(h)), o["leans"]))
            got = sign * (at1 - at)
            log.append({"turned_deg": round(math.degrees(sign * got), 1), "gripped_deg": round(math.degrees(h), 1)})
            at, last = at1, o
            done += max(0.0, sign * h)
            if free is not None and free.gone():
                last = None                                      # (what ended the stroke is the thread, nothing that was met)
                break
            if shut_at is not None and shut_at.gone():
                last = None
                break
            if o["status"] != "reached":                         # met something or an end: the next strokes stay this side of it
                if sign > 0:
                    hi = at - math.radians(2.0)
                else:
                    lo = at + math.radians(2.0)
                if hi - lo < least(rest())[0]:
                    ended = (o.get("reason"), o.get("message"))
                    break
            if rest() <= tol:
                break
            if leaned:
                idle = idle + 1 if math.degrees(abs(h)) < S.REGRIP_TOL_DEG else 0
                if idle >= LG.LEAN_GRIPS:
                    ended = ("no_progress", f"held like this {'the cap stands askew' if getattr(upright, 'skew', False) else 'it leans'} as soon as the hand has closed: {LG.LEAN_GRIPS} grips in a row turned the cap by less than {S.REGRIP_TOL_DEG:g} deg each")
                    break
            else:
                idle = 0
            missed = 0 if leaned else missed + 1 if sign * h < (min(slip, 0.5 * go) if last_degrees() or free is not None else slip) else 0
            if missed and not (missed == 1 and (down is None and GA.on(held) or mine) and GA.near(arc, ses.turn_centre(side, held))):      # (HOST2_GRIP_AGAIN: the first time the hand opens, goes back and closes again)
                ended = ("no_progress", lost_words(has(ses, side) == held, got, sign * h) + str(o.get("message") or ""))
                break
            if free is not None and o["status"] == "reached" and not leaned and go >= left - 1e-6 and room() >= least(rest())[0]:
                continue                                         # all that was asked is turned, the thread still holds and the arm goes further: on in this grip
        if grips >= S.REGRIP_GRIPS_MAX:
            ended = ("no_progress", f"{grips} grips" if free is None else f"{grips} grips are the most of one call, the thread still holds the cap")
            break
        if falls(ses, side, held, ses.holding(side) if keeps() else None):
            ended = kept_words(side, held, last)
            break
        if free is not None and hi - lo < least(rest())[0]:      # no stroke is left between what was met and the arm's end
            ended = none_left(last, side)
            break
        if lets and down is None:
            now, w = {n: float(ses.q[ses.J[n]]) for n in closed}, ses.opening(side)
            steps += ses._run_fingers("turn", side, now, rate=rate)["steps"]
            at_, wide_ = (S.shape_joint_q(side, shape, S.aperture_to_t(shape, v)) for v in (w, w + S.REGRIP_OPEN_M))
            opened = LG.opened(now, at_, wide_, lambda n: (float(ses.lo[ses.J[n]]), float(ses.hi[ses.J[n]])))
            if other:                                            # HOST2_CAP_OTHER_HAND the shape's own open place, less wide: from where the fingers press, 16 mm wider, the thumb came nearer and pushed the vessel out of the other hand
                opened = {**now, **S.shape_joint_q(side, shape, S.aperture_to_t(shape, wide0 + OTH.OPEN_M))}
        if mine:                                                 # HOST2_SCREW_UPRIGHT first the press off, where the digits stand; then apart, slowly: the vessel leans on them and is not to be flung
            steps += ses._run_fingers("turn", side, {n: float(ses.q[ses.J[n]]) for n in closed}, rate=rate)["steps"]
        o = ses._run_fingers("turn", side, opened, rate=SU.SLOW * S.FINGER_RATE_RADS if mine and rate is None else rate)    # open, swing back, close
        steps += o["steps"]
        if lets and down is None:
            if has(ses, side) == held:                           # (HOST2_THING_FELT put the fingers back onto it: once more, from where it stands now)
                steps += ses._run_fingers("turn", side, opened, rate=rate)["steps"]
            steps += LG.stands(ses, lambda: ses.turn_centre(side, held))
            up = 0.0
            if not other:                                        # (in the other hand it is not stood where it was let go: the hand goes back to where the cap was when the turn began, else a lean grows from grip to grip)
                if LG.rises(shape):                                  # (value 2): the open hand up and off the cap before it swings
                    arc.dz = LG.RISE_M
                    o, at = _up(ses, arc, at, lo if sign > 0 else hi, sign)
                    if o is not None:
                        up = LG.RISE_M
                        steps += o["steps"] + LG.stands(ses, lambda: ses.turn_centre(side, held))          # (what leaned on a digit stands up only now)
                    arc.dz = 0.0
                arc.off = None
                x0 = _joints_at(A, Q, at) if up else [ses.tgt[ses.J[n]] for n in arc.joints]                   # up there: from the low arc's own joints (from the raised ones it took up an elbow swing at every stroke)
                A, Q, lo, hi, _n = middle.over(arc, A, Q, at, lo, hi, ses.turn_centre(side, held), x0, S.REGRIP_JUMP_RAD)
        if mine:                                                 # the vessel has stood up again before anything is measured or closed
            if has(ses, side) == held:                           # (HOST2_THING_FELT put the fingers back onto it: once more, or the hand would swing back with the cap and screw it open)
                steps += ses._run_fingers("turn", side, opened, rate=rate)["steps"]
            steps += LG.stands(ses, lambda: ses.turn_centre(side, held))
        if down is not None:
            arc.dz = down.between()
        if mine and SU.part("stroke"):
            arc.off = None
            A, Q, lo, hi, _n = middle.over(arc, A, Q, at, lo, hi, ses.turn_centre(side, held), [ses.tgt[ses.J[n]] for n in arc.joints], S.REGRIP_JUMP_RAD)
        if other:                              # HOST2_CAP_OTHER_HAND: over the cap before the open hand swings round it
            steps += follow()
        need = rest() + math.radians(3.0)                        # no further back than the rest needs
        back = max(lo, hi - need) if sign > 0 else min(hi, lo + need)
        Au, Qu = A, Q
        if lets and down is None and up:                         # (value 2) the swing up there
            arc.dz = up
            r = _above(ses, arc, A, Q, at, back)
            if r is not None:
                Au, Qu = r
            else:                                                # not without another elbow: down again, and back at its height as with value 1
                arc.dz = 0.0
                o = _down(ses, arc, A, Q, at, up)
                steps += 0 if o is None else o["steps"]
                if o is None or o["status"] != "reached":
                    ended = _not_down(ses, arc, at, o)
                    break
        o, at1, _h = _stretch(ses, arc, Au, Qu, at, back, max(a["speed_deg_s"], S.REGRIP_BACK_DEGS))
        steps += o["steps"]
        at = at1
        if o["status"] != "reached":
            if sign > 0:
                lo = at + math.radians(2.0)
            else:
                hi = at - math.radians(2.0)
            if hi - lo < least(rest())[0]:
                ended = (o.get("reason"), "swinging the open hand back: " + str(o.get("message") or "") + (_over_words(ses, arc, at) if lets and arc.dz else ""))
                break
            if o.get("reason") == "contact":                     # HOST2_SWING_CLEAR: off what it met before the hand closes; 0 = where it stopped, as before
                at, n_ = SC.off(at, sign, lo, hi, lambda u, v: _clear(ses, arc, Au, Qu, u, v, a["speed_deg_s"]))
                steps += n_
                lo, hi = (max(lo, at), hi) if sign > 0 else (lo, min(hi, at))
                if hi - lo < least(rest())[0]:                   # off it no stroke is left
                    ended = (o.get("reason"), "swinging the open hand back: " + str(o.get("message") or "") + (_over_words(ses, arc, at) if lets and arc.dz else ""))
                    break
        if lets and down is None and up and arc.dz:              # (value 2) down round the cap again
            up, arc.dz = arc.dz, 0.0
            o = _down(ses, arc, A, Q, at, up)
            for _ in range(3):                                   # no way down at the far end of a long arc (left hand, -88 deg): on by 10 deg up there and down where the arm can; the arc begins there from now on
                on = at + sign * math.radians(10.0)
                if o is not None or sign * ((hi if sign > 0 else lo) - on) < least(rest())[0]:
                    break
                arc.dz = up
                o, at, _h = _stretch(ses, arc, Au, Qu, at, on, max(a["speed_deg_s"], S.REGRIP_BACK_DEGS))
                steps += o["steps"]
                arc.dz = 0.0
                if o["status"] == "reached":
                    lo, hi = (max(lo, at), hi) if sign > 0 else (lo, min(hi, at))
                    o = _down(ses, arc, A, Q, at, up)
            steps += 0 if o is None else o["steps"]
            if o is None or o["status"] != "reached":
                ended = _not_down(ses, arc, at, o)
                break
        if other:                                                # HOST2_CAP_OTHER_HAND where the turn began, not some mm beside it: the arm's own error at the far end of the swing pushed the vessel out of the other hand
            steps += follow()
        if upright is not None:                                  # (value 3) where the cap stands right before the fingers close is where it is kept
            upright = SU.keep(ses, arc, held, _up_of, ses.turn_centre(side, held)) if mine else LG.Upright(arc.axis, ses.turn_centre(side, held), ses.dt, _up_of(ses, held) if LG.value() == "4" else None)
        first = closed
        closed, n_, pushed = shut(closed)
        steps += n_
        grips += 1
        if mine and SU.part("closing") and has(ses, side) != held:                 # once more, over the cap as it stands now, the vessel upright again
            closed = first
            steps += ses._run_fingers("turn", side, opened, rate=rate)["steps"] + LG.stands(ses, lambda: ses.turn_centre(side, held))
            n_ = GA.carry(arc, ses.turn_centre(side, held), ses.dt)
            if n_ is not None:
                arc.off = None
                o, at, _h = _stretch(ses, arc, A, Q, at, at, a["speed_deg_s"], ticks=float(n_))
                steps += o["steps"]
                if upright is not None:
                    upright = SU.keep(ses, arc, held, _up_of, ses.turn_centre(side, held))
                closed, n_, again = shut(closed)
                steps += n_
                pushed = again or pushed
            if has(ses, side) != held:                           # it leaves the vessel standing, the hand open
                steps += ses._run_fingers("turn", side, opened, rate=rate)["steps"]
                ended = ("grip_lost", SU.words(side, held, pushed) if pushed else f"closing again the {side} hand grips nothing, not what it held; the fingers went back open")
                break
        if has(ses, side) != held and down is None and GA.on(held) and GA.near(arc, ses.turn_centre(side, held)):      # HOST2_GRIP_AGAIN: once more, over the cap as it stands now
            closed = first                                       # (what closed on nothing went deeper: not kept)
            steps += ses._run_fingers("turn", side, opened, rate=rate)["steps"]
            n_ = GA.carry(arc, ses.turn_centre(side, held), ses.dt)
            if n_ is not None:
                o, at, _h = _stretch(ses, arc, A, Q, at, at, a["speed_deg_s"], ticks=float(n_))
                steps += o["steps"]
                if upright is not None:
                    upright = LG.Upright(arc.axis, ses.turn_centre(side, held), ses.dt, _up_of(ses, held) if LG.value() == "4" else None)
                o = ses._run_fingers("turn", side, closed, rate=rate, **({"close_to_stop": True, "shape": shape} if getattr(ses, "AT_TOUCH", False) and shape in S.GRIP_AT_PADS_SHAPES else {}))
                steps += o["steps"]
                closed, n_ = tighten(closed, held)
                steps += n_
        if has(ses, side) != held:
            ended = ("grip_lost", f"closing again the {side} hand grips {has(ses, side) or 'nothing'}, not what it held")
            break
    extra = dict(turned_deg=round(math.degrees(sign * done), 1), commanded_deg=a["angle_deg"], grips=grips, strokes=log[-12:], arc_deg=list(reach),
                 holding=ses.gripped(side), **({} if free is None else free.said()), **({} if shut_at is None else shut_at.said()))
    if told() and 0 < reach[1] - reach[0] < abs(a["angle_deg"]):   # (the arc was reckoned to its ends, not only as far as was asked)
        extra["turn_a_grip_deg"] = round(reach[1] - reach[0])
    if RT.on():                                                  # and what column, lean and waist did in it
        extra.update(RT.went(ses, arc, A, Q, reach))
    if last is not None:
        extra.update({k: last[k] for k in ("contact_by", "contact_on", "contact_with", "contact_force_n") if k in last and last["status"] != "reached"})
    if ended is None:
        return ses._outcome("turn", "reached", steps, message=f"turned {math.degrees(sign * done):.0f} deg in {grips} grips (commanded {a['angle_deg']:g})" + LG.lean_words(held, leant) + SU.skew_words(held, askew), **extra)
    return ses._outcome("turn", "stopped", steps, reason=ended[0] or "no_progress",
                        message=f"{ended[1]}; turned {math.degrees(sign * done):.0f} of {a['angle_deg']:g} deg in {grips} grips" + LG.lean_words(held, leant) + SU.skew_words(held, askew), **extra)
