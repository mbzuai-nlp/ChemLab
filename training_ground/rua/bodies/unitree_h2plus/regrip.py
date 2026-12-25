"""turn(..., regrip=True) on this body: turn what the hand grips by more than one grip's reach.

The meaning, the refusals and the outcome are those of rua/bodies/unitree_g1d_dex3/regrip.py (caps): turn as far as the arm goes, open the fingers,
swing the open hand back round the same axis, close again, go on.  Nothing new is driven: a stretch is the session's own servo (its speeds, its
contact rule), an opening or closing its own finger motion.  Before anything moves the arc is solved on the robot model, each way, with the arm alone
(the waist and the other arm stay, whatever the other hand holds); what the room does to the arc is found by touching it: a stretch that meets
something ends there and the next strokes stay inside.  The body does not know what it turns: no thread, no count, no object is asked."""
from __future__ import annotations

import math

import numpy as np

from rua.bodies.unitree_g1d_dex3.regrip import as_asked, closes, falls, keeps, kept_words, last_degrees, lost_words, none_left, told  # noqa: F401 - the switches are one for both bodies
from rua.host2 import swing_clear as SC, turn_follows as TD, turn_to_free as TF

from . import close_on as CO, spec as S


def room(ses, side):
    """How far (deg) this hand can turn the cap it grips in one grip from where it stands (as on the G1-D: regrip.py room there); None: no cap on its vessel in it."""
    from . import around as AW

    cap = ses.gripped[side]
    if not str(cap or "").endswith("_cap") or cap not in ses.objects or cap[:-4] not in ses.objects or not AW._cap_sits(ses, cap[:-4]):
        return None
    key = (cap, *(round(float(q), 2) for q in ses.q_cmd))
    was = getattr(ses, "_turn_room", {}).get(side)
    if was is None or was[0] != key:
        lo, hi, _path = _Arc(ses, side, as_asked(ses._obj_pose_b(cap)[1][:, 2], np.array([0.0, 0.0, 1.0])), ses.grip_centre(side)).best(1.0, 2 * math.pi)
        was = (key, round(math.degrees(hi - lo)), max(0, round(math.degrees(-lo))))
        ses._turn_room = {**getattr(ses, "_turn_room", {}), side: was}
    return was[1]


class _Arc:
    """How far this arm carries the hand round an axis from where it is (robot model, joints alone)."""

    def __init__(self, ses, side, axis, centre):
        from . import session as SM
        self.ses, self.side, self.axis, self.c, self.SM = ses, side, axis, centre, SM
        self.p0, R0 = ses._hand_meas(side)
        self.H0, self.dofs = R0 @ SM.R_REF.T, list(ses.arm[side])
        self.ids = [ses.idx[n] for n in self.dofs]

    dz = 0.0                                                     # m lower (rua/host2/turn_follows.py): the whole arc, in the action frame's z

    def pose(self, ang):
        Rs = self.SM.rot_axis(self.axis, ang)
        p = self.c + Rs @ (self.p0 - self.c)
        return (p if self.dz == 0.0 else p + np.array([0.0, 0.0, self.dz])), Rs @ self.H0

    def about(self, ang, c):
        """From its place at `ang` on the hand goes round c, the axis of the cap as it lies in the grip now (as the G1-D's _Arc.about; here the joints are solved as the hand goes, none have to be made anew)."""
        d = np.asarray(c, float) - self.c
        d = d - self.axis * float(d @ self.axis)
        if float(np.linalg.norm(d)) > 0.0005:
            Rs, c1 = self.SM.rot_axis(self.axis, ang), self.c + d
            p = self.c + Rs @ (self.p0 - self.c)
            self.p0, self.c = c1 + Rs.T @ (p - c1), c1

    def solve(self, q, ang, iters=14):
        SM, ses = self.SM, self.ses
        t = SM.Task(self.side, S.GRASP_POINT[self.side], lambda _s: self.pose(ang))
        ref = ses._refs([t], 1.0)
        q = q.copy()
        for _ in range(iters):
            for n, d in zip(self.dofs, ses._ik(q, [t], ref, self.dofs)):
                q[ses.idx[n]] += d
            p, R, _ = ses._hand_model(self.side, q, S.GRASP_POINT[self.side])
            if np.linalg.norm(ref[0][0] - p) <= S.IK_PLAN_TOL_M and math.degrees(float(np.linalg.norm(SM.log_R(ref[0][1] @ R.T)))) <= S.IK_PLAN_TOL_DEG:
                return q, True
        return q, False

    def march(self, q, sign, most):
        """-> [(angle, joints)] at steps of REGRIP_ARC_STEP_DEG up to `most` or the last one reached."""
        out, step = [(0.0, q.copy())], math.radians(S.REGRIP_ARC_STEP_DEG)
        while abs(out[-1][0]) < most - 1e-9:
            a = sign * min(most, abs(out[-1][0]) + step)
            y, ok = self.solve(out[-1][1], a)
            if not ok or float(np.max(np.abs(y - out[-1][1])[self.ids])) > S.REGRIP_JUMP_RAD:
                break
            out.append((a, y))
        return out

    def elbows(self, n=S.REGRIP_ELBOWS):
        """Other arm postures with the hand where it is: the elbow swung either way through the joints' free direction -> [[joints, ...] path]."""
        ses, out = self.ses, []
        for sg in (1.0, -1.0):
            q, path, last = ses.q_cmd.copy(), [ses.q_cmd.copy()], None
            for _ in range(n):
                p, _R, js = ses._hand_model(self.side, q, S.GRASP_POINT[self.side])
                J = np.zeros((6, len(self.dofs)))
                for name, a, o in js:
                    if name in self.dofs:
                        i = self.dofs.index(name)
                        J[:3, i], J[3:, i] = np.cross(a, p - o), a
                free = np.linalg.svd(J)[2][-1]
                free = free * sg if last is None else free * np.sign(float(free @ last) or 1.0)
                last = free
                q = q.copy()
                q[self.ids] = np.clip(q[self.ids] + S.REGRIP_ELBOW_RAD * free, ses.lim[self.ids, 0] + 0.05, ses.lim[self.ids, 1] - 0.05)
                q, ok = self.solve(q, 0.0)
                if not ok:
                    break
                path.append(q)
                out.append(list(path))
        return out

    def best(self, sign, need):
        """(lowest angle, highest angle, elbow path or None): the arm posture with the longest arc; the one it has, when that is enough at once."""
        most = min(need, 2 * math.pi)

        def reach(q):
            f = self.march(q, sign, most)
            b = self.march(q, -sign, 2 * math.pi - abs(f[-1][0])) if abs(f[-1][0]) < most - 1e-9 else [(0.0, q)]
            return min(f[-1][0], b[-1][0]), max(f[-1][0], b[-1][0])
        lo, hi = reach(self.ses.q_cmd)
        out = (lo, hi, None)
        if hi - lo >= min(most, math.radians(S.REGRIP_LONG_DEG)) - 1e-9:
            return out
        for path in self.elbows()[1::2]:
            l_, h_ = reach(path[-1])
            if h_ - l_ > out[1] - out[0] + math.radians(15.0):
                out = (l_, h_, path)
        return out


class _Sits(Exception):
    """The cap sits on its thread (settle)."""


def cap_centre(ses, cap) -> np.ndarray:
    """The cap's own middle (action frame)."""
    return ses._to_base(np.asarray(ses.objects[cap][0].data.root_com_pos_w[0].tolist(), float))


def settle(ses, arc, at, down) -> int:
    """(turn_follows.py; as the G1-D's _settle): the hand has closed on a cap; before it turns it goes down until the cap sits on its thread, up to 0.75 s.  -> control steps"""
    from . import session as SM

    st = {"k": 0}

    def each(k, _s):
        st["k"] = k
        arc.dz = down.tick(lambda: ses.fext[arc.side][2])
        if down.sits:
            raise _Sits
    n = TD.settle_ticks(ses)
    try:
        return ses._servo([SM.Task(arc.side, S.GRASP_POINT[arc.side], lambda _s: arc.pose(at))], arc.dofs, n, 1.0, n, each=each)[2]      # (a metre of "way": waiting is no lack of progress)
    except _Sits:
        return st["k"]


def turn(ses, a, t0) -> dict:
    from . import session as SM

    side, axis = a["hand"], np.array(a["axis"], float)
    axis = axis / np.linalg.norm(axis)
    total, sign = math.radians(abs(a["angle_deg"])), 1.0 if a["angle_deg"] >= 0 else -1.0
    shape = (ses.hand.get(side) or {}).get("shape")
    names = [f"{side}_{k}" for k in S.FINGER_LIMIT_RAD]
    closed = {n: float(ses.q_cmd[ses.idx[n]]) for n in names}
    known = shape in S.APERTURE_TABLE
    o_, c_ = (ses.shape_goal(side, shape, 0.0), ses.shape_goal(side, shape, 1.0)) if known else (ses.shape_goal(side, "open", 0.0), closed)
    way = {n: float(np.sign(c_[n] - o_[n])) if abs(c_[n] - o_[n]) > 0.05 else 0.0 for n in names}                       # +: this way closes the finger
    steps = 0

    def tighten(goal, thing):
        """Close on, a little at a time, until the hand grips (thing: that thing; None: anything): the same finger places hold less when the thing stands a
        millimetre elsewhere.  -> (finger targets, steps)"""
        n = 0
        for _ in range(S.REGRIP_TIGHTEN_MAX):
            g = ses.gripped[side]
            if g is not None and thing in (None, g):
                break
            goal = {k: float(np.clip(v + S.REGRIP_TIGHTEN_RAD * way[k], *ses.lim[ses.idx[k]])) for k, v in goal.items()}
            n += ses._drive_fingers(side, goal)[0]
        return goal, n

    def shut():
        """The hand closes for the next stroke.  12-23 (HOST2_CLOSE_AT_TOUCH, as the G1-D's since 12-22; until now not here): it feels: a digit that meets the cap waits for the other side, and with
        HOST2_CLOSE_ON the closing goes on until both press.  Before, the fingers went back to where they had been, whatever had moved (100 ml bottle, by hand: the second closing leant the cap 5.6 deg
        and shoved the bottle 2 mm, and the stroke ended after 1 deg, the thumb with 124 N on the cap)."""
        feel = bool(getattr(ses, "AT_TOUCH", False)) and known
        n = ses._drive_fingers(side, closed, speed=slow, **({"feel": True} if feel else {}))[0]
        more = CO.go(ses, side, shape, closed, ses.met) if feel and CO.on() else None
        return n + (more["steps"] if more else 0)

    before = dict(closed)
    things = getattr(ses, "onames", None)                    # something that can be held is there (12-22: round a cylinder's handwheel, which cannot, it closed on for 60 s before it refused)
    touches = any(ses._finger_contact(side).values()) and (things is None or any(
        np.linalg.norm(ses.mat[ses.cl[(side, f)], k].sum(0)) > S.TOUCH_N for k in range(len(things)) for f in S.FINGERS))
    if ses.gripped[side] is None and touches:
        closed, steps = tighten(closed, None)
    held = ses.gripped[side]
    if held is None:
        if steps:                                                # nothing there after all: the fingers back where the caller had them
            ses._drive_fingers(side, before)
        raise SM.Refused("NOT_GRIPPING", f"turn with regrip goes on with what the {side} hand grips, and it grips nothing now (thumb and one more finger pressing on one thing)")
    c = g = ses.grip_centre(side)                                # where the pads meet: the axis of what they hold
    if "center" in a:
        c = np.array(a["center"], float)
        d = (g - c) - float((g - c) @ axis) * axis
        if float(np.linalg.norm(d)) <= S.REGRIP_CENTRE_M:        # the held thing's own axis was meant: about where it is held, so that the open hand swings
            c = c + d                                            # back round the thing and not round a point beside it (a light bottle fell over)
    arc = _Arc(ses, side, axis, c)
    # HOST2_TURN_TO_FREE: as the G1-D's: a cap on its thread that is asked all it still needs is turned until the thread lets go, and no further
    free = TF.begin(ses, held, sign * float(axis[2]), total)
    lo, hi, path = arc.best(sign, total if free is None else free.most)
    reach = [round(math.degrees(lo), 1) + 0.0, round(math.degrees(hi), 1) + 0.0]
    least = math.radians(S.REGRIP_MIN_STROKE_DEG)
    if hi - lo < min(least, total):
        raise SM.Refused("IK_UNREACHABLE", f"the {side} arm's joints allow only {math.degrees(hi - lo):.0f} deg of turning about that axis from this pose", reachable_deg=round(math.degrees(hi - lo), 1))
    opened = ses.shape_goal(side, shape, ses.s_of_opening(shape, float(ses._opening(side)) + S.REGRIP_OPEN_M.get(shape, S.REGRIP_OPEN_WIDE_M))) if known else {n: closed[n] + 0.3 * (o_[n] - closed[n]) for n in names}
    slow = S.REGRIP_SMALL_RADS if shape in S.REGRIP_SMALL_SHAPES else None        # a small light thing between two fingertips: gently
    keep = []
    down = TD.begin(ses, side, held, sign * float(axis[2]))      # HOST2_TURN_FOLLOWS: None = as before
    other = "left" if side == "right" else "right"
    if ses.holding[other]:
        keep = [ses._keep(other)]

    def stretch(a0, a1, speed, sinks=False):
        """The hand carried from angle a0 to a1 of the arc (sinks: down with the cap in its grip, turn_follows.py).  -> (status, reason, steps, info, angle reached, of it gripped)"""
        st = {"at": a0, "R": ses._hand_meas(side)[1].copy(), "held": 0.0}

        def ref(s):
            return arc.pose(a0 + s * (a1 - a0))

        def each(_k, _s):
            R = ses._hand_meas(side)[1]
            d = SM.step_about(R @ st["R"].T, axis)
            st["at"], st["R"] = st["at"] + d, R
            if ses.gripped[side] == held:
                st["held"] += d
            if sinks:
                arc.dz = down.tick(lambda: ses.fext[side][2])
        task = SM.Task(side, S.GRASP_POINT[side], ref)
        task.angle, task.length = abs(a1 - a0), abs(a1 - a0) * float(np.linalg.norm(np.cross(axis, arc.p0 - c)))
        n = max(1, math.ceil(math.degrees(abs(a1 - a0)) / (speed * S.CONTROL_DT_S)))
        dofs = arc.dofs + (ses.arm[other] if keep else [])
        status, reason, k, ep, er, info = ses._servo([task] + keep, dofs, n, task.length + S.IK_ROT_SCALE_M * task.angle, n + S.REGRIP_EXTRA_STEPS, each=each)
        return status, reason, k, dict(info, msg=ses._msg(status, reason, ep, er, info)), st["at"], st["held"]

    if path is not None:                                         # the elbow first, the hand where it is
        P = np.array([q[arc.ids] for q in path])
        n = max(1, math.ceil(float(np.abs(np.diff(P, axis=0)).max(axis=1).sum()) / (S.REGRIP_SWIVEL_RADS * S.CONTROL_DT_S)))
        w0 = ses._watch0()
        for k in range(1, n + 1):
            x = (len(P) - 1) * k / n
            i = min(int(x), len(P) - 2)
            ses.q_cmd[arc.ids] = P[i] + (x - i) * (P[i + 1] - P[i])
            ses._tick(watch=w0)
            if ses.hit is not None:
                ses.q_cmd[arc.ids] = np.clip(ses.q[arc.ids], ses.lim[arc.ids, 0], ses.lim[arc.ids, 1])
                ses._tick()
                break
        steps += n
        f = arc.march(ses.q_cmd, sign, min(total if free is None else free.most, 2 * math.pi))
        b = arc.march(ses.q_cmd, -sign, 2 * math.pi - abs(f[-1][0]))
        lo, hi = min(f[-1][0], b[-1][0]), max(f[-1][0], b[-1][0])
        reach = [round(math.degrees(lo), 1) + 0.0, round(math.degrees(hi), 1) + 0.0]
    at, done, grips, log, last, ended, tol = 0.0, 0.0, 1, [], None, None, math.radians(S.REGRIP_TOL_DEG)
    few = last_degrees()                                           # a turn of 1 or 2 deg was "reached" without moving; done is within a quarter of what was asked (as the G1-D's least())
    tol = min(tol, 0.25 * total) if few else tol
    rest = (lambda: total - done) if free is None else (lambda: free.rest(done))          # noqa: E731
    slip, tol = tol, tol if free is None else 1e-9
    while rest() > tol:
        room = (hi - at) if sign > 0 else (at - lo)
        left = rest()
        go = min(left, max(0.0, room))
        if go >= least or go >= left - 1e-6:
            if down is not None:
                steps += settle(ses, arc, at, down)
                arc.about(at, cap_centre(ses, held))
            was = at
            status, reason, k, info, at1, h = stretch(at, at + sign * go, a["speed_deg_s"], sinks=down is not None)
            steps += k
            log.append({"turned_deg": round(math.degrees(at1 - at), 1), "gripped_deg": round(math.degrees(h), 1)})
            at, last = at1, dict(info, status=status, reason=reason)
            done += max(0.0, sign * h)
            if free is not None and free.gone():
                last = None                                      # (its stroke ran to its end; the thread let go in it)
                break
            if status != "reached":                              # met something or an end: the next strokes stay this side of it
                if sign > 0:
                    hi = at - math.radians(2.0)
                else:
                    lo = at + math.radians(2.0)
                if hi - lo < min(least, rest()):
                    ended = (reason, info["msg"])
                    break
            if rest() <= tol:
                break
            if sign * h < (min(slip, 0.5 * go) if few or free is not None else slip):
                ended = ("no_progress", lost_words(ses.gripped[side] == held, at1 - was, sign * h) + info["msg"])
                break
            if free is not None and status == "reached" and go >= left - 1e-6 and ((hi - at) if sign > 0 else (at - lo)) >= min(least, rest()):
                continue                                         # as the G1-D's: on in this grip
        if grips >= S.REGRIP_GRIPS_MAX:
            ended = ("no_progress", f"{grips} grips" if free is None else f"{grips} grips are the most of one call, the thread still holds the cap")
            break
        if falls(ses, side, held, ses.holding[side] if keeps() else None):              # (HOST2_TURN_KEEPS)
            ended = kept_words(side, held, last)
            break
        if free is not None and hi - lo < min(least, rest()):    # no stroke is left between what was met and the arm's end
            ended = none_left(last, side)
            break
        steps += ses._drive_fingers(side, opened, speed=slow)[0]                     # open, swing back, close
        if down is not None:
            arc.dz = down.between()
        need = rest() + math.radians(3.0)                  # no further back than the rest needs
        status, reason, k, info, at1, _h = stretch(at, max(lo, hi - need) if sign > 0 else min(hi, lo + need), max(a["speed_deg_s"], S.REGRIP_BACK_DEGS))
        steps += k
        at = at1
        if status != "reached":
            if sign > 0:
                lo = at + math.radians(2.0)
            else:
                hi = at - math.radians(2.0)
            if hi - lo < min(least, rest()):                     # (a short rest is made from where the hand is)
                ended = (reason, "swinging the open hand back: " + info["msg"])
                break
            if reason == "contact":                              # HOST2_SWING_CLEAR, as the G1-D's: off what it met before the hand closes
                at, n_ = SC.off(at, sign, lo, hi, lambda u, v: (lambda r: (r[0] == "reached", r[4], r[2]))(stretch(u, v, a["speed_deg_s"])))
                steps += n_
                lo, hi = (max(lo, at), hi) if sign > 0 else (lo, min(hi, at))
                if hi - lo < min(least, rest()):                 # off it no stroke is left
                    ended = (reason, "swinging the open hand back: " + info["msg"])
                    break
        steps += shut()
        closed, n_ = tighten(closed, held)
        steps += n_
        grips += 1
        if ses.gripped[side] != held:
            ended = ("grip_lost", f"closing again the {side} hand grips {ses.gripped[side] or 'nothing'}, not what it held")
            break
    td = math.degrees(sign * done)
    extra = dict(turned_deg=round(td, 1), commanded_deg=a["angle_deg"], grips=grips, strokes=log[-12:], arc_deg=reach, holding=ses.gripped[side], **({} if free is None else free.said()))
    if told() and 0 < reach[1] - reach[0] < abs(a["angle_deg"]):
        extra["turn_a_grip_deg"] = round(reach[1] - reach[0])
    if last is not None and last["status"] != "reached":
        extra.update({k: last[k] for k in ("contact_by", "contact_on", "contact_with", "contact_force_n") if k in last})
    if ended is None:
        return ses._outcome("turn", "reached", None, steps, t0, f"turned {td:.0f} deg in {grips} grips (commanded {a['angle_deg']:g})", **extra)
    return ses._outcome("turn", "stopped", ended[0] or "no_progress", steps, t0, f"{ended[1]}; turned {td:.0f} of {a['angle_deg']:g} deg in {grips} grips", **extra)
