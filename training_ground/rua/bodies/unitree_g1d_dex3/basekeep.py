"""HOST2_BASE_KEEP=1, default 0: the wheels move while a hand stays where it is in the room: base(.., keep_hands=True / 'left' / 'right'), the base's twin of posture's keep_hands.

`base` folds both arms before it moves, so a robot that held a door's handle had to let go of it to step or to turn: with the best hold a cupboard's leaf went 62 of 90 deg and stopped at the arm's
end (67 of 80 failed tries), where a person takes a step round with the leaf.  Here the base drives as always (turn on the spot, straight ahead or back, turn: a differential base, slowly) and the arm,
with column and waist where the arm alone does not do, holds the hand's pose in the room: planned on the URDF model for the whole way first; driven as far as the joints keep it, and the outcome says
how far that is.  Never set down (HOST2_WALK_PLACE): it is driven.  The contact rule watches every link as in any motion; a hand on a fixed part may pull on it with up to HELD_N."""
from __future__ import annotations

import math
import os

import numpy as np

from . import kin as KM
from . import spec as S

V_MS, W_DEGS = 0.15, 20.0      # the base's top speeds meanwhile: at 0.6 m from the turning point the arm then gives way with 0.2 m/s
HELD_N = 40.0                  # contact level of an arm whose hand holds a fixed thing (a door's bar): what a pull with push_n 40 has
STEP_M, STEP_DEG = 0.02, 3.0   # points of the way at which the arm is solved
LEAST_M, LEAST_DEG = 0.02, 3.0 # a way the arm keeps for less than this is refused


MANUAL = (f" With keep_hands (True, 'left' or 'right') that hand, or both, stays where it is in the room with what it holds, a door's bar too, and the arms are not tucked: the base then drives at most "
          f"{V_MS:g} m/s and {W_DEGS:g} deg/s, straight ahead or back and turning on the spot (a step to the side is such a turn first: 0.3 m right and 0.2 m ahead begins with 56 deg to the right), as far as the arm's joints with column and "
          "waist go along and the hand stays clear of the robot's own trunk and head (end_of_reach).")


def on() -> bool:
    return os.environ.get("HOST2_BASE_KEEP", "0") == "1"


def _wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def way(xy, yaw, goal_xy, goal_yaw) -> list:
    """[(x, y, yaw, leg)] of the drive (session._drive's own rule for one way-point): leg 0 = turned toward the goal (or its back to it), 1 = driven, 2 = turned to the goal's yaw."""
    out, p, g = [(float(xy[0]), float(xy[1]), float(yaw), 0)], np.asarray(xy, float), np.asarray(goal_xy, float)

    def turn(a, b, leg):
        d = _wrap(b - a)
        n = int(math.ceil(abs(math.degrees(d)) / STEP_DEG))
        out.extend((out[-1][0], out[-1][1], a + d * i / n, leg) for i in range(1, n + 1))
        return a + d
    dist = float(np.linalg.norm(g - p))
    if dist >= 0.004:                                    # (_drive leaves out a shorter leg)
        line = math.atan2(*(g - p)[::-1])
        if abs(_wrap(line - yaw)) > math.pi / 2 + 0.05:
            line += math.pi
        yaw = turn(yaw, line, 0)
        n = int(math.ceil(dist / STEP_M))
        out.extend((*(p + (g - p) * i / n), yaw, 1) for i in range(1, n + 1))
    turn(yaw, goal_yaw, 2)
    return out


def plan(ses, kept, pts, joints, led=None, along=(), ends=None):
    """(the tasks, the hands' poses in the room, joint angles at the points as far as they were solved) with each kept hand at its pose of now in the room.  led: only a plan of more than so many points
    counts, looked for toward the joints of the way's end (led.path, HOST2_TURN_LED).  along: a hand that goes with the robot and holds something: column and waist do not lean or lift it."""
    from . import led as LED
    from .session import _Task, _rz

    at = {s: ses.hand_pose(s) for s in kept}
    world = {s: (ses.oA + ses.RA @ p, ses.RA @ R) for s, (p, R) in at.items()}
    tasks, m = [ses._keep_task(s) for s in (*kept, *along)], len(pts) - 1

    def ref(t, s):
        if t.side in along:
            return t.p0, t.R0
        x, y, yaw, _leg = pts[int(round(s * m))]
        W, (p, R) = _rz(yaw).T, world[t.side]
        return W @ (p - np.array([x, y, ses.floor_z])), W @ R
    if led is not None:
        Q, _s, _part = LED.path(ses, tasks, joints, ses.qdict(ses.tgt), ref, m, have=(led - 1) / m, make=lambda t, p, R: _Task(t.side, t.local, t.p0, t.R0, p, R)) if LED.on() else (None, 0.0, None)
        if ends is not None:
            ends.append(_part)                              # what of the robot itself the way ends at (None: a joint)
        return tasks, world, ([] if Q is None else Q)
    Q, _s = ses._plan(tasks, joints, ses.qdict(ses.tgt), ref, m=m)
    return tasks, world, Q


class Keeper:
    """The arms' targets while the base moves: the planned joints at the place of the way the base is at, and the measured error of the hands fed back (as session._servo does)."""

    def __init__(self, ses, tasks, joints, world, pts, Q):
        self.ses, self.tasks, self.joints, self.world, self.Q = ses, tasks, joints, world, Q
        self.P = np.array([p[:3] for p in pts[:len(Q)]])
        self.ids, self.i, self.corr, self.off = [ses.J[n] for n in joints], 0.0, np.zeros(len(joints)), {t.side: 0.0 for t in tasks}

    def _place(self):
        """Where on the way the base is now: a real number of points, never back."""
        x, y, yaw = float(self.ses.root_p[0]), float(self.ses.root_p[1]), self.ses.yaw
        best, at = None, self.i
        for j in range(int(self.i), min(int(self.i) + 4, len(self.P) - 1)):
            a, b = self.P[j], self.P[j + 1]
            d = np.array([b[0] - a[0], b[1] - a[1], 0.3 * _wrap(b[2] - a[2])])
            e = np.array([x - a[0], y - a[1], 0.3 * _wrap(yaw - a[2])])
            u = float(np.clip(e @ d / max(1e-12, float(d @ d)), 0.0, 1.0))
            far = float(np.linalg.norm(e - u * d))
            if best is None or far < best - 1e-6:
                best, at = far, j + u
        self.i = max(self.i, at)
        return self.i

    def __call__(self):
        ses = self.ses
        k = self._place()
        j = min(int(k), max(0, len(self.Q) - 2))
        q = self.Q[j] + (k - j) * (self.Q[j + 1] - self.Q[j]) if len(self.Q) > 1 else self.Q[0]
        e = []
        for t in self.tasks:
            pm, Rm = ses.hand_pose(t.side, t.local)
            pr, Rr = (ses.to_action(self.world[t.side][0]), ses.RA.T @ self.world[t.side][1]) if t.side in self.world else (t.p0, t.R0)
            self.off[t.side] = float(np.linalg.norm(pr - pm))
            e += [S.IK_GAIN * (pr - pm), S.IK_GAIN * KM.rotvec(Rr @ Rm.T)]
        rate, ids = ses._rate(self.joints), self.ids
        dq = ses._solve(ses._jac(ses.qdict(), self.tasks, self.joints), np.concatenate(e), ses._cost(self.joints), S.IK_DAMPING,
                        np.maximum(ses.lo[ids] - q - self.corr, -rate), np.minimum(ses.hi[ids] - q - self.corr, rate))
        self.corr = np.clip(self.corr + dq, -S.IK_CORR_MAX_RAD, S.IK_CORR_MAX_RAD)
        ses.tgt[ids] = np.clip(q + self.corr, ses.lo[ids], ses.hi[ids])


def run(ses, a, goal_xy, goal_yaw) -> dict:
    keep = a["keep_hands"]
    kept = [s for s in ("left", "right") if keep is True or keep == s]
    if not ses.carried:
        return ses._refuse("base", "ARMS_NOT_CLEAR", "keep_hands needs the carried base")
    pts = way(ses.root_p[:2], ses.yaw, goal_xy, goal_yaw)
    if len(pts) < 2:
        return ses._outcome("base", "reached", 0, message="the base stands there already")
    others = [s for s in ("left", "right") if s not in kept]
    for s in others:
        if ses.on_fixed(s):
            return ses._refuse("base", "ARMS_NOT_CLEAR", f"the {s} hand grips something fixed, which does not go along with the robot; it is not among the hands kept (keep_hands {keep!r})")
    along = [s for s in others if ses.gripped(s)]          # what it holds goes along with the robot, upright
    arms = [n for s in kept for n in ses.arm[s]]
    from .._twohand import keep_loose as KL                  # HOST2_KEEP_LOOSE: words
    from . import led as LED

    def cut(js, p, ends=()):                                # each plan ends where the kept hand would meet the robot itself: a whole one that goes on into the trunk does not keep the others from being asked
        n, own = LED.own_free(ses, kept, js, p[2])
        return js, (p[0], p[1], p[2][:n]), own or next(iter(ends), None)
    joints, (tasks, world, Q), own = cut(arms, plan(ses, kept, pts, arms))
    for led in (False, True):                               # column and waist too; then the same, planned toward a joint solution of the way's end (led.py)
        if len(Q) < len(pts):
            js = ses.torso + arms + [n for s in along for n in ses.arm[s]]
            ends = []
            more = cut(js, plan(ses, kept, pts, js, len(Q) if led else None, along, ends), ends)
            if len(more[1][2]) > len(Q):
                joints, (tasks, world, Q), own = more
    n, whole = len(Q), len(Q) == len(pts)
    P = np.array([p[:3] for p in pts[:n]])
    drive = float(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum())
    turn = math.degrees(float(np.abs(np.diff(P[:, 2])).sum()))
    who = f"the {kept[0]} hand" if len(kept) == 1 else "both hands"
    says = lambda far: (f"the arm meets the robot's own {own} after {far}" if own else f"the arm's joints, with column and waist, allow {far}")          # noqa: E731
    away = "" if whole else KL.gone(world, goal_xy, (s for s in kept if ses.gripped(s) and not ses.on_fixed(s)))
    if away:                                                # (HOST2_KEEP_LOOSE=3: nothing moves)
        return ses._refuse("base", "IK_UNREACHABLE", away)
    if drive < LEAST_M and turn < LEAST_DEG and not whole:
        return ses._refuse("base", "IK_UNREACHABLE", f"with {who} kept at its place " + says(f"next to nothing of that way ({turn:.0f} deg, {drive:.2f} m)") + KL.said((s for s in kept if ses.gripped(s) and not ses.on_fixed(s)), KL.far(world, goal_xy)))
    x, y, yaw, leg = pts[n - 1]
    if not whole and leg == 0 and pts[-1][3] and any(p[3] == 1 for p in pts):        # it would only have turned away from where it is to go
        first = math.degrees(max((abs(_wrap(p[2] - pts[0][2])) for p in pts if p[3] == 0), default=0.0))
        return ses._refuse("base", "IK_UNREACHABLE", f"the base drives only straight ahead or back, so to get there it first turns by {first:.0f} deg, and with {who} kept at its place "
                           + says(f"{turn:.0f} deg of that") + KL.said((s for s in kept if ses.gripped(s) and not ses.on_fixed(s)), KL.far(world, goal_xy)))
    legs = [[x, y]] if leg else [list(ses.root_p[:2])]      # (cut short in the first turn: only that)
    ses.push_level = dict(ses.push_level, **{s: HELD_N for s in kept if ses.on_fixed(s)})
    keeper = Keeper(ses, tasks, joints, world, pts, Q)
    ses.arm_follow, ses.base_speed = keeper, (V_MS, math.radians(W_DEGS))
    try:
        out = ses._drive(legs, yaw)
    finally:
        ses.arm_follow = ses.base_speed = None
    moved = {t.side: round(1e3 * float(np.linalg.norm(world[t.side][0] - (ses.oA + ses.RA @ ses.hand_pose(t.side, t.local)[0]))), 1) for t in tasks if t.side in world}
    out.update(keep_hands=keep, hands_moved_mm=moved, kept_with="arm" if joints is arms else "arm, column and waist")
    if not whole:
        out["kept_to"] = {"drive_m": round(drive, 3), "turn_deg": round(turn, 1), "point": n - 1, "of": len(pts) - 1}
        if out["status"] == "reached":
            out.update(status="stopped", reason="end_of_reach", message=f"with {who} kept at its place " + (f"the arm goes along for {turn:.0f} deg of turning and {drive:.2f} m of that way, then it would meet the robot's own {own}" if own else
                       f"the arm's joints, with column and waist, go along for {turn:.0f} deg of turning and {drive:.2f} m of that way, no further") + KL.cut_short(world, goal_xy, (s for s in kept if ses.gripped(s) and not ses.on_fixed(s))))
    return out
