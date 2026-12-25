"""the H2 Plus's side of circle() (rua/bodies/_twohand/circle.py): this body's solve on the model, motion loop, contact rule and picture of the room."""
from __future__ import annotations

import math

import numpy as np

from rua.bodies._twohand import circle as CI

from . import spec as S

ACCEL_S = 0.3                            # the G1-D's: a held thing's top speed is reached in this time; it bends the way no harder than that


def _room(ses, side, dofs):
    """The room as this hand's move would look at it (around.look's own picture); None: the finder is off or failed."""
    from . import around as AW

    if not AW.on():
        return None
    try:
        hold = {s: [ses.objects[o][1] for o in (h, h + "_cap", *ses.fitted(h)) if o in ses.objects and (o != h + "_cap" or AW._cap_sits(ses, h))] for s, h in ((s, ses.gripped[s]) for s in ("left", "right")) if h}
        q = AW.qdict(ses)
        q.update({n: float(ses.q_cmd[ses.idx[n]]) for n in dofs})
        q_to = {n: float(ses.q_cmd[ses.idx[n]]) for s in ("left", "right") if s not in hold for n in ses.fing[s] if abs(float(ses.q_cmd[ses.idx[n]]) - q[n]) > AW.FINGER_GOES_ON_RAD}
        return CI.Room(AW.finder(ses), dofs, q, AW.root_w(ses), hold, {s: AW.palm_w(ses, s) for s in hold}, q_to, AW.AR.asked(ses), side)
    except Exception as e:  # noqa: BLE001 - as in a move: the look never costs the motion, and it is written down
        ses.log(f"circle: look: {type(e).__name__}: {e}")
        return None


def run(ses, a, t0, task_cls, refused, R_ref):
    from .session import log_R

    side, other = a["hand"], ("left" if a["hand"] == "right" else "right")
    p0, R0 = ses._hand_meas(side)
    H0, held = R0 @ R_ref.T, ses.gripped[side]
    two = CI.both(held, ses.gripped[other], other)
    if two:
        return ses._outcome("circle", "stopped", "in_the_way", 0, t0, two, met=f"the {other} hand")
    v = CI.speed(ses._speeds([side], a)[0], S.HELD_V_MS / ACCEL_S, a["radius_m"])

    def ways(dofs, keep):
        room = _room(ses, side, dofs)
        for deg in CI.SIDES_DEG:
            c = CI.Circle(p0, H0, a["radius_m"], a["rounds"], deg)
            t = task_cls(side, S.GRASP_POINT[side], c.ref)
            t.length, t.angle = c.length, 0.0
            n, rec = c.points * 2, []
            _q, ep, er = ses._plan([t] + keep, dofs, n, rec=rec)
            ok = ep <= S.IK_PLAN_TOL_M and er <= S.IK_PLAN_TOL_DEG
            if ok:                                           # and along it, not at its end alone: the end is the beginning; place and turn
                q = ses.q_cmd.copy()
                for k, x in enumerate(rec[1:n + 1], 1):
                    for name, val in zip(dofs, x):
                        q[ses.idx[name]] = val
                    p, R, _j = ses._hand_model(side, q, t.pt, None)
                    if float(np.linalg.norm(p - c.ref(k / n)[0])) > c.off_m or math.degrees(float(np.linalg.norm(log_R(H0 @ R_ref @ R.T)))) > S.ROT_TOL_DEG:      # what it holds leans with the hand
                        ok = False
                        break
                reach = 1.0 if ok else (k - 1) / n
            else:
                reach = 0.0
            free, what = room.share(np.array(rec[: n + 1])) if room is not None and len(rec) > 1 else (1.0, None)
            yield c, min(reach, free), (what if free < 1.0 else "the arm's joints" if reach < 1.0 else None), (dofs, [t] + keep)

    arm = list(ses.arm[side])
    best = CI.choose(ways(arm, []))
    if best[1] < 1.0:
        keep = [ses._keep(other)] if ses._stays(other) else []
        more = CI.choose(ways(ses.waist + arm + (list(ses.arm[other]) if keep else []), keep))
        best = more if more[1] > best[1] + 1e-9 else best
    c, share, what, (dofs, tasks) = best
    if share < 1.0:
        why = f"on every side of the hand a circle of {1e3 * c.r:.0f} mm radius meets something; the furthest way goes {share * abs(c.rounds):.1f} of {abs(c.rounds):g} rounds, then {what}"
        if what == "the arm's joints":
            raise refused("IK_UNREACHABLE", why, reachable_rounds=round(share * abs(c.rounds), 2))
        return ses._outcome("circle", "stopped", "in_the_way", 0, t0, why, met=what)
    count = CI.Count(c, held, S.CONTROL_DT_S)
    count.see(p0, 0.0, held)
    n = max(1, int(math.ceil(c.length / (v * S.CONTROL_DT_S))))
    status, reason, k, ep, er, info = ses._servo(tasks, dofs, n, c.length, n + S.NO_PROGRESS_STEPS + 60, each=lambda _k, s: count.see(ses._hand_meas(side)[0], s, ses.gripped[side]))
    msg = info.pop("ended", None) or ses._msg(status, reason, ep, er, info)
    return count.tell(ses._outcome("circle", status, reason, k, t0, msg, pos_err_mm=round(ep * 1e3, 2), rot_err_deg=round(er, 2), **info), v)
