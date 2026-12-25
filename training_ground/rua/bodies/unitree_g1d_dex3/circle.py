"""the G1-D's side of circle() (rua/bodies/_twohand/circle.py): this body's planner, motion loop, contact rule and picture of the room."""
from __future__ import annotations

import math

from rua.bodies._twohand import circle as CI

from . import spec as S


def look(ses, side, joints, q0):
    """The room as this hand's move would look at it (around.look's own picture); None: the finder is off or failed (a move goes on then too, and it is written down)."""
    from . import around as AW
    from . import turn_room as TR

    if not AW.on():
        return None
    try:
        hold = TR._hold(ses)
        q = ses.qdict()
        q.update({n: float(q0[n]) for n in joints})
        qt = ses.qdict(ses.tgt)
        q_to = {n: float(v) for n, v in qt.items() if "_hand_" in n and n.split("_")[0] not in hold and abs(v - q[n]) > AW.FINGER_GOES_ON_RAD}
        return CI.Room(AW.finder(ses), joints, q, (ses.root_R, ses.root_p), hold, {s: AW._world(ses, s) for s in hold}, q_to, AW.AR.asked(ses), side)
    except Exception as e:  # noqa: BLE001
        ses.log(f"circle: look: {type(e).__name__}: {e}")
        return None


def run(ses, a, task_cls, sides):
    side, other = a["hand"], [s for s in sides if s != a["hand"]][0]
    p0, R0 = ses.hand_pose(side)
    held = ses.gripped(side)
    two = CI.both(held, ses.gripped(other), other)
    if two:
        return ses._outcome("circle", "stopped", 0, reason="in_the_way", message=two, met=f"the {other} hand")
    ses.speed_cap = a.get("speed_m_s")                       # act() clears it
    v = CI.speed(ses._held_speed([side])[0], S.HELD_V_MS / (S.PATH_ACCEL_STEPS * ses.dt), a["radius_m"])
    q0, seen = ses.qdict(ses.tgt), {}

    def ways(joints, keep):
        R = seen.setdefault(tuple(joints), look(ses, side, joints, q0))
        for deg in CI.SIDES_DEG:
            c = CI.Circle(p0, R0, a["radius_m"], a["rounds"], deg)
            t = task_cls(side, ses.grasp_local, p0, R0, p0.copy(), R0.copy())
            tasks = [t] + keep
            Q, s = ses._plan(tasks, joints, q0, lambda x, z, _c=c, _t=t: _c.ref(z) if x is _t else x.ref(z), m=c.points)
            free, what = R.share(Q) if R is not None and len(Q) > 1 else (1.0, None)
            got = min(s, free * (len(Q) - 1) / c.points)
            yield c, got, (what if free < 1.0 else "the arm's joints" if s < 1.0 else None), (Q, joints, tasks, t)

    arm = list(ses.arm[side])
    best = CI.choose(ways(arm, []))
    if best[1] < 1.0:                                        # column and waist help, as in move; what the other hand grips stays where it is
        keep = [ses._keep_task(other)] if ses.gripped(other) else []
        more = CI.choose(ways(ses.torso + arm + (list(ses.arm[other]) if keep else []), keep))
        best = more if more[1] > best[1] + 1e-9 else best
    c, share, what, (Q, joints, tasks, t) = best
    if share < 1.0:                                          # nothing moves: a circle that is not whole ends elsewhere than it says
        why = f"on every side of the hand a circle of {1e3 * c.r:.0f} mm radius meets something; the furthest way goes {share * abs(c.rounds):.1f} of {abs(c.rounds):g} rounds, then {what}"
        return ses._refuse("circle", "IK_UNREACHABLE", why, reachable_rounds=round(share * abs(c.rounds), 2)) if what == "the arm's joints" else ses._outcome("circle", "stopped", 0, reason="in_the_way", message=why, met=what)
    count = CI.Count(c, held, ses.dt)
    count.see(p0, 0.0, held)
    n = max(1, int(math.ceil(c.length / (v * ses.dt))))
    cum = ses._timing([], joints, Q, (1.0, 1.0), min_total=n)
    out = ses._servo("circle", tasks, joints, int(cum[-1]) + S.PATH_ACCEL_STEPS + 240, watch=(side,) if joints == arm else sides, path=Q, n_path=cum,
                     ref_fn=lambda x, z: c.ref(z) if x is t else x.ref(z), on_tick=lambda k, z: count.see(ses.hand_pose(side)[0], z, ses.gripped(side)))
    return count.tell(out, v)
