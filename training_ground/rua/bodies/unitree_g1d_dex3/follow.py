"""HOST2_DOOR_FACTS5: how far round a line this body's hand gets from a pose it is not in yet: the turn control's own three plans (session._do_turn: the arm,
the arm with the elbow giving way, the arm with column and waist), from the joints the reach check finds for that pose.  Nothing moves, nothing in the way is counted."""
from __future__ import annotations

import math

import numpy as np

from . import kin as KM
from . import regrip
from . import spec as S


_SAID: dict = {}               # with HOST2_TURN_LED one number costs 0.6 to 5 s (without: 0.2); a door is stood at within 2 mm every time, so the same question is asked once
NEAR_M, NEAR_RAD = 0.005, 0.02      # the same question: every length this near, every direction and joint this near


def follow_deg(ses, side, xyz, R, centre, axis, deg, led=True, fingers=None, leaf=None, q_from=None):
    """_follow_deg(), worked out once for the same question while HOST2_TURN_LED is on.  q_from (HOST2_HELD_ASKED): the joints the robot stands in when the hand is at the grip, or all but there
    (bodies.comes_so); None: an IK finds them."""
    from . import led as LED
    if not LED.on():
        return _follow_deg(ses, side, xyz, R, centre, axis, deg, led, fingers, leaf, q_from)
    q = q_from or ses.qdict(ses.tgt)
    kind = (side, bool(led), q_from is None, fingers and (fingers[0], fingers[1] and round(float(fingers[1]), 3)), len(leaf or ()))
    flat = lambda *v: np.concatenate([np.asarray(x, float).ravel() for x in v])      # noqa: E731
    x = np.concatenate([flat(xyz, centre, *[b[0] for b in leaf or ()]) / NEAR_M, flat(R, axis, [math.radians(float(deg))], [q[n] for n in ses.torso + ses.arm[side]]) / NEAR_RAD])
    kept = _SAID.setdefault(kind, [])
    near = min(kept, key=lambda k: float(np.abs(k[0] - x).max()), default=None)
    if near is None or float(np.abs(near[0] - x).max()) > 1.0:
        near = (x, _follow_deg(ses, side, xyz, R, centre, axis, deg, led, fingers, leaf, q_from))
        del kept[:-400]
        kept.append(near)
    d = near[1]
    return None if d is None else min(d, abs(float(deg)))


FEW_DEG, BEFORE_M = 15.0, 0.10


def _follow_deg(ses, side, xyz, R, centre, axis, deg, led=True, fingers=None, leaf=None, q_from=None):
    """_follow_one() from the joints an IK finds at the grip from where the arm hangs; when that gives next to nothing, also from those a hand has that comes by way of the place BEFORE_M nearer to the robot,
    as move() brings it, and the further counts (12-23, HOST2_TURN_LED: the vacuum oven told 6 deg of a hold that made 77: the one IK sat at a joint's end.  run3 + run4: of 443 first turns that a joint
    ended the plain number was within 10 deg of the real one in 402; of six holds with under 15 deg told two were right, four had 22, 67, 75, 77, and this way says 24, 65, 0, 80)."""
    from . import led as LED
    from .session import _Task

    if q_from is not None:                                  # (its last centimetres to the grip as move() makes them: the lean stays where it is when that will do)
        q = _at_grip(ses, side, xyz, np.asarray(R, float) @ ses.M[side], q_from)
        return None if q is None else _follow_one(ses, side, xyz, R, centre, axis, deg, led, fingers, leaf, q)
    d = _follow_one(ses, side, xyz, R, centre, axis, deg, led, fingers, leaf)
    if not LED.on() or d is None or d >= FEW_DEG or abs(float(deg)) < 2 * FEW_DEG or float(np.linalg.norm(np.cross(np.asarray(axis, float), np.asarray(xyz, float) - np.asarray(centre, float)))) <= S.REGRIP_FIXED_OFF_M:
        return d
    q, R1 = ses.qdict(ses.tgt), np.asarray(R, float) @ ses.M[side]
    for back in (BEFORE_M, 0.0):
        p = np.asarray(xyz, float) - [back, 0.0, 0.0]
        for js in ([n for n in ses.torso if n != S.WAIST_PITCH_JOINT] + ses.arm[side], ses.torso + ses.arm[side]):          # (move() leans the waist only when the goal needs it)
            ok, q1, _pe, _re = ses._ik_model([_Task(side, ses.grasp_local, p, R1, p, R1)], js, q, seeds=ses._seeds({side}))
            if ok:
                q = q1
                break
        else:
            if not back:
                return d
    more = _follow_one(ses, side, xyz, R, centre, axis, deg, led, fingers, leaf, q)
    return d if more is None else max(d, more)


def _at_grip(ses, side, p, R1, q):
    """The joints with the grasp point at p, the palm link turned R1, nearest the joints q: the IK begun there and nowhere else first (begun elsewhere too it may end with the arm the other way round: told 89
    deg where the turn from q has 34); None: none found."""
    from .session import _Task

    task, lean = _Task(side, ses.grasp_local, np.asarray(p, float), R1, np.asarray(p, float), R1), S.WAIST_PITCH_JOINT
    for how in ({"settle": 0}, {"seeds": ses._seeds({side})}):      # (settled, the arm is drawn toward the tucked one)
        for js in ([n for n in ses.torso if n != lean] + ses.arm[side], ses.torso + ses.arm[side]):
            ok, q1, _pe, _re = ses._ik_model([task], js, q, **how)
            if ok:
                return q1
    return None


def _follow_one(ses, side, xyz, R, centre, axis, deg, led=True, fingers=None, leaf=None, q=None):
    """Degrees (0 .. |deg|) of the turn by deg about axis (unit, right-handed) through centre that the hand has from its grasp point at xyz with the palm turned R, all in the
    action frame; None: the arm does not get to that pose at all.  led: also the led plan (HOST2_TURN_LED), which costs 0.9 s where nothing goes the whole way.
    fingers: the hand's joints on the way, (shape, opening in m or None: all the way open); None: as they are now.  With HOST2_TURN_LED the way ends, as the turn's does, where the hand would meet the robot itself,
    or its head or trunk the leaf (boxes [(centre, axes, half sizes)] in the action frame) that goes round with the hand."""
    from .session import _Task

    p, R1, c, k = np.asarray(xyz, float), np.asarray(R, float) @ ses.M[side], np.asarray(centre, float), np.asarray(axis, float)
    ang, both = math.radians(deg), ses.torso + ses.arm[side]
    if q is None:
        ok, q, _pe, _re = ses._ik_model([_Task(side, ses.grasp_local, p, R1, p, R1)], both, ses.qdict(ses.tgt), seeds=ses._seeds({side}))
        if not ok:
            return None
    T = KM.rot_axis(k, ang)
    task = _Task(side, ses.grasp_local, p, R1, c + T @ (p - c), T @ R1)

    def ref(_t, s):
        Rs = KM.rot_axis(k, s * ang)
        return c + Rs @ (p - c), Rs @ R1

    m = max(2, int(math.ceil(abs(deg) / S.PLAN_STEP_DEG)), int(math.ceil(abs(ang) * float(np.linalg.norm(np.cross(k, p - c))) / S.PLAN_STEP_M)))
    if fingers is not None:
        q = dict(q, **S.shape_joint_q(side, fingers[0], 0.0 if fingers[1] is None else S.aperture_to_t(*fingers)))
    from . import led as LED
    js = list(ses.arm[side])
    Q, s = ses._plan([task], js, q, ref, m=m)
    if s < 1.0:
        arc = regrip._Arc(ses, side, task, k, c)
        arc.q, arc.x0 = dict(q), np.clip(np.array([q[n] for n in arc.joints]), arc.lo, arc.hi)
        A2, Q2 = arc.march(arc.x0.copy(), 1.0 if ang >= 0 else -1.0, abs(ang))
        if abs(A2[-1]) / max(1e-9, abs(ang)) > s:
            Q, s = np.array(Q2), abs(A2[-1]) / max(1e-9, abs(ang))
    if s < 1.0:
        Q2, s2 = ses._plan([task], both, q, ref, m=m)
        if s2 > s:
            Q, s, js = Q2, s2, both
    if LED.on() and float(np.linalg.norm(np.cross(k, p - c))) > S.REGRIP_FIXED_OFF_M:      # (a line this near: the turn has its plain plan)  12-23: the turn control's led plan, and its end where the hand would meet the robot itself
        from . import leafway as LW
        leaf = LW.of_boxes(ses, leaf, k, c, ang) if leaf else None
        if led:
            s = LED.longer(ses, side, task, ref, m, (Q, s, js, [task]), swing=True, q0=q, leaf=leaf)[1]
        elif len(Q) > 1:
            s *= (LED.meets(ses, side, js, q, Q, leaf=leaf, per=s / (len(Q) - 1))[0] - 1) / (len(Q) - 1)
    return min(1.0, s) * abs(deg)
