"""HOST2_BASE_KEEP=1, default 0: base(.., keep_hands=True / 'left' / 'right') of this body: the pelvis is carried to its new place (feet lifted, as base always does it, but slowly) while
the kept hand stays where it is in the room; the G1-D's twin is rua/bodies/unitree_g1d_dex3/basekeep.py, where the reason stands (a door's handle had to be let go of for every step).  The arm, with the
waist where the arm alone does not do, is solved on the model along the whole way first; carried as far as the joints keep the hand (end_of_reach), and set down there."""
from __future__ import annotations

import math
import os

import numpy as np

from rua.bodies._twohand import contract as C

from . import spec as S

V_MS, W_DEGS = 0.10, 15.0            # top speeds meanwhile
HELD_N = 40.0                        # contact level of an arm whose hand holds a fixed thing: what a pull with push_n 40 has
STEP_M, STEP_DEG, ROUNDS = 0.01, 1.5, 6
LEAST_M, LEAST_DEG = 0.02, 3.0


MANUAL = (f" With keep_hands (True, 'left' or 'right') that hand, or both, stays where it is in the room with what it holds, a door's bar too, and the arms are not tucked: the base then goes at most "
          f"{V_MS:g} m/s and {W_DEGS:g} deg/s, straight to the new place, as far as the arm's joints with the waist go along (end_of_reach).")


def on() -> bool:
    return os.environ.get("HOST2_BASE_KEEP", "0") == "1"


def _rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def on_fixed(ses, side) -> bool:
    """Thumb and a finger of this hand press on something that is no loose thing (a door's bar); the session's `gripped` knows the scene's loose things only."""
    if ses.gripped[side]:
        return False
    loose, on = [p for _a, p in ses.objects.values()], set()
    for e in ses._world_pairs():
        o = e["other"]
        if e["link"].startswith(side + "_") and e["force_n"] > S.TOUCH_N and not ses.wc._own(o) and not any(o == p or o.startswith(p + "/") for p in loose):
            on |= {f for f in S.FINGERS if f in e["link"]}
    return "thumb" in on and len(on) > 1


def between(b0, b1, u) -> list:
    return [b0[i] + u * (b1[i] - b0[i]) for i in range(3)]


def plan(ses, kept, world, b0, b1, dofs):
    """(share of the way over which the dofs keep the hands, the joint targets there) on the model."""
    n = max(2, int(math.ceil(math.dist(b0[:2], b1[:2]) / STEP_M)), int(math.ceil(abs(math.degrees(b1[2] - b0[2])) / STEP_DEG)))
    q, good = ses.q_cmd.copy(), (0.0, ses.q_cmd.copy())
    for i in range(1, n + 1):
        refs = at(world, kept, between(b0, b1, i / n))
        for _ in range(ROUNDS):
            for nm, d in zip(dofs, ses._ik(q, kept, refs, dofs)):
                q[ses.idx[nm]] += d
        off = [float(np.linalg.norm(p - ses._hand_model(t.side, q, t.pt)[0])) for t, (p, _R) in zip(kept, refs)]
        if max(off) > S.IK_PLAN_TOL_M or ses._margin(ses._com_model(q)) < S.BALANCE_MARGIN_M:
            break
        good = (i / n, q.copy())
    return good


def at(world, kept, b) -> list:
    """The kept hands' room poses in the action frame of a base at b; a hand that goes along (three entries) stays where it is in that frame."""
    W, o = _rz(b[2]).T, np.array([b[0], b[1], 0.0])
    return [world[t.side][:2] if len(world[t.side]) > 2 else (W @ (world[t.side][0] - o), W @ world[t.side][1]) for t in kept]


def run(ses, a, xy1, yaw1, t0) -> dict:
    """session._c_base's own outcome, or its Refused."""
    from .._twohand import keep_loose as KL                  # HOST2_KEEP_LOOSE: words
    from .session import Refused

    keep = a["keep_hands"]
    kept = [ses._keep(s) for s in C.HANDS if keep is True or keep == s]
    b0 = list(ses.base)
    b1 = [float(xy1[0]), float(xy1[1]), b0[2] + (yaw1 - b0[2] + math.pi) % (2 * math.pi) - math.pi]
    who = f"the {kept[0].side} hand" if len(kept) == 1 else "both hands"
    for s in C.HANDS:
        if s not in [t.side for t in kept] and on_fixed(ses, s):
            raise Refused("ARMS_NOT_CLEAR", f"the {s} hand grips something fixed, which does not go along with the robot; it is not among the hands kept (keep_hands {keep!r})")
    o0, W0, world = np.array([b0[0], b0[1], 0.0]), _rz(b0[2]), {}
    for t in kept:
        p, R = ses._hand_meas(t.side, t.pt)
        world[t.side] = (o0 + W0 @ p, W0 @ R)
    arms = [n for t in kept for n in ses.arm[t.side]]
    moving, dofs, (u1, _q) = kept, arms, plan(ses, kept, world, b0, b1, arms)
    if u1 < 1.0:                                      # with the waist too; what the other hand holds goes along with the robot, upright
        along = [ses._keep(s) for s in C.HANDS if s not in world and (ses.holding[s] or ses.gripped[s])]
        there = dict(world, **{t.side: (*ses._hand_meas(t.side, t.pt), True) for t in along})
        js = ses.waist + arms + [n for t in along for n in ses.arm[t.side]]
        more = plan(ses, kept + along, there, b0, b1, js)
        if more[0] > u1:
            dofs, (u1, _q), moving, world = js, more, kept + along, there
    far, turn = math.dist(b0[:2], b1[:2]), abs(math.degrees(b1[2] - b0[2]))
    gone = KL.gone({t.side: world[t.side] for t in kept}, b1, (t.side for t in kept if (ses.holding[t.side] or ses.gripped[t.side]) and not on_fixed(ses, t.side))) if u1 < 1.0 else ""
    if gone:                                          # (HOST2_KEEP_LOOSE=3: nothing moves)
        raise Refused("IK_UNREACHABLE", gone)
    if u1 < 1.0 and u1 * far < LEAST_M and u1 * turn < LEAST_DEG:
        raise Refused("IK_UNREACHABLE", f"with {who} kept at its place the arm's joints, with the waist, allow next to nothing of that way ({u1 * turn:.0f} of {turn:.0f} deg, {u1 * far:.2f} of {far:.2f} m)"
                      + KL.said((t.side for t in kept if (ses.holding[t.side] or ses.gripped[t.side]) and not on_fixed(ses, t.side)), KL.far({t.side: world[t.side] for t in kept}, b1)))
    away = KL.cut_short({t.side: world[t.side] for t in kept}, b1, (t.side for t in kept if (ses.holding[t.side] or ses.gripped[t.side]) and not on_fixed(ses, t.side))) if u1 < 1.0 else ""
    b1 = between(b0, b1, u1)
    ses.push_level = dict(ses.push_level or {}, **{t.side: HELD_N for t in kept if on_fixed(ses, t.side)})
    up = ses._profile([(S.BASE_LIFT_M, S.BASE_V_MS, S.BASE_ACC_MS2)])
    slide = ses._profile([(u1 * far, V_MS, S.BASE_ACC_MS2), (math.radians(u1 * turn), math.radians(W_DEGS), math.radians(S.BASE_WACC_DEGS2))])
    f0, k, hit = ses._watch0(), 0, None

    def tick(roots=None, watch=f0):
        refs = [(p + S.IK_FEEDBACK * (p - ses._hand_meas(t.side, t.pt)[0]), R) for t, (p, R) in zip(moving, at(world, moving, ses.base))]
        for nm, d in zip(dofs, ses._ik(ses.q_cmd, moving, refs, dofs)):
            ses.q_cmd[ses.idx[nm]] += d
        ses._tick(roots, watch=watch)
    for phase, sp in (("lift", up), ("slide", slide), ("lower", up)):
        if hit is not None and phase == "slide":
            continue
        top = ses.lift
        for i in range(len(sp) // S.SUBSTEPS):
            roots = []
            for j in range(S.SUBSTEPS):
                u = float(sp[i * S.SUBSTEPS + j])
                if phase == "slide":
                    ses.base = between(b0, b1, u)
                else:
                    ses.lift = S.BASE_LIFT_M * u if phase == "lift" else top * (1 - u)
                roots.append(ses._hold_q())
            tick(roots, None if phase == "lower" else f0)
            k += 1
            if ses.hit is not None and phase != "lower":
                hit = dict(ses.hit_info, phase=phase)
                u = float(sp[i * S.SUBSTEPS + ses.n_sub - 1])          # the last physics step that ran: the hold stays at its target
                if phase == "slide":
                    ses.base = between(b0, b1, u)
                else:
                    ses.lift = S.BASE_LIFT_M * u
                ses.q_cmd[ses.hold_ids] = ses._hold_q()
                break
    ses.lift, ses.station = 0.0, a["station"]
    for _ in range(round(S.BASE_SETTLE_S / S.CONTROL_DT_S)):
        tick(None, None)
        k += 1
    ses.foot0 = {s: ses._body_b(f"{s}_ankle_pitch_link")[1].copy() for s in C.HANDS}
    b, o = ses.base, np.array([ses.base[0], ses.base[1], 0.0])
    moved = {t.side: round(1e3 * float(np.linalg.norm(o + _rz(b[2]) @ ses._hand_meas(t.side, t.pt)[0] - world[t.side][0])), 1) for t in kept}
    more = {"keep_hands": keep, "hands_moved_mm": moved, "kept_with": "arm" if dofs is arms else "arm and waist", **ses._station_coords()}
    if hit is not None:
        return ses._outcome("base", "stopped", "contact", k, t0, f"the relocation stopped while the body was carried ({hit['phase']}), and the body was set down there: " + ses._contact_msg(hit)[9:],
                            **{k_: v_ for k_, v_ in hit.items() if k_ != "phase"}, **more)
    if u1 < 1.0:
        return ses._outcome("base", "stopped", "end_of_reach", k, t0, f"with {who} kept at its place the arm's joints, with the waist, go along for {u1 * turn:.0f} deg of turning and {u1 * far:.2f} m of that "
                            "way, no further" + away, kept_to={"drive_m": round(u1 * far, 3), "turn_deg": round(u1 * turn, 1)}, **more)
    return ses._outcome("base", "reached", None, k, t0, "carried to its place by the hold, no walking", **more)
