"""Held starts (12-22 "nearstart"; training only, off unless the driver asks): the third stage beside near2 / near1 (nearstart.py).  The verb begins with its hard first grip made:

  uncap    the cap gripped so that the lab's thread rule counts the hand's turn, the container standing where it stood;
  recap    the cap in the hand over the container's mouth, upright and in line with it, not on its thread yet;
  pipette  the tool out of its stand and in the hand, its tip over the mouth of the first source and free, not in it yet;
  scrape   the same with a spatula: straight up out of the ring it hangs in, its spoon then over the mouth of the first source.
  door     the bar between the fingers, the door where it stood.
  pour     the vessel (in the hand from the start) over the receiver's mouth, nothing has flowed yet (heldpour.py).
  swirl    the vessel gripped as for a pick and lifted clear of where it stood, no turn of it counted yet.
  connect  a tube end from its pad in the hand, on the port's own line, its nut TUBE_BACK_M before the port;
  disconnect  the seated tube end between the fingertips as the hold rule wants it: off its thread, not drawn off yet.
  All other classes (and a door without a bar) have none: the verb then begins far, and the record says why.

The open hand is put round the thing as in near2.  From there on it is the body's own controls on the running scene, the ones the model has (session._act_main): a held thing is
held by its contacts or not at all, nothing is set into a hand.  Whatever slips, tips, is pushed or ends elsewhere is taken back - robot, things, thread count, tool in its stand -
and the next grip is tried.  The model's own calls are not counted for it, nothing is said to it beyond the usual state lines, and the reward's potential is read after it (phi[0]):
only what the model adds pays.  Exams never use it."""
from __future__ import annotations

import os
import math
import re
import time

import numpy as np

from . import assist as A, nearstart as NS, startway as WAYS

LEVEL = "held"
CLASSES = ("uncap", "recap", "pipette", "door", "pour", "scrape", "swirl", "connect", "disconnect")
LIMIT_S = 60.0                  # wall; then no further grip is tried and the verb begins far
HARD_S = 90.0                   # wall; and here also the grip under way is given up (a crowded machine: one start took 197 s)
WIND = os.environ.get("HOST2_HELD_WIND", "0") in ("1", "2")      # 0: the first turn of the hand that fits, as before
WIND_LOW = os.environ.get("HOST2_HELD_WIND", "0") == "2"        # the room is that of the hand with the cap ON its thread as well, not only 30 mm over it: there the arm stands otherwise (lab 4, 15 mL tubes: "it can screw on 87 to 99 deg" 30 mm over the mouth, 0 to 8 on it, the first turn refused 3 of 8)
WIND_DEG, WIND_OK_DEG, WINDS = 100.0, 75.0, 3      # a cap over its mouth: the hand so turned that the arm can screw it on this far in one go (planned; enough when measured), and moves made to find that
TRIES = 5                       # grips closed before it does
STOOD_M, STOOD_DEG = 0.006, 5.0  # the container after the grip: this near its place, this upright (a tube has 3 to 4 deg of play in its rack)
THIN_GAP_M = -0.0015            # to a thin cap that lies: by the round models of the fingertips they may reach this far into the bench, the simulator says whether they touch it
OVER_CAP_M = 0.030              # a cap waits this far over the place it has when it is on ..
LINE_M, LINE_DEG = 0.003, 5.0   # .. this near the thread's axis, this upright
OVER_TIP_M = 0.015              # a tip waits this far over the rim (the reward's own point over an opening is lower: way_in)
BLADE_GAP_M = 0.0002           # the spatulas hang 50 to 80 mm beside each other: the balls that stand for a finger reach 2 mm over its mesh, so this is about 2 mm of air; the simulator says whether it touches
RING_UP_M = (0.022, 0.034, 0.066, 0.080, 0.100, 0.130)      # a spatula hangs in a ring: its spoon goes up on the axis it had there, by these steps, or its spoon catches in the ring
SPINS = (0, 20, -20, 40, -40, 65, -65, 90, -90, 120, -120, 150, -150, 180)      # turns of the hand about the upright axis at the place it goes to, in the order tried (deg)


LIFT_M = 0.06                    # a vessel to be swirled: its foot this far over where it stood, or this far over what it stood in ..
OVER_RACK_M = 0.02               # .. plus this
TUBE_BACK_M = 0.08               # a tube end before its port, as by hand; drawn off it by DRAWN_M there
DRAWN_M, TUBE_LINE_M, TUBE_LINE_DEG = 0.07, 0.003, 3.0      # its nut this near the port's line, its axis this near that line's direction
TUBE_GAP_M = 0.0005              # the tube ends stand 45 mm apart: the balls that stand for the fingers may come this near the next one


def rot_about(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K, t = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]]), math.radians(deg)
    return np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * K @ K


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def onto(a, b):
    """The least rotation that brings direction a onto b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


class Go:
    """The body's controls inside the simulator's own job, with a short log."""
    way = None                                                  # HOST2_START_WAY: startway.Ask
    along = {}                                                  # {"held": True}: what the hand holds needs room there too (HOST2_START_HELD: a pipette over the opening)

    def __init__(self, port, sess, body):
        self.port, self.sess, self.body = port, sess, body
        self.inner, self.bs, self.ad = port._inner(), port.body[0], port.SC.STATE["adapter"]
        self.log, self.until = [], None
        self.shut = {}                                          # grip -> how often its hand had no room where the thing goes

    def act(self, control, **kw):
        if self.until is not None and time.time() > self.until:
            raise TimeoutError("the start took too long")
        a = self.ad.validate_action({"control": control, **{k: v for k, v in kw.items() if v is not None}})
        t = time.time()
        o = self.sess._act_main(a)
        mm = "" if control != "hand" else f"open {1e3 * float(self.ad.observe(self.bs)['hands'][a['hand']].get('opening_m') or 0.0):.0f} mm"
        what = o.get("contact_with") or o.get("contact_on") or (o.get("goal_inside") or {}).get("part") or ""
        self.log.append(" ".join(str(x) for x in (control, a.get("shape") or "", o.get("status"), o.get("reason") or "", mm, str(what)[:60], f"{time.time() - t:.1f} s", f"{o['steps']} steps" if o.get("steps") else "") if x))
        return o

    def hand(self, s):
        """(R, p) of the hand frame in the world."""
        v = self.ad.observe(self.bs)["hands"][s]
        return self.bs.RA @ self.body.KM.quat_to_mat(v["quat_xyzw"]), self.bs.RA @ np.array(v["xyz"], float) + self.bs.oA

    def axis_up(self):
        """The tool's own long axis now (world), from its working end to where it is held (not every tool's frame has it on z)."""
        grip, work, axis, _q = self.sess.tooluse.tool_now()
        a, d = np.array([float(c) for c in axis]), np.array([float(g) - float(w) for g, w in zip(grip, work)])
        return a if float(a @ d) >= 0.0 else -a

    def close(self, s, h):
        """The goal's hand h closed on its thing: until the fingers stop, or as far as the body says for something thin."""
        return self.act("hand", hand=s, shape=h["shape"], value=h.get("close", -1.0))

    def felt(self, s, name):
        """What the parts of the hand press on a thing with, for the log."""
        F = self.ad.part_forces_w(self.bs, s, name) if getattr(self.ad, "part_forces_w", None) is not None else None
        if F:
            self.log.append("presses " + " ".join(f"{str(k).replace(s + '_hand_', '').replace('_link', '')} {float(np.linalg.norm(v)):.1f} N" for k, v in (F.items() if isinstance(F, dict) else F)))

    def there(self, R, p):
        """A world pose in the body's action frame: (xyz, R)."""
        return self.bs.RA.T @ (np.asarray(p, float) - self.bs.oA), self.bs.RA.T @ np.asarray(R, float)

    def move(self, s, R, p, **kw):
        xyz, Ra = self.there(R, p)
        o = None
        for _ in range(3):                                 # a long way in more than one call
            o = self.act("move", hand=s, xyz=[round(float(v), 4) for v in xyz], quat_xyzw=[round(float(v), 5) for v in self.body.KM.mat_to_quat(Ra)], max_steps=1200, **kw)
            if o.get("reason") != "step_cap":
                break
        return o

    def by(self, s, d, **kw):
        """The hand moved by d (world, m) as it is."""
        R, p = self.hand(s)
        o = self.move(s, R, p + np.asarray(d, float), **kw)
        if o.get("reason") in ("IK_UNREACHABLE", "OFF_THE_LINE") and kw.get("use") == "arm":
            o = self.move(s, R, p + np.asarray(d, float), **{k: v for k, v in kw.items() if k != "use"})
        return o

    def turns(self, s, hand, now, to, axis_to=(0.0, 0.0, 1.0), then=None, no=None, **kw):
        """The hand (hand: its frame (R, p) now) holds a thing with the point and axis `now`: every turn of SPINS about the upright axis with which it stands clear when the thing is
        at the point `to` and at `then` (where the next step takes it), as (deg, R, p of the hand at `to`).  no: what was wrong with the others.  The body's own check, nothing moves."""
        (Rh, ph), F = hand, onto(now[1], axis_to)
        level = abs(float(axis_to[2])) < 0.7               # (a tube end on a level line: the turn about that line leaves it there)
        along = getattr(self, "along", {})
        for deg in SPINS:
            D = (rot_about(axis_to, deg) if level else rot_z(deg)) @ F
            R1, d = D @ Rh, D @ (np.asarray(ph, float) - np.asarray(now[0], float))
            why = next((w for x in ((to,) if then is None else (then, to)) if (w := self.body.fits(self.bs, s, R1, np.asarray(x, float) + d, **kw, **(along if x is to else {})))), "")
            if not why:
                yield deg, R1, np.asarray(to, float) + d
            elif no is not None:
                no[deg] = why

    def carry(self, s, now, to, axis_to=(0.0, 0.0, 1.0), then=None, **kw):
        """What the hand holds brought there, with the first turn that fits."""
        no, last = {}, None
        for i, (_deg, R, p) in enumerate(self.turns(s, self.hand(s), now, to, axis_to, then, no)):
            last = self.move(s, R, p, **kw)
            if last.get("status") == "reached" or i >= 2:
                break
        if last is None:
            self.log.append("no turn fits: " + ", ".join(f"{k} {v}" for k, v in list(no.items())[:5]))
        return last or {"status": "refused", "reason": "no turn of the hand fits there"}

    def wind(self, s, now, to, axis_to, then, **kw):
        """As carry, for what is to be screwed on there: the hand comes to the place so turned that the arm can turn on WIND_DEG in one go, as a person winds the wrist up first
        (12-23: small caps were lost because a hand at the end of its turn can only let go).  What a move really gives is measured (the arm may get there in another posture than
        planned); WINDS moves at most, WIND_OK_DEG is enough."""
        no, rest, tried = {}, [], []

        def has_room(*at):
            got = self.body.wound(self.bs, s, to, **({"at": at} if at else {}))
            if WIND_LOW and then is not None and got > 0.0:
                R, p = at or self.hand(s)
                got = min(got, self.body.wound(self.bs, s, then, at=(R, np.asarray(p, float) + np.asarray(then, float) - np.asarray(to, float))))
            return got

        def go(deg, R, p):
            o = self.move(s, R, p, **kw)
            got = has_room() if o.get("status") == "reached" else -1.0
            tried.append((got, R, p, o))
            self.log.append(f"turned {deg} deg it can screw on {got:.0f} deg")
            return got >= WIND_OK_DEG
        for deg, R, p in self.turns(s, self.hand(s), now, to, axis_to, then, no):
            room = has_room(R, p)
            if room < WIND_DEG:
                rest.append((room, deg, R, p))
            elif go(deg, R, p):
                return tried[-1][3]
            if len(tried) >= WINDS:
                break
        for _room, deg, R, p in sorted(rest, key=lambda w: -w[0])[:max(0, WINDS - len(tried))]:      # (equals stay in the order of SPINS: the least turning first)
            if go(deg, R, p):
                return tried[-1][3]
        if not tried:
            self.log.append("no turn fits: " + ", ".join(f"{k} {v}" for k, v in list(no.items())[:5]))
            return {"status": "refused", "reason": "no turn of the hand fits there"}
        best = max(tried, key=lambda w: w[0])
        return self.move(s, *best[1:3], **kw) if best[0] > tried[-1][0] + 40.0 else tried[-1][3]       # (going back gives a third posture, not the one it had: only when there is little to lose)

    def leads(self, cand, goes) -> str:
        """'' when the hand of this posture, closed there, also fits where the thing goes (goes: turns()' now, to, axis_to, then); else why not."""
        no, (s, h) = {}, next(iter(cand["goal"]["hands"].items()))
        for _t in self.turns(s, self.body.frame_of(self.bs, s, h), no=no, fingers=h["fingers"], root=cand["root"], **goes):
            return ""
        if no and all(v.startswith(f"{s}_hand_") for v in no.values()):      # the hand itself, not the arm, whatever the turn: other places of the wheels change nothing
            self.shut[cand["goal"]["id"]] = self.shut.get(cand["goal"]["id"], 0) + 1
        return ", ".join(f"{k} {v}" for k, v in list(no.items())[:3])


BACK_TRIES = 3


class Before:
    """What a refused start goes back to: the body, everything within its reach, the thread's count, the tools' stands."""

    def __init__(self, port, sess, thread=None):
        bs, inner = port.body[0], port._inner()
        self.port, self.sess, self.inner, self.bs, self.thread = port, sess, inner, bs, thread
        self.body = (bs.q.copy(), bs.tgt.copy(), dict(bs.shape), ("", bs.root_R.copy(), bs.root_p.copy()))
        self.cmd, self.docked = dict(sess.shape_cmd), dict(getattr(inner, "docked", None) or {})
        self.count = None if thread is None else (thread.twist.clone(), thread.on.clone())
        self.snap = A.snapshot(port)
        self.had, self.lost = sorted(set(A.hands_hold(port))) if getattr(port, "SC", None) is not None else [], []      # what the hands carry when the start begins (a pour's vessel)
        P = getattr(sess, "plug", None)
        self.seated = {} if not hasattr(P, "in_hand") else {m: v["seated"] for m, v in P.PAS._state(inner).items() if (v or {}).get("seated")}

    def _tubes(self, threads=False):
        """A tube end out of the hand's joint (threads=False: before the body goes back), and one that was gripped on its port on its thread again (after it stands there again)."""
        P = getattr(self.sess, "plug", None)
        if not hasattr(P, "in_hand"):
            return
        st_ = P.PAS._state(self.inner)
        if not threads:
            for n in P.in_hand.values():
                P.PAS._grip_off(self.inner, n)
            P.in_hand.clear()
            P.w0.clear()
            for n, v in st_.items():                       # seated by the start itself: off again
                if (v or {}).get("seated") and n not in self.seated:
                    P.PAS._joint_off(v["joint"]) if v.get("joint") else None
                    v.update(seated=None, joint=None, hand=None)
        else:
            for n, p in self.seated.items():
                v = st_[n]
                if not v.get("joint"):
                    v.update(seated=p, joint=P.PAS._joint_on(self.inner, n, P.PAS.PORTS[p][0], p), hand=None)
                    v.pop("unthreaded_from", None)
            P.events.clear()

    def back(self):
        """As it was.  12-23: a vessel the hands carried was not always in them again (3 of 17 refused starts of a pour, run2 and run3: the step began with it on the floor): the fingers had closed on
        nothing for a step before it was put between them.  Not there: once more, the vessel first, BACK_TRIES in all; self.lost: what is still missing then."""
        for k in range(BACK_TRIES):
            self._back(self.had if k else ())
            self.lost = sorted(set(self.had) - set(A.hands_hold(self.port))) if self.had else []
            if not self.lost:
                break

    def _back(self, first=()):
        with A._Hold(self.port):
            self._tubes()
            NS._back(self.port, self.bs, *self.body, self.snap, *([first] if first else []))
            self._tubes(threads=True)
            for n, d in self.docked.items():
                self.inner.docked[n] = d
            if self.count is not None:
                self.thread.twist.copy_(self.count[0])
            self.inner.hold(0.2)
        self.sess.shape_cmd.clear()
        self.sess.shape_cmd.update(self.cmd)
        self.sess._knocked_told = {}


def _stands(go, n, p0) -> str:
    """'' when container n still stands where it stood (p0), else what is wrong."""
    p, q = go.inner.pose(n)
    d, tilt = math.dist([float(c) for c in p], p0), float(go.inner.tilt_deg(q))
    return "" if d <= STOOD_M and tilt <= STOOD_DEG else f"the container moved {1e3 * d:.0f} mm, tilt {tilt:.0f} deg"


def _uncap(go, row, r, w) -> str:
    n, hands = w["n"], r["hands"]
    p0 = [float(c) for c in go.inner.pose(n)[0]]
    goal = r["goal"]
    turner = goal["spin"][0] if goal.get("spin") else hands[0]
    for s in [h for h in hands if h != turner] + [turner]:                       # the glass first, then the cap
        go.close(s, goal["hands"][s])
    c = go.sess._cap_count()
    if not c.get("cap_gripped"):
        return f"the grip does not count: {str(c.get('cap_grip_why') or c)[:120]}"
    go.inner.hold(0.3)
    c = go.sess._cap_count()
    if not c.get("cap_gripped"):
        return f"the grip did not last: {str(c.get('cap_grip_why') or '')[:120]}"
    return _stands(go, n, p0)


def _cap_axis(go, cap):
    v = NS._pose(go.inner, cap)
    return v[:3], go.body.KM.quat_to_mat(v[3:7])[:, 2]


def _recap(go, row, r, w) -> str:
    n, cap, s, goal = w["n"], w["n"] + "_cap", r["hands"][0], r["goal"]
    p0 = [float(c) for c in go.inner.pose(n)[0]]
    go.close(s, goal["hands"][s])
    go.felt(s, cap)
    z = float(NS._pose(go.inner, cap)[2])
    go.by(s, [0.0, 0.0, 0.012], speed_m_s=0.04)            # (a cap of 0.24 g is held with less than a grip counts from: whether it comes along says it)
    if float(NS._pose(go.inner, cap)[2]) - z < 0.008:
        return "the cap did not come up with the hand"
    go.felt(s, cap)
    seat, up = w["seat"]()
    z = float(NS._pose(go.inner, cap)[2])
    o = go.by(s, [0.0, 0.0, max(0.06, float(seat[2]) + OVER_CAP_M + 0.02 - z)], speed_m_s=0.12)
    if go.ad.holding(go.bs, s) != cap:
        return f"the hand does not hold the cap ({o.get('status')} {o.get('reason') or ''})"
    for k in range(3):                                     # over the mouth, then what is left of the way
        at, ax = _cap_axis(go, cap)
        seat, up = w["seat"]()
        way = go.wind if k == 0 and WIND and hasattr(go.body, "wound") else go.carry
        o = way(s, (at, ax), seat + OVER_CAP_M * up, up, then=seat + 0.004 * up, speed_m_s=0.12 if k == 0 else 0.05)
        at, ax = _cap_axis(go, cap)
        d = at - (seat + OVER_CAP_M * up)
        side, tilt = float(np.linalg.norm(d - (d @ up) * up)), math.degrees(math.acos(max(-1.0, min(1.0, float(ax @ up)))))
        if side <= LINE_M and tilt <= LINE_DEG and abs(float(d @ up)) < 0.010:
            break
        if go.ad.holding(go.bs, s) != cap:
            return "the cap was lost on the way"
        if o.get("status") == "refused":
            break
    if not (side <= LINE_M and tilt <= LINE_DEG and abs(float(d @ up)) < 0.010):
        return f"the cap is {1e3 * side:.0f} mm beside the thread's axis, {1e3 * float(d @ up):.0f} mm too high, tilt {tilt:.0f} deg ({o.get('status')} {o.get('reason') or ''})"
    if go.ad.holding(go.bs, s) != cap:
        return "the cap was lost over the mouth"
    r["over_mm"], r["beside_mm"] = round(1e3 * (OVER_CAP_M + float(d @ up)), 1), round(1e3 * side, 1)
    return _stands(go, n, p0)


def _source(go, t):
    """(the working point's place for the first draw, z of the rim, radius the opening leaves it), env frame; the rim None: a vessel whose inside is not known."""
    from rua.skills.pipette import reward as PR

    ph = t.phase(int(t.done_strokes), "draw")
    g = PR.work_target(go.inner, ph)
    return np.array([float(c) for c in g]), *PR.opening(t, ph, [float(c) for c in g])


def _pipette(go, row, r, w) -> str:
    t, s, g = go.sess.tooluse, r["hands"][0], r["goal"]["tool"]
    name, o0 = t.name, np.array([float(c) for c in go.port.SC.env_origin(go.inner)])
    Rt = np.array([[float(c) for c in row_] for row_ in go.inner._tool_pose(name)[1]])
    goal, rim, wide = _source(go, t)
    if rim is None:
        return "the source's mouth is not known"
    go.act("hand", hand=s, shape=g["shape"], value=g.get("close", -1.0))
    if not go.inner.held(name):
        return "the closed hand does not hold the tool"
    up, out = np.array([0.0, 0.0, 1.0]), Rt @ np.array(g.get("out") or [0.0, 1.0, 0.0], float)
    for i, (d, v) in enumerate(((g.get("up_m", 0.02) * up, 0.03), (g.get("out_m", 0.06) * out, 0.05), (0.05 * up, 0.1))):      # up in the fork, out of it, up
        o = go.by(s, d, speed_m_s=v, use="arm" if v < 0.1 else None)
        if not go.inner.held(name):
            return f"the tool was lost at its stand ({o.get('status')} {o.get('reason') or ''})"
        if o.get("status") != "reached" and i < 2:         # (the last bit up only where there is room above: under a hood's shelf there is none)
            return f"the tool did not come out of its stand ({o.get('status')} {o.get('reason') or ''} {str(o.get('contact_with') or '')[:60]})"
    if go.inner.docked.get(name):
        return "the tool is still in its stand"
    return _over_source(go, t, s, name, o0, goal, rim, wide, r)


def _over_source(go, t, s, name, o0, goal, rim, wide, r) -> str:
    """The tool in the hand s brought upright over the mouth of its first source."""
    from rua.bodies._twohand import heldroom as HR

    to = o0 + np.array([goal[0], goal[1], rim + OVER_TIP_M])
    go.along = {"held": True} if HR.on() else {}
    for k in range(3):
        grip, work, axis, _q = t.tool_now()
        o = go.way.carry(s, o0 + np.array([float(c) for c in work]), go.axis_up(), to, o0 + goal, r) if k == 0 and go.way is not None else None
        o = o or go.carry(s, (o0 + np.array([float(c) for c in work]), [float(c) for c in go.axis_up()]), to, then=o0 + goal, speed_m_s=None if k == 0 else 0.08)
        if k and o.get("status") == "refused":             # it hangs a little beside the mouth and the hand has no other turn there: the few millimetres as it is
            o = go.by(s, to - o0 - np.array([float(c) for c in work]), speed_m_s=0.08)
        work = o0 + np.array([float(c) for c in t.tool_now()[1]])
        side, tilt = math.dist(work[:2], to[:2]), math.degrees(math.acos(max(-1.0, min(1.0, float(go.axis_up()[2])))))
        if not go.inner.held(name):
            return "the tool was lost on the way"
        there = side <= min(0.004, 0.5 * wide) and abs(work[2] - to[2]) < 0.012 and tilt < 4.0
        if there or o.get("status") == "refused":
            break
    if not there:
        return f"the tip is {1e3 * side:.0f} mm beside the mouth's middle, {1e3 * (work[2] - rim - o0[2]):.0f} mm over the rim, tilt {tilt:.0f} deg ({o.get('status')} {o.get('reason') or ''})"
    r.update(tip_over_mm=round(1e3 * float(work[2] - o0[2] - rim), 1), beside_mm=round(1e3 * side, 1), lower_mm=round(1e3 * float(work[2] - o0[2] - goal[2]), 1))
    return ""


def _scrape(go, row, r, w) -> str:
    t, s, g = go.sess.tooluse, r["hands"][0], r["goal"]["tool"]
    name, o0 = t.name, np.array([float(c) for c in go.port.SC.env_origin(go.inner)])
    goal, rim, wide = _source(go, t)
    if rim is None:
        return "the source's mouth is not known"
    point = lambda: o0 + np.array([float(c) for c in t.tool_now()[1]])
    dock = point()
    go.act("hand", hand=s, shape=g["shape"], value=g.get("close", -1.0))
    go.felt(s, name)
    go.by(s, np.array([0.0, 0.0, RING_UP_M[0]]), speed_m_s=0.05, use="arm", path="straight")          # (its stand holds it until it is lifted: only then it counts as in the hand)
    if not go.inner.held(name):
        go.felt(s, name)
        return "the closed hand does not take the tool out of its stand"
    for u in RING_UP_M:
        o = go.by(s, dock + np.array([0.0, 0.0, u]) - point(), speed_m_s=0.05, use="arm", path="straight")
        if not go.inner.held(name):
            return f"the tool was lost {1e3 * u:.0f} mm up in its ring ({o.get('status')} {o.get('reason') or ''})"
        if o.get("status") != "reached":
            return f"the tool did not come out of its ring ({o.get('status')} {o.get('reason') or ''} {str(o.get('contact_with') or '')[:60]})"
    if go.inner.docked.get(name):
        return "the tool is still in its stand"
    return _over_source(go, t, s, name, o0, goal, rim, wide, r)


def _swirl(go, row, r, w) -> str:
    """The vessel up off its place, upright; then the judge's count starts anew: what the start did to it is no swirl and no tilt of the model's."""
    n, s, up = w["n"], r["hands"][0], np.array([0.0, 0.0, 1.0])
    z0, cid = float(go.inner.pose(n)[0][2]), go.sess.ctx.get("container")
    if cid is not None:                                           # "where it stood" of the [target] line is where it stood before this start took it up (_reward.at)
        from rua.skills import _facts as F
        go.sess.ctx["stood"] = {("now0", cid): [float(c) for c in F.item(go.sess, cid)["base"]]}
    go.close(s, r["goal"]["hands"][s])
    go.felt(s, n)
    for d, v in ((0.02, 0.05), (w["lift_m"] - 0.02, 0.12)):
        o = go.by(s, d * up, speed_m_s=v, use="arm" if v < 0.1 else None)
        if go.ad.holding(go.bs, s) != n:
            return f"the hand does not carry it ({o.get('status')} {o.get('reason') or ''} {str(o.get('contact_with') or '')[:60]})"
    go.inner.hold(0.3)
    p, q = go.inner.pose(n)
    tilt = float(go.inner.tilt_deg(q))
    if go.ad.holding(go.bs, s) != n or float(p[2]) - z0 < w["lift_m"] - 0.015:
        return f"it is {1e3 * (float(p[2]) - z0):.0f} mm up, held: {go.ad.holding(go.bs, s) == n}"
    if tilt > 8.0:
        return f"it leans {tilt:.0f} deg in the hand"
    c = go.sess.ctx["swirl_watch"]
    new = type(c)(c.inner, c.n, c.held0, c.rest_xy)
    c.__dict__.update({k: v for k, v in new.__dict__.items() if k != "hold"}, begun_held=True)
    r["up_mm"] = round(1e3 * (float(p[2]) - z0), 1)
    return ""


def _tube_held(go, s, name) -> str:
    """'' when the closed fingertips hold the tube end as the lab's rule has it."""
    P = go.sess.plug
    go.inner.hold(0.2)
    P.sample()
    return "" if P.in_hand.get(s) == name else f"the hold rule does not have it: {[{k: v for k, v in e.items() if k != 'err'} for e in P.events[-1:]]}"


def _connect(go, row, r, w) -> str:
    P, s, g = go.sess.plug, r["hands"][0], r["goal"]
    name, to = g["tube"], g["goes"]
    go.close(s, g["hands"][s])
    go.felt(s, name)
    no = _tube_held(go, s, name)
    if no:
        return no
    go.by(s, [0.0, 0.0, 0.10], speed_m_s=0.10)
    o0, port, n = w["o0"], g["port"], np.asarray(to["axis_to"], float)
    for k in range(3):
        face, ax = (np.array(v, float) for v in P.stub_pose(name))
        o = go.carry(s, (face + o0, ax), to["to"], n, then=to["then"], speed_m_s=None if k == 0 else 0.05)
        e = P.PAS.seat_error(go.inner, name, port)
        if P.in_hand.get(s) != name:
            return f"the tube end was lost on the way ({o.get('status')} {o.get('reason') or ''})"
        there = e["across_m"] <= TUBE_LINE_M and e["angle_deg"] <= TUBE_LINE_DEG and abs(e["along_m"] - TUBE_BACK_M) < 0.006
        if there or o.get("status") == "refused":
            break
    if not there:
        return f"the nut is {1e3 * e['along_m']:.0f} mm before the port, {1e3 * e['across_m']:.0f} mm beside its line, {e['angle_deg']:.0f} deg off it ({o.get('status')} {o.get('reason') or ''})"
    P.events.clear()
    r.update(tube=name, port=port, before_mm=round(1e3 * e["along_m"], 1), beside_mm=round(1e3 * e["across_m"], 1), off_deg=e["angle_deg"])
    return ""


def _disconnect(go, row, r, w) -> str:
    P, s, g = go.sess.plug, r["hands"][0], r["goal"]
    go.close(s, g["hands"][s])
    go.felt(s, g["tube"])
    no = _tube_held(go, s, g["tube"])
    if no:
        return no
    e = P.PAS.seat_error(go.inner, g["tube"], g["port"])
    if abs(e["along_m"]) > 0.004 or e["across_m"] > 0.003:
        return f"the tube end moved on its port: {e}"
    P.events.clear()
    r.update(tube=g["tube"], port=g["port"], out_mm=round(1e3 * e["along_m"], 1))
    return ""


def _door(go, row, r, w) -> str:
    s, P = r["hands"][0], w["part"]
    v0 = w["value"]()
    o = go.close(s, r["goal"]["hands"][s])
    f = o.get("fingers_stopped") or {}
    on = go.sess._stopped_on(s, f) if any(f.values()) else {}
    if not (f.get("thumb") and any(v for k, v in f.items() if k != "thumb")):
        return f"no pinch: {o.get('message')}"[:120]
    if on.get("thumb") is None or on["thumb"] not in [v for k, v in on.items() if k != "thumb"]:
        return f"thumb and fingers are not on one thing: {on}"[:120]
    go.inner.hold(0.3)
    dv = abs(w["value"]() - v0)
    if dv > (0.003 if P.slide else math.radians(1.5)):
        return f"the part moved by {1e3 * dv:.0f} mm" if P.slide else f"the part moved by {math.degrees(dv):.1f} deg"
    r["bar"] = {"mm": w["bar_mm"], "on": on, "opening_mm": round(1e3 * float((go.ad.observe(go.bs)["hands"][s].get("opening_m") or 0.0)), 1)}
    a, c = go.bs.RA.T @ P.axis, go.there(np.eye(3), P.point + w["o0"])[0]
    r["hinge"] = {"axis": [round(float(x), 4) for x in a], "at": [round(float(x), 4) for x in c], "deg": round(math.degrees(w["target"] - v0), 1), "slide": P.slide}
    return ""


STEP = {"uncap": _uncap, "recap": _recap, "pipette": _pipette, "scrape": _scrape, "door": _door, "swirl": _swirl, "connect": _connect, "disconnect": _disconnect}


def _tubes(port, row, body, sess) -> dict:
    """The tube ends a connect can take from their pad / the one a disconnect has to take off its port, with the hand round each (body.around_tube)."""
    P, off = getattr(sess, "plug", None), row.get("verb_class") == "disconnect"
    if not getattr(P, "ends", None) or not hasattr(P, "in_hand"):
        return {"why_not": "no port of this verb has a body here"}
    if not hasattr(body, "around_tube"):
        return {"why_not": "no grip at a tube end known for this body"}
    inner, ad, bs, o0 = port._inner(), port.SC.STATE["adapter"], port.body[0], np.array([float(c) for c in port.SC.env_origin(port._inner())])
    st_ = P.PAS._state(inner)
    on = {m: (st_.get(m) or {}).get("seated") for m in sorted(P.homes)}
    end = next((p for p in P.ends if (p in on.values()) == off), None)
    if end is None:
        return {"why_not": "every port of this verb has its tube end" if not off else "no tube end sits on this port"}
    free = [h for h in ("right", "left") if not (ad.holding(bs, h) or ad.gripped(bs, h))]
    P_, n = (np.array(v, float) for v in P.port(end))
    P_, n, rows = P_ + o0, n / np.linalg.norm(n), []
    for m, at in on.items():
        face, ax = (np.array(v, float) for v in P.stub_pose(m))
        if off and at == end or not off and at is None and ax[2] > 0.99 and math.dist(face, P.homes[m]["home"]) < 0.01:
            rows.append((math.dist(face + o0, P_), m, face + o0, ax))
    goals = []
    for i, (_d, m, face, ax) in enumerate(sorted(rows, key=lambda x: x[:2])):      # one tube end after the other, the nearest to the port first
        goes = {"now": (face, ax), "to": P_ + (DRAWN_M if off else TUBE_BACK_M) * n, "axis_to": n, "then": P_ + (0.03 if off else 0.002) * n}
        of = NS._paths(inner, m)
        goals += [dict(g, turn_no=i, port=end, goes=goes, of=of) for g in body.around_tube(bs, face, ax, P.w_tube, m, free=free)]
    if not goals:
        return {"why_not": "no tube end stands on its pad" if not off else "the tube end is not where its port is"}
    return {"goals": goals, "of": (), "roots": NS.roots(port, port.body[2]), "info": {"port": end}, "how": {"gap_m": TUBE_GAP_M}, "goes": goals[0]["goes"], "o0": o0, "own": [m for m in on]}


def _lift(sess, item) -> float:
    """How far up a vessel's foot is clear of what it stands in: LIFT_M over a pad, over the rim of a rack's hole where it stands in one."""
    try:
        from rua.skills import _facts as AF

        d = AF.item(sess, item)
        rim = AF.holder_top(sess, d["base"], d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"], d["r"], (d["n"], f"{d['n']}_cap"))
        return max(LIFT_M, float(rim["z"]) - float(AF.at(sess, d["base"])[2]) + OVER_RACK_M) if rim else LIFT_M
    except Exception:  # noqa: BLE001 - stands free
        return LIFT_M


def _bar(port, row, body, sess) -> dict:
    """A door that is to be opened by its bar: the hand round it.  Read from the part itself (rua/skills/door)."""
    from rua.skills.door import facts as DF

    from .stand_clear import grip_index

    m = DF.moving(sess)
    if m is None:
        return {"why_not": "no moving part known here"}
    P, unit, part, v, target = m
    if abs(target - P.shut) <= abs(v - P.shut):
        return {"why_not": f"{unit} is to be shut: pushed, not held"}
    B, i = P.boxes(v), grip_index(P)
    big = max(range(len(B)), key=lambda k: float(np.prod(B[k][2])))
    if i == big:
        return {"why_not": f"{unit} has no bar"}
    ad, bs, inner = port.SC.STATE["adapter"], port.body[0], port._inner()
    o0, n = np.asarray(sess._o0(), float), DF.outward(P, v)
    c, R, h = B[i]
    k = int(np.argmax(h))
    x = min((j for j in range(3) if j != k), key=lambda j: abs(float(R[:, j] @ n)))           # its width across, in the leaf's plane
    z = 3 - k - x
    free = [s for s in ("right", "left") if not (ad.holding(bs, s) or ad.gripped(bs, s))]
    swing = None if P.slide or abs(float(P.axis[2])) < 0.9 else (P.point + o0, (1.0 if target > v else -1.0) * (1.0 if P.axis[2] > 0 else -1.0))
    goals = body.around_bar(bs, c + o0, R[:, k], n, (float(h[k]), float(h[x]), float(h[z])), free=free, swing=swing)
    mm = [round(2e3 * float(h[j])) for j in (k, x, z)]
    if not goals:
        return {"why_not": f"no hand pose for a bar of {mm} mm on {unit}"}
    run = inner.attach_gestures().runner
    iid, j = sess.step.get("instrument"), (sess.step.get("gesture") or {}).get("joint")
    return {"goals": goals, "of": (), "roots": NS.roots(port, port.body[2]), "info": {"part": f"{unit} {part}"}, "how": {"gap_m": NS.PART_GAP_M}, "part": P, "bar_mm": mm, "o0": o0, "target": target,
            "value": lambda: float(run.joint_value(iid, j) or 0.0)}


def _wanted(port, row, body, sess) -> dict:
    vc, inner = row.get("verb_class"), port._inner()
    if vc == "door":
        return _bar(port, row, body, sess)
    if vc in ("connect", "disconnect"):
        return _tubes(port, row, body, sess)
    if vc == "swirl":
        c, item = (getattr(sess, "ctx", None) or {}).get("swirl_watch"), row.get("item") or (row.get("args") or [None])[0]
        if c is None or c.held0:
            return {"why_not": "it is in the hand already" if c is not None else "no swirl is counted here"}
        w = NS.wanted(port, dict(row, verb_class="pick", item=item), body, sess, held=True)
        return w if w.get("why_not") else dict(w, n=c.n, lift_m=_lift(sess, item))
    w = NS.wanted(port, row, body, sess, held=True)
    if w.get("why_not"):
        return w
    if vc in ("pipette", "scrape"):
        go, t, o0 = Go(port, sess, body), sess.tooluse, np.array([float(c) for c in port.SC.env_origin(inner)])
        goal, rim, _wide = _source(go, t)
        if rim is None:
            return {"why_not": "the source's mouth is not known"}
        if vc == "scrape":
            w["how"] = {"gap_m": BLADE_GAP_M}
        w["goes"] = {"now": (o0 + np.array([float(c) for c in t.tool_now()[1]]), go.axis_up()), "to": o0 + np.array([goal[0], goal[1], rim + OVER_TIP_M]), "then": o0 + goal}
        return w
    small = float(os.environ.get("HOST2_HELD_CAP_MIN_MM", "0") or 0)    # a small cap given over its thread fell out of the fingers at the first turn in 19 of 19 starts; until the search tries a turn itself these begin from the far start
    if vc == "recap" and (w["info"].get("cap_mm") or [99.0])[0] < small:
        return {"why_not": f"a cap {w['info']['cap_mm'][0]:.0f} mm wide: none held under {small:.0f} mm", "info": w["info"]}
    w["n"] = inner.scene.containers[row.get("item")]
    w["thread"] = pr = inner.P(f"{w['n']}/ScrewCap")
    if pr is None or getattr(pr, "twist", None) is None:
        return {"why_not": "no thread here"}
    if (inner.cap_on(w["n"]) is not False) != (vc == "uncap"):
        return {"why_not": "the cap is off already" if vc == "uncap" else "the cap is on already"}
    e = int(getattr(inner, "env_index", 0))

    def seat():
        p, q = pr.seat_pose_w()
        return np.array([float(c) for c in p[e]]), body.KM.quat_to_mat([float(c) for c in q[e]])[:, 2]
    w["seat"] = seat
    if vc == "recap":
        p, up = seat()
        v = NS._pose(inner, f"{w['n']}_cap")
        if (w["info"].get("cap_mm") or [99.0])[0] <= 1e3 * body.NIP_THIN_M:
            w["how"] = {"gap_m": THIN_GAP_M}
        w["goes"] = {"now": (v[:3], body.KM.quat_to_mat(v[3:7])[:, 2]), "to": p + OVER_CAP_M * up, "axis_to": up, "then": p + 0.004 * up}
    return w


def kind_of(grip) -> str:
    """A grip's name without its hand."""
    return re.sub(r"_(left|right)(?=_|$)", "", str(grip))


def begin(port, row, sess=None) -> dict:
    """On the simulator's thread, in inference mode, after the verb's contact sensing was made and before its facts and state are read (nearstart.begin calls it)."""
    t0, vc = time.time(), row.get("verb_class")
    rec = {"start": "far", "asked": LEVEL}
    if vc not in CLASSES or sess is None:
        return dict(rec, why_not=f"no held start for {vc}")
    body = NS.body_side(getattr(port.SC.STATE["adapter"], "name", None))
    if body is None or not hasattr(port.body[0], "K"):
        return dict(rec, why_not="this body has no held starts")
    was = None
    try:
        if vc == "pour":
            from . import heldpour as HP

            return HP.begin(port, row, sess, body, rec)
        if vc == "recap":                                      # HOST2_CAP_PAIR: a small vial, the other hand on its glass
            from . import heldpair as HQ

            two = HQ.begin(port, row, sess, body, rec)
            if two is not None:
                return two
        w = _wanted(port, row, body, sess)
        if w.get("why_not"):
            return dict(rec, why_not=w["why_not"])
        was, go, tried, info, closed = Before(port, sess, w.get("thread")), Go(port, sess, body), [], dict(w.get("info") or {}), 0
        leads, slips = {}, {}
        go.until = t0 + HARD_S
        go.way = way = WAYS.begin(go, w, vc)                   # HOST2_START_WAY: grips from which the tool also gets to the receiver go first
        ad, bs, how = go.ad, go.bs, dict(w.get("how") or {})
        if any(ad.holding(bs, s) or ad.gripped(bs, s) for s in ("left", "right")):
            how["other"] = ("as it is",)
        for strict, turn in WAYS.rounds({g.get("turn_no", 0) for g in w["goals"]}, way):
            goals, places = [g for g in w["goals"] if g.get("turn_no", 0) == turn], list(w["roots"])
            while goals and places and closed < TRIES and time.time() - t0 < LIMIT_S and not (strict and way.late(t0)):
                kw = dict(how, gap_m=NS.PAIR_GAP_M) if len(goals[0]["hands"]) > 1 else how
                cands = (way.spare.pop(turn, None) if way is not None and not strict else None) or body.postures(bs, goals, list(places), of=goals[0].get("of") or w["of"], info=info, **kw)
                been = {c["root"][0] for c in cands}
                if w.get("goes"):                          # a grip that leads nowhere is not closed
                    for c in cands:
                        key = (c["goal"]["id"], c["root"][0])
                        if key not in leads:
                            leads[key] = go.leads(c, c["goal"].get("goes") or w["goes"])
                    cands = [c for c in cands if not leads[(c["goal"]["id"], c["root"][0])]]
                    goals = [g for g in goals if go.shut.get(g["id"], 0) < 2]
                if strict:
                    if cands:
                        way.spare.setdefault(turn, list(cands))
                    cands = [c for c in cands if not way.no(c)]
                other = False
                while cands and closed < TRIES and time.time() - t0 < LIMIT_S:
                    r = NS._try(port, body, cands, "near2", tried)
                    if r["start"] == "far":
                        break
                    r["goal"], cands = cands[r["at"]]["goal"], cands[r["at"] + 1:]
                    same = lambda g: (g["id"], g.get("turn"), g.get("lift_mm"), g.get("off_mm"), g.get("deep_mm"))
                    cands = [c for c in cands if same(c["goal"]) != same(r["goal"]) or c["root"][0] != r["base"]]      # another try is another grip
                    closed, first = closed + 1, len(go.log)
                    why = STEP[vc](go, row, r, w)
                    if not why:                            # nothing else may have been moved for it
                        own = [n for n in (w.get("n"), getattr(getattr(sess, "tooluse", None), "name", None), r["goal"].get("tube")) if n]
                        gone = [n for n in A.disturbed(port, was.snap, own) if not (vc == "door" and ":" in n)]
                        why = f"moved {gone[:3]}" if gone else ""
                    if not why:
                        r.pop("goal")
                        return dict(rec, **{**r, "start": LEVEL}, acts=go.log[first:], **({"tried": tried} if tried else {}), look={k: v for k, v in info.items() if k in ("cap_mm", "cap_on", "free", "goals", "hand_fits", "gap_m", "tool", "part")},
                                    s=round(time.time() - t0, 2))
                    tried.append(f"{r['grip']} {r['turn_deg']}{'' if r.get('lift_mm') is None else ' +' + str(r['lift_mm']) + ' mm'} at {r['base']}: {why} [{'; '.join(go.log[first:])}]"[:400])
                    was.back()
                    if "does not count" in why:            # twice the same way of gripping that the thread does not count: another way, also where this one has more places
                        k = kind_of(r["grip"])
                        slips[k] = slips.get(k, 0) + 1
                        if slips[k] == 2:
                            goals, other = [g for g in goals if kind_of(g["id"]) != k], True
                            break
                if not other:                              # nothing came of the places these postures stand at: the ones after them (12-23: a spatula's arm at its end 80 mm up, from the first place each time)
                    places = [p for p in places if p[0] not in been] if been else []
        dead = [f"{k[0]} at {k[1]} does not fit where it goes: {v}" for k, v in leads.items() if v]
        return dict(rec, why_not=("; ".join(tried + dead[:4])[:900] if tried or dead else ("the hand has no room at it from any side" if info.get("hand_fits") == 0 else "no free posture")), look={**{k: info.get(k) for k in ("tool", "goals", "hand_fits", "hand_best_mm", "gap_m", "free", "ik", "roots", "out_of_time") if k in info}, "near": dict(list((info.get("near") or {}).items())[:3])}, s=round(time.time() - t0, 2))
    except Exception as exc:  # noqa: BLE001 - a start must never cost a verb: it then begins as usual
        import traceback

        try:
            if was is not None:
                was.back()
        except Exception:  # noqa: BLE001 - nothing had been moved
            pass
        return dict(rec, why_not=f"{type(exc).__name__}: {exc}"[:200], trace=traceback.format_exc()[-700:], s=round(time.time() - t0, 2))
