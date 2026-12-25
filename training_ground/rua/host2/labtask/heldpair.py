"""A recap of a small vial that begins with the other hand already on its glass (training only, off unless the driver asks: the stage "held" of the class recap,
heldstart.py; HOST2_CAP_PAIR=1).

A cap under 25 mm on a light vial that stands free was closed by one hand in 0 of 19 honest tries, by two hands in 5 of 6 (Parr k 156): one hand holds the glass, the
other screws.  This start is the moment before the first stroke of those runs: the vial in one hand, upright before the chest, the cap between two fingertips of the other, over the
middle of the mouth and on the start of its thread (nothing counted yet), the wrist wound up so that a whole stroke is free.  Where the vial and its cap are is read from the scene;
where the hands go is the body's (CAP_PAIR, nip_at in rua/bodies/<body>/nearstart.py; a body without them has no such start).  From the wheels' place on (set, like a walk of a
training) everything is the body's own controls on the running scene, as by hand: one hand lifts the vial by its glass, the other takes it from the side, the first fetches the cap.
Each thing is held by its contacts or not at all.  Whatever slips, tips or is pushed is taken back and the recap begins far, as without this file."""
from __future__ import annotations

import math
import os
import time

import numpy as np

from rua.api import SMALL_CAP_M as CAP_M          # caps narrower than this: one number for the start and for the calls a recap has

from . import assist as A, nearstart as NS

ON = os.environ.get("HOST2_CAP_PAIR", "0")      # 0: none; 1: the vials whose row in the body's table was shown by hand; 2: its other rows as well (trials)
LIMIT_S, HARD_S, TRIES = 60.0, 240.0, 2      # wall: no second try after LIMIT_S; given up altogether at HARD_S (some 25 controls, 70 s in all on the crowded machine 12-23)
LOW_M = 0.012                  # the cap lies this much under the place where the vial stands: on another surface, the step between them
STAND_V = 3                     # places of the wheels tried
TALL_M = 0.120                  # the vial is lifted this far straight up, out of a tray or from between its neighbours
OVER_M = (0.0035, 0.0065)       # the cap's rim over its seat: on the start of its thread (thread_start_m 5 mm; rua/host2/cap_thread.py counts up to 7 mm)
BESIDE_M, LEAN_DEG, CAP_LEAN_DEG = 0.001, 4.0, 9.0      # the cap this near the middle of the mouth, the vial this upright, the cap this much in line with it
ROOM_DEG = 70.0                 # so far the arm can screw on in one go
UP = np.array([0.0, 0.0, 1.0])


class Lost(Exception):
    """What went wrong with this try."""


def row_for(body, cap_m, on=None):
    """The body's way for a cap this wide, or None."""
    on = ON if on is None else on
    if on not in ("1", "2") or not cap_m or cap_m >= CAP_M:
        return None
    return next((g for g in getattr(body, "CAP_PAIR", ()) if g["width"][0] <= cap_m <= g["width"][1] and (g.get("shown") or on == "2")), None)


def lean_deg(a, b=UP) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


class Pair:
    def __init__(self, go, cid, d, g, thread):
        self.go, self.cid, self.n, self.g, self.thread = go, cid, d["n"], g, thread
        self.s, self.o = g["turner"], g["holder"]                                # the hand that screws, the hand on the glass
        self.o0 = np.array([float(c) for c in go.port.SC.env_origin(go.inner)])
        self.glass, self.cap_w, self.seat_m = 2.0 * float(d["r"]), 2.0 * float(d["cap"]["r"]), float(d["spec"]["cap_seat_m"][2])
        self.hold_up, self.take_up = g["hold_up"] * self.seat_m, g["take_up"] * self.seat_m
        self.e = int(getattr(go.inner, "env_index", 0))
        self.place = self.vial()[0]                                              # where it stands before it is taken up

    # ---- where things are (world)
    def act_w(self, p):
        """A point given in the action frame, in the world."""
        return self.go.bs.RA @ np.asarray(p, float) + self.go.bs.oA

    def vial(self):
        """(centre of its foot, its axis)"""
        p, q = self.go.inner.pose(self.n)
        R = self.go.body.KM.quat_to_mat([float(c) for c in q])
        return np.array([float(c) for c in p]) + self.o0, R[:, 2]

    def cap(self):
        """(centre of the cap's rim, its axis)"""
        v = NS._pose(self.go.inner, f"{self.n}_cap")
        return np.array(v[:3], float), self.go.body.KM.quat_to_mat(v[3:7])[:, 2]

    def seat(self):
        p, q = self.thread.seat_pose_w()
        return np.array([float(c) for c in p[self.e]]), self.go.body.KM.quat_to_mat([float(c) for c in q[self.e]])[:, 2]

    # ---- one control each
    def nip(self, side, wide_m):
        """Thumb and index of a hand to this opening (m); under 0: until they stop."""
        return self.go.act("hand", hand=side, shape="nip", value=self.go.body.nip_open(wide_m))

    def to(self, side, point, yaw, why=None, al=0.0, back=0.0, wide=None, **kw):
        """The two fingertips of a hand to a point (world).  why: what is said when it does not get there (None: the caller looks)."""
        R, p = self.go.body.nip_at(self.go.bs, side, point, yaw, al, wide or self.g["aim_m"], back)
        o = self.go.move(side, R, p, use="arm", **kw)
        if why is not None and o.get("status") != "reached":
            raise Lost(f"{why}: {o.get('status')} {o.get('reason') or ''} {str(o.get('message') or '')[:120]}")
        return o

    def first(self, side, point, yaws, why, **kw):
        """The first of these turns with which the hand gets there."""
        for y in yaws:
            o = self.to(side, point, y, **kw)
            if o.get("status") == "reached":
                return y
        raise Lost(f"{why}: {o.get('status')} {o.get('reason') or ''} {str(o.get('message') or '')[:120]}")

    def at_glass(self, point, why, back=0.0, wide=None, **kw):
        return self.to(self.o, point, self.g["hold_yaw"], why, al=self.g["hold_al"], back=back, wide=wide or self.glass, **kw)

    def level(self, side, up_m, tol=2.0):
        """What the hand holds turned upright about the point where it holds it."""
        f, a = self.vial()
        a, c = self.go.bs.RA.T @ a, [round(float(v), 4) for v in self.go.bs.RA.T @ (f + a * up_m - self.go.bs.oA)]
        lx, ly = math.degrees(math.atan2(a[0], a[2])), math.degrees(math.atan2(a[1], a[2]))
        for axis, deg in (([1.0, 0.0, 0.0], ly), ([0.0, 1.0, 0.0], -lx)):
            if abs(deg) > tol:
                self.go.act("turn", hand=side, axis=axis, angle_deg=round(deg, 1), center=c, speed_deg_s=30.0)

    def has(self, side, name) -> bool:
        return name in (self.go.ad.holding(self.go.bs, side), self.go.ad.gripped(self.go.bs, side))

    # ---- the way there
    def reach(self, point, yaws, root, at) -> tuple:
        """(what is wrong with the last, []) or ('', the turns with which hand and fingers stand clear at the point, the wheels at root).  at: the thing the fingers are there for."""
        why, good, body = "", [], self.go.body
        for y in yaws:
            no = body.nip_clear(self.go.bs, self.s, *body.nip_at(self.go.bs, self.s, point, y, 0.0, self.g["aim_m"]), self.cap_w + self.g["wide_by"], at=(at,), root=root)
            why, good = no or why, good + ([] if no else [y])
        return ("", good) if good else (why, [])

    def stand(self) -> str:
        """The wheels where the vial is taken from, as a walk would put them; the label of the place."""
        from . import heldpour as HP

        go, bs, ad, inner = self.go, self.go.bs, self.go.ad, self.go.inner
        st, foot, places = go.port.SC.stations(inner).get(go.port.body[2]), self.vial()[0], []
        if st and getattr(ad, "v_default", None) is not None:
            def origin(u, v):
                x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], float(u), float(v), st["facing_yaw"], st["direction_xy"])
                return np.array([x + self.o0[0], y + self.o0[1], float(bs.oA[2])])
            least = float(ad.spec.base_v_range_m[0])
            seen = lambda u, v: bs.RA.T @ (foot - origin(u, v))
            a0, a1 = seen(0.0, ad.v_default), seen(0.1, ad.v_default)
            u = (self.g["stand"][1] - a0[1]) * 0.1 / (a1[1] - a0[1])
            v = max(least, min(least + 0.3, ad.v_default + self.g["stand"][0] - a0[0]))
            for du, dv in ((0.0, 0.0), (0.05, 0.0), (-0.05, 0.0), (0.0, 0.03))[:STAND_V]:
                places.append((f"u {u + du:.3f} v {v + dv:.3f}", bs.root_R.copy(), bs.root_p + (origin(u + du, v + dv) - bs.oA)))
        places.append(("here", bs.root_R.copy(), bs.root_p.copy()))
        no = []
        for root in places:
            why, self.yaws_v = self.reach(foot + UP * self.take_up, self.g["take_yaw"], root, self.n)
            if not why:
                why, self.yaws_c = self.reach(self.cap()[0] + UP * self.g["cap_up"], self.cap_yaws(self.cap()[0]), root, f"{self.n}_cap")
                why = why and "at the cap " + why
            if why:
                no.append(f"{root[0]}: {why}")
                continue
            if np.linalg.norm(root[2] - bs.root_p) < 0.005:
                return root[0]
            hit = HP.wheels(go, root)
            if not hit:
                return root[0]
            no.append(f"touches {hit[:2]} at {root[0]}")
        raise Lost("no place of the wheels: " + "; ".join(no)[:300])

    def take(self):
        """The screwing hand lifts the vial by its glass from above and brings it before the chest."""
        g, go, s, o = self.g, self.go, self.s, self.o
        lean = dict(height_m=0.0, lean_deg=g["lean_deg"], turn_deg=0.0)
        if go.act("posture", keep_hands=True, **lean).get("status") != "reached":
            go.act("move", hand=o, xyz=list(g["aside_up"]), yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, use="arm")
            r = go.act("posture", keep_hands=False, **lean)
            if r.get("status") != "reached":
                raise Lost(f"the trunk does not lean: {r.get('reason')}")
        self.nip(s, self.cap_w + g["wide_by"])
        self.nip(o, g["open_m"])
        foot = self.vial()[0]
        for y in self.yaws_v:
            r = self.to(s, foot + UP * (self.take_up + 0.080), y)
            if r.get("status") == "reached" and self.to(s, foot + UP * self.take_up, y, speed_m_s=0.08).get("status") == "reached":
                break
        else:
            raise Lost("the hand does not get to the vial from above")
        self.nip(s, self.glass - g["firm_by"])
        self.to(s, foot + UP * (self.take_up + TALL_M), y, "the vial up", speed_m_s=0.10)
        if self.vial()[0][2] - foot[2] < 0.6 * TALL_M:
            raise Lost("the vial did not come up with the hand")
        top = self.act_w(g["before"]) + UP * self.take_up
        if self.to(s, top, g["screw_yaw"], speed_m_s=0.12).get("status") != "reached":
            self.to(s, top, y, "before the chest", speed_m_s=0.12)
            self.to(s, top, g["screw_yaw"], "turned before the chest", speed_m_s=0.12)
        if np.linalg.norm(self.vial()[0] - self.act_w(g["before"])) > 0.020:
            raise Lost("the vial was lost on the way before the chest")
        self.level(s, self.take_up)

    def give(self):
        """The other hand takes it by the glass from the side, the first one lets go."""
        g, s, o = self.g, self.s, self.o
        f, a = self.vial()
        for back in g["backs"]:
            r = self.at_glass(f + a * self.hold_up, None, back=back, wide=g["open_m"])
            if r.get("status") == "reached":
                break
        else:
            raise Lost(f"the other hand does not get beside the glass: {r.get('status')} {r.get('reason') or ''} {str(r.get('message') or '')[:100]}")
        self.at_glass(f + a * self.hold_up, "the other hand at the glass", speed_m_s=0.06)
        r = self.nip(o, self.glass - g["hold_by"])
        if float(r.get("measured_opening_m") or 0.0) < g["mid"] * self.glass or not self.has(o, self.n):
            raise Lost(f"the other hand does not hold the glass (its tips {1e3 * float(r.get('measured_opening_m') or 0.0):.1f} mm apart)")
        self.nip(s, self.cap_w + g["loose_by"])
        if not self.has(o, self.n) or np.linalg.norm(self.vial()[0] - f) > 0.020:
            raise Lost("the vial was lost when the first hand let go")
        self.go.by(s, 0.06 * UP, speed_m_s=0.15, use="arm")

    def cap_yaws(self, c):
        """The turns of the hand at the cap, in the order tried.  A cap that lies lower than the vial stood (on the bench, the vial on its pad): along that step first, not over it."""
        g, to = self.g, self.go.bs.RA.T @ (self.place - c)
        if to[2] < LOW_M:
            return g["cap_yaw"]
        return sorted((*g["cap_yaw"], *g["cap_yaw_low"]), key=lambda y: round(math.cos(math.radians(y) - math.atan2(to[1], to[0])), 3))

    def fetch(self):
        """The cap taken up from where it lies, both hands before the chest again."""
        g, go, s = self.g, self.go, self.s
        wait = self.act_w(np.array(g["before"]) + np.array(g["wait"]))
        self.first(s, wait, g["take_yaw"], "the hand back from the vial")
        self.at_glass(self.act_w(g["aside"]) + UP * self.hold_up, "the vial aside", speed_m_s=0.20)
        for i in range(3):                                 # a light cap that slipped back stands where it was: taken again
            c, ax = self.cap()
            if lean_deg(ax) > 20.0:
                raise Lost("the cap lies on its side")
            self.nip(s, self.cap_w + g["wide_by"])
            for y in self.yaws_c if i == 0 else self.cap_yaws(c):
                r = self.to(s, c + 0.080 * UP, y)
                if r.get("status") == "reached" and (r := self.to(s, c + g["cap_up"] * UP, y, speed_m_s=0.06)).get("status") == "reached":
                    break
            else:
                raise Lost(f"the hand does not get to the cap: {r.get('status')} {r.get('reason') or ''} {str(r.get('message') or '')[:100]}")
            self.nip(s, self.cap_w - g["light_by"])
            go.act("hold", steps=30)
            self.to(s, c + 0.070 * UP, y, speed_m_s=0.06)
            if self.cap()[0][2] - c[2] > 0.040:
                break
        else:
            raise Lost("the cap did not come up with the hand")
        self.first(s, wait, g["wait_yaw"], "the cap away from the bench")
        self.at_glass(self.act_w(g["before"]) + UP * self.hold_up, "the vial back before the chest", speed_m_s=0.12)
        if not self.has(self.o, self.n) or not self.has(s, f"{self.n}_cap"):
            raise Lost("vial or cap was lost on the way")
        self.level(self.o, self.hold_up)

    def over(self):
        """The cap over the mouth, the hand wound back, the cap down onto the start of the thread and its middle over the mouth's."""
        g, go, s = self.g, self.go, self.s
        up = self.seat_m + self.start_m() + g["cap_up"] + 0.0007
        f, a = self.vial()
        for more in (0.035, 0.015):
            r = self.to(s, f + a * (up + more), g["screw_yaw"], speed_m_s=0.15)
            if r.get("status") == "reached":
                break
        else:
            raise Lost(f"the cap over the mouth: {r.get('status')} {r.get('reason') or ''} {str(r.get('message') or '')[:120]}")
        r = go.act("turn", hand=s, axis=[0.0, 0.0, 1.0], angle_deg=g["wind_deg"], center=[round(float(v), 4) for v in go.bs.RA.T @ (f + a * (up + more) - go.bs.oA)], speed_deg_s=90.0)
        if r.get("status") != "reached":
            raise Lost(f"the wrist is not wound up: {r.get('status')} {r.get('reason') or ''} {str(r.get('message') or '')[:100]}")
        y = g["screw_yaw"] + g["wind_deg"]
        f, a = self.vial()
        self.to(s, f + a * up + go.body.level_dir(go.bs, y) * g["fwd_m"], y, "the cap down on the mouth", speed_m_s=0.04)
        self.middle()
        if lean_deg(self.cap()[1], self.seat()[1]) > 0.5 * CAP_LEAN_DEG:        # it hangs askew in the fingers: they let it sit down on the mouth and take it again, as between two strokes
            self.nip(s, self.cap_w + g["loose_by"])
            f, a = self.vial()
            self.to(s, f + a * (float((self.cap()[0] - f) @ a) + g["cap_up"] - 0.001) + go.body.level_dir(go.bs, y) * g["fwd_m"], y, speed_m_s=0.04)
            self.nip(s, self.cap_w - g["light_by"])
            self.middle()

    def middle(self):
        """The cap in the fingers over the middle of the mouth, on the start of the thread."""
        go, s = self.go, self.s
        for _ in range(4):                                 # by where the cap itself is; lifted a little while it goes across, else it catches on the rim
            d, across, along = self.off()
            if np.linalg.norm(d) > 0.020:
                raise Lost("the cap was lost over the mouth")
            if across < 0.0007 and abs(along) < 0.0012:
                break
            f, a = self.vial()
            r = go.by(s, d - along * a + a * (0.0015 if along > -0.0025 else 0.0) if across >= 0.0007 else along * a, use="arm", path="straight", speed_m_s=0.03)
            if r.get("status") != "reached":
                break

    def start_m(self) -> float:
        return float(getattr(self.thread.cfg, "thread_start_m", 0.005))

    def off(self):
        """(from the cap to its place on the start of the thread, how much of it across, how much along the vial's axis)"""
        at, a = self.seat()
        d = at + a * (self.start_m() - 0.0005) - self.cap()[0]
        along = float(d @ a)
        return d, float(np.linalg.norm(d - along * a)), along

    def check(self) -> dict:
        """What the start is, measured after a moment of rest; Lost when it is not what it should be."""
        from rua.host2 import cap_thread as CT

        go = self.go
        go.act("hold", steps=30)
        (at, a), (c, ca) = self.seat(), self.cap()
        d = c - at
        along = float(d @ a)
        across, lean, askew = float(np.linalg.norm(d - along * a)), lean_deg(a), lean_deg(ca, a)
        if not (self.has(self.o, self.n) and self.has(self.s, f"{self.n}_cap")):
            raise Lost("vial or cap is not in its hand")
        if not OVER_M[0] <= along <= OVER_M[1] or across > BESIDE_M or np.linalg.norm(d) >= CT.limit_m(go.inner, self.n, self.thread.cfg):
            raise Lost(f"the cap is {1e3 * along:.1f} mm over its seat, {1e3 * across:.1f} mm beside the middle")
        if lean > LEAN_DEG or askew > CAP_LEAN_DEG:
            raise Lost(f"the vial leans {lean:.0f} deg, the cap {askew:.0f} deg on it")
        n = go.sess._cap_count()
        if not n.get("cap_gripped") or float(n.get("cap_count_deg") or 0.0) > 1.0:
            raise Lost(f"the thread's grip does not count or has counted: {n}"[:160])
        room = float(go.body.wound(go.bs, self.s, c))
        if room < ROOM_DEG:
            raise Lost(f"the arm can screw on {room:.0f} deg only")
        return {"over_mm": round(1e3 * along, 1), "beside_mm": round(1e3 * across, 1), "lean_deg": round(lean, 1), "askew_deg": round(askew, 1), "turn_room_deg": round(room)}


def begin(port, row, sess, body, rec):
    """As heldstart.begin, for the recap of a small vial; None: not this file's (the caller goes on as before)."""
    from rua.skills import _facts as F

    from . import heldstart as HS

    if ON not in ("1", "2") or not getattr(body, "CAP_PAIR", None):
        return None
    inner, cid = port._inner(), row.get("item")
    d = F.item(sess, cid)
    c = d.get("cap")
    if c is None or c["on"] or (d.get("spec") or {}).get("kind") != "vial" or (g := row_for(body, 2.0 * float(c["r"]))) is None:
        return None
    t0, thread, ad, bs = time.time(), inner.P(f"{d['n']}/ScrewCap"), port.SC.STATE["adapter"], port.body[0]
    info = {"cap_mm": [round(2e3 * float(c["r"]), 1)], "cap_on": False}
    if thread is None or getattr(thread, "twist", None) is None:
        return dict(rec, why_not="no thread here", look=info)
    if any(ad.holding(bs, s) or ad.gripped(bs, s) for s in ("left", "right")):
        return dict(rec, why_not="the hands are not empty", look=info)
    if d["tilt"] > 5.0 or lean_deg(c["axis"]) > 5.0:
        return dict(rec, why_not="the vial or its cap does not stand upright", look=info)
    stood, tried = {"where": d["where"], "base": [float(x) for x in d["base"]]}, []
    was, go = HS.Before(port, sess, thread), HS.Go(port, sess, body)
    go.until = t0 + HARD_S
    try:
        while len(tried) < TRIES and (not tried or time.time() - t0 < LIMIT_S):
            first, pair = len(go.log), Pair(go, cid, d, g, thread)
            try:
                base = pair.stand()
                pair.take()
                pair.give()
                pair.fetch()
                pair.over()
                got = pair.check()
                gone = A.disturbed(port, was.snap, [d["n"]])
                if gone:
                    raise Lost(f"moved {gone[:3]}")
            except Lost as why:
                tried.append(f"{g['id']}: {why} [{'; '.join(go.log[first:])[-500:]}]")
                was.back()
                continue
            sess.ctx["stood"] = stood                      # for the facts (rua/skills/_facts.py cap): where the judge asks it to stand again
            return dict(rec, start=HS.LEVEL, grip=g["id"], hands=[pair.o, pair.s], base=base, **got, acts=go.log[first:], **({"tried": tried} if tried else {}), look=info, s=round(time.time() - t0, 2))
    except BaseException:
        was.back()
        raise
    return dict(rec, why_not="; ".join(tried)[:1500], look=info, s=round(time.time() - t0, 2))
