"""A pour that begins with the vessel over the receiver's mouth (12-23 "nearstart"; training only, off unless the driver asks: the stage "held" of the class pour, heldstart.py).

The vessel is in the hand already when a pour begins (pick or hand-over).  This start brings it to where the tilting begins: level, its mouth's middle over the receiver's, when it is short
enough for that; a long one leans beside the receiver, its lip over the mouth, by less than what makes its liquid run.  Nothing has flowed.  The place is one from which the hand can tilt the
vessel about its lip until the asked amount is out (the body's own check of the joints at several tilts; nothing is said about it to the model).  The body's own controls bring it there on
the running scene; whatever slips, is pushed or spilled is taken back, the watch over the liquid too, and the next place is tried; else the pour begins as usual."""
from __future__ import annotations

import itertools
import math
import os
import time

import numpy as np

from . import assist as A, nearstart as NS

LIMIT_S, PLAN_S, TRIES = 60.0, 30.0, 4        # wall: no further place is tried after LIMIT_S; looking for places takes at most PLAN_S
FOOT_M = 0.015                  # the foot of a level vessel this far over the receiver's rim
LEVEL_M = 0.085                 # a vessel whose mouth would then be higher than this over the rim leans instead
ABOVE = (0.060, 0.100, 0.150, 0.185)      # the lip of a leaning vessel over the rim (by hand 40 .. 120 mm, into a tube on a balance 183; the lab allows 200)
LEANS = (30, 40, 50, 60)        # deg, the first that leaves the receiver ROOM_M
STEEP_BY = 5                    # deg: the steepest start, RUNS_DEG short of the first drop, in steps of this
ROOM_M = 0.008
RUNS_DEG = 12.0                 # and this much less than the tilt at which the liquid begins to run
PAST_DEG = 4.0                  # the hand must get this far beyond the tilt at which the asked amount is out
NECK_M = 0.030                  # below its rim a bottle is its neck for this far, then its body
PLACES = ((0.0, 0.0), (0.2, 0.0), (-0.2, 0.0), (0.1, 0.0), (-0.1, 0.0), (0.2, 0.04), (-0.2, 0.04), (0.35, 0.0), (-0.35, 0.0))      # (along the station's front, back) after the place where it stands
FAR_N = 10                      # so many ways out of reach and nothing else from one place: the next place
HEADINGS = ((90, -90), (45, 135, -45, -135, 0, 180))  # the way the mouth goes, deg from straight ahead towards the hand's own side; the second row when the first had nothing anywhere
TURNS = ((0, 30, -30), (0, 30, -30, 60, -60, 90, -90))      # of the upright vessel in the hand about the upright axis, from how it is held now
STEPS = (0.0, 0.25, 0.5, 0.75, 1.0)      # of the way from the tilt it begins with to the last one
THERE_M, THERE_DEG = 0.006, 8.0        # a small thing gives a little between two fingertips
UP = np.array([0.0, 0.0, 1.0])
ACROSS = 0.55                   # HOST2_POUR_ACROSS: |cos| between the axis the vessel is leaned about and the line through the two ends that hold it, up to here the lean goes across that line
ACROSS_S = 0.5                  # of the time to look: then the other turns are asked


ACROSS_KINDS = ("labware.radleys_rr99070_rbf_50ml",)      # the 50 mL round flask alone: every other pour's start stays as it was


def across_on(kind) -> bool:
    """HOST2_POUR_ACROSS=1 (default 0), for a vessel of that catalogue kind."""
    return os.environ.get("HOST2_POUR_ACROSS", "0") == "1" and kind in ACROSS_KINDS


def axle(bs, side, name):
    """The line through the two finger ends when the thumb and one finger alone hold the thing (unit, world); None: more of the hand is on it.
    (12-24: a 50 mL round flask held by its neck this way, 17 mL in it, leaned about that line: the hand turned 70 deg, the flask 4, it swung in the fingers and was lost; leaned
    across it, the same hold: 0.1 deg.  About the line there is only the friction of two ends; across it they bear the weight as a pair.)"""
    try:
        from rua.bodies.unitree_g1d_dex3 import spec as S

        on = [f for f, n in bs._finger_on(side, name).items() if n >= S.HOLD_FINGER_N]
        if len(on) != 2 or "thumb" not in on:
            return None
        table = bs._faced(side)[0]
        a, b = (bs.RA @ bs._pad(side, f, table) for f in on)
    except (AttributeError, KeyError):                                       # a hand without these fingers: as before
        return None
    return (a - b) / max(1e-9, float(np.linalg.norm(a - b)))


def tilted(heading, t):
    """The rotation that tilts the upright by t (rad) towards the horizontal direction `heading` (unit vector)."""
    a = np.cross(UP, heading)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * K @ K


def leans_first() -> bool:
    """HOST2_POUR_LEANS_FIRST=1 (default 0): a short vessel that has room level AND leaning over the receiver is brought there leaning, as every longer one is.
    (Only the order of the starts asked for: which are allowed, and the judge, stay.  With the ester's waste bottle at the front of its place, HOST2_WASTE_FRONT=1, a 2 mL vial fits level for the
    first time, stands upright over the mouth, and the learned policy then turned it back up 31 of 44 times, 2 of 9 pours lost; leaning 30 deg at the old place 24 of 24: an earlier check, 12-24.)"""
    return os.environ.get("HOST2_POUR_LEANS_FIRST", "0") == "1"


class Held:
    """The vessel in the hand and the receiver's mouth (world), and where the hand is for a tilt about the lip."""

    def __init__(self, go, w, side):
        from matterix_tasks.chemlab_embodied import pour_check as PC
        from rua.skills import _facts as F, _reward as RW

        self.go, self.w, self.side, inner = go, w, side, go.inner
        self.o0, sc = np.array([float(c) for c in go.port.SC.env_origin(inner)]), inner.scene
        self.pr, op = PC.profile(sc.assets[w.src]), PC.opening(sc.assets[w.tgt])
        self.known = self.pr is not None and op is not None
        if not self.known:
            return
        name = {v: k for k, v in (getattr(sc, "containers", None) or {}).items()}
        a, b = F.item(go.sess, name.get(w.src, w.src)), F.item(go.sess, name.get(w.tgt, w.tgt))
        self.z, self.r, self.wide, self.off = float(self.pr["z_lip"]), float(self.pr["r_lip"]), float(op[1]), RW.base_offset(inner, w.src)
        self.long, self.fat = float(a["h"] or self.z), max(float(a["r"] or 0.0), self.r)
        self.rim, self.body = b["base"] + b["axis"] * op[0] + self.o0, max(float(b["r"] or 0.0), self.wide)
        R, p = go.hand(side)
        base, Rv = self.vessel()
        self.Rh, self.ph = Rv.T @ R, Rv.T @ (p - base)                       # the hand in the vessel's frame
        kind = getattr((getattr(getattr(inner, "world", None), "containers", None) or {}).get(name.get(w.src, w.src)), "type_id", None)
        ln = axle(go.bs, side, w.src) if across_on(kind) else None
        self.line = None if ln is None else Rv.T @ ln                        # the two ends' line in the vessel's frame

    def vessel(self):
        """(foot, R) of the held vessel now, world."""
        from rua.isaac import observe as OB

        p, q = self.go.inner.pose(self.w.src)
        R = OB.qmat([float(c) for c in q])
        return np.array([float(c) for c in p]) + self.o0 - R[:, 2] * self.off, R

    def lip(self):
        """(lowest point of the inner lip, world; tilt in deg) now, as the judge reads it."""
        from matterix_tasks.chemlab_embodied import pour_check as PC

        p, q = self.go.inner.pose(self.w.src)
        x, th = PC.lip_point(self.pr, [float(c) for c in p], [float(c) for c in q], self.off)
        return np.array([float(c) for c in x]) + self.o0, math.degrees(th)

    def hand_at(self, turn, heading, t, at, centre):
        """The hand's (R, p) when the vessel, turned by `turn` (a rotation about the upright of how it is held now), is tilted by t deg towards heading, its lip (centre: its mouth's middle) at `at`."""
        T = tilted(heading, math.radians(t))
        Rv, ax = T @ turn, T @ UP
        down = math.cos(math.radians(t)) * heading - math.sin(math.radians(t)) * UP
        foot = at - self.z * ax - (0.0 if centre else self.r) * down
        return Rv @ self.Rh, foot + Rv @ self.ph

    def clear(self, t, above) -> bool:
        """The leaning vessel (a cylinder) passes the receiver (a neck, below it a body)."""
        t = math.radians(t)
        for s in np.linspace(0.0, self.long, 25):
            z, x = above - s * math.cos(t) - self.fat * math.sin(t), s * math.sin(t) - self.fat / max(0.2, math.cos(t))
            if z < 0.004 and x < (self.body if z < -NECK_M else self.wide + 0.005) + ROOM_M:
                return False
        return True

    def ways(self, runs) -> list:
        """[(tilt it begins with, lip or mouth over the rim, the mouth's middle?)], the nearest first."""
        up = self.long + FOOT_M
        out = [(0.0, max(0.040, up), True)] if up <= LEVEL_M else []
        for a in ABOVE:
            t = next((t for t in LEANS if t <= runs - RUNS_DEG and self.clear(t, a)), None)
            if t is not None and (len(out) < 3 or a >= ABOVE[-1]):
                out.append((float(t), a, False))
        if not out and up <= 0.170:
            out.append((0.0, up, True))
        from rua.bodies._twohand import heldroom as HR
        steep = STEEP_BY * math.floor((runs - RUNS_DEG) / STEEP_BY)
        if HR.on() and steep > LEANS[-1] and self.clear(steep, ABOVE[-1]):      # HOST2_START_HELD, asked last: a 500 mL bottle over a tube on a balance's pan has no room between the
            out.append((float(steep), ABOVE[-1], False))                         # balance's walls up to 60 deg; it comes down already leaned (by hand 12-23: 183 mm over the rim, 44.2 of 45 mL)
        if HR.on():                                                              # (12-23 21:03, a full litre begun at 30 deg, 186 mm: it slipped 6 deg in the fingers as it was leaned, its lip came to 202 mm:
            low = next((a for a in ABOVE[:-1] if self.clear(steep, a)), None)    # POURED_FROM_TOO_HIGH, the lab allows 200): before a start at the last height the same mouth is asked for lower, leaned further
            i = next((i for i, (_t, a, _c) in enumerate(out) if a >= ABOVE[-1]), None)
            if low is not None and i is not None and all(steep > t for t, a, _c in out if a == low):
                out.insert(i, (float(steep), low, False))
        if leans_first() and len(out) > 1 and out[0][0] == 0.0:                   # the level start stays in the list, asked when no leaning one is to be had
            out.append(out.pop(0))
        return out


def places(go, h, ways, last, until, info):
    """The starts from which the hand gets to the end of the pour, one after the other: {root, u, v, t, above, centre, turn, heading, spin}."""
    from . import heldstart as HS

    bs, body, n = go.bs, go.body, {"asked": 0, "why": {}}
    info["looked"] = n
    out = 1.0 if h.side == "left" else -1.0
    F = HS.onto(h.vessel()[1][:, 2], UP) @ h.vessel()[1]                     # upright as it is held now
    roots = NS.roots(go.port, go.port.body[2], PLACES)

    from rua.bodies._twohand import heldroom as HR
    along = {"held": True} if HR.on() else {}                                # HOST2_START_HELD: the vessel itself needs room too, all the way of the tilt

    def bad(root, turn, way, t0, at, centre):
        """The hand can go there and on to the end of the pour ('' or what is wrong): the end first, that is what mostly fails."""
        n["asked"] += 1
        to = lambda t: h.hand_at(turn, way, t, at, centre)
        why = body.fits(bs, h.side, *to(last), root=root, **along) or body.through(bs, h.side, h.hand_at(turn, way, 0.0, over(h), True), [to(t0 + x * (last - t0)) for x in STEPS], root=root, **along)[0]
        if why:
            w = why.split(" mm inside ")[-1]
            n["why"][w] = n["why"].get(w, 0) + 1
        return why
    line = getattr(h, "line", None)
    t1, spent = time.time(), 0.0                                              # (looking alone counts, not the tries between)
    soft = [w for w in ways if w[0] <= LEANS[-1]]                             # (the steep ones begin close to the first drop and are brought there slowly: last)
    for across, again, ask in (((True, 0, soft), (True, 0, [w for w in ways if w not in soft]), (True, 1, ways), (False, 0, ways), (False, 1, ways)) if line is not None      # two ends hold it: first the
                               else ((None, 0, ways), (None, 1, ways))):                                                                                                     # turns that lean it across their line
        for root in roots:
            far = 0
            for (t0, above, centre), hd in itertools.product(ask, HEADINGS[again]):
                if far >= FAR_N and not again:
                    break
                at, a = h.rim + np.array([0.0, 0.0, above]), math.radians(out * hd)
                way = bs.RA @ np.array([math.cos(a), math.sin(a), 0.0])
                for spin in TURNS[1 if across else again]:
                    if time.time() > until:
                        n["out_of_time"] = True
                        return
                    turn = HS.rot_z(spin) @ F
                    if across is not None and (abs(float(np.dot(turn @ line, np.cross(UP, way)))) <= ACROSS) != across:
                        continue
                    if across and spent + time.time() - t1 > ACROSS_S * PLAN_S:
                        break
                    why = bad(root, turn, way, t0, at, centre)
                    far = far + 1 if why == "out of reach" and far >= 0 else -10 ** 6
                    if not why:
                        spent += time.time() - t1
                        yield {"root": root, "t": t0, "above": above, "centre": centre, "turn": turn, "way": way, "heading": hd, "spin": spin, "at": at, **({} if across is None else {"across": across})}
                        t1 = time.time()
                        break                                                # another turn of the same way is no other place


def over(h):
    """Where the mouth of the level vessel is passed over on the way: its foot clear of the rim."""
    return h.rim + UP * (h.long + 0.03 + FOOT_M)


def wheels(go, root) -> list:
    """The robot at another place of the station as it stands, with what its hands hold: placed like the walks of a training, not driven.  What it touches there."""
    import torch as t

    bs, port = go.bs, go.port
    held = {s: n for s in ("left", "right") if (n := go.ad.holding(bs, s) or go.ad.gripped(bs, s))}
    load, q, tgt, shape = NS._load(port, go.body, held), bs.q.copy(), bs.tgt.copy(), dict(bs.shape)
    with A._Hold(port):
        NS._wheels(port, root)
        bs.robot.write_joint_state_to_sim_index(position=t.tensor(q, dtype=t.float32).unsqueeze(0), velocity=t.zeros(1, len(bs.names)))
        bs.tgt = tgt.copy()
        bs.shape.clear()
        bs.shape.update(shape)
        if load is not None:                                                 # (with empty hands, heldpair.py)
            load({s: go.body.palm(bs, s, q) for s in ("left", "right")})
        bs._step(1)
        go.inner.hold(0.2)
    go.log.append(f"wheels at {root[0]}")
    return go.body.touched(bs, sorted(set(held.values())))


def bring(go, h, c) -> str:
    """The vessel brought to that place; '' or what went wrong."""
    s, src = h.side, h.w.src
    kept = lambda: go.ad.holding(go.bs, s) == src or bool(go.inner.held(src))
    if c["root"][0] != "here":
        hit = wheels(go, c["root"])
        if hit or not kept():
            return f"touches {hit[:2]} there" if hit else "the vessel was lost while the wheels moved"
    for k, (R, p, v) in enumerate(((*h.hand_at(c["turn"], c["way"], 0.0, over(h), True), 0.25), (*h.hand_at(c["turn"], c["way"], c["t"], c["at"], c["centre"]), 0.12))):
        o = go.move(s, R, p, speed_m_s=v)
        if not kept():
            return f"the vessel was lost on the way ({o.get('status')} {o.get('reason') or ''})"
        if k == 0 and o.get("status") == "refused":                          # no room higher up: straight to the place
            continue
    lip, tilt = h.lip()
    if c["centre"]:
        foot, Rv = h.vessel()
        lip = foot + h.z * Rv[:, 2]
    d = lip - c["at"]
    if o.get("status") != "reached" or np.linalg.norm(d) > THERE_M or abs(tilt - c["t"]) > THERE_DEG:
        return f"the lip is {1e3 * math.hypot(*d[:2]):.0f} mm beside and {1e3 * d[2]:.0f} mm over its place, tilt {tilt:.0f} deg ({o.get('status')} {o.get('reason') or ''} {str(o.get('contact_with') or '')[:60]})"
    return ""


def begin(port, row, sess, body, rec) -> dict:
    """As heldstart.begin, for a pour."""
    from rua.skills import _levels as LV

    from . import heldstart as HS

    t0, w = time.time(), (getattr(sess, "ctx", None) or {}).get("pour_watch")
    if w is None:
        return dict(rec, why_not="no watch over this pour")
    go = HS.Go(port, sess, body)
    side = next((s for s in ("right", "left") if w.src in (go.ad.holding(go.bs, s), go.ad.gripped(go.bs, s))), None)
    if side is None:
        return dict(rec, why_not="the vessel is not in a hand")
    h = Held(go, w, side)
    if not h.known:
        return dict(rec, why_not="the vessel's or the receiver's shape is not known")
    r0 = w.readout(sess.ctx)
    left = LV.tilts_left(sess, r0)
    if left is None or float(r0.get("flowed_ml") or 0.0) > 0.0:
        return dict(rec, why_not="nothing to pour, or some has flowed")
    was, seen = HS.Before(port, sess), (list(w.track), w.max_tilt, w.left_ml, w.n)
    last, ways, tried, info = min(150.0, float(left["done_deg"]) + PAST_DEG), h.ways(float(left["runs_deg"])), [], {"hand": side, "tool": w.src, "runs_deg": round(float(left["runs_deg"])), "done_deg": round(float(left["done_deg"]))}
    go.until = t0 + HS.HARD_S
    look, looking, t1 = {}, 0.0, time.time()
    try:
        for c in places(go, h, ways, last, t0 + PLAN_S, look):
            looking += time.time() - t1
            first = len(go.log)
            why = bring(go, h, c)
            if not why:
                gone = A.disturbed(port, was.snap, [w.src, f"{w.src}_cap"])
                r = w.readout(sess.ctx)
                why = f"moved {gone[:3]}" if gone else f"{r.get('flowed_ml')} ml ran out" if float(r.get("flowed_ml") or 0.0) > 0.0 else ""
            name = f"tilt {c['t']:.0f}, {1e3 * c['above']:.0f} mm over the rim, way {c['heading']}, turn {c['spin']} at {c['root'][0]}"
            if not why:
                lip, tilt = h.lip()
                return dict(rec, start=HS.LEVEL, grip=name, hands=[side], base=c["root"][0], over_mm=round(1e3 * float(lip[2] - h.rim[2]), 1), beside_mm=round(1e3 * math.hypot(*(lip - h.rim)[:2]), 1),
                            tilt_deg=round(tilt, 1), way=[round(float(x), 3) for x in go.bs.RA.T @ c["way"]], look=dict(info, asked=look["looked"]["asked"], looking_s=round(looking, 1), **({"across": c["across"]} if "across" in c else {})), acts=go.log[first:], **({"tried": tried} if tried else {}), s=round(time.time() - t0, 2))
            tried.append(f"{name}: {why} [{'; '.join(go.log[first:])}]"[:400])
            was.back()
            w.track, w.max_tilt, w.left_ml, w.n = list(seen[0]), *seen[1:]
            t1 = time.time()
            if was.lost or len(tried) >= TRIES or time.time() - t0 > LIMIT_S:
                break
    except BaseException:
        was.back()
        w.track, w.max_tilt, w.left_ml, w.n = list(seen[0]), *seen[1:]
        raise
    L = look.get("looked") or {}
    if was.lost:
        rec = dict(rec, lost=was.lost)                                      # the step begins without its vessel in the hand: said in the record
    return dict(rec, why_not="; ".join(tried)[:900] or ("no place for a vessel of that shape" if not ways else "no place from which the hand could pour"),
                look={**info, "ways": [list(x) for x in ways], "asked": L.get("asked"), "out_of_time": L.get("out_of_time", False), "near": dict(sorted((L.get("why") or {}).items(), key=lambda q: -q[1])[:5])}, s=round(time.time() - t0, 2))
