"""12-22 (what a person does with the hands in the real lab, this lab allows): the syringe
draw with two hands.  Switch HOST2_SYRINGE_HAND=1 (rua/rl_lab/host_up.sh); off = as before.

What was wrong.  The build's syringe draw (Matterix skills_tools._syringe_draw, mirrored in rua/isaac/syringe_rua.py) is a one-armed
robot's: the barrel in the sprung jaws of a syringe stand (Bochem 5625 clamp on a Bel-Art rod), the one hand on the plunger.  A syringe
that lies at a place has no physical draw at all there (NOT_HOSTED), and where no clamp height fits the syringe and the source the step is
refused (UNREACHABLE: lab 2, the 2 mL Luer syringe, 72 mm from tip to finger flange, with a 250 mL GL45 bottle or a 15 mL tube under
jaws at 150 / 258 mm).  Nobody fills a syringe for an ion chromatograph in a stand: one hand holds the barrel with the tip in the
liquid, the other pulls the plunger ("Fill a syringe with a calibration standard or sample and insert the syringe into the luer adapter",
Thermo Dionex Integrion operator's manual, p. 55, step 3).  A body with two hands does the same here.

The rule (the build's own numbers, nothing loosened; the stand's jaws are replaced by a hand, nothing else):
  * volume: must fit the syringe (tool_specs.SYRINGES brim_m3), else UNREACHABLE as in the build;
  * travel: V / (pi r_bore^2) (syringe_rua.travel_of), reached within 3 mm (syringe_rua.TRAVEL_TOL_M = skills_tools._draw_in_clamp);
  * the working point in the liquid: the scene's own test skills_tools._needle_in_liquid (the Luer tip / needle point inside the
    source, at least 1.5 mm under its liquid, at least 0.5 mm over its floor), taken when the fingers take the disc - AND, new here
    because no jaw holds the syringe still, again when the pull ends (a pull that lifted the tip out of the liquid drew air);
  * the barrel held: a hand presses on the syringe with its thumb and one more finger (the body's own grip rule, HandBody.gripped /
    holding) with its grip point on the barrel side of the finger flange, from the start of a pull to its end;
  * the fingers on the plunger's thumb disc: ANOTHER hand, commanded closed, pressing on the syringe by the same grip rule, its fingers
    stopped at an opening inside the build's band (2 r_disc - 4 mm .. 2 r_disc + 3 mm: skills_tools._draw_held.grip_at / syringe_rua),
    its grip point within PAD_TOL_M of the disc's centre along the syringe's axis and within the disc's radius + 4 mm of the axis;
  * the pull: as in the build the syringe is one rigid body (its plunger does not move in it), so the plunger's travel is the pulling
    hand's: here the travel of its grip point AWAY FROM THE BARREL along the syringe's axis (relative to the syringe: lifting the whole
    syringe draws nothing), from the moment the fingers took the disc until they are commanded open; pulls add up;
    With HOST2_SYRINGE_PLUNGER=1 (12-25: the plunger is a body of its own and slides) the count is the same, and "the disc" is the disc
    where it stands (disc_at: + the way the plunger is out), for the fingers' check, the text and the reward's way to it;
  * the end: the pulling fingers opened, and the syringe in a hand or back at the place it was at when the step began (the project
    22:42: it is the verb's tool, no bystander; lying about, dropped or standing somewhere else = SYRINGE_DROPPED).  The
    build's own held draw ends with the syringe in the hand (skills_tools._draw_held); what follows in the task (pick, place) finds it
    there or where it was put.
Amounts never come from physics: the text world settles them when the step is committed ("transfer": "ledger"), as for every draw.
Body-neutral: only rua/host2/bodies.HandBody calls.  The pure parts (pull_code, plunger_grip) are at module level for the tests."""
from __future__ import annotations

import math
import os

import numpy as np

from rua.isaac import syringe_rua as SY

PAD_TOL_M = 0.010           # the pulling hand's grip point this near the disc's centre along the syringe's axis (a fingertip pad's half length)
DISC_SIDE_M = 0.004         # ... and within the disc's radius + this of the syringe's axis
BARREL_ABOVE_FLANGE_M = 0.004   # the holding hand's grip point at most this far beyond the finger flange's top (toward the plunger)
CODES = ("OK", "UNREACHABLE", "NO_DRAW_PLAN", "PLUNGER_NOT_TAKEN", "NEEDLE_NOT_IN_LIQUID", "PULL_SHORT", "PULL_OVER", "PLUNGER_STILL_HELD",
         "SYRINGE_DROPPED")


def on() -> bool:
    return os.environ.get("HOST2_SYRINGE_HAND", "0") == "1"


# ------------------------------------------------------------------------------------------------ pure (unit-tested)
def plunger_grip(width_m, s_m, rad_m, *, disc_s_m, disc_r_m) -> dict:
    """Are a hand's closed fingers on the thumb disc?  ``width_m`` its opening, ``s_m`` / ``rad_m`` its grip point along / off the
    syringe's axis (from the syringe's origin), ``disc_s_m`` the disc's centre along the axis.  Pure."""
    w, r = float(width_m), float(disc_r_m)
    lo, hi = 2 * r - SY.DISC_NARROW_M, 2 * r + SY.DISC_WIDE_M
    fails = []
    if w < lo:
        fails.append("narrow")
    if w > hi:
        fails.append("wide")
    if abs(float(s_m) - float(disc_s_m)) > PAD_TOL_M:
        fails.append("height")
    if float(rad_m) > r + DISC_SIDE_M:
        fails.append("beside")
    return {"ok": not fails, "fails": fails, "opening_mm": round(w * 1e3, 2), "opening_band_mm": [round(lo * 1e3, 2), round(hi * 1e3, 2)],
            "along_axis_from_disc_mm": round((float(s_m) - float(disc_s_m)) * 1e3, 1), "off_axis_mm": round(float(rad_m) * 1e3, 1)}


def pull_code(*, pulls, open_pull, ever_on, travel_m, syringe_ok) -> tuple:
    """(success, code) of a two-hand draw from its pulls ([{travel_m, needle_ok, needle_end_ok, barrel_held}], the one still going or
    None).  The build's criterion (syringe_rua.draw_code) with the hand in the jaws' place.  Pure."""
    if open_pull is not None:
        return False, "PLUNGER_STILL_HELD"
    moved = [p for p in pulls if abs(float(p["travel_m"])) >= SY.PULL_MIN_M]
    if not moved:
        return False, ("PULL_SHORT" if ever_on else "PLUNGER_NOT_TAKEN")
    if any(float(p["travel_m"]) > 0 and not (p.get("needle_ok") and p.get("needle_end_ok")) for p in moved):
        return False, "NEEDLE_NOT_IN_LIQUID"
    got = sum(float(p["travel_m"]) for p in moved)
    if abs(got - float(travel_m)) >= SY.TRAVEL_TOL_M:
        return False, ("PULL_SHORT" if got < float(travel_m) else "PULL_OVER")
    if not syringe_ok:
        return False, "SYRINGE_DROPPED"
    return True, "OK"


def now_words(chk, src) -> str:
    """Where the working point is now, in words.  12-25: a point beside the vessel was told as "272.3 mm under the liquid" (its height only); the liquid is
    named only while the point is inside the vessel.  Pure."""
    rad, r_in, under = chk.get("radial_mm"), chk.get("r_in_mm"), chk.get("under_liquid_mm")
    if rad is not None and r_in is not None and float(rad) > max(0.0, float(r_in) - 0.5):
        return f"not inside {src}, {rad} mm off its axis"
    if under is not None and float(under) < 0:
        return f"{-float(under):g} mm over the liquid, {rad} mm off the axis of {src} (inner radius there {r_in} mm)"
    return f"{under} mm under the liquid, {rad} mm off the axis of {src} (inner radius there {r_in} mm)"


def start(sess, cls, plan, world):
    """The two-hand draw of a pipette step whose target is a syringe that is in the scene and not in a stand's clamp, on a body with two
    hands; else None (the build's own draw, as before)."""
    if cls != "pipette" or not on():
        return None
    try:
        ad, bs, inner = sess.ad, sess.bs, sess.inner
        if len(list(ad.hands(bs))) < 2:
            return None
        _STL, T, TS = SY._mods()
        sc = inner.scene
        plan = plan or {}
        dst, src = plan.get("target"), plan.get("source") or plan.get("container")
        typ = (sc.spec.containers.get(dst) or {}).get("type")
        if not T.is_syringe(typ) or typ not in TS.SYRINGES:
            return None
        obj_y, obj_s = sc.containers.get(dst), sc.containers.get(src)
        if obj_y is None or obj_s is None or obj_y in (getattr(inner, "clamp_state", None) or {}):
            return None
    except Exception:  # noqa: BLE001 - not this path
        return None
    return HandDraw(sess, plan, world)


# ------------------------------------------------------------------------------------------------ the episode (main thread)
class HandDraw:
    """One two-hand syringe draw inside a host2 session; the tool-episode interface of syringe_rua.SyringeDraw (sample / finish /
    actuate / readout / facts / disc_now, error, strokes)."""

    def __init__(self, sess, plan, world):
        self.s, self.inner, self.ad, self.bs = sess, sess.inner, sess.ad, sess.bs
        self.error, self.err_code, self.not_hosted, self.nh_success = None, None, False, False
        self.events, self.mode, self.strokes = [], "in the hands", 1
        self.pulls, self.open, self.ever_on, self.last_grip = [], None, False, None
        try:
            self._init(plan, world)
        except Exception as exc:  # noqa: BLE001 - recorded; the read-out says so
            self.error, self.err_code = f"syringe draw: {type(exc).__name__}: {exc}"[:300], "NO_DRAW_PLAN"

    def _init(self, plan, world):
        STL, T, TS = SY._mods()
        self.STL, self.T, self.TS = STL, T, TS
        inner = self.inner
        sc = inner.scene
        full = dict(plan or {})
        full.setdefault("source", full.get("container"))
        if world is not None and not full.get("fills"):      # as skills_tools._tool_verb: the fills from the world
            full["fills"] = {c: T.fill_of_world(world, c) for c in (full.get("source"), full.get("container"), full.get("target"))
                             if c and c in getattr(world, "containers", {})}
        self.full, self.world = full, world
        self.dst, self.src = full.get("target"), full.get("source") or full.get("container")
        self.obj_y, self.obj_s = sc.containers.get(self.dst), sc.containers.get(self.src)
        self.type_y = sc.spec.containers[self.dst]["type"]
        self.type_s = sc.spec.containers[self.src]["type"]
        self.sy = TS.SYRINGES[self.type_y]
        self.v = float(full.get("volume_m3") or full.get("asked_m3") or 0.0)
        self.travel = SY.travel_of(self.v, self.sy["bore_r_m"])
        self.disc_s = self.sy["flange_top_z"] + self.sy["rod_m"][1] + self.sy["disc_m"][1] / 2
        if self.v > self.sy["brim_m3"] + 1e-12:
            self.error, self.err_code = (f"{self.v * 1e6:g} mL do not fit into {self.dst} (it holds {self.sy['brim_m3'] * 1e6:g} mL to the "
                                         "brim); nothing was drawn."), "UNREACHABLE"
            return
        self.dp = T.DrawPlan(True, source=self.src, syringe=self.dst, travel_m=self.travel)
        self.where_y0 = inner.where(self.obj_y)[0]
        self.p_s0 = tuple(float(c) for c in inner.pose(self.obj_s)[0])
        self.needle0 = self._needle()

    # ------------------------------------------------------------------ the scene's own numbers
    def _needle(self) -> dict:
        """The scene's own needle test now (skills_tools._needle_in_liquid)."""
        try:
            return dict(self.inner._needle_in_liquid(self.obj_y, self.obj_s, self.dp, self.full))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200], "why": "the tip test could not be read"}

    def _axis(self):
        """(origin, axis toward the plunger, R) of the syringe now, env frame."""
        p, q = self.inner.pose(self.obj_y)
        R = np.array(self.T.quat_mat(tuple(float(c) for c in q)), float)
        return np.array([float(c) for c in p]), R[:, 2].copy(), R

    def out_m(self) -> float | None:
        """How far its plunger stands out now (m); None: it has none of its own in this room, the syringe is one rigid body."""
        from rua.host2 import syringe_plunger as SPL
        r = SPL.now(self.obj_y)
        return None if r is None else float(r["travel_m"])

    def disc_at(self) -> float:
        """The disc's centre along the axis from the syringe's origin, where it stands now (disc_s: pushed in).  12-25: until then the pushed-in place was read whatever the plunger did."""
        return self.disc_s + (self.out_m() or 0.0)

    def disc_now(self):
        """(disc centre, syringe axis, origin, R), env frame: syringe_rua.SyringeDraw.disc_now's answer (the reward reads the first)."""
        o, ax, R = self._axis()
        return tuple(float(c) for c in o + self.disc_at() * ax), tuple(float(c) for c in ax), tuple(float(c) for c in o), R

    def hands_now(self) -> dict:
        """Per hand: its grip point along / off the syringe's axis, its opening, whether it is commanded closed and presses on the syringe."""
        o, ax, _R = self._axis()
        o0 = np.asarray(self.s._o0(), float)
        out = {}
        for h in self.ad.hands(self.bs):
            g = np.asarray(self.ad.grasp_w(self.bs, h), float) - o0
            d = g - o
            s = float(d @ ax)
            v = (getattr(self.s, "shape_cmd", None) or {}).get(h)
            out[h] = {"s": s, "rad": float(np.linalg.norm(d - s * ax)), "w": float(self.ad.opening(self.bs, h)),
                      "closed": bool(v is not None and v < 0.0),
                      "on": self.obj_y in (self.ad.holding(self.bs, h), self.ad.gripped(self.bs, h))}
        return out

    def _roles(self, hs) -> tuple:
        """(the hand that holds the barrel or None, the hand whose closed fingers are on the disc or None, that hand's grip check)."""
        top = self.sy["flange_top_z"] + BARREL_ABOVE_FLANGE_M
        barrel = [h for h, d in hs.items() if d["on"] and d["s"] <= top]
        best, at = None, self.disc_at()
        for h, d in hs.items():
            if not d["closed"] or (barrel == [h]):
                continue
            g = plunger_grip(d["w"], d["s"], d["rad"], disc_s_m=at, disc_r_m=self.sy["disc_m"][0])
            g["hand"], g["presses_on_syringe"] = h, bool(d["on"])
            if not d["on"]:
                g["ok"] = False
                g["fails"] = g["fails"] + ["no contact"]
            if best is None or (g["ok"] and not best["ok"]) or (g["ok"] == best["ok"] and abs(d["s"] - at) < abs(hs[best["hand"]]["s"] - at)):
                best = g
        hold = next((h for h in barrel if best is None or h != best["hand"]), None)
        return hold, (best["hand"] if best and best["ok"] else None), best

    # ------------------------------------------------------------------ per physics sample (host2 Session._on_env_step)
    def sample(self):
        if self.error:
            return
        try:
            hs = self.hands_now()
            if self.open is None:
                if not any(d["closed"] for d in hs.values()):
                    return
                hold, pull, g = self._roles(hs)
                self.last_grip = dict(g or {}, barrel_hand=hold)
                if pull is None or hold is None:
                    return
                chk = self._needle()
                self.open = {"hand": pull, "hold": hold, "s0": hs[pull]["s"], "s": hs[pull]["s"], "needle": chk, "barrel_held": True}
                self.ever_on = True
                self.events.append({"event": "fingers closed on the plunger's disc", "hand": pull, "barrel_in": hold, "opening_mm": g["opening_mm"],
                                    "needle_ok": bool(chk.get("ok")), "under_liquid_mm": chk.get("under_liquid_mm"), "why": chk.get("why")})
                return
            p = self.open
            d = hs.get(p["hand"]) or {}
            if d.get("closed"):
                p["s"] = d["s"]
                if not (hs.get(p["hold"]) or {}).get("on"):
                    if p["barrel_held"]:
                        self.events.append({"event": "the barrel left the holding hand during the pull", "pull_mm": round((p["s"] - p["s0"]) * 1e3, 1)})
                    p["barrel_held"] = False
                    self._end(hs)
                return
            self._end(hs)
        except Exception as exc:  # noqa: BLE001 - a sample never breaks the motion
            if len(self.events) < 40:
                self.events.append({"event": "sample error", "error": f"{type(exc).__name__}: {exc}"[:200]})

    def _end(self, hs):
        p, self.open = self.open, None
        end = self._needle()
        rec = {"travel_m": p["s"] - p["s0"], "needle_ok": bool((p["needle"] or {}).get("ok")), "needle": p["needle"], "needle_end_ok": bool(end.get("ok")),
               "needle_end": end, "barrel_held": bool(p["barrel_held"]), "hand": p["hand"], "hold": p["hold"]}
        self.pulls.append(rec)
        if abs(rec["travel_m"]) >= SY.PULL_MIN_M:
            self.events.append({"event": "the fingers left the disc", "pull_mm": round(rec["travel_m"] * 1e3, 1), "tip_still_in_liquid": rec["needle_end_ok"],
                                "under_liquid_mm": end.get("under_liquid_mm")})

    def finish(self):
        return None

    def actuate(self, tool, action):
        return {"status": "refused", "reason": "NO_TOOL", "actuated": False,
                "message": "this step has no tool to actuate: the syringe draws when a hand pulls the plunger's disc while the other holds the barrel"}

    # ------------------------------------------------------------------ read-out
    def own_items(self) -> list:
        """12-22: the syringe this draw is done with is the verb's tool, as a pipette is the pipetting's own: the judge does not
        count it among the bystanders (rua/skills/pipette/judge.py); its end is judged here (_syringe_ok).  Only this one syringe, only in this verb."""
        return [] if self.error else [self.obj_y]

    def _syringe_ok(self) -> tuple:
        """(held by a hand, or back at the place it was at when the step began; where; hand).  Lying about, or standing somewhere else: not OK."""
        inner = self.inner
        hand = next((h for h in self.ad.hands(self.bs) if self.ad.holding(self.bs, h) == self.obj_y), None)
        loc = inner.where(self.obj_y)[0]
        return bool(hand is not None or (bool(loc) and loc == self.where_y0)), loc, hand

    def readout(self, collateral_knocked) -> dict:
        inner = self.inner
        base = {"verb": "pipette", "syringe_draw": self.mode, "transfer": "ledger", "syringe": self.dst, "source": self.src,
                "volume_ml": round(self.v * 1e6, 4) if hasattr(self, "v") else None,
                "travel_planned_mm": round(self.travel * 1e3, 2) if hasattr(self, "travel") else None,
                "events": list(self.events[-16:])}
        if self.error:
            return dict(base, success=False, code=self.err_code or "NO_DRAW_PLAN", progress=0.0, message=self.error)
        self.sample()
        op = None
        if self.open is not None:
            op = {"travel_m": self.open["s"] - self.open["s0"], "hand": self.open["hand"]}
        ok_y, loc, hand = self._syringe_ok()
        ok, code = pull_code(pulls=self.pulls, open_pull=op, ever_on=self.ever_on, travel_m=self.travel, syringe_ok=ok_y)
        moved = [p for p in self.pulls if abs(p["travel_m"]) >= SY.PULL_MIN_M]
        got = sum(p["travel_m"] for p in moved) + (op["travel_m"] if op else 0.0)
        p_s = tuple(float(c) for c in inner.pose(self.obj_s)[0])
        base.update(plunger_travel_mm=round(got * 1e3, 2), travel_tol_mm=round(SY.TRAVEL_TOL_M * 1e3, 1),
                    pulls=[{"travel_mm": round(p["travel_m"] * 1e3, 2), "hand": p["hand"], "barrel_in": p["hold"], "barrel_held": p["barrel_held"],
                            "needle_ok": p["needle_ok"], "tip_in_liquid_at_end": p["needle_end_ok"],
                            "under_liquid_mm": (p.get("needle") or {}).get("under_liquid_mm"), "why": (p.get("needle") or {}).get("why")} for p in moved],
                    plunger_held=op is not None, syringe_held=hand is not None, syringe_hand=hand, syringe_where=loc,
                    source_where=inner.where(self.obj_s)[0], source_moved_mm=round(math.dist(p_s, self.p_s0) * 1e3, 1),
                    needle_at_start={k: self.needle0.get(k) for k in ("ok", "under_liquid_mm", "over_floor_mm", "radial_mm", "r_in_mm", "why")},
                    last_close=self.last_grip, ever_on_disc=self.ever_on)
        prog = 1.0 if ok else round(0.9 * max(0.0, min(1.0, got / self.travel)) if self.travel > 0 else 0.0, 3)
        return dict(base, success=ok, code=code, progress=prog)

    # ------------------------------------------------------------------ facts (never a method)
    def short_facts(self, sess) -> list:
        """Short lines, action frame only (the two-handed bodies' facts, rua/skills/_facts.py style): what the draw is here, the syringe,
        the source and its liquid, the tests with their numbers, the end."""
        from rua.skills import _facts as AF

        if self.error:
            return [f"This step's syringe draw is not available in this scene: {self.error}"]
        sy, inner = self.sy, self.inner
        o, ax, _R = self._axis()

        def r3(p):
            return [round(float(c), 3) for c in AF.at(sess, p)]

        ok_y, loc, hand = self._syringe_ok()
        whr = f"in the {hand} hand" if hand else (f"at {loc.get('place')}:{loc.get('position')}" if isinstance(loc, dict) and loc.get("place") else "not at a place of the lab")
        nm = (getattr(inner, "syringe_needle", None) or {}).get(self.obj_y)
        tip = "needle point" if nm is not None else "Luer tip"
        out, d_s = self.out_m(), self.disc_at()
        if out is None:
            what = "Here the syringe is one rigid body (its plunger does not move in it)"
        else:
            from rua.host2 import syringe_plunger as SPL
            what = (f"Its plunger slides in the barrel: it stands {abs(1e3 * out):.0f} mm out now, moves when pulled or pushed along the syringe with more than about "
                    f"{SPL.ESTIMATED['friction_n']:.0f} N and stays where it is left")
        L = [f"This step draws {self.v * 1e6:g} mL from {self.src} into the syringe {self.dst}. {what}; "
             f"the draw is counted from the hands: while one hand holds the barrel, the travel of the other hand's closed fingers on the plunger's thumb disc, away "
             f"from the barrel along the syringe, counts as the plunger's. {self.v * 1e6:g} mL = {self.travel * 1e3:.1f} mm of travel (bore radius {sy['bore_r_m'] * 1e3:.2f} mm)."]
        ndl = ""                                       # 12-23 (HOST2_NEEDLE_STEP): with a needle on, the sizes below are still from the Luer tip end; the needle's point is said apart
        if nm is not None:
            rel = ((getattr(inner, "needle_at", None) or {}).get(nm) or {}).get("rel") or (0.0, 0.0, 0.0)
            size = (SY._mods()[2].NEEDLE_BODIES.get((inner.scene.needle_objs.get(nm) or {}).get("type")) or {}).get("size")
            ndl = (f" A needle{' (' + size + ')' if size else ''} is on the Luer tip: its point at {r3(o + float(rel[2]) * ax)}, "
                   f"{(sy['tip_z'] - float(rel[2])) * 1e3:.0f} mm beyond the Luer tip end on the same line.")
        L.append(f"{self.dst} is {whr}: its Luer tip end at {r3(o + sy['tip_z'] * ax)}, pointing along {AF.way(sess, -ax)}; barrel O {sy['od_m'] * 1e3:.1f} mm from "
                 f"{sy['barrel_z'][0] * 1e3:.0f} to {sy['barrel_z'][1] * 1e3:.0f} mm above that end; finger flange {sy['flange_m'][0] * 1e3:.0f} x {sy['flange_m'][1] * 1e3:.1f} mm at "
                 f"{sy['barrel_z'][1] * 1e3:.0f}-{sy['flange_top_z'] * 1e3:.0f} mm; plunger rod {sy['rod_m'][0] * 1e3:.1f} mm square above it; thumb disc O {2 * sy['disc_m'][0] * 1e3:.0f} mm, "
                 f"{sy['disc_m'][1] * 1e3:.1f} mm thick, centre at {r3(o + d_s * ax)} ({d_s * 1e3:.0f} mm above the Luer tip end)." + ndl)
        from rua.host2 import syringe_now as SN
        if (b := SN.barrel(sess, self)):                                                                # (HOST2_SYRINGE_NOW)
            L.append(b)
        chk = self._needle()
        try:
            ins = self.T.interior(self.type_s)
            p_s = np.array([float(c) for c in inner.pose(self.obj_s)[0]])
            pt = np.array(chk.get("point_w") or (o + sy["tip_z"] * ax), float)
            z_l = float(pt[2]) + 1e-3 * float(chk.get("under_liquid_mm") or 0.0)
            bz = float(pt[2]) - 1e-3 * float(chk.get("over_floor_mm") or 0.0) - float(ins.floor)
            L.append(f"{self.src}: its opening's centre at {r3((p_s[0], p_s[1], bz + ins.top))}, {2 * ins.mouth_r() * 1e3:.0f} mm wide inside; the liquid's surface "
                     f"{(bz + ins.top - z_l) * 1e3:.0f} mm under the rim (at height {r3((p_s[0], p_s[1], z_l))[2]}), {(z_l - bz - ins.floor) * 1e3:.0f} mm deep.")
        except Exception:  # noqa: BLE001 - a fact less
            pass
        lo, hi = 2 * sy["disc_m"][0] - SY.DISC_NARROW_M, 2 * sy["disc_m"][0] + SY.DISC_WIDE_M
        L.append(f"Tip test (when the fingers take the disc and again when they let go): the {tip} inside {self.src}, at least 1.5 mm under the liquid and at least 0.5 mm over "
                 f"the floor. Now: {now_words(chk, self.src)}: " + ("passes." if chk.get("ok") else "fails."))
        L.append(f"The barrel is held when a hand presses on the syringe with its thumb and one more finger, its grip point not beyond the finger flange. The other hand has the "
                 f"disc when its fingers, told to close, pressed on the syringe and stopped at an opening of {lo * 1e3:.0f}-{hi * 1e3:.0f} mm with its grip point within "
                 f"{PAD_TOL_M * 1e3:.0f} mm of the disc's centre{'' if out is None else ' as it stands then'} along the syringe and {(sy['disc_m'][0] + DISC_SIDE_M) * 1e3:.0f} mm of its axis. A pull lasts from then until "
                 "those fingers are told to open, or the barrel leaves the holding hand; pulls add up, travel toward the barrel counts negative.")
        L.append(f"Drawn: the pulls add up to {self.travel * 1e3:.1f} mm within {SY.TRAVEL_TOL_M * 1e3:.0f} mm, every pull with the tip test passing at both ends, the pulling "
                 f"fingers open again. At the end the syringe is in a hand or back {self._home()}; lying about, dropped or standing somewhere else it is not "
                 "(SYRINGE_DROPPED). It is this step's tool: taking it from its place is no fault. The amount follows from the lab's records.")
        return L

    def _home(self) -> str:
        w = self.where_y0
        if isinstance(w, dict) and w.get("place"):
            return f"in its place {w.get('place')}:{w.get('position')}" + (" (a drawer place)" if "drawer" in str(w.get("place")) else "")
        return "where it was when the step began"

    def facts(self, frames) -> list:
        return self.short_facts(self.s)
