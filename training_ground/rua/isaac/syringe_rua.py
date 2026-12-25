"""12-13 (amendment SY): the syringe draw (``pipette --from SRC --to SYRINGE``) as a RUA verb - model-driven motion, the scene's criteria.

The scene's scripted verb (Matterix skills_tools._tool_verb -> _syringe_draw) is a syringe draw whenever the pipette's target is a syringe
(tools.is_syringe).  Its branches, mirrored here in RUA sessions only:
  * the syringe hangs in a syringe stand's clamp (``clamp_state``, set by the place into ``<stand>:clamp``; 29 of the 31 draws of the
    reference routes) and the source is in the scene: ``_draw_in_clamp`` - the volume must fit the syringe (``brim_m3``, else UNREACHABLE,
    nothing moves); the scene's needle test ``_needle_in_liquid`` (the needle point / Luer tip inside the source, at least 1.5 mm under
    its liquid, at least 0.5 mm over its floor); the robot to the stand's own spot; the open hand top-down onto the plunger's thumb-press
    disc (the hand turned so its fingers close along world y: clamp_state['q']), close, the hand pulled straight up by
    travel = V / (pi r_bore^2), open, the hand 50 mm up; OK when the hand's travel from where the fingers closed to where they opened is
    within 3 mm of that travel (``abs(got - travel) < 0.003``).  The syringe stays in the clamp; the hand ends empty.
    Here: every motion is the model's (base, move, gripper); the pull is the hand's own travel with the fingers on the disc (in the scene
    the syringe is one rigid body: the plunger does not move in it - the scripted verb measures the hand, not the plunger); the needle
    test is the scene's own function, called at the moment the fingers close on the disc (the scripted verb calls it right before its
    pull); the travel criterion is the scene's own (< 3 mm).  "The fingers closed on the disc" (the scripted verb puts the TCP on the disc
    by construction and has no test of its own in this branch): the fingers stopped at an opening between 2 r_disc - 4 mm (the scene's
    own test of a grip on that disc, _draw_held.grip_at: narrower = the fingers shut past it) and 2 r_disc + 3 mm (wider = something
    wider than the disc between them: the finger flange), with the disc's centre between the pads (within tools.PAD_HALF_M - t_disc / 2
    of the TCP along the hand's own z axis).  A pull lasts until the fingers are commanded open (the scripted verb measures from where
    the fingers closed on the disc to where they open; in the scene the disc does not come along, so once the hand has risen more than
    the pads' half length the pads are past it - round 1213_1725_sy: a width rule cut a 25.4 mm pull at 23.1 mm); the pulls' travels are
    summed (one pull = the scripted verb).  As the scripted pipette verb does (_execute:
    _suspend_container_holds around _tool_verb), no container's hold starts while the hand works in this step (put back at its end);
  * the syringe is in the hand: ``_draw_held`` (to the stand, into the jaws, pull, out again) - not a RUA verb in this round
    (code NO_DRAW_PLAN; no route of the 297 draws so);
  * otherwise (the syringe standing at a place): the scene's own plan (tools.plan_syringe_draw) decides: not hosted / a syringe not in the
    hand -> NOT_HOSTED (symbolic there as well; success when the executor is not strict), any other refusal -> UNREACHABLE.
Read-out: the scene's truth (the needle test's own numbers at each pull, the hand's travel, the fingers on / off the disc, the syringe's
place by the scene's where() and the clamp's record), own codes for the new failure kinds.  Amounts never come from physics: the text
world settles them when the step is committed ("transfer": "ledger").  Pure helpers (no Matterix import) are at module level for the tests.
"""
from __future__ import annotations

import math

TRAVEL_TOL_M = 0.003        # skills_tools._draw_in_clamp: ok = abs(got - travel) < 0.003
DISC_NARROW_M = 0.004       # skills_tools._draw_held.grip_at(on_disc): finger width < 2 * disc_r - 0.004 -> not taken by the disc
DISC_WIDE_M = 0.003         # (this module) finger width > 2 * disc_r + 3 mm: something wider than the disc (the finger flange) between them
PULL_MIN_M = 0.0005         # a pull that moved the hand less than this along z drew nothing (a close that missed the disc, a regrip)
HAND_UP_M = 0.05            # skills_tools._draw_in_clamp: after the pull the open hand goes 50 mm up ("hand up")
CODES = ("OK", "NOT_HOSTED", "UNREACHABLE", "NO_DRAW_PLAN", "PLUNGER_NOT_TAKEN", "NEEDLE_NOT_IN_LIQUID", "PULL_SHORT", "PULL_OVER",
         "PLUNGER_STILL_HELD", "SYRINGE_OUT_OF_CLAMP")


def _mods():
    from matterix_tasks.chemlab_embodied import skills_tools as STL
    from matterix_tasks.chemlab_embodied import tools as T
    from matterix_tasks.chemlab_embodied.assets import tool_specs as TS

    return STL, T, TS


# ------------------------------------------------------------------------------------------------ pure (unit-tested)
def travel_of(volume_m3, bore_r_m) -> float:
    """The plunger travel of a draw (skills_tools._draw_in_clamp): V / (pi r_bore^2), m."""
    return float(volume_m3) / (math.pi * float(bore_r_m) ** 2)


def disc_grip_check(width_m, o_hand, disc_r_m, disc_t_m, pad_half_m) -> dict:
    """Are the closed fingers on the plunger's disc?  ``width_m`` the fingers' opening (the scene's _finger_width), ``o_hand`` the disc's
    centre relative to the TCP in the hand's own frame (x, y, z; z = the hand's approach axis).  Fails: 'narrow' (shut past the disc:
    < 2 r - 4 mm, the scene's own grip_at test), 'wide' (> 2 r + 3 mm: something wider between the fingers), 'height' (the disc not
    between the pads: |z| > pad_half - t / 2).  Pure."""
    w, r, t = float(width_m), float(disc_r_m), float(disc_t_m)
    lo, hi = 2 * r - DISC_NARROW_M, 2 * r + DISC_WIDE_M
    fails = []
    if w < lo:
        fails.append("narrow")
    if w > hi:
        fails.append("wide")
    oz = float(o_hand[2])
    zmax = float(pad_half_m) - t / 2
    if abs(oz) > zmax:
        fails.append("height")
    return {"ok": not fails, "fails": fails, "opening_mm": round(w * 1e3, 2), "opening_band_mm": [round(lo * 1e3, 2), round(hi * 1e3, 2)],
            "disc_from_tcp_mm": [round(float(c) * 1e3, 1) for c in o_hand], "along_hand_z_max_mm": round(zmax * 1e3, 1)}


def still_on_disc(width_m, disc_r_m) -> bool:
    """A pull goes on while the closed fingers are not shut past the disc (the scene's grip_at test).  Pure."""
    return float(width_m) >= 2 * float(disc_r_m) - DISC_NARROW_M


class PullTracker:
    """The pulls of the plunger's disc: one starts when the closed fingers are found on the disc (``start_ok``; the needle test is taken
    then), goes on while ``keep_ok``, ends when not (the fingers opened / shut past it).  travel = z at the end - z at the start.  Pure."""

    def __init__(self):
        self.pulls, self.open, self.ever_on = [], None, False

    def update(self, start_ok, keep_ok, z, xy, needle=None):
        if self.open is None:
            if start_ok:
                chk = needle() if needle is not None else None
                self.open = {"z0": float(z), "z": float(z), "xy0": tuple(float(c) for c in xy), "xy": tuple(float(c) for c in xy), "needle": chk}
                self.ever_on = True
                return "start"
            return None
        # the hand where it is now: on 'keep' the pull goes on; on the end (the opening command: the gripper primitive holds the hand
        # still) this sample is where the fingers open (round 1213_1738_sy: a 5-step pull ended between two samples, 2.2 mm lost)
        self.open["z"], self.open["xy"] = float(z), tuple(float(c) for c in xy)
        if keep_ok:
            return "keep"
        self.close()
        return "end"

    @staticmethod
    def _rec(p):
        chk = p.get("needle") or {}
        return {"travel_m": p["z"] - p["z0"], "lateral_m": math.dist(p["xy"], p["xy0"]), "needle_ok": bool(chk.get("ok")),
                "needle": chk}

    def close(self):
        if self.open is not None:
            self.pulls.append(self._rec(self.open))
            self.open = None

    def open_rec(self):
        return None if self.open is None else self._rec(self.open)


def draw_code(*, pulls, open_pull, ever_on, travel_m, syringe_in_clamp, syringe_held) -> tuple:
    """(success, code) of a draw in the stand's clamp from the pulls ([{travel_m, needle_ok}], the one still going or None).  The scene's
    criterion: the hand's travel within TRAVEL_TOL_M of the planned travel, the needle in the liquid when the fingers took the disc; and
    the scripted verb's end: the syringe still in the clamp, out of the hand, the fingers off the disc.  Pure."""
    if syringe_held or not syringe_in_clamp:
        return False, "SYRINGE_OUT_OF_CLAMP"
    if open_pull is not None:
        return False, "PLUNGER_STILL_HELD"
    moved = [p for p in pulls if abs(float(p["travel_m"])) >= PULL_MIN_M]
    if not moved:
        return False, ("PULL_SHORT" if ever_on else "PLUNGER_NOT_TAKEN")
    if any(float(p["travel_m"]) > 0 and not p.get("needle_ok") for p in moved):
        return False, "NEEDLE_NOT_IN_LIQUID"
    got = sum(float(p["travel_m"]) for p in moved)
    if abs(got - float(travel_m)) < TRAVEL_TOL_M:
        return True, "OK"
    return False, ("PULL_SHORT" if got < float(travel_m) else "PULL_OVER")


def rel_in_hand(R_hand, tcp, p) -> list:
    """p relative to the TCP in the hand's own frame: R_hand^T (p - tcp).  Pure."""
    d = [float(p[i]) - float(tcp[i]) for i in range(3)]
    return [sum(float(R_hand[k][i]) * d[k] for k in range(3)) for i in range(3)]


def start(sess, cls, plan, world):
    """The syringe-draw episode of a pipette step whose target is a syringe (Matterix tools.is_syringe), else None."""
    if cls != "pipette":
        return None
    inner = sess.inner
    try:
        _STL, T, _TS = _mods()
        typ = (inner.scene.spec.containers.get((plan or {}).get("target")) or {}).get("type")
        if not T.is_syringe(typ):
            return None
    except Exception:  # noqa: BLE001 - no syringe test: not this path
        return None
    return SyringeDraw(sess, plan, world)


# ------------------------------------------------------------------------------------------------ the episode (main thread)
class SyringeDraw:
    """One syringe draw inside a RUA session (main thread); the tool-use interface of tool_rua.ToolUse (sample / finish / actuate /
    readout / facts, error, strokes)."""

    def __init__(self, sess, plan, world):
        self.s, self.inner = sess, sess.inner
        self.error, self.err_code, self.not_hosted, self.nh_success = None, None, False, False
        self.events, self.mode, self.strokes = [], None, 1
        self.tr = PullTracker()
        self.last_grip = None
        self.suspended, self._susp_on = [], False
        try:
            self._init(plan, world)
        except Exception as exc:  # noqa: BLE001 - recorded; the read-out says so
            self.error, self.err_code = f"syringe draw: {type(exc).__name__}: {exc}"[:300], "NO_DRAW_PLAN"

    def _init(self, plan, world):
        STL, T, TS = _mods()
        self.STL, self.T, self.TS = STL, T, TS
        inner = self.inner
        sc = inner.scene
        full = dict(plan or {})
        full.setdefault("source", full.get("container"))
        if world is not None and not full.get("fills"):      # as skills_tools._tool_verb (skills-8 11-03): the fills from the world
            full["fills"] = {c: T.fill_of_world(world, c) for c in (full.get("source"), full.get("container"), full.get("target"))
                             if c and c in getattr(world, "containers", {})}
        self.full, self.world = full, world
        self.dst, self.src = full.get("target"), full.get("source") or full.get("container")
        self.obj_y, self.obj_s = sc.containers.get(self.dst), sc.containers.get(self.src)
        self.type_y = sc.spec.containers[self.dst]["type"]
        self.sy = TS.SYRINGES[self.type_y]
        self.v = float(full.get("volume_m3") or full.get("asked_m3") or 0.0)
        self.travel = travel_of(self.v, self.sy["bore_r_m"])
        cst = getattr(inner, "clamp_state", None) or {}
        if self.obj_y is not None and self.obj_y in cst and self.obj_s is not None:
            self.mode = "in the stand's clamp"
            self.cs = cst[self.obj_y]
            self.station = self.cs["station"]
            self.fp = (getattr(sc, "syringe_places", {}) or {}).get(self.station)[self.cs["stand"]]
            if self.v > self.sy["brim_m3"] + 1e-12:
                self.error, self.err_code = (f"{self.v * 1e6:g} mL do not fit into {self.dst} (it holds {self.sy['brim_m3'] * 1e6:g} mL to the "
                                             "brim); nothing was drawn."), "UNREACHABLE"
                return
            self.dp = T.DrawPlan(True, source=self.src, syringe=self.dst, travel_m=self.travel)
            self.where_y0 = inner.where(self.obj_y)[0]
            self.where_s0 = inner.where(self.obj_s)[0]
            self.p_s0 = tuple(float(c) for c in inner.pose(self.obj_s)[0])
            self.needle0 = self._needle()
            self.rows0 = len(getattr(inner, "rows", None) or [])
            if hasattr(inner, "_suspend_container_holds"):
                # as the scripted pipette verb (skills_tools._execute): no container's hold starts while the hand works in this step
                self.suspended = inner._suspend_container_holds(True)
                self._susp_on = True
            return
        held_y = self.obj_y is not None and inner.held(self.obj_y)
        if held_y:
            self.mode = "in the hand"
            self.error, self.err_code = (f"{self.dst} is in the hand: the scene's draw with the syringe in the hand (skills_tools._draw_held: "
                                         "to the stand, into the jaws, pull, out again) is not a RUA verb in this round"), "NO_DRAW_PLAN"
            return
        self.mode = "standing at a place"
        nm = (getattr(inner, "syringe_needle", None) or {}).get(self.obj_y) if self.obj_y is not None else None
        needle_m = None
        if nm is not None:
            nb = TS.NEEDLE_BODIES[sc.needle_objs[nm]["type"]]
            needle_m = nb["cannula_z"][1] - nb["cannula_z"][0]
        dp = T.plan_syringe_draw(sc, inner._draw_plan_locs(full, False), world=world, fills=full.get("fills"), need_ik=True, needle_m=needle_m,
                                 grip=STL.DRAW_GRIP, q0=None, grip_z=None)
        if not dp.ok and dp.why != "not hosted":
            self.error, self.err_code = f"{dp.why}", "UNREACHABLE"
            return
        self.not_hosted, self.nh_success = True, not bool(getattr(inner, "strict", False))
        self.error = (f"pipette into a syringe: {dp.details} not hosted" if not dp.ok else
                      f"pipette into {dp.syringe}: the draw at the syringe stand runs with the syringe in the hand; {self.dst} stands at its "
                      f"place ({dp.mode}, plunger {dp.travel_m * 1e3:.1f} mm)")

    # ------------------------------------------------------------------ the scene's own numbers
    def _needle(self) -> dict:
        """The scene's own needle test now (skills_tools._needle_in_liquid)."""
        try:
            return dict(self.inner._needle_in_liquid(self.obj_y, self.obj_s, self.dp, self.full))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200], "why": "the needle test could not be read"}

    def disc_now(self):
        """(disc centre, syringe axis (up), syringe origin, R) in the world now: the thumb-press disc as the plunger is pushed in
        (tool_specs.SYRINGES: flange_top_z + rod length + half the disc's thickness on the syringe's axis)."""
        T, sy = self.T, self.sy
        p_y, q_y = self.inner.pose(self.obj_y)
        R = T.quat_mat(tuple(float(c) for c in q_y))
        o = tuple(float(c) for c in p_y)
        dz = sy["flange_top_z"] + sy["rod_m"][1] + sy["disc_m"][1] / 2
        return T.add(o, T.mat_vec(R, (0.0, 0.0, dz))), T.col(R, 2), o, R

    def grip_now(self) -> dict:
        inner, T = self.inner, self.T
        w = float(inner._finger_width())
        p_e, q_e = inner._ee_now()
        disc, _ax, _o, _R = self.disc_now()
        o = rel_in_hand(T.quat_mat(tuple(q_e)), p_e, disc)
        g = disc_grip_check(w, o, self.sy["disc_m"][0], self.sy["disc_m"][1], T.PAD_HALF_M)
        g["tcp_w"] = [round(float(c), 4) for c in p_e]
        return g

    # ------------------------------------------------------------------ per physics sample (RuaSession._step)
    def sample(self):
        if self.error or self.mode != "in the stand's clamp":
            return
        try:
            closed = bool(getattr(self.s, "closed_cmd", False))
            if not closed and self.tr.open is None:
                return
            p_e, _q = self.inner._ee_now()
            start_ok = keep_ok = False
            if closed:
                g = self.grip_now()
                self.last_grip = g
                start_ok = g["ok"]
                keep_ok = True                    # until the fingers are commanded open (module doc; round 1213_1725_sy)
            ev = self.tr.update(start_ok, keep_ok, p_e[2], (p_e[0], p_e[1]), needle=self._needle)
            if ev == "start":
                chk = self.tr.open.get("needle") or {}
                self.events.append({"event": "fingers closed on the plunger's disc", "opening_mm": self.last_grip["opening_mm"],
                                    "needle_ok": bool(chk.get("ok")), "under_liquid_mm": chk.get("under_liquid_mm"), "why": chk.get("why")})
            elif ev == "end":
                p = self.tr.pulls[-1]
                if abs(p["travel_m"]) >= PULL_MIN_M:
                    self.events.append({"event": "the fingers left the disc", "pull_mm": round(p["travel_m"] * 1e3, 1),
                                        "lateral_mm": round(p["lateral_m"] * 1e3, 1)})
        except Exception as exc:  # noqa: BLE001 - a sample never breaks the motion
            self.events.append({"event": "sample error", "error": f"{type(exc).__name__}: {exc}"[:200]})

    def finish(self):
        """The containers' hold start back as it was before the step (as the scripted verb's _execute does after _tool_verb)."""
        if self._susp_on:
            self._susp_on = False
            try:
                self.inner._suspend_container_holds(False, self.suspended)
            finally:
                self.suspended = []

    # ------------------------------------------------------------------ the primitive (RuaSession._actuate)
    def actuate(self, tool, action):
        return {"status": "refused", "reason": "NO_TOOL", "actuated": False,
                "message": "this step has no tool to actuate: the syringe draws when the hand pulls the plunger's disc"}

    # ------------------------------------------------------------------ read-out
    def _ext_pulls(self) -> list:
        """The scene's own draw run inside this episode (a gold call: skills_tools._draw_in_clamp's record in inner.rows): its pull."""
        out = []
        for r in (getattr(self.inner, "rows", None) or [])[getattr(self, "rows0", 0):]:
            rep = (r or {}).get("report") or {}
            if r.get("verb") == "pipette" and isinstance(rep.get("plunger_travel_mm"), dict):
                chk = rep.get("at_pull") or {}
                out.append({"travel_m": float(rep["plunger_travel_mm"].get("hand") or 0.0) / 1e3, "lateral_m": 0.0,
                            "needle_ok": bool(chk.get("ok")), "needle": chk, "scripted": True})
        return out

    def readout(self, collateral_knocked) -> dict:
        inner = self.inner
        base = {"verb": "pipette", "syringe_draw": self.mode, "transfer": "ledger", "syringe": self.dst, "source": self.src,
                "volume_ml": round(self.v * 1e6, 4) if hasattr(self, "v") else None,
                "travel_planned_mm": round(self.travel * 1e3, 2) if hasattr(self, "travel") else None,
                "events": list(self.events[-16:])}
        if self.not_hosted:
            return dict(base, success=self.nh_success, code="NOT_HOSTED", progress=1.0, transfer=None,
                        message=self.error + " (nothing physical: the scene's own verb is symbolic here as well)")
        if self.error:
            return dict(base, success=False, code=self.err_code or "NO_DRAW_PLAN", progress=0.0, message=self.error)
        self.sample()
        pulls = list(self.tr.pulls)
        ext = self._ext_pulls()
        if ext and not any(abs(p["travel_m"]) >= PULL_MIN_M for p in pulls):
            pulls, base["ext_pulls"] = ext, len(ext)
        op = self.tr.open_rec()
        held = bool(inner.held(self.obj_y))
        where_y = inner.where(self.obj_y)[0]
        in_clamp = self.obj_y in (getattr(inner, "clamp_state", None) or {}) and (self.where_y0 is None or where_y == self.where_y0)
        p_s = tuple(float(c) for c in inner.pose(self.obj_s)[0])
        ok, code = draw_code(pulls=pulls, open_pull=op, ever_on=self.tr.ever_on or bool(ext), travel_m=self.travel,
                             syringe_in_clamp=in_clamp, syringe_held=held)
        moved = [p for p in pulls if abs(p["travel_m"]) >= PULL_MIN_M]
        got = sum(p["travel_m"] for p in moved) + (op["travel_m"] if op else 0.0)
        base.update(station=self.station, stand=int(self.cs["stand"]) + 1, clamp=f"{self.cs.get('place')}:{self.cs.get('position')}",
                    plunger_travel_mm=round(got * 1e3, 2), travel_tol_mm=round(TRAVEL_TOL_M * 1e3, 1),
                    pulls=[{"travel_mm": round(p["travel_m"] * 1e3, 2), "lateral_mm": round(p["lateral_m"] * 1e3, 1),
                            "needle_ok": p["needle_ok"], "under_liquid_mm": (p.get("needle") or {}).get("under_liquid_mm"),
                            "why": (p.get("needle") or {}).get("why"), **({"scripted": True} if p.get("scripted") else {})} for p in moved],
                    plunger_held=op is not None, syringe_held=held, syringe_in_clamp=in_clamp, syringe_where=where_y,
                    source_where=inner.where(self.obj_s)[0], source_moved_mm=round(math.dist(p_s, self.p_s0) * 1e3, 1),
                    needle_at_start={k: self.needle0.get(k) for k in ("ok", "under_liquid_mm", "over_floor_mm", "radial_mm", "r_in_mm", "why")},
                    last_close=self.last_grip, ever_on_disc=self.tr.ever_on)
        prog = 1.0 if ok else round(0.9 * max(0.0, min(1.0, got / self.travel)) if self.travel > 0 else 0.0, 3)
        return dict(base, success=ok, code=code, progress=prog)

    # ------------------------------------------------------------------ facts
    def facts(self, frames) -> list:
        """Facts and tool docs only (never a method): what the draw is in this scene, the syringe / disc / needle geometry now, the
        hand orientation of the scene's own grip of the disc, the robot spot of the stand, the tests with their tolerances, the
        read-out.  ``frames(p, d=None)`` -> (world, action[, dir w, dir a])."""
        if self.not_hosted:
            return [f"This step's syringe draw has nothing physical in this scene ({self.error}); nothing physical is asked: end the "
                    "episode (done)."]
        if self.error:
            return [f"This step's syringe draw is not available in this scene: {self.error}."]
        T, TS, sy, inner = self.T, self.TS, self.sy, self.inner
        L = []
        jh = getattr(self.fp, "jaw_h", None)
        nm = (getattr(inner, "syringe_needle", None) or {}).get(self.obj_y)
        ntxt = "no needle (its Luer tip is the working point)"
        if nm is not None:
            nb = TS.NEEDLE_BODIES[inner.scene.needle_objs[nm]["type"]]
            ntxt = f"a {nb.get('size', '')} needle fitted (cannula {abs(nb['cannula_z'][1] - nb['cannula_z'][0]) * 1e3:.0f} mm; its point is the working point)"
        L.append(f"This step draws {self.v * 1e6:g} mL from {self.src} into the syringe {self.dst} ({self.type_y}): the scene's syringe draw. "
                 f"{self.dst} hangs in the clamp of syringe stand {int(self.cs['stand']) + 1} at the {self.station} "
                 f"({self.cs.get('place')}:{self.cs.get('position')}" + (f", jaws {float(jh) * 1e3:.0f} mm over its base" if jh else "")
                 + f"), {ntxt}, pointing down into {self.src} on the stand's base. In this scene the syringe is one rigid body held by the "
                 "clamp's jaws: its plunger does not move in it. The draw is the hand's own pull of the plunger's thumb-press disc: the "
                 f"hand's travel straight up while its ${{w_fingers}} hold the disc counts as the plunger's travel; {self.v * 1e6:g} mL = "
                 f"{self.travel * 1e3:.1f} mm of travel (bore radius {sy['bore_r_m'] * 1e3:.2f} mm: travel = volume / (pi r^2)).")
        disc, ax, o, _R = self.disc_now()
        dw, da, aw, aa = frames(disc, ax)
        ow, oa = frames(o)
        L.append(f"{self.dst} now: body origin (the barrel's base end) world {ow}, action frame {oa}; its axis (up, toward the plunger) world "
                 f"{aw}, action frame {aa}. Thumb-press disc (as the plunger stands pushed in): centre world {dw}, action frame {da}; "
                 f"O {2 * sy['disc_m'][0] * 1e3:.1f} mm, {sy['disc_m'][1] * 1e3:.1f} mm thick, on a plunger rod {sy['rod_m'][0] * 1e3:.1f} mm "
                 f"square standing {sy['rod_m'][1] * 1e3:.0f} mm over the finger flange ({sy['flange_m'][0] * 1e3:.1f} x "
                 f"{sy['flange_m'][1] * 1e3:.1f} mm); barrel O {sy['od_m'] * 1e3:.1f} mm.")
        q = self.cs.get("q")
        if q is not None:
            L.append(f"The scene's own draw closes the hand on the disc top-down with the hand at quat_xyzw world {_r(q)}, action frame "
                     f"{_q_action(inner, T.quat_mat(tuple(q)))} (its ${{w_fingers}} closing along world y).")
        sp = self.fp.spot
        L.append(f"The stand's own robot spot (where the scene's own draw stands the robot): station {self.station}, u_m "
                 f"{float(sp.u):.3f}, z_m {float(sp.z):.3f}, v_m {float(getattr(sp, 'v', 0.0)):.3f} (base primitive values).")
        L.append(f"The long ${{w_finger_pads}} are {2 * T.PAD_HALF_M * 1e3:.1f} mm long, centred on the ${{w_tcp}} along the hand's own z axis (a top-down "
                 f"hand: the ${{w_fingertips}} reach {T.PAD_HALF_M * 1e3:.1f} mm under the ${{w_tcp}}).")
        lo, hi = 2 * sy["disc_m"][0] - DISC_NARROW_M, 2 * sy["disc_m"][0] + DISC_WIDE_M
        L.append(f"The ${{w_fingers}} hold the disc when, after a close, they stopped at an opening between {lo * 1e3:.1f} and {hi * 1e3:.1f} mm "
                 f"(narrower: shut past the disc; wider: something wider than the disc between them) with the disc's centre within "
                 f"{(T.PAD_HALF_M - sy['disc_m'][1] / 2) * 1e3:.1f} mm of the ${{w_tcp}} along the hand's own z axis (between the ${{w_pads}}). A pull is "
                 f"the hand's travel along world z from that moment until the ${{w_fingers}} are commanded open; several "
                 "pulls add up, a travel down counts negative. The finger opening is gripper_opening_m in the outcomes.")
        chk = self._needle()
        pw, pa = frames(chk.get("point_w") or o)
        L.append(f"Needle test (the scene's own, taken at the moment the ${{w_fingers}} take the disc): the {'needle point' if nm is not None else 'tip'} "
                 f"inside {self.src} (horizontally within its inner radius at that height - 0.5 mm), at least 1.5 mm under the liquid "
                 f"surface and at least 0.5 mm over the floor. Now: point world {pw}, action frame {pa}; {chk.get('under_liquid_mm')} mm under "
                 f"the liquid, {chk.get('over_floor_mm')} mm over the floor, {chk.get('radial_mm')} mm off the axis (inner radius there "
                 f"{chk.get('r_in_mm')} mm): " + ("passes." if chk.get("ok") else f"fails ({chk.get('why')})."))
        L.append(f"Drawn (the scene's own criterion): the pulls add up to within {TRAVEL_TOL_M * 1e3:.0f} mm of {self.travel * 1e3:.1f} mm, "
                 "each pull that went up starting with the needle test passing. A pull taken with the needle test failing draws nothing "
                 "of the liquid and fails the step.")
        L.append("In this step closing the ${w_fingers} starts no hold of any container (as in the scene's own draw: the syringe stays in "
                 "the jaws, the source on the base); 'holding' stays null. actuate is not used in this step.")
        L.append(f"Read-out: drawn as above, the ${{w_fingers}} off the disc (opened) at the end, {self.dst} still in the stand's clamp and out "
                 "of the hand. The amount follows from the draw (settled by the lab's records).")
        from rua.skills import _terms as _TM

        return _TM.worded(self.s, L)   # 12-19: the hand words in the session's body terms


def _r(v, k=4):
    return [round(float(c), k) for c in v]


def _q_action(inner, Ree):
    """The hand quaternion (x, y, z, w) of an EE rotation given in the world, in the action (base) frame."""
    try:
        import numpy as np
        from scipy.spatial.transform import Rotation as _Rot

        from . import observe as OB

        Twb = OB.T_world_base(inner)
        Rb = np.asarray(Twb)[:3, :3].T @ np.asarray(Ree, dtype=float)
        return [round(float(c), 4) for c in _Rot.from_matrix(Rb).as_quat()]
    except Exception:  # noqa: BLE001
        return None
