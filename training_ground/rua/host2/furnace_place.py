"""The muffle furnace's place tolerance for a crucible.  Setting HOST2_FURNACE_PLACE_MM: 8 (the default) = the lab as before;
the project's value is 25 (12-23 12:36: "the crucible may stand up to 25 mm from its spot if it stands upright and wholly inside the chamber").

What was wrong: a crucible set on the hearth of the Nabertherm L 9 has to stand within 8 mm of its spot (4 mm in height, 6 deg).  The 8 mm are no number of the
furnace: they are PLACE_TOL of the set-down test the build wrote for the old arm's tongs (Matterix chemlab_embodied/tools_extra.py), which rua/isaac/tongs_rua.py
asks of every vessel at a furnace slot.  The maker's manual only wants the vessel in the middle of the floor.  Nothing on that flat floor fixes a spot; the same
crucible may stand 40 mm off on a balance pan.  In run2 (12-22 / 12-23) 9 of the first 27 MISPLACED furnace places stood upright on the floor 8.3 .. 26 mm off.

What changes with a value above 8, and only for a place of a vessel at a hearth slot of nabertherm_l9 (no other furnace, no pick, no other class):
  * horizontally the vessel may stand up to that many mm from the slot's rest point;
  * further than the old 8 mm it counts only when the whole vessel stands inside the chamber: its widest outline (the rim) at least CLEAR_M from both side
    walls, from the back wall and from the floor's front edge (where the shut door's plug stands);
  * height (4 mm) and tilt (6 deg) are the build's, unchanged: so it stands ON the floor, upright; a vessel that leans on a wall fails the tilt.
  * the live line and the reward ladder take the judge's 6 deg as this place's lean limit instead of the location rule's 15.
The one number is read by all who use it: the judge (tongs_rua.TongsUse.readout through the episode's TX), the step's facts (rua/skills/_facts.py place(),
tongs_rua.facts), the live [target] line (rua/skills/_now.py) and the reward ladder (rua/skills/place/reward.py), each through `sess.tongs.TX.PLACE_TOL`;
the chamber rule is `stands_inside`, asked by the judge (readout below), the reward and both texts.

How: nothing in rua/isaac or in the build is edited.  wrap() (called by rua/skills/place/scene.py right after the tongs episode of the step is made) gives THAT
episode object its own view of the build's tools_extra (_Slot: every name of the module, PLACE_TOL with the new first number) and a read-out that adds the
chamber rule.  A value outside 8 .. 25 is not approved: it counts as 8 and is said once in the log.

The chamber (furnace frame = the asset's base_link: x across, to the right seen from the front; y to the back; z up from the bench): Chemistry-Sim
assets/basic40_batch02/t1_thermal/nabertherm_l9/collision_proxies.json, component "chamber": floor top z 0.285, side walls' inner faces x -0.115 / +0.115, back
wall's inner face y 0.090, the floor's front edge y -0.150 (the door's hinge at y -0.2075 + its plug's inner face 0.0575 = -0.150: the shut door closes the floor's
edge).  230 x 240 mm, the maker's inner size of the L 9/11 (230 x 240 x 170 mm)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_FURNACE_PLACE_MM"
IID = "nabertherm_l9"
OLD_MM, MAX_MM = 8.0, 25.0
CHAMBER = {"x": (-0.115, 0.115), "y": (-0.150, 0.090), "floor_z": 0.285}      # furnace frame, m (see the head)
CLEAR_M = 0.007
# "wholly inside, touching no wall": the rim this far from every wall and from the floor's front edge.  7 mm = room for what takes the vessel out again: the
# furnace tongs' bow is a 6.5 mm bar on either side of the vessel (MSE LS0174, tools_extra_specs.TONGS_MF "bar_m"; its jaws are drawn only, nothing in the
# simulator would stop them in a wall).  From hearth_1 / hearth_3 the nearer side wall is 27.5 mm from the rim: toward it the vessel may stand 20.5 mm off, in
# every other direction the full setting.  (First 2 mm, 12-23 13:1x: a crucible 25 mm toward that wall then stood 2.5 mm from it.)
FRONT = "the floor's front edge"
STATE: dict = {"said": False, "frame": None}


def mm() -> float:
    """The setting as a number of mm; anything that is not within 8 .. 25 counts as 8 (not approved)."""
    raw = os.environ.get(ENV, "")
    try:
        v = float(raw) if raw.strip() else OLD_MM
    except ValueError:
        v = float("nan")
    if not (OLD_MM <= v <= MAX_MM):
        if not STATE["said"]:
            STATE["said"] = True
            print(f"[host2] furnace place: {ENV}={raw!r} is not within {OLD_MM:.0f} .. {MAX_MM:.0f} mm: {OLD_MM:.0f} mm as before", flush=True)
        return OLD_MM
    return v


def on() -> bool:
    return mm() > OLD_MM


def margins(u: float, v: float, radius: float) -> dict:
    """Pure.  A round vessel of that radius with its axis at (u, v) in the furnace frame: how far its outline is from each wall and from the floor's front
    edge (m; negative = through it), and the least of them."""
    (x0, x1), (y0, y1) = CHAMBER["x"], CHAMBER["y"]
    m = {"left wall": u - radius - x0, "right wall": x1 - (u + radius), "back wall": y1 - (v + radius), FRONT: v - radius - y0}
    k = min(m, key=m.get)
    return {"to": m, "least": m[k], "least_at": k}


def allowed(off_mm: float, least_m, limit_mm=None) -> bool:
    """Pure.  The horizontal part of the rule: within the old 8 mm as before; up to the setting when the whole vessel is inside the chamber."""
    limit = mm() if limit_mm is None else float(limit_mm)
    if off_mm <= OLD_MM:
        return True
    return off_mm <= limit and least_m is not None and least_m >= CLEAR_M


def frame(inner):
    """(origin, ex, ey) of the furnace's base_link in the world, read once from the stage (an instrument does not move after the room has placed it)."""
    if STATE["frame"] is not None and STATE["frame"][0] is inner:
        return STATE["frame"][1]
    import numpy as np
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom

    stage = sim_utils.get_current_stage()
    root = str(inner.env.scene[IID].cfg.prim_path).replace("env_.*", "env_0")
    prim = stage.GetPrimAtPath(f"{root}/Geometry/base_link")
    if not prim.IsValid():
        prim = stage.GetPrimAtPath(root)
    M = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    o = np.array(M.Transform(Gf.Vec3d(0, 0, 0)), float)
    ex = np.array(M.TransformDir(Gf.Vec3d(1, 0, 0)), float)
    ex[2] = 0.0
    ex /= np.linalg.norm(ex)
    got = (o, ex, np.array([-ex[1], ex[0], 0.0]))
    STATE["frame"] = (inner, got)
    return got


def in_furnace(inner, p) -> tuple:
    """A world point in the furnace frame (u across, v to the back, w up)."""
    o, ex, ey = frame(inner)
    d = [float(p[i]) - float(o[i]) for i in range(3)]
    return (d[0] * float(ex[0]) + d[1] * float(ex[1]), d[0] * float(ey[0]) + d[1] * float(ey[1]), d[2])


class _Slot:
    """The build's tools_extra as this step's tongs episode sees it: every name as there, PLACE_TOL with the setting as its first number, and the chamber rule."""

    def __init__(self, tx, inner, obj, radius, rest_w):
        self.__dict__.update(_tx=tx, _inner=inner, _obj=obj, _radius=float(radius), _rest=tuple(float(c) for c in rest_w),
                             PLACE_TOL=(mm() * 1e-3,) + tuple(tx.PLACE_TOL[1:]), OLD_M=OLD_MM * 1e-3, CLEAR_M=CLEAR_M,
                             LEAN_DEG=float(tx.PLACE_TOL[2]))

    def __getattr__(self, name):
        return getattr(self._tx, name)

    def room(self, p=None) -> dict:
        """margins() of the vessel where it is now (or with its axis at the world point p)."""
        if p is None:
            p = self._inner.pose(self._obj)[0]
        u, v, _w = in_furnace(self._inner, [float(c) for c in p])
        return margins(u, v, self._radius)

    def stands_inside(self, off_m=None, p=None):
        """(ok, margins): the horizontal part of the rule for the vessel as it stands now.  off_m: its distance from the rest point when the caller has it."""
        if p is None:
            p = [float(c) for c in self._inner.pose(self._obj)[0]]
        if off_m is None:
            off_m = math.hypot(p[0] - self._rest[0], p[1] - self._rest[1])
        try:
            m = self.room(p)
        except Exception:  # noqa: BLE001 - the chamber not readable: only the old 8 mm count (never looser than approved)
            return 1e3 * off_m <= OLD_MM, None
        return allowed(1e3 * off_m, m["least"], 1e3 * self.PLACE_TOL[0]), m


def _words(m) -> str:
    return (f"{1e3 * abs(m['least']):.0f} mm past {m['least_at']}" if m["least"] < 0.0 else f"{1e3 * m['least']:.0f} mm from {m['least_at']}")


def wrap(sess, tongs, cls, plan=None):
    """rua/skills/place/scene.py, after the step's tongs episode is made.  Returns it; changed only for a place at a hearth of the muffle furnace with the
    setting above 8.  Never raises: on any error the episode stays the build's (8 mm)."""
    if tongs is None or cls != "place" or not on():
        return tongs
    try:
        if getattr(tongs, "error", None) or str(getattr(tongs.kit, "instrument", "")) != IID:
            return tongs
        slot = _Slot(tongs.TX, tongs.inner, tongs.obj, tongs.r_v, tongs.t_slot.rest_w)
        slot.room(slot._rest)                                    # the chamber must be readable now, else nothing is changed
        inner_readout = tongs.readout

        def readout(r):
            r = inner_readout(r)                                 # the build's rule with the setting as its horizontal number
            try:
                chk = r.get("at_slot") or {}
                ok, m = slot.stands_inside(float(chk["off_mm"]) * 1e-3)
                r["chamber"] = {"place_mm": mm(), "old_mm": OLD_MM, "clear_mm": 1e3 * CLEAR_M, "inside": bool(ok),
                                **({"least_mm": round(1e3 * m["least"], 1), "least_at": m["least_at"],
                                    "to_mm": {k: round(1e3 * v, 1) for k, v in m["to"].items()}} if m else {})}
                if not ok and (r.get("own_success") or r.get("success")):
                    r["own_success"], r["own_code"] = False, "MISPLACED"
                    if r.get("success"):
                        r["success"], r["code"] = False, "MISPLACED"
            except Exception as exc:  # noqa: BLE001 - said in the read-out, never looser than the old rule
                r["chamber"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
                if float((r.get("at_slot") or {}).get("off_mm") or 0.0) > OLD_MM and (r.get("own_success") or r.get("success")):
                    r["own_success"], r["own_code"] = False, "MISPLACED"
                    if r.get("success"):
                        r["success"], r["code"] = False, "MISPLACED"
            return r

        tongs.TX, tongs.readout = slot, readout
    except Exception as exc:  # noqa: BLE001
        sess.__dict__["furnace_place_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return tongs


def slot_of(sess):
    """The step's _Slot, or None (setting at 8, another place, another class)."""
    tx = getattr(getattr(sess, "tongs", None), "TX", None)
    return tx if isinstance(tx, _Slot) else None


def lines(sess, cid) -> list:
    """The step's fact about the chamber rule, after the place's own line (which already names the setting as its sideways number)."""
    s = slot_of(sess)
    if s is None:
        return []
    m = s.room(s._rest)
    (x0, x1), (y0, y1) = CHAMBER["x"], CHAMBER["y"]
    return [f"Further than {OLD_MM:.0f} mm from that point {cid} counts as placed only while the whole of it stands on the furnace chamber's floor, its rim at least "
            f"{1e3 * CLEAR_M:.0f} mm from every wall and from the floor's front edge. The floor is {1e3 * (x1 - x0):.0f} mm wide and {1e3 * (y1 - y0):.0f} mm deep; with its base "
            f"centre on that point the rim ({2e3 * s._radius:.0f} mm across) is {1e3 * m['to']['left wall']:.0f} mm from the left wall, {1e3 * m['to']['right wall']:.0f} mm from "
            f"the right wall, {1e3 * m['to']['back wall']:.0f} mm from the back wall and {1e3 * m['to'][FRONT]:.0f} mm from the floor's front edge."]


def lean_deg(sess) -> float | None:
    """For the live [target] line: the lean this place's judge allows (the build's PLACE_TOL third number, 6 deg), or None (setting at 8, another place: the
    location rule's 15 deg as before).  "make live line and reward say the furnace judge's 6 deg of lean, not 15 (same switch)": a crucible
    let go at 7 deg read "release" 0.9 and was MISPLACED.  The reward reads the same number as `LEAN_DEG` of the step's slot (rua/skills/place/reward.py)."""
    s = slot_of(sess)
    return None if s is None else float(s.LEAN_DEG)


def now_word(sess, side_mm):
    """For the live [target] line: None, or what keeps a vessel that is within the setting but further than 8 mm from counting."""
    s = slot_of(sess)
    if s is None or side_mm is None or not (OLD_MM < float(side_mm) <= 1e3 * s.PLACE_TOL[0]):
        return None
    ok, m = s.stands_inside(float(side_mm) * 1e-3)
    if ok or m is None:
        return None
    return f"not wholly inside the chamber: its rim is {_words(m)} ({1e3 * CLEAR_M:.0f} mm asked)"
