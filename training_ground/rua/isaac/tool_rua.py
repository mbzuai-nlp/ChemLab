"""12-10 (amendment TL, round 1210_2158): pipette / scrape as RUA verbs - model-driven motion, symbolic actuation.

The scene's scripted verb (Matterix skills_tools._tool_verb) takes the tool from its stand, brings its working point (pipette tip end /
spoon centre) to the source's work point, draws (aspirate / scoop), carries it to the target, releases (dispense / tip), repeats per
stroke / spoonful, and puts the tool back on its stand.  Amounts never come from physics: the text world settles them.  Here:
  * the tool is held by the scene's own hold of the tool (its GraspAttach: the fingers closed at its grip) and leaves / re-enters its
    stand by the scene's dock rule (_dock_hook: undocked while held; re-docked when let go within the dock capture) - the model's own
    gripper actions;
  * the model moves the hand (move / turn); the new primitive actuate(tool, 'draw' | 'release') is the plunger / scoop-and-tip;
  * at each actuation the scene's OWN work check (_work_check: the working point in Isaac vs the container's pose now and the world's
    level, WORK_TOL, tilt and radial limits) decides whether it happened at the right place: a good draw loads the tool, a good release
    while loaded completes a stroke, a release while loaded elsewhere spills that load;
  * read-out: the planned number of strokes completed in order, nothing spilled or dropped, the tool back on its stand, nothing knocked.
Rows record transfer: "ledger" (the text world settles the amounts when the step is released).
"""
from __future__ import annotations

import math

ACTUATE_S = 0.5             # the plunger press / the scoop's turn: the arm held this long (physics seconds)


def _mods():
    from matterix_tasks.chemlab_embodied import skills_tools as STL
    from matterix_tasks.chemlab_embodied import tools as T

    return STL, T


def _r(v, k=4):
    return [round(float(c), k) for c in v]


def tool_state_text(name, tname, station, docked: bool, axis_w) -> str:
    """12-13 (wave 2): where the tool is, said once and without contradiction ('stands in its stand (not in its stand now)' was the
    text for a spatula lying on the bench after a drop).  axis_w: its axis (working point -> grip) in the world."""
    if docked:
        return f"Tool {name} (a {tname}) stands in its stand at the {station}."
    try:
        a = [float(c) for c in axis_w]
        n = math.sqrt(sum(c * c for c in a)) or 1.0
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, a[2] / n))))
        how = f"its axis (working point -> grip) is {tilt:.0f} deg from straight up"
    except Exception:  # noqa: BLE001
        how = "its pose is given below"
    return (f"Tool {name} (a {tname}) is NOT in its stand at the {station} now: it is out of the hand where it was last let go; {how}.")


class ToolUse:
    """One pipette / scrape episode (main thread)."""

    def __init__(self, sess, verb, plan, world):
        STL, T = _mods()
        self.s, self.inner, self.verb, self.T, self.STL = sess, sess.inner, verb, T, STL
        inner = self.inner
        full = dict(plan or {})
        full.setdefault("source", full.get("container"))
        if world is not None and not full.get("fills"):
            full["fills"] = {c: T.fill_of_world(world, c) for c in (full.get("source"), full.get("container"), full.get("target"))
                             if c and c in getattr(world, "containers", {})}
        self.full, self.world = full, world
        self.error = None
        self.not_hosted = False
        self.events = []
        self.loaded = False
        self.done_strokes = 0
        self.spilled = 0
        self.ever_held = False
        tgt_type = (inner.scene.spec.containers.get(full.get("target")) or {}).get("type")
        if verb == "pipette" and T.is_syringe(tgt_type):
            self.error = "the target is a syringe (the scene's syringe draw, not a pipette): not a RUA tool verb in this round"
            return
        tp = T.plan_tool(inner.scene, verb, full, world=world, fills=full.get("fills"), need_ik=False)
        if not tp.ok:
            self.error = f"tool plan: {tp.why} {str(tp.details)[:200]}"
            # 12-10: the scene does not host the verb's containers -> the scripted verb is symbolic there too (gold NOT_HOSTED, ok)
            self.not_hosted = "not hosted" in str(tp.why) or "not_hosted" in str(tp.details)
            return
        self.tp, self.tool = tp, tp.tool
        self.station = tp.phases[0].station
        self.name = STL.tool_names(self.station)[T.tool_key(tp.tool)]
        if self.name not in inner.env.scene.keys():
            self.error = f"no tool {self.name} in the scene"
            return
        self.strokes = int(tp.strokes)
        fills0 = dict(full.get("fills") or {})
        self.plans = [tp]
        for k in range(1, self.strokes):     # the source level before stroke k: its work points planned again (the scripted verb's rule)
            fk = T.stroke_fills(verb, full, fills0, k, self.strokes)
            tk = T.plan_tool(inner.scene, verb, full, world=world, fills=fk, need_ik=False, tool=tp.tool)
            self.plans.append(tk if tk.ok else None)
        self.docked0 = bool(inner.docked.get(self.name, True)) and not inner.held(self.name)
        self.src, self.dst = tp.phases[0].holder.cid, tp.phases[1].holder.cid
        # The scene's own work checks made by anything else than actuate (the scripted verb in a gold call): recorded, so a gold
        # call's strokes are judged by the same check (gold read-out agreement).  Instance attribute; removed by finish().
        self.ext, self._in_act = [], False
        orig = inner._work_check

        def _wc(name, tool, ph, plan, verb, _o=orig, _me=self):
            chk = _o(name, tool, ph, plan, verb)
            if name == _me.name and not _me._in_act:
                _me.ext.append((getattr(ph, "name", None), bool(chk and chk.get("ok"))))
            return chk
        inner._work_check = _wc
        self._wc_installed = True

    def sample(self):
        """12-12 (amendment HS-4): the tool in the hand at any physics sample of the episode counts as taken (before, only an actuate
        noticed it: a program that took the tool and put it back without actuating read TOOL_NOT_TAKEN)."""
        if self.error or self.ever_held:
            return
        try:
            self.ever_held = bool(self.inner.held(self.name))
        except Exception:  # noqa: BLE001
            pass

    def finish(self):
        if getattr(self, "_wc_installed", False):
            try:
                del self.inner._work_check
            except AttributeError:
                pass
            self._wc_installed = False

    def ext_strokes(self) -> int:
        """completed strokes in the recorded external work checks: a passing draw phase then a passing release phase"""
        n, loaded = 0, False
        for name, ok in self.ext:
            if name in ("aspirate", "scoop") and ok:
                loaded = True
            elif name not in ("aspirate", "scoop") and ok and loaded:
                n, loaded = n + 1, False
        return n

    # ------------------------------------------------------------------ geometry
    def _G(self):
        return self.tool.grip_cols          # EE axes in the tool frame: R_ee = R_tool G

    def _hand_offset(self):
        """The working point relative to the TCP while held as gripped, in the hand (TCP) frame: G^T (work_local - tcp_local)."""
        T = self.T
        d = T.sub(self.tool.work_local, self.tool.tcp_local)
        G = self._G()                       # grip_cols[c] = the EE's axis c in the tool frame (the columns of G)
        return tuple(sum(G[c][r] * d[r] for r in range(3)) for c in range(3))

    def tool_now(self):
        """(grip point, work point, tool axis, hand quaternion that grips it as it stands) in the world."""
        T = self.T
        p, R = self.inner._tool_pose(self.name)
        grip = T.add(p, T.mat_vec(R, self.tool.tcp_local))
        work = T.add(p, T.mat_vec(R, self.tool.work_local))
        axis = T.mat_vec(R, self.tool.axis_local)
        Ree = [[sum(R[i][k] * self.tool.grip_cols[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
        return grip, work, axis, Ree

    def phase(self, k, which):
        tp = self.plans[k] if k < len(self.plans) else None
        return None if tp is None else tp.phases[0 if which == "draw" else 1]

    # ------------------------------------------------------------------ the primitive (RuaSession._actuate, main thread)
    def actuate(self, tool, action):
        inner = self.inner
        if self.error:           # 12-17 (fix): no tool plan (target a syringe, containers not in the scene, no tool body) - the
            #                      object has no tool name then, and the call ended as a host error (500) instead of a refusal
            return {"status": "refused", "reason": "NO_TOOL_PLAN", "message": f"this step's tool cannot be used: {self.error}"[:400]}
        if tool != self.name:
            return {"status": "refused", "reason": "NOT_THE_TOOL", "message": f"{tool!r} is not a tool of this step"}
        held = bool(inner.held(self.name))
        self.ever_held = self.ever_held or held
        if not held:
            ev = {"event": action, "held": False, "effect": "nothing (the tool is not in the hand)"}
            self.events.append(ev)
            return {"status": "done", "actuated": False, "tool_loaded": self.loaded, "message": "the tool is not in the hand: nothing actuated"}
        k = self.done_strokes
        ph = self.phase(k, action)
        chk = None
        if ph is not None:
            try:
                self._in_act = True
                chk = inner._work_check(self.name, self.tool, ph, self.full, self.verb)
            except Exception as exc:  # noqa: BLE001
                chk = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
            finally:
                self._in_act = False
        ok = bool(chk and chk.get("ok"))
        ev = {"event": action, "stroke": k + 1, "phase": getattr(ph, "name", None), "ok": ok, "check": chk, "loaded_before": self.loaded}
        if action == "draw":
            if self.loaded:
                ev["effect"] = "already loaded: nothing"
            elif k >= self.strokes:
                ev["effect"] = "all strokes done: drew nothing counted"
            elif ok:
                self.loaded = True
                ev["effect"] = "loaded"
            else:
                ev["effect"] = "not at the source's work point: nothing taken"
        else:
            if not self.loaded:
                ev["effect"] = "not loaded: nothing"
            elif ok:
                self.loaded = False
                self.done_strokes += 1
                ev["effect"] = "delivered"
            else:
                self.loaded = False
                self.spilled += 1
                ev["effect"] = "released outside the target's work point: the load is lost (spilled)"
        self.events.append(ev)
        return {"status": "done", "actuated": True, "tool_loaded": self.loaded}

    # ------------------------------------------------------------------ read-out
    def readout(self, collateral_knocked) -> dict:
        inner = self.inner
        base = {"verb": self.verb, "transfer": "ledger", "events": [{k: v for k, v in e.items() if k != "check"} for e in self.events[-16:]],
                "checks": [e.get("check") for e in self.events[-16:]]}
        if self.error and getattr(self, "not_hosted", False):
            return dict(base, success=True, code="NOT_HOSTED", progress=1.0, transfer=None,
                        message=self.error + " (nothing physical: the scene's own verb is symbolic here as well)")
        if self.error:
            return dict(base, success=False, code="NO_TOOL_PLAN", progress=0.0, message=self.error)
        held = bool(inner.held(self.name))
        docked = bool(inner.docked.get(self.name)) and not held
        grip, work, axis, _ = self.tool_now()
        dp, _dq = inner._dock_pose(self.name)
        base.update(tool=self.name, strokes_needed=self.strokes, strokes_done=self.done_strokes, spilled=self.spilled, loaded=self.loaded,
                    tool_held=held, tool_docked=docked, tool_off_dock_mm=round(1e3 * math.dist(tuple(float(c) for c in inner._tool_pose(self.name)[0]), dp), 1))
        ext = self.ext_strokes()
        if ext:                                       # a gold call's strokes, judged by the scene's own work check
            base["ext_strokes"] = ext
            self.done_strokes = max(self.done_strokes, ext)
            self.ever_held = True
            base["strokes_done"] = self.done_strokes
        if not self.ever_held and self.done_strokes == 0:
            code = "TOOL_NOT_TAKEN"
        elif self.spilled:
            code = "SPILLED"
        elif self.loaded and not held:
            code = "TOOL_DROPPED"
        elif self.done_strokes < self.strokes:
            code = "STROKES_SHORT"
        elif not docked:
            code = "TOOL_NOT_RETURNED" if held or base["tool_off_dock_mm"] < 300 else "TOOL_DROPPED"
        elif collateral_knocked:
            code = "KNOCKED"
        else:
            code = "OK"
        prog = 1.0 if code == "OK" else round(0.9 * self.done_strokes / max(1, self.strokes), 3)
        return dict(base, success=code == "OK", code=code, progress=prog)

    # ------------------------------------------------------------------ facts
    def facts(self, frames) -> list:
        T = self.T
        if self.error:
            if self.not_hosted:
                return [f"This step's containers are not in this scene ({self.error}); nothing physical is asked: end the episode (done)."]
            return [f"This step's tool use is not available in this scene: {self.error}."]
        L = []
        grip, work, axis, Ree = self.tool_now()
        gw, gb, aw, ab = frames(grip, axis)
        ww, wb = frames(work)
        from scipy.spatial.transform import Rotation as _Rot

        try:
            import numpy as np

            from . import observe as OB

            Twb = OB.T_world_base(self.inner)
            Rb = np.asarray(Twb)[:3, :3].T @ np.asarray(Ree)
            qb = [round(float(c), 4) for c in _Rot.from_matrix(Rb).as_quat()]
        except Exception:  # noqa: BLE001
            qb = None
        tname = {"pipette": "pipette", "pipette10": "10 mL pipette", "pipette200": "20-200 uL pipette with a gel-loading tip"}.get(
            T.tool_key(self.tool), self.tool.name)
        L.append(tool_state_text(self.name, tname, self.station, self.docked0, axis)
                 + f" Its grip point (where the ${{w_tcp}} is when the hand holds it) is now "
                 f"world {gw}, action frame {gb}; the hand orientation that holds it as it {'stands' if self.docked0 else 'is now'}: "
                 f"quat_xyzw {qb} (action frame); "
                 f"${{w_fingers}} {self.tool.grip_width_m * 1e3:.1f} mm apart on it. Its working point ("
                 + ("the tip's end" if self.verb == "pipette" else "the spoon's centre") + f") now: world {ww}, action frame {wb}; "
                 f"its axis (working point -> grip) world {aw}, action frame {ab}.")
        L.append(f"In the scene graph (scene_graph(['{self.name}'])) the tool is '{self.name}:grip' and '{self.name}:work' (measured now, "
                 "also while it is in the hand).")
        off = self._hand_offset()
        L.append(f"Held as gripped, the working point is at ${{w_tcp}} + R_hand * {[round(c, 4) for c in off]} (m, in the hand's own frame: "
                 "x, y, z of the ${w_tcp} quaternion); a top-down hand (yaw/pitch/roll 0) has its z pointing down.")
        L.append("Hold rule: closing the ${w_fingers} with the ${w_tcp} at the grip point holds the tool (the scene's hold); it leaves its stand "
                 "when held, and goes back into the stand when let go within 25 mm and 12 deg of its stand pose.")
        verb_draw = "aspirate (the plunger)" if self.verb == "pipette" else "scoop (the spoon fills)"
        verb_rel = "dispense" if self.verb == "pipette" else "tip the spoon out"
        L.append(f"actuate({self.name!r}, 'draw') = {verb_draw}; actuate({self.name!r}, 'release') = {verb_rel}. Each takes "
                 f"{ACTUATE_S:.1f} s with the arm held still. A draw counts only with the working point at the source's work point "
                 "(bands below); a release while loaded counts only at the target's; a release while loaded anywhere else loses that load "
                 "(spilled, fails the step). The outcome says whether the tool is loaded.")
        WT = self.STL.WORK_TOL
        for k, tp in enumerate(self.plans):
            if tp is None:
                L.append(f"Stroke {k + 1}: no work point (the source's level is out of reach of this tool).")
                continue
            for ph in tp.phases:
                pw, pb = frames(ph.W)
                lo, hi = WT[ph.name]
                if ph.name == "aspirate":
                    band = (f"{lo * 1e3:.1f}..{hi * 1e3:.1f} mm under the liquid surface, above the floor, inside the vessel's wall, tool "
                            "axis within 8 deg of vertical")
                elif ph.name == "scoop":
                    band = f"{lo * 1e3:.1f}..{hi * 1e3:.1f} mm into the solid's surface (or on the floor), inside the vessel's wall"
                elif ph.name == "dispense":
                    band = f"{lo * 1e3:.1f}..{hi * 1e3:.1f} mm below the rim, inside the mouth, tool axis within 47 deg of vertical"
                else:
                    band = f"{lo * 1e3:.1f}..{hi * 1e3:.1f} mm below the rim, inside the mouth (+2 mm)"
                L.append(f"Stroke {k + 1} {ph.name} in {ph.holder.cid}: a good working point is world {pw}, action frame {pb}; accepted "
                         f"band: {band}.")
        L.append(f"Read-out: all {self.strokes} " + ("stroke(s)" if self.verb == "pipette" else "spoonful(s)") + " drawn from "
                 f"{self.src} and released into {self.dst} in order, nothing spilled or dropped, the tool back in its stand and out of "
                 "the hand, no other container knocked. The amounts follow from the strokes (settled by the lab's records).")
        from rua.skills import _terms as _TM

        return _TM.worded(self.s, L)   # 12-19: the hand words in the session's body terms
