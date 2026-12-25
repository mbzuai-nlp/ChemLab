"""12-13 (amendment TG): a furnace pick / place with tongs as RUA verbs - model-driven motion, symbolic jaw closing.

The scene's scripted verb (Matterix tools_extra.ExtraToolExecutorMixin._tongs_verb; kits tools_extra.KIT_LENEO: the Malvern LeNeo's
crucible / mould with the TGS300-5 tongs, KIT_MF: the Nabertherm L 9's hearth_1-4 with the MSE LS0174 bow tongs) passes the vessel
between the bare hand and the tongs at a hand-over point beside the furnace:
  place: the hand sets the vessel down at the hand-over point, takes the tongs off their rack, the jaws close around the vessel there,
         the tongs carry it in through the furnace's opening, set it down in the slot, open, come out, go back onto their rack;
  pick:  the tongs from their rack, in through the opening, the jaws close around the vessel in the slot, out, set it down at the
         hand-over point, open, back onto the rack; the bare hand picks the vessel there (the verb ends with it in the hand).
Here the model moves the hand (and the base) itself; the tongs are held by the scene's own hold of a tool (the fingers closed at their
grip) and go back onto their rack by the scene's dock rule (_dock_hook); the new symbolic act is actuate(tongs, 'draw' | 'release'):
  * draw: the scene's OWN test (the scripted grip_here): the jaws' working point from the vessel's axis at the kit's grip height,
    ExtraToolExecutorMixin._tx_jaws_err(tongs, vessel, h, kit.grip_z(h, type)) -> (horizontal, vertical); both <= tools_extra.JAW_TOL_M
    -> the scene's own hold (_tongs_joint_on: a fixed joint hand <-> vessel, tongs_hold, the vessel's slots let go);
  * release: the scene's own let-go (_tongs_joint_off: the joint off, the slots back);
  * tongs out of the hand with the vessel in the jaws: let go where it is (the scripted fail() does the same).
Read-out (as the scripted verb leaves the world): place - the vessel at the slot by the scene's own set-down test (_tx_vessel_at against
the slot's rest pose, _tx_ok_at: tools_extra.PLACE_TOL), out of the jaws and out of the hand, the tongs back on their rack; pick - the
vessel in the bare hand (the hand's own hold, not the jaws), the tongs back on their rack.  Nothing here moves a body by itself.
"""
from __future__ import annotations


def dock_capture() -> tuple:
    """(m, deg): the scene's one dock-capture rule for a tool let go near its rest pose (skills_tools.DOCK_CAPTURE_M / _DEG), as the
    pipette's and the tweezers' facts state it (12-17: the tongs' facts gave no numbers)."""
    from matterix_tasks.chemlab_embodied import skills_tools as STL

    return float(STL.DOCK_CAPTURE_M), float(STL.DOCK_CAPTURE_DEG)

import math

ACTUATE_S = 0.5             # the jaws close / open: the arm held this long (physics seconds; as tool_rua.ACTUATE_S)
DROPPED_FAR_MM = 300.0      # as tool_rua / boat_rua: a tool off its dock by more than this and out of the hand was dropped


def _mods():
    from matterix_tasks.chemlab_embodied import tools as T
    from matterix_tasks.chemlab_embodied import tools_extra as TX

    return T, TX


def _r(v, k=4):
    return [round(float(c), k) for c in v]


def jaws_check(e_xy, e_z, tol) -> dict:
    """The scripted grip_here test (tools_extra._tongs_verb): fails when e_xy > JAW_TOL_M or abs(e_z) > JAW_TOL_M.  Pure."""
    fails = (["across"] if e_xy > tol else []) + (["height"] if abs(e_z) > tol else [])
    return {"ok": not fails, "fails": fails, "off_axis_mm": round(e_xy * 1e3, 2), "dz_mm": round(e_z * 1e3, 2), "tol_mm": round(tol * 1e3, 2)}


def set_down_ok(chk, place_tol) -> bool:
    """tools_extra.ExtraToolExecutorMixin._tx_ok_at with PLACE_TOL = (offset m, height m, tilt deg).  Pure."""
    return (chk["off_mm"] <= place_tol[0] * 1e3 and abs(chk["dz_mm"]) <= place_tol[1] * 1e3 and chk["tilt_deg"] <= place_tol[2])


def tongs_code(verb, *, base_code, base_success, ever_held, tongs_held, tongs_docked, tongs_off_dock_mm, in_jaws, hand_holds, at_slot):
    """(success, code) of a tongs pick / place.  pick: the vessel in the hand's own hold (not the jaws) and the tongs back on their
    rack; place: the class read-out AND the scene's set-down test at the slot, the vessel out of the jaws, the tongs back on their
    rack, out of the hand.  Pure."""
    def tongs_back():
        if tongs_docked and not tongs_held:
            return None
        if not tongs_held and tongs_off_dock_mm is not None and tongs_off_dock_mm >= DROPPED_FAR_MM:
            return "TOOL_DROPPED"
        return "TOOL_NOT_RETURNED"
    if verb == "pick":
        if not ever_held:
            return False, "TOOL_NOT_TAKEN" if not base_success else base_code
        if in_jaws:
            return False, "STILL_IN_TONGS"
        if not hand_holds:
            return False, base_code if not base_success and base_code not in (None, "OK") else "NOT_HELD"
        tb = tongs_back()
        return (False, tb) if tb else (True, "OK")
    if in_jaws:
        return False, "STILL_IN_TONGS"
    if not base_success:
        return False, base_code
    if not at_slot:
        return False, "MISPLACED"
    tb = tongs_back()
    return (False, tb) if tb else (True, base_code or "OK")


def is_tongs_step(inner, world, verb, args) -> bool:
    """True when the scene's own executor would do this pick / place with a kit's tongs (Matterix tools_extra.tongs_step on the
    normalized plan, the kit's tongs built in this scene)."""
    if verb not in ("pick", "place") or not getattr(getattr(inner, "scene", None), "tongs_places", None):
        return False
    try:
        T, TX = _mods()
        from matterix_tasks.chemlab_embodied.executor import normalize_plan

        full = normalize_plan(world, verb, list(args or []), {}, {})
        if verb == "place" and not full.get("container") and world is not None:
            full["container"] = world.robot.holding
        st = TX.tongs_step(inner.scene, verb, full)
        if st is None:
            return False
        kit = TX.kit_at(full, verb)
        lay = inner.scene.instruments.get(kit.instrument, (None,))[0]
        return lay is not None and TX.tongs_name(lay.station, kit) in (getattr(inner, "tool_list", []) or [])
    except Exception:  # noqa: BLE001 - not decidable: not a tongs step
        return False


class TongsUse:
    """One tongs pick / place episode (main thread)."""

    def __init__(self, sess, verb, cid, plan):
        T, TX = _mods()
        self.s, self.inner, self.verb, self.cid, self.T, self.TX = sess, sess.inner, verb, cid, T, TX
        inner = self.inner
        sc = inner.scene
        self.error = None
        self.events = []
        self.ever_held = False
        self.suspended = None
        self.dropped_with_tool = False
        full = dict(plan or {})
        full["container"] = cid
        self.obj = sc.containers.get(cid)
        if self.obj is None:
            self.error = f"{cid} is not in the scene"
            return
        if verb == "pick" and not full.get("from"):
            try:
                full["from"] = inner.where(self.obj)[0]
            except Exception:  # noqa: BLE001
                pass
        st_ = TX.tongs_step(sc, verb, full)
        if st_ is None:
            self.error = "not a tongs step"
            return
        self.slot = st_[1]
        self.kit = TX.kit_at(full, verb)
        self.lay = sc.instruments[self.kit.instrument][0]
        self.st = self.lay.station
        self.tg = TX.tongs_name(self.st, self.kit)
        if self.tg not in (getattr(inner, "tool_list", []) or []):
            self.error = f"no {self.kit.label} in this scene"
            return
        self.tp = sc.tongs_places[self.st]
        self.tool = self.kit.tool
        self.r_v, self.h_v, self.typ = TX._vessel(sc, cid)
        self.zg = float(self.kit.grip_z(self.h_v, self.typ))
        self.t_slot = sc.target({"instrument": self.kit.instrument, "slot": self.slot}, cid)
        inner.__dict__.setdefault("tongs_hold", {})
        # the scripted verb's own set-up at its start: the kit's furnace slots without snap (hole rows), the vessel's rest attitude as
        # the tilt reference of the set-down test (row 2902)
        inner._slots_upright(self.kit.instrument, self.kit.hold_closed)
        t0 = inner._tx_tilt(self.obj)
        if TX.TONGS_TILT_REST:
            t0 = 180.0 if t0 > 90.0 else 0.0
        inner.__dict__.setdefault("_tx_tilt0", {})[self.obj] = t0
        self.in_jaws0 = self.obj in inner.tongs_hold

    # ------------------------------------------------------------------ episode hooks
    def sample(self):
        """Every SAMPLE_EVERY physics steps: the tongs held (once) - the containers' hold start suspended while a tool is in the hand
        (as the scripted take_tongs); tongs out of the hand with the vessel in the jaws -> the scene's let-go where it is."""
        if self.error:
            return
        inner = self.inner
        held = bool(inner.held(self.tg))
        if held:
            self.ever_held = True
            if self.suspended is None:
                self.suspended = inner._suspend_container_holds(True)
                self.events.append({"event": "tongs in the hand", "env_step": self.s.env_steps})
        else:
            if self.obj in inner.tongs_hold:
                inner._tongs_joint_off(self.obj)
                self.dropped_with_tool = True
                self.events.append({"event": "tongs left the hand with the vessel in the jaws: let go", "env_step": self.s.env_steps})
            if self.suspended is not None:
                inner._suspend_container_holds(False, self.suspended)
                self.suspended = None
                self.events.append({"event": "tongs out of the hand", "env_step": self.s.env_steps})

    def finish(self):
        if self.suspended is not None:
            try:
                self.inner._suspend_container_holds(False, self.suspended)
            finally:
                self.suspended = None

    def jaws_now(self) -> dict:
        e_xy, e_z = self.inner._tx_jaws_err(self.tg, self.obj, self.h_v, self.zg)
        return jaws_check(e_xy, e_z, self.TX.JAW_TOL_M)

    def actuate(self, tool, action) -> dict:
        inner = self.inner
        if self.error:
            return {"status": "refused", "reason": "NO_TOOL", "message": self.error}
        if tool != self.tg:
            return {"status": "refused", "reason": "NOT_THE_TOOL", "message": f"{tool!r} is not a tool of this step (the tongs: {self.tg})"}
        if action not in ("draw", "release"):
            return {"status": "refused", "reason": "BAD_ACTION", "message": "tongs: 'draw' closes the jaws, 'release' opens them"}
        if not inner.held(self.tg):
            return {"status": "refused", "reason": "TOOL_NOT_HELD", "message": f"{self.tg} is not in the hand"}
        if action == "draw":
            if self.obj in inner.tongs_hold:
                return {"status": "done", "actuated": False, "in_jaws": True, "message": f"{self.cid} is in the jaws already"}
            chk = self.jaws_now()
            self.events.append({"event": "draw", "check": chk, "env_step": self.s.env_steps})
            if chk["ok"]:
                inner._tongs_joint_on(self.tg, self.obj)
                inner.__dict__["_tx_ref"] = inner._tx_rel(self.tg, self.obj)
            return {"status": "done", "actuated": True, "in_jaws": self.obj in inner.tongs_hold, "check": chk,
                    "message": "" if chk["ok"] else f"the jaws closed on nothing: not around {self.cid} ({', '.join(chk['fails'])})"}
        was = self.obj in inner.tongs_hold
        if was:
            inner._tongs_joint_off(self.obj)
        self.events.append({"event": "release", "had": was, "env_step": self.s.env_steps})
        return {"status": "done", "actuated": True, "in_jaws": False, "released": was, "message": "" if was else "the jaws held nothing"}

    def tongs_state(self) -> dict:
        inner = self.inner
        held = bool(inner.held(self.tg))
        docked = bool((getattr(inner, "docked", None) or {}).get(self.tg)) and not held
        try:
            dp, _dq = inner._dock_pose(self.tg)
            off = round(1e3 * math.dist(tuple(float(c) for c in inner._tool_pose(self.tg)[0]), tuple(float(c) for c in dp)), 1)
        except Exception:  # noqa: BLE001
            off = None
        return {"tongs": self.tg, "tongs_held": held, "tongs_docked": docked, "tongs_off_dock_mm": off}

    def readout(self, r: dict) -> dict:
        r = dict(r)
        if self.error:
            r["tongs_error"] = self.error
            return r
        inner = self.inner
        st = self.tongs_state()
        in_jaws = self.obj in inner.tongs_hold
        chk = inner._tx_vessel_at(self.obj, tuple(self.t_slot.rest_w))
        try:
            hand = inner.holding() == self.obj and not in_jaws
        except Exception:  # noqa: BLE001
            hand = False
        r.update(st, vessel_in_jaws=in_jaws, vessel_in_hand=hand, tongs_ever_held=self.ever_held, at_slot=chk,
                 tongs_events=[{k: v for k, v in e.items()} for e in self.events[-12:]],
                 dropped_with_tongs=self.dropped_with_tool)
        base_ok = r.get("own_success") if "own_success" in r else r.get("success")
        base_code_ = r.get("own_code") if "own_code" in r else r.get("code")
        ok, code = tongs_code(self.verb, base_code=base_code_, base_success=bool(base_ok), ever_held=self.ever_held,
                              tongs_held=st["tongs_held"], tongs_docked=st["tongs_docked"], tongs_off_dock_mm=st["tongs_off_dock_mm"],
                              in_jaws=in_jaws, hand_holds=hand, at_slot=set_down_ok(chk, self.TX.PLACE_TOL))
        r["own_success"], r["own_code"] = ok, code
        if r.get("success") and not ok:
            r["success"], r["code"] = False, code
        elif not r.get("success") and code != base_code_ and r.get("code") == base_code_:
            r["code"] = code
        return r

    # ------------------------------------------------------------------ facts
    def _q_action(self, Ree):
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation as _Rot

            from . import observe as OB

            Rb = np.asarray(OB.T_world_base(self.inner))[:3, :3].T @ np.asarray(Ree, dtype=float)
            return [round(float(c), 4) for c in _Rot.from_matrix(Rb).as_quat()]
        except Exception:  # noqa: BLE001
            return None

    def _furnace_state(self) -> dict:
        """The furnace's runtime now as the world has it (door, temperature keys only)."""
        try:
            from . import step_reset as SR

            wd = getattr(self.inner, "world", None) or (SR.GATE.captured or {}).get("world")
            obs = (wd.backend.evaluator_read(self.kit.instrument).get("observations") or {})
        except Exception:  # noqa: BLE001
            return {}
        out = {}
        for k, v in obs.items():
            if any(w in k for w in ("door", "temp", "chamber", "setpoint")):
                out[k] = v.get("value") if isinstance(v, dict) else v
        return out

    def facts(self, frames) -> list:
        """Facts and tool docs only (never a method).  ``frames(p, d=None)`` -> (world, action[, dir w, dir a])."""
        T, TX, inner = self.T, self.TX, self.inner
        if self.error:
            return [f"{self.cid}: the tongs are not available for this step ({self.error})."]
        from . import boat_rua as BR

        k, sp = self.kit, self.kit.spec
        L = [f"{self.cid} at {k.instrument}:{self.slot} is moved by the scene's own pick / place with the {k.label} (the slot is reached "
             f"through the furnace's opening, which the hand does not fit; the hand and the tongs pass {self.cid} at a hand-over point "
             f"beside the furnace). {self.cid}: radius {self.r_v * 1e3:.1f} mm, height {self.h_v * 1e3:.1f} mm ({self.typ})."]
        fit = k.fit(self.cid, self.r_v, self.h_v, self.typ)
        if fit:
            L.append(f"Fit: {fit}.")
        st = self.tongs_state()
        now = "in the hand now" if st["tongs_held"] else ("on their rack now" if st["tongs_docked"] else "off their rack, not in the hand")
        o_d, R_d = inner._tool_dock_now(self.tg)
        tcp_d, Ree_d, q_d = T.ee_pose(self.tool, o_d, R_d)
        gw, gb = frames(tcp_d)
        L.append(f"Tongs {self.tg} ({k.label}, {float(sp.get('length_m', 0.0)) * 1e3:.0f} mm long, {float(sp.get('mass_kg', 0.0)) * 1e3:.0f} g): "
                 f"lying on their rack at the {self.st}; {now}. Their rack pose's grip point (where the ${{w_tcp}} is when the hand holds them as "
                 f"they lie): world {gw}, action frame {gb}; the hand orientation that holds them as they lie: quat_xyzw world {_r(q_d)}, "
                 f"action frame {self._q_action(Ree_d)}.")
        off = BR.hand_offset(self.tool.work_local, self.tool.tcp_local, self.tool.grip_cols)
        L.append(f"Tongs geometry: held across both handles (grip width {float(self.tool.grip_width_m) * 1e3:.1f} mm); the jaws' working "
                 f"point (between the jaws / the bow's centre) is at ${{w_tcp}} + R_hand * {_r(off)} m; the tongs' axis (jaws -> hand) is the tool's "
                 f"x. Truth points '{self.tg}:grip' and '{self.tg}:work' give the grip and the jaws' working point now. They are one rigid "
                 "body: actuate closes / opens the jaws symbolically. They leave the rack when held and go back onto it when let go within "
                 f"{dock_capture()[0] * 1e3:.0f} mm and {dock_capture()[1]:.0f} deg (tongs axis) of their rack pose (the scene's dock capture).")
        L.append(f"actuate(tool '{self.tg}', 'draw') closes the jaws: the scene's own test, the jaws' working point within "
                 f"{TX.JAW_TOL_M * 1e3:.1f} mm of {self.cid}'s axis horizontally and within {TX.JAW_TOL_M * 1e3:.1f} mm of "
                 f"{self.zg * 1e3:.1f} mm over its base vertically, decides whether {self.cid} is then held in the jaws (it then rides with the "
                 f"hand); 'release' opens them (it is let go where it is). Tongs out of the hand with {self.cid} in the jaws: it is let go there.")
        o_v = tuple(float(c) for c in inner.pose(self.obj)[0])
        vw, vb = frames(o_v)
        aw, ab = frames((o_v[0], o_v[1], o_v[2] + self.zg))
        L.append(f"{self.cid}: base centre now world {vw}, action frame {vb}; its grip point for the jaws (axis, {self.zg * 1e3:.1f} mm "
                 f"over the base) world {aw}, action frame {ab}.")
        t = self.t_slot
        rw, rb = frames(tuple(t.rest_w))
        hd = TX.furnace_heading(t)
        _pw, _pa, dw, da = frames(tuple(t.rest_w), (hd[0], hd[1], 0.0))
        fs = self._furnace_state()
        L.append(f"Furnace {k.instrument}, slot {self.slot}: a vessel stands there with its base centre at world {rw}, action frame {rb}; "
                 f"the opening faces the robot, into the furnace is world {dw}, action frame {da} (horizontal)"
                 + (f"; the furnace now: {fs}" if fs else "") + ".")
        for pitch in (0.0, 10.0, 20.0):
            W = (t.rest_w[0], t.rest_w[1], t.rest_w[2] + self.zg)
            o, R = TX.pose_at(W, hd, pitch, k)
            tcp, Ree, q = T.ee_pose(self.tool, o, R)
            cw, cb = frames(tcp)
            L.append(f"With the jaws' working point at {self.cid}'s grip point in the slot and the tongs pointing into the furnace "
                     f"(pitched {pitch:.0f} deg tips down): ${{w_tcp}} world {cw}, action frame {cb}; hand quat_xyzw world {_r(q)}, action frame "
                     f"{self._q_action(Ree)}.")
        L.append(f"The scene's own way in / out of the opening runs along the tongs' axis over {k.insert_m:.2f} m"
                 + (f", {k.hop_m * 1e3:.0f} mm over the set-down height (the vessel passes over what stands in front of its place), then "
                    "straight down / up at the place" if k.hop_m > 0 else ", at the set-down height")
                 + f"; a set-down ends with the vessel's base {TX.SET_GAP_M * 1e3:.0f} mm over its support before the jaws open.")
        hw, hb = frames(tuple(self.tp.handover_w))
        hh = tuple(k.rest.get("handover_heading", hd))
        W = (self.tp.handover_w[0], self.tp.handover_w[1], self.tp.handover_w[2] + self.zg)
        o, R = TX.pose_at(W, hh, 0.0, k)
        tcp, Ree, q = T.ee_pose(self.tool, o, R)
        cw, cb = frames(tcp)
        on = k.rest.get("handover_on")
        L.append(f"Hand-over point (where the scene's own verb passes {self.cid} between the bare hand and the tongs"
                 + (f"; {on}" if on else "") + f"): a vessel's base centre there world {hw}, action frame {hb}. With the jaws' working point "
                 f"at {self.cid}'s grip point there, the tongs pointing along world {_r((hh[0], hh[1], 0.0), 3)} level: ${{w_tcp}} world {cw}, action "
                 f"frame {cb}; hand quat_xyzw world {_r(q)}, action frame {self._q_action(Ree)}. The scene's bare hand sets down / picks "
                 f"there from above with the hand at quat_xyzw world {_r(inner._bare_quat())}.")
        L.append(f"Set-down test (the scene's own, at the slot and at the hand-over point): the vessel's origin within "
                 f"{TX.PLACE_TOL[0] * 1e3:.0f} mm of the rest point horizontally, {TX.PLACE_TOL[1] * 1e3:.0f} mm in height, tilt within "
                 f"{TX.PLACE_TOL[2]:.0f} deg of its rest attitude.")
        if self.verb == "place":
            L.append(f"Read-out (place with the tongs): {self.cid} in {k.instrument}:{self.slot} by the set-down test, out of the jaws and out "
                     "of the hand; the tongs back on their rack and out of the hand.")
        else:
            L.append(f"Read-out (pick with the tongs): {self.cid} in the hand's own hold (not in the jaws) after 'done'; the tongs back on "
                     "their rack and out of the hand. The scene's own pick ends so: the tongs take it out of the furnace, set it down at "
                     "the hand-over point and go back onto their rack, the hand picks it there.")
        from rua.skills import _terms as _TM

        return _TM.worded(self.s, L)   # 12-19: the hand words in the session's body terms
