"""12-13 (amendment TW): weighing boats picked / placed WITH THE TWEEZERS as RUA verbs - model-driven motion, symbolic squeeze.

The scene's scripted pick / place of a Matterix ``tools.is_boat`` item (weighing / DMA quartz / combustion boats; small flat items
narrower than the tips' gap) is ``skills_tools._boat_verb``: pick = take the tweezers from their rack (the scene's own GraspAttach hold
of the tweezers + its dock rule), bring the open tips onto one wall of the boat, squeeze (from then on the boat is held: ``boat_hold``,
it follows the tips by ``_boat_hook`` on every env step and counts as held for every slot by ``_boat_slot_held``), lift - the verb ENDS
with the tweezers in the hand and the boat in their tips; place = the boat to its set-down, the tips open (``_boat_let_go``: its weight
back at once), the tips up out of the boat, the tweezers back into a rack hole at that station (``_tweezers_put_dock``: their own hole at
their own station, else a free visitor hole) - the verb ENDS with the tweezers in their rack and the hand empty.  Here, in RUA sessions
only:
  * the tweezers are held by the scene's own hold of the tool and leave / re-enter their rack by the scene's dock rule - the model's own
    gripper actions (nothing takes them for the model);
  * actuate(<tweezers>, 'draw') = squeeze the tips shut, actuate(<tweezers>, 'release') = let them open (symbolic: the tips are visual
    only in the asset, their squeeze is not simulated - tool_specs.TWEEZERS);
  * at a squeeze the scene's OWN criterion for "the boat is in the tips" decides (the exact test ``_boat_verb`` makes before it sets
    ``boat_hold``): a walled boat - the tips' centre within BOAT_CAPTURE_Y_M of the gripped wall's mid-plane across the tips, within
    the wall's half length - 2 mm along it, and 1 mm .. (slant length - capture_top_m) up the wall's slant (``_boat_wall_offset``);
    a pinched flat item - ``_pinch_offset`` against tools.PINCH (across within (gap - width) / 2, its centre within the tips' length
    +- 0.5 mm, at least PINCH_MIN_BAND_M of its side between the tips, the tips' lowest corner not under the support by 0.3 mm).  The
    walls tried are the boat's own grip walls (BOAT_SPECS grip_walls); the scripted verb tests the one its plan chose;
  * while the boat is in the tips and the tweezers leave the hand, the tips open (the scripted verb's own reaction, _boat_verb:
    'the tweezers left the gripper with the boat' -> _boat_let_go);
  * read-out: the class read-out (scene truth: where()), plus for a place the tweezers back in their rack and out of the hand.
Pure helpers (no Matterix import) are at module level for the unit tests.
"""
from __future__ import annotations

import math

ACTUATE_S = 0.5             # the squeeze / the opening: the arm held this long (physics seconds; as tool_rua.ACTUATE_S)
ALONG_MARGIN_M = 0.002      # skills_tools._boat_verb: abs(along) > walls[k % 2]["half_len"] - 0.002 fails
SLANT_MIN_M = 0.001         # skills_tools._boat_verb: not (0.001 <= slant <= L - capture_top_m) fails
PINCH_END_M = 0.0005        # skills_tools._boat_verb (row 1500): not (0.0005 <= s_c <= tip_len - 0.0005) fails
PINCH_CORNER_M = -0.0003    # skills_tools._boat_verb (row 1500): corner < -0.0003 fails
DROPPED_FAR_MM = 300.0      # as tool_rua: a tool off its dock by more than this and out of the hand was dropped
OPENING_DEG = 35.0         # tools.plan_boat: the tweezers come into an opening within 35 deg of its normal


def _mods():
    from matterix_tasks.chemlab_embodied import skills_tools as STL
    from matterix_tasks.chemlab_embodied import tools as T
    from matterix_tasks.chemlab_embodied.assets import tool_specs as TS

    return STL, T, TS


# ------------------------------------------------------------------------------------------------ pure (unit-tested)
def wall_check(d, along, slant, L, half_len, tol_y, capture_top=0.001) -> dict:
    """The scene's test of a walled boat in the tips (skills_tools._boat_verb, the `elif` before `boat_hold` is set):
    fail when abs(d) > tol_y or abs(along) > half_len - 0.002 or not (0.001 <= slant <= L - capture_top).  All in m."""
    fails = []
    if abs(float(d)) > float(tol_y):
        fails.append("across")
    if abs(float(along)) > float(half_len) - ALONG_MARGIN_M:
        fails.append("along")
    if not (SLANT_MIN_M <= float(slant) <= float(L) - float(capture_top)):
        fails.append("slant")
    return {"ok": not fails, "fails": fails, "across_mm": round(float(d) * 1e3, 2), "along_mm": round(float(along) * 1e3, 2),
            "slant_mm": round(float(slant) * 1e3, 2), "across_tol_mm": round(float(tol_y) * 1e3, 2),
            "along_tol_mm": round((float(half_len) - ALONG_MARGIN_M) * 1e3, 2),
            "slant_band_mm": [round(SLANT_MIN_M * 1e3, 2), round((float(L) - float(capture_top)) * 1e3, 2)]}


def pinch_check(ac, s_c, low_c, corner, w_ac, gap, tip_len, h, min_band) -> dict:
    """The scene's test of a pinched flat item between the open tips (skills_tools._boat_verb, row 1500): fail when
    abs(ac) > (gap - w_ac) / 2 or not (0.0005 <= s_c <= tip_len - 0.0005) or h - low_c < min_band or corner < -0.0003."""
    fails = []
    if abs(float(ac)) > (float(gap) - float(w_ac)) / 2:
        fails.append("across")
    if not (PINCH_END_M <= float(s_c) <= float(tip_len) - PINCH_END_M):
        fails.append("along")
    if float(h) - float(low_c) < float(min_band):
        fails.append("band")
    if float(corner) < PINCH_CORNER_M:
        fails.append("corner")
    return {"ok": not fails, "fails": fails, "across_mm": round(float(ac) * 1e3, 2), "room_a_side_mm": round((float(gap) - float(w_ac)) / 2 * 1e3, 2),
            "centre_from_tip_end_mm": round(float(s_c) * 1e3, 2), "band_mm": round((float(h) - float(low_c)) * 1e3, 2),
            "lowest_corner_over_support_mm": round(float(corner) * 1e3, 2)}


def pinch_parity(y_tips, R_item) -> int:
    """Which width of a pinched item lies across the tips: 0 = its own x extent (walls 0 / 2), 1 = its y extent (walls 1 / 3) - the
    item axis the tips' closing direction (y of the tweezers) is nearer to, in the horizontal plane.  Pure."""
    xi = (R_item[0][0], R_item[1][0])
    yi = (R_item[0][1], R_item[1][1])
    a = abs(y_tips[0] * xi[0] + y_tips[1] * xi[1])
    b = abs(y_tips[0] * yi[0] + y_tips[1] * yi[1])
    return 0 if a >= b else 1


def rel_pose(o_t, R_t, o_b, R_b) -> tuple:
    """The boat's pose in the tweezers' frame (as _boat_verb stores it in boat_hold): (R_t^T (o_b - o_t), R_t^T R_b).  Pure."""
    Rt = [[R_t[j][i] for j in range(3)] for i in range(3)]
    d = [o_b[i] - o_t[i] for i in range(3)]
    o = tuple(sum(Rt[i][k] * d[k] for k in range(3)) for i in range(3))
    R = [[sum(Rt[i][k] * R_b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return o, R


def hand_offset(work_local, tcp_local, grip_cols) -> tuple:
    """The working point relative to the TCP while held as gripped, in the hand (TCP) frame: G^T (work_local - tcp_local) with
    grip_cols[c] = the EE's axis c in the tool frame (as tool_rua.ToolUse._hand_offset).  Pure."""
    d = [float(work_local[i]) - float(tcp_local[i]) for i in range(3)]
    return tuple(sum(float(grip_cols[c][r]) * d[r] for r in range(3)) for c in range(3))


def boat_code(verb, *, base_code, base_success, used_tweezers, ever_held, tw_held, tw_docked, tw_off_dock_mm, in_tips_end):
    """(success, code) of a tweezers pick / place from the class read-out (check_pick / check_place: the scene's where()) and the
    tweezers' state.  pick: the class read-out decides; when the boat is not held the code says how far the tweezers got.  place: the
    class read-out AND the tweezers back in a rack hole, out of the hand (the scripted place ends so).  Pure."""
    if verb == "pick":
        if base_success:
            return True, base_code
        if not ever_held:
            return False, "TOOL_NOT_TAKEN"
        return False, ("NOT_IN_TIPS" if not in_tips_end else base_code)
    if not base_success:
        return False, base_code
    if not used_tweezers:
        return True, base_code
    if tw_docked and not tw_held:
        return True, base_code
    if tw_held:
        return False, "TOOL_NOT_RETURNED"
    return False, ("TOOL_DROPPED" if (tw_off_dock_mm is not None and float(tw_off_dock_mm) >= DROPPED_FAR_MM) else "TOOL_NOT_RETURNED")


# ------------------------------------------------------------------------------------------------ the episode (main thread)
class BoatTweezers:
    """One pick / place of a tweezers item inside a RUA session (main thread)."""

    def __init__(self, sess, verb, cid):
        STL, T, TS = _mods()
        self.s, self.inner, self.verb, self.cid, self.T, self.STL, self.TS = sess, sess.inner, verb, cid, T, STL, TS
        inner = self.inner
        self.error = None
        self.events = []
        self.ever_held = False
        self.dropped_with_tool = False
        self.obj = inner.scene.containers.get(cid)
        typ = (inner.scene.spec.containers.get(cid) or {}).get("type")
        self.type = typ
        if self.obj is None or self.obj not in inner.env.scene.keys():
            self.error = f"no body of {cid} in this scene"
            return
        self.spec = inner._boat_spec(self.obj)
        self.pinch = self.spec.get("pinch")
        self.tweezers = [n for n in getattr(inner, "tool_list", []) or [] if inner.scene.tool_objs.get(n, (None, None))[1] == "tweezers"
                         and n in inner.env.scene.keys()]
        if not self.tweezers:
            self.error = "no tweezers in this scene"
            return
        inner.boat_hold = getattr(inner, "boat_hold", None) or {}
        inner.boat_grips = getattr(inner, "boat_grips", None) or {}
        self.station = None
        self.loc = None
        try:
            self.loc = inner.where(self.obj)[0] if verb == "pick" else ((sess.step.get("plan") or {}).get("to"))
            t = inner.scene.target(dict(self.loc), cid) if isinstance(self.loc, dict) and not self.loc.get("robot") else None
            self.station = getattr(t, "station", None)
        except Exception:  # noqa: BLE001
            self.station = None
        hold = inner.boat_hold.get(self.obj)
        self.in_tips0 = hold is not None
        self.tw_held0 = next((n for n in self.tweezers if inner.held(n)), None)
        self.used = verb == "pick" or self.in_tips0
        self.put_dock = None
        if verb == "pick":
            st = self.station or getattr(inner, "station", None)
            try:
                self.scene_tw, self.scene_tw_station = inner._tweezers_for(st)      # the pair the scene's own pick would take
            except Exception:  # noqa: BLE001
                self.scene_tw, self.scene_tw_station = self.tweezers[0], None
        else:
            self.scene_tw = hold[0] if hold is not None else self.tw_held0
            self.scene_tw_station = None
            # the scripted place's own first act (skills_tools._boat_verb): the rack hole the tweezers go back to at the place's station
            # (their own at their own station, else a free visitor hole: tw_docks) - the dock rule then takes them back there
            if self.scene_tw is not None and self.station in getattr(inner.scene, "tool_places", {}):
                try:
                    self.put_dock = inner._tweezers_put_dock(self.scene_tw, self.station)
                except Exception as exc:  # noqa: BLE001
                    self.put_dock = None
                    self.events.append({"event": "put_dock", "error": f"{type(exc).__name__}: {exc}"[:200]})
        self.ever_held = self.tw_held0 is not None

    # ------------------------------------------------------------------ the scene's criterion
    def _walls(self):
        return [k for k in self.spec.get("grip_walls") or (0, 1, 2, 3)] if self.spec else []

    def in_tips_check(self, tw) -> dict:
        """The scene's own test (skills_tools._boat_verb) of this boat between the tips of ``tw`` as Isaac has them now, for every wall
        the boat lets the tips take -> {ok, wall, checks}."""
        inner, T = self.inner, self.T
        out = {"tweezers": tw, "checks": []}
        if self.pinch is not None:
            _, R_t = inner._tool_pose(tw)
            _, _, R_b = inner._boat_pose(self.obj)
            k2 = pinch_parity(T.col(R_t, 1), R_b)
            ks = [k for k in self._walls() if k % 2 == k2]
            ac, s_c, low_c, corner = inner._pinch_offset(tw, self.obj)
            if not ks:
                out.update(ok=False, why=f"the tips close across a side the scene does not pinch (walls {list(self._walls())})")
                return out
            pin = self.pinch
            r = pinch_check(ac, s_c, low_c, corner, float(pin["across_m"][k2]), float(pin["gap_m"]), float(self.TS.TWEEZERS["tip_len_m"]),
                            float(self.spec["h"]), float(T.PINCH_MIN_BAND_M))
            r["wall"] = ks[0]
            out["checks"].append(r)
            out.update(ok=r["ok"], wall=ks[0] if r["ok"] else None)
            return out
        for k in self._walls():
            d, along, slant, L = inner._boat_wall_offset(tw, self.obj, (k, 1))
            w = self.spec["walls"][k % 2]
            r = wall_check(d, along, slant, L, float(w["half_len"]), float(inner.BOAT_TOL_Y_M),
                           float(self.spec.get("capture_top_m", 0.001)))
            r["wall"] = k
            out["checks"].append(r)
            if r["ok"]:
                out.update(ok=True, wall=k)
                return out
        out.update(ok=False, wall=None)
        return out

    def _mirror(self, tw, k):
        """The grip key's mirror (+1 / -1) whose planned tweezers axis is nearest to the tweezers' axis now (boat frame)."""
        T, inner = self.T, self.inner
        _, R_t = inner._tool_pose(tw)
        _, yaw, _ = inner._boat_pose(self.obj)
        x_now = T.col(R_t, 0)
        best, bm = -9.0, 1
        for m in (1, -1):
            _o, Rg = T.boat_world((0.0, 0.0, 0.0), yaw, T.boat_grip(k, m, spec=self.spec))
            c = T.dot(T.col(Rg, 0), x_now)
            if c > best:
                best, bm = c, m
        return bm

    # ------------------------------------------------------------------ per physics sample (RuaSession._step)
    def sample(self):
        if self.error:
            return
        inner = self.inner
        try:
            if not self.ever_held:
                self.ever_held = any(inner.held(n) for n in self.tweezers)
            h = (inner.boat_hold or {}).get(self.obj)
            if h is not None and not inner.held(h[0]):
                # the tweezers left the hand with the boat in their tips: the tips open (skills_tools._boat_verb's own reaction)
                inner._boat_let_go(self.obj)
                self.dropped_with_tool = True
                self.events.append({"event": "tweezers left the hand", "effect": "the tips opened: the boat is no longer held"})
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ the primitive (RuaSession._actuate, main thread)
    def actuate(self, tool, action):
        inner = self.inner
        if tool not in self.tweezers:
            return {"status": "refused", "reason": "NOT_THE_TOOL", "message": f"{tool!r} is not a pair of tweezers of this scene"}
        held = bool(inner.held(tool))
        self.ever_held = self.ever_held or held
        if not held:
            self.events.append({"event": action, "tweezers": tool, "held": False, "effect": "nothing (the tweezers are not in the hand)"})
            return {"status": "done", "actuated": False, "boat_in_tips": self.obj in (inner.boat_hold or {}),
                    "message": "the tweezers are not in the hand: nothing actuated"}
        hold = (inner.boat_hold or {}).get(self.obj)
        ev = {"event": action, "tweezers": tool}
        if action == "draw":
            if hold is not None:
                ev["effect"] = "already holding the boat: nothing"
            else:
                try:
                    chk = self.in_tips_check(tool)
                except Exception as exc:  # noqa: BLE001
                    chk = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
                ev["check"] = chk
                ev["ok"] = bool(chk.get("ok"))
                if chk.get("ok"):
                    # the tips close: the boat is held from here on, where it is relative to the tweezers (skills_tools._boat_verb)
                    o_t, R_t = inner._tool_pose(tool)
                    o_b, _, R_b = inner._boat_pose(self.obj)
                    o_rel, R_rel = rel_pose(o_t, R_t, o_b, R_b)
                    inner.boat_hold[self.obj] = (tool, o_rel, R_rel)
                    inner._boat_slot_held(self.obj)
                    k = int(chk["wall"])
                    inner.boat_grips[self.obj] = (k, self._mirror(tool, k))
                    ev["effect"] = f"the tips closed on wall {k}: the boat is held"
                else:
                    ev["effect"] = "the tips closed on nothing (the boat is not between them)"
        else:
            if hold is not None and hold[0] == tool:
                inner._boat_let_go(self.obj)
                o_b, _, R_b = inner._boat_pose(self.obj)
                ev["effect"] = "the tips opened: the boat is let go"
                ev["boat_at"] = [round(float(c), 4) for c in o_b]
            else:
                ev["effect"] = "the tips opened (nothing in them)"
        self.events.append(ev)
        return {"status": "done", "actuated": True, "boat_in_tips": self.obj in (inner.boat_hold or {}),
                "tool_loaded": self.obj in (inner.boat_hold or {})}

    # ------------------------------------------------------------------ read-out
    def tw_state(self) -> dict:
        inner, T = self.inner, self.T
        tw = self.scene_tw if self.scene_tw in self.tweezers else None
        cands = [n for n in self.tweezers if inner.held(n)] or ([tw] if tw else []) or self.tweezers[:1]
        n = cands[0]
        held = bool(inner.held(n))
        docked = bool((getattr(inner, "docked", None) or {}).get(n)) and not held
        try:
            dp, _dq = inner._dock_pose(n)
            off = round(1e3 * math.dist(tuple(float(c) for c in inner._tool_pose(n)[0]), tuple(float(c) for c in dp)), 1)
        except Exception:  # noqa: BLE001
            off = None
        return {"tweezers": n, "tweezers_held": held, "tweezers_docked": docked, "tweezers_off_dock_mm": off,
                "any_tweezers_held": any(inner.held(x) for x in self.tweezers)}

    def readout(self, r: dict) -> dict:
        """The class read-out ``r`` (check_pick / check_place + collateral) with the tweezers' fields; success / code per boat_code;
        own_success / own_code follow (the whole-task commit judges the verb's own goal: a place's includes the tweezers' return)."""
        r = dict(r)
        if self.error:
            r["tweezers_error"] = self.error
            return r
        st = self.tw_state()
        in_tips = self.obj in (self.inner.boat_hold or {})
        r.update(st, boat_in_tips=in_tips, tweezers_used=self.used, tweezers_ever_held=self.ever_held,
                 tweezers_events=[{k: v for k, v in e.items() if k != "check"} for e in self.events[-12:]],
                 tweezers_checks=[e.get("check") for e in self.events[-12:] if e.get("check")],
                 dropped_with_tweezers=self.dropped_with_tool)
        base_ok = r.get("own_success") if "own_success" in r else r.get("success")
        base_code_ = r.get("own_code") if "own_code" in r else r.get("code")
        ok, code = boat_code(self.verb, base_code=base_code_, base_success=bool(base_ok), used_tweezers=self.used, ever_held=self.ever_held,
                             tw_held=st["any_tweezers_held"], tw_docked=st["tweezers_docked"], tw_off_dock_mm=st["tweezers_off_dock_mm"],
                             in_tips_end=in_tips)
        r["own_success"], r["own_code"] = ok, code
        if r.get("success") and not ok:
            r["success"], r["code"] = False, code
        elif not r.get("success") and code != base_code_ and r.get("code") == base_code_:
            r["code"] = code
        return r

    # ------------------------------------------------------------------ facts
    def facts(self, frames) -> list:
        """Facts and tool docs only (never a method): why the tweezers, where they stand, their grip and tips, the squeeze criterion
        with its tolerances, what the outcomes say, what the read-out compares.  ``frames(p, d=None)`` -> (world, action[, dir w, dir a])."""
        T, TS, inner = self.T, self.TS, self.inner
        if self.error:
            return [f"{self.cid}: the tweezers are not available in this scene ({self.error})."]
        L = []
        tw_spec = TS.TWEEZERS
        try:
            from matterix_tasks.chemlab_embodied import crosswalk as X

            e = X.chemlab_catalog().get(self.type) or {}
            size, mass = e.get("size_m"), e.get("total_mass_kg")
        except Exception:  # noqa: BLE001
            size, mass = None, None
        why = (f"{self.cid} ({self.type}) is moved by the scene's own pick / place with tweezers (Matterix tools.is_boat: "
               + ("a weighing / sample boat type, tools.BOAT_TYPES" if self.type in T.BOAT_TYPES else "a small flat item narrower than the tips' gap")
               + ").")
        if size and len(size) >= 3:
            f = T.pinch_facts(size, mass)
            why += (f" Its catalogue size {[round(float(c) * 1e3, 1) for c in size[:3]]} mm, mass {None if mass is None else round(float(mass) * 1e3, 2)} g. "
                    f"The hand's ${{w_pads}} reach down to {T.HAND_PAD_REACH_M * 1e3:.1f} mm over a flat support, so they would cover "
                    f"{f['hand_band_m'] * 1e3:.1f} mm of its side; the scene's records support a bare-hand pick off a flat support only with "
                    f"at least {T.HAND_MIN_BAND_M * 1e3:.0f} mm of the ${{w_pads}} on the item (tools.pinch_facts: hand_ok {f['hand_ok']}).")
        h_ = float(self.spec.get("h") or 0.0)
        if self.pinch is None:
            w0 = self.spec["walls"][0]
            (o0, o1), (i0, i1) = w0["outer"], w0["inner"]
            why += (f" Its walls are {abs(o0[0] - i0[0]) * 1e3:.1f} mm thick (wall slab of the scene's model), {h_ * 1e3:.1f} mm tall.")
        L.append(why)
        for n in self.tweezers:
            st_n = ((getattr(inner, "tw_docks", None) or {}).get(n) or (inner.scene.tool_objs[n][0],))[0]
            o_d, R_d = inner._tool_dock_now(n)
            tcp_d, Ree_d, q_d = T.ee_pose(T.TWEEZERS, o_d, R_d)
            gw, gb = frames(tcp_d)
            held = bool(inner.held(n))
            docked = bool((getattr(inner, "docked", None) or {}).get(n)) and not held
            mark = ""
            if n == self.scene_tw:
                mark = " (the pair the scene's own " + ("pick takes" if self.verb == "pick" else "place holds") + ")"
            L.append(f"Tweezers {n}{mark}: rack at the {st_n}, standing tips down in a rack hole; "
                     + ("in the hand now" if held else ("in the rack now" if docked else "out of the rack and out of the hand now"))
                     + f". Their rack pose's grip point (where the ${{w_tcp}} is when the hand holds them as they stand there): world {gw}, action "
                     f"frame {gb}; the hand orientation that holds them as they stand: quat_xyzw world {self._q(q_d)}, action frame "
                     f"{self._q_action(Ree_d)}.")
        L.append(f"In the scene graph (scene_graph(['<tweezers>'])) a pair of tweezers is '<tweezers>:grip' (the grip point) and "
                 "'<tweezers>:work' (the centre of the tips), measured now, also while they are in the hand.")
        off = hand_offset(T.TWEEZERS.work_local, T.TWEEZERS.tcp_local, T.TWEEZERS.grip_cols)
        L.append(f"The tweezers (A&D AX-TWEEZERS-25, {tw_spec['length_m'] * 1e3:.0f} mm, {tw_spec['mass_kg'] * 1e3:.0f} g): held in a pencil grip "
                 f"{tw_spec['grip_x_m'] * 1e3:.0f} mm from the tips' end, the ${{w_fingers}} {tw_spec['grip_width_m'] * 1e3:.1f} mm apart across both "
                 f"arms; the hand's z axis points along the tweezers toward the tips and its y axis is the tips' closing direction. Flat tips "
                 f"{tw_spec['tip_len_m'] * 1e3:.0f} mm long x {tw_spec['tip_h_m'] * 1e3:.0f} mm tall, {tw_spec['tip_open_gap_m'] * 1e3:.0f} mm apart "
                 f"when open (the tips have no collider: only the arms behind them collide). Held as gripped, the tips' centre is at ${{w_tcp}} + R_hand * "
                 f"{[round(c, 4) for c in off]} (m, the hand's own frame: x, y, z of the ${{w_tcp}} quaternion).")
        L.append(f"Hold rule of the tweezers: closing the ${{w_fingers}} with the ${{w_tcp}} at their grip point holds them (the scene's hold); they leave "
                 f"the rack when held, and go back into a rack hole when let go within {self.STL.DOCK_CAPTURE_M * 1e3:.0f} mm and "
                 f"{self.STL.DOCK_CAPTURE_DEG:.0f} deg (tweezers axis) of that hole's pose.")
        L.append(f"actuate('<tweezers>', 'draw') squeezes the tips shut, actuate('<tweezers>', 'release') lets them open; each takes "
                 f"{ACTUATE_S:.1f} s with the arm held still and only acts while the tweezers are in the hand. The outcome gives actuated (the "
                 "tweezers were in the hand) and boat_in_tips (the item is held in the tips now). A squeeze holds the item only when the test "
                 "below passes at that moment; while held it moves with the tips (as it was relative to them when they closed) and counts as "
                 "in the hand; opening the tips lets it go where it is, its weight back at once. If the tweezers leave the hand while it is in "
                 "the tips, the tips open.")
        o_b, yaw_b, R_b = inner._boat_pose(self.obj)
        bw, bb = frames(o_b)
        L.append(f"{self.cid}: body origin (on its support, under its floor's centre) now world {bw}, action frame {bb}; its long axis (x) "
                 f"at yaw {math.degrees(yaw_b):.1f} deg (world); tilt {math.degrees(math.acos(max(-1.0, min(1.0, R_b[2][2])))):.1f} deg; "
                 + ("in the tweezers' tips now." if self.obj in (inner.boat_hold or {}) else ("in the hand now." if inner.held(self.obj) else "not held.")))
        if self.pinch is None:
            tol = float(inner.BOAT_TOL_Y_M)
            L.append(f"Squeeze test (the scene's own, for a walled boat): the item is taken when, at the squeeze, the tips' centre lies within "
                     f"{tol * 1e3:.1f} mm of a grippable wall's mid-plane (measured along that wall's normal), within the wall's half length "
                     f"minus {ALONG_MARGIN_M * 1e3:.0f} mm of the wall's middle along it, and between {SLANT_MIN_M * 1e3:.0f} mm and (the wall's "
                     f"slant length minus {float(self.spec.get('capture_top_m', 0.001)) * 1e3:.0f} mm) up the wall from its foot. The tips' "
                     "orientation is not part of the test.")
            for k in self._walls():
                w = self.spec["walls"][k % 2]
                a, s_, Lw = T._wall_mid(self.spec, k)
                for m in (1, -1):
                    o_g, R_g = T.boat_world(o_b, yaw_b, T.boat_grip(k, m, spec=self.spec))
                    P = T.add(o_g, T.mat_vec(R_g, T.TWEEZERS.work_local))
                    _tcp, Ree_g, q_g = T.ee_pose(T.TWEEZERS, o_g, R_g)
                    pw, pb, xw, xb = frames(P, T.col(R_g, 0))
                    L.append(f"Wall {k} ({('+x', '+y', '-x', '-y')[k]} side of {self.cid}; half length {float(w['half_len']) * 1e3:.1f} mm, slant "
                             f"length {Lw * 1e3:.1f} mm, leaning {math.degrees(math.atan2(s_[0], s_[1])):.0f} deg from vertical): the scene's grip "
                             f"(k {k}, mirror {m:+d}) puts the tips' centre at world {pw}, action frame {pb}, the tweezers' axis (tips -> hand) "
                             f"world {xw}, action frame {xb}; the hand that holds the tweezers so: quat_xyzw world {self._q(q_g)}, action frame "
                             f"{self._q_action(Ree_g)}.")
        else:
            pin = self.pinch
            L.append(f"Squeeze test (the scene's own, for a flat item pinched across its width): its width across the tips "
                     f"({[round(float(c) * 1e3, 2) for c in pin['across_m']]} mm for its x / y side) must leave room in the "
                     f"{float(pin['gap_m']) * 1e3:.1f} mm open gap: the item's centre within (gap - width) / 2 of the tips' centre plane; its centre "
                     f"{PINCH_END_M * 1e3:.1f} .. {float(TS.TWEEZERS['tip_len_m']) * 1e3 - PINCH_END_M * 1e3:.1f} mm from the tips' end along them; at "
                     f"least {T.PINCH_MIN_BAND_M * 1e3:.1f} mm of its side between the tips' lower edge and its top; the tips' lowest corner not more "
                     f"than {abs(PINCH_CORNER_M) * 1e3:.1f} mm under its support. Pinchable sides: walls {list(self._walls())}.")
        if self.verb == "place":
            hold = (inner.boat_hold or {}).get(self.obj)
            if hold is not None:
                tw, o_rel, R_rel = hold
                o_t, R_t = inner._tool_pose(tw)
                P = T.add(o_t, T.mat_vec(R_t, T.TWEEZERS.work_local))
                d_w = T.sub(o_b, P)
                Rl = T.mat_mul(T.rot_z(yaw_b), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
                Rt_lvl = T.mat_mul(Rl, [[R_rel[j][i] for j in range(3)] for i in range(3)])
                _tcp, Ree_l, q_l = T.ee_pose(T.TWEEZERS, (0.0, 0.0, 0.0), Rt_lvl)
                L.append(f"{self.cid} is held in the tips of {tw}: its body origin is now at the tips' centre + world {[round(c, 4) for c in d_w]} m. "
                         f"With the hand at quat_xyzw world {self._q(q_l)}, action frame {self._q_action(Ree_l)} the boat in the tips is level at "
                         "its present yaw (its pose relative to the tips is fixed while held).")
                op = self._opening()
                if op is not None:
                    # 12-13 B (follow-up A): a set-down point inside an enclosure is reached through its open side door (the scene's own
                    # target heading, tools._target_heading over the doors open now); the hand that keeps the boat level and turns the
                    # tweezers' axis (tips -> hand) straight out of that door
                    d_out, iid = op
                    ax = T.mat_vec(Rt_lvl, T.TWEEZERS.axis_local)
                    psi = math.atan2(d_out[1], d_out[0]) - math.atan2(ax[1], ax[0])
                    Rt_o = T.mat_mul(T.rot_z(psi), Rt_lvl)
                    _tcp_o, Ree_o, q_o = T.ee_pose(T.TWEEZERS, (0.0, 0.0, 0.0), Rt_o)
                    _pw, _pa, dw, da = frames(o_b, d_out)
                    L.append(f"Opening: the set-down point at {self._tgt_text()} lies inside the {iid}'s enclosure; its top is closed and the open "
                             f"side door faces outward along world {dw}, action frame {da} (horizontal). With the hand at quat_xyzw world "
                             f"{self._q(q_o)}, action frame {self._q_action(Ree_o)} the boat in the tips is level and the tweezers' axis "
                             f"(tips -> hand) points straight out of that door. The scene's own place comes in level along the tweezers' "
                             f"axis within {OPENING_DEG:.0f} deg of that direction.")
            if self.put_dock is not None:
                o_p, R_p = self.put_dock
                tcp_p, Ree_p, q_p = T.ee_pose(T.TWEEZERS, o_p, R_p)
                gw, gb = frames(tcp_p)
                L.append(f"The rack hole the tweezers go back to at the {self.station} (the scene's rule: their own hole at their own station, "
                         f"else a free visitor hole in that station's rack): grip point when standing in it world {gw}, action frame {gb}; "
                         f"hand quat_xyzw world {self._q(q_p)}, action frame {self._q_action(Ree_p)}.")
            L.append("Read-out (place with the tweezers): the item out of the hand and out of the tips, at the target by the location rule "
                     "above; the tweezers back in a rack hole and out of the hand.")
        else:
            L.append("Read-out (pick with the tweezers): the item held (in the tweezers' tips, the tweezers in the hand, or by the hand's own "
                     "hold) after 'done'. The scene's own pick ends with the tweezers in the hand and the item in their tips; its place puts "
                     "the tweezers back in a rack hole.")
        from rua.skills import _terms as _TM

        return _TM.worded(self.s, L)   # 12-19: the hand words in the session's body terms

    def _tgt_text(self):
        lo = self.loc or {}
        return f"{lo.get('instrument')}:{lo.get('slot')}" if lo.get("instrument") else f"{lo.get('place')}:{lo.get('position')}"

    def _opening(self):
        """(outward horizontal direction of the open side door the set-down point is reached through, instrument id) by the scene's own
        rule (tools.holder_of + tools._target_heading with the doors open now), or None (a top approach / not known)."""
        try:
            T, inner = self.T, self.inner
            loc = dict(self.loc or {})
            if not loc.get("instrument"):
                return None
            h, t = T.holder_of(inner.scene, self.cid, loc)
            if h is None or t is None:
                return None
            sp = inner.scene.lays[t.station].spots.get(t.spot)
            base = sp.base_pose()[0] if sp is not None else None
            wd = getattr(inner, "world", None)
            if wd is None:
                from . import step_reset as SR

                wd = (SR.GATE.captured or {}).get("world")
            _head, entry = T._target_heading(t, base, tuple(t.rest_w), wd, h)
            if entry is None or isinstance(entry, str):
                return None
            return (-float(entry[0]), -float(entry[1]), 0.0), loc["instrument"]
        except Exception:  # noqa: BLE001 - no opening fact
            return None

    def _q(self, q):
        return [round(float(c), 4) for c in q]

    def _q_action(self, Ree):
        """The hand quaternion (x, y, z, w) of an EE rotation given in the world, in the action (base) frame."""
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation as _Rot

            from . import observe as OB

            Twb = OB.T_world_base(self.inner)
            Rb = np.asarray(Twb)[:3, :3].T @ np.asarray(Ree, dtype=float)
            return [round(float(c), 4) for c in _Rot.from_matrix(Rb).as_quat()]
        except Exception:  # noqa: BLE001
            return None
