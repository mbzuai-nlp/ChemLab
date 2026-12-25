"""12-10 (amendment PL, round 1210_2158): connect / disconnect as RUA verbs - the scene's plug-in tube ends (Matterix
plugin_acts_stub: 1/8 in. tube end + Swagelok nut, lying on a pad at the station) moved by the model's own primitives.

The scene's scripted verb holds a stub with a pinch FixedJoint (hand - stub) after a measured grip, and seats it with a FixedJoint
(port body - stub, 'the nut's thread') when the measured nut face is within SEAT_TOL of the port frame.  Here the SAME rules decide, but
the conditions come from the model's own actions:
  * hold   - when the fingers are commanded closed and have closed, a stub counts as held iff the scene's own pinch test passes (both
             fingertips on the stub, the opening within max(1.5 mm, 10 %) of the 3.175 mm tube: plugin_acts_stub.grip_check / _pinch);
             then the scene's hand - stub joint (_grip_on).  A seated stub gripped this way comes off its thread (its thread joint off,
             as the scripted disconnect does when its pinch holds).
  * seat   - when the fingers are commanded open while a stub is held: if its nut face is within SEAT_TOL of a port point (the port's
             own pose in the scene) and its axis within the angle of the port's outward direction, the thread joint goes on
             (_joint_on, the scripted seat's joint); else the stub is let go where it is (physics).  A stub held off a port by less than
             UNSEAT_M is held by the thread again (the scripted unseat's rule).
No macro moves anything: approach, grip, carry, alignment, insertion and pull are the model's primitives.
Read-outs (checks.check_plug): connect OK / WRONG_PORT / NOT_SEATED / STILL_HELD / STUB_LOOSE; disconnect OK / STILL_SEATED /
STILL_HELD / NOT_HOME; NOT_HOSTED when no end of the call has a port body in the scene (nothing physical to do).
"""
from __future__ import annotations

import math

HOME_TOL_M = 0.020          # plugin_acts_stub._free_stub: a stub further than this from its rest is not a free tube end


def _PAS():
    from matterix_tasks.chemlab_embodied import plugin_acts_stub as PAS

    return PAS


def physical_ends(inner, verb, args, plan=None) -> list:
    """The ends of a connect (args[:2]) / disconnect (the world's reply's ends, else args[:1]) that have a port body in the scene - the
    scripted verb's own selection (plugin_acts_stub.connect / disconnect)."""
    PAS = _PAS()
    args = [str(a) for a in (args or [])]
    if verb == "disconnect":
        ends = PAS._ends_of_reply((plan or {}).get("reply")) or tuple(args[:1])
        st_ = PAS._state(inner)
        return [p for p in ends if any(s.get("seated") == p for s in st_.values())]
    built = dict(getattr(inner.scene, "instruments", {}) or {})
    try:
        from matterix_tasks.chemlab_embodied import stations_more as SM

        inner.env.scene[SM.HOOD_IID]
        built.setdefault(SM.HOOD_IID, None)
    except Exception:  # noqa: BLE001
        pass
    try:
        from matterix_tasks.chemlab_embodied import plugin_acts_head as PH

        PH.ensure_start_joints(inner)
    except Exception:  # noqa: BLE001
        pass
    return [a for a in args[:2] if (a in PAS.PORTS and PAS.PORTS[a][0] in built) or (a not in PAS.PORTS and PAS._dynamic(inner, a) is not None)]


def all_ports(inner) -> list:
    """Every port with a body in this scene (for WRONG_PORT): the PORTS table's hosted entries."""
    PAS = _PAS()
    built = set((getattr(inner.scene, "instruments", {}) or {}).keys())
    return [p for p, v in PAS.PORTS.items() if v[0] in built]


class PlugIn:
    """The connect / disconnect state of one RUA episode (main thread)."""

    def __init__(self, sess, verb, args, plan):
        self.s, self.inner, self.verb = sess, sess.inner, verb
        PAS = _PAS()
        self.PAS = PAS
        self.args = [str(a) for a in (args or [])]
        self.ends = physical_ends(self.inner, verb, self.args, plan)
        self.unmeasured = [a for a in self.args[:2 if verb == "connect" else 1] if a not in self.ends]
        self.ports = list(dict.fromkeys(self.ends + all_ports(self.inner)))
        self.homes = dict(getattr(self.inner.scene, "stub_homes", {}) or {})
        st_ = PAS._state(self.inner)
        self.seated0 = {n: (st_.get(n) or {}).get("seated") for n in self.homes}
        self.events = []
        if self.ends:
            PAS.begin(self.inner)            # the scene's own bookkeeping while one of its items is gripped (base carry, hold law)
            self.begun = True
        else:
            self.begun = False

    # ------------------------------------------------------------------ geometry
    def port(self, p):
        P, n = self.PAS.port_pose(self.inner, p)
        return [float(c) for c in P], [float(c) for c in n]

    def stub_pose(self, n):
        p, q = self.PAS._root_pose(self.inner, n)
        z = self.PAS._mv(self.PAS._qmat(q), (0.0, 0.0, 1.0))
        return [float(c) for c in p], [float(c) for c in z]

    def gripped(self):
        return [n for n in self.homes if self.PAS.gripped(self.inner, n)]

    # ------------------------------------------------------------------ the hooks (RuaSession.act)
    def on_close(self):
        """The fingers were commanded closed and the command ran: the scene's pinch test on every stub."""
        PAS = self.PAS
        for n in self.homes:
            if PAS.gripped(self.inner, n):
                continue
            c = PAS.grip_check(self.inner, n)
            w0 = PAS.SPEC.STUB["tube_od_m"]
            ok = len(c["tips_on"]) == 2 and abs(c["width_mm"] * 1e-3 - w0) <= max(PAS.GRIP_W_TOL_M, 0.1 * w0)
            if not ok:
                if c["tips_on"]:
                    self.events.append({"event": "touch_no_hold", "stub": n, "width_mm": c["width_mm"], "tips_on": len(c["tips_on"])})
                continue
            PAS._grip_on(self.inner, n)
            ev = {"event": "held", "stub": n, "width_mm": c["width_mm"]}
            st_ = PAS._state(self.inner).get(n) or {}
            if st_.get("seated") and st_.get("joint"):
                PAS._joint_off(st_["joint"])          # gripped on its port: off the thread (the scripted unseat's grip)
                ev["thread_off"] = st_["seated"]
                st_["joint"] = None
                st_["unthreaded_from"] = st_["seated"]
            self.events.append(ev)

    def on_open(self):
        """The fingers are about to open while the hand holds a stub: seat it if the scene's seat test passes, else let it go."""
        PAS = self.PAS
        for n in self.gripped():
            st_ = PAS._state(self.inner).setdefault(n, {"seated": None, "joint": None})
            best = None
            for p in self.ports:
                try:
                    err = PAS.seat_error(self.inner, n, p)
                except Exception:  # noqa: BLE001
                    continue
                if PAS.seated_ok(err):
                    best = (p, err)
                    break
            ev = {"event": "open", "stub": n}
            if best is None and st_.get("unthreaded_from"):
                p0 = st_["unthreaded_from"]
                err = PAS.seat_error(self.inner, n, p0)
                if abs(err["along_m"]) < PAS.UNSEAT_M and err["across_m"] <= 0.005:
                    best = (p0, err)          # not drawn off: the thread holds it again where it stands (scripted unseat)
                    ev["rethreaded"] = True
            if best is not None:
                p, err = best
                iid = PAS.PORTS[p][0] if p in PAS.PORTS else next(iter(getattr(self.inner.scene, "instruments", {}) or {}), None)
                path = PAS._joint_on(self.inner, n, iid, p)
                st_.update(seated=p, joint=path, hand=None)
                st_.pop("unthreaded_from", None)
                ev.update(seated=p, err=err)
            else:
                if st_.get("unthreaded_from"):
                    st_.update(seated=None, joint=None, hand=None)
                    ev["off"] = st_.pop("unthreaded_from")
                ev["let_go"] = True
            PAS._grip_off(self.inner, n)
            self.events.append(ev)

    def finish(self):
        """Episode end (after the read-out): a stub still gripped is let go of where it is (its hand joint off - no motion), the scene's
        act overrides undone (plugin_acts_stub.end without its scripted gripper opening and posture return)."""
        if not self.begun:
            return
        ex = self.inner
        for n in self.gripped():
            self.PAS._grip_off(ex, n)
        g0 = ex.__dict__.pop("_vb1_hold_g0", None)
        if g0 is not None:
            for k in ("_hold_g", "_carried", "held", "_vb1_carried0", "_vb1_held0"):
                ex.__dict__.pop(k, None)
        ex.__dict__.pop("_vb1_session", None)
        self.begun = False

    # ------------------------------------------------------------------ read-out
    def readout(self) -> dict:
        PAS = self.PAS
        st_ = PAS._state(self.inner)
        held = self.gripped()
        stubs = {}
        for n, h in self.homes.items():
            p, z = self.stub_pose(n)
            stubs[n] = {"seated": (st_.get(n) or {}).get("seated"), "held": n in held, "home_off_mm": round(1e3 * math.dist(p, h["home"]), 1),
                        "nut_face": [round(c, 4) for c in p]}
        base = {"verb": self.verb, "ends": self.ends, "unmeasured_ends": self.unmeasured, "stubs": stubs, "events": self.events[-12:],
                "transfer": None}
        if not self.ends:
            return dict(base, success=True, code="NOT_HOSTED", progress=1.0,
                        message="no end of this call has a port body in the scene (no physical end; the tubing is not modelled)")
        if self.verb == "connect":
            on = {p: [n for n, s in stubs.items() if s["seated"] == p] for p in self.ends}
            new_wrong = [(n, s["seated"]) for n, s in stubs.items() if s["seated"] and s["seated"] not in self.ends
                         and self.seated0.get(n) != s["seated"]]
            loose = [n for n, s in stubs.items() if not s["seated"] and not s["held"] and s["home_off_mm"] > 1e3 * HOME_TOL_M
                     and not self.seated0.get(n)]
            errs = {}
            for p in self.ends:
                for n in on[p]:
                    errs[p] = PAS.seat_error(self.inner, n, p)
            if new_wrong:
                code = "WRONG_PORT"
            elif all(on[p] for p in self.ends) and not held:
                code = "OK"
            elif held:
                code = "STILL_HELD"
            elif loose:
                code = "STUB_LOOSE"
            else:
                code = "NOT_SEATED"
            k = sum(1 for p in self.ends if on[p])
            return dict(base, success=code == "OK", code=code, progress=1.0 if code == "OK" else round(k / len(self.ends) * 0.9, 3),
                        seated=on, seat_error=errs, wrong_port=new_wrong, loose=loose)
        # disconnect
        rows = {}
        for p in self.ends:
            for n, s in stubs.items():
                if self.seated0.get(n) == p:
                    e = PAS.seat_error(self.inner, n, p)
                    rows[n] = {"port": p, "seated_now": s["seated"], "out_mm": round(e["along_m"] * 1e3, 1), "held": s["held"],
                               "home_off_mm": s["home_off_mm"]}
        still = [n for n, r in rows.items() if r["seated_now"]]
        hold = [n for n, r in rows.items() if r["held"]]
        away = [n for n, r in rows.items() if not r["seated_now"] and not r["held"] and r["home_off_mm"] > 1e3 * HOME_TOL_M]
        code = "STILL_SEATED" if still else ("STILL_HELD" if hold else ("NOT_HOME" if away else "OK"))
        done = sum(1 for r in rows.values() if not r["seated_now"])
        return dict(base, success=code == "OK", code=code, progress=1.0 if code == "OK" else round(0.9 * done / max(1, len(rows)), 3),
                    unseated=rows)

    # ------------------------------------------------------------------ facts
    def facts(self, frames) -> list:
        """Facts of the step (frames: step_facts._frames)."""
        PAS = self.PAS
        S = PAS.SPEC.STUB
        T = PAS.SPEC.SEAT_TOL
        L = []
        if not self.ends:
            return [f"No end of this {self.verb} has a port body in this scene (no physical end; the tubing between ends is not modelled): "
                    "there is nothing to move; call done()."]
        for p in self.ends:
            P, n = self.port(p)
            pw, pb, nw, nb = frames(P, n)
            L.append(f"Port {p}: port point (where a seated nut's front face sits) world {pw}, action frame {pb}; its outward direction "
                     f"(out of the fitting) world {nw}, action frame {nb}.")
        if self.unmeasured:
            L.append("No port body in this scene for " + ", ".join(self.unmeasured) + " (that end is not measured).")
        st_ = PAS._state(self.inner)
        for nm, h in sorted(self.homes.items()):
            p, z = self.stub_pose(nm)
            pw, pb, zw, zb = frames(p, z)
            s = (st_.get(nm) or {}).get("seated")
            off = math.dist(p, h["home"])
            where = f"seated on {s}" if s else ("at its rest place on its pad at the " + str(h.get("station")) if off <= HOME_TOL_M
                                                else f"{off * 1e3:.0f} mm from its rest place")
            hw, hb = frames(h["home"])
            L.append(f"Tube end {nm} ({where}): body origin = the centre of its nut's front face, now world {pw}, action frame {pb}; its axis "
                     f"(nut face -> free tube end) world {zw}, action frame {zb}. Its rest place on its pad: nut face at world {hw}, action "
                     f"frame {hb}.")
        L.append("In the scene graph (scene_graph(['stub'])), each tube end is two points: '<name>' = its nut's front face centre and "
                 "'<name>:tube_end' = its free tube end; each port with a body is 'port:<port>' (the port point) and 'port:<port>:out' "
                 "(30 mm out along its outward direction). These are measured now (also while the hand carries a tube end).")
        L.append(f"A tube end: {S['tube_od_m'] * 1e3:.3f} mm OD stainless tube, {S['tube_len_m'] * 1e3:.0f} mm long, with its nut "
                 f"({S['nut_hex_af_m'] * 1e3:.2f} mm across flats, {S['nut_len_m'] * 1e3:.1f} mm long) at the origin end; mass "
                 f"{S['mass_kg'] * 1e3:.1f} g. The tube's free end is {S['tube_len_m'] * 1e3:.0f} mm from the nut face along the axis.")
        L.append(f"Hold rule (the scene's pinch): when the ${{w_fingers}} close (gripper command < 0) and both ${{w_fingertips}} touch a tube end with the "
                 f"closed opening within {max(PAS.GRIP_W_TOL_M, 0.1 * S['tube_od_m']) * 1e3:.1f} mm of the tube's {S['tube_od_m'] * 1e3:.2f} mm, "
                 "it is fixed in the hand until the ${w_fingers} open; closing on the nut, or with one ${w_fingertip}, does not hold it.")
        L.append(f"Seat rule: when the ${{w_fingers}} open while holding a tube end, it is seated on a port if its nut face lies within "
                 f"{T['axial_m'] * 1e3:.1f} mm of the port point along the port's axis and {T['lateral_m'] * 1e3:.1f} mm across it, and its axis is "
                 f"within {T['angle_deg']:.0f} deg of the port's outward direction (the tube pointing out of the port); the nut's thread then "
                 "holds it there. Otherwise it is let go where it is (it falls). The port's fitting is a solid body: the nut cannot pass through it.")
        if self.verb == "disconnect":
            L.append(f"A seated tube end held by the hand (hold rule above) is off its thread; it is off the port once its nut face is at least "
                     f"{PAS.UNSEAT_M * 1e3:.0f} mm out along the port's axis. Opened closer than that, the thread holds it again.")
            L.append(f"Read-out: every tube end seated on {', '.join(self.ends)} at the start is off it, out of the hand, and back at its rest "
                     f"place on its pad (within {HOME_TOL_M * 1e3:.0f} mm of where it lay at the start of the task).")
        else:
            L.append(f"Read-out: a tube end seated on each of {', '.join(self.ends)} (no tube end newly seated on another port), nothing in "
                     "the hand; a tube end left lying away from its rest place (not seated, not held) fails the step.")
        from rua.skills import _terms as _TM

        return _TM.worded(self.s, L)   # 12-19: the hand words in the session's body terms
