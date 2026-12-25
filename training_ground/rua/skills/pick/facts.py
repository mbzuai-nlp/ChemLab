"""A pick step's facts: where the item is, its catalogue size, the instrument slot or furniture it stands in, what stands around it,
the scene's hold rule with its live numbers, tool (tweezers / tongs) facts when the scene uses a tool, and the read-out.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  12-19: the words for the body
come from the session's body (rua/skills/_terms.py); the Franka's are the words used before.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

import math

import numpy as np

from rua.isaac import checks as CH
from rua.isaac import clearance as CL
from rua.isaac import observe as OB
from rua.isaac.step_facts import _boat_lines, _enclosure, _frames, _place_parts, _tongs_lines, size_fact
from rua.skills import _spill as SP
from rua.skills import _terms as TM


def _ga(inner, n):
    try:
        return inner.P(f"{n}/GraspAttach")
    except Exception:  # noqa: BLE001
        return None


def hold_is_cmd(ga) -> bool:
    """12-13 (wave 2): the command-keyed hold decision (grasp_cmd._hold_update_cmd) decides the holds of this GraspAttach, also when a
    later patch wrapped it in a plain function that calls it (grip_force keeps the wrapped callable in its defaults): the wave-2 pick
    facts stated the stock rule (a close anywhere in the capture zone holds) in scenes that ran the command-keyed one (both pads on
    the object), because only the outermost callable's name was read."""
    seen, todo = set(), [getattr(ga, "_hold_update", None)]
    while todo:
        f = todo.pop()
        if f is None or id(f) in seen:
            continue
        seen.add(id(f))
        g = getattr(f, "__func__", f)
        if getattr(g, "__name__", "") == "_hold_update_cmd":
            return True
        nxt = list(getattr(g, "__defaults__", None) or ())
        for c in getattr(g, "__closure__", None) or ():
            try:
                nxt.append(c.cell_contents)
            except ValueError:
                pass
        todo += [v for v in nxt if callable(v) and (hasattr(v, "__code__") or hasattr(v, "__func__"))]
    return False


def _hold_facts(sess, n, cid) -> list:
    """12-12 (EF-3a): the scene's hold of a container as it is installed in THIS scene: Matterix GraspAttach, or the command-keyed
    variant of chemlab_embodied.grasp_cmd when patch() replaced its hold decision on this instance; numbers from its live cfg and
    the module's constants; the item's grasp point now.
    12-19 (body terms): a body whose hold is its hands' contact (hold_model 'contact': host2 bridges executor.held to the body's
    holding rule; the scene's GraspAttach is keyed to the parked Franka) is told that rule instead of the GraspAttach's."""
    inner = sess.inner
    T = TM.terms_of(sess)
    if T["hold_model"] != "attach":
        L = [T["contact_hold"].format(cid=cid)]
        try:
            other = inner.holding()
            if other and other != n:
                L.append(f"{T['hand_holds_now']} {inner.scene.cid_of.get(other, other)} now.")
        except Exception:  # noqa: BLE001
            pass
        return L
    ga = _ga(inner, n)
    if ga is None:
        return [f"{cid} has no grasp hold model in this scene: only the fingers' friction holds it."]
    cfg = ga.cfg
    p, q = inner.pose(n)
    R = OB.qmat([float(c) for c in q])
    gpos = [float(c) for c in cfg.grasp_pos]
    gw, gb = _frames(sess, np.asarray([float(c) for c in p]) + R @ np.asarray(gpos))
    cap = float(cfg.capture_m)
    gcl = float(cfg.gripper_closed_m)
    zones = [f"the TCP within {cap * 1e3:.0f} mm of {cid}'s grasp point (in its own frame {[round(c * 1e3, 1) for c in gpos]} mm from "
             f"its body origin; now world {gw}, action frame {gb})"]
    if getattr(cfg, "axis_capture_height_m", None) is not None:
        zones.append(f"the TCP within {cap * 1e3:.0f} mm of {cid}'s own axis anywhere from its body origin up to "
                     f"{float(cfg.axis_capture_height_m) * 1e3:.0f} mm above it (along its axis)")
    if getattr(cfg, "rim_capture", False):
        zones.append(f"the TCP within {cap * 1e3:.0f} mm of its rim circle ({math.hypot(gpos[0], gpos[1]) * 1e3:.0f} mm from its axis) "
                     "at the grasp point's height")
    sq = bool(getattr(getattr(getattr(inner.env, "cfg", None), "sim", None), "enable_scene_query_support", False))
    L = []
    if hold_is_cmd(ga):
        from matterix_tasks.chemlab_embodied import grasp_cmd as GC

        shut = float(getattr(ga, "_shut_m", GC.SHUT_M))
        rel = float(cfg.release_open_m) if cfg.release_open_m is not None else GC.RELEASE_M
        contact = (sq and GC.HOLD_START_CONTACT)
        L.append(f"The scene's hold of {cid} (its GraspAttach, keyed to the gripper command): a hold starts in a physics step in which "
                 f"the fingers are commanded to close (target opening under {GC.CLOSE_CMD_M * 1e3:.0f} mm, or at least "
                 f"{GC.SQUEEZE_M * 1e3:.0f} mm narrower than the present opening), the opening is under {gcl * 1e3:.0f} mm, "
                 + " or ".join(zones) + ", and either the opening has just dropped below " f"{gcl * 1e3:.0f} mm in that step, or the "
                 f"closing fingers touch it, stopped (opening change under {GC.STOPPED_M * 1e3:.1f} mm per physics step, more than "
                 f"{shut * 1e3:.0f} mm open, more than 2 mm wider than the commanded opening unless commanded shut) or still closing"
                 + (f"; in every case only while BOTH finger pads are in contact with {cid}'s own collider (within "
                    f"{GC.HOLD_START_TOL_M * 1e3:.1f} mm beyond the contact offsets; its cap counts as part of it)" if contact else "")
                 + ".")
        if (GC.CAP_LIFT or GC.BODY_HOLD) and sq:
            try:
                sc = GC._screw_cap_of(ga)
                rad = float(getattr(sc.cfg, "capture_radial_m", 0.012)) if sc is not None else 0.012
            except Exception:  # noqa: BLE001
                rad = 0.012
            what = " or ".join(w for w, on in (("its screwed-on cap", GC.CAP_LIFT), ("its own body", GC.BODY_HOLD)) if on)
            L.append(f"Outside those zones a hold also starts when the closing fingers have stopped with both pads in contact with {what} "
                     f"and the TCP within {rad * 1e3:.0f} mm of {cid}'s axis.")
        L.append(f"No hold of {cid} starts while the hand holds another object. A hold ends when the opening is {gcl * 1e3:.0f} mm or "
                 f"more, when the hand is commanded open (the finger target rose) and the fingers have opened {rel * 1e3:.1f} mm past the "
                 f"narrowest opening of the hold, or when they close to under {shut * 1e3:.0f} mm (nothing between the pads).")
    else:
        L.append(f"The scene's hold of {cid} (Matterix GraspAttach): a hold starts in the physics step in which the finger opening drops "
                 f"from {gcl * 1e3:.0f} mm or more to under {gcl * 1e3:.0f} mm with " + " or ".join(zones) + "; it lasts while the "
                 f"opening stays under {gcl * 1e3:.0f} mm" + ("" if cfg.release_open_m is None else
                                                             f" and ends once the hand is commanded open and the fingers have opened "
                                                             f"{float(cfg.release_open_m) * 1e3:.1f} mm past their narrowest opening") + ".")
    L.append(f"While held, {cid} moves with the hand (the scene drives it to its pose relative to the hand at the start of the hold); "
             "the fingers still stop on its surface. The fingers open to 80 mm at most.")
    if getattr(ga, "_suspend_start", False):
        L.append(f"Right now no hold of {cid} can start: the scene's cap-work flag is set on it (set while a hand works on its cap).")
    try:
        other = inner.holding()
        if other and other != n:
            L.append(f"{T['hand_holds_now']} {inner.scene.cid_of.get(other, other)} now.")
    except Exception:  # noqa: BLE001
        pass
    return L


def _item_now(sess, n, cid) -> str:
    inner = sess.inner
    p, q = inner.pose(n)
    pw, pb = _frames(sess, [float(x) for x in p])
    held = bool(inner.held(n))
    try:
        _loc, text, _ = inner.where(n)
    except Exception:  # noqa: BLE001
        text = "unknown"
    return (f"{cid}: body origin now world {pw}, action frame {pb}; tilt {inner.tilt_deg(q):.1f} deg from upright; "
            + ("in the hand." if held else f"it is at {text}."))


def _pick(sess, cid) -> list:
    inner = sess.inner
    n = CH.scene_name(inner, cid)
    lines = [_item_now(sess, n, cid)]
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        sp = X.asset_spec(inner.scene.assets[n])
        lines.append(f"{cid} (catalogue): {size_fact(sp)}, {1e3 * float(sp.get('height_m') or 0.0):.1f} "
                     f"mm tall; its body origin is {1e3 * float(sp.get('base_offset_m') or 0.0):.0f} mm above its base along its axis.")
    except Exception:  # noqa: BLE001
        pass
    try:                                     # 12-13 (S5): a container standing in a slot inside an instrument
        loc = inner.where(n)[0]
        if isinstance(loc, dict) and loc.get("instrument"):
            lines += _enclosure(sess, loc["instrument"], loc.get("slot"), cid)
        elif isinstance(loc, dict) and loc.get("place"):
            lines += _place_parts(sess, loc["place"])
    except Exception:  # noqa: BLE001
        pass
    lines += CL.safe(CL.item_lines, sess, n, cid)                        # 12-13 (wave 2): what stands over / beside it
    lines += _hold_facts(sess, n, cid)
    T = TM.terms_of(sess)
    lines.append(f"Read-out: after 'done' and a 0.5 s hold with {T['still_hold']}, {cid} {T['pick_readout_held']}.")
    return lines


def step_facts(sess, ctx, args):
    # 12-12 (EF-3a)
    if not ctx.get("container"):
        return None
    lines = _pick(sess, ctx["container"])
    h = CL.safe(lambda: [SP.line(sess, ctx, CH.scene_name(sess.inner, ctx["container"]))])
    lines += [x for x in h if x] + _boat_lines(sess) + _tongs_lines(sess)
    return lines


def short_facts(sess, ctx, args):
    """12-22: the same step's facts as the model of a two-handed body reads them (rua/skills/_facts.py)."""
    from rua.skills import _facts as AF
    return AF.pick(sess, ctx, args)
