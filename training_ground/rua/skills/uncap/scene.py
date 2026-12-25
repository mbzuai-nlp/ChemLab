"""What the scene sets up when a uncap / recap step starts: the container's own hold is suspended while the hand works on the cap, the container's place at the start is recorded, and a container standing in a decapping clamp is held by the clamp's own drive.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations

import math

from rua import api as A
from rua.isaac import checks as CH

STROKE_DEG = 60.0                 # what one grip of a hand turns a small cap without tipping its vial over (by hand: strokes of 62 .. 66 deg)


def thread_count(inner, n):
    """{"on", "opened", "closed"} of the container's cap by the scene's thread model (ScrewCap counts what a hand's turns did; a cap set
    on or taken off by the lab's own setting is not counted).  None: no screw cap here."""
    pr, e = inner.P(f"{n}/ScrewCap"), int(getattr(inner, "env_index", 0))
    if pr is None or getattr(pr, "opened", None) is None or getattr(pr, "closed", None) is None:
        return None
    return {"on": bool(pr.on[e]), "opened": int(pr.opened[e]), "closed": int(pr.closed[e])}


def outcome_count(inner, n, thread0=None):
    """What the outcome of a turn or of a finger motion says of the step's own cap (the thread facts promise it): how far the lab's thread rule
    has counted it, of how much, gripped by that rule or not.  A cap that went off / on in this step (thread0: as the step found it) has been
    turned all the way; the rule itself is back at 0 then.  {}: no screw cap here."""
    pr, e = inner.P(f"{n}/ScrewCap"), int(getattr(inner, "env_index", 0))
    if pr is None or getattr(pr, "twist", None) is None:
        return {}
    from rua.host2 import cell_lid as _LD
    if _LD.of(pr) is not None:                       # HOST2_CELL_LID: a lid has no thread count: how far it is raised
        return _LD.outcome(pr, e)
    on = bool(pr.on[e])
    was = on if thread0 is None else bool(thread0["on"])
    need = math.degrees(float(pr.cfg.unscrew_rad if was else pr.cfg.screw_rad))
    count = need if on != was else (1.0 if on else -1.0) * math.degrees(float(pr.twist[e]))
    held = getattr(pr, "held", None)
    out = {"cap_count_deg": round(abs(count), 1), "cap_needed_deg": round(need, 1), "cap_gripped": None if held is None else bool(held[e]), "cap_on": on}
    from rua.host2 import cap_thread as _CT
    try:
        far = None if was or held is None or not bool(held[e]) else _CT.off_thread_mm(inner, n, pr, e)              # 12-23 (HOST2_CAP_THREAD): held over the thread, where no turn counts
    except Exception:  # noqa: BLE001 - the count is said without it
        far = None
    return out if far is None else dict(out, cap_above_mm=round(far[0], 1), cap_thread_mm=round(far[1], 1))


def _begin(cls, sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    cid = args[0] if args else cid
    ctx["container"] = cid
    n = CH.scene_name(inner, cid)
    # as the scene's own uncap / recap (executor.py, ga_cap): while the hand works on the cap, fingers closing on the cap do not
    # start a hold of the container itself (its hold would carry the container round with the hand and the thread never turns)
    try:
        ga = inner.P(f"{n}/GraspAttach")
        sess._ga_suspended = (ga, getattr(ga, "_suspend_start", False))
        ga._suspend_start = True
    except Exception:  # noqa: BLE001
        sess._ga_suspended = None
    ctx["collateral"] = CH.snapshot(inner, skip=[n, f"{n}_cap"])
    from rua.skills import _in_hand

    own_, cap_ = _in_hand.watch(sess, n, (n,) if cls == "uncap" else None, cls), _in_hand.watch(sess, f"{n}_cap", (f"{n}_cap",), cls) if inner.P(f"{n}/ScrewCap") is not None else None
    if own_ is not None:                                    # 12-23 (HOST2_HELD_STEADY_ALL): the one reading of "in the hand", for the container and for its cap
        ctx["hold_watch"], ctx["cap_watch"], sess.hold_watch = own_, cap_, _in_hand.Watches(w for w in (own_, cap_) if w is not None)
    near_ = _in_hand.touch(sess, f"{n}_cap") if cls == "uncap" and cap_ is None and inner.P(f"{n}/ScrewCap") is not None else None
    if cls == "uncap" and near_ is None and _in_hand.RESTS and cap_ is not None:
        near_ = _in_hand.touch(sess, f"{n}_cap")
    if near_ is not None:                                   # HOST2_UNCAP_TOUCH: a shut hand beside the cap has it only when it has touched it; an earlier check (HOST2_CAP_RESTS): .. and lets it lie
        ctx["cap_touch"], ctx["cap_rest"] = near_ if _in_hand.TOUCH and cap_ is None else None, near_ if _in_hand.RESTS else None
        sess.hold_watch = _in_hand.Watches(w for w in (getattr(sess, "hold_watch", None), near_) if w is not None)
    ctx["where0"] = _in_hand.where_now(inner, n, ctx)[0]
    from rua.skills import _spill

    if cls == "uncap" and _spill.UNCAP:                     # HOST2_UNCAP_SPILL: what runs out once it is open
        sess.spill_watch = ctx["spill_watch"] = _spill.watch_opened(inner, n, ctx)
    if cls == "recap":                                     # HOST2_RECAP_SPILL: what runs out until it is closed
        from rua.skills import _recap_spill

        if _recap_spill.ON:
            sess.spill_watch = ctx["spill_watch"] = _recap_spill.watch(inner, n, ctx)
    ctx["thread0"] = thread_count(inner, n)                 # 12-22: how often this cap has been screwed off / on so far (the judge asks for one more)
    # 12-10 (amendment CL): a container standing in a decapping clamp is held by the clamp's own drive during the twist, exactly
    # as the scene's uncap / recap does (executor: _dclamp_close before the twist; the clamp's drive, not a robot gesture).
    # Without it the free container turned with the gripped cap (relative turn 0: ScrewCap's twist stayed 0, CAP_ON).
    ctx["clamp"] = sess._clamp_auto("hold", cid, n, ctx["where0"])
    # 12-22: a cap takes one stroke after the other (let go, swing back, grip again, turn), so the robot calls of the episode grow with the
    # turn its thread asks for, as a tool verb's with its strokes: by hand the 2 ml vial's cap took 50 calls off and 60 on, of the 60 every verb has
    need = outcome_count(inner, n).get("cap_needed_deg")
    if need:
        wide = cap_width_m(inner, n) if cls == "recap" else None
        sess.max_prims, sess.wall_s = A.episode_caps(math.ceil(round(need, 1) / STROKE_DEG), wide)
        if wide and wide < A.SMALL_CAP_M:
            ctx["turns_as"] = "recap_small"                 # RUA_TURNS may name these apart ("recap=20,recap_small=30"); not named: as recap


def cap_width_m(inner, n):
    """How wide the cap of container n is (its asset's), None: not known."""
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        return 2.0 * float(X.asset_spec(X.asset_spec(inner.scene.assets[n])["cap"])["radius_m"])
    except Exception:  # noqa: BLE001 - a container without an asset row: the verb has the calls every cap has
        return None


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('uncap', sess, ctx, cid, own, plan, args)


def grip_why(sess, n):
    """what of the thread rule's grip is missing on n's cap, as measured ("holding bottle, not gripped" sent a hand that had the cap between
    thumb and index away again).  "" when the rule has its grip or there is nothing to say; None when this is a grip since the rule last ran."""
    import re

    from rua.skills import _reward as RW

    pr, e = sess.inner.P(f"{n}/ScrewCap"), int(getattr(sess.inner, "env_index", 0))
    held = getattr(pr, "held", None)
    if pr is None or held is not None and bool(held[e]):
        return ""
    on = {}
    for c in RW.touches_of(sess)():
        if c.get("item") == f"{n}_cap" and c.get("link") and float(c.get("n") or 0.0) >= 0.3:
            part = re.sub(r"^(left|right)_(hand_)?|(_\d+)?_link$", "", str(c["link"])).replace("_", " ")
            h = on.setdefault(c["hand"], {})
            h[part] = h.get(part, 0.0) + float(c["n"])
    if not on:
        return "nothing of a hand presses on it"
    hand, parts = max(on.items(), key=lambda kv: sum(kv[1].values()))
    said = f"the {hand} hand's " + " and ".join(f"{k} ({v:.0f} N)" for k, v in sorted(parts.items(), key=lambda kv: -kv[1])) + (" presses" if len(parts) == 1 else " press") + " on it"
    g = sess.ad.gripped(sess.bs, hand)
    if g == n:
        from rua.host2 import one_word as OW
        if OW.on() and sess.ad.holding(sess.bs, hand) != n:            # HOST2_ONE_WORD: it stands, or something else touches it: the grip alone is no hanging
            return f"{said}, and the same hand grips {n} too: cap and container are one thing in that hand"
        return f"{said}, and {n} itself hangs in the same hand with nothing else carrying it: cap and container are one thing in that hand"
    ch = getattr(getattr(getattr(pr, "_ee", None), "data", None), "ch", None)
    if g == f"{n}_cap" and ch is not None and getattr(ch, "AT_CONTACT", False) and ch._in and getattr(sess.ad, "part_forces_w", None) is not None:
        from rua.host2.session import OPPOSED_DEG, opposed_deg
        parts = sess.ad.part_forces_w(sess.bs, hand, g)
        if parts is not None:
            deg = opposed_deg(parts, [float(x) for x in ch._in[2]])
            if deg is not None and deg >= OPPOSED_DEG:
                return None                                       # it is one by now; the rule itself runs once in several physics steps and has not looked since
            return said + (f"; round its axis they press from directions at most {deg:.0f} deg apart (90 or more is a grip)" if deg is not None else "; fewer than two of them press from the side")
    if g == f"{n}_cap" and ch is not None and getattr(ch, "_g", None) is not None and ch._in:
        d, k = [float(a) - float(b) for a, b in zip(ch.p, ch._g)], [float(x) for x in ch._in[2]]
        along = sum(a * b for a, b in zip(d, k))
        across, rad, r = math.dist(d, [along * x for x in k]), getattr(pr.cfg, "grasp_radial_m", None), float(pr.cfg.grasp_radius_m)
        return (f"{said}; the grip point is {1e3 * abs(along):.0f} mm along and {1e3 * across:.0f} mm across the cap's axis from the point the thread rule measures from; a grip counts that begins within "
                + (f"{1e3 * r:.0f} and {1e3 * float(rad):.0f} mm" if rad is not None else f"{1e3 * r:.0f} mm"))
    return said if len(parts) < 2 or "thumb" not in parts else ""
