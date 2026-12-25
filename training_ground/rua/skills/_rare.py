"""(HOST2_RARE_FACTS=1; default 0 = as before): what the model of a swirl, a connect and a disconnect is told.

swirl    the facts had the vessel's body origin and the counting rule: no size, no height, no reach, nothing beside it.  33 tries: 20 lost it at the pick, 3 done.  Now the lines of a pick, then the rule.
connect, disconnect   four lines of tube ends that say the same but for one number, a line that calls a loose tube end a failure (the judge does not once the port has its tube end),
         nothing of reach, nothing of what closes on 3 mm.  24 connects: 23 closed a hand, 1 held a tube end; after an empty closing the text said "nothing between its fingers", not where the tube
         is.  Now: the tube ends in one line, the reach to them and to the port, the shapes' own least openings, and in the [target] line the way from a near hand to the tube, and with the
         tube end in the hand its place on the port's line and the hand's own place with the nut there (as for tips and caps, HOST2_TIP_HAND_AT, HOST2_CAP_HAND_AT).
Measured things and the lab's rules, no way of doing it.  Read on the host only."""
from __future__ import annotations

import math
import os
import re

import numpy as np

REST_M = 0.020                   # the judge's: a tube end within this of its rest place is back
LEAN_LEAST_DEG = 1.0             # the seat takes 5 deg: under this the hand's place is given as it is turned now


def on() -> bool:
    return os.environ.get("HOST2_RARE_FACTS", "0") == "1"


def says() -> bool:
    """HOST2_RARE_SAYS=1 (default 0; from the reading of run4's first round): a tube end let go names the judge's limit ("8.6 mm from its rest place (limit 20)": one of two tries took a
    finished step up again), no longer how far it is "drawn out" of a port it has left; and what each call did to a wheel or a knob (host2/session._TURNED, valve/facts.after_call)."""
    return on() and os.environ.get("HOST2_RARE_SAYS", "0") == "1"


# ---------------------------------------------------------------------------------------------------------------- swirl
def swirl(sess, ctx, args):
    from rua.skills import _facts as F
    from rua.skills.swirl import facts as SF

    w = ctx.get("swirl_watch")
    if w is None:
        return None
    old = SF.step_facts(sess, ctx, args)
    cid = ctx["container"]
    d = F.item(sess, cid)
    if w.held0 or getattr(w, "begun_held", False):
        L = [F.item_line(sess, cid, d, mid=True)]
        F.safe(L, F.held_line, sess, cid, d)
    else:
        L = F.pick(sess, ctx, args)
    if not w.held0 and w.rest_xy is not None:
        L.append(f"It stood with its body at x {_at(sess, w)[0]:.3f}, y {_at(sess, w)[1]:.3f} when the step began: the place it goes back to.")
        F.safe(L, holder, sess, ctx, cid, d)
    return L + old[1:]


def holder(sess, ctx, cid, d) -> str | None:
    """HOST2_SWIRL_HOLDER=1 (default 0): what the vessel stood in when the step began and how high that reaches round it, by the line a place has (_facts.rack_line).
    The swirl named no holder: "80 mm above where it stood".  run4's 15 mL tubes (their holder reaches 62 mm over the pad): circles 82 mm or more over the place done 2 of 3, circles 0 to 53 mm over it 0 of 6
    (the tube went round against the holder, leaned in the hand or was left in it); a record of the project."""
    from rua.skills import _facts as F

    if os.environ.get("HOST2_SWIRL_HOLDER", "0") != "1":
        return None
    k = ("now0", cid)
    rest = (ctx.get("stood") or {}).get(k) or (getattr(sess, "reward_mem", None) or {}).get(k) or (None if d.get("held") or d.get("hand") else d["base"])
    s = None if rest is None else F.rack_line(sess, d, np.asarray([float(c) for c in rest]), float(d["r"]), (d["n"], f"{d['n']}_cap"))
    return s and s.replace("The place is in ", "That place is in ", 1)


def _at(sess, w):
    from rua.skills import _facts as F
    p = sess.inner.pose(w.n)[0]
    return F.at(sess, [float(w.rest_xy[0]), float(w.rest_xy[1]), float(p[2])])


def now_swirl(sess, cid, d) -> dict:
    """The hand's own place with the vessel back where it stood when the step began (_now._thing keeps that place)."""
    p0 = getattr(sess, "reward_mem", {}).get(("now0", cid))
    if not on() or not d.get("hand") or d.get("by_cap") or p0 is None:
        return {}
    try:
        from rua.skills import _facts as F
        from rua.skills import _now as NW

        back = [a + b - c for a, b, c in zip(F.model_xyz(sess, d["hand"]), F.at(sess, p0), d["at"])]
        return {"more": f"; it stands there again with the {d['hand']} hand at {NW.xyz(back)}, turned as now"}
    except Exception:  # noqa: BLE001 - a fact for the line, never the end of a turn
        return {}


# ------------------------------------------------------------------------------------------------- a spatula's stand
OVER_RING_M = 0.010


def ring(sess, tu) -> dict | None:
    """The ring a spatula hangs in, measured at its empty place (level rays round where the rod stands, as scrape/facts._stand_line reads it when the tool is there): {up_mm: how far straight up the tool has
    to be for its spoon to be 10 mm over that ring, across_mm}; None: no ring found there.
    HOST2_RARE_FACTS: only the place itself was told; the hand went there on a slant, the spoon met the rack 33 mm above its place and the spatula fell beside it (lab 3 k 79; lab 5 k 40)."""
    import numpy as np

    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    from rua.skills.scrape.facts import spans

    if not on() or getattr(tu, "verb", None) != "scrape":
        return None
    inner, T, spec = sess.inner, tu.T, tu.tool.spec
    p, q = inner._dock_pose(tu.name)
    key = ("ring", tu.name, tuple(round(float(c), 3) for c in p))
    if key in sess.reward_mem:
        return sess.reward_mem[key]
    a, b = (spans(spec).get("spoon") or (-float(spec["spoon_r_m"]), float(spec["spoon_r_m"])))[:2]
    R, half = T.quat_mat(q), 0.5 * (b - a)
    c = np.array(T.add(p, T.mat_vec(R, spec["spoon_m"])), float) + np.asarray(OB.env_origin(inner), float)
    sk, wide, top = CL._skip(inner, [tu.name]), None, None
    dirs = [np.array([math.cos(a), math.sin(a), 0.0]) for a in (math.radians(15.0 * k) for k in range(24))]
    low, wall = None, None                                          # the ring's lower edge and its inside wall, direction by direction (_tool_hold.stands)
    for far in (0.012, 0.020) if says() else (0.012,):              # the rack's holes (HOST2_TOOL_RACK) are 30.5 mm across, the old stand's rings under 24
        for s in np.arange(0.01, 0.15, 0.002):
            hit = [CL.first_other(CL._rays(c + np.array([0.0, 0.0, s]), d, far), sk) for d in dirs]
            if all(any(x is not None for x in hit[6 * i:6 * i + 6]) for i in range(4)):
                if top is None or float(s) - top > 0.0021:
                    low, wall = float(s), [None] * len(dirs)
                wall = [m if x is None else 1e3 * float(x[0]) if m is None else min(m, 1e3 * float(x[0])) for m, x in zip(wall, hit)]
                top, w = float(s), 2e3 * min(x[0] for x in hit if x is not None)
                wide = w if wide is None else min(wide, w)
        if top is not None:
            break
    out = sess.reward_mem[key] = None if top is None else {"up_mm": 1e3 * (top + 0.002 + half + OVER_RING_M), "across_mm": wide, "low_mm": 1e3 * low, "top_mm": 1e3 * (top + 0.002), "wall_mm": wall}
    return out


def ring_lean_on() -> bool:
    return on() and os.environ.get("HOST2_RING_LEAN", "0") == "1"


LEAN_TOLD = 1.0                                            # deg: lean and ypr are told in whole degrees: no turn finer than this can be named


def through(spec, across_mm) -> float:
    """The largest lean (deg) at which a spatula, its own origin over the middle of the ring (that is how the way to its place in the stand is reckoned), comes through it: the end of the spoon is
    then lever x sin(lean) beside the middle, and half the ring less half the spoon is free.  Pure.  The 200 mm one in 12.5 mm: 3.75 mm free, lever 125 mm: 1.7 deg; the 150 mm one (spoon 9 mm wide) in
    11.5 mm: 1.25 mm, 75 mm: 1.0 deg."""
    free = 0.5e-3 * float(across_mm) - float(spec["spoon_r_m"])
    lever = abs(float(spec["spoon_m"][0])) + float(spec.get("spoon_half_len_m") or spec["spoon_r_m"])
    return max(LEAN_TOLD, math.degrees(math.asin(min(1.0, max(0.0, free / lever)))))


def ring_lean(sess, tu, most) -> float:
    """HOST2_RING_LEAN=1 (default 0; needs HOST2_RARE_FACTS=1): up to which lean (deg) a spatula's way back is told "turned as now"; most: that lean without the switch.
    That was 10 deg, near what the stand takes when it is let go (12); its ring takes far less when the fingers hold the tool stiff.  Read 12-24, every load in, the spatula in the hand: three tries went by
    "its spoon is 10 mm over that ring .., turned as now" with a lean over 1 deg: acetanilide k 411, 5 deg (an earlier check p1, 16:22: the spoon 10.3 mm beside the middle of 12.5 mm) and 6 deg (an earlier check b3): the ring
    knocked it out of the hand; another at 9 deg (an earlier check b1) gave way in the fingers and went in.  Turned upright first (an earlier check p2) it went in; at 0 or 1 deg none of 28 turns lost it."""
    if not ring_lean_on() or getattr(tu, "verb", None) != "scrape":
        return most
    try:
        r = ring(sess, tu)
        return min(most, through(tu.tool.spec, r["across_mm"])) if r else most
    except Exception:  # noqa: BLE001 - a fact for the line, never the end of a turn
        return most


# ------------------------------------------------------------------------------------------------- connect, disconnect
def _tube(plug, n):
    """(nut face, axis, the middle of the free tube) of tube end n, env frame."""
    p, z = (np.array(v, float) for v in plug.stub_pose(n))
    S = plug.PAS.SPEC.STUB
    return p, z, p + 0.5 * (float(S["nut_len_m"]) + float(S["tube_len_m"])) * z


def other_end(ln, plug) -> str:
    """HOST2_OTHER_END=1 (default 0 = the line as it is): what a connect asks of the end the scene has no port for.
    "Connect cyl_h2_1:outlet and parr_4591_vessel:gas_in": the instruction names two ends, the judge looks at the vessel's (72 of run5's 72 connects); the text said "no port body in this scene ... not measured"."""
    if os.environ.get("HOST2_OTHER_END", "0") != "1" or not ln.startswith("No port body") or getattr(plug, "verb", None) != "connect" or not plug.ends:
        return ln
    return (f"The line's other end, at {' and '.join(plug.unmeasured)}, is taken as made already: no tube end can be seated there in this scene and no tubing runs between the two ends. "
            f"This step asks the tube end on {' and '.join(plug.ends)} alone; how hard its nut is tightened is not asked.")


def _lies(ln, n, p, z, plug, st_) -> str:
    """HOST2_TRUE_WORDS: "(at its rest place on its pad beside parr_4591)" was said of a tube end that had fallen over there, its axis level: 18 first texts of run6's rounds 1 to 9."""
    if os.environ.get("HOST2_TRUE_WORDS", "0") != "1" or abs(float(z[2])) > 0.7 or n in plug.in_hand.values() or (st_.get(n) or {}).get("seated"):
        return ln
    return re.sub(r"\((?:at its rest place[^)]*|[\d.]+ mm from its rest place)\)", f"(fallen over, it lies on its side, {1e3 * math.dist(p, plug.homes[n]['home']):.0f} mm from its rest place)", ln, count=1)


def tubes(sess, ctx, args):
    from rua.isaac.step_facts import _frames
    from rua.skills import _facts as F

    plug = getattr(sess, "plug", None)
    if plug is None:
        return None
    old = plug.facts(lambda p, d=None: _frames(sess, p, d))
    if not plug.ends:
        return old
    S, C = plug.PAS.SPEC.STUB, F.closing(sess)
    L = [other_end(ln, plug) for ln in old if ln.startswith(("Port ", "No port body"))]
    st_, rest, pads = plug.PAS._state(plug.inner), [], []
    for n in sorted(plug.homes):
        p, z, _m = _tube(plug, n)
        if z[2] > 0.99 and math.dist(p, plug.homes[n]["home"]) < 0.01 and n not in plug.in_hand.values() and not (st_.get(n) or {}).get("seated"):
            pads.append((n, p))
        else:
            rest += [_lies(ln, n, p, z, plug, st_) for ln in old if ln.startswith(f"Tube end {n} ")]
    if pads:
        L.append("Tube ends that stand on their pad beside " + str(plug.homes[pads[0][0]].get("beside") or plug.homes[pads[0][0]].get("station")) + ", each on its nut, the tube straight up; the middle of the nut's lower face: "
                 + ", ".join(f"{n} {F.at(sess, p)}" for n, p in pads) + f". The free tube of each is from {1e3 * S['nut_len_m']:.0f} to {1e3 * S['tube_len_m']:.0f} mm above that.")
    L += rest
    L += [ln for ln in old if ln.startswith("A tube end:")]
    if C is not None and hasattr(C, "ends_at"):
        e, od, plug.closing_ = C.ends_at(), float(S["tube_od_m"]), C
        F.safe(L, lambda: "Closed on nothing, the two pads that meet are apart by: " + ", ".join(f"{k} {v:g} mm" for k, v in e.items())
               + (f"; what is under {1e3 * least:.0f} mm wide does not stay in {' and '.join(thin)}" if (thin := [k for k in e if C.slips(k, od)]) and (least := max(w for w in (0.002 * i for i in range(1, 20)) if C.slips(thin[0], w - 1e-6))) else "")
               + f". The tube is {1e3 * od:.1f} mm." + _too_wide(e, od, plug))
    F.safe(L, _reach, sess, plug, pads)
    from rua.skills import _seat_ahead as SA                     # HOST2_SEAT_AHEAD: the hand's place at the port, told before it holds a tube end
    F.safe(L, SA.line, sess, plug, _tube, [n for n, _p in pads])
    for ln in old:
        if ln.startswith(("Hold rule", "Seat rule", "Otherwise", "A seated tube end")):
            L.append(ln.replace("Hold rule (the scene's pinch)", "Hold rule"))      # (read as the hand shape of that name: 8 of 11 first closings of the model were a pinch, the tube slips out of it; without the name 0 of 5)
        elif ln.startswith("Read-out"):                      # (the judge: a tube end lost elsewhere is no failure once every port asked has one)
            L.append(re.sub(r"; a tube end left lying away .* fails the step", "", ln))
    return L


def _too_wide(e, od, plug) -> str:
    """The shapes whose pads stop wider apart than the hold rule takes, even closed on nothing.  (lab 5: the served model closed tip on the tube 7 times: 10 to 35 mm, never held; nip once: 2 mm, held.)"""
    top = 1e3 * (od + (getattr(plug, "w_tol", None) or max(float(plug.PAS.GRIP_W_TOL_M), 0.1 * od)))
    out = [k for k, v in e.items() if v > top]
    C = getattr(plug, "closing_", None)
    known = getattr(C, "slips_known", lambda k: True)            # a hand whose slipping nobody has measured is not said to keep it
    fit = [k for k in e if k not in out and known(k) and not (C is not None and C.slips(k, od))]
    return (f" {' and '.join(out)} stop{'s' if len(out) == 1 else ''} wider open than the {top:.1f} mm at which the hold rule still takes a tube end" if out else "") + (
        f"; {' and '.join(fit)} keep{'s' if len(fit) == 1 else ''} it and close{'s' if len(fit) == 1 else ''} that far." if out and fit and C is not None else "." if out else "")


def _reach(sess, plug, pads):
    from rua.skills import _facts as F

    od, rows = float(plug.PAS.SPEC.STUB["tube_od_m"]), []
    from rua.skills import _tube_ways as TW                      # HOST2_TUBE_WAYS: the turns in which a hand stands clear there, instead of what the joints alone reach
    if TW.on() and any((getattr(plug, "in_hand", None) or {}).values()):
        return None                                              # (the rehearsal of next_g4, k 79): a hand has its tube end by now, the look counts that tube as part of the hand and said "in none of the turns" of a port the hand was about to reach
    along = []
    if plug.verb == "connect" and pads:
        P = np.array(plug.port(plug.ends[0])[0], float)
        n = min(pads, key=lambda x: math.dist(x[1], P))[0]
        rows.append((f"the free tube of {n}", _tube(plug, n)[2]))
        along.append(_tube(plug, n)[1])
    for p in plug.ends:
        a, n = (np.array(v, float) for v in plug.port(p))
        rows.append((f"the free tube of a tube end on {p}", a + 0.5 * (float(plug.PAS.SPEC.STUB["nut_len_m"]) + float(plug.PAS.SPEC.STUB["tube_len_m"])) * n / np.linalg.norm(n)))
        along.append(n)
    return (TW.line(sess, [(w, x, z) for (w, x), z in zip(rows, along)]) or F.reach_rows(sess, rows)) if od else None


def _hand_place(sess, plug, n, goal, axis, what) -> str:
    """'; <what> with the left hand at [..], turned as now', or ""."""
    s = _hand_at(sess, plug, n, goal, axis)
    return f"; {what} with {s}" if s else ""


def _hand_at(sess, plug, n, goal, axis) -> str:
    """The hand that holds tube end n, with the nut's face at `goal` and the tube along `axis` (env frame): its xyz, and its ypr when the tube has to be turned for it."""
    from rua.skills import _facts as F
    from rua.skills import _now as NW

    h = next((s for s, m in plug.in_hand.items() if m == n), None)
    if h is None:
        return ""
    p, z, _m = _tube(plug, n)
    o = np.array(F.at(sess, [0.0, 0.0, 0.0]), float)
    now, to = np.array(F.at(sess, z), float) - o, np.array(F.at(sess, np.asarray(axis, float) / np.linalg.norm(axis)), float) - o
    u, deg = np.cross(now, to), math.degrees(math.acos(max(-1.0, min(1.0, float(now @ to)))))
    if deg > 170.0:
        return ""
    lean = {"deg": deg, "about": [float(c) for c in u] if np.linalg.norm(u) > 1e-6 else None}
    a = np.array(F.at(sess, p), float)
    way = np.array(F.at(sess, goal), float) - a
    q = ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw")
    x, ypr = NW.hand_for(F.model_xyz(sess, h), q, lean, LEAN_LEAST_DEG, a, way)
    return f"the {h} hand at {NW.xyz(x)}, " + (f"ypr {ypr}" if ypr else "turned as now")


OUT_OVER_M = 0.005                # told this much further out than the least, so that a hand that stops a millimetre short is still past it


def _out_place(sess, plug, n, u) -> str:
    """Where the hand is when the tube end it holds is off its port: straight out along the port's line.  (12-23: only the nut's place 20 mm out was told; 11 of 20 first moves sent the hand itself
    there, 17 mm INTO the port; with the hand's place 1 of 20.)"""
    p0 = (plug.PAS._state(plug.inner).get(n) or {})
    p0 = p0.get("unthreaded_from") or p0.get("seated")
    if not p0:
        return ""
    a, z = (np.array(v, float) for v in plug.port(p0))
    z, out = z / np.linalg.norm(z), plug.PAS.UNSEAT_M + OUT_OVER_M
    return _hand_place(sess, plug, n, a + out * z, z, f"it is {1e3 * out:.0f} mm straight out of its port, off it (from {u} on),")


def _near(sess, plug, names) -> str:
    """The tube end nearest to each hand that is near one (HAND_NEAR_M of _now.py) and holds none."""
    from rua.skills import _facts as F
    from rua.skills import _now as NW

    best = {}
    for n in names:
        q = F.at(sess, _tube(plug, n)[2])
        for r in NW.hands_from(sess, q, n):
            if r["hand"] not in plug.in_hand and (r["hand"] not in best or math.hypot(*r["to"]) < math.hypot(*best[r["hand"]][1]["to"])):
                best[r["hand"]] = (n, r)
    return "".join(NW._t_hands({"hands": [r]}, f"the middle of {n}'s free tube") for _h, (n, r) in sorted(best.items()))


def _seat_words(T, x, y, g) -> str:
    """The seat's own three numbers with their limits: x mm along the port's line, y mm beside it, g deg off its direction."""
    from rua.skills import _now as NW

    return (f"{NW.num(abs(x))} mm {'out from' if x >= 0 else 'past'} the port along its line (limit {1e3 * T['axial_m']:.1f}), {NW.num(y)} mm beside that line (limit {1e3 * T['lateral_m']:.1f}), "
            f"the tube {NW.num(g)} deg off its outward direction (limit {T['angle_deg']:.0f})")


NEAR_LIMIT = 0.3          # mm, and deg: closer to a limit than this the opening of the hand itself may carry it over


def _takes(T, x, y, g) -> str:
    """HOST2_PLAIN_FACTS: "the port takes it when the hand opens now" was said 1.4 mm beside the line (limit 1.5); the opening moved it to 1.6, it was not taken, 17 answers were lost."""
    from rua.skills import _plain as PL
    left = [(1e3 * T["axial_m"] - abs(x), "mm along the port's line"), (1e3 * T["lateral_m"] - y, "mm beside it"), (T["angle_deg"] - g, "deg of its direction")]
    near = [f"{v:.1f} {w}" for v, w in left if v < NEAR_LIMIT] if PL.on() else []
    return f"; the port takes it if it lies so when the hand has opened: only {' and '.join(near)} {'is' if len(near) == 1 else 'are'} left to the limit" if near else "; the port takes it when the hand opens now"


def _fallen(sess, plug, names) -> str:
    """HOST2_RARE_SAYS: where a tube end lies that is on no port, in no hand and off its rest place, and how it stood to the port when the hand let it go.
    run4, round 4 (slot 54 k 143): dropped in the first call, 11 turns with "ports: .. open" and nothing else, the hand closing 0.3 m beside it."""
    from rua.skills import _facts as F
    from rua.skills import _now as NW

    out = ""
    for n in names:
        if n in plug.in_hand.values():
            continue
        p, z, m = _tube(plug, n)
        off = 1e3 * math.dist(p, plug.homes[n]["home"])
        if off <= 1e3 * REST_M:
            continue
        up = math.degrees(math.acos(max(-1.0, min(1.0, float(z[2]) / (float(np.linalg.norm(z)) or 1.0)))))
        out += (f"; {n} is on no port and in no hand, {NW.num(off)} mm from its rest place: its nut's face at {NW.xyz(F.at(sess, p))}, the middle of its free tube at {NW.xyz(F.at(sess, m))}, "
                f"the tube {NW.num(up)} deg from pointing straight up")
        e = next((v for v in reversed(getattr(plug, "events", None) or []) if v.get("stub") == n and v.get("event") == "open"), {})
        if e.get("let_go") and e.get("stood"):
            t = e["stood"]
            out += f"; when the {e.get('hand')} hand let it go, that face was " + _seat_words(plug.PAS.SPEC.SEAT_TOL, 1e3 * float(t["along_m"]), 1e3 * float(t["across_m"]), float(t["angle_deg"]))
    return out


def judge_has(plug, hands) -> None:
    """(HOST2_RARE_SAYS; seen by an earlier check at k 108, 5 of 8 turns): the thumb slips off a drawn tube end, the plug's own hold goes on until the hand opens, and it goes with the hand: the [target]
    line said "in the hand", the state beside it "holding nothing".  The state says what the judge has."""
    if plug is None or not says():
        return
    for s, n in (getattr(plug, "in_hand", None) or {}).items():
        v = (hands or {}).get(s)
        if isinstance(v, dict) and v.get("holding") != n:
            v.update(holding=n, gripped=n, at_grip=n, at_grip_of={})
            v.pop("pressed", None)


def now_connect(sess, held, port) -> dict:
    plug = getattr(sess, "plug", None)
    if not on() or plug is None or not hasattr(plug, "in_hand") or port is None:
        return {}
    try:
        if held is None:
            st_ = plug.PAS._state(plug.inner)
            loose = [n for n in plug.homes if not (st_.get(n) or {}).get("seated")]
            return {"more": (_fallen(sess, plug, loose) if says() else "") + _near(sess, plug, loose)}
        from rua.skills import _facts as F
        from rua.skills import _now as NW

        T, e = plug.PAS.SPEC.SEAT_TOL, plug.PAS.seat_error(plug.inner, held, port)
        a, n = plug.port(port)
        x, y, g, ok = 1e3 * float(e["along_m"]), 1e3 * float(e["across_m"]), float(e["angle_deg"]), plug.PAS.seated_ok(e)
        h = next(s for s, m in plug.in_hand.items() if m == held)
        d = math.dist(F.model_xyz(sess, h), F.at(sess, _tube(plug, held)[0]))
        s = _seat_words(T, x, y, g)
        at = "" if ok else _hand_at(sess, plug, held, a, n)              # (the hand's place first: read last, 0 of 5 first moves of the served model went there, all 5 sent the hand itself to the port point; first: 5 of 5)
        return {"line": f"{held} in the {h} hand, its nut's face {1e3 * d:.0f} mm from that hand's grip point: " + (f"that face lies on the port point with {at}; now it is {s}" if at else
                                                                                                            f"it is {s}" + (_takes(T, x, y, g) if ok else ""))}
    except Exception:  # noqa: BLE001 - a fact for the line, never the end of a turn
        return {}


def now_disconnect(sess, n, x) -> dict:
    plug = getattr(sess, "plug", None)
    if not on() or plug is None or not hasattr(plug, "in_hand"):
        return {}
    try:
        if x.get("held"):
            off = {"seated": False} if float(x.get("out_mm") or 0.0) >= 1e3 * plug.PAS.UNSEAT_M else {}      # (the record calls it seated until the hand opens: "on its port, drawn out 113 mm")
            u = f"{1e3 * plug.PAS.UNSEAT_M:.0f} mm"
            more = "" if off else _out_place(sess, plug, n, u)
            return {**off, "more": more + _hand_place(sess, plug, n, plug.homes[n]["home"], (0.0, 0.0, 1.0), "it comes to its rest place")
                    + f"; the hand opened, it falls unless it is back there within {1e3 * REST_M:.0f} mm" + (f", or less than {u} out: there the thread holds it again" if more else "")}
        if x.get("seated_now"):
            return {"more": _near(sess, plug, [n])}
        lies = {"lies": f"{1e3 * REST_M:.0f}"} if says() else {}
        if float(x.get("home_off_mm") or 0.0) <= 1e3 * REST_M:
            return lies
        from rua.skills import _facts as F                             # let go beside its place: where it lies (the served model looked for it at the port, slot 90 k 132)
        from rua.skills import _now as NW

        p, _z, m = _tube(plug, n)
        return {**lies, "more": f", its nut's face at {NW.xyz(F.at(sess, p))}, the middle of its free tube at {NW.xyz(F.at(sess, m))}" + _near(sess, plug, [n])}
    except Exception:  # noqa: BLE001
        return {}
