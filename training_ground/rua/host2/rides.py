"""HOST2_RIDES=1 (default 0 = as before): a thing that sits in its seat of a carrier is IN that carrier, also while a hand carries the carrier.

What was wrong (first load of the photoreactor's loose vial holder, slot 80): the lab's location rule (executor.where) names a thing "on <carrier>" only while the
carrier itself stands at a place it knows (_on_carrier_targets leaves a held carrier out).  A vial in its seat of a holder that a hand lifts therefore read "elsewhere", and the
check for knocked-over neighbours (rua/isaac/checks.collateral compares that reading before and after a verb) counted it as knocked: every pick and every place of a LOADED carrier
ended KNOCKED (12 of 12, the verb's own code OK 12 of 12).  A person carries a loaded rack every day.

The rule: a thing that sits in its seat of a carrier - within the seat's own size, upright TO THE CARRIER - is where it was: in that carrier, in that seat.  It is no
longer there when it leaves the seat or tips in it.  For ANY carrier: every thing of the scene that a hand can hold and that has seats of its own (the build gives such a thing a
slot hold "<carrier>/SlotAttach" and a "<carrier>/GraspAttach").  Nothing is loosened: a name is only kept where the geometry says "in the same seat"; a thing that fell out, leans
in its seat or sits in another seat reads as the lab says, and the check's own rule for a thing that stands more than 30 deg from upright (TIP_KNOCK_DEG, in the room) is
untouched - so a carrier tipped that far WITH its load still counts the load as tipped.

"Where it was" is meant by the word (second hold, slot 75): the lab names one sitting vial "on photo_holder, position pos_1" at the holder's start pad and "on photo_holder"
in the box, so a rule that always says the one or the other still changes the name at a set-down.  The thing keeps the name the lab gave it in that seat (answer()).

How: one wrapper round executor.where (installed after host2's own where filter, rua/host2/scene.py) and, where the lab object carries where() as its own attribute, one on top
of that (last_word(), rua/host2/room/port.py at every opening), so that the check, the place judge and the facts read one answer.  No file of rua/isaac changes.  The geometry is
the slot hold's own: the seat's pose from its row on the carrier as it is NOW (slot_pose_w), the thing's anchor point (base / top / centre) as attachments.py takes it; the numbers
are the build's seat numbers (5 mm sideways, 10 mm along the seat's axis, 10 deg; the same three rua/host2/true_seat.py counts a seat by).

NOT covered: a holder that holds by its shape only and has no slot hold of its own (the build's INSTRUMENT_HOLDERS rows with holds_free: tube holders on a stand pad); it reads as
before.  In a simulator (slot 75, 12-23 21:38 to 21:53, the first form of the rule): installed, the quaternion order is the one taken here (tilt 0.0 against the lab's 0.0), the
pick of the loaded holder from its pad: verdict OK, nothing charged (1 of 1; without the rule 6 of 6 KNOCKED).  The kept name and last_word(): see the row."""
from __future__ import annotations

import math
import os
import sys

ENV = "HOST2_RIDES"
SIDE_M, UP_M, LEAN_DEG = 0.005, 0.010, 10.0       # in the seat: sideways, along the seat's axis, lean to the carrier (the build's own seat numbers)
FAR_M = 0.60                                       # a carrier further than this from the thing is not looked at
STATE = {"installed": False, "calls": 0, "looked": 0, "rides": 0, "notes": []}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ---------------------------------------------------------------- pure parts (no simulator)
def _v(x) -> list:
    """a point or a quaternion as plain numbers (a list, a tuple, an array or a tensor of one row)"""
    x = x.tolist() if hasattr(x, "tolist") else list(x)
    while x and isinstance(x[0], (list, tuple)):
        x = x[0]
    return [float(c) for c in x]


def axis_of(q) -> tuple:
    """where a body's own z points, from its quaternion (x, y, z, w)"""
    x, y, z, w = _v(q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))


def measure(pos, quat, seat_pos, seat_quat, anchor_off_m: float = 0.0, top: bool = False) -> dict:
    """A thing (its origin `pos`, its turn `quat`) against one seat (the seat's point and turn in the room, as the carrier stands or hangs NOW).
    anchor_off_m: the thing's origin above its anchor point (attachments._anchor_offset: base_offset for a base seat, base_offset - height for a top seat).
    -> {"side_m": across the seat's axis, "up_m": along it (+ = out of the seat), "lean_deg": the thing's axis against the seat's}."""
    p, s, a, z = _v(pos), _v(seat_pos), axis_of(seat_quat), axis_of(quat)
    if top:                                        # the thing hangs by its top: its own top point against the seat's point (attachments.py row 536)
        d = [p[i] - z[i] * anchor_off_m - s[i] for i in range(3)]
    else:
        d = [p[i] - (s[i] + a[i] * anchor_off_m) for i in range(3)]
    up = sum(d[i] * a[i] for i in range(3))
    side = math.sqrt(max(0.0, sum((d[i] - up * a[i]) ** 2 for i in range(3))))
    cos = max(-1.0, min(1.0, sum(z[i] * a[i] for i in range(3))))
    return {"side_m": side, "up_m": up, "lean_deg": math.degrees(math.acos(cos))}


def sits(m: dict, side_m: float = SIDE_M, up_m: float = UP_M, lean_deg: float = LEAN_DEG) -> bool:
    return m["side_m"] <= side_m and abs(m["up_m"]) <= up_m and m["lean_deg"] <= lean_deg


def seat_among(pos, quat, seats) -> dict | None:
    """seats: [{"name", "pos", "quat", "off_m", "top"}] of one carrier.  -> the seat the thing sits in ({"seat", "side_mm", "up_mm", "lean_deg"}) or None."""
    best = None
    for s in seats:
        m = measure(pos, quat, s["pos"], s["quat"], float(s.get("off_m", 0.0)), bool(s.get("top")))
        if sits(m) and (best is None or m["side_m"] < best[1]["side_m"]):
            best = (s["name"], m)
    if best is None:
        return None
    return {"seat": best[0], "side_mm": round(1e3 * best[1]["side_m"], 1), "up_mm": round(1e3 * best[1]["up_m"], 1), "lean_deg": round(best[1]["lean_deg"], 1)}


# ---------------------------------------------------------------- the lab's side (executor)
def carriers(ex, obj) -> list:
    """Scene names of the things that can carry `obj`: a slot hold of their own that lists it, and a hand can hold them.  (Made once per lab object and thing.)"""
    memo = ex.__dict__.setdefault("_rides_carriers", {})
    if obj in memo:
        return memo[obj]
    preds = getattr(getattr(ex.env, "semantic_manager", None), "full_semantic_predicates", None) or {}
    out = []
    for key, pr in preds.items():
        if not str(key).endswith("/SlotAttach"):
            continue
        name = str(key)[: -len("/SlotAttach")]
        if name == obj or f"{name}/GraspAttach" not in preds or obj not in (getattr(pr, "object_names", None) or ()):
            continue
        out.append((name, pr))
    memo[obj] = out
    return out


def _origin(ex, e) -> list:
    """The room's origin: the lab's pose() is counted from it, the slot hold's seat poses are not (with one room a simulator it is 0, 0, 0)."""
    try:
        return _v(ex.env.scene.env_origins[e])
    except Exception:  # noqa: BLE001
        return [0.0, 0.0, 0.0]


def seats_of(ex, pr, obj) -> list:
    """The seats of one carrier that take `obj`, where they are now (the slot hold's own numbers), counted like the lab's pose()."""
    e = int(getattr(ex, "env_index", 0))
    org = _origin(ex, e)
    spec = (pr.cfg.objects or {}).get(obj) or {}
    fits = spec.get("fits")
    out = []
    for k, name in enumerate(pr.slot_names):
        if fits is not None and name not in fits:
            continue
        sp, sq = pr.slot_pose_w(k)
        out.append({"name": name, "pos": [c - o for c, o in zip(_v(sp[e]), org)], "quat": _v(sq[e]), "off_m": float(pr._anchor_offset(k, spec)), "top": pr._anchor[k] == "top"})
    return out


def riding(ex, obj, in_a_hand: bool = False) -> tuple | None:
    """(carrier's scene name, what seat_among says) when `obj` sits in a seat of a carrier now, else None.  in_a_hand: only carriers that a hand holds."""
    cs = [(name, pr) for name, pr in carriers(ex, obj) if not in_a_hand or ex.held(name)]
    if not cs:
        return None
    p, q = ex.pose(obj)
    p = _v(p)
    for name, pr in cs:
        cp, _ = ex.pose(name)
        if math.dist(p, _v(cp)) > FAR_M:
            continue
        STATE["looked"] += 1
        hit = seat_among(p, q, seats_of(ex, pr, obj))
        if hit is not None:
            return name, hit
    return None


def name_of(ex, obj, cid, seat) -> tuple:
    """The lab's own name for `obj` in that seat - a place of its list "on <carrier>, position <seat>" - else "on <carrier>"."""
    want = {"on": str(cid), "position": str(seat)}
    try:
        for t in ex._candidate_targets(obj):
            wl = getattr(t, "world_loc", None)
            if isinstance(wl, dict) and {str(k): str(v) for k, v in wl.items()} == want:
                return dict(wl), str(getattr(t, "key", f"{cid}:top"))
    except Exception:  # noqa: BLE001
        pass
    return {"on": cid}, f"{cid}:top"


def _note(was, obj, loc, text, seat=None):
    was[obj] = {"cid": str(loc["on"]), "loc": dict(loc), "text": text, "seat": seat}
    return was[obj]


def _same_seat(ex, obj, name, mem, seat) -> bool:
    """Is `seat` (where the geometry finds the thing now) the seat its kept name was given for?  A kept name that was never tied to a seat by the geometry is compared by the
    lab's own word: "position pos_1" is not pos_2; a name without a seat, or a seat word that is none of this carrier's own, cannot be compared and is taken."""
    if mem["seat"] is not None:
        return mem["seat"] == seat
    pos = mem["loc"].get("position")
    if pos is None or str(pos) == str(seat):
        return True
    own = next(([str(x) for x in pr.slot_names] for n, pr in carriers(ex, obj) if n == name), [])
    return str(pos) not in own


def answer(ex, obj, ans):
    """The lab's own answer (loc, text, numbers), or the name the thing had in its seat.

    The lab has TWO names for one sitting thing (read on slot 75): "on <carrier>, position <seat>" while the carrier stands where the task's places know it, and
    "on <carrier>" without a seat when the carrier stands anywhere else; while a hand carries the carrier it says "elsewhere".  The check compares names, so each change of name
    counted as a knock.  Here: the name the lab gave is kept (per lab object, `_rides_was`) for as long as the thing sits in the SAME seat of the SAME carrier, by the geometry.
    It ends when the thing is out of the seat, leans in it, sits in another seat, is in a hand itself or stands at a place of its own: then the lab's answer stands as it came.

    A name is KEPT, never made: a thing set into a seat of a carrier that another hand holds reads "elsewhere" = not placed, as the lab says,
    until the lab itself names it (the carrier stands on a place of its own).  The place judge is as strict as before.  Once a thing was in a hand, stood at a place of its own
    or lost its name (out of the seat, another seat), only the lab names it again ("lab_only").  The one name this file makes: a thing the lab has said nothing but "elsewhere"
    about since the task was opened, sitting in a seat - a task that opens with the loaded carrier in a hand - gets the task's own name of that seat."""
    loc = ans[0]
    was = ex.__dict__.setdefault("_rides_was", {})
    mem = was.get(obj)
    if loc is not None and "robot" in loc:         # in a hand itself: from now on only the lab names it
        was[obj] = {"lab_only": True}
        return ans
    handled = mem is not None and mem.get("lab_only", False)
    hit = False
    if loc is not None and "on" not in loc:        # at a pad, in an instrument: the lab's answer, and no name is kept ...
        hit = riding(ex, obj, in_a_hand=True)
        if hit is None:
            was[obj] = {"lab_only": True}
            return ans
        if handled:                                # (it came out of a hand into a carried carrier: the lab's word, and it stays "out of a hand")
            return ans
        loc = None                                 # ... but not in a seat of a carrier that a HAND holds: the lab names the nearest place of the same height (a pad the carrier is
    if handled:                                    # lifted 10 mm over, a shelf beside it); a thing in a carried carrier cannot stand there
        if loc is not None:
            _note(was, obj, loc, ans[1])
        return ans
    if loc is not None:
        if mem is None or mem["cid"] != str(loc["on"]):
            _note(was, obj, loc, ans[1])
            return ans
        if mem["loc"] == loc:
            return ans
        if len(loc) > 1 and mem["seat"] is None:   # the lab names a seat itself and the kept name was never tied to a seat: the lab's word
            _note(was, obj, loc, ans[1])
            return ans
    if hit is False:
        hit = riding(ex, obj)                      # "elsewhere", or a name on the same carrier that differs from the kept one: the geometry decides
    if hit is None:
        was[obj] = {"lab_only": True}
        if loc is not None:
            _note(was, obj, loc, ans[1])
        return ans
    name, m = hit
    cid = ex.scene.cid_of.get(name, name)
    if loc is not None and str(loc["on"]) != str(cid):
        _note(was, obj, loc, ans[1])
        return ans
    if mem is not None and mem["cid"] == str(cid) and _same_seat(ex, obj, name, mem, m["seat"]):
        mem["seat"] = m["seat"]
    elif loc is not None:                          # the lab's own name for the seat it sits in now
        mem = _note(was, obj, loc, ans[1], m["seat"])
    elif mem is None:                              # never named, never in a hand: the task opened with its carrier in a hand
        nloc, text = name_of(ex, obj, cid, m["seat"])
        mem = _note(was, obj, nloc, text, m["seat"])
    else:                                          # another seat than the one its name was given for, and the lab does not name it: the lab's word
        was[obj] = {"lab_only": True}
        return ans
    if ans[0] == mem["loc"]:
        return ans
    p, q = ex.pose(obj)
    STATE["rides"] += 1
    nums = {"pos": [round(c, 4) for c in _v(p)], "tilt_deg": round(float(ex.tilt_deg(q)), 1), "off_centre_mm": m["side_mm"], "dz_mm": m["up_mm"], "lean_to_carrier_deg": m["lean_deg"],
            "seat": m["seat"], "rides": "the carrier is in a hand" if ex.held(name) else "in its seat"}
    return dict(mem["loc"]), mem["text"], nums


def _noted(obj, exc):
    if len(STATE["notes"]) < 20:
        STATE["notes"].append(f"{obj}: {type(exc).__name__}: {exc}"[:200])


def wrap(w0):
    """executor.where with the rule above; the function it wraps stays reachable (._rides_orig)."""
    def where(self, obj):
        ans = w0(self, obj)
        if not on() or getattr(vars(self).get("where"), "_rides", False):       # off, or the rule has the last word on this lab object (last_word): once is enough
            return ans
        STATE["calls"] += 1
        try:
            return answer(self, obj, ans)
        except Exception as exc:  # noqa: BLE001 - anything unexpected: the lab's own answer
            _noted(obj, exc)
            return ans

    where._rides, where._rides_orig = True, w0
    for k in ("_h5", "_h5_orig"):                  # host2's where filter knows itself by these: it must still find itself under this wrapper
        if hasattr(w0, k):
            setattr(where, k, getattr(w0, k))
    where.__doc__ = getattr(w0, "__doc__", None)
    return where


def last_word(inner) -> dict:
    """At every opening of a task (rua/host2/room/port.py, after the room's own layers).  A lab object can carry where() as its OWN attribute: the build's hang judge, the room's
    fitted glass and its bores each wrap it there, above the class's - and one of them names a sitting thing anew (slot 75: "on photo_holder" in the box, over this rule's
    answer).  The check reads the lab object, so the rule goes on top of them, once; the names kept from the task before are dropped."""
    if not on():
        return {"rides": "off"}
    inner.__dict__["_rides_was"] = {}
    w0 = vars(inner).get("where")
    if w0 is None:
        return {"rides": "the class's where answers (nothing on the lab object)"}
    if getattr(w0, "_rides", False):
        return {"rides": "already"}

    def where(obj):
        ans = w0(obj)
        if not on():
            return ans
        STATE["calls"] += 1
        try:
            return answer(inner, obj, ans)
        except Exception as exc:  # noqa: BLE001
            _noted(obj, exc)
            return ans

    where._rides, where._rides_orig = True, w0
    inner.where = where
    return {"rides": "last word on the lab object", "above": str(getattr(w0, "__qualname__", type(w0).__name__))[:60]}


def executor_class():
    ex_mod = next((m for k, m in list(sys.modules.items()) if k.endswith("chemlab_embodied.executor") and m is not None), None)
    for v in (vars(ex_mod).values() if ex_mod is not None else ()):
        if isinstance(v, type) and "where" in vars(v) and "_candidate_targets" in vars(v):
            return v
    return None


def install(cls=None) -> dict:
    """Called when a body takes a scene over, after host2's own where filter (rua/host2/scene.py).  Off: nothing is touched.  Idempotent."""
    if not on():
        return {"rides": "off"}
    cls = cls or executor_class()
    if cls is None:
        return {"rides": "no executor.where in this build"}
    w0 = vars(cls)["where"]
    if getattr(w0, "_rides", False):
        return {"rides": "already"}
    cls.where = wrap(w0)
    STATE["installed"] = True
    return {"rides": "on", "numbers": {"side_mm": 1e3 * SIDE_M, "up_mm": 1e3 * UP_M, "lean_deg": LEAN_DEG}}


def uninstall(cls=None) -> bool:
    cls = cls or executor_class()
    w = vars(cls).get("where") if cls is not None else None
    if w is None or not getattr(w, "_rides", False):
        return False
    cls.where = w._rides_orig
    STATE["installed"] = False
    return True
