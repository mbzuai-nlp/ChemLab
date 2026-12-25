"""HOST2_CAP_REAL_THREAD=1: the thread itself while a cap is being screwed on, one rule for every threaded closure.
(the project named it HOST2_CAP_THREAD; that is an earlier check's switch for the count zone, cap_thread.py, so this one has a name of its own.)

What was wrong (last section; row HOST2_CAP_FIT).  With a hand on a partly screwed cap the lab has no thread: below the 180 deg of HOST2_CAP_HOLD its joint is off and only
clamps._thread_stop is left, a floor that sets a sunk cap back on the axis with the tilt it has.  Nothing holds tilt or lift; as shipped, the overlap of the cap's wall and the glass ring did it by
jamming.  Hand open, the joint holds tilt and lift but turns without friction.  And every thread starts 5 mm over its seat, whatever its pitch.

What a real thread does, and what this rule does with the lab's own parts (its joint eb_cap_joint, its friction drive, its thread height):
  1. Before engagement nothing holds the cap: as before (the lab's floor).
  2. From the first engagement on - the lab's own "caught" (clamps.CAP_THREAD_ENGAGE_RAD screwed on, 0.05 rad) - the thread has the cap IN THE HAND too, if the cap is where a thread could have it: no more than the lab's own 2 mm over
     its thread height (the lab's number for a cap no hand has), no further off the axis than the thread is deep (SIDE_M) and no more tilted than the skirt's clearance on the neck lets it be (tilt_bound_deg; never more than the 5 deg at which
     HOST2_CAP_HOLD takes a cap today, and that alone where the lab's numbers give no neck).  A cap set on askew is not taken: it stays on the
     floor and can be lost as before.  Once taken it is held (the joint: no lift, no tilt - see "not yet") until it is turned back to less than that; the cap is taken at the height it has and
     led down at cap_thread.DOWN_M_S, no jump.
  3. The height follows the turn by the pitch: the thread starts lift = pitch x turns over the seat (the closure's own lift_at_detach_m, labware_index.json), not the lab's 5 mm for every
     kind: ScrewCapCfg.thread_start_m is that number for the episode (the lab's floor, its joint's anchor, its own write of a cap no hand has, and the count zone all read it), and the lab's
     again after it (the lab's helper, which runs without a session, sees its own 5 mm).  A cap that is partly on when an episode begins or ends moves by the difference.
  4. Friction keeps the cap where it was turned to: cap_thread.Row.rubs, the joint's own drive with HOST2_CAP_STAYS' number (no new one), while the thread has the cap and no hand grips
     it - with this switch on whether HOST2_CAP_STAYS is set or not.  In the grip there is none: a loose thread rubs with the cap's own weight (a 3 g cap, 9 mm: about 0.0001 N m), far
     under what the joint's drive can give, and the turn is the hand's.
With it on HOST2_CAP_HOLD does nothing for these caps (the same joint, from the first engagement instead of 180 deg).  The count is not touched (cap_true.py).
Not yet (needs a simulator, 12-23 none): the joint holds tilt and lift at 0, tighter than a thread's clearance (a joint with limits, authored at spawn, is the next step); the count zone and
the hand's reach with the lower thread start.  The sentence the model is told: words(), through cap_thread.hold_words.  A lid without a thread (cell_lid.py), a push-on cap and a closure without pitch data: untouched.
Not this rule's, and left: the lab itself sets a cap that NO hand has upright on the axis when it is within its zone of the mouth (caps.py, r20: 12 mm, 20 deg), also one let go askew; unscrewing,
a cap stays at its seat's height until it lets go (the lab writes it onto the seat); the part of a turn a real cap turns free until the thread starts meet (the lab's count has no such angle).
2 = 1 and the count too: turned where no thread could have it (off the axis, askew) a cap counts nothing until the thread has it - an askew cap crosses, it is not closed by the count
(with HOST2_CAP_TRUE_TURN, whose count it gates; a stricter judge: the project decides).  0 = as before."""
from __future__ import annotations

import math
import os
import sys

ENV = "HOST2_CAP_REAL_THREAD"
SIDE_M = 0.00107         # thread depth (T - E) / 2 of the 400 finishes (GPI glass numbers, eBottles: "The difference between the E and T dimensions divided by two determines the thread depth")
ROOM_M = {"wheaton_scint_vial_20ml_986546": 0.00023, "chemglass_cg4907_02_voa_vial_40ml": 0.00019,     # radial room cap / glass, cited (WHEATON WCG_007 closure T; GPI glass T)
          "agilent_hs_vial_20ml": 0.00030}                                                             # .. ESTIMATED, the number cap_fit.py builds this cap with (no maker's number found)
ROOM_DEFAULT_M = 0.00021                                                                              # .. for the others: the mean of the two cited ones (ESTIMATED)
LEAN_MOST_DEG = 5.0      # cap_thread.LINE_DEG: no new number
RISE_M = 0.002           # clamps._thread_engaged: a cap no hand has is on its thread up to this far over its thread height ("along < rest + 0.002"): the same in the hand
ENGAGE_RAD = 0.05        # the lab's own number for a caught thread, when clamps is not there to give it
_ROWS: dict = {}         # id(ScrewCap) -> State, for the episode
_CFGS: dict = {}         # id(its ScrewCapCfg) -> the same State


def on() -> bool:
    return os.environ.get(ENV, "0") not in ("", "0")


def meant(kind) -> bool:
    """1, 2: every threaded closure; else the kinds of vessel named, with commas (agilent_vial_2ml_screw)"""
    v = os.environ.get(ENV, "0")
    k = str(kind)                                              # the room's own list says "labware.agilent_vial_2ml_screw"; the other settings name a kind without that word
    return v in ("1", "2") or k in v.split(",") or k.split(".", 1)[-1] in v.split(",")


def counts_too() -> bool:
    """2: a cap the thread could not have counts no turn either"""
    return os.environ.get(ENV, "0") == "2"


def crossed(sem, e: int) -> bool:
    """With the value 2: this cap is being turned where no thread could have it (off the axis by more than the thread's depth, or leaning more than its room lets it) and the thread does not
    hold it yet: the turn counts nothing (cap_true.Row.angle), as higher than the thread reaches counts nothing.  A cap the thread holds is not judged again."""
    st = _ROWS.get(id(sem)) if counts_too() else None
    if st is None or st.z is not None or bool(sem.on[e]):
        return False
    from . import cap_thread as CT

    _up, side, tilt = CT.line(sem, e)
    return side > SIDE_M or tilt > tilt_bound_deg(st.th, 1.0 - min(1.0, max(0.0, -float(sem.twist[e])) / max(float(sem.cfg.screw_rad), 1e-6)))


class Thread:
    """One closure's thread: m of lift over its whole turn, turns, m of the neck inside the cap when it is on, m of radial room."""
    __slots__ = ("lift_m", "turns", "pitch_m", "neck_m", "room_m", "kind")

    def __init__(self, lift_m, turns, pitch_m, neck_m, room_m, kind=""):
        self.lift_m, self.turns, self.pitch_m, self.neck_m, self.room_m, self.kind = lift_m, turns, pitch_m, neck_m, room_m, kind


def thread_of(spec, kind="") -> Thread | None:
    """The thread of a labware_index.json row; None: no closure, a push-on / snap cap, or no pitch data (the lab as before)."""
    c = (spec or {}).get("closure") or {}
    if not c or c.get("type") == "snap_cap" or not c.get("unscrew_rad") or not c.get("pitch_m"):
        return None
    turns = float(c["unscrew_rad"]) / (2 * math.pi)
    lift = float(c.get("lift_at_detach_m") or float(c["pitch_m"]) * turns)
    seat, mouth = (spec or {}).get("cap_seat_m"), (spec or {}).get("mouth_height_m")
    neck = float(mouth) - float(seat[2]) if seat and mouth else None
    if lift <= 0:
        return None
    if neck is not None and lift >= neck:
        neck = None                                                  # the cap's seat is not its skirt's rim here: no lean bound from these numbers
    k = kind.split(".", 1)[-1]
    return Thread(lift, turns, float(c["pitch_m"]), neck, ROOM_M.get(k, ROOM_DEFAULT_M), k)


def tilt_bound_deg(th: Thread, left: float) -> float:
    """deg a cap can lean on its neck with `left` (1 .. 0) of its turn still to go: the room on both sides over the part of the neck that is inside the skirt, never more than LEAN_MOST_DEG;
    that alone where the lab's numbers give no neck (no seat / mouth, or a seat that is not the skirt's rim)."""
    if th.neck_m is None:
        return LEAN_MOST_DEG
    inside = th.neck_m - th.lift_m * max(0.0, min(1.0, left))
    return min(LEAN_MOST_DEG, math.degrees(math.atan2(2 * th.room_m, inside)))


def engage_rad() -> float:
    return float(getattr(sys.modules.get("matterix_tasks.chemlab_embodied.clamps"), "CAP_THREAD_ENGAGE_RAD", ENGAGE_RAD))


def takes(th: Thread, turn_rad: float, screw_rad: float, up_m: float, side_m: float, tilt_deg: float, rest_m: float) -> bool:
    """A thread could have this cap: screwed on past the first engagement, at its thread height (rest_m, the lab's, + the lab's own RISE_M), its axis within the thread's depth, leaning no more
    than its room lets it."""
    if turn_rad < engage_rad() - 1e-6 or up_m >= rest_m + RISE_M or side_m > SIDE_M:
        return False
    return tilt_deg <= tilt_bound_deg(th, 1.0 - min(1.0, turn_rad / max(screw_rad, 1e-6)))


class State:
    __slots__ = ("th", "start_was", "z")

    def __init__(self, th, start_was):
        self.th, self.start_was, self.z = th, start_was, None


def own_start(kind) -> bool:
    """HOST2_CAP_REAL_THREAD_START: False for the kinds named there (NAME,NAME; 1: all): their loose cap stands on the thread start where the lab has it (5 mm over the seat), not at the
    closure's own lift (2 mm).  The 20 mL headspace cap at 2 mm: the hand has to bring it 3 mm deeper over the glass before a turn, and there cap or finger ends met the glass in 9 of 12 plays
    (0 of 12 at 5 mm); the vial leaned 3 deg and the cap 6 to 51.  The thread's hold is the same.  Default 0: every kind its own lift, as before."""
    v = os.environ.get("HOST2_CAP_REAL_THREAD_START", "0")
    return not (v == "1" or str(kind).split(".")[-1] in v.split(","))


def _kind(inner, n):
    try:
        return inner.scene.assets[n]
    except Exception:  # noqa: BLE001 - not in the lab's table
        return None


def prepare(inner, n, sem):
    """Before the episode's Row is made: this cap's thread from the lab's table; its thread start becomes its own lift.  None: not a threaded closure with data, nothing changed."""
    if not on() or not meant(_kind(inner, n)):
        was = sem.__dict__.pop("_real_thread_was", None)                                    # an episode with the rule that ended without its restore, then one without the rule
        if was is not None:                                                                 # in the same simulator: the lab's own number back before anything reads it (never there
            _ROWS.pop(id(sem), None)                                                        # when the switch was never on)
            _CFGS.pop(id(sem.cfg), None)
            sem.cfg.thread_start_m = was
        return None
    X = sys.modules.get("matterix_tasks.chemlab_embodied.crosswalk")
    try:
        kind = _kind(inner, n)
        th = thread_of(X.labware_index().get(kind), str(kind))
    except Exception:  # noqa: BLE001 - no table, not in it: the lab as before
        th = None
    if th is None:
        return None
    was = sem.__dict__.setdefault("_real_thread_was", float(sem.cfg.thread_start_m))       # the lab's own, kept once: an episode that ended without its restore cannot lose it
    st = State(th, was)
    sem.cfg.thread_start_m = th.lift_m if own_start(kind) else was
    _ROWS[id(sem)] = _CFGS[id(sem.cfg)] = st
    return st


def restore(sem) -> None:
    st = _ROWS.pop(id(sem), None)
    if st is not None:
        _CFGS.pop(id(sem.cfg), None)
        sem.cfg.thread_start_m = st.start_was
        sem.__dict__.pop("_real_thread_was", None)


def hold(r, eng, rest):
    """The lab's (engaged, height) of the thread joint before a physics step (r: cap_thread.Row), with a cap the thread has kept in the hand too."""
    import torch

    from . import cap_thread as CT

    st, s, e = _ROWS.get(id(r.sem)), r.sem, r.e
    if st is None:
        return eng, rest
    turn = -float(s.twist[e]) - r.back
    if bool(s.on[e]) or bool(s._blocked[e]) or turn < engage_rad() - 1e-6:
        st.z = None
        return eng, rest
    z = float(rest[e])
    if st.z is None:
        if bool(eng[e]):                                   # no hand has it: the lab's own joint does
            st.z = z
            return eng, rest
        up, side, tilt = CT.line(s, e)
        if not takes(st.th, turn, float(s.cfg.screw_rad), up, side, tilt, z):
            return eng, rest
        st.z = max(up, z)
    else:
        st.z = max(z, st.z - CT.DOWN_M_S * float(r.ch.dt))
    with torch.inference_mode():
        eng, rest = eng.clone(), rest.clone()
        eng[e], rest[e] = True, st.z
        s._eb_thr_eng = eng.clone()
    return eng, rest


def words(cfg) -> str:
    """The fact of this rule for the cap whose rule has these settings (ScrewCapCfg), for the cap's thread lines; '' when the rule does not have this cap (off, no thread, no numbers)."""
    st = _CFGS.get(id(cfg)) if on() else None
    if st is None:
        return ""
    n = lambda x: f"{x:.1f}" if x < 2.0 else f"{x:.0f}"                                    # 1.4 and 1.1 deg are not both "1 deg"
    a, b = n(tilt_bound_deg(st.th, 1.0)), n(tilt_bound_deg(st.th, 0.1))                    # the rule asks the lean of the turn the cap has now: told at the thread's start and near the seat
    return (f"From its first engagement ({math.degrees(engage_rad()):.0f} deg screwed on) the thread holds the cap, in the hand or not, if the cap is then on the thread within {1e3 * SIDE_M:.0f} mm of the "
            f"mouth's axis and leans less than {a} deg{'' if a == b else f' ({b} near its seat)'}: it cannot be lifted off or tilted until it is turned back to less than that. A cap set on askew is not held. ")


def plan() -> dict:
    """What this switch needs from a driver: nothing (read in the host only)."""
    return {}
