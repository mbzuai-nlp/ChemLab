"""The action contract of the two-handed bodies: what one action is, for every body that has two arms with finger hands,
a torso it can raise / lean / turn, and a base (today: unitree_g1d_dex3, unitree_h2plus).  Standard library only.

One contract for all such bodies, so a program written for one reads the same on the other; what differs between bodies (hand
shapes, ranges, which posture axes exist) is in the body's Spec (rua/bodies/<body>/spec.py) and validate_action checks against it.
The one-arm gripper body keeps its own contract (rua/api.py); nothing here is shared with it except the plain helpers' behaviour.

Frame: every xyz is in the ACTION FRAME = x forward, y to the robot's left, z up, metres, origin ON THE FLOOR under the body's
reference point (Spec.frame_origin says which), at the time of the action.  It moves and turns with the base, not with the torso.

Controls (one action = one primitive):
  move      one hand's grasp point to a pose, at the body's own speed or at speed_m_s (a slow approach meets things gently).  "use": "arm" (that arm's joints only) | "whole" (default: the torso axes may help;
            the other hand then stays where it is in the world when it holds something, and goes with the torso when it is empty)
  move_both both hands' grasp points to poses at the same time (a carry with two hands; holding with one while the other works is
            two move actions)
  hand      a hand's fingers: a named shape and how far it is closed
  fingers   a hand's finger joints directly (for what the named shapes do not cover)
  posture   the torso: height, lean (forward), turn (about the vertical), side (lean sideways) - the axes the body has
  tuck      one arm or both to the body's carry pose (what base asks for), the fingers keeping their command so a held thing
            stays held; the body chooses a path that first lifts the hand clear of what is under it
  base      the whole robot to a place on a station's robot line
  press     push on a small face with one fingertip (orientation of the hand optional; without it the body picks one)
  turn      turn one hand about a line (caps, knobs, handwheels, tilting what it holds)
  actuate   the held tool's own mechanism (symbolic while the body's Spec says so)
  circle    (HOST2_CIRCLE=1) one hand round a level circle in one motion, turned as it is (rua/bodies/_twohand/circle.py)
  hold      let physics run with every target held
  done      the step is complete
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

CONTROLS = ("move", "move_both", "hand", "fingers", "posture", "tuck", "base", "press", "turn", "actuate", "hold", "done")
HANDS = ("left", "right")
TUCK_HANDS = ("both", "left", "right")
MOVE_USE = ("whole", "arm")
MOVE_PATHS = ("around", "straight")
ACTUATE_ACTIONS = ("draw", "release")
POSTURE_AXES = ("height_m", "lean_deg", "turn_deg", "side_deg")

ANGLE_BOUNDS = {"yaw_deg": (-360.0, 360.0), "pitch_deg": (-180.0, 180.0), "roll_deg": (-180.0, 180.0)}
MOVE_STEPS_DEFAULT, MOVE_STEPS_MAX = 2400, 2400      # 12-22 (eyes): left out = the motion runs to its end (was 240, 600: an ordinary reach was cut)
HOLD_STEPS_MAX = 300
PRESS_DEPTH_MAX_M, PRESS_DEPTH_DEFAULT_M = 0.03, 0.012
PRESS_STANDOFF_RANGE_M, PRESS_STANDOFF_DEFAULT_M = (0.005, 0.10), 0.03
PRESS_HOLD_MAX_S = 5.0
TURN_ANGLE_MAX_DEG = 360.0
TURN_REGRIP_MAX_DEG = 1080.0            # with regrip: the sum over the grips
TURN_SPEED_DEFAULT_DEGS, TURN_SPEED_RANGE_DEGS = 30.0, (2.0, 90.0)
TURN_STEPS_DEFAULT, TURN_STEPS_MAX = 2400, 2400      # as above (was 600, 1200)
U_SANITY_M = 1000.0
NOTE_MAX_CHARS = 300

OUTCOME_STATUSES = ("reached", "stopped", "refused", "contact", "no_contact", "done", "diverged")
STOP_REASONS = ("step_cap", "no_progress", "contact", "joint_limit", "balance", "load", "grip_lost", "goal_inside", "in_the_way")
REFUSE_REASONS = ("IK_UNREACHABLE", "ARMS_NOT_CLEAR", "OUT_OF_RANGE", "UNKNOWN_STATION", "EPISODE_CAP", "HAND_NOT_FREE",
                  "WOULD_TIP", "NO_TOOL_PLAN", "NOT_GRIPPING")

FIELDS = {
    "move": {"hand", "xyz", "quat_xyzw", "yaw_deg", "pitch_deg", "roll_deg", "use", "max_steps", "speed_m_s", "push_n", "path"},
    "move_both": {"left", "right", "max_steps", "speed_m_s", "push_n", "path"},
    "hand": {"hand", "shape", "value"},
    "fingers": {"hand", "q"},
    "posture": set(POSTURE_AXES) | {"keep_hands"},
    "tuck": {"hand", "path"},
    "base": {"station", "u_m", "v_m", "yaw_deg"},
    "press": {"hand", "xyz", "axis", "depth_m", "force_n", "standoff_m", "hold_s", "finger", "quat_xyzw", "yaw_deg", "pitch_deg", "roll_deg"},
    "turn": {"hand", "axis", "angle_deg", "center", "speed_deg_s", "max_steps", "push_n", "regrip"},
    "actuate": {"hand", "tool", "action"},
    "hold": {"steps"},
    "done": set(),
}
REQUIRED = {"move": {"hand", "xyz"}, "move_both": {"left", "right"}, "hand": {"hand", "shape"}, "fingers": {"hand", "q"},
            "posture": set(), "tuck": set(), "base": {"station", "u_m"}, "press": {"hand", "xyz", "axis"}, "turn": {"hand", "axis", "angle_deg"},
            "actuate": {"hand", "tool", "action"}, "hold": {"steps"}, "done": set()}
if os.environ.get("HOST2_BASE_KEEP", "0") == "1":        # (read by the host and by the driver at their start): the hands stay where they are in the room while the base moves
    FIELDS["base"] = FIELDS["base"] | {"keep_hands"}
MOVE_OPEN = os.environ.get("HOST2_MOVE_OPEN", "0") == "1"  # (read by the driver at its start): move takes shape and value; the driver makes it hand() and then move() (step_session.py), no body sees them
if MOVE_OPEN:
    FIELDS["move"] = FIELDS["move"] | {"shape", "value"}
if os.environ.get("HOST2_CIRCLE", "0") == "1":        # one control more (0: this file stays the standard library's only)
    from rua.bodies._twohand import circle as _CI
    CONTROLS = CONTROLS[:-3] + ("circle",) + CONTROLS[-3:]
    FIELDS["circle"], REQUIRED["circle"] = _CI.fields(), {"hand", "radius_m"}
POSE_FIELDS = {"xyz", "quat_xyzw", "yaw_deg", "pitch_deg", "roll_deg"}       # one hand's target inside move_both


class ContractError(ValueError):
    """The action breaks the contract (the program's fault; nothing reaches physics)."""


@dataclass(frozen=True)
class Spec:
    """What of the contract depends on the body.  Every number is the body's own (its model file or a measurement of it in the
    simulator; rua/bodies/<body>/spec.py says where each comes from)."""
    name: str
    frame_origin: str                       # where on the body the action frame's origin lies above the floor
    xyz_bounds: tuple                       # ((x lo, hi), (y lo, hi), (z lo, hi)) sanity bounds of any xyz, not reachability
    grasp_point: dict                       # {"left": {"link", "xyz"}, "right": {...}}: the point a hand's xyz means
    shapes: dict                            # shape name -> {"what": plain words, "aperture_max_m": float | None (no aperture)}
    finger_joints: dict                     # {"left": {joint: (lo, hi)}, "right": {...}} rad
    fingertips: tuple                       # finger names a press can use; the first is the default
    posture: dict                           # axis (POSTURE_AXES) -> (lo, hi); an axis the body lacks is absent
    press_force_range_n: tuple              # (lo, hi)
    press_force_default_n: float
    base_v_range_m: tuple                   # the base's distance from a station's front line, (lo, hi)
    base_v_default_m: float
    base_yaw: bool                          # the base control takes yaw_deg
    actuate_symbolic: bool = True
    move_speed_range_m_s: tuple = ()        # (lo, hi) of the optional speed_m_s of move / move_both; empty: the body takes no speed
    push_range_n: tuple = ()                # (lo, hi) of the optional push_n of move / move_both / turn; empty: the body takes none
    turn_regrip: bool = False               # turn takes regrip=True: beyond one grip's reach the hand opens, swings back and grips again
    notes: dict = field(default_factory=dict)


def _real(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and -1e300 < v < 1e300        # (10**400 is no float: isfinite raised)


# what a number that is often given as something else stands for, said when it is out of its range (12-22: 215 of 1058 argument errors
# of run1's rounds 5-9 were a v_m of 0 or below, meant as a step)
STANDS_FOR = {"v_m": "it is where the robot stands, the distance of its front from the station's front line, not a step; larger = further back",
              "height_m": "it is the body's own height setting, not a height above the floor"}


def _as_told(v, lo, hi, also=()):
    """(HOST2_LIMIT_WORDS=1; 0 = as before): a limit is told rounded ("[0, 1.5708]" for pi/2), so the number told was refused with a message that names it as allowed
    (fingers, 1.5708).  A number between a limit and that limit as told is the limit itself; any other number stays as it is.  also: other forms it is told in."""
    if os.environ.get("HOST2_LIMIT_WORDS", "0") != "1" or not _real(v):
        return v
    top, low = (f(float(format(x, k)) for k in ("g", *also)) for f, x in ((max, hi), (min, lo)))
    return hi if hi < v <= top else lo if low <= v < lo else v


def _num(name, v, lo, hi) -> float:
    v = _as_told(v, lo, hi)
    if not _real(v) or not lo - 1e-9 <= v <= hi + 1e-9:
        raise ContractError(f"{name} must be a number in [{lo:g}, {hi:g}], got {v!r}" + (f": {STANDS_FOR[name]}" if name in STANDS_FOR else ""))
    return float(v)


def _int(name, v, lo, hi) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ContractError(f"{name} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


def _xyz(name, v, bounds) -> list:
    if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(_real(c) for c in v):
        raise ContractError(f"{name} must be 3 finite numbers, got {v!r}")
    v = [_as_told(c, lo, hi) for c, (lo, hi) in zip(v, bounds)]
    for c, (lo, hi), ax in zip(v, bounds, "xyz"):
        if not lo <= c <= hi:
            raise ContractError(f"{name}.{ax} = {c:g} is outside [{lo:g}, {hi:g}] (action frame, metres)")
    return [float(c) for c in v]


def _unit(name, v) -> list:
    if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(_real(c) for c in v):
        raise ContractError(f"{name} must be 3 finite numbers, got {v!r}")
    n = math.sqrt(sum(float(c) ** 2 for c in v))
    if n < 1e-6:
        raise ContractError(f"{name} must not be zero")
    return [float(c) / n for c in v]


def _speed(a: dict, out: dict, spec) -> None:
    """The optional speed of a move: the grasp point's top speed on the way (the body's own speed when left out)."""
    if a.get("speed_m_s") is None:
        return
    if not spec.move_speed_range_m_s:
        raise ContractError("this body's move does not take speed_m_s")
    out["speed_m_s"] = _num("speed_m_s", a["speed_m_s"], *spec.move_speed_range_m_s)


def _push(a: dict, out: dict, spec) -> None:
    """The optional push_n of a motion whose contact is wanted (a door pulled by its handle, a sash lifted, a leaf swung): how hard the
    acting arm may push.  While the outside force on it has changed by more than this the motion waits, and when that lasts it ends with
    reason contact.  Left out: the body's own contact level, at the first touch.  Every other link keeps the body's own level."""
    if a.get("push_n") is None:
        return
    if not spec.push_range_n:
        raise ContractError("this body's motions do not take push_n")
    out["push_n"] = _num("push_n", a["push_n"], *spec.push_range_n)


def _path(a: dict, out: dict) -> None:
    """The optional path of a move / move_both / tuck: left out or 'around', a body that knows the room's shapes goes around what stands in
    the straight way (rua/bodies/_twohand/around.py); 'straight': nothing is looked for, the hand goes straight until it meets something."""
    if a.get("path") is None:
        return
    if a["path"] not in MOVE_PATHS:
        raise ContractError(f"path must be one of {list(MOVE_PATHS)}, got {a['path']!r}")
    out["path"] = a["path"]


def _hand(v) -> str:
    if v not in HANDS:
        raise ContractError(f"hand must be one of {list(HANDS)}, got {v!r}")
    return v


def _orientation(a: dict, out: dict) -> None:
    """quat_xyzw OR yaw_deg / pitch_deg / roll_deg OR neither (keep the hand's orientation)."""
    angles = [k for k in ("yaw_deg", "pitch_deg", "roll_deg") if a.get(k) is not None]
    if a.get("quat_xyzw") is not None:
        if angles:
            raise ContractError("give quat_xyzw or yaw_deg/pitch_deg/roll_deg, not both")
        q = a["quat_xyzw"]
        if not isinstance(q, (list, tuple)) or len(q) != 4 or not all(_real(c) for c in q):
            raise ContractError(f"quat_xyzw must be 4 finite numbers, got {q!r}")
        n = math.sqrt(sum(float(c) ** 2 for c in q))
        if abs(n - 1.0) > 0.05:
            raise ContractError(f"quat_xyzw must be a unit quaternion (norm {n:.3f})")
        out["quat_xyzw"] = [float(c) / n for c in q]
    elif angles:
        for k in ("yaw_deg", "pitch_deg", "roll_deg"):
            out[k] = _num(k, a.get(k) if a.get(k) is not None else 0.0, *ANGLE_BOUNDS[k])


def _pose(name: str, a, spec: Spec) -> dict:
    if not isinstance(a, dict):
        raise ContractError(f"{name} must be a dict with xyz and an optional orientation, got {type(a).__name__}")
    extra = set(a) - POSE_FIELDS
    if extra:
        raise ContractError(f"{name} does not take {sorted(extra)} (fields: {sorted(POSE_FIELDS)})")
    if a.get("xyz") is None:
        raise ContractError(f"{name} needs xyz")
    out = {"xyz": _xyz(f"{name}.xyz", a["xyz"], spec.xyz_bounds)}
    _orientation(a, out)
    return out


def validate_action(action: dict, spec: Spec) -> dict:
    """The action as a clean dict (floats, defaults filled, 'note' always present) or ContractError.  The host and the session
    both call this with the running body's Spec; nothing reaches physics without it."""
    if not isinstance(action, dict):
        raise ContractError(f"an action must be a dict, got {type(action).__name__}")
    c = action.get("control")
    if c not in CONTROLS:
        raise ContractError(f"control must be one of {list(CONTROLS)}, got {c!r}")
    extra = set(action) - FIELDS[c] - {"control", "note"}
    if extra:
        raise ContractError(f"{c} does not take {sorted(extra)} (fields: {sorted(FIELDS[c])})")
    missing = REQUIRED[c] - {k for k in action if action[k] is not None}
    if missing:
        raise ContractError(f"{c} needs {sorted(missing)}")
    note = action.get("note", "")
    if not isinstance(note, str):
        raise ContractError("note must be a string")
    a, out = action, {"control": c, "note": note[:NOTE_MAX_CHARS]}
    if c == "move":
        if a.get("shape") is not None or a.get("value") is not None:
            raise ContractError("a move sent to the body sets no hand shape: that is a hand action before it")
        out["hand"] = _hand(a["hand"])
        out["xyz"] = _xyz("xyz", a["xyz"], spec.xyz_bounds)
        _orientation(a, out)
        use = a.get("use") or "whole"
        if use not in MOVE_USE:
            raise ContractError(f"use must be one of {list(MOVE_USE)}, got {use!r}")
        out["use"] = use
        out["max_steps"] = _int("max_steps", a.get("max_steps", MOVE_STEPS_DEFAULT), 1, MOVE_STEPS_MAX)
        _speed(a, out, spec)
        _push(a, out, spec)
        _path(a, out)
    elif c == "move_both":
        out["left"], out["right"] = _pose("left", a["left"], spec), _pose("right", a["right"], spec)
        out["max_steps"] = _int("max_steps", a.get("max_steps", MOVE_STEPS_DEFAULT), 1, MOVE_STEPS_MAX)
        _speed(a, out, spec)
        _push(a, out, spec)
        _path(a, out)
    elif c == "hand":
        out["hand"] = _hand(a["hand"])
        if not isinstance(a["shape"], str) or a["shape"] not in spec.shapes:      # 12-22: a list as shape was a host failure: the verb deleted, the room opened anew
            raise ContractError(f"shape must be one of {sorted(spec.shapes)} on this body, got {a['shape']!r}")
        out["shape"] = a["shape"]
        has_aperture = spec.shapes[a["shape"]].get("aperture_max_m") is not None
        if a.get("value") is not None:
            if not has_aperture:
                raise ContractError(f"shape {a['shape']!r} has no opening to set: leave value out")
            out["value"] = _num("value", a["value"], -1.0, 1.0)
        elif has_aperture:
            out["value"] = 1.0                                   # a shape with an opening starts fully open
    elif c == "fingers":
        out["hand"] = _hand(a["hand"])
        lim = spec.finger_joints[out["hand"]]
        if not isinstance(a["q"], dict) or not a["q"]:
            raise ContractError("q must be a dict {finger joint name: angle in rad} with at least one joint")
        q = {}
        for j, v in a["q"].items():
            if j not in lim:                                     # 12-22: the short name the short manuals use ('thumb_0', 'index_PIP') = the one joint of this hand it fits
                full = [n for n in lim if n.removesuffix("_joint").endswith(f"_{j}")]
                j = full[0] if len(full) == 1 else j
            if j not in lim:
                raise ContractError(f"{j!r} is not a finger joint of the {out['hand']} hand (joints: {sorted(lim)})")
            q[j] = _num(f"q[{j}]", _as_told(v, *lim[j], also=(".3f",)), *lim[j])          # (the long manual tells them with three places)
        out["q"] = q
    elif c == "posture":
        given = [k for k in POSTURE_AXES if a.get(k) is not None]
        if not given:
            raise ContractError(f"posture needs at least one of {[k for k in POSTURE_AXES if k in spec.posture]}")
        for k in given:
            if k not in spec.posture:
                raise ContractError(f"this body has no posture axis {k} (it has: {sorted(spec.posture)})")
            out[k] = _num(k, a[k], *spec.posture[k])
        kh = a.get("keep_hands", False)
        if not isinstance(kh, bool) and kh not in ("left", "right"):        # one hand alone
            raise ContractError("keep_hands must be true, false, 'left' or 'right'")
        out["keep_hands"] = kh
    elif c == "tuck":
        h = a.get("hand") or "both"
        if h not in TUCK_HANDS:
            raise ContractError(f"hand must be one of {list(TUCK_HANDS)}, got {h!r}")
        out["hand"] = h
        _path(a, out)
    elif c == "base":
        if not isinstance(a["station"], str) or not a["station"]:
            raise ContractError("station must be a station name (obs['base']['stations'])")
        out["station"] = a["station"]
        out["u_m"] = _num("u_m", a["u_m"], -U_SANITY_M, U_SANITY_M)
        if a.get("v_m") is not None:
            out["v_m"] = _num("v_m", a["v_m"], *spec.base_v_range_m)
        if a.get("yaw_deg") is not None:
            if not spec.base_yaw:
                raise ContractError("this body's base control does not take yaw_deg")
            out["yaw_deg"] = _num("yaw_deg", a["yaw_deg"], -180.0, 180.0)
        if a.get("keep_hands"):
            if a["keep_hands"] not in (True, "left", "right"):
                raise ContractError("keep_hands must be true, false, 'left' or 'right'")
            out["keep_hands"] = a["keep_hands"]
    elif c == "press":
        out["hand"] = _hand(a["hand"])
        out["xyz"] = _xyz("xyz", a["xyz"], spec.xyz_bounds)
        out["axis"] = _unit("axis", a["axis"])
        out["depth_m"] = _num("depth_m", a.get("depth_m", PRESS_DEPTH_DEFAULT_M), 1e-4, PRESS_DEPTH_MAX_M)
        out["force_n"] = _num("force_n", a.get("force_n", spec.press_force_default_n), *spec.press_force_range_n)
        out["standoff_m"] = _num("standoff_m", a.get("standoff_m", PRESS_STANDOFF_DEFAULT_M), *PRESS_STANDOFF_RANGE_M)
        if a.get("hold_s") is not None:
            out["hold_s"] = _num("hold_s", a["hold_s"], 0.0, PRESS_HOLD_MAX_S)
        f = a.get("finger") or spec.fingertips[0]
        if f not in spec.fingertips:
            raise ContractError(f"finger must be one of {list(spec.fingertips)} on this body, got {f!r}")
        out["finger"] = f
        _orientation(a, out)
    elif c == "turn":
        out["hand"] = _hand(a["hand"])
        out["axis"] = _unit("axis", a["axis"])
        if a.get("regrip") not in (None, True, False):
            raise ContractError(f"regrip must be True or False, got {a['regrip']!r}")
        if a.get("regrip"):
            if not spec.turn_regrip:
                raise ContractError("this body's turn does not take regrip")
            out["regrip"] = True
        most = TURN_REGRIP_MAX_DEG if out.get("regrip") else TURN_ANGLE_MAX_DEG
        out["angle_deg"] = _num("angle_deg", a["angle_deg"], -most, most)
        if a.get("center") is not None:
            out["center"] = _xyz("center", a["center"], spec.xyz_bounds)
        out["speed_deg_s"] = _num("speed_deg_s", a.get("speed_deg_s", TURN_SPEED_DEFAULT_DEGS), *TURN_SPEED_RANGE_DEGS)
        out["max_steps"] = _int("max_steps", a.get("max_steps", TURN_STEPS_DEFAULT), 1, TURN_STEPS_MAX)
        _push(a, out, spec)
    elif c == "circle":
        out["hand"] = _hand(a["hand"])
        _CI.check(a, out, _num, _int, spec, ContractError)
        _speed(a, out, spec)
    elif c == "actuate":
        out["hand"] = _hand(a["hand"])
        if not isinstance(a["tool"], str) or not a["tool"]:
            raise ContractError("tool must be the tool's name (a string)")
        if a["action"] not in ACTUATE_ACTIONS:
            raise ContractError(f"action must be one of {list(ACTUATE_ACTIONS)}, got {a['action']!r}")
        out["tool"], out["action"] = a["tool"][:80], a["action"]
    elif c == "hold":
        out["steps"] = _int("steps", a["steps"], 1, HOLD_STEPS_MAX)
    return out


def aperture_m(spec: Spec, shape: str, value: float):
    """The opening a hand command asks for: None for 'close until contact' (value -1) and for a shape without an opening."""
    amax = spec.shapes[shape].get("aperture_max_m")
    if amax is None or value <= -1.0 + 1e-9:
        return None
    return (float(value) + 1.0) / 2.0 * float(amax)
