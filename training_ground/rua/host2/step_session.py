"""The model-facing step session of the two-handed bodies (12-19; ported from the parked one-arm session,
rua/evolve/session.py + react.py in the parking folder _parked/, README.txt there).  Nothing here names a robot: the callable controls, their arguments and
the system text are built from what the acting body's host serves - the controls of the two-handed contract (rua/bodies/_twohand/
contract.py: CONTROLS, FIELDS, REQUIRED, the meaning lines of its module text), the body's Spec numbers (/rua/info) and the body's
manual (/rua/x/manual = rua/host2/manual.py: the body's card + the step class's pack).

One StepSession = one step of an open episode on a host2 host (opened by /rua/reset at a task's first step, or continued by
/rua/next): the model writes one ```python block per turn; it runs in a persistent namespace (rua/host2/sandbox.py, the parked
sandbox brought back unchanged) holding one function per control (each = one /rua/act), state(), math, np, ActionError.
Feedback per turn: printed output, the last value, the error that stopped the block, one line per robot call (what it was asked, how it
ended, what stopped or refused it), one state line in the action frame.
Caps: turns per step, primitives / state() calls per block, run time per block, run time per step; the host's own caps
(max primitives, step wall time) end the episode's step there.  A contract refusal raises ActionError (catchable); a physics
refusal / stop is a normal outcome dict (branch on r['status']).  The step's check runs at done() / a host cap, else when the
caller goes on (/rua/next) or closes: the step is judged by the scene as it then stands.

12-22: with camera pictures the session also has locate(name) and seen() - where a named thing is as the cameras see it now
(rua/host2/vision/locate.py); the number of turns the model is told is the number the run gives (turn_budget, the one place); the
system text uses the body's short manual when the host serves it (RUA_MANUAL=full: the whole one); outcomes and states print short.

model: any object with generate(contents: list[str], system: str, purpose: str) -> obj with .text (rua.vlm backends have it;
StandIn below replays given replies - for offline tests and no-model smokes only).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

from rua.bodies._twohand import contract as TC
from rua.bodies._twohand import keep_loose as KL
from rua.host2 import below_it as BI
from rua.host2 import came_shut as CS
from rua.host2 import first_text
from rua.host2 import hand_words as HW
from rua.host2 import keep_state as KS
from rua.host2 import one_word as OW
from rua.host2 import plain_message as PM
from rua.host2 import asked_goal as AG
from rua.host2 import room_loose as _RL
from rua.host2 import sandbox as SB
from rua.host2 import told_plain as TP
from rua.host2.vision import all_names as AN
from rua.host2.vision import quiet as QU
from rua.skills import _narrow_no as _NN      # (HOST2_NARROW_NO)
from rua.skills import _no_hold

TURNS = 12                                  # turns of a step when neither the caller nor the model carries a number (turn_budget)
PRIMS_PER_SNIPPET = 12
STATE_CALLS_PER_SNIPPET = 20
SNIPPET_WALL_S = 1800.0                     # a host2 primitive can take minutes of wall time (a long base move)
STEP_WALL_S = 4 * 3600.0
LOCATE_CALLS_PER_SNIPPET = 8                # locate() / seen() calls per block (each looks at the scene once)
RESULT_CHARS, REPLY_CHARS, START_CHARS = 4000, 4000, 20000
KEEP_RESULTS, OLD_CHARS = 3, 400
KEEP_REPLIES = 2                       # the newest replies stay whole in the conversation, older ones are shown by their code block
# the order positional arguments take when a control has several required fields (every REQUIRED field of the contract is listed;
# rua/tests/test_wholetask_host2.py checks it)
POSITIONAL_ORDER = ("hand", "left", "right", "station", "u_m", "xyz", "axis", "angle_deg", "radius_m", "shape", "q", "tool", "action", "steps")
HOST_INFRA = ("HOST_ERROR", "NO_EPISODE", "BUSY", "SCENE_BUILD_FAILED", "RESET_GOLD_FAILED")


def turns_by_class(text=None) -> tuple:
    """(turns of every class, {class: its own number}) from RUA_TURNS, e.g. "12,pipette=24,uncap=20,recap=20"; empty = TURNS for all (12-22: by
    hand a pipetting takes 26 to 41 robot calls and a cap 16 to 59, a press 4, and the model makes 1.3 calls a turn)."""
    every, by = TURNS, {}
    for part in str((os.environ.get("RUA_TURNS") or "") if text is None else text).replace(";", ",").split(","):
        k, eq, v = part.strip().partition("=")
        if eq:
            by[k.strip()] = int(v)
        elif k:
            every = int(k)
    return every, by


def turn_budget(turns, model, cls=None, kind=None) -> int:
    """The number of turns a step really gives, the one place it is worked out (the pilot told the model 20 and stopped after 6):
    the model's own budget (verb_calls: RUA_LOCAL_VERB_CALLS through rua/host2/wholetask.local_budgets), a smaller number the caller asks
    for; when neither asks for another number than TURNS, the one of the verb's class (turns_by_class), or, when RUA_TURNS names it, of its
    kind within the class ("recap_small=30", a cap under 25 mm; the host says which verb is one: "turns_as")."""
    own = getattr(model, "verb_calls", None)
    if (turns is None or int(turns) == TURNS) and int(own or TURNS) == TURNS:
        every, by = turns_by_class()
        return by.get(kind, by.get(cls, every))
    if turns is None or int(turns) == TURNS:                       # the callers' default: the model's budget decides
        return int(own or TURNS)
    return min(int(turns), int(own or turns))


class InfraError(RuntimeError):
    """The host could not serve a call (never the robot's or the program's fault): the step session stops, the row says infra."""


def control_meanings(doc: str | None = None) -> dict:
    """{control: meaning} from the 'Controls' section of the two-handed contract's module text (one source for text and code)."""
    doc = TC.__doc__ if doc is None else doc
    out, cur = {}, None
    sec = doc.split("Controls (one action = one primitive):", 1)[-1]
    for line in sec.splitlines():
        m = re.match(r"^  (\w+)\s+(.*)$", line)
        if m and m.group(1) in TC.CONTROLS:
            cur = m.group(1)
            out[cur] = m.group(2).strip()
        elif cur and line.startswith("    ") and line.strip():
            out[cur] += " " + line.strip()
        elif not line.strip() and cur:
            cur = None
    return out


BARE_NAMES = ("left", "right", "both", "power", "pinch", "tip", "nip", "point", "hook")      # hand(left, pinch, -1): the names need no quotes


def positional(control: str) -> tuple:
    req = TC.REQUIRED[control]
    return tuple(f for f in POSITIONAL_ORDER if f in req)


# 12-22: more than the required fields may be given by position, in the order the signature shows them (a model writes move('left', xyz, 0, 90, 0))
BY_PLACE = {"move": ("hand", "xyz", "yaw_deg", "pitch_deg", "roll_deg"), "press": ("hand", "xyz", "axis", "depth_m", "force_n"),
            "turn": ("hand", "axis", "angle_deg", "center"), "hand": ("hand", "shape", "value"), "posture": ("height_m", "lean_deg", "turn_deg"),
            "tuck": ("hand",), "base": ("u_m", "v_m", "yaw_deg"), "circle": ("hand", "radius_m", "rounds")}      # circle: 12-24 (HOST2_CIRCLE)


def by_place(control: str) -> tuple:
    return BY_PLACE.get(control) or positional(control)


def base_call(args: tuple, kw: dict, state: dict) -> tuple:
    """base(u_m, v_m, yaw_deg): the station left out is the one the robot stands at, u_m / v_m left out are as they are.  A first argument that
    is a name is the station."""
    args, kw = list(args), {{"u": "u_m", "v": "v_m", "yaw": "yaw_deg"}.get(k, k): v for k, v in kw.items()}
    if args and isinstance(args[0], str):
        kw.setdefault("station", args.pop(0))
    b = (state or {}).get("base") or {}
    if kw.get("station") is None and b.get("station"):
        kw["station"] = b["station"]
    if kw.get("station") == b.get("station"):
        for i, k in enumerate(("u_m", "v_m")):
            if len(args) <= i and kw.get(k) is None and b.get(k) is not None:
                kw[k] = round(float(b[k]), 3)
    elif not args:
        kw.setdefault("u_m", 0.0)
    return tuple(args), kw


CLOSING = ("power", "pinch", "tip", "nip", "tripod", "lateral")   # the shapes that close on a thing, of every body; "open" is the one that opens


def hand_call(args: tuple, kw: dict, state: dict) -> tuple:
    """hand(h, -1), hand(h, value=-1): the shape left out is the one the hand has now; before any was set, power, the one a hand starts open in.
    (in run1, rounds 5-9, 99 closings never ran because the shape was missing.)"""
    args, kw = list(args), dict(kw)
    if len(args) == 2 and isinstance(args[1], (int, float)) and not isinstance(args[1], bool) and kw.get("value") is None:
        kw["value"] = args.pop()
    if len(args) < 2 and kw.get("shape") is None and kw.get("value") is not None:
        now = (((state or {}).get("hands") or {}).get(args[0] if args else kw.get("hand")) or {}).get("shape")
        kw["shape"] = now if now in CLOSING else "power"                    # 'open' has no opening to set: closing it is closing power
    if len(args) < 3 and kw.get("value") is None and (args[1] if len(args) > 1 else kw.get("shape")) in CLOSING:
        # a closing shape without a value closes (338 of 882 hand calls of run1's picks left it out, and the hand opened); an earlier check: on nothing it would
        # only shut - meant is the shape - and a shut hand then knocks the thing over: with nothing at its grip point (the host's state says so) it opens in that shape
        now = ((state or {}).get("hands") or {}).get(args[0] if args else kw.get("hand")) or {}
        # (18:35: at the grip point of the shape asked for, which is not where that of the present shape is)
        shape = args[1] if len(args) > 1 else kw.get("shape")
        near = now["at_grip_of"][shape] if shape in (now.get("at_grip_of") or {}) else now.get("at_grip")
        kw["value"] = 1.0 if "at_grip" in now and not (near or now.get("holding") or now.get("gripped")) else -1.0
    return tuple(args), kw


def signature(control: str) -> str:
    pos = list(positional(control))
    kw = sorted(TC.FIELDS[control] - set(pos))
    return f"{control}(" + ", ".join(pos + (["*"] + [f"{k}=None" for k in kw] if kw else [])) + ")"


AXES = {s + n: [float(k == j) * (-1.0 if s == "-" else 1.0) + 0.0 for k in range(3)] for j, n in enumerate("xyz") for s in ("", "+", "-")}


def _three(v):
    v = _plain(v)
    return [float(x) for x in v] if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v) else None


def _ypr(d: dict) -> dict:
    d = dict(d)
    for k in ("ypr_deg", "ypr", "yaw_deg"):
        v = _three(d.get(k))
        if v is not None:
            d.pop(k)
            for n, x in zip(("yaw_deg", "pitch_deg", "roll_deg"), v):
                d[n] = x if k == "yaw_deg" or n not in d else d[n]
    return d


def unpack_poses(control: str, args: tuple, kw: dict) -> tuple:
    """A pose written as one dict, the way move_both takes it ({'xyz': .., 'yaw_deg': ..}), is the same call with its keys as keywords; an
    orientation written as one list [yaw, pitch, roll], the way the state shows it (ypr), is the three angles."""
    if control == "move_both":
        both = {k: v for a in args if isinstance(a, dict) and set(a) <= {"left", "right"} for k, v in a.items()}      # move_both({'left': .., 'right': ..})
        args, kw = tuple(a for a in args if not (isinstance(a, dict) and set(a) <= {"left", "right"})), {**both, **kw}
        one = lambda v: _ypr(v) if isinstance(v, dict) else {"xyz": _three(v)} if _three(v) is not None else v
        return tuple(one(a) for a in args), {k: one(v) if k in ("left", "right") else v for k, v in kw.items()}
    if "axis" in TC.FIELDS[control]:                    # 'x', '-z': the axes of the action frame by name
        args = tuple(AXES.get(a, a) if isinstance(a, str) else a for a in args)
        kw = dict(kw, **({"axis": AXES[kw["axis"]]} if isinstance(kw.get("axis"), str) and kw["axis"] in AXES else {}))
    if control == "move" and len(args) == 3 and _three(args[2]) is not None:
        args = tuple(args[:2]) + tuple(_three(args[2]))
    if "yaw_deg" in TC.FIELDS[control]:
        kw = _ypr(kw)
    out, kw = [], dict(kw)
    for a in args:
        if isinstance(a, dict) and a and set(a) <= set(TC.FIELDS[control]) | set(HW.FACING):
            for k, v in a.items():
                kw.setdefault(k, v)
        else:
            out.append(a)
    return tuple(out), kw


FACING_OF = ("move", "press")                 # the controls that take fingers / palm (two directions) beside the three angles; move_both in each pose
OPTIONAL_ORDER = ("rounds", "shape", "value", "height_m", "lean_deg", "turn_deg", "keep_hands", "hand", "u_m", "v_m", "depth_m", "force_n", "center", "yaw_deg", "pitch_deg",
                  "roll_deg", "quat_xyzw", "use", "speed_m_s", "push_n", "standoff_m", "hold_s", "finger", "speed_deg_s", "station")
NOT_SHOWN = ("max_steps", "side_deg")         # accepted, not needed: a motion runs to its end; no body here leans sideways


def short_signature(control: str) -> str:
    """'move(hand, xyz, [yaw_deg, pitch_deg, ...])': the required arguments, then the optional keywords in brackets."""
    pos = [] if control == "base" else list(positional(control))
    kw = [k for k in TC.FIELDS[control] if k not in pos and k not in NOT_SHOWN]
    kw.sort(key=lambda k: (OPTIONAL_ORDER.index(k) if k in OPTIONAL_ORDER and (control, k) != ("base", "keep_hands") else 99, k))      # (base's own words first)
    kw = (list(HW.FACING) if control in FACING_OF else []) + kw
    return f"{control}(" + ", ".join(pos + (["[" + ", ".join(kw) + "]"] if kw else [])) + ")"


# HOST2_MOVE_OPEN=1 (default 0; read by the driver at its start, contract.py): move(.., shape=.., value=..) is hand(..) and then move(..), in every body: two robot calls, two lines
# in the feedback, the grip point and the way looked at with the hand so open.  Why: on first turns the policies never set an opening before they move (4 of 1,287 in run3; 0 of 211 on tonight's text,
# 0 of 77 where the text says that the hand stands clear with another opening only) and 39 of 100 of those moves ended with the hand inside something.
OPEN_WORDS = " shape and value, as in hand(): the hand takes that opening first, then it goes; left out, it goes with the opening it has. A hand that holds something keeps it."


def opens_first(text: str) -> str:
    """move's meaning with the two words more, behind its first sentence (the same in every body's manual)."""
    a, dot, b = text.partition("(or the angles).")
    return a + dot + OPEN_WORDS + b if dot else text.rstrip() + OPEN_WORDS


def opening_of(kw: dict, side, state: dict, notes: list):
    """Takes shape and value out of a move's keywords -> (hand, shape, value) for the hand call that comes first; None: none was given, or the hand has something in it."""
    shape, value = kw.pop("shape", None), kw.pop("value", None)
    if shape is None and value is None:
        return None
    now = ((state or {}).get("hands") or {}).get(side) or {}
    thing = now.get("holding") or now.get("gripped") or now.get("between")        # between: a door's bar, a knob (run5 goes on with a plain move in 43 of 76 answers that begin with one between its digits)
    if thing:
        notes.append(f"the {side} hand has {thing} in it: it keeps its grip, shape and value were left out (hand() changes it)")
        return None
    if shape is None:
        shape = now.get("shape") if now.get("shape") in CLOSING else "power"
    elif isinstance(shape, str):
        shape = shape.strip().lower()
    return side, shape, (1.0 if value is None and shape in CLOSING else value)


def _plain(v):
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
    except ImportError:
        pass
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def ypr_deg(q) -> list | None:
    """Unit quaternion (x, y, z, w) -> [yaw, pitch, roll] in degrees of R = Rz(yaw) Ry(pitch) Rx(roll): the angles move() takes."""
    try:
        x, y, z, w = (float(v) for v in q)
    except (TypeError, ValueError):
        return None
    sp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    if abs(sp) > 0.9995:                                       # fingers straight down / up: yaw and roll turn about one line; roll 0 is taken
        return [round(math.degrees(math.atan2(-2 * (x * y - w * z), 1 - 2 * (x * x + z * z)))) + 0, round(math.degrees(math.asin(sp))) + 0, 0]
    return [round(math.degrees(v)) + 0 for v in (math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), math.asin(sp),
                                                math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))]


def _nums(v, k):
    return [round(float(x), k) + 0.0 for x in v]


def compact_state(st: dict) -> dict:
    """The body's state as the session shows it, every position in the action frame: per hand {xyz, ypr_deg, quat_xyzw, grip_xyz, opening_m,
    holding}, base {station, u_m, v_m, yaw_deg}, posture, over, remaining_steps (robot calls left).  Not shown: the world pose, joints."""
    st = dict(st or {})
    hands = {}
    for h, v in (st.get("hands") or {}).items():
        r = {k: v.get(k) for k in ("xyz", "quat_xyzw", "grip_xyz", "opening_m", "holding", "gripped", "grip_share", "between", "one_side", "each_on", "one_piece", "shape", "value", "touches_robot", "turn_a_grip_deg", "turn_closes_deg", "pressed", "below", "near_said") if k in v}
        if v.get("at_grip") and os.environ.get("HOST2_STATE_AT_GRIP", "0") == "1":      # the manual sends the reader to the state for it, the state never said it (0 of 1707 "holding nothing" of run3)
            r["at_grip"] = v["at_grip"]
        if v.get("quat_xyzw"):
            r["ypr_deg"] = ypr_deg(v["quat_xyzw"])
        for k in ("xyz", "grip_xyz"):
            if r.get(k):
                r[k] = _nums(r[k], 3)
        hands[h] = r
    out = {k: st.get(k) for k in ("base", "posture", "over", "remaining_steps") if k in st}
    if isinstance(out.get("base"), dict):
        b = out["base"]
        out["base"] = {k: (round(b[k], 3) + 0.0 if isinstance(b[k], float) else b[k]) for k in ("station", "u_m", "v_m", "yaw_deg", "arms_clear") if k in b}
        line = ((b.get("stations") or {}).get(b.get("station")) or {}).get("u_range") if isinstance(b.get("stations"), dict) else None
        if line:
            out["base"]["u_range"] = _nums(line[:2], 2)
    if isinstance(out.get("posture"), dict):
        out["posture"] = {k: (round(v, 2) + 0.0 if isinstance(v, float) else v) for k, v in out["posture"].items()}
    out["hands"] = hands
    return out


def state_line(st: dict) -> str:
    """One line of the state for the feedback."""
    s, parts = compact_state(st), []
    for h, v in s["hands"].items():
        op, face = v.get("opening_m"), HW.facing(v.get("quat_xyzw"))
        parts.append(f"{h} hand {_xyz_text(v.get('xyz'))}" + (f", {face} (ypr {v['ypr_deg']})" if v.get("ypr_deg") else "")
                     + (f", shape {v['shape']}" if v.get("shape") not in (None, "custom") else ", shape set joint by joint" if v.get("shape") and TP.on() else "") + (f", opening {1e3 * op:.0f} mm" if op is not None else "") + f", {in_hand(v)}" + str(v.get("near_said") or "") + _turn_room(v) + on_robot(v))
    b, p = s.get("base") or {}, s.get("posture") or {}
    if b.get("station"):
        parts.append(f"robot at {b['station']}, u_m {b.get('u_m')}" + (f" (line {b['u_range'][0]} .. {b['u_range'][1]})" if b.get("u_range") else "")
                     + f", v_m {b.get('v_m')}" + (f", yaw {b['yaw_deg']:.0f}" if abs(b.get("yaw_deg") or 0) >= 1 else ""))
    more = []
    if any(abs((p.get(k) or 0) - z) > e for k, z, e in (("height_m", p.get("height_rest_m") or 0, 0.005), ("lean_deg", 0, 1), ("turn_deg", 0, 1))):
        more.append(f"{p.get('height_of') or 'column'} {p.get('height_m')} m, lean {p.get('lean_deg')}, turn {p.get('turn_deg')} deg")
    if s.get("remaining_steps") is not None:
        more.append(f"{s['remaining_steps']} robot calls left")
    if more:
        parts = parts[:-1] + ["; ".join([parts[-1]] + more)] if parts and b.get("station") else parts + ["; ".join(more)]
    return TP.room("\n[state] ".join(parts))


def _turn_room(v: dict) -> str:
    """(HOST2_TURN_ROOM=1: only then a state or an outcome has it): how far this hand can turn what it grips before it has to let go."""
    if v.get("turn_a_grip_deg") is None:
        return ""
    s = f", from here the hand can turn {v['turn_a_grip_deg']:.0f} deg a grip"
    c = v.get("turn_closes_deg")
    return s if c is None else s + f", {min(c, v['turn_a_grip_deg']):.0f} the closing way and {max(0, v['turn_a_grip_deg'] - c):.0f} the opening way, before it has to let go"      # 12-25 (HOST2_TURN_CLOSES=1: only then a state has it)


def _trunk_went(out: dict) -> str:
    """(HOST2_REGRIP_TRUNK=1: only then an outcome has it): what a turn with regrip did with the body; the names are the state line's (column, lean, turn)."""
    w = out.get("trunk_went")
    if not w:
        return ""
    r = lambda k, f: f"{w[k][0]:{f}} to {w[k][1]:{f}}"          # noqa: E731
    more = [f"lean {r('lean_deg', '.0f')}", f"turn {r('turn_deg', '.0f')} deg"] + ([f"column {r('height_m', '.2f')} m"] if w["height_m"][1] - w["height_m"][0] >= 0.01 else [])
    return "; the body moves with the arm in every stroke and carries the other hand along: " + ", ".join(more)


def on_robot(v: dict) -> str:
    """12-22: what of the robot itself this arm presses on: ', touches the right hand (12 N)'."""
    return "".join(f", {'its forearm ' if c.get('part') == 'forearm' else ''}touches {c['on']} ({float(c['force_n']):.0f} N)" for c in (v.get("touches_robot") or [])[:3])


def in_hand(v: dict) -> str:
    """What a hand has, from its state: 'holding X', 'its fingers on X, which something else still carries', 'holding nothing'."""
    if v.get("pressed"):                                              # (HOST2_TUBE_HELD)
        p = v["pressed"]
        return f"its fingers press on {p['thing']}, not held: the hand's opening is {p['open_mm']} mm, a tube end is held at {p['from_mm']} to {p['to_mm']} mm"
    if v.get("holding"):
        return f"holding {v['holding']}" + BI.words(v.get("below"))      # HOST2_BELOW_IT: the host gives it
    if v.get("gripped"):
        return OW.state_words(thing(v["gripped"]), v.get("grip_share"))      # HOST2_ONE_WORD: the host gives the share
    if v.get("between"):                                              # a door's bar, a knob
        return f"{v['between']} is between its thumb and its fingers"
    if v.get("each_on"):                                              # HOST2_PART_TOUCHED: on a cylinder's head, on two pieces of it
        from rua.host2 import cap_and_glass as _CG                    # HOST2_CAP_AND_GLASS: of one bottle, the glass and its cap
        return f"its thumb on {v['each_on'][0]}, its fingers on {v['each_on'][1]}" + _CG.words(v, thing)
    if v.get("one_side"):                                             # hooked behind it, or resting on it
        return f"its {v['one_side'][0]} on {v['one_side'][1]}, its {'fingers' if v['one_side'][0] == 'thumb' else 'thumb'} not"
    return "holding nothing" + (f", at its grip point: {thing(v['at_grip'])}" if v.get("at_grip") else "")


# ---------------------------------------------------------------------------------------------- outcomes, said short
_KEPT = ("contact_with", "holding", "measured_opening_m",                  # where, how hard, how far: the robot call's line says it anyway
         "fingers_stopped", "turned_deg", "grips", "arc_deg", "reachable_deg", "touched", "depth_m", "peak_force_n", "cap_count_deg", "cap_needed_deg", "cap_gripped", "cap_container_turned_deg", "thread_let_go", "thread_closed",
         "lid_raised_mm", "lid_off_at_mm",                        # HOST2_CELL_LID: only a lid's outcome has them
         "station", "u_m", "v_m")


def lost_seen() -> bool:
    """HOST2_LOST_SEEN=1 (12-23 an earlier check for the project; default 0): the short outcome a call returns says too what slipped out of a hand during it.  Run4, lab 4, rounds 1 to 19: 22 of 165 first
    carries of an NMR tube lost it; the call's line said so 22 times, the returned word was {'control': 'move', 'status': 'reached'} each time."""
    return os.environ.get("HOST2_LOST_SEEN", "0") == "1"


class Outcome(dict):
    """A control's outcome: the whole dict of the host (r['status'], r['contact_at'], ...); printing it shows what matters; a key this outcome has not is None
    (r['reason'] of a move that was reached stopped the block with KeyError)."""

    def __missing__(self, k):
        return None

    def __repr__(self):
        d = {k: self[k] for k in ("control", "status", "reason") if self.get(k) is not None}
        d.update({k: (thing(self[k]) if k == "contact_with" else self[k]) for k in _KEPT if self.get(k) is not None})
        if lost_seen() and (gone := [thing(w) for w in (self.get("left_hand") or {}).values() if w not in (self.get("left_on") or {}) and w not in (self.get("slipped") or {}).values()]):
            d["no_longer_held"] = ", ".join(gone)
        if self.get("message") and not d.get("contact_with") and self.get("status") not in ("reached", "done", "refused") and self.get("reason") not in ("goal_inside", "in_the_way", "end_of_reach"):
            d["message"] = str(self["message"])[:240]                  # (a refusal's reason, what stands at the goal: in the call's own line)
        return repr(d)

    __str__ = __repr__


class State(dict):
    """state(): the dict with all its keys; printed, it is the text of the [state] line.  state()['right'] is state()['hands']['right'] (it ended a block with KeyError)."""

    def __missing__(self, k):
        if k in (self.get("hands") or {}):
            return self["hands"][k]
        raise KeyError(k)

    def __repr__(self):
        return "{" + state_line(self).replace("\n[state] ", " | ") + "}"

    __str__ = __repr__


def _xyz_text(v):
    return "[" + ", ".join(f"{float(x):.3f}" for x in v) + "]" if v is not None else "?"


def _near(v) -> str:
    return ", ".join(f"{h} {_xyz_text(x)}" for h, x in v.items()) if isinstance(v, dict) else _xyz_text(v)


def _face(a: dict) -> str:
    """', fingers down, palm left' of a pose that asks for an orientation."""
    q = HW.orientation(a, None) if not (a.get("fingers") or a.get("palm")) else None
    return f", {HW.facing(q)}" if q else ""


def _asked(a: dict, out: dict | None = None) -> str:
    c, h = a.get("control"), a.get("hand")
    if c == "move":
        return f"move({h} -> {_xyz_text(a.get('xyz'))}" + _face(a) + ")"
    if c == "move_both":
        return "move_both(" + "; ".join(f"{s} -> {_xyz_text((a.get(s) or {}).get('xyz'))}{_face(a.get(s) or {})}" for s in ("left", "right")) + ")"
    if c == "press":
        return f"press({h} at {_xyz_text(a.get('xyz'))})"
    rest = ", ".join(f"{k} {v}" for k, v in a.items() if k not in ("control", "note", "hand", "q", "center", "axis", "quat_xyzw", "max_steps"))
    ax = _three(a.get("axis")) if c == "turn" else None                 # a held vial was to be tilted with turn(left, [0, 0, 1], 110), twice; the line did not say about what it had turned
    n = math.sqrt(sum(v * v for v in ax)) if ax else 0.0
    if n > 1e-6:
        c0, off = _three(a.get("center")), (out or {}).get("axis_off_m")      # 7 of 15 turns at doors went about the hand's own grip point instead of the hinge, and no line said so
        thro = f" through {_xyz_text(c0)}" + (f", {1e3 * off:.0f} mm from its grip point" if off else "") if c0 else "" if (out or {}).get("cap_count_deg") is not None else " through its own grip point"
        o = (out or {}).get("line_off")                                       # (HOST2_HINGE_BESIDE)
        thro += f" ({o['mm']} mm from the line {o['name']} turns about)" if o else ""
        rest = "about " + ("the vertical " if abs(ax[2]) / n > 0.985 else "") + "[" + ", ".join(f"{v / n + 0.0:.2g}" for v in ax) + "]" + thro + ", " + rest
    return f"{c}(" + ", ".join(x for x in (h, rest) if x) + ")"


def thing(name) -> str:
    """The name of what a link met, as the facts name things (the room's own collision shapes have none)."""
    n = str(name or "something")
    from rua.skills import _small_column as _SC                       # (HOST2_SMALL_COLUMN)
    if (w := _SC.named(n)) != n:
        return w
    loose = _RL.said(n)                                               # HOST2_ROOM_LOOSE: a loose bottle of the room is no fixed part of it
    if loose:
        return loose
    if re.search(r"L6Room|Colliders|/World|^cav_|^col", n) or n.split("/")[0] in ("Geometry", "Dressing", "Labware", "base_link", "L6"):
        return "the bench or another fixed part of the room"
    n = n.split("/")[0]
    if os.environ.get("HOST2_TRUE_WORDS", "0") == "1":                # as the facts name them (rua/host2/manual.py true_names)
        n = re.sub(r"^(?:Clamp|Storage)_(?=[a-z])", "", re.sub(r"^(?:ValveHead_)?valvehead_(?=cyl_)", "the valve head of ", n))
    m = re.match(r"pad_(\w+)_([A-Za-z0-9]+)$", n)                      # a place by the name the facts give it (analysis_pad:P3)
    return f"{m.group(1)}:{m.group(2)}" if m else n


_NOT_WORDED = set()


def target_line(now) -> str:
    """'[target] ...': where the thing the verb works on stands now (rua/skills/_now.py), or ''."""
    from rua.skills import _now

    try:
        s = _now.text(now)
    except Exception as exc:  # noqa: BLE001 - a host that measures other fields than this driver words
        s = ""
        if repr(exc) not in _NOT_WORDED:         # once each in the driver's log; two functions of one name in _now.py took this line from every pick without a trace
            _NOT_WORDED.add(repr(exc))
            print(f"[rua] target line not worded ({now.get('kind') if isinstance(now, dict) else '?'}): {exc!r}"[:300], flush=True)
    if not s:
        return ""
    from rua.skills import _let_go                      # (HOST2_LET_GO_TOUCH=2, on the host): "\n[opening] ..", a line of its own; without it ''
    return "[target] " + TP.room(s) + _let_go.line(now)


def shortened(txt: str) -> str:
    """An older feedback: over OLD_CHARS its [state] goes first, then the end of the rest; the [target] line stays - the lines of the turns
    are the history of what the thing did."""
    if len(txt) <= OLD_CHARS:
        return txt
    lines = txt.split("\n")
    keep = [x for x in lines if x.startswith(("[target] ", "[opening] "))]
    rest = "\n".join(x for x in lines if not x.startswith(("[target] ", "[opening] ", "[state] ")))
    return "\n".join([rest[:OLD_CHARS] + " ...[older feedback shortened]"] + keep)


def old_turns() -> str:
    """RUA_OLD_TURNS: "whole" (not set: the same everywhere, in training, exam and by hand) = the earlier turns stay in the prompt as they were, so that a
    turn's prompt begins with all of the one before (the server computes only what is new); "cut" = older feedback and replies shortened."""
    return "cut" if os.environ.get("RUA_OLD_TURNS") == "cut" else "whole"


THOUGHT = {"five": ("at most five short lines of thought", "At most five short lines"), "one": ("one short line of thought", "One short line")}


def thought() -> tuple:
    """RUA_THOUGHT: how much the model is asked to write before its code block, in the rules and at the end of every prompt: "five" (not set) = at most five short
    lines, "one" = one short line (130 tokens a reply, most of the chance in it is their wording).  The same in training, exam and by hand."""
    return THOUGHT.get(os.environ.get("RUA_THOUGHT") or "five", THOUGHT["five"])


def dated(txt: str, turn: int) -> str:
    """A feedback that stays in the prompt as it was (RUA_OLD_TURNS=whole): its state and target lines say after which turn they were true."""
    return ("\n" + txt).replace("\n[state] ", f"\n[state after turn {turn}] ", 1).replace("\n[target] ", f"\n[target after turn {turn}] ").replace("\n[opening] ", f"\n[opening after turn {turn}] ")[1:]


def _ended(text: str):
    """The code of a reply that ended inside its ```python block (the closing ``` was left out), or None."""
    try:
        return SB.extract_code(text.rstrip() + "\n```")
    except ValueError:
        return None


def code_only(text: str) -> str:
    """The code block of an older reply; a reply without one: that it had none."""
    try:
        return "```python\n" + SB.extract_code(text).strip() + "\n```"
    except ValueError:
        code = _ended(text) if "```" in text else None
        return "```python\n" + code.strip() + "\n```" if code else "(no complete code block)"


def frame_shift(before: dict, after: dict) -> str:
    """After the robot itself moved: how far a thing that stands still has moved in the action frame (the frame goes with the robot)."""
    p0, p1 = (((s or {}).get("base") or {}).get("pose_world") or {} for s in (before, after))
    if not (p0.get("xyz") and p1.get("xyz")):
        return ""
    turned = (float(p1.get("yaw_deg") or 0.0) - float(p0.get("yaw_deg") or 0.0) + 180.0) % 360.0 - 180.0
    if abs(turned) > 1.0:
        return f"; the robot and its action frame turned by {turned:+.0f} deg and moved: positions given before do not hold any more"
    dx, dy = (float(p0["xyz"][i]) - float(p1["xyz"][i]) for i in (0, 1))
    c, s = math.cos(math.radians(float(p1.get("yaw_deg") or 0.0))), math.sin(math.radians(float(p1.get("yaw_deg") or 0.0)))
    d = [c * dx + s * dy, c * dy - s * dx]
    if max(abs(v) for v in d) < 0.002:
        return ""
    far = f" ({1e3 * abs(d[0]):.0f} mm {'further away' if d[0] > 0 else 'nearer'})" if abs(d[0]) >= 0.02 else ""
    return f"; the action frame moved with the robot: what stands still is now at x {d[0]:+.3f}{far}, y {d[1]:+.3f} from the positions given before"


def _off_hand(out: dict, now, own: bool) -> str:
    """' (from the hand 40 mm ahead, 60 mm lower)': where the acting hand was met, seen from its own point."""
    w = HW.beside([float(a) - float(b) for a, b in zip(out["contact_at"], now)]) if own and now else ""
    return f" (seen from the hand: {w})" if w else ""


def _top(out: dict) -> str:
    """How high the thing that was met reaches at that place (looked for up to 0.5 m above it)."""
    z = out.get("contact_top_z")
    if z is None or not out.get("contact_at"):
        return ""
    up = float(z) - float(out["contact_at"][2])
    return ", which goes on more than 0.45 m up from there" if up > 0.45 else f", {1e3 * up:.0f} mm below its top there (z {z:.3f})"


def _felt(out) -> str:
    """HOST2_THING_FELT: the step's own thing began to go over; how open an opening hand came."""
    f = out.get("felt")
    if not f:                                                    # it ended there by the 14 N
        return "; the arm went back to where it met it" if out.get("went_back") else ""
    o = out.get("measured_opening_m") if out.get("control") in ("hand", "fingers") else None
    if f.get("above") is not None:                               # HOST2_TOP_FELT
        return (f" from above with {f['above']:.1f} N, which no hand holds: it leans {f['deg']:.0f} deg more than before this motion, and the motion ended there"
                + (" and went back to the touch" if out.get("control") in ("move", "move_both", "turn", "hand", "fingers") else "") + (f"; opening {1e3 * o:.0f} mm" if o is not None else ""))
    return f", which no hand holds: it has moved {f['mm']:.0f} mm and leaned {f['deg']:.0f} deg in this motion, and the motion ended there" + (" and went back to the touch" if out.get("control") in ("move", "move_both", "turn", "hand", "fingers") else "") + (f"; opening {1e3 * o:.0f} mm" if o is not None else "")


def _lost_by(out, w, called=str) -> str:                                   # HOST2_HELD_LOSS_BY: measured by the host
    from rua.host2 import held_loss
    return held_loss.by_words((out.get("left_by") or {}).get(w), called)


def _not_opened(out, h) -> str:                                          # HOST2_NOT_OPENED: measured by the host
    from rua.host2 import not_opened
    return not_opened.words(out, h)


def _unopened(out) -> str:                                               # a turn with regrip opens the hand itself
    from rua.host2 import not_opened
    return "" if not_opened.on() and not_opened.regrips(out) else ", which this call did not open,"


def _item_moved(d) -> str:
    """What this one call did to the thing the step works on while no hand held it (host: outcome "item"): it was pushed, or it fell over.  12-22:
    a move ended 'reached' and nothing said that a finger had knocked the vial over on the way (37 of 38 falls in run1's picks)."""
    if not isinstance(d, dict) or d.get("held") or d.get("moved_mm") is None:
        return ""
    if float(d.get("tilt_deg") or 0.0) > 45.0 >= float(d.get("tilt0_deg") or 0.0):
        return f"; in this call {d.get('name')} fell over"
    return f"; in this call {d.get('name')} was moved {float(d['moved_mm']):.0f} mm" if float(d["moved_mm"]) >= 3.0 else ""


def _knocked_others(names) -> str:
    """The other containers this one call knocked over or moved to another place (host: outcome "knocked").  12-22 19:09, 27B: a vial taken out of its tray and lifted
    clean, the step failed KNOCKED, and no line had said that a neighbour went over, nor in which call."""
    return f"; in this call {' and '.join(str(n) for n in names)} {'was' if len(names) == 1 else 'were'} knocked over or moved to another place" if isinstance(names, (list, tuple)) and names else ""


def _piece(out: dict) -> str:
    """' (its door, outer side, 120 mm from the grip's middle ..)': which piece of the instrument was met (host: rua/skills/door/facts.met)."""
    return f" ({out['contact_part']})" if out.get("contact_part") else ""


PRESS_OFF_DEG = 20.0


def _across(action: dict, out: dict) -> str:
    """HOST2_PRESS_TURN=1 (default 0, found by earlier checks): how far a press() finger pointed off the way of the push, from PRESS_OFF_DEG on.  Without an orientation the finger is laid along
    the push; run5, first presses: 144 of 144 so were done in two or three answers; of 11 with a named turn 10 pointed 78 deg across it, met the key with the finger's side and went on for 5 to 12 answers
    ("the finger's end came to 7.9 mm from its face": they changed force, depth and place), the one that pointed along it (12 deg) was done in two."""
    if os.environ.get("HOST2_PRESS_TURN", "0") != "1":
        return ""
    R, ax = HW.rot(((out.get("hands") or {}).get(action.get("hand")) or {}).get("quat_xyzw")), action.get("axis")
    if not R or not _three(ax) or not any(ax):
        return ""
    off = math.degrees(math.acos(max(-1.0, min(1.0, sum(R[i][0] * float(ax[i]) for i in range(3)) / math.sqrt(sum(float(x) ** 2 for x in ax))))))
    return f", the finger pointing {off:.0f} deg off the way of the push" if off >= PRESS_OFF_DEG else ""


def _part_moved(out: dict) -> str:
    """what this one call did to the door the step works, and what the closing fingers lie on."""
    on = [w for w in str(out.get("fingers_on") or "").split("; ") if w and not (out.get("between") and w.startswith(out["between"]))]      # (what is between them is said already)
    d, s = out.get("part"), f"; the fingers touch {'; '.join(on)}" if on else ""
    q = out.get("push_off")
    if isinstance(q, dict):                                           # which way it presses, when the part cannot go that way
        two = ["[" + ", ".join(f"{x:+.2f}" for x in q[k]) + "]" for k in ("along", "goes")]
        s += f"; the hand presses on it along {two[0]}, and there it can only go along {two[1]} or back"
    if isinstance(d, dict) and abs(float(d["now"]) - float(d["was"])) >= (0.5 if d.get("unit") == "deg" else 1.0):
        s += f"; in this call {d['name']} went from {d['was']:g} to {d['now']:g} {d['unit']}"
    return s


def _call_words(s: str) -> str:
    """HOST2_MOVE_OPEN=1: the openings a stop names, in the words move() takes them by, as the facts have them (first_text.opening_words): "in the shape tip open 50 mm (value 1.00)" ->
    "with shape tip, value 1.00 (50 mm open)".  run5: 3,518 stops named one, 65 of the next answers set it before they moved."""
    if not TC.MOVE_OPEN:
        return s
    return re.sub(r": (shape \w+, value )", r", \1", first_text.opening_words(s).replace("in the shape shape ", "with shape "))


def _met_by(out: dict) -> str:
    """HOST2_WAY_PART=1 (the host gives way_parts, beside in_the_way): "esco_efa5uduvw (the root of the right middle finger would meet it)": what of the robot, or of what it holds, meets each
    thing in the way first.  '' without them."""
    ws, ps = out.get("in_the_way") or [], out.get("way_parts") or []
    if not ps or len(ps) < min(3, len(ws)):
        return ""
    by = {}
    for w, p in zip(ws[:3], ps):
        by.setdefault(thing(w), OW.part_name(out, p))                 # (two shapes of the room have one name: the first)
    return ", ".join(f"{w} (the {p} would meet it)" for w, p in by.items())


def _way(out: dict, hands=None) -> str:
    """what the arm did about things in its straight way, and what the goal itself would run into."""
    names, s = lambda k: ", ".join(dict.fromkeys(thing(x) for x in (out.get(k) or [])[:3])), ""  # noqa: E731
    if out.get("went_around"):
        s += f"; went around {names('went_around')} (+{float(out.get('extra_m') or 0):.2f} m)"
    elif out.get("in_the_way") and not out.get("goal_inside") and out.get("status") == "stopped":
        s += f"; in its way: {_met_by(out) or names('in_the_way')}; {_NN.no_way(out.get('plan_ms'))}" + (": it stopped clear of it" if out.get("reason") == "in_the_way" else "")
    g = out.get("goal_inside")
    if g and out.get("status") != "reached" and not OW.over_its_mouth(out):
        part = str(g.get("part"))
        wide = ((hands or {}).get(part.split("_")[0]) or {}).get("opening_m") if any(f in part for f in ("index", "middle", "thumb", "_ring", "_pinky")) else None
        s += f"; at that goal, turned this way, the {OW.part_name(out, part)}{OW.open_words(out, part.split('_')[0], wide) if wide else ''} would be {g.get('depth_mm')} mm inside {thing(g.get('thing'))}{OW.back(g)}" + (
            ": it stopped clear of it" if out.get("reason") == "goal_inside" else "")
        fits = out["clear_words"] if out.get("clear_words") is not None else [f"{k} open {1e3 * min(v):.0f}" + (f" to {1e3 * max(v):.0f}" if max(v) > min(v) else "") + " mm" for k, v in (out.get("clear_open") or {}).items() if v]
        before, s = s, ""
        if out.get("clear_open"):                                              # with which openings of the closing shapes the hand would stand clear there
            lead, said = OW.clear(out, hands, part, thing(g.get("thing")), bool(_item_moved(out.get("item")) or out.get("knocked")), fits) if fits else ("", None)      # (HOST2_ONE_WORD)
            s += (f"; {lead} the hand stands clear in the shape {' or '.join(said)}" if said else "") if fits else f"; there it does not stand clear in the shape {' or '.join(out['clear_open'])}, however far open"
            if out.get("clear_same"):                                          # HOST2_WAYS_OPEN: in the very turn asked for, in another shape
                s += f"; turned as asked, its grip point there, it stands clear in the shape {' or '.join(out['clear_same'])}"
            o_ = out.get("clear_over")                                         # the ways are of the thing itself, not of a goal beside it
            spot = f"its grip point over the thing, at [{o_[0]:.3f}, {o_[1]:.3f}]" if o_ else "its grip point there"
            if out.get("clear_same_z"):                                        # HOST2_WAYS_OPEN=2: in the turn asked for, over or under this height
                s += f"; turned as asked, {spot}, it stands clear in the shape {' or '.join(out['clear_same_z'])}"
            if out.get("clear_ways") is not None and (out["clear_ways"] or not (out.get("clear_same") or out.get("clear_same_z"))):      # the hand is empty: how else it would stand clear with its grip point there
                s += (f"; turned otherwise, {spot}, it stands clear with " + "; ".join(f"{w}: {' or '.join(ss)}" for w, ss in out["clear_ways"])
                      if out["clear_ways"] else f"; {_NN.closing(out.get('clear_tried') or 'sideways, down or back')}")
            if out.get("clear_early"):                                         # (HOST2_EARLY_TOUCH)
                s += f"; {out['clear_early']}"
        s = before + _call_words(s)
    return s


TURN_PART_DEG = 5.0       # a turn the joints allow only in part is made as far as they allow, from this much on (RUA_TURN_PART=0: refused as a whole, as before)


def turn_part(action: dict, out: dict):
    """The angle of the part of a refused turn that the arm's joints do allow, or None.  12-22: in run1 127 of the 257 turns on doors were refused as a whole
    ('the joints allow 23 deg of that turn, not 90 deg') and the door did not move at all; `move` goes as far as it gets, too.  12-24: one asked with regrip that the host makes in one
    grip (HOST2_POUR_ONE_GRIP: 'leaned' says so) too."""
    r = out.get("reachable_deg")
    if (action.get("control") != "turn" or out.get("status") != "refused" or out.get("reason") != "IK_UNREACHABLE" or action.get("regrip") and not (out.get("leaned") or {}).get("one_grip") or not isinstance(r, (int, float))
            or not isinstance(action.get("angle_deg"), (int, float)) or abs(r) < TURN_PART_DEG or os.environ.get("RUA_TURN_PART", "1") == "0"):
        return None
    return math.copysign(math.floor(abs(r)), action["angle_deg"])


MOVE_PART_MM, MOVE_PART_DEG = 50.0, 3.0
MISS_M = 0.030            # HOST2_STOP_ON_MISS: a move that stopped farther than this from its goal missed it
NOT_RUN_MAX = 30          # ... and so many calls after it are named (a loop that waits for 'reached' ends here)
LET_GO_M = 0.050          # HOST2_STOP_ON_MISS=2: a hand that holds something is not opened in the block when its last move there stopped farther than this from its goal


def move_part(action: dict, out: dict):
    """The nearest place (as the host counts it) of a move that was refused because the hand gets not quite there, or None.  12-22: 60 of run1's 632 refused
    picks' moves were at most 25 mm short and 171 at most 50 mm (a bottle at x 0.683 where the hand gets to 0.677), and nothing moved."""
    mm, deg, at = out.get("ik_best_mm"), out.get("ik_best_deg"), out.get("ik_best_xyz")
    if (action.get("control") != "move" or out.get("status") != "refused" or out.get("reason") != "IK_UNREACHABLE" or not isinstance(mm, (int, float)) or mm > MOVE_PART_MM
            or not isinstance(deg, (int, float)) or deg > MOVE_PART_DEG or _three(at) is None or os.environ.get("RUA_MOVE_PART", "1") == "0"):
        return None
    return _three(at)


IN_HAND = {"place": ("carry", "set"), "pour": ("over", "tilt", "flow"), "swirl": ("carry", "swirl")}       # the signal's stages in which a hand has the thing: leaning there it is not lost


def lost_turns(fell=False) -> int:
    """HOST2_LOST_TURNS=N (3; 0 = as before): N turns after a loss that is not made good the step ends, in every class, and the model is told so.
    Which losses: those after which no try, or as good as none, was ever done (8,793 tries of run2 and run3): another container knocked over (0 of 260) or let fall (0 of 4), the step's
    own thing dropped (0 of 287), spilled (0 of 212) or fallen over (5 of 1,048; a pick takes it up as it lies: 210 of 806, so there it is none).
    "N,M": M turns (fell) after the step's own thing only fell over: it lies on the bench, nothing ran out, a hand can take it up again.  "3" would have ended 5 of 4,455 done tries, 3 of them
    places set right again after the fall; "3,6" one (a pipetting beside its lying source bottle) and saves 8 / 13 / 11 % of the simulators' time in place of 11 / 16 / 13."""
    n = (os.environ.get("HOST2_LOST_TURNS") or "0").split(",")
    n = n[1] if fell and len(n) > 1 else n[0]
    return int(n) if n.isdigit() else 0


def lost_rule(verb_class) -> str:
    """The system text's words for it."""
    n, m = lost_turns(), lost_turns(fell=True)
    own = "the thing this step is about has fallen to the floor or spilled" if verb_class == "pick" or n != m else "the thing this step is about has fallen over, been dropped or spilled"
    again = " where no hand has it again" if verb_class in IN_HAND else ""      # (a cap's bottle taken up again keeps the 6 turns: 0 of 245 such uncaps were ever done)
    own += _no_hold.rule(verb_class)                                 # (HOST2_LOST_LYING)
    more = f", and {m} turns after that thing has fallen over{again}" if n != m and verb_class != "pick" else ""
    return f"; {n} turns after {own}, or another container has fallen over, the step ends{more}" if n else ""


def lost_what(verb_class, row, begin=None) -> str:
    """The loss as the simulator read it after the turn (rua/skills/_reward.events_of: an event stays listed), in words; "" when there is none, or a hand has the thing
    (again) and nothing ran out.  begin: the reading before the first turn; what it lists already is not the model's doing and no loss (11 of 8,270 tries of run2)."""
    had = {(e.get("kind"), e.get("item")) for e in (begin or {}).get("events") or []}
    word = {"knocked_over": "{} fell over", "dropped": "{} was dropped", "spilled": "some of {} was spilled"}
    fine = ("knocked_over",) if verb_class == "pick" else ("knocked_over", "dropped") if row.get("stage") in IN_HAND.get(verb_class, ()) else ()
    for e in row.get("events") or []:
        if e.get("kind") in word and (e["kind"], e.get("item")) not in had and not (e.get("own") and e["kind"] in fine):
            return word[e["kind"]].format(e.get("item"))
    ran = lambda r: r.get("stage") == "spills" or bool((r.get("now") or {}).get("spill"))          # (the judge's reading of the largest tilt: also when no hand has the vessel; run3: 22 of 588 picks, 0 done)
    if (thin := _no_hold.lost(verb_class, row, begin)):               # HOST2_LOST_LYING: it lies flat and no hand of this body closes on it there
        return thin
    if row.get("stage") == "too_high":                               # HOST2_PHI_HARM=2, a pour only
        return "its stream began too high above the rim"
    return "it was tilted so far that some ran out" if ran(row) and not ran(begin or {}) else ""


OUT_OF_ROOM_M = 1.5       # HOST2_BEGINS_LOST: how far off, over the floor, the step's thing may stand when it begins (17,054 tries of run2 to run4: the farthest of a done one 1.03 m)


def hopeless_start(verb_class, now) -> bool:
    """HOST2_BEGINS_LOST=1 (0 = as before; read by the DRIVER): can this step no longer be done when it begins, whatever the hands do?
    (1) an uncap whose cap is off already (its judge asks for a cap turned off in this step: WAS_OFF); (2) any step whose thing, or the container it belongs to, stands out of the robot's room.
    Seen: an NMR tube's cap left behind in another holder 8.6 m away (run4 lab 4 k 213: 20 turns, each charged as "no try"); pipettings and scrapes from a vessel 9 to 17 m away.
    run2, run3 and run4: 69 such starts, none done, 1,534 turns, 6.8 simulator hours.  Then the step is not asked, the helper does it, no training row; the round says it aloud (reward.py "begins_lost")."""
    if os.environ.get("HOST2_BEGINS_LOST", "0") != "1" or not now:
        return False
    far = lambda p: isinstance(p, (list, tuple)) and len(p) == 3 and math.hypot(float(p[0]), float(p[1])) > OUT_OF_ROOM_M
    of = now.get("of") if isinstance(now.get("of"), dict) else {}
    return verb_class == "uncap" and now.get("on") is False or far(now.get("at")) or far(of.get("at"))


def begins_lost(verb_class, row) -> bool:
    """HOST2_LOST_TURNS above 0: does a place or a pour begin with its thing in no hand, or already spilled (row: the reading at turn 0)?  It slipped out, or ran out, between the steps
    (thin tubes, cuvettes): run2 and run3 15 of 217 pours and 6 of 2,907 places, none ever done, up to 20 turns each, taught as the model's failure.  Now: not asked, the helper does it, no training row."""
    n = row.get("now") or {}
    if hopeless_start(verb_class, n):
        return True
    if not lost_turns() or n.get("kind") != verb_class or verb_class not in ("place", "pour"):
        return False
    return not n.get("held") and not n.get("hand") or verb_class == "pour" and any(e.get("kind") == "spilled" and e.get("own") for e in row.get("events") or [])


def stops_on_miss() -> bool:
    """HOST2_STOP_ON_MISS=1 (0 = as before): a block ends at a move that missed, as a robot driver's script stops at a motion that failed."""
    return os.environ.get("HOST2_STOP_ON_MISS", "0") == "1"


def keeps_hold(verb=None) -> bool:
    """HOST2_STOP_ON_MISS=2: only the call that cannot be taken back ends a block: one that would open a hand that holds something, when that hand's last move in the
    block was refused or stopped more than LET_GO_M from its goal.  From run2's records (rounds 0 to 44, the same verb and rounds compared): opening the hand
    then cost .33 +- .05 of the return, 30 to 50 mm short it did not; going on with an empty hand, or closing a hand that holds the thing already, cost nothing at any
    distance (value 1 ends those too).  Rounds 38 to 44: it would have met 79 of 106 failed places and 4 of 250 done.
    Not in an uncap (run4 rounds 1 to 4): there the loose cap may be let go anywhere, and the uncaps it would have stopped were done in 40 of 49, the others in 46 of 76."""
    return verb != "uncap" and os.environ.get("HOST2_STOP_ON_MISS", "0") == "2"


TOOL_GO_M = 0.012         # HOST2_STOP_RELEASE: a tool's load is not let out, and the tool not let go, when the hand's last move in the block ended farther than this from its goal


def tool_waits(verb="pipette") -> bool:
    """HOST2_STOP_RELEASE=1 (0 = as before; read by the driver): the two calls of a pipetting that cannot be taken back, actuate(.., 'release') and opening the hand that holds the tool,
    end the block when that hand's last move in it was refused or stopped more than TOOL_GO_M from its goal, or when the tool gave way more than that in the hand.  Counted over the releases of a
    loaded pipette in run2, run3 and run4 (rounds 1 to 4): after such a move 104 of 104 loads were lost, after one that ended nearer 11 of 15; in run4 6 of its first 22 pipettings ended so."""
    return verb == "pipette" and os.environ.get("HOST2_STOP_RELEASE", "0") in ("1", "2")


def load_waits(verb) -> bool:
    """HOST2_STOP_RELEASE=2: also a spatula's load, in a scrape: actuate(.., 'release') only.  Counted over run6, rounds 1 to 16 (54 scrapes, unseen tasks left out): let out after
    such a move 8 of 8 loads were lost, after one that got there 1 of 40.  Not the opening of the hand: 10 of the 29 done scrapes let the tool go so, and its stand took it or they fetched it again."""
    return verb == "scrape" and os.environ.get("HOST2_STOP_RELEASE", "0") == "2"


def hose_waits(verb) -> bool:
    """HOST2_STOP_HOSE=connect (12-23, the project's word 22:42 and 00:03; 0 = as before; 1 = connect and disconnect, as the rehearsal of next_g4 plays it; the steps by name, with commas; read by the
    driver): the same line for a tube end in the hand.  Split after the count over run4 (labs 1, 2, 4, 5 to round 21): beyond the 50 mm rule it holds 6 more connects, 0 of them done today, but 8 more
    disconnects, 6 of them done: a tube drawn off its port is let go near its rest place, and near is enough there.  Its first grounds: a port takes a nut within 2 mm, a rest
    place within 20, and HOST2_STOP_ON_MISS=2 speaks at 50.  Run4, rounds 1 to 15 (90 of 102 tries read): let go after a move that ended 12 to 50 mm short 2 done and 6 not (connect 0 of 3), farther
    4 done and 6 not, after one that got there 45 done of 45."""
    v = os.environ.get("HOST2_STOP_HOSE", "0").strip()
    return verb in ("connect", "disconnect") and (v == "1" or verb in [w.strip() for w in v.split(",")])


def line_waits(verb) -> bool:
    return tool_waits(verb) or hose_waits(verb) or load_waits(verb)


def short_of(asked: dict, out: dict) -> str:
    """How a move of one hand left the tool it holds away from where it was sent: 'was refused' | 'ended 18 mm from its goal'; '': it did not.  A contact counts here at any place: a tip that
    stands against the rim is not in the mouth."""
    if asked.get("push_n") is not None or out.get("went_as") or out.get("arc_only_deg") is not None:
        return ""
    if out.get("status") == "refused":
        return "was refused"
    x = ((out.get("hands") or {}).get(asked.get("hand")) or {}).get("xyz")
    far = out.get("status") == "stopped" and _three(x) and _three(asked.get("xyz")) and math.dist(x, asked["xyz"]) > TOOL_GO_M
    return _how_far(asked, out) if far else ""


def tool_away(asked: dict, state: dict, turn: dict) -> str:
    """Why the block ends before this call (HOST2_STOP_RELEASE), or ''."""
    h, c = asked.get("hand"), asked.get("control")
    at = turn.get("off_place") or {}                         # HOST2_RELEASE_AT: the host's word, after the call before this one in the block
    if c == "actuate" and asked.get("action") == "release" and at:      # whichever hand the call names: the lab counts a tool in any hand
        return f"the load of {asked.get('tool') or 'the tool'} was not let out: after call {at.get('call')} it is not in the release place: {at.get('why')}"
    why = (turn.get("swung") or {}).get(h) or (turn.get("short") or {}).get(h)
    if not why:
        return ""
    if c == "actuate" and asked.get("action") == "release":
        return f"the load of {asked.get('tool') or 'the tool'} was not let out: {why}"
    thing = lets_go(asked, state)
    return f"the {h} hand, which holds {thing}, was not opened: {why}" if str(thing or "").startswith(("tool_", "stub_")) else ""


def lets_go(asked: dict, state: dict):
    """What a hand call would let go: the thing in the hand it opens (shape open, or a value of 0 and more), or None."""
    v = asked.get("value")
    if asked.get("control") != "hand" or not (asked.get("shape") == "open" or isinstance(v, (int, float)) and v >= 0):
        return None
    now = ((state or {}).get("hands") or {}).get(asked.get("hand")) or {}
    return now.get("holding") or now.get("gripped") or None


def missed(asked: dict, out: dict, line: float = MISS_M) -> bool:
    """Did this move miss: refused, or stopped more than ``line`` from its goal.  Not: a push (push_n: it is to end on a contact), a hand that holds a hinged part, a
    contact within MISS_M of the place it was sent to (it met what stands there).  asked and out as the feedback line has them (grip points)."""
    c, st = asked.get("control"), out.get("status")
    if c not in ("move", "move_both") or st not in ("refused", "stopped") or out.get("went_as") or out.get("arc_only_deg") is not None:
        return False
    if st == "refused":
        return True
    two = {asked.get("hand"): asked} if c == "move" else {h: asked.get(h) or {} for h in ("left", "right")}
    if asked.get("push_n") is not None or any(p.get("push_n") is not None for p in two.values()):
        return False
    far = [math.dist(x, p["xyz"]) for x, p in (((((out.get("hands") or {}).get(h) or {}).get("xyz")), p) for h, p in two.items()) if _three(x) and _three(p.get("xyz"))]
    if not far or max(far) <= line:
        return False
    at = _three(out.get("contact_at")) if out.get("reason") == "contact" else None
    return not (at and any(math.dist(at, p["xyz"]) <= MISS_M for p in two.values() if _three(p.get("xyz"))))


def _how_far(asked: dict, out: dict) -> str:
    """How a hand's move that missed ended, for the line of the call that was not run: 'was refused' | 'ended 120 mm from its goal'."""
    x = ((out.get("hands") or {}).get(asked.get("hand")) or {}).get("xyz")
    return "was refused" if out.get("status") == "refused" or not (_three(x) and _three(asked.get("xyz"))) else f"ended {1e3 * math.dist(x, asked['xyz']):.0f} mm from its goal"


def _one_grip(action: dict, out: dict | None = None) -> str:
    """That a turn that ended at the arm's joints was asked for in one grip (the 27B, its cap gripped, asked 450, -200, -200 deg, never regrip, and gave the grip up)."""
    return "" if action.get("regrip") or (out or {}).get("carries") or (out or {}).get("axis_off_m", 0.0) > 0.06 else " in one grip (regrip was False)"


def _thread_way(action: dict, out: dict) -> str:
    """Which way a turn went that turned this step's cap in its grip, as the thread sees it (both threads of the lab's caps open counter-clockwise seen from above: the facts say so).
    the 27B gripped the cap of a standing bottle and turned it -200 deg about [0, 0, 1], twice: 'cap turned 0 of 450 deg (gripped)' was all it was told."""
    a, t = action.get("axis"), out.get("turned_deg")
    if not out.get("cap_gripped") or not isinstance(a, (list, tuple)) or len(a) != 3 or not isinstance(t, (int, float)) or abs(t) < 3.0:
        return ""
    n = sum(float(x) ** 2 for x in a) ** 0.5
    if n < 1e-6 or abs(float(a[2])) / n < 0.9:
        return ""
    return ", seen from above " + ("counter-clockwise, the way the thread opens" if t * float(a[2]) > 0 else "clockwise, the way the thread closes")


def turn_said() -> bool:
    """(HOST2_TURN_SAID=1, default 0; read by the driver): what a stopped turn says twice ("turned N deg in G grips", 145 lines of run3) is said once, and the thread's count is
    marked as that of all turns ("the cap itself turned 0 deg of it; cap turned 27 of 360 deg" read as two numbers for one thing, 31 lines)."""
    return os.environ.get("HOST2_TURN_SAID", "0") == "1"


def _once_said(out) -> str:
    m = str(out.get("message") or "")
    return re.sub(r"(?:^|; )turned -?[\d.]+ of -?[\d.]+ deg in \d+ grips$", "", m) if turn_said() and out.get("grips") else m


def _closed_by_it(out, t) -> bool:
    """(HOST2_CLOSED_TURN=1, default 0; read by the driver): the closing turn that ends a cap's count: the lab sets the closed cap to its seat's own angle, so the two poses say nothing of
    how far the cap turned ("the cap itself turned 0 deg of it; cap turned 450 of 450 deg", 61 of run6's lines of a recap).  t: the turn seen from above, clockwise negative."""
    n, need = out.get("cap_count_deg"), out.get("cap_needed_deg")
    return os.environ.get("HOST2_CLOSED_TURN", "0") == "1" and t < 0 and n is not None and bool(need) and float(n) >= float(need) - 0.5


def _where_it_went(a, out) -> str:
    """420 deg turned by the hand, 217 counted, and no word why: the thread's friction had taken the bottle along (nothing held it).  And in run2 slot12 k92 a hand
    turned 270 deg in ten grips for 1 deg of the count.  Both parts are measured: what the cap itself turned of it, and what the container turned along."""
    b, c = out.get("cap_container_turned_deg"), out.get("cap_itself_turned_deg")
    t, ax = out.get("turned_deg"), a.get("axis")
    if b is None or c is None or t is None or abs(t) < 15.0 or not isinstance(ax, (list, tuple)) or len(ax) != 3 or abs(ax[2]) < 0.7:
        return ""
    t = t if ax[2] > 0 else -t
    if "one_word" in out and (back := OW.thread_back(t, b, c)):
        return back
    c, s = max(0.0, c if t > 0 else -c), ""
    if abs(t) - c >= max(15.0, 0.1 * abs(t)) and not _closed_by_it(out, t):
        s += f"; the cap itself turned {c:.0f} deg of it"
    if b * t > 0 and abs(b) >= max(5.0, 0.1 * abs(t)):
        s += f"; the container turned {abs(b):.0f} deg along with it, which the thread does not count"
    return s


def say(action: dict, out: dict) -> str:
    """One feedback line for one robot call: what was asked, how it ended, and for a refused or stopped motion what stopped it - in the
    action frame."""
    c, st, why = action.get("control"), out.get("status"), out.get("reason")
    if out.get("went_as"):                                   # a hand on the bar of a hinged part (rua/skills/door/along.py)
        t = {k: v for k, v in out["went_as"].items() if k != "of_deg"}
        o = dict({k: v for k, v in out.items() if k not in ("went_as", "goal_off_m")}, control="turn", **({"status": "reached", "reason": None} if why == "held_part" else {}))
        far = f" (the joints allow {abs(t['angle_deg']):g} deg of the {abs(out['went_as'].get('of_deg') or 0):g} deg to the place of that arc nearest to the goal)" if abs(t["angle_deg"]) < 0.96 * abs(out["went_as"].get("of_deg") or 0) else ""
        return (f"{_asked(action, out)}: {st}" + (f" ({why})" if why else "") + f": the hand holds a part that goes round a hinge, so it went round with it, its facing turning too{far}: " + say(t, o)
                + f"; {1e3 * float(out.get('goal_off_m') or 0):.0f} mm from the goal")
    if out.get("arc_only_deg") is not None:                  # held, but the arm has next to nothing of the arc from here: it went straight
        return (say(action, {k: v for k, v in out.items() if k != "arc_only_deg"})
                + f"; the hand held a part that goes round a hinge: of that arc the {action.get('hand')} arm's joints allow {float(out['arc_only_deg']):g} deg from there, so it was moved straight")
    s = f"{_asked(action, out)}: {st}" + (f" ({why})" if why else "")
    hands = out.get("hands") or {}
    now = (hands.get(action.get("hand")) or {}).get("xyz") if action.get("hand") in ("left", "right") else None
    gap = ""
    if st == "stopped" and c in ("move", "move_both"):               # how far the hand is from where it was sent, by its place now (the body's own count begins only after its first step)
        two = {action.get("hand"): action} if c == "move" else {h: action.get(h) or {} for h in ("left", "right")}
        far = [(h, (hands.get(h) or {}).get("xyz"), p.get("xyz")) for h, p in two.items()]
        gap = "".join(f"; the {h} hand is at {_xyz_text(x)}, {1e3 * math.dist(x, g):.0f} mm from the goal" for h, x, g in far if x and _three(g))
    if st == "stopped" and why == "end_of_reach" and out.get("reach_x"):
        gap += f"; at that height and side its grip point gets at best (any yaw) to {OW.reach(out)}"
    if st == "refused":
        if why == "IK_UNREACHABLE" and out.get("ik_best_mm") is not None:
            alone = action.get("use") == "arm"                      # 6 of 10 blocks with use='arm' ended here and none tried the whole body after it
            s += (f", nothing moved: from here " + ("the arm alone (use 'arm') cannot bring the hand into that pose" if alone else "the hand cannot take that pose") + "; the nearest it gets is "
                  + (f"{_near(out['ik_best_xyz'])}, " if out.get("ik_best_xyz") else "") + f"{out['ik_best_mm']:.0f} mm / {out.get('ik_best_deg') or 0:.0f} deg away"
                  + ("; with column and waist too (use 'whole') it can take the same pose" if out.get("reach_whole") else
                     f"; the same point can be reached with {' or with '.join(out['reach_turned'])}" + (" (use 'whole')" if alone else "") + (", the joints alone, nothing in the way counted" if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" else "") if out.get("reach_turned") else
                     f"; at that height and side its grip point gets at best (any yaw) to {OW.reach(out)}" + (" with column and waist (use 'whole')" if alone else "") if out.get("reach_x") else ""))
        else:
            m = str(out.get("message") or "")
            s += ", nothing moved: " + (AN.stations(m) if why == "UNKNOWN_STATION" and AN.on() else KL.shown(m, 260))          # (HOST2_KEEP_LOOSE=2: its words whole)
        if out.get("reachable_deg") is not None:
            s += f" (reachable_deg {out['reachable_deg']}{', in one grip: regrip was False' if c == 'turn' and not action.get('regrip') and not out.get('carries') else ''})"
    elif st == "stopped" and why == "contact" and out.get("robot_gives"):      # HOST2_ROBOT_GIVES: not a thing in the way: the end of what this robot can push or pull with
        from rua.bodies._twohand import robot_gives as _RG
        s += ": " + _RG.words(out["robot_gives"], _RG.who(out.get("contact_by"), out.get("contact_on")), (thing(out["contact_with"]) + _piece(out) + (f" at {_xyz_text(out['contact_at'])}" if out.get("contact_at") else "")) if out.get("contact_with") else None) + (
            f", {abs(out['turned_deg']):.0f} deg into the {abs(action.get('angle_deg') or 0):g} deg turn" if c == "turn" and isinstance(out.get("turned_deg"), (int, float)) else "") + _top(out) + gap
    elif st == "stopped" and why == "contact" and out.get("contact_with") is not None:
        on = str(out.get("contact_on") or "").replace("_", " ")
        by = out.get("contact_by")
        held = str(out.get("contact_on") or "").startswith("held ") and by in ("left", "right")      # it was the thing in the hand that met something
        digit = "" if held else TP.digit(by, on)                             # HOST2_TOLD_PLAIN: "the root of the right index finger", as the other lines name it
        s += (f": {str(out['contact_on'])[5:] + ' in the ' + by + ' hand' if held else 'the ' + digit if digit else ('the ' + by + ' arm' if by in ('left', 'right') else 'the robot') + chr(39) + 's ' + on} met {thing(out['contact_with'])}" + _piece(out)
              + (f" at {_xyz_text(out['contact_at'])}" + _off_hand(out, now, by == action.get("hand")) if out.get("contact_at") else "") + ("" if out.get("felt") else f" with {out.get('contact_force_n') or 0:.0f} N")
              + (f", {abs(out['turned_deg']):.0f} deg into the {abs(action.get('angle_deg') or 0):g} deg turn" if c == "turn" and isinstance(out.get("turned_deg"), (int, float)) else "")
              + (f" (this motion ends at {out['contact_limit']:g} N)" if out.get("contact_part") and out.get("contact_limit") else "") + _felt(out) + _top(out) + gap)
    elif st == "stopped" and why == "end_of_reach":
        ln = out.get("line_m")                               # a push / path='straight' keeps its line, as far as the arm can follow it
        s += (f": {out.get('message')}" if out.get("keep_hands") else                     # the base with a hand kept at its place
              f": from here the arm can follow that straight line for {ln[0]:.2f} of its {ln[1]:.2f} m" if ln else ": as near as the hand gets to that pose from here") + gap
    elif st == "stopped" and why in ("goal_inside", "in_the_way") and not out.get("own_part"):             # the goal cannot be had clear of the room, or no way to it was found: the hand went as near as it gets
        s += gap
    elif c == "hand" and st in ("reached", "stopped"):
        f = [k for k, v in (out.get("fingers_stopped") or {}).items() if v]
        on = {}
        for k in f:                                          # what each finger stopped on
            on.setdefault(thing((out.get("stopped_on") or {}).get(k)), []).append(k)
        gap_ = out.get("in_gap") or {}
        s += (": " + "; ".join(f"{', '.join(v)} stopped on {n}" for n, v in on.items()) if f else ": closed to its end" + (
                  f": {thing(gap_['thing'])} was at the point where it closes, " + (gap_["passed"] if gap_.get("passed") else f"narrower than the {gap_['gap_mm']} mm between its two fingers: they passed it on both sides") if gap_ else ", nothing between its fingers")
              if action.get("value") == -1 and not out.get("not_closed") and not (out.get("holding") or (hands.get(action.get("hand")) or {}).get("gripped"))
              else ": closed to its end" if action.get("value") == -1 and not out.get("not_closed") else "")
        if out.get("measured_opening_m") is not None:
            s += f"; opening {1e3 * out['measured_opening_m']:.0f} mm"
        s += "; " + (f"{out['between']} is between its thumb and its fingers{out.get('between_on') or ''}" if out.get("between") and not out.get("holding")      # a fixed part's bar: "holding nothing" was read as missed
                     else in_hand(dict((hands.get(action.get("hand")) or {}), holding=out.get("holding"))))
        if out.get("grip") and (hands.get(action.get("hand")) or {}).get("gripped") and not out.get("holding"):      # HOST2_LEFT_BEHIND: which digits, how much of its weight
            from rua.host2 import left_behind as _LB
            s += _LB.grip_words(out, (hands.get(action.get("hand")) or {}).get("grip_share") is None)
        if out.get("press_off_deg") is not None:                 # HOST2_PRESS_ANGLE: measured, no word about what to do
            from rua.bodies._twohand.press import words as _press_words
            s += _press_words(out)
        if out.get("kept"):                                      # HOST2_SHAPE_KEEPS_PLACE: the arm brought the shape's grip point to where the hand had been sent
            from rua.host2 import shape_place as _SP
            s += _SP.say(out)
        s += f"; its point is now {_xyz_text(now)}" if out.get("point_moved") and now and not (out.get("kept") and not out["kept"].get("stuck")) else ""
    elif c == "press" and st in ("contact", "no_contact"):
        t = out.get("touched") or {}
        s += ": " + (f"touched {thing(t.get('object'))}" + _piece(out) + _across(action, out) + (f" at {_xyz_text(t['at'])}" if t.get("at") else "") + f", went {1e3 * (out.get('depth_m') or 0):.1f} mm in with "
                     f"{out.get('peak_force_n') or 0:.1f} N" if st == "contact" else "met nothing on its way")
    elif c == "turn" and out.get("turned_deg") is not None:
        s += (f": turned {out['turned_deg']:.{int(out['leaned']['n']) if (out.get('leaned') or {}).get('fine') else 0}f} deg" + (f" of the {action.get('angle_deg'):g} deg asked: " + (f"on from there the {action.get('hand')} hand would meet the robot's own {out['own_part']}" if out.get("own_part") else
                    f"the arm's joints, column and waist allow {out['part_deg']:g} deg of it from that pose{_one_grip(action, out)}") if out.get("part_deg") is not None else "")
              + (f" in {out['grips']} grips" if out.get("grips") else "") + (OW.stopped_turn(out, _once_said(out)) if st == "stopped" else "")
              + _thread_way(action, out)
              + (f"; about that axis this hand goes from {min(out['arc_deg']):+.0f} to {max(out['arc_deg']):+.0f} deg of where it began" if len(out.get("arc_deg") or ()) == 2 else "") + _turn_room(out) + _trunk_went(out))
    elif c == "circle" and out.get("rounds_made") is not None and why != "contact":      # (HOST2_CIRCLE)
        s += ": " + str(out.get("message") or "")
    elif c == "actuate" and st == "done":
        s += f"; effect: {out['effect']}" if out.get("effect") else ""
    elif st in ("reached", "done"):
        if out.get("closes_at"):
            s += (f"; {out['closes_same']} would close at that point, " if out.get("closes_same") else "; closing from here: ") + ", ".join(f"{k} at {_xyz_text(p)}" for k, p in out["closes_at"].items())
    else:
        m = str(out.get("message") or "")
        s += ": " + (re.split(r"(?:^|; )(?:went around|in the way|at the goal) ", m)[0] if out.get("went_around") or out.get("in_the_way") or out.get("goal_inside") else m)[:260]
    if out.get("leaned"):                                      # HOST2_POUR_FACTS: the furthest a pour's vessel leaned during this call
        from rua.skills.pour import more as _PM
        s += _PM.leaned_words(out["leaned"])
    s += BI.say(out.get("below"))                              # (HOST2_BELOW_IT)
    s += _way(out, hands) + _item_moved(out.get("item")) + _item_moved((out.get("one_word") or {}).get("cap_moved")) + _knocked_others(out.get("knocked")) + _part_moved(out)
    if out.get("idle_arm"):                                    # (HOST2_IDLE_ARM)
        s += f"; {out['idle_arm']}"
    if out.get("tool_shift"):                                  # HOST2_TOOL_SHIFT: measured by the host
        from rua.skills._tool_words import shift_words
        s += shift_words(out)
    s += "".join((f"; {thing(w)} stands {out['left_on'][w]} now, the {h} hand{_unopened(out)} carries nothing of it" if w in (out.get("left_on") or {}) else      # 264 of
                  f"; the {h} hand no longer holds {thing(w)}, which it held when this call began" + _lost_by(out, w, thing) + _not_opened(out, h)) for h, w in (out.get("left_hand") or {}).items() if w not in (out.get("slipped") or {}).values())      # 12-23 an earlier check
    if out.get("left_behind"):                                 # HOST2_LEFT_BEHIND: measured by the host
        from rua.host2 import left_behind
        s += left_behind.say(action, out, thing)
    still = out.get("still_on") or {}
    s += "".join(f"; {w}: the {h} hand's {still[h]} still press{'es' if still[h] == 'thumb' else ''} on it, its {'fingers' if still[h] == 'thumb' else 'thumb'} no longer" if h in still
                 else f"; {w} is no longer between the {h} hand's thumb and its fingers" for h, w in (out.get("slipped") or {}).items())      # 12-22 an earlier check
    if out.get("cap_count_deg") is not None:
        from rua.skills._levels import counted
        s += _where_it_went(action, out) + f"; cap turned {counted(out['cap_count_deg'], out.get('cap_needed_deg') or 0)} deg" + (" in all" if turn_said() else "") + (" (gripped)" if out.get("cap_gripped") else f" (not gripped{': ' + str(out['cap_grip_why']) if out.get('cap_grip_why') else ''})")
        s += "; the thread let go there and the turn ended with it, the hand still closed on the cap" if out.get("thread_let_go") else ""      # (HOST2_TURN_TO_FREE)
        s += "; the thread is closed there and the turn ended with it, the hand still closed on the cap" if out.get("thread_closed") else ""      # (HOST2_TURN_TO_CLOSED)
        if out.get("cap_above_mm") is not None:            # (HOST2_CAP_THREAD)
            from rua.skills._now import told                # (HOST2_LIMIT_WORDS)
            s += f"; the cap is {told(out['cap_above_mm'], out['cap_thread_mm'], True, False, '{:.0f}'.format)} mm above its seat, not on the thread (it sits on the thread from {out['cap_thread_mm']:.0f} mm down), where no turn counts"
    if out.get("lid_off_at_mm") is not None:              # HOST2_CELL_LID: the step's own lid (no thread): how far it is raised, or that it is off
        from rua.skills._levels import counted as _counted                 # (never "6 of 6" while it is still on: as a thread's count)
        s += (f"; lid raised {_counted(out['lid_raised_mm'], out['lid_off_at_mm'])} mm" if out.get("lid_raised_mm") is not None else
              "; the lid is off its cell" if out.get("cap_on") is False else "") + (" (gripped)" if out.get("cap_gripped") else " (not gripped)")
    if now and (c in ("turn", "press") and st != "refused" or c == "move" and st == "stopped" and not gap):
        s += f"; the hand is at {_xyz_text(now)}"
    return s + (f" [{'; '.join(out['notes'])}]" if out.get("notes") else "")


SYSTEM = """You control one robot in a simulated chemistry lab and carry out ONE step of a lab task by writing short Python blocks.

# The robot
{manual}

# Turns
- You have {turns} turns for this step{wall_note}. Each reply: at most five short lines of thought, then ONE ```python block that is closed with ```. A
  reply without a complete block runs nothing and uses up its turn; of several blocks only the last one runs{cut_note}.
- After each block you get its printed output, one line per robot call (how it ended, what stopped it) and the state, without printing them{pictures}.{target}
- A block may hold several robot calls (up to {prims}{maxp_note}). They run in order; {block_rule} Variables and functions you define stay for later turns.
- Call done() when the step is complete, or cannot be done: it ends the whole step (a block needs no end mark). It counts in a block
  without a robot call, or on the last turn. The step is judged after done(), or
  as the scene stands when the turns are used up.

# Functions (positions in metres, action frame; arguments in [ ] are optional keywords)
How a call is written (not what to do): move('left', [0.45, 0.10, 1.10], fingers='forward', palm='right', speed_m_s=0.2)
{functions}

# Python
- hand is 'left' or 'right'. Names: the functions above, start_state (the state at the start), math, np, ActionError, basic builtins. No
  other imports, no files.
- A wrong argument raises ActionError or TypeError. A refused or stopped motion is not an error: the call returns a dict; look at
  r['status'] (reached, stopped, refused, contact, no_contact{not_run}), r['reason'], r['message']."""
GOES_ON = """one that is refused or stopped does not end the block, the
  next ones can look at its r['status']."""
ENDS_AT_MISS = f"""a move that missed ends them: one that was refused, or stopped more
  than {1e3 * MISS_M:.0f} mm from its goal (not: a push with push_n, a hand on a hinged part, a contact within {1e3 * MISS_M:.0f} mm of the place it was sent to). The robot calls after
  it in the block are not run and do not count; the feedback names them."""
ENDS_AT_LET_GO = GOES_ON + f""" A
  call that would open a hand that holds something is not run, and ends the block, when that hand's last move in it was refused or stopped more than
  {1e3 * LET_GO_M:.0f} mm from its goal (not: a push with push_n, a hand on a hinged part, a contact within {1e3 * MISS_M:.0f} mm of the goal)."""

ENDS_AT_RELEASE = f""" actuate(.., 'release'),
  and a call that would open a hand that holds a tool, are not run, and end the block, when that hand's last move in it was refused or stopped more than {1e3 * TOOL_GO_M:.0f} mm
  from its goal, or the tool gave way more than {1e3 * TOOL_GO_M:.0f} mm in that hand; the next block runs them as asked."""
ENDS_OFF_PLACE = """ actuate(.., 'release') is not run either, and ends the block, when the tip's end
  is not in the release place after the call before it in that block."""      # (HOST2_RELEASE_AT)

ENDS_AT_LOAD = f""" actuate(.., 'release')
  is not run, and ends the block, when that hand's last move in it was refused or stopped more than {1e3 * TOOL_GO_M:.0f} mm
  from its goal, or the tool gave way more than {1e3 * TOOL_GO_M:.0f} mm in that hand; the next block runs it as asked."""

ENDS_AT_HOSE = f""" A call that would open a hand that
  holds a tube end is not run, and ends the block, when that hand's last move in it was refused or stopped more than {1e3 * TOOL_GO_M:.0f} mm from its goal, by a contact too; the next block runs it as asked."""


def over_ends() -> bool:
    """HOST2_OVER_ENDS=1 (read here, on the driver's side; default 0): a step whose clock ran out within a call that raised ends there.  Before, the session went on and every further
    turn was refused with EPISODE_OVER: 9 turns of one scrape and 4 of one door in the exams of 12-23, 18 turns in 4 of the first 1338 verbs of run3.  Judged as before."""
    return os.environ.get("HOST2_OVER_ENDS", "0") == "1"


class HostLink:
    """The /rua/* routes of one open episode on a host2 host (rua/host2/client.Client)."""

    def __init__(self, client, ep: str):
        self.c, self.ep = client, ep

    def _post(self, path, body=None):
        from rua.host2.client import HostError
        try:
            return self.c.post(path, dict(body or {}, ep=self.ep))
        except HostError as e:
            code = (e.body or {}).get("error") if isinstance(e.body, dict) else None
            if code == "EPISODE_OVER":
                self.over = (re.search(r"\((\w+)\)\s*$", str((e.body or {}).get("message") or "")) or [None, "episode_over"])[1]
            if code in ("CONTRACT", "EPISODE_OVER"):
                raise SB.ActionError(f"{code}: {(e.body or {}).get('message')}"[:800]) from None
            raise InfraError(f"{path}: {e}") from None
        except OSError as e:
            raise InfraError(f"{path}: {type(e).__name__}: {e}") from None

    def act(self, action):
        return self._post("/rua/act", {"action": action})

    def observe(self):
        return self._post("/rua/observe")

    def check(self):
        return self._post("/rua/check")

    def reward(self):
        """The open verb's training signal now (12-22, rua/rl_lab/CONTRACT.md: POST /rua/x/reward -> {phi, stage, terms, success, code,
        events}); None when this host does not serve it.  Read only: no physics step, never shown to the model."""
        try:
            return self._post("/rua/x/reward")
        except Exception as exc:      # noqa: BLE001 - a host (or a test's stand-in) without the route; a dead host shows at the next control
            return None if "404" in str(exc) or "no route" in str(exc).lower() else {"lost": f"{type(exc).__name__}: {exc}"[:300]}      # 12-22: said in the verb's row

    def info(self):
        return self.c.get("/rua/info")

    def manual(self, verb_class):
        """The body's manual for this kind of step: {"text", "controls": {control: meaning}, "points": {shape: grip point}} (the short form, the default) or one text
        (RUA_MANUAL=full: the whole manual, for a model with a long context; also what a host without the short form serves)."""
        r = self.c.post("/rua/x/manual", {"verb_class": verb_class, "form": os.environ.get("RUA_MANUAL") or "short"})
        return {"text": r.get("text") or "", "controls": r["controls"], "points": r.get("points")} if r.get("controls") else (r.get("text") or "")


class StandIn:
    """A model stand-in for tests and no-model smokes: replays the given replies (a list of texts, or a callable(contents) -> text
    deciding from what a model would see).  Never a model."""
    provider, model = "standin", "no-model"

    def __init__(self, replies):
        self.replies, self.seen, self.call_ids = replies, [], []

    def generate(self, contents, system=None, purpose=None):
        self.seen.append((list(contents), system, purpose))
        self.call_ids.append(f"standin-{len(self.seen)}")
        if callable(self.replies):
            text = self.replies(contents)
        else:
            text = self.replies.pop(0) if self.replies else "```python\ndone()\n```"
        return type("Reply", (), {"text": text, "input_tokens": None, "output_tokens": None})()


CAMERAS_NOTE = ("== CAMERAS ==\nEach message ends with the pictures the robot's cameras take at that moment: the head camera looks forward and "
                "down at what is in front of the chest, each wrist camera looks along its hand. Simple rendering: flat colours, no "
                "textures. The keys of instrument panels are painted as flat rectangles at their real places: the key(s) this step names "
                "in orange, the others in light blue. Only the newest pictures are sent.")


def _default_eyes():
    from rua.host2.vision import eyes as EY
    return EY.default()


class StepSession:
    def __init__(self, link, start: dict, model, *, turns=TURNS, prims_per_snippet=PRIMS_PER_SNIPPET, snippet_wall_s=SNIPPET_WALL_S,
                 step_wall_s=STEP_WALL_S, out_dir=None, log=print, info=None, manual=None, eyes=None):
        self.link, self.start, self.model = link, dict(start), model
        # 12-21 camera pictures (rua/host2/vision): eyes.frames(link) -> [(camera name, jpeg bytes)]; None = text only, as before
        self.eyes = eyes if eyes is not None else _default_eyes()
        self.frames_s = 0.0
        self.turns, self.prims_per_snippet = turn_budget(turns, model, self.start.get("verb_class"), self.start.get("turns_as")), int(prims_per_snippet)
        self.snippet_wall_s, self.step_wall_s = float(snippet_wall_s), float(step_wall_s)
        self.out_dir, self.log = out_dir, log
        self.info = info if info is not None else link.info()
        self.controls = tuple(c for c in self.info.get("controls") or TC.CONTROLS if c in TC.FIELDS)
        man = manual if manual is not None else link.manual(self.start.get("verb_class"))
        self.short = isinstance(man, dict)                            # 12-22: the short form carries the controls' meanings
        self.manual = (man.get("text") or "") if self.short else man
        self.meanings = dict(control_meanings(), **(man.get("controls") or {})) if self.short else control_meanings()
        if TC.MOVE_OPEN and self.meanings.get("move"):
            self.meanings = dict(self.meanings, move=opens_first(self.meanings["move"]))
        self.points = (man.get("points") if self.short else None) or {}         # where the pads of each closing shape meet (hand_words.py)
        self.items, self.timing, self.actions = [], [], []
        self.calls, self.tool_wall, self.rejected, self.errors = 0, 0.0, 0, 0
        self.over, self.done_called, self.error = None, False, None
        self.last = None               # HOST2_LOST_TURNS: the last turn this step may have after a loss
        self.watch = None              # (labtask/hopeless.py, training only): asked before every turn, True: the try is as good as lost and ends
        self.phis = []                 # 12-22: the verb's training signal after turn 0 (the start), 1, 2 ... (reward_mark)
        self.tells = False             # the feedback ends with a [target] line (run)
        self.turn = None
        self.start["state"] = self.state_now = HW.shown(self.points, (start or {}).get("state") or {})
        if callable(getattr(self.eyes, "about", None)):                        # RUA_CLOSE_VIEW=1: the pictures are cut out around what this step names
            self.eyes.about(self.start.get("instruction"), self.info.get("body"), lambda: (self.state_now or {}).get("base"))
        self.quiet = QU.on(self.start.get("verb_class"), self.eyes)            # (RUA_PICTURE_TELLS, default none): the text leaves to the pictures how the thing is
        self.box = SB.Sandbox(self.functions(), wall_s=self.snippet_wall_s, infra_types=(InfraError,))

    # ------------------------------------------------------------------ the namespace
    def cap(self) -> int:
        """The number of the last turn this step may have."""
        return self.turns if self.last is None else self.last

    def limit(self) -> str:
        """HOST2_LOST_TURNS: sets the last turn after a loss, takes it back when a hand has the thing again; the feedback's line about it, or ""."""
        if not lost_turns() or not self.phis or self.over is not None or self.phis[-1].get("phi") is None:           # (a reading that was lost says nothing about the thing)
            return ""
        cls, now, begin = self.start.get("verb_class"), self.phis[-1], self.phis[0] if self.phis[0].get("turn") == 0 else None
        what = lost_what(cls, now, begin)
        worse = lost_what(cls, dict(now, events=[e for e in now.get("events") or [] if not (e.get("own") and e.get("kind") == "knocked_over")]), begin)      # more than its own fall
        what, end = worse or what, self.calls + lost_turns(fell=bool(what) and not worse)
        if what and end < (self.turns if self.last is None else self.last):                                          # (the fall stays listed: a later turn never puts the end off; a spill after it brings it nearer)
            self.last = end
            return f"[turns] {what}: turn {self.last} is now the last one of this step"
        if not what and self.last is not None:
            self.last = None
            return f"[turns] {_no_hold.again(now)}: turn {self.turns} is the last one of this step"
        return ""

    def _gate(self, kind):
        t = self.turn
        if t is None:
            raise SB.CapExceeded("session functions run only inside a block")
        if self.box.elapsed() > self.snippet_wall_s:
            raise SB.CapExceeded(f"run-time cap of this block ({self.snippet_wall_s:.0f} s) reached; nothing more runs")
        if self.tool_wall + self.box.elapsed() > self.step_wall_s:
            t["wall_cap"] = True
            raise SB.CapExceeded(f"step run-time cap ({self.step_wall_s:.0f} s) reached")
        if kind == "prim" and t["prims"] >= self.prims_per_snippet:
            raise SB.CapExceeded(f"at most {self.prims_per_snippet} primitives per block; the next primitive was not run")
        if kind == "state" and t["state_calls"] >= STATE_CALLS_PER_SNIPPET:
            raise SB.CapExceeded(f"at most {STATE_CALLS_PER_SNIPPET} state() calls per block")
        if kind == "look" and t.get("looks", 0) >= LOCATE_CALLS_PER_SNIPPET:
            raise SB.CapExceeded(f"at most {LOCATE_CALLS_PER_SNIPPET} locate() / seen() calls per block")

    def _primitive(self, control):
        pos = by_place(control)
        fields = TC.FIELDS[control]

        def prim(*args, **kw):
            if self.turn is not None and self.turn.get("missed") and control != "done":      # HOST2_STOP_ON_MISS: the block ended at a move that missed
                self.turn["not_run"].append(control + (f"({args[0]})" if args and isinstance(args[0], str) else f"({kw['hand']})" if isinstance(kw.get("hand"), str) else ""))
                if len(self.turn["not_run"]) >= NOT_RUN_MAX:
                    raise SB.Stop("the block ended at the call that was not run; nothing more runs" if self.turn.get("kept") and tool_waits() else
                                  "the block ended at the hand that was not opened; nothing more runs" if self.turn.get("kept") else "the block ended at the move that missed; nothing more runs")
                return Outcome({"control": control, "status": "not_run"})
            notes = []
            kind, args, kw = HW.loose(control, args, kw, fields | (set(HW.FACING) if control in FACING_OF else set()), notes)
            if kind != control:                                       # move_both with one hand
                return self.box.table[kind][0](*args, **kw)
            args, kw = unpack_poses(control, args, kw)
            if control == "base":
                args, kw = base_call(args, kw, self.state_now)
            if control == "hand":
                said = kw.get("value") is not None or len(args) > 2 or (len(args) == 2 and not isinstance(args[1], str))
                args, kw = hand_call(args, kw, self.state_now)
                if not said and kw.get("value") == 1.0:
                    notes.append("no value given and nothing at its grip point: the shape is taken open")
            if control == "move" and TC.MOVE_OPEN:                    # HOST2_MOVE_OPEN: the opening first, as a hand call of its own
                first = opening_of(kw, args[0] if args else kw.get("hand"), self.state_now, notes)
                if first is not None:
                    self.turn["leaves"] = True                        # (shape_place.LEAVING, earlier checks: the place it leaves is not kept, nor asked for room)
                    try:
                        o = self.box.table["hand"][0](first[0], first[1], **({"value": first[2]} if first[2] is not None else {}))
                    finally:
                        self.turn.pop("leaves", None)
                    if o.get("status") == "not_run":
                        return Outcome({"control": control, "status": "not_run"})
            if len(args) > len(pos):
                raise TypeError(f"{control}() takes {len(pos)} positional argument(s) ({', '.join(pos) or 'none'}); "
                                "the other fields are keyword arguments")
            twice = set(kw) & set(pos[:len(args)])
            if twice:
                raise TypeError(f"{control}() got {sorted(twice)} twice, by position and by name")
            bad = set(kw) - fields - (set(HW.FACING) if control in FACING_OF else set())
            if bad:
                other = {k: [c for c in self.controls if k in TC.FIELDS[c]] for k in sorted(bad)}
                raise TypeError(f"{control}() got unknown argument(s) {sorted(bad)}; it takes: {', '.join(k for k in short_signature(control).split('(', 1)[1][:-1].replace('[', '').replace(']', '').split(', ') if k)}"
                                + "".join(f"; {k} belongs to {', '.join(c)}" for k, c in other.items() if c))
            asked = {"control": control, **{k: _plain(v) for k, v in zip(pos, args)},
                     **{k: _plain(v) for k, v in kw.items() if v is not None}}
            if control in ("move", "move_both"):                              # a thing in the hand, and the words of its present turn: that turn is kept
                for side, pose in ([(asked.get("hand"), asked)] if control == "move" else [(k, asked[k]) for k in ("left", "right") if isinstance(asked.get(k), dict)]):
                    v = ((self.state_now or {}).get("hands") or {}).get(side) or {}
                    kept = HW.held_turn(pose, v.get("quat_xyzw")) if v.get("holding") or v.get("gripped") else None
                    if kept is not None:
                        for k in HW.FACING:
                            pose.pop(k, None)
                        pose["quat_xyzw"] = kept[0]
                        if kept[1] > 2.0:
                            notes.append(f"the {side} hand has something in it and " + (f"is turned about the vertical only: how it leans is kept ({kept[1]:.0f} deg off those exact directions)" if kept[2]
                                         else f"is turned so already ({kept[1]:.0f} deg off those exact directions): its turn is kept"))
            lost = HW.angle_note(asked, (((self.state_now or {}).get("hands") or {}).get(asked.get("hand")) or {}).get("quat_xyzw")) if control == "move" else None
            if lost:
                notes.append(lost)
            if control == "hand" and keeps_hold(self.start.get("verb_class")) and asked.get("hand") in self.turn["off"]:
                held = lets_go(asked, self.state_now)                  # not "thing": that is this file's function, called below
                if held:
                    self.turn["missed"], self.turn["kept"] = True, f"the {asked['hand']} hand, which holds {held}, was not opened: its last move, {self.turn['off'][asked['hand']]}"
                    self.turn["not_run"].append(f"hand({asked['hand']})")
                    return Outcome({"control": control, "status": "not_run"})
            if control in (("actuate",) if load_waits(self.start.get("verb_class")) else ("hand", "actuate")) and (line_waits(self.start.get("verb_class")) or control == "actuate" and self.turn.get("off_place")) and (why := tool_away(asked, self.state_now, self.turn)):      # (HOST2_STOP_RELEASE)
                self.turn["missed"], self.turn["kept"] = True, why
                self.turn["not_run"].append(f"{control}({asked['hand']}{', release' if control == 'actuate' else ''})")
                return Outcome({"control": control, "status": "not_run"})
            if control == "done" and self.calls < self.cap() and len(self.actions) == self.turn["executed"]:
                self.turn["calls"].append("done(): left out: it ends the whole step, not the block, and no outcome of a robot call has been read yet in this step; "      # 19 of the
                                          f"{self.cap() - self.calls} more turn(s) are left")                                                         # 20 steps of run1 that ended so failed
                return Outcome({"control": "done", "status": "left_out"})
            if control == "done" and self.calls < self.cap() and self.turn["executed"] and os.environ.get("RUA_DONE_ALONE", "1") != "0":       # 121 of the 126 verbs run1 ended this way
                self.turn["calls"].append("done(): left out: it ends the whole step, and the outcome of this block's robot call(s) has not been read yet; "                    # before their last turn had failed
                                          f"{self.cap() - self.calls} more turn(s) are left; done() counts in a block without a robot call")
                return Outcome({"control": "done", "status": "left_out"})
            action, asked = self._sent(asked)
            if control == "hand" and self.turn.get("leaves"):
                from .shape_place import LEAVING
                action = dict(action, note=LEAVING)
            self._gate("prim")
            self.turn["prims"] += 1
            t0 = time.time()
            with self.box.in_tool():
                try:
                    while True:
                        try:
                            r = self.link.act(action)
                            break
                        except SB.ActionError as exc:
                            if len(notes) < 8 and HW.fit(action, exc, notes):              # a number outside its range: the nearest allowed one, said in the feedback
                                asked.update({k: action[k] for k in action if k in asked and k not in ("xyz", "left", "right", "center", *HW.FACING, "quat_xyzw")})
                                continue
                            self.turn["calls"].append(f"{_asked(asked)}: not run, ActionError: {str(exc)[:200]}")
                            raise
                    part = turn_part(action, r.get("outcome") or {})
                    if part is not None:                              # what the joints allow of it is made, and the line says how much that is
                        r1 = self.link.act(dict(action, angle_deg=part))
                        o1 = r1.get("outcome") or {}
                        if o1.get("status") != "refused":
                            r = dict(r1, outcome=dict(o1, part_deg=part, **({"own_part": r["outcome"]["own_part"]} if r["outcome"].get("own_part") else {}), **({"status": "stopped", "reason": "in_the_way" if r["outcome"].get("own_part") else "joint_limit"} if o1.get("status") == "reached" else {})))
                    near = move_part(action, r.get("outcome") or {})
                    if near is not None:                              # the same for a move that is a little too far: as near as the hand gets, and the line says how much is missing
                        r1 = self.link.act(dict(action, xyz=near))
                        o1 = r1.get("outcome") or {}
                        if o1.get("status") != "refused":
                            r = dict(r1, outcome=dict(o1, **({"status": "stopped", "reason": "end_of_reach"} if o1.get("status") == "reached" else {}), reach_x=(r.get("outcome") or {}).get("reach_x")))
                finally:
                    self.turn["prim_s"] = self.turn.get("prim_s", 0.0) + time.time() - t0
            before = self.state_now
            if r.get("state"):
                self.state_now = HW.shown(self.points, r["state"])
            out = AG.plain(self._seen_out(r.get("outcome") or {}, action, before), asked, near)              # HOST2_ASKED_GOAL: a move made again to a nearer place: how far it is from the one asked
            if notes:
                out["notes"] = notes if not out.get("not_closed") else [x for x in notes if not x.startswith("no value given")]          # (the fingers stayed)
            self.turn["executed"] += 1
            self.actions.append({"action": action, "status": out.get("status"), "reason": out.get("reason"),
                                 "steps": out.get("steps"), "wall_s": out.get("wall_s")})
            self.turn["calls"].append(say(asked, out) + (frame_shift(before, self.state_now) if control == "base" else CS.words(asked, out, before)))          # (HOST2_CAME_SHUT)
            self.one_word = getattr(self, "one_word", False) or "one_word" in out               # HOST2_ONE_WORD: the host has it on
            if stops_on_miss() and missed(asked, out):
                self.turn["missed"] = len(self.turn["calls"])
            if keeps_hold(self.start.get("verb_class")) and control in ("move", "move_both"):
                for side in [asked.get("hand")] if control == "move" else ["left", "right"]:
                    one = asked if control == "move" else dict(asked[side], control="move", hand=side) if isinstance(asked.get(side), dict) else {}
                    if one and missed(one, out, LET_GO_M):
                        self.turn["off"][side] = f"call {len(self.turn['calls'])}, {_how_far(one, out)}"
                    else:
                        self.turn["off"].pop(side, None)
            self.turn["off_place"] = dict(out["off_place"], call=len(self.turn["calls"])) if isinstance(out.get("off_place"), dict) else None      # (HOST2_RELEASE_AT)
            if line_waits(self.start.get("verb_class")):
                for side in [asked.get("hand")] if control == "move" else ["left", "right"] if control == "move_both" else []:
                    one = asked if control == "move" else dict(asked[side], control="move", hand=side) if isinstance(asked.get(side), dict) else {}
                    if one and (why := short_of(one, out)):
                        self.turn["short"][side] = f"that hand's last move, call {len(self.turn['calls'])}, {why}"
                    elif one:
                        self.turn["short"].pop(side, None)
                v = out.get("tool_shift") or {}
                if float(v.get("mm") or 0.0) > 1e3 * TOOL_GO_M:             # (a later move that gets there brings the hand to its goal, not the tip)
                    self.turn["swung"][v.get("hand")] = f"in call {len(self.turn['calls'])} it gave way in that hand, its tip's end {v['mm']:.0f} mm from where that hand would have it"
            if control == "done" or (self.state_now or {}).get("over"):
                self.over = "done" if control == "done" else (self.state_now or {}).get("over")
                self.done_called = control == "done"
                if control == "done":
                    raise SB.Stop("done() called: the step is over")
            out = PM.plain(AG.turned(out, asked), thing)                                 # HOST2_PLAIN_MESSAGE: what the policy's code prints names things as the line above does
            out = Outcome(SB.freeze(QU.data(out) if self.quiet else out))
            if self.over:
                raise SB.Stop(f"the step is over ({self.over}); nothing more runs")
            return out
        prim.__name__ = control
        return prim

    def _sent(self, asked: dict) -> tuple:
        """(the action the host gets, the action as asked with its orientation as a quaternion).  The model's positions are of a hand's grip
        point (hand_words.py), the host's of the point its move places; directions become one orientation; a turn without a centre goes about
        the grip point."""
        H = (self.state_now or {}).get("hands") or {}

        def pose(side, a):
            now = H.get(side) or {}
            face = any(a.get(k) is not None for k in HW.FACING)
            q = HW.orientation(a, now.get("quat_xyzw"))
            b = {k: v for k, v in a.items() if k not in HW.FACING}
            if face and q:
                b = {k: v for k, v in b.items() if k not in ("yaw_deg", "pitch_deg", "roll_deg")}
                b["quat_xyzw"] = q
            off = HW.offset(self.points, side, now)
            c = dict(b)
            if off and _three(a.get("xyz")) and (q or now.get("quat_xyzw")):
                c["xyz"] = HW.shift(_three(a["xyz"]), q or now["quat_xyzw"], off, -1.0)
            return c, b
        c = asked["control"]
        if c == "move":
            return pose(asked.get("hand"), asked)
        if c == "move_both":
            two = {s: pose(s, asked[s]) for s in ("left", "right") if isinstance(asked.get(s), dict)}
            return dict(asked, **{s: v[0] for s, v in two.items()}), dict(asked, **{s: v[1] for s, v in two.items()})
        if c == "press" and any(asked.get(k) is not None for k in HW.FACING):
            a, b = pose(None, asked)
            return a, b
        if c == "turn" and asked.get("center") is None and not asked.get("regrip"):
            now = H.get(asked.get("hand")) or {}
            if str(now.get("gripped") or "").endswith("_cap"):                    # a gripped cap turns about its own middle (the body's default)
                return dict(asked), asked
            if HW.offset(self.points, asked.get("hand"), now) and now.get("xyz"):
                return dict(asked, center=now.get("pads_xyz") or now["xyz"]), asked
        return dict(asked), asked

    def _seen_out(self, out: dict, action: dict, before: dict) -> dict:
        """The host's outcome with its hand positions at the grip point (hand_words.py), as the state shows them."""
        out = dict(out)
        H = (self.state_now or {}).get("hands") or {}
        if action.get("control") not in ("hand", "fingers"):      # a door's bar or a knob that left the fingers during this call
            gone = {h: v["between"] for h, v in ((before or {}).get("hands") or {}).items() if (v or {}).get("between") and H.get(h) and not H[h].get("between")}
            if gone:
                out["slipped"] = gone
                out["still_on"] = {h: H[h]["one_side"][0] for h in gone if H[h].get("one_side")}
        if isinstance(out.get("hands"), dict):
            out["hands"] = {s: dict(v, **{k: H[s][k] for k in ("xyz", "grip_xyz", "shape", "gripped", "grip_share", "pressed", *(OW.STATE_KEYS if "one_word" in out else ())) if k in (H.get(s) or {})}) for s, v in out["hands"].items()}
        side, best = action.get("hand"), out.get("ik_best_xyz")
        was = ((before or {}).get("hands") or {}).get(side) or {}
        off = HW.offset(self.points, side, was)
        if out.get("reason") == "IK_UNREACHABLE" and out.get("message"):                  # its numbers are the body's own point, not the one asked
            out["message"] = re.sub(r" at \[[^\]]*\]", "", str(out["message"]))
        if off and _three(best):
            out["ik_best_xyz"] = HW.shift(best, HW.orientation(action, was.get("quat_xyzw")) or was.get("quat_xyzw"), off)
        h = H.get(side) or {}
        if action.get("control") == "move" and out.get("status") == "reached" and not out.get("keeps_place") and h.get("shape") == "open" and not h.get("holding") and h.get("xyz") and h.get("quat_xyzw") and off:
            shut = ("power", "pinch") + (("tripod",) if "tripod" in self.points else ())          # (tripod: a body that has it)
            same = [k for k in shut if self.points.get(k) == self.points.get("open")]                   # where the pads of the other closing shapes would meet from here
            kind = self.start.get("verb_class") or ""
            fine = ("tip",) if kind in ("uncap", "recap") else ("nip",) if kind in ("connect", "disconnect") and os.environ.get("HOST2_RARE_FACTS", "0") == "1" else ()     # (nip: the one shape that keeps a 3.2 mm tube)
            ways = [k for k in shut + fine if k not in same]
            out["closes_same"] = " and ".join(same)
            out["closes_at"] = {k: HW.shift(HW.shift(h["xyz"], h["quat_xyzw"], off, -1.0), h["quat_xyzw"], HW.offset(self.points, side, {"shape": k})) for k in ways if k in self.points}
        if action.get("control") in ("hand", "fingers") and off != HW.offset(self.points, side, H.get(side) or {}):
            out["point_moved"] = True
        out.update(BI.after(action, out, H))                     # HOST2_BELOW_IT: a move that fell short says what lies under the thing its hand holds
        return out

    def functions(self) -> dict:
        """name -> (callable, signature, meaning); the system text is made from this table (text and namespace cannot drift)."""
        f = {}
        for c in self.controls:
            f[c] = (self._primitive(c), signature(c), self.meanings.get(c, ""))

        def state():
            self._gate("state")
            self.turn["state_calls"] += 1
            with self.box.in_tool():
                st = self.link.observe().get("state") or {}
            self.state_now = st = HW.shown(self.points, st)
            return State(SB.freeze(QU.data(compact_state(st)) if self.quiet else compact_state(st)))
        f["state"] = (state, "state()", "the robot's state now: {'hands': {'left': {xyz, ypr_deg, shape, opening_m, holding}, 'right': ..}, 'base': "
                      "{station, u_m, v_m, yaw_deg}, 'posture': {height_m, lean_deg, turn_deg}}")
        if callable(getattr(self.eyes, "locate", None)):
            f["locate"] = (self._locate, "locate(name)", "where a thing is, as the cameras see it now: a container ('" + "vial_1" + "'), 'cap of X', a door / "
                           "lid / sash grip ('door of X'), a panel key ('key_a of X'), 'valve of X', a place ('hood_pad:P1'), an instrument; names as in the "
                           "instruction and the facts. Returns {seen, xyz (centre), size_m, ..., seen_by {camera: visible part}, dist_m {hand: from "
                           "its grip point}}, measured to 1 .. 4 mm; {'seen': False} when no camera sees it now.")
            f["seen"] = (self._seen, "seen()", "names and places of the things the cameras see now, nearest first.")
        return f

    # ------------------------------------------------------------------ what the cameras measure
    def _look_call(self, fn):
        self._gate("look")
        self.turn["looks"] = self.turn.get("looks", 0) + 1
        with self.box.in_tool():
            try:
                return SB.freeze(fn())
            except (InfraError, SB.ActionError):
                raise
            except Exception as exc:      # noqa: BLE001 - as for the pictures: a measurement the program cannot make is not the model's doing
                raise InfraError(f"camera measurement: {type(exc).__name__}: {exc}") from None

    def _locate(self, name):
        if not isinstance(name, str) or not name.strip():
            raise TypeError("locate(name) takes one name (a string)")
        r = self._look_call(lambda: self.eyes.locate(self.link, [name])[0])
        if not r.get("seen"):
            self.turn.setdefault("looked", []).append(f"{r.get('name') or name}: not seen ({r.get('why') or 'no camera sees it now'})")
            return {"name": r.get("name") or name, "seen": False, "why": r.get("why") or "no camera sees it now"}
        out = {"name": r["name"], "seen": True, "xyz": r.get("xyz")}
        out.update({k: r[k] for k in ("size_m", "top_z", "bottom_z", "long_dir", "out_dir", "axis_dir") if r.get(k) is not None})
        out["seen_by"] = r.get("by") or {}
        out["dist_m"] = {h: round(math.dist(v["xyz"], r["xyz"]), 3) for h, v in ((self.state_now or {}).get("hands") or {}).items() if v.get("xyz") and r.get("xyz")}
        self.turn.setdefault("looked", []).append(f"{r['name']}: centre {_xyz_text(r.get('xyz'))}" + "".join(f", {n} {out[k]}" for k, n in (("size_m", "size"), ("top_z", "top z"), ("bottom_z", "bottom z")) if k in out))
        return out

    def _seen(self):
        r = self._look_call(lambda: self.eyes.seen(self.link))
        return [{"name": x["name"], "xyz": x["xyz"]} for x in r.get("things") or []]

    # ------------------------------------------------------------------ text
    def system(self) -> str:
        rows = []
        for name, (_, sig, mean) in self.box.table.items():
            rows.append(f"- {short_signature(name) if self.short and name in TC.FIELDS else sig}: {mean}")
        caps = self.info.get("caps") or {}
        wall, cut = getattr(self.model, "verb_wall_s", None), getattr(self.model, "max_tokens", None)
        left = ((self.start or {}).get("state") or {}).get("remaining_steps") or caps.get("max_primitives")       # 12-22: the same number as the state's "robot calls left"
        return SYSTEM.replace(THOUGHT["five"][0], thought()[0]).format(manual=str(self.manual).strip() or "(no manual served)", turns=self.turns, prims=self.prims_per_snippet,
                             wall_note=(f" and {float(wall) / 60:.0f} minutes in all" if wall else "") + lost_rule(self.start.get("verb_class")),
                             cut_note=f"; a reply is cut off after {int(cut)} tokens" if isinstance(cut, int) and cut > 0 else "",
                             pictures=", then the new pictures" if self.eyes else "",
                             target="\n  The line [target] says where the thing this step is about stands now, as the lab measures it." if self.tells else "",
                             maxp_note=f", {left} in the step" if left else "", functions="\n".join(rows),
                             block_rule=(ENDS_AT_MISS if stops_on_miss() else ENDS_AT_LET_GO if keeps_hold(self.start.get("verb_class")) else GOES_ON) + (ENDS_AT_RELEASE + (ENDS_OFF_PLACE if os.environ.get("HOST2_RELEASE_AT", "0") == "1" else "") if tool_waits(self.start.get("verb_class")) else ENDS_AT_LOAD if load_waits(self.start.get("verb_class")) else ENDS_AT_HOSE if hose_waits(self.start.get("verb_class")) else ""),
                             not_run=", not_run" if stops_on_miss() or keeps_hold(self.start.get("verb_class")) or line_waits(self.start.get("verb_class")) else "")

    def header(self) -> list:
        s = self.start
        return [f"== THE STEP ({s.get('verb_class')}) ==\nInstruction: {s.get('instruction')}",
                "== FACTS (measured as the step starts: until something moves, locate() gives the same places; positions and directions in the action frame, metres) ==\n" + (s.get("facts") or "(none)"),
                "== THE START (also in the variable start_state) ==\n[state] " + state_line(s.get("state") or {})] + ([getattr(self.eyes, "note", None) or CAMERAS_NOTE] if self.eyes else []) + ([self.earlier] if getattr(self, "earlier", None) else [])      # (labtask/earlier.py): how an earlier try from this start began

    def reward_mark(self):
        """12-22 (rua/rl_lab/CONTRACT.md): the verb's training signal after the turn just run (turn 0 = the start) is kept in the record
        ('reward'); the model never sees it.  A link or a host without the route: nothing is kept, the session runs as before.
        Returns the feedback's line on where the verb's thing stands now ('[target] ...', from the same reading's "now": rua/skills/_now.py:
        measured facts, no signal), or ''."""
        f = getattr(self.link, "reward", None)
        r = f() if callable(f) else None
        if isinstance(r, dict) and r.get("lost"):                               # the signal could not be read: the row says so and the verb teaches nothing (rl_lab/reward.py)
            self.phis.append({"turn": self.calls, "lost": str(r["lost"])[:300]})
        if not isinstance(r, dict) or r.get("phi") is None:
            return ""
        self.phis.append({"turn": self.calls, **{k: r.get(k) for k in ("phi", "stage", "terms", "success", "code", "events", "now", "now_error") if k in r}})
        return target_line(r.get("now"))

    def look(self) -> list:
        """The body's camera pictures now, as message parts (label, picture, label, picture ...); [] without eyes."""
        if self.eyes is None:
            return []
        t0 = time.time()
        try:
            shots = self.eyes.frames(self.link)
        except InfraError:
            raise
        except Exception as exc:      # noqa: BLE001 - a turn without its pictures is not a turn of this run
            raise InfraError(f"camera pictures: {type(exc).__name__}: {exc}") from None
        self.frames_s += time.time() - t0
        parts = ["== CAMERAS NOW =="]
        for name, jpg in shots:
            parts += [name if name.endswith(":") else f"{name} camera:", {"jpeg": jpg}]
        return parts

    def contents(self, head, frames=()) -> list:
        results = [i for i, it in enumerate(self.items) if it["kind"] == "result"]
        whole = old_turns() == "whole"
        keep = set(results if whole else results[-KEEP_RESULTS:])
        parts = list(head)
        for i, it in enumerate(self.items):
            if it["kind"] == "reply":
                old = not whole and it["turn"] <= self.calls - KEEP_REPLIES        # 12-22: an older turn is shown by its code, a cut one by one line
                parts.append(f"== YOUR TURN {it['turn']}{' (its code)' if old and not it.get('cut') else ''} ==\n"
                             + ("(a long text, cut off before its block)" if it.get("cut") else code_only(it["text"]) if old else it["text"]))
            else:
                txt = it["text"]
                txt = dated(txt, it["turn"]) if whole else txt if i in keep else shortened(txt)
                parts.append(f"== FEEDBACK {it['turn']} ==\n" + txt)
        parts += list(frames)
        parts.append(f"== YOUR TURN {self.calls + 1} of {self.cap()} ==\n{thought()[1]}, then one ```python block.")
        return parts

    # ------------------------------------------------------------------ run
    def _not_run_line(self) -> str:
        n = self.turn["not_run"]
        if n and self.turn.get("kept"):
            return f"\n[not run: {len(n)} robot call{'s' if len(n) > 1 else ''}: {', '.join(n[:8])}{', ..' if len(n) > 8 else ''}; {self.turn['kept']}]"
        return f"\n[not run: {len(n)} robot call{'s' if len(n) > 1 else ''} after call {self.turn['missed']}, which missed: {', '.join(n[:8])}{', ..' if len(n) > 8 else ''}]" if n else ""

    def run_snippet(self, code):
        self.turn = {"prims": 0, "executed": 0, "state_calls": 0, "calls": [], "wall_cap": False, "not_run": [], "off": {}, "short": {}, "swung": {}}
        res = self.box.run(code)
        self.tool_wall += res.wall_s
        tm = {"tool_s": round(res.wall_s, 3), "n_prims": self.turn["executed"], "prim_s": round(self.turn.get("prim_s", 0.0), 3)}
        if res.rejected:
            self.rejected += 1
            tm["rejected"] = res.error[:200]
        elif res.error and not res.stopped:
            self.errors += 1
            tm["error"] = res.error[:200]
        if res.infra is not None:
            self.turn = None
            raise res.infra
        lines = []
        if res.rejected:
            lines.append("[refused, nothing ran] " + res.error + ("; the block holds a call in tags (<function ..>, <parameter ..>): only Python is read here, a call is written as "
                                                                  "move('left', [x, y, z], ...)" if re.search(r"<(function|parameter|tool_call|function_\w+)\b", str(code)) else ""))
        else:
            if res.stdout:
                lines.append("[output]\n" + res.stdout)
            if res.value is not None and not (self.turn["calls"] and res.value.lstrip("([").startswith("{'control': ")):     # the robot calls' own outcomes (one, or `tuck(), base(..)`): below
                lines.append("[value] " + res.value)
            shown = [x for x in self.turn.get("looked") or [] if x.split(":", 1)[0] not in (res.value or "") + (res.stdout or "")]
            if shown:                                                  # a look whose result the block neither printed nor returned
                lines.append("[locate] " + "\n[locate] ".join(shown))
            if res.error:
                lines.append(("[stopped] " if res.stopped else "[error] ") + res.error)
            if not (res.stdout or res.value is not None or res.error):
                lines.append("[ran, no output]")
        if self.turn["not_run"]:
            tm["not_run"] = len(self.turn["not_run"])
        if self.turn["calls"]:
            lines.append("[robot calls]\n" + "\n".join(f"{i}. {c}" for i, c in enumerate(OW.once(self.turn["calls"], getattr(self, "one_word", False)), 1)) + self._not_run_line())
        else:
            lines.append("[robot calls] none")
        if over_ends() and self.over is None and getattr(self.link, "over", None):      # the clock ran out within a call that raised: the state never said it
            self.over = self.link.over
        if self.over:
            lines.append(f"[step over: {self.over}]")
        else:
            lines.append("[state] " + OW.units(state_line(self.state_now), getattr(self, "one_word", False)))
        if self.turn["wall_cap"]:
            self.over = self.over or "session_wall_cap"
        self.turn = None
        if KS.on():                                                    # HOST2_KEEP_STATE: too long: the block's own print is shortened, the [state] lines stay
            return KS.fitted(lines, RESULT_CHARS), tm
        return "\n".join(lines)[:RESULT_CHARS], tm

    def run(self) -> dict:
        t0 = time.time()
        first = compact_state(self.start.get("state") or {})
        self.box.ns["start_state"] = SB.freeze(QU.data(first) if self.quiet else first)
        words = [*BARE_NAMES, *((self.info.get("spec") or {}).get("shapes") or {}), "whole", "arm", "draw", "release", *HW.DIRS]
        self.box.ns.update({n: n for n in words if n not in self.box.table and n != "open"})           # the names a call takes, with or without quotes
        head = self.header()
        try:
            # driver-side budgets a model may carry (local runs: rua/host2/wholetask.local_budgets): at most verb_calls model
            # calls (self.turns = turn_budget) and verb_wall_s s of wall time (model + robot) per step; then the step ends and is judged
            # as the scene stands.
            cap_wall = getattr(self.model, "verb_wall_s", None)
            mark = self.reward_mark()
            self.tells = bool(mark)                                      # does this host say where the verb's thing stands?  (fixed for the step)
            if first_text.mode():                                        # RUA_FIRST_TEXT: what turn 0 was measured at stands in the first message (before, only from turn 2 on)
                head = first_text.message(head, mark, (self.phis[0] if self.phis else {}).get("now"))
            if self.quiet:
                self.tells, head = False, [QU.text(x) + (QU.NOTE if x == getattr(self.eyes, "note", None) else "") if isinstance(x, str) else x for x in head]
            if self.phis and self.start.get("start") != "mishap" and self.start.get("start") != "aside" and begins_lost(self.start.get("verb_class"), self.phis[0]):      # aside, mishap: set down on purpose (labtask/asidestart.py, mishapstart.py)
                self.phis[0].update(was=self.phis[0].get("stage"), stage="not_available")
            if self.phis and self.phis[0].get("stage") == "not_available":
                self.over = "not_available"                              # the scene lacks what the verb needs (no tool plan where the bottle stands): no turn is asked, the helper does it
            elif self.phis and float(self.phis[0].get("phi") or 0.0) >= 1.0:
                self.over = "given"                                      # 12-22: done before it begins (a door found open, a line already off): judged as it stands, no turn is asked
            while self.over is None and self.calls < self.cap():
                if self.watch is not None and self.watch(self.phis, self.calls + 1):
                    self.over = "hopeless"
                    break
                if cap_wall and time.time() - t0 > float(cap_wall):
                    self.over = "verb_wall_cap"
                    break
                t_m = time.time()
                tag = getattr(self.model, "tag", None)       # a model that keeps its calls (rua/rl_lab/policy.py) is told which turn this is
                if callable(tag):
                    tag(step_task=self.start.get("step_task"), verb_class=self.start.get("verb_class"), turn=self.calls + 1)
                resp = self.model.generate(self.contents(head, self.look()), system=self.system(), purpose="react")
                self.calls += 1
                text = getattr(resp, "text", "") or ""
                self.items.append({"kind": "reply", "turn": self.calls, "text": text[-REPLY_CHARS:]})
                tm = {"model_s": round(time.time() - t_m, 3)}
                try:
                    code = SB.extract_code(text)
                except ValueError as exc:
                    n_out, cap = getattr(resp, "output_tokens", None), getattr(self.model, "max_tokens", None)
                    code = None
                    if isinstance(n_out, int) and isinstance(cap, int) and 0 < cap <= n_out:
                        exc = f"the reply was cut off at its limit of {cap} tokens before a ```python block was closed; nothing ran"
                        self.items[-1]["cut"] = True
                    elif isinstance(n_out, int):                      # it ended by itself inside its block: the block is whole, only its last ``` is missing
                        code = _ended(text)
                    if code is None:
                        fb, t2 = f"[refused, nothing ran] {exc}\n[state] " + OW.units(state_line(self.state_now), getattr(self, "one_word", False)), {"rejected": str(exc)[:200]}
                        self.rejected += 1
                if code is not None:
                    fb, t2 = self.run_snippet(code)
                tm.update(t2)
                now = self.reward_mark()
                now = "\n".join(x for x in (self.limit(), now) if x)
                fb += "\n" + now if now else ""
                self.items.append({"kind": "result", "turn": self.calls, "text": QU.text(fb) if self.quiet else fb})
                self.timing.append(tm)
                self.log(f"  [{self.start.get('step_task')}] turn {self.calls}: {tm.get('n_prims', 0)} prim, "
                         f"{tm.get('rejected') or tm.get('error') or 'ok'}"[:200])
        except InfraError as exc:
            self.error = f"infra: {exc}"
        finally:
            self.box.close()
        if self.over is None and self.error is None:
            self.over = "turns_used"
        rec = self.record(time.time() - t0)
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
            name = str(self.start.get("step_task") or "step").replace("/", "__") + ".json"
            (Path(self.out_dir) / name).write_text(json.dumps(dict(rec, system=self.system(), transcript=self.items), indent=1, default=str))
        return rec

    def record(self, wall_s) -> dict:
        return {"step_task": self.start.get("step_task"), "verb_class": self.start.get("verb_class"), "end": self.over,
                "done_called": self.done_called, "error": self.error, "turns": self.calls, "turn_cap": self.turns,
                "old_turns": old_turns(),
                "actions": self.actions, "rejected": self.rejected, "errors": self.errors, "wall_s": round(wall_s, 2),
                "model": {"provider": getattr(self.model, "provider", None), "model": getattr(self.model, "model", None)},
                "functions": sorted(self.box.table), "timing": self.timing,
                **({"reward": self.phis} if self.phis else {}),
                **({"frames_s": round(self.frames_s, 2)} if self.eyes else {})}
