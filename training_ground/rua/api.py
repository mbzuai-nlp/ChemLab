"""The host API shared by every side (CONTRACT.md sections 2-3): constants, the action check, and the HTTP client.

12-19 (park the Franka): the Franka's own action contract (CONTROLS, FIELDS, REQUIRED, validate_action, its bounds, defaults and
outcome vocabulary) moved with its body pack to _parked/franka_panda_2f/rua/bodies/franka_panda_2f/contract.py.  This module keeps
the shared parts (classes, episode caps, host error codes, the HTTP client); asking it for a moved name raises an AttributeError that
says the Franka contract is parked.  The two-handed bodies' contract is rua/bodies/_twohand/contract.py.

Who uses it:
  rua/isaac/host.py (core) + rua/host2   serve the API (same error codes)
  HostClient                             observe / truth / pose packets over HTTP
Stdlib only (no numpy) so it imports in every interpreter.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from . import CONTRACT_VERSION


# ---------------------------------------------------------------- verb classes (CONTRACT.md section 1)
VERB_CLASSES = ("pick", "place", "uncap", "recap", "pour", "pipette", "door", "press", "knob", "base")
E2E_CLASSES = ("pick", "place", "press", "door")          # implemented end to end this round
SPEC_ONLY_CLASSES = tuple(c for c in VERB_CLASSES if c not in E2E_CLASSES)
# 12-10 (amendment AR, round 1210_1931): every physical robot action is the RUA's.  Classes added for the robot verbs that went to
# the scripted fallback (valve, regulator, connect / disconnect, scrape) and for instrument gestures on a moving part that is neither
# a door nor a knob (tray, lift, basket, converter, rotor ...: class 'part').  RUA_CLASSES = the classes the Isaac host resets and
# reads out (a physical read-out in rua/isaac/checks.py); the RL / evolution defaults stay E2E_CLASSES.
EXTRA_CLASSES = ("valve", "regulator", "connect", "disconnect", "scrape", "part", "swirl")
VERB_CLASSES = VERB_CLASSES + EXTRA_CLASSES
RUA_CLASSES = ("pick", "place", "press", "door", "base", "uncap", "recap", "pour", "valve", "regulator", "part", "knob", "pipette",
               "scrape", "connect", "disconnect", "swirl")


# ---------------------------------------------------------------- episode caps (every body)
MAX_PRIMITIVES = 60                                   # per step episode (obs['remaining_steps'] counts these)
STEP_WALL_S = 900.0                                   # wall clock of the primitives of one step episode (reset excluded)
# 12-12 (amendment HS-4): a tool verb (pipette / scrape) has a planned number of strokes (spoonfuls); each stroke needs a draw and a
# release (actuate) plus the arm's moves between the source and the target.  Its episode caps grow with that number so a planned job
# fits: primitives MAX_PRIMITIVES + PRIMS_PER_STROKE x strokes, wall STEP_WALL_S + WALL_PER_STROKE_S x strokes.  Other verbs: unchanged.
PRIMS_PER_STROKE = 8
WALL_PER_STROKE_S = 20.0
# 12-23 (HOST2_CAP_PAIR=1 or 2): a small cap goes on with two hands, one on the glass: the five whole recaps of a 20 ml vial took 78 to 90 calls (360 deg of thread:
# 60 + 6 x 8 = 108 by the rule above).  A recap of a cap narrower than SMALL_CAP_M has SMALL_RECAP_PRIMITIVES at least.  This is the only place: the session's cap, the text's
# "in the step" and the state's "robot calls left" all read what episode_caps gave (rua/skills/uncap/scene.py sets it as the verb begins).
SMALL_CAP_M = 0.025
SMALL_RECAP_PRIMITIVES = 120
# 12-23 (HOST2_VERB_CALLS=1): the kinds of verb that took a person's hands more than 45 calls (a record of the project: every verb the simulators' records have as OK by hand):
# pipette median 39, most 65 of 68; scrape median 55, most 133; a boat into the furnace 50 to 53, a syringe at the injection port 56 of 60.  Calls a verb has BESIDE its strokes.
VERB_CALLS = {"pipette": 90, "scrape": 90, "place": 80}


def more_calls(verb) -> int:
    """what this kind of verb has over MAX_PRIMITIVES (rua/skills/__init__.py adds it once, as a verb begins, to what episode_caps gave)"""
    return VERB_CALLS.get(verb, MAX_PRIMITIVES) - MAX_PRIMITIVES if os.environ.get("HOST2_VERB_CALLS", "0") == "1" else 0


def episode_caps(strokes=None, recap_cap_m=None) -> tuple:
    """(max primitives, wall seconds) of one episode; ``strokes`` = the tool verb's planned strokes (None / 0: not a tool verb);
    ``recap_cap_m`` = how wide the cap is that a recap puts on (None: another verb, or not known)."""
    n = int(strokes or 0) if isinstance(strokes, (int, float)) and not isinstance(strokes, bool) and strokes > 0 else 0
    calls = MAX_PRIMITIVES + PRIMS_PER_STROKE * n
    if recap_cap_m and recap_cap_m < SMALL_CAP_M and os.environ.get("HOST2_CAP_PAIR", "0") in ("1", "2"):
        calls = max(calls, SMALL_RECAP_PRIMITIVES)
    return calls, STEP_WALL_S + WALL_PER_STROKE_S * n

# HTTP error codes of the host (body {"error": CODE, "message": str}); infra=True never scores.
HOST_ERRORS = {
    "CONTRACT": (400, False),            # the action breaks the contract (program's fault)
    "UNKNOWN_STEP_TASK": (404, True),
    "NO_EPISODE": (409, True),
    "BUSY": (409, True),                 # another episode is open on this host
    "EPISODE_OVER": (409, False),        # act after done / cap (program's fault)
    "SPLIT_VIOLATION": (403, False),     # diagnostics on a test episode
    "RESET_GOLD_FAILED": (424, True),    # the gold replay before the step failed physically
    "CKPT_REFUSED": (424, True),
    "CKPT_RUN_MISMATCH": (424, True),
    "SCENE_BUILD_FAILED": (424, True),
    "HOST_ERROR": (500, True),
    "NOT_FIRST_STEP": (422, True),       # 12-19: host2 starts an episode only at a task's first step
    "TASK_FINISHED": (409, False),       # 12-19 whole task: /rua/next at the task's last step (close the episode)
    "TASK_STOPPED": (409, False),        # 12-19 whole task: an earlier /rua/next could not go on (its code is in the message)
    "UNINDEXED_ROBOT_CALL": (424, True), # 12-19 whole task: the gold has robot work between two index steps (no body episode covers it)
    "NO_HELD_CALL": (409, True),         # 12-19 whole task: no gold call is held (nothing to go on from)
}


class ContractError(ValueError):
    """An action that breaks the contract.  B2 maps it to x_harness ProgramError."""


# ---------------------------------------------------------------- the Franka contract: parked
_FRANKA_NAMES = frozenset((
    "CONTROLS", "ACTUATE_ACTIONS", "XYZ_BOUNDS", "ANGLE_BOUNDS", "MOVE_STEPS_DEFAULT", "MOVE_STEPS_MAX", "HOLD_STEPS_MAX",
    "GRIPPER_STEPS", "GRIPPER_STOP_WINDOW", "GRIPPER_STOP_M", "PRESS_DEPTH_MAX_M", "PRESS_DEPTH_DEFAULT_M",
    "PRESS_FORCE_RANGE_N", "PRESS_FORCE_DEFAULT_N", "PRESS_STANDOFF_RANGE_M", "PRESS_STANDOFF_DEFAULT_M", "PRESS_HOLD_MAX_S",
    "POS_TOL_M", "ROT_TOL_DEG", "U_SANITY_M", "NOTE_MAX_CHARS", "TURN_ANGLE_MAX_DEG", "TURN_SPEED_DEFAULT_DEGS",
    "TURN_SPEED_RANGE_DEGS", "TURN_STEPS_DEFAULT", "TURN_STEPS_MAX", "OUTCOME_STATUSES", "STOP_REASONS", "REFUSE_REASONS",
    "MOVE_PLANS", "PLAN_OBSTACLES_MAX", "PLAN_OBSTACLE_SANITY_M", "BASE_V_DEFAULT_M", "BASE_V_RANGE_M", "_real", "_xyz", "_num",
    "_int", "_orientation", "_obstacles", "FIELDS", "REQUIRED", "validate_action",
))


def __getattr__(name):
    """PEP 562: a name of the Franka action contract is not served any more: it is parked with the Franka body."""
    if name in _FRANKA_NAMES:
        raise AttributeError(f"rua.api.{name} belonged to the Franka action contract, which is parked (12-19) in "
                             "_parked/franka_panda_2f/rua/bodies/franka_panda_2f/contract.py; the two-handed bodies' contract is "
                             "rua.bodies._twohand.contract")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()))


# ---------------------------------------------------------------- the client (HTTP JSON; the mock host serves the same routes)
class HostError(RuntimeError):
    def __init__(self, code, message="", http=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.http = code, message, http
        self.infra = HOST_ERRORS.get(code, (500, True))[1]


class HostClient:
    """Thin client of the /rua/* routes (CONTRACT.md section 2).  url e.g. http://127.0.0.1:18970"""

    def __init__(self, url, timeout=3600.0):
        self.url, self.timeout = url.rstrip("/"), float(timeout)

    def _call(self, route, body=None, timeout=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + route, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                d = json.loads(e.read() or b"{}")
            except ValueError:
                d = {}
            raise HostError(d.get("error", "HOST_ERROR"), d.get("message", str(e))[:2000], e.code) from None
        except (urllib.error.URLError, OSError) as e:
            raise HostError("HOST_ERROR", f"host unreachable: {e}") from None

    def health(self):
        return self._call("/rua/health")

    def info(self):
        return self._call("/rua/info")

    def reset(self, step_task, split, seed=0, tag=""):
        body = {"step_task": step_task, "split": split, "seed": int(seed), "tag": tag}
        snap = os.environ.get("RUA_RESET_SNAPSHOT")       # 12-08 opt-in: step-start snapshot mode (CONTRACT POOL 4), train only
        if snap and split == "train":
            body["snapshot"] = snap
        return self._call("/rua/reset", body)

    def observe(self, ep):
        return self._call("/rua/observe", {"ep": ep})

    def act(self, ep, action):
        return self._call("/rua/act", {"ep": ep, "action": action})

    def check(self, ep):
        return self._call("/rua/check", {"ep": ep})

    def truth(self, ep, queries, camera="scene"):
        return self._call("/rua/truth", {"ep": ep, "queries": list(queries), "camera": camera})

    def diagnostics(self, ep):
        return self._call("/rua/diagnostics", {"ep": ep})

    def close(self, ep):
        return self._call("/rua/close", {"ep": ep})


__all__ = ["CONTRACT_VERSION", "VERB_CLASSES", "E2E_CLASSES", "ContractError", "HostClient", "HostError", "HOST_ERRORS"]
