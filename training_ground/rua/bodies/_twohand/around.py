"""An arm's way around what stands in the room ("planner"): the motion planner of the two-handed bodies.

Why: a move was one straight line (or one straight joint swing) through whatever stood there; the policy's first touch ended most tries.
What it does, for a motion the body session has already solved (joint path Q from now to the goal):
  1. the way as planned is checked against the collision shapes of the room, fresh poses (roomshapes.py), and what a hand holds counts as
     part of the arm.  Free: nothing is changed, the motion runs exactly as before.
  2. something stands in the way and the goal itself is free: a way around is looked for (below) and run as a joint path.
  3. the goal itself puts a part of the arm inside something: said, with the part, the thing and the depth; the way to the last clear point
     before it is still looked for when something else stands in between; the end is straight, until the contact.
  4. nothing found in the time limit: as before (straight until the contact); what stands in the way is said.
How a way is found: the arm (its links as spheres, spheres.py; the fingers at their present angles) moves in a picture of the near shapes
(hull planes, boxes, rods, balls, triangles of the room) held in Warp on the CPU: signed distances for thousands of arm poses at once.
Ways out of the start and into the goal are straight hand lines in 26 directions (the last centimetres at an object are inside any safety
distance); between them a lazy probabilistic roadmap: nodes = hand poses around the straight way solved by a batched inverse kinematics,
plus random arm poses; Dijkstra on travel time; only the edges of the best way are checked, until one is free (Bohlin and Kavraki 2000,
"Path planning using lazy PRM"); then short cuts and rounded corners.  A hand that holds something keeps it as upright as the start and
the goal have it.  Body-neutral: a session gives its kinematics, joint limits and rates, its spheres file and the poses (class Arm).

No simulator import here: roomshapes.py reads the stage; the tests run on rows of their own."""
from __future__ import annotations

import itertools
import json
import math
import re
import os
import time
from types import SimpleNamespace

import numpy as np

from .armfirst import arm_first  # noqa: F401 - session.py asks it as AR.arm_first

from .roomshapes import BALL, BOX, HULL, MESH, PILL, ROD
from .worldcontact import own_part
from . import capstraight as CO
from . import thinheld as TH
from . import held_solid as HS
from . import port_axis as PA

if os.environ.get("HOST2_FAIR_PLAN_CLOCK", "0") == "1":      # (default 0 = the wall's clock, as before): the limits below count the time this thread
    from .fairclock import CLOCK as time  # noqa: F811      # could have had a core (fairclock.py); read once, when the finder is loaded

ENV = "HOST2_MOVE_AROUND"                    # 1 = on; anything else = as before 12-22
PIPETTE_BARE = lambda: os.environ.get("HOST2_PIPETTE_BARE", "0") == "1"    # 1 = only its own bodies go with a held pipette (0 = also a vessel whose middle lies in its box)
SPOON_BARE = lambda: os.environ.get("HOST2_SPOON_BARE", "0") == "1"        # 1 = the same for a spatula or spoon: a small bottle its spoon is deep in (alumina, 30 mm wide) was taken as held too, and the way down to the solid refused
SPOONS = re.compile(r"tool_[a-z]*(spatula|spoon)")

# ---- numbers (ours)
FREE_TOL_HELD_M = 0.006                      # ... for a thing in the hand (its balls are coarser, and it may stand in a rack or a slot)
FREE_TOL_OWN_M = 0.003                       # ... for the two arms of the body against each other: both sides are balls that bulge out
SLIM = 0.6                                   # ... a slim one no more than this part of its half thickness: 6 mm is more than an NMR tube is thick, it went through anything
HOLE_HALF_M, OVER_RIM_M, PLUMB_DEG = 0.020, 0.015, 3.0          # HOST2_HOLE_AXIS: up to this half thickness a thing in an opening goes in along its own axis, from so much air over it on; up to this lean straight down
OPENING_M, SLIDE_STEP_M = 0.003, 0.005       # nearer than this to something: it is in an opening; the steps in which its line out of there is looked at (_line_out)
SLIDE_DEG, SLIDE_ENTRY_M = 12.0, 0.012       # what a hand holds "goes along its own axis" up to this angle; it goes into an opening on its first centimetre of touch (_slides)
FREE_TOL_M = 0.001                           # an overlap up to this counts as free when the way as planned is checked (the spheres bulge out 1.5 .. 4 mm)
PASS_M, LEAVE_M = 0.003, 0.04                # ... but once the links are LEAVE_M of travel away from the start and the goal it must pass things at PASS_M
MARGINS_M = (0.012, 0.005)                   # clearance wanted on a way around, tried in this order
PUSH_ASIDE_M = 0.012                         # a hand shut in between loose things may push them aside by this much on its first / last centimetres
HELD_ASIDE_M = 0.005                         # ... but not with the thing it holds: a tube bound for its cell in a rack was led slantwise across the rack's wires (8 .. 10 mm deep into them)
HELD_LIMIT_S = 2.4       # ours: how long a way for a hand that holds something is looked for (into a rack or a holder the way is narrow; a hand with nothing in it: way()'s limit_s)
PUSH_S_PER_M = 100.0                         # a centimetre more of pushing counts like this many centi-seconds of way
TOUCH_M = 0.002                              # ... and never less than this away from the start and the goal
EDGE_STEP_M = 0.012                          # a way is checked at arm poses whose links are at most about this far apart
STEP_OUT_M = 0.02                            # the points of a finished way are this far apart (link travel)
KERNELS = 1222_4                        # must be the number in around_warp.py
BACK_STEP_M, BACK_CLEAR_M = 0.005, 0.006     # a goal inside something fixed: the nearest place of the hand this far clear of it (the arm sags and lags by a few mm), looked for in this step
STAY_M, STAY_DEG = 0.06, 10.0           # HOST2_BACK_NEARER: a hand this near to a goal inside something is not taken further from it; turned by no more than this it may stay as it is
ESCAPE_M, ESCAPE_STEP_M = 0.16, 0.01         # straight hand lines out of the start and into the goal: how far, checked how often
GOAL_DEEP_M = 0.004                          # a goal is "inside" something from this overlap on
BEND_RADS2 = 8.0                             # the joints' speed changes at most this fast in the bends of a way around
NEAR_GAIN_M = 0.02                      # no way to the goal: it goes to the nearest place it can reach when that is this much nearer than where it is ...
NEAR_TURN_M = 0.08                      # ... a turn of the hand by 1 rad counted as this distance
NEAR_S = 0.25                           # time for that
STOP_SHORT_M, SHUT_IN_M = 0.02, 0.05    # no way found: the straight way is gone until this much link travel before the thing that stands in it, when that is at least SHUT_IN_M
RUN_INTO_M = 0.012                      # ... and with something in the hand always, when the way goes this much deeper into it than the start is (_runs_into)
CUT_S = 0.12                            # time for short cuts on a way that was found
KEPT_OFF_M = 0.002                       # ours: a hand that is kept may be this far off its place on a planned way
CLEAR_BLOCK = 4096                      # poses looked at between two looks at the time (about 20 ms)
PART_S = 0.30                           # time for the search near the goal when the goal itself cannot be had (or not in the time)
NEAR_SPREAD_M = (0.03, 0.05, 0.08, 0.12, 0.18, 0.25)         # ... how far from it, round after round
TILT_FREE_DEG = 15.0                         # a held thing may lean this much more than at the start / the goal
FAR_M = 0.06                                 # distances are looked at up to this
REACH_M = 0.85                               # shapes within this box half size around the shoulder are looked at
# HOST2_LAND_FROM_ABOVE=1 (default 0 = as before): what a hand holds comes to the thing it will stand on from over it.  Before, the last
# centimetres of a way were as near to everything as the goal itself is: 0 mm over a balance pan, so the way came in level at the pan's height and the held
# thing met the pan's edge 47 to 57 mm before its place (lab 3 crucible, 2 of 2; a made-up pan: 4 of 4 ways level, from 100 mm above too).
LAND_NEAR_M = 0.006                          # the held thing "stands on" what is this near to it at the goal and gets farther when the hand is lifted ...
LAND_LIFT_M, LAND_GAIN = 0.01, 0.5           # ... by this much: its distance grows by at least this share of the lift
LAND_M = 0.004                               # then it stays this far from that thing on its way in ...
LAND_RUN_M = 0.02                            # ... until the hand is this near to its goal (the lines into the goal: from their second centimetre on)
LAND_LOOK_M = 0.16                           # a way as planned is looked at for this over its last part of this length (the hand's own distance)
# HOST2_FINE_LINES=1 (default 0 = as before): at the last margin the straight lines out of the start / into the goal are
# looked for once more, finely.  Before, "near the line is enough" held in an opening with 2 to 4 mm to spare too: a free line, solved to 6 mm and 5 deg, met the
# frame; a part far from it at the goal had to stay 5 mm from it on a way that passes it at 2 to 4 mm; and a wrist close under a rail (a balance's chamber, a furnace's
# roof) can neither rise by 45 deg nor go level over the pan's edge: up a few mm on the first 2 cm, then level, was not among the 26 directions (run4, lab 3: 33 cases).


def look_again() -> int:
    """HOST2_LOOK_AGAIN=2 (default 0): how often the search is done once more, from other samples, for a hand that holds something, when its goal has room and no way there was found.  The finder
    draws its samples from one seed, so the same order from the same start was refused every time, though a way was there: 12-25 lab 4, PLGA 116 on an earlier version, the text's own place at the clip of the
    NanoAssemblr: "no way around was found" 2 of 2 (8 of 8 orders), found from 13 mm beside it, judge OK.  The tube lay 1 mm otherwise in the hand than in the version before, where it was found."""
    try:
        return max(0, min(4, int(os.environ.get("HOST2_LOOK_AGAIN", "0"))))
    except ValueError:
        return 0


FINE_LINE_M = 0.001                          # as near as this may anything be passed on these lines (the balls bulge out 1.5 .. 4 mm)
FINE_POS_M, FINE_ROT = 0.0012, 0.009         # how well they are solved (m, rad) ...
FINE_ITERS = 8                               # ... in at most so many steps
FINE_RISE_M, FINE_RUN_M = (0.005, 0.007), 0.02       # with something in the hand also level lines that rise this much over their first 2 cm
FINE_S = 1.0                                 # the time for that
FINE_FAR = 8                                 # a line that ends before this many steps (cm) leads into a pocket (the chamber itself): the wider margins do not spend their time there
FINE_LAND_M = 0.002                          # ... and stay this far over what the held thing will stand on (LAND_M on the other lines; the thing's balls bulge out, so about 4.5 mm)
FINE_NARROW_S = 0.5                          # a line that is nearer to something than MARGINS_M asks counts as this much longer: one with more room is taken first

# HOST2_FORK_LINES=1 (default 0 = as before): a held thing that stands in a fork (a pipette in its stand) leaves it, and comes into it, along the fork's own open side.  Before, the level lines
# out of a start / into a goal were looked at every 45 deg only.  The stand's twelve slots open every 30 deg; the 10 mL pipette's opens 15 deg beside the nearest of those lines, the 1 mL's and the 200 uL's on
# one.  Asked offline with the stand's own shapes: 15 deg off, the shaft goes along the tooth for the whole 20 mm (0 mm of air, 5 mm beside the slot's middle); along the open side it has 4 mm there.
# The records (run4, run5): a way round something out of the stand turned the 10 mL pipette in the hand by 20 mm and more 8 of 18 times, the small ones 1 of 22.
FORK_NEAR_M = 0.004                          # nearer than this to what stands round it: the held thing is in a fork ...
FORK_DIRS, FORK_LOOK_M = 72, (0.01, 0.02, 0.03)          # ... whose open side is looked for in so many level directions, so far out
FORK_SHUT_M, FORK_ROOM_M = 0.005, 0.0015     # ... when at least half of them lead this much deeper into it.  A line with this much less air than the best one rubs along its side:
FORK_RUB_S = 1.0                             # it counts as this much longer, and a way as planned that begins or ends so is looked for once more
FORK_RISE_M = (0.0, 0.005)                   # the lines along the open side: level, and with a little rise (the handle lies on the fork)
FORK_LIFT_M, FORK_ASIDE_M = 0.008, 0.005     # the air is taken sideways only: with the thing lifted off what it lies on by this much; a way that goes less than this sideways goes up or down in the fork: as asked


# HOST2_TIP_LINE=1 (default 0 = as before): a pipette whose tip stands in the mouth of a vessel leaves it, and comes into it, along its own axis, as _by_its_line leads a tube.  _line_out knows only
# things that are thin all along (and, into an opening, tubes: HOST2_HOLE_AXIS); a pipette's handle is 31 mm thick.  In a narrow mouth its balls (2.5 mm larger than it) touch the wall where the way
# starts, and what is touched at the start may be touched on: the way "round the vial" went level through the vial's wall, 9 mm under the rim.  run4, run5 and the rehearsal of 12-24: tip in a vial, way round something with 10 mm and more
# of detour: 6 moves, the vial fell over during the next call after 3 of them; as planned straight: 167 moves, 3 fell.
MOUTH_LOOK_M, MOUTH_DIRS = 0.024, 16         # in a mouth: put aside by up to this much in any of so many directions across its axis the held thing goes through something
BENT_ROOM_M, BENT_TRIES = 0.012, 96          # HOST2_TIP_LINE: how near the arm may come to something on that line before the whole line is looked for with another bend of it (planned at 0 mm it met the hood with 63 N), of so many
MOUTH_OVER_M = 0.010                         # over the mouth the line goes on so far where nothing is in its way: the arm turns aside (or comes from there) up there, not at the rim
MOUTH_END_M = 0.02                           # the far end of a held thing this long is thin (a tip, a needle) while its handle is not (12-24: 30 mm; a 10 mL pipette's cone is 12 mm across there)
MOUTH_DEEP_M = 0.003                         # ... by more than this (its balls stick out 2.5 mm over its surface)
MOUTH_MORE_M = 0.001                         # ... and by so much more than where it stands (in a 2 mL vial's neck its balls stick 2 mm into the glass where it stands right)
MOUTH_NEAR_M = 0.002                         # HOST2_TIP_LINE=2, on the way into a mouth: a tip that comes within half a millimetre of the rim's wall comes over the middle first instead


def tip_line_on() -> bool:
    return os.environ.get("HOST2_TIP_LINE", "0") in ("1", "2", "3")


def thin_end(ball, c):
    """The direction (c or -c, along the held thing) from its thin end to the rest of it, the end away from the hand first; None: neither end is thin.  ball: its balls (x, y, z, r)."""
    for z in (c, -c):
        far = ball[:, :3] @ z
        if float(ball[far < far.min() + MOUTH_END_M, 3].max()) <= FREE_TOL_HELD_M:
            return z
    return None


def tip_near() -> bool:
    """HOST2_TIP_LINE=2: on the way INTO a mouth the tip that only grazes the rim counts too."""
    return os.environ.get("HOST2_TIP_LINE", "0") in ("2", "3")


# HOST2_TIP_LINE=3: 2, and what was open at the last 20 mm.  Model, ester 238, 14:55 and 15:03: the tip 10 mm over a 2 mL vial, asked 19 mm straight down; the plan turned the whole body (the idle hand moved
# 121 mm) and the HEAD came near the hood's sash, once the condenser; the way found round that led the tip through the rim, no line was found for it, and it ran "as before": the vial lay both times.
ALONE_M, ALONE_RAD = 0.06, 0.05              # so short a move of the hand into or out of a mouth, hardly turned: first by the arm alone, the body as it stands
ALONE_STEP_M = 0.002




def tip_strict() -> bool:
    return os.environ.get("HOST2_TIP_LINE", "0") == "3"


def once(names, parts):
    """(names without doubles, the parts that belong to them): two links under one name (this body's own, named by part) stay one thing with the first one's part."""
    k = [i for i, n in enumerate(names) if n not in names[:i]]
    return [names[i] for i in k], [parts[i] for i in k if i < len(parts)]


def fork_on() -> bool:
    return os.environ.get("HOST2_FORK_LINES", "0") == "1"


SHORT_M, SHORT_DEG, SHORT_ALONG = 0.015, 3.0, 0.7          # HOST2_SHORT_STRAIGHT: a move no longer than this, the hand's turn kept, no more than this share of it along the held thing's own axis
HOLDS = re.compile(r"Labware_holder_|_(rack|stand)(?![a-z])")          # ... a thing that stands free and is made to hold others (tube racks, tool racks); not xrd_holder_1, not a standard's bottle


def short_on() -> bool:
    """HOST2_SHORT_STRAIGHT=1 (default 0): a short move to the side with something in the hand that already stands in an opening (a tool in its rack's ring, a tube in its hole) goes as asked: straight,
    until the contact rule stops it.  Before, the held thing met the opening's wall in the reckoning, and the arm drew it out along its axis, went round the rack and came back in 4 to 6 mm beside (+0.10
    to 0.12 m): 12-25 lab 3, a spatula with its spoon under the ring, 4 of 5 such moves, lost in 2."""
    return os.environ.get("HOST2_SHORT_STRAIGHT", "0") in ("1", "2")


TUBES = re.compile(r"(?<![a-z])q?tube_?(15|50)(ml)?_")          # the lab's 15 and 50 mL tubes: qtube15_9, tube_15ml_3, qtube50_1; not nmr_tube_2, autosorb_tube_1


def tubes_only() -> bool:
    """HOST2_SHORT_STRAIGHT=2: the same for a 15 or 50 mL tube in the hole of a rack alone; every other held thing goes as with 0.  Water panel 281, 8 mm to the side with a tube in
    its hole: at 0 it was drawn out, led round the rack (+0.15 m) and lost; straight on it stayed in its hole four times of four."""
    return os.environ.get("HOST2_SHORT_STRAIGHT", "0") == "2"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def land_on() -> bool:
    return os.environ.get("HOST2_LAND_FROM_ABOVE", "0") == "1"


def hole_axis_on() -> bool:
    """HOST2_HOLE_AXIS=1 (default 0): a 15 or 50 mL tube goes into the hole of a rack along the hole's axis, from OVER_RIM_M over the rack on, as an NMR tube does.  Before, only things up to
    12 mm thick had that way (_by_its_line); the others were led by the last straight line of any way, which may be as near to everything as the goal is, in a hole 1 to 2 mm: slanting in over the rack's
    top.  15 mL rack of lab 2: foot in the hole after the first move: 74 of 74 and 50 of 50 done (run4, run5); beside it: 2 of 5 and 1 of 14."""
    return os.environ.get("HOST2_HOLE_AXIS", "0") == "1"


def fine_on() -> bool:
    return os.environ.get("HOST2_FINE_LINES", "0") == "1"


def wide_on() -> bool:
    """HOST2_WIDE_POSES=1 (default 0): where no arm posture with the hand at its goal is clear, they are looked for once more over the trunk's whole range (body["torso_wide"]).  Before, the
    trunk was varied by chance within 0.1 .. 0.6 rad of two settings: at the furnace's third place the hand had 5 to 10 mm of air and the answer was "the torso would be 60 mm inside" in 7 of 9
    goals; with the trunk turned to the other side 8 of those 9 stand clear."""
    return os.environ.get("HOST2_WIDE_POSES", "0") == "1"


def nearer_on() -> bool:
    """HOST2_BACK_NEARER=1 (default 0): a goal inside something never takes a hand that stands near it further away from it.  Before, the nearest clear place was looked for
    in steps of 5 mm round the goal, 6 mm clear of the thing: a vial 12 mm over its seat, asked 2 mm lower, was drawn up to 15 mm, asked again to 20, to 25 (run5, rounds 1 to 8: 31 of 78
    such moves within 60 mm of the place ended more than 2 mm further from it, in 24 tries, 17 of them lost; 7 of the 10 vials lost at the sampler)."""
    return os.environ.get("HOST2_BACK_NEARER", "0") == "1"


def part_on() -> bool:
    """HOST2_WAY_PART=1 (default 0): with every thing in the way goes the part of the robot, or the held thing, that would meet it first.  Before, "in its way: esco_efa5uduvw; no way around was
    found" stood behind a move of the left hand, and it was the right hand's finger that lay against the hood (rehearsal of next_h, lab 1 k 186: 14 turns spent on ways for the left hand round a hood
    that nothing of it came near; the tuck of the other hand, asked at last, named it)."""
    return os.environ.get("HOST2_WAY_PART", "0") == "1"


def still_hand() -> bool:
    """HOST2_STILL_HAND=1 (default 0): the hand that a move keeps where it is stays there all along the way.  Before, only the end was solved with it: between
    the points of a way the joints of body and arms run evenly, and the still hand came off its place: 50 mm and 10 deg in a move round a tool rack, 12 mm in a straight one."""
    return os.environ.get("HOST2_STILL_HAND", "0") == "1"


# ================================================================================================================ geometry in Warp
_K = None


def asked(ses):
    """What the open step asks a hand to move (rua/host2/asked.py; the step's session hands it to the body's), for way(asks=..): [] = nothing, None = not known."""
    f = getattr(ses, "asked", None)
    try:
        return None if f is None else f()
    except Exception as e:  # noqa: BLE001 - as before then
        ses.log(f"around: what the step asks for: {type(e).__name__}: {e}")
        return None


def _kernels():
    """The kernels (around_warp.py), imported at the first use: a body pack stays importable without Warp."""
    global _K
    if _K is None:
        import warp as wp

        from . import around_warp as KW

        if KW.KERNELS != KERNELS:                            # (a process that read the two files from two different edits would hang in the launch)
            raise ImportError(f"around.py wants the kernels of version {KERNELS}, around_warp.py has {KW.KERNELS}")
        _K = {"wp": wp, "Things": KW.Things, "Links": KW.Links, "clear": KW.clear, "clear_at": KW.clear_at, "pairs": KW.pairs}
    return _K


def quat_of(R):
    """(n, 4) x y z w of rotation matrices (n, 3, 3)."""
    R = np.asarray(R, float).reshape(-1, 3, 3)
    q = np.empty((len(R), 4))
    q[:, 3] = np.sqrt(np.maximum(0.0, 1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2])) / 2
    q[:, 0] = np.sqrt(np.maximum(0.0, 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2])) / 2
    q[:, 1] = np.sqrt(np.maximum(0.0, 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2])) / 2
    q[:, 2] = np.sqrt(np.maximum(0.0, 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2])) / 2
    i = q.argmax(1)
    s = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    for k in range(len(R)):                                  # signs, taken from the largest component
        if i[k] == 3:
            q[k, :3] = np.copysign(q[k, :3], s[k])
        else:
            a = int(i[k])
            for c in range(3):
                if c != a:
                    q[k, c] = math.copysign(q[k, c], R[k, a, c] + R[k, c, a])
            q[k, 3] = math.copysign(q[k, 3], s[k, a])
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def rotvec_b(R):
    """(n, 3) rotation vectors of (n, 3, 3); fine away from 180 deg."""
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    a = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    n = np.linalg.norm(v, axis=1)
    k = np.where(n > 1e-9, a / np.maximum(n, 1e-9), 0.5)
    v = v * k[:, None]
    far = (a > 3.1) & (n < 1e-3)                             # half a turn: any axis of it does
    if far.any():
        for i in np.nonzero(far)[0]:
            w, V = np.linalg.eigh((R[i] + R[i].T) / 2)
            v[i] = V[:, -1] * a[i]
    return v


def rot_of(v):
    """(n, 3, 3) of rotation vectors (n, 3)."""
    v = np.asarray(v, float).reshape(-1, 3)
    a = np.linalg.norm(v, axis=1)
    k = v / np.maximum(a, 1e-12)[:, None]
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    return np.eye(3)[None] + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)


# ================================================================================================================ the moving part of the body
class Moving:
    """The body with `joints` moving and every other joint standing at q: frames (one per moving joint, in tree order), every link's fixed
    pose in its frame, forward kinematics and inverse kinematics for many joint vectors at once.  All in the body's ROOT frame.
    tree: {"root", "kids": {link: [joint record]}} with records name, type, child, xyz, R0, axis (kin.py of the body)."""

    def __init__(self, tree, q: dict, joints, lo, hi):
        self.joints = list(joints)
        self.n = len(self.joints)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.par, self.preR, self.prep, self.ax, self.kind, self.col = [], [], [], [], [], []
        self.link = {tree["root"]: (-1, np.eye(3), np.zeros(3))}
        todo = [tree["root"]]
        while todo:
            l = todo.pop()
            f, R, p = self.link[l]
            for j in tree["kids"].get(l, ()):
                pc, Rc = p + R @ j["xyz"], R @ j["R0"]
                t, ax = j["type"], np.asarray(j["axis"], float)
                if j["name"] in self.joints:
                    self.par.append(f)
                    self.preR.append(Rc)
                    self.prep.append(pc)
                    self.ax.append(ax)
                    self.kind.append(2 if t == "prismatic" else 1)
                    self.col.append(self.joints.index(j["name"]))
                    self.link[j["child"]] = (len(self.par) - 1, np.eye(3), np.zeros(3))
                else:
                    v = float(q.get(j["name"], 0.0))
                    if t == "prismatic":
                        pc = pc + Rc @ ax * v
                    elif t in ("revolute", "continuous"):
                        Rc = Rc @ rot_of(ax * v)[0]
                    self.link[j["child"]] = (f, Rc, pc)
                todo.append(j["child"])
        self.par, self.kind, self.col = np.array(self.par, int), np.array(self.kind, int), np.array(self.col, int)
        self.preR, self.prep, self.ax = np.array(self.preR), np.array(self.prep), np.array(self.ax)
        self._skew = np.zeros((self.n, 3, 3))
        for k, a in enumerate(self.ax):
            self._skew[k] = [[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]
        self._skew2 = self._skew @ self._skew
        self._up = [self._chain(k) for k in range(self.n)]

    def _chain(self, k):
        out = []
        while k >= 0:
            out.append(k)
            k = self.par[k]
        return out

    def fk(self, X):
        """X (B, n in the order of joints) -> (R [n, B, 3, 3], p [n, B, 3], axis [n, B, 3], origin [n, B, 3]) of the moving frames."""
        X = np.atleast_2d(np.asarray(X, float))
        B = len(X)
        R, p, A = np.empty((self.n, B, 3, 3)), np.empty((self.n, B, 3)), np.empty((self.n, B, 3))
        for k in range(self.n):
            x = X[:, self.col[k]]
            if self.par[k] < 0:
                Rb, pb = np.broadcast_to(self.preR[k], (B, 3, 3)), np.broadcast_to(self.prep[k], (B, 3))
            else:
                Rp, pp = R[self.par[k]], p[self.par[k]]
                Rb, pb = Rp @ self.preR[k], pp + Rp @ self.prep[k]
            A[k] = Rb @ self.ax[k]
            if self.kind[k] == 2:
                R[k], p[k] = Rb, pb + A[k] * x[:, None]
            else:
                J = np.eye(3)[None] + np.sin(x)[:, None, None] * self._skew[k] + (1 - np.cos(x))[:, None, None] * self._skew2[k]
                R[k], p[k] = Rb @ J, pb
        return R, p, A

    def at(self, F, link, local=(0.0, 0.0, 0.0)):
        """(point [B, 3], rotation [B, 3, 3]) of a link's point from fk's answer."""
        f, Rl, pl = self.link[link]
        R, p, _A = F
        v = pl + Rl @ np.asarray(local, float)
        if f < 0:
            B = R.shape[1]
            return np.broadcast_to(v, (B, 3)), np.broadcast_to(Rl, (B, 3, 3))
        return p[f] + R[f] @ v, R[f] @ Rl

    def solve(self, X0, hands, goals, cost, iters=30, null=0.1, nom=None, pos_tol=0.0008, rot_tol=0.006, step=0.3):
        """Inverse kinematics for many starts at once.  hands: [(link, local point)], goals: [(p [B, 3], R [B, 3, 3])] one per hand.
        Damped least squares, joint limits kept, a weak pull to nom (default: the start).  -> (X, ok [B])."""
        X = np.clip(np.atleast_2d(np.asarray(X0, float)).copy(), self.lo, self.hi)
        B = len(X)
        nom = X.copy() if nom is None else np.broadcast_to(np.asarray(nom, float), X.shape)
        w = 1.0 / np.asarray(cost, float)
        ok, live = np.zeros(B, bool), np.arange(B)
        for _it in range(iters):
            if not len(live):
                break
            Y = X[live]
            F = self.fk(Y)
            J, e, pe, re = np.zeros((len(live), 6 * len(hands), self.n)), np.zeros((len(live), 6 * len(hands))), 0.0, 0.0
            for h, ((link, local), (gp, gR)) in enumerate(zip(hands, goals)):
                p, R = self.at(F, link, local)
                dp, dw = gp[live] - p, rotvec_b(gR[live] @ np.swapaxes(R, 1, 2))
                e[:, 6 * h:6 * h + 3], e[:, 6 * h + 3:6 * h + 6] = dp, dw
                pe, re = np.maximum(pe, np.linalg.norm(dp, axis=1)), np.maximum(re, np.linalg.norm(dw, axis=1))
                f = self.link[link][0]
                for k in (self._up[f] if f >= 0 else ()):
                    a, c = F[2][k], self.col[k]
                    if self.kind[k] == 2:
                        J[:, 6 * h:6 * h + 3, c] = a
                    else:
                        J[:, 6 * h:6 * h + 3, c] = np.cross(a, p - F[1][k])
                        J[:, 6 * h + 3:6 * h + 6, c] = a
            good = (pe < pos_tol) & (re < rot_tol)
            ok[live[good]] = True
            keep = ~good
            if not keep.any():
                break
            live, Y, J, e, pe = live[keep], Y[keep], J[keep], e[keep], pe[keep]
            n = np.maximum(1.0, np.linalg.norm(e[:, :3], axis=1) / 0.25)
            e = e / n[:, None]
            JW = J * w
            lam = np.where(pe < 0.02, 0.004, 0.03) ** 2
            A = JW @ np.swapaxes(J, 1, 2) + lam[:, None, None] * np.eye(J.shape[1])
            pull = null * (nom[live] - Y)
            r = e - (J @ pull[:, :, None])[:, :, 0]
            dq = pull + (np.swapaxes(JW, 1, 2) @ np.linalg.solve(A, r[:, :, None]))[:, :, 0]
            X[live] = np.clip(Y + np.clip(dq, -step, step), self.lo, self.hi)
        return X, ok


# ================================================================================================================ one picture of the scene
_GROUPS = {}


def _groups(name, s, most=6):
    """A link's spheres in groups of at most `most` that lie together (halved along the longest side): lists of indices, in the order they are stored."""
    key = (name, len(s), float(np.sum(s[:, 0])) if name.startswith("held ") else 0.0)
    if key in _GROUPS and not name.startswith("held "):
        return _GROUPS[key]
    out, todo = [], [np.arange(len(s))]
    while todo:
        i = todo.pop()
        if len(i) <= most:
            out.append(i)
            continue
        c = s[i, :3]
        a = int(np.argmax(c.max(0) - c.min(0)))
        o = i[np.argsort(c[:, a], kind="stable")]
        h = len(o) // 2
        todo += [o[h:], o[:h]]
    if not name.startswith("held "):
        _GROUPS[key] = out
    return out


class Scene:
    """The moving links (their spheres, and what the hands hold) against the pieces that stand near, in the ROOT frame, for one call."""

    def __init__(self, mv: Moving, links: dict, held, pieces, meshes, out, solid=None, lead=()):
        """links: {link: spheres (n, 4)} of the moving links; held: [(name, link, spheres in that link's frame)]; pieces: [(id, shape tuple)]
        in the root frame, id = what stands there (an index of the caller; own body parts: a string); meshes: [(id, wp.Mesh)] in the world.
        solid(link, link): do these two links of the body meet (HOST2_HANDS_COLLIDE)?  None: no two of them do.  Then every moving link is also a thing
        (the last columns), for the links it meets; of a pair the link of an arm in `lead` (the hands that go somewhere) is the one that meets, the other the thing."""
        K = _kernels()
        wp = K["wp"]
        self.mv, self.K, self.dev = mv, K, "cpu"
        L = K["Links"]()
        order = np.arange(mv.n)
        A = lambda a, t: wp.array(np.asarray(a), dtype=t, device=self.dev)  # noqa: E731
        L.par, L.kind, L.ax, L.n = A(mv.par.astype(np.int32), wp.int32), A(mv.kind.astype(np.int32), wp.int32), A(mv.ax.astype(np.float32), wp.vec3), int(mv.n)
        L.pre = A(np.concatenate([mv.prep, quat_of(mv.preR)], 1).astype(np.float32), wp.transform)
        rows = [(l, *mv.link[l], np.asarray(s, float)) for l, s in sorted(links.items(), key=lambda x: -mv.link[x[0]][0])]        # the hand first: it meets things first
        self.links = [r[0] for r in rows]
        for name, link, s in held:
            f, R, p = mv.link[link]
            rows.append((name, f, R, p, np.asarray(s, float)))
            self.links.append("held " + name)
        self.nl_body = len(links)
        sc, sr, lf, lc, lr, first, count, n = [], [], [], [], [], [], [], 0
        gf, gn, gc, gr, g1, g2 = [], [], [], [], [], []
        for name, f, R, p, s in rows:
            s = s[np.concatenate(_groups(name, s))]
            c = s[:, :3] @ R.T + p
            mid = 0.5 * (c.min(0) + c.max(0))
            sc.append(c)
            sr.append(s[:, 3])
            lf.append(f)
            lc.append(mid)
            lr.append(float((np.linalg.norm(c - mid, axis=1) + s[:, 3]).max()))
            first.append(n)
            count.append(len(s))
            gf.append(len(gc))
            at = 0
            for g in _groups(name, s):
                k = np.arange(at, at + len(g))
                m = 0.5 * (c[k].min(0) + c[k].max(0))
                gc.append(m)
                gr.append(float((np.linalg.norm(c[k] - m, axis=1) + s[k, 3]).max()))
                g1.append(n + at)
                g2.append(len(g))
                at += len(g)
            gn.append(len(gc) - gf[-1])
            n += len(s)
        self.lf = np.array(lf)
        self.on = [r[0] for r in rows[:len(links)]] + [link for _n, link, _s in held]          # the link of the body each one is, or hangs on
        side = lambda x: x.split("_")[0]  # noqa: E731
        pair = [(a, b) for a in range(len(rows)) for b in range(len(rows)) if a != b and solid(self.on[a], self.on[b])] if solid is not None else []
        pair = [(a, b) for a, b in pair if (b, a) not in pair or (side(self.on[a]) in lead, -a) > (side(self.on[b]) in lead, -b)]
        L.pa, L.pb, L.n_own = A(np.array([a for a, _b in pair] or [0], np.int32), wp.int32), A(np.array([b for _a, b in pair] or [0], np.int32), wp.int32), len(pair)
        L.lf, L.lc, L.lr = A(np.array(lf, np.int32), wp.int32), A(np.array(lc, np.float32), wp.vec3), A(np.array(lr, np.float32), wp.float32)
        L.gfirst, L.gcount, L.gc, L.gr = A(np.array(gf, np.int32), wp.int32), A(np.array(gn, np.int32), wp.int32), A(np.array(gc, np.float32), wp.vec3), A(np.array(gr, np.float32), wp.float32)
        L.first, L.count, L.nl = A(np.array(g1, np.int32), wp.int32), A(np.array(g2, np.int32), wp.int32), len(rows)
        L.sc, L.sr = A(np.concatenate(sc).astype(np.float32), wp.vec3), A(np.concatenate(sr).astype(np.float32), wp.float32)
        self.sc, self.sr, self.first, self.count = np.concatenate(sc), np.concatenate(sr), np.array(first), np.array(count)
        W = K["Things"]()
        self.ids = [i for i, _g in pieces] + [i for i, _m in meshes]
        np_ = len(pieces)
        if not np_:                                          # Warp wants at least one box in its tree
            pieces = [(None, (BALL, np.zeros((0, 4)), np.array([0.0, 0.0, -50.0]), np.zeros(3), 0.01, 0.0))]
        kind = np.array([g[0] for _i, g in pieces], np.int32)
        cnt = np.array([len(g[1]) for _i, g in pieces], np.int32)
        fst = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32)
        pl = np.concatenate([g[1] for _i, g in pieces] + [np.zeros((1, 4))]).astype(np.float32)
        ctr, axx = np.array([g[2] for _i, g in pieces], np.float32), np.array([g[3] for _i, g in pieces], np.float32)
        lo, hi = np.array([g[6] for _i, g in pieces], np.float32) if len(pieces[0][1]) > 6 else ctr - 0.01, np.array([g[7] for _i, g in pieces], np.float32) if len(pieces[0][1]) > 6 else ctr + 0.01
        W.kind, W.first, W.count, W.plane, W.centre, W.axis = A(kind, wp.int32), A(fst, wp.int32), A(cnt, wp.int32), A(pl, wp.vec4), A(ctr, wp.vec3), A(axx, wp.vec3)
        W.r, W.h = A(np.array([g[4] for _i, g in pieces], np.float32), wp.float32), A(np.array([g[5] for _i, g in pieces], np.float32), wp.float32)
        self._lo, self._hi = A(lo, wp.vec3), A(hi, wp.vec3)
        self.bvh = wp.Bvh(self._lo, self._hi)
        self.meshes = [m for _i, m in meshes]
        W.bvh, W.n = self.bvh.id, len(pieces)
        W.mesh, W.n_mesh = A(np.array([m.id for m in self.meshes] or [0], np.uint64), wp.uint64), len(self.meshes)
        if not np_:
            self.ids = [None] + self.ids
        base = len(self.ids)
        self.ids += self.links if pair else []               # the moving links as things
        self.solid = np.zeros((len(rows), len(self.ids)), bool)
        for p, i in enumerate(self.ids[:base] if solid is not None else ()):
            if isinstance(i, str):
                self.solid[:, p] = [bool(solid(a, i) or solid(i, a)) for a in self.on]
        for a, b in pair:
            self.solid[a, base + b] = True
        self.rides = np.arange(len(self.ids)) >= base
        W.out = wp.transform(wp.vec3(*[float(v) for v in out[1]]), wp.quat(*[float(v) for v in quat_of(out[0])[0]]))
        self.L, self.W, self.n = L, W, len(self.ids)
        self.shapes = [g for _i, g in pieces]
        self.checked = 0

    def face(self, F, l, p):
        """The spot of link l that is deepest in thing p at an arm pose (fk of one), and the direction of the face it meets (ROOT frame);
        None for a triangle mesh."""
        if p >= len(self.shapes):
            return None
        f, k = self.lf[l], self.first[l]
        c = self.sc[k:k + self.count[l]] @ F[0][f][0].T + F[1][f][0]
        kind, P, ctr, ax, r, h = self.shapes[p][:6]
        if kind == HULL:
            d = c @ P[:, :3].T - P[:, 3]
            i = int(np.argmin(d.max(1) - self.sr[k:k + self.count[l]]))
            return c[i], P[int(d[i].argmax()), :3]
        x = c - ctr
        if kind == BOX:
            d = np.abs(x @ P[:, :3].T) - P[:, 3]
            i = int(np.argmin(d.max(1) - self.sr[k:k + self.count[l]]))
            return c[i], P[int(d[i].argmax()), :3]
        a = x @ ax if kind != BALL else np.zeros(len(x))
        if kind == PILL:
            a = np.clip(a, -h, h)
        q = x - a[:, None] * ax if kind != BALL else x
        s = np.linalg.norm(q, axis=1) - r
        e = np.abs(a) - h if kind == ROD else np.full(len(x), -1e9)
        i = int(np.argmin(np.maximum(s, e) - self.sr[k:k + self.count[l]]))
        return c[i], (ax if e[i] > s[i] else q[i] / max(1e-9, float(np.linalg.norm(q[i]))))

    def req(self, table):
        """A wanted-distance table (links x things) -> what clear() takes."""
        wp = self.K["wp"]
        t = np.ascontiguousarray(table, np.float32)
        return wp.array(t, dtype=wp.float32, device=self.dev), wp.array(np.maximum(t.max(1), 0.0).astype(np.float32), dtype=wp.float32, device=self.dev)

    def _x(self, X):
        wp = self.K["wp"]
        X = np.atleast_2d(np.asarray(X, float))[:, self.mv.col]
        return wp.array(np.ascontiguousarray(X, np.float32), dtype=wp.float32, device=self.dev), wp.empty((len(X), self.mv.n), dtype=wp.transform, device=self.dev)

    def clear(self, X, req, stop=True, far=0.0):
        """(v [B]: how much further than wanted the nearest thing is - below 0 = too near; link index, thing index of that pair)."""
        wp = self.K["wp"]
        x, T = self._x(X)
        n = x.shape[0]
        v, l, p = wp.empty(n, dtype=wp.float32, device=self.dev), wp.empty(n, dtype=wp.int32, device=self.dev), wp.empty(n, dtype=wp.int32, device=self.dev)
        wp.launch(self.K["clear"], dim=n, inputs=[x, self.L, self.W, T, req[0], req[1], float(max(far, 1e-6)), int(stop), v, l, p], device=self.dev)
        self.checked += n
        return v.numpy(), l.numpy(), p.numpy()

    def clear_at(self, frame, R, p, req, far=0.0):
        """v [B] of clear() for the links of one frame alone, put at (R (3, 3), p (B, 3)): a hand as it is, moved without its arm."""
        wp = self.K["wp"]
        T = np.concatenate([p, np.repeat(quat_of(R), len(p), 0)], 1).astype(np.float32)
        v = wp.empty(len(p), dtype=wp.float32, device=self.dev)
        wp.launch(self.K["clear_at"], dim=len(p), inputs=[wp.array(T, dtype=wp.transform, device=self.dev), int(frame), self.L, self.W, req[0], req[1], float(max(far, 1e-6)), v], device=self.dev)
        return v.numpy()

    def pairs(self, X, far=FAR_M):
        """Distances (B, links, things), far where nothing is that near."""
        wp = self.K["wp"]
        x, T = self._x(X)
        D = wp.full((x.shape[0], len(self.links), self.n), float(far), dtype=wp.float32, device=self.dev)
        wp.launch(self.K["pairs"], dim=x.shape[0], inputs=[x, self.L, self.W, T, float(far), D], device=self.dev)
        self.checked += x.shape[0]
        return D.numpy()


def pieces_of(room, rows, R, t, Rr, pr):
    """Rows of a RoomShapes in the root frame (root pose Rr, pr in the world): (pieces for Scene, rows that are triangle meshes)."""
    out, mesh = [], []
    A = np.einsum("ji,njk->nik", Rr, R[room.body[rows]])
    b = (t[room.body[rows]] - pr) @ Rr
    c = np.einsum("nij,nj->ni", A, room.centre[rows]) + b
    h = np.einsum("nij,nj->ni", np.abs(A), room.half[rows])
    for i, k in enumerate(rows):
        g = room.shape(int(k))
        if g[0] == MESH:
            mesh.append(int(k))
            continue
        P = g[1]
        if g[0] == HULL and len(P):
            n = P[:, :3] @ A[i].T
            P = np.concatenate([n, (P[:, 3] + n @ b[i])[:, None]], 1)
        elif g[0] == BOX:
            P = np.concatenate([P[:, :3] @ A[i].T, P[:, 3:4]], 1)
        out.append((int(k), (g[0], P, A[i] @ g[2] + b[i], A[i] @ g[3], g[4], g[5], c[i] - h[i], c[i] + h[i])))
    return out, mesh


# ================================================================================================================ looking for a way
DIRS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
DIRS = DIRS / np.linalg.norm(DIRS, axis=1, keepdims=True)


class Way:
    """What was found: Q (joint path; its joints in the order of .joints) and cum (physics steps at which each point is due), or Q None = go as
    before; goals = where it ends when the goal itself is inside something fixed; info = what the outcome says (blocked_by, goal_inside, went_around, extra_m, plan_ms)."""

    led_from = None                                          # HOST2_PORT_AXIS: from this arm pose on the hand is held to its planned place by where it is measured

    def __init__(self, info, Q=None, cum=None, goals=None, joints=None):
        self.info, self.Q, self.cum, self.joints = info, Q, cum, joints
        self.goals = goals                                   # [(side, point, palm rotation)] in the ROOT frame when the way ends short of the goal


def shut(w) -> bool:
    """HOST2_FOLD_CLEAR=1: an arm's fold (a tuck, the arms in before a walk) that goes RUN_INTO_M or more into something and has no free way: it is not begun.
    Before, it went its usual way until the contact rule felt it: with solid hands into the robot's own chest, 78 and 203 N (beside an open incubator door)."""
    return os.environ.get("HOST2_FOLD_CLEAR", "0") == "1" and w is not None and w.Q is None and bool(w.info.get("runs_into"))


def blocked(w) -> bool:
    """HOST2_FOLD_CLEAR=1: the usual way in is not free and none around it was found, however little it goes into what stands there (shut: RUN_INTO_M or more).
    An empty hand is lifted first on that way; beside the robot's own head that lift met it with 14 to 22 N and the walk was refused (clean exam, ester k 167), while the
    joints straight in were free from the same place."""
    return os.environ.get("HOST2_FOLD_CLEAR", "0") == "1" and w is not None and w.Q is None


class Finder:
    """One per body session.  body: a dict
        tree      {"root", "kids"} (class Moving)
        spheres   {link: (n, 4)} (spheres.py)
        limits    {joint: (lo, hi)};  rate {joint: rad/s or m/s} the fastest a path may move it;  lever {joint: m} how far its links reach
        palms     {side: (link, local grasp point)};  arms {side: [joints, shoulder first]};  torso [joints]
        cost      {joint: dearness in the inverse kinematics} (left out = 1)
        seeds     [{joint: angle}] arm places tried for other goal poses of the elbow
        torso_spread {joint: how far a torso joint is varied when other goal poses are looked for}
        near_body words in a link's name that are never checked against the body itself (the shoulder's own links)
    room() -> RoomShapes; name(prim path) -> what a stop message calls it."""

    def __init__(self, body, room, name=None, log=None):
        self.b, self._room, self.name, self.log = body, room, name or (lambda p: p.rsplit("/", 1)[-1]), log or (lambda m: None)
        self.meshes, self.things = {}, {}                    # triangle meshes of the room in Warp; spheres of things held, both kept
        self.last = None                                     # timings of the last call

    # ---- the picture of now
    def _mesh(self, room, k):
        if k not in self.meshes:
            wp = _kernels()["wp"]
            _m, p, tri = room.shape(k)
            self.meshes[k] = wp.Mesh(points=wp.array(p.astype(np.float32), dtype=wp.vec3, device="cpu"),
                                     indices=wp.array(np.asarray(tri, np.int32).ravel(), dtype=wp.int32, device="cpu"))
        return self.meshes[k]

    def _held(self, room, R, t, held, palm_w, mv):
        """[(name, palm link, spheres in the palm's frame)] and the rows they are made of: the thing a hand holds and what rides in or on it
        (small bodies whose middle lies in its box: a cap, a bar, the tubes of a rack)."""
        out, rows = [], []
        mid = np.einsum("nij,nj->ni", R[room.body], room.centre) + t[room.body]
        half = np.einsum("nij,nj->ni", np.abs(R[room.body]), room.half)
        for side, paths in (held or {}).items():
            link = self.b["palms"][side][0]
            if mv.link[link][0] < 0:                         # a hand that stands still: what it holds stays a thing of the room
                continue
            Rp, pp = palm_w[side]
            own = np.zeros(len(room.body), bool)
            for path in paths:
                b = [i for i, x in enumerate(room.bodies) if x == path or x.startswith(path + "/")]
                own |= np.isin(room.body, b)
            if not own.any():
                continue
            # 12-22: the box in the held thing's own axes, not the room's: the upright box round a tipped bottle is large and the glass it is
            # poured into (its middle inside that box) was taken as held too: "at the goal the held beaker would be .. inside .."
            b0 = int(room.body[own][0])
            m0, h0 = (mid - t[b0]) @ R[b0], np.einsum("nij,nj->ni", np.abs(np.einsum("ji,njk->nik", R[b0], R[room.body])), room.half)
            lo, hi = (m0[own] - h0[own]).min(0) - 0.01, (m0[own] + h0[own]).max(0) + 0.01
            near = np.unique(room.body[(room.body >= 0) & ~own & np.all((m0 > lo) & (m0 < hi), 1)])
            if PIPETTE_BARE() and any("tool_pipette" in x for x in paths) or SPOON_BARE() and any(SPOONS.search(x) for x in paths):
                near = []                                # nothing rides in a pipette; a small bottle it dips into was taken as held too
            bodies = list(np.unique(room.body[own]))
            for i in near:
                k = room.body == i
                l, h = (m0[k] - h0[k]).min(0), (m0[k] + h0[k]).max(0)
                if np.all(0.5 * (l + h) > lo) and np.all(0.5 * (l + h) < hi) and np.all(h - l < 1.3 * (hi - lo)):
                    bodies.append(i)
            for i in bodies:
                ks = np.nonzero(room.body == i)[0]
                rows += [int(k) for k in ks]
                if any(room.bodies[i] == x or room.bodies[i].startswith(x + "/") for x in getattr(self, "unseen", ())):
                    continue                             # it goes with the hand and is not looked at (the body's around.look says when)
                if i not in self.things:
                    from .spheres import of_thing

                    self.things[i] = of_thing([room.points(int(k)) for k in ks])
                s = self.things[i]
                c = (s[:, :3] @ R[i].T + t[i] - pp) @ Rp
                out.append((self.name(room.bodies[i]), link, np.concatenate([c, s[:, 3:4]], 1)))
        return out, rows

    def picture(self, joints, q, root, held=None, palm_w=None, q_to=None, over=None, lead=()):
        """(Moving, Scene) of now: q = joint angles by name (the moving ones at their start).  q_to: standing joints that something holds back now
        and that go on to this angle when the hand comes away (fingers opening against a bench): their links are taken at both ends and half way.
        over: arm poses (k, n) the motion comes past, for a motion of the torso alone (both arms ride on it: the room round them all the way)."""
        room = self._room()
        R, t = room.poses()
        lim = self.b["limits"]
        mv = Moving(self.b["tree"], q, joints, [lim[n][0] for n in joints], [lim[n][1] for n in joints])
        Rr, pr = root
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        F = mv.fk([[q[n] for n in joints]] if over is None else over)
        for s, js in self.b["arms"].items():
            if js[0] in joints or over is not None:
                for x in mv.at(F, self.b["shoulder"][s])[0]:
                    c = pr + Rr @ x
                    lo, hi = np.minimum(lo, c - REACH_M), np.maximum(hi, c + REACH_M)
        if any(n in joints for n in self.b["torso"]):
            lo, hi = lo - 0.15, hi + 0.15
        held_s, held_rows = self._held(room, R, t, held, palm_w, mv)
        rows = room.near(R, t, lo, hi)
        if held_rows:
            rows = rows[~np.isin(rows, held_rows)]
        pcs, mesh = pieces_of(room, rows, R, t, Rr, pr)
        links, sp = {}, self.b["spheres"]
        to = [Moving(self.b["tree"], {**q, **{n: q[n] + (v - q[n]) * u for n, v in q_to.items()}}, joints, mv.lo, mv.hi) for u in (0.5, 1.0)] if q_to else []
        for l, (f, Rl, pl) in mv.link.items():
            if l not in sp:
                continue
            if f >= 0:
                links[l] = sp[l]
                for m2 in to:
                    _f, R2, p2 = m2.link[l]
                    if np.abs(p2 - pl).max() > 0.002 or np.abs(R2 - Rl).max() > 0.02:
                        links[l] = np.concatenate([links[l], np.column_stack([(sp[l][:, :3] @ R2.T + p2 - pl) @ Rl, sp[l][:, 3]])])
            else:                                            # a part of the body that stands still: balls in the picture
                c = sp[l][:, :3] @ Rl.T + pl
                for x, r in zip(c, sp[l][:, 3]):
                    pcs.append((l, (BALL, np.zeros((0, 4)), x, np.zeros(3), float(r), 0.0, x - r, x + r)))
        sc = Scene(mv, links, held_s, pcs, [(k, self._mesh(room, k)) for k in mesh], (Rr, pr), self.b.get("solid"), lead)
        sc.room, sc.pose = room, (R, t, Rr, pr)
        sc.of_body = np.array([room.body[i] if not isinstance(i, str) and i is not None else -1 for i in sc.ids])
        sc.loose = np.append(room.loose(), False)[sc.of_body]
        sc.is_held = np.array([l.startswith("held ") for l in sc.links])
        sc.half = np.array([float(s[:, 3].max()) for _n, _l, s in held_s]).reshape(-1, 1)          # half the thickness of each thing held
        sc.slim = np.minimum(FREE_TOL_HELD_M, SLIM * sc.half)
        sc.gate = np.minimum(FREE_TOL_HELD_M, sc.half)      # ... in the mouth of an opening: its middle line passes
        sc.held_balls = [np.asarray(s) for _n, _l, s in held_s]
        sc.line = np.array([self._line_of(s) for _n, _l, s in held_s]).reshape(-1, 3)              # its long axis in the frame of the palm link it hangs on; zeros: it has none
        sc.own = np.array([isinstance(i, str) for i in sc.ids])
        sc.ghost = sc.own[None] & ~sc.solid                  # own parts that pass through each other in the simulator
        nb = self.b.get("near_body", ())
        sc.skip_own = np.array([any(w in l for w in nb) for l in sc.links])
        return mv, sc

    def thing(self, sc, p):
        i = sc.ids[p]
        if isinstance(i, str):
            return i[5:] if i.startswith("held ") else (own_part(i) if self.b.get("solid") else "") or HS.part(i) or i.replace("_link", "")
        return self.name(sc.room.name(i))

    # ---- the wanted distances
    @staticmethod
    def _line_of(s):
        """The long axis of a thing's balls (n, 4) when it is a long one (three times as long as thick), else zeros."""
        c = s[:, :3] - s[:, :3].mean(0)
        u = np.linalg.svd(c, full_matrices=False)[2][0] if len(c) > 2 else np.zeros(3)
        a = c @ u
        side = float(np.linalg.norm(c - a[:, None] * u, axis=1).max()) + float(s[:, 3].max())
        return u if a.size and float(a.max() - a.min()) + 2 * float(s[:, 3].max()) > 6.0 * side else np.zeros(3)

    @staticmethod
    def _table(sc, Ds, Dg, m, own=0.006):
        """Wanted distance per link - thing pair on a way: m, less for pairs that are nearer than that at the start or the goal, never below
        TOUCH_M; own body parts that pass through each other in the simulator: own, less where the start or the goal is nearer."""
        d = np.minimum(Ds, Dg) - 0.0005
        T = np.clip(d, TOUCH_M, m)
        if sc.own.any():
            T[sc.ghost] = np.clip(d, -0.05, own)[sc.ghost]
            T[sc.skip_own[:, None] & sc.ghost] = -1.0
        return T

    def _times(self, joints, held):
        r = np.array([self.b["rate"][n] for n in joints], float)
        return r * (0.5 if held else 1.0)

    def _dense(self, mv, X, lever, step=EDGE_STEP_M):
        """A joint path with its points at most `step` of link travel apart; -> (points, index of the segment each belongs to)."""
        X = np.asarray(X, float)
        n = np.maximum(1, np.ceil((np.abs(np.diff(X, axis=0)) * lever).sum(1) / step).astype(int))
        out = [X[i] + (X[i + 1] - X[i]) * (np.arange(k)[:, None] / k) for i, k in enumerate(n)]
        return np.concatenate(out + [X[-1:]]), np.concatenate([np.full(k, i) for i, k in enumerate(n)] + [[len(n) - 1]])

    def _free_table(self, sc, Ds):
        """What counts as free when the way as planned is looked at: no overlap over the tolerance, nothing pressed at the start pressed deeper."""
        t = np.minimum(-FREE_TOL_M, Ds - 0.001)
        t[sc.is_held] = np.minimum(-sc.slim, Ds[sc.is_held] - 0.002)
        t[sc.solid] = np.minimum(-FREE_TOL_OWN_M, Ds - 0.001)[sc.solid]
        t[sc.ghost] = -1.0                                   # (nothing holds these in the simulator)
        return t

    def _slides(self, mv, sc, X, d):
        """Per link: True for a long thing in the hand that this way only moves along its own axis, through an opening its middle line passes: a tube on its way down
        into a rack, a bore, a clamp, up and down in it, out of it.  It may then touch the opening's walls all along (they lead it; the contact rule watches): the
        balls it is made of bulge, and a lean of 1.5 deg is 3 mm at a plate 117 mm above its foot.  12-22: such a tube, already in its hole, was pulled out
        again and led round the rack because its wall touched the plate: "went around .. (+0.14 m)", 29 deg askew, lost; no tube of 18 came to stand in the NMR rack."""
        out = np.zeros(len(sc.links), bool)
        idx = np.nonzero(sc.is_held)[0]
        if not len(idx) or not np.abs(sc.line).any():
            return out
        F = mv.fk(X[[0, -1]])
        D = None
        for n, i in enumerate(idx):
            u, link = sc.line[n], self._palm_of(mv, sc, i)
            if not np.abs(u).any() or link is None:
                continue
            p, R = mv.at(F, *link)
            v = p[1] - p[0]
            go = float(np.linalg.norm(v))
            turned = float(np.linalg.norm(rotvec_b((R[1] @ R[0].T)[None])[0]))
            if go < 0.002 or turned > math.radians(3.0) or abs(float(v @ (R[0] @ u))) < math.cos(math.radians(SLIDE_DEG)) * go:
                continue
            D = np.array(sc.pairs(X), float) if D is None else D
            near = np.where(sc.own[None], 1.0, D[:, i]).min(1)
            k = np.nonzero(near < -0.0005)[0]
            if len(k) and (near[k[0]:][d[k[0]:] <= d[k[0]] + SLIDE_ENTRY_M] < min(-float(sc.gate[n, 0]), float(near[0]) - 0.002)).any():
                continue                                     # its foot comes down on the wall beside the opening
            out[i] = True
        for n, i in enumerate(idx):                          # its cap goes with it
            out[i] |= any(out[j] and sc.links[i] == sc.links[j] + "_cap" for j in idx)
        return out

    def _stays_in(self, mv, sc, X, side, hit, l, p, Ds) -> bool:
        """HOST2_SHORT_STRAIGHT: this way is short and keeps the hand's turn, a long thing in this hand (a tube, a tool: what has a middle line) stands in an opening when it begins, the way goes across its axis
        (along it the ways of an opening are looked at as before), and it is all that meets anything, and only what it stands in; never a vessel that stands free: it would be pushed over.  A finger that meets
        something, touched already or not: as before (calcination k 146: pushed on past a neighbouring spatula it lay at, 14 N, the tool lost)."""
        g, R = mv.at(mv.fk(X[[0, -1]]), *self.b["palms"][side])
        v, far = g[1] - g[0], float(np.linalg.norm(g[1] - g[0]))
        if not 0.0 < far <= SHORT_M or float(np.linalg.norm(rotvec_b((R[1] @ R[0].T)[None])[0])) > math.radians(SHORT_DEG):
            return False
        held = np.nonzero(sc.is_held)[0]
        if tubes_only() and not all(TUBES.search(sc.links[i]) for i in held if sc.on[i] == self.b["palms"][side][0]):
            return False
        long = [(n, i) for n, i in enumerate(held) if np.abs(sc.line[n]).any() and sc.on[i] == self.b["palms"][side][0]]
        body = np.where(sc.of_body >= 0, sc.of_body, -2 - np.arange(sc.n))
        near = np.where(np.broadcast_to(sc.own[None, :] | sc.ghost, Ds.shape), 1.0, Ds) < OPENING_M
        free = np.array([bool(v) and not HOLDS.search(sc.room.bodies[int(b)]) for v, b in zip(sc.loose, sc.of_body)])          # a free bottle is no opening to stay in: it is pushed over
        at = {int(b) for _n, i in long for b in body[near[i] & ~free]}
        if not at:
            return False
        across = all(abs(float(v @ (R[0] @ sc.line[n]))) <= SHORT_ALONG * far for n, _i in long)
        there = lambda i, b: bool(across and sc.is_held[i] and int(b) in at)  # noqa: E731
        if not all(there(l[i], body[p[i]]) for i in hit):
            return False
        met = (np.array(sc.pairs(X), float) < self._free_table(sc, Ds)).any(0)          # (hit names one pair for each arm pose: all of them; a door that would give way counts as met: then as before)
        return all(there(i, body[c]) for i, c in zip(*np.nonzero(met)))

    def _line_out(self, mv, sc, x, side, goal=False):
        """From arm pose x, where a slim thing in this hand stands in an opening (a tube in the hole of a rack, in a bore, in a clamp): the arm poses along the thing's own
        axis, hand first, until nothing is near it any more, x among them, first.  None: it is slim in no hand, stands in no opening, or no arm pose leads that way."""
        idx = [i for n, i in enumerate(np.nonzero(sc.is_held)[0]) if np.abs(sc.line[n]).any() and sc.half[n, 0] <= (HOLE_HALF_M if goal and (hole_axis_on() or PA.on() and sc.__dict__.get("at_port")) else FREE_TOL_HELD_M) and sc.on[i] == self.b["palms"][side][0]]
        if not idx:
            return None
        D0 = np.array(sc.pairs(x[None])[0], float)
        off = np.broadcast_to(sc.own[None, :] | sc.ghost, D0.shape)
        D0[off] = 1.0
        i = idx[0]
        if float(D0[i].min()) >= OPENING_M:
            return None
        n = list(np.nonzero(sc.is_held)[0]).index(i)
        thick = float(sc.half[n, 0]) > FREE_TOL_HELD_M         # HOST2_HOLE_AXIS, HOST2_PORT_AXIS only
        h = self.b["palms"][side]
        F = mv.fk(x[None])
        (g,), (R,) = mv.at(F, *h)
        u, ball = R @ sc.line[n], sc.held_balls[n]
        u = u if float((R @ (np.asarray(h[1], float) - ball[:, :3].mean(0))) @ u) >= 0.0 else -u              # out of the opening = the way the hand is
        if thick and sc.__dict__.get("at_port"):
            u = PA.outward(mv, sc, x, h[0], i, u)            # (the hand may hold a syringe on either side of its middle)
        if thick and u[2] > math.cos(math.radians(PLUMB_DEG)):
            u = np.array([0.0, 0.0, 1.0])                    # (the line laid through a thick tube's balls is up to 1.3 deg off the tube's own: 2 mm at the rim)
        long = float(np.ptp(ball[:, :3] @ sc.line[n]))
        out, rng, cost = [x], np.random.default_rng(0), np.array([self.b.get("cost", {}).get(j, 1.0) for j in mv.joints])
        for k in range(1, int((long + 0.03) / SLIDE_STEP_M) + 2):
            now = out[-1]
            near = now + np.concatenate([np.zeros((1, len(now))), rng.normal(0.0, 0.1, (11, len(now)))])
            gp, gR = np.repeat((g + k * SLIDE_STEP_M * u)[None], len(near), 0), np.repeat(R[None], len(near), 0)
            Z, ok = mv.solve(near, [h], [(gp, gR)], cost, nom=np.broadcast_to(now, near.shape))
            if not ok.any():
                return None
            z = min((v for v, o in zip(Z, ok) if o), key=lambda v: float(np.abs(v - now).max()))
            if os.environ.get("HOST2_LINE_TRUE", "0") == "1":              # to .1 mm and .02 deg.  solve()'s own .8 mm and .34 deg are 2 mm at the foot of an NMR tube 24 cm from the palm; its hole in the rack's upper deck leaves it .75
                y, fine = mv.solve(z[None], [h], [(gp[:1], gR[:1])], cost, iters=80, null=0.0, pos_tol=1e-4, rot_tol=4e-4)
                z = y[0] if fine[0] else z
            if float(np.abs(z - now).max()) > 0.25:
                return None
            out.append(z)
            D = np.array(sc.pairs(z[None])[0], float)
            D[off] = 1.0
            rest = ~sc.is_held
            if (D[rest] < np.minimum(-FREE_TOL_M, D0[rest] - 0.001)).any():
                return None                                  # the hand or the arm itself meets something on that line
            if thick and k == 2 and float(D[idx].min()) >= OPENING_M:
                return None                                  # clear 10 mm up: it stands on something, in no opening
            if float(D[idx].min()) >= (OVER_RIM_M if thick else OPENING_M):
                return np.array(out)
        return None

    def _mouth(self, mv, sc, x, side, k=0.0):
        """HOST2_TIP_LINE: at arm pose x the long thing in this hand stands in a mouth, shut all round -> (its row, its axis towards the hand, the table that looks at it alone, how near it is there), else None."""
        link = self.b["palms"][side][0]
        for n, i in enumerate(np.nonzero(sc.is_held)[0]):
            things = ~(sc.own | sc.rides | sc.ghost[i])
            if sc.on[i] != link or not np.abs(sc.line[n]).any() or not things.any():
                continue
            t = np.full((len(sc.links), sc.n), -1.0)
            t[i, things] = 0.0
            rq, f = sc.req(t), mv.link[link][0]
            F = mv.fk(x[None])
            R, p = F[0][f][0], F[1][f][0] + k                # (k: the arm pose moved by so much, m)
            ball = sc.held_balls[n]
            c = sc.line[n] if float((np.asarray(self.b["palms"][side][1], float) - ball[:, :3].mean(0)) @ sc.line[n]) >= 0.0 else -sc.line[n]
            c = thin_end(ball, c)                            # the thin end's own side: a pipette held low on its shaft has more of it over the hand than under it
            if sc.half[n, 0] <= FREE_TOL_HELD_M or c is None:
                continue                                     # thin all along (_line_out leads it), or no thin end (a tube, a bottle)
            u = R @ c
            e = np.linalg.svd(u[None])[2][1:]                # two directions across it
            a = 2.0 * np.pi * np.arange(MOUTH_DIRS) / MOUTH_DIRS
            r = np.arange(0.002, MOUTH_LOOK_M + 1e-6, 0.002)
            v = sc.clear_at(f, R, np.concatenate([p[None], p + (r[:, None, None] * (np.cos(a)[:, None] * e[0] + np.sin(a)[:, None] * e[1])[None]).reshape(-1, 3)]), rq, far=0.03)
            if v[1:].reshape(len(r), -1).min(0).max() < min(-MOUTH_DEEP_M, float(v[0]) - MOUTH_MORE_M):
                return i, u, rq, float(v[0])
        return None

    def _mouth_out(self, mv, sc, x, side):
        """HOST2_TIP_LINE: (the arm poses along that axis, x first, until the thing is out of the mouth, what _mouth() said), or None: it is in no mouth, or no arm pose leads out that way."""
        m = self._mouth(mv, sc, x, side)
        if m is None:
            return None
        i, u, _rq, _v = m
        h, D0 = self.b["palms"][side], np.array(sc.pairs(x[None])[0], float)
        off = np.broadcast_to(sc.own[None, :] | sc.ghost, D0.shape)
        rest = ~sc.is_held
        (g,), (R,) = mv.at(mv.fk(x[None]), *h)
        cost, out, free = np.array([self.b.get("cost", {}).get(j, 1.0) for j in mv.joints]), [np.asarray(x, float)], None
        for k in range(1, int(0.30 / SLIDE_STEP_M)):
            if free is not None and (k - free) * SLIDE_STEP_M > MOUTH_OVER_M + 1e-9:
                break
            to = [((g + k * SLIDE_STEP_M * u)[None], R[None])]
            z, ok = mv.solve(out[-1][None], [h], to, cost, nom=out[-1][None])
            if not ok[0]:                                    # the lift stood 2 mm under its top: pressed on against it the solver stops there, though waist and arm can go on: the joints at an end held
                ends = np.minimum(np.minimum(out[-1], z[0]) - mv.lo, mv.hi - np.maximum(out[-1], z[0])) < 0.003
                cost = np.where(ends, 1e6, cost)
                z, ok = mv.solve(out[-1][None], [h], to, cost, iters=80, nom=out[-1][None]) if ends.any() else (z, ok)
            y, fine = mv.solve(z, [h], to, cost, iters=80, null=0.0, pos_tol=1e-4, rot_tol=4e-4) if ok[0] else (z, ok)
            z = y[0] if fine[0] else z[0]
            if not ok[0] or float(np.abs(z - out[-1]).max()) > 0.25:
                break
            D = np.where(off, 1.0, sc.pairs(z[None])[0])
            if (D[rest] < np.minimum(-FREE_TOL_M, np.where(off, 1.0, D0)[rest] - 0.001)).any():
                break                                        # the hand or the arm itself meets something on that line
            out.append(z)
            if free is None and float(D[i].min()) >= OPENING_M and self._mouth(mv, sc, z, side) is None:
                free = k
        end = np.minimum(BENT_ROOM_M, np.where(off, 1.0, D0)[rest] - 0.001)
        if free is None or (np.where(off[None], 1.0, sc.pairs(np.array(out)))[:, rest] < end[None]).any():
            z = self._other_bend(mv, sc, np.asarray(x, float), side, i, u, (g, R), off, rest, end)
            if z is not None and (free is None or z[1] > float((np.where(off[None], 1.0, sc.pairs(np.array(out)))[:, rest] - end[None]).min())):
                return z[0], m
        return None if free is None else (np.array(out), m)

    def _other_bend(self, mv, sc, x, side, i, u, at, off, rest, end):
        """HOST2_TIP_LINE: _mouth_out()'s line where the arm comes near something on it (the shoulder under the hood's sash: 36 mm short, "no way around was found"): the arm poses over the mouth are looked at
        first, bent in many ways, and the line goes down from x to the one with room, turning evenly.  An idle arm stays as it is.  -> (the arm poses, x first; how much more room than end on them, m), or None."""
        h, (g, R), top = self.b["palms"][side], at, int(0.30 / SLIDE_STEP_M)
        K = next((k for k in range(1, top) if self._mouth(mv, sc, x, side, k * SLIDE_STEP_M * u) is None), None)
        if K is None:
            return None
        own = np.array([all(j not in js for s, js in self.b["arms"].items() if s != side) for j in mv.joints])
        cost = np.where(own, [self.b.get("cost", {}).get(j, 1.0) for j in mv.joints], 1e6)
        rng, n, deep = np.random.default_rng(0), BENT_TRIES, np.minimum(-FREE_TOL_M, end)
        X0 = x + rng.normal(0.0, 1.0, (n, len(x))) * np.where(own, 0.3, 0.0) * np.linspace(0.0, 1.5, n)[:, None]
        over = K + int(round(MOUTH_OVER_M / SLIDE_STEP_M))
        for hi in (over, K):
            gp, gR = np.repeat((g + hi * SLIDE_STEP_M * u)[None], n, 0), np.repeat(R[None], n, 0)
            Z, ok = mv.solve(X0, [h], [(gp, gR)], cost, iters=60, nom=X0)
            Z = Z[ok]
            if not len(Z):
                continue
            more = (np.where(off[None], 1.0, sc.pairs(Z))[:, rest] - end[None]).reshape(len(Z), -1).min(1)
            best = None
            for j in np.argsort(-np.minimum(more, 0.0) + 0.02 * np.abs(Z - x).max(1))[:12]:
                if more[j] < float((deep - end).min()):
                    break
                s = np.arange(1, 2 * hi + 1) / (2.0 * hi)      # (every 2.5 mm: the hand stays on its line while the arm turns)
                nom = x + s[:, None] * (Z[j] - x)
                Y, ok = mv.solve(nom, [h], [(g + (s * hi * SLIDE_STEP_M)[:, None] * u, np.repeat(R[None], len(s), 0))], cost, iters=80, null=0.3, nom=nom, pos_tol=3e-4, rot_tol=2e-3)
                Y = np.concatenate([x[None], Y])
                if not ok.all() or float(np.abs(np.diff(Y, axis=0)).max()) > 0.2:
                    continue
                D = np.where(off[None], 1.0, sc.pairs(Y))[:, rest]
                if (D < deep[None]).any():
                    continue
                v = float((D - end[None]).min())
                if best is None or v > best[1]:
                    best = Y, v
                if v >= 0.0:
                    break
            if best is not None:
                return best
        return None

    def _through_the_rim(self, mv, sc, X, side, leg, m, lever, into=False):
        """HOST2_TIP_LINE: (index, row, thing) of the first arm pose of the way X, which starts in a mouth, where the held thing goes into the mouth's wall before it is out of it, else None.
        into (X turned round: the way into a mouth; HOST2_TIP_LINE=2): the tip that only grazes the rim on its slanting way down counts too (2 mL vials, from 7 mm beside and 11 mm above: over the lip by 1 mm)."""
        h, (i, u, rq, v0) = self.b["palms"][side], m
        p, _R = mv.at(mv.fk(X), *h)
        high = float(leg) if np.isscalar(leg) else float((mv.at(mv.fk(leg[[0, -1]]), *h)[0][:, :] @ u) @ np.array([-1.0, 1.0]))
        gone = np.nonzero(((p - p[0]) @ u >= high - 0.001) | (np.linalg.norm(p - p[0], axis=1) > high + 0.06))[0]
        n = int(gone[0]) if len(gone) else len(X) - 1
        if n < 1:
            return None
        Z, seg = self._dense(mv, X[: n + 1], lever, 0.0025)
        v, _l, q = sc.clear(Z, rq, stop=False, far=0.03)
        k = np.nonzero(v < (min(-MOUTH_NEAR_M, v0 - 0.001) if into else min(-MOUTH_DEEP_M, v0 - 0.002)))[0]
        return (int(seg[k[0]]), int(i), int(q[k[0]])) if len(k) else None

    def _rim_met(self, mv, sc, W, side, lever, end_only=False):
        """HOST2_TIP_LINE=3: does the held thing go through the wall of a mouth that the way W leaves or comes into (end_only: comes into)?  Asked without a line out of it: there may be none (the head at the sash)."""
        for Y, into in ((W, False), (W[::-1], tip_near()))[int(end_only):]:
            m = self._mouth(mv, sc, Y[0], side)
            K = m and next((k for k in range(1, int(0.30 / SLIDE_STEP_M)) if self._mouth(mv, sc, Y[0], side, k * SLIDE_STEP_M * m[1]) is None), None)
            if K and self._through_the_rim(mv, sc, Y, side, K * SLIDE_STEP_M + MOUTH_OVER_M, m, lever, into) is not None:
                return True
        return False

    def _arm_alone(self, mv, sc, X, side, goal, lever):
        """HOST2_TIP_LINE=3: a short straight move that starts or ends with the held thing in a mouth, by the arm alone, waist, lift and the other arm as they stand -> its arm poses, or None (not short, no mouth, not reached, something met)."""
        x, h, (P, R) = np.asarray(X[0], float), self.b["palms"][side], goal
        (g,), (G,) = mv.at(mv.fk(x[None]), *h)
        far, turn = float(np.linalg.norm(P - g)), rotvec_b((R @ G.T)[None])[0]
        if not 1e-4 < far <= ALONE_M or float(np.linalg.norm(turn)) > ALONE_RAD:
            return None
        s = np.linspace(0.0, 1.0, 1 + max(2, int(np.ceil(far / ALONE_STEP_M))))[1:]
        own = np.array([all(j not in js for a, js in self.b["arms"].items() if a != side) and any(j in js for js in self.b["arms"].values()) for j in mv.joints])
        cost = np.where(own, [self.b.get("cost", {}).get(j, 1.0) for j in mv.joints], 1e6)
        Y, ok = mv.solve(np.repeat(x[None], len(s), 0), [h], [(g + s[:, None] * (P - g), rot_of(s[:, None] * turn) @ G)], cost, iters=80, null=0.0, pos_tol=3e-4, rot_tol=2e-3)
        Y = np.concatenate([x[None], Y])
        if not ok.all() or float(np.abs(np.diff(Y, axis=0)).max()) > 0.1:
            return None
        if self._mouth(mv, sc, Y[0], side) is None and self._mouth(mv, sc, Y[-1], side) is None:
            return None
        D = sc.pairs(Y)
        off = np.broadcast_to(sc.own[None, :] | sc.ghost, D.shape[1:])
        low = np.where(sc.is_held[:, None], -FREE_TOL_HELD_M, 0.0)
        if (~off & (D < np.minimum(low, D[0] - 0.001))).any() or self._rim_met(mv, sc, Y, side, lever):
            return None
        return Y

    def _by_its_line(self, mv, sc, joints, q, X, goals, root, held, palm_w, speed, dt, limit_s, info, names, t0, q_to, asks, legs=(None, None)):
        """The way of a slim thing that starts or ends in an opening: along its own axis out of it, around whatever stands there, along its own axis into it.
        looked for as any other way it was led into the NMR rack from the front, across a plate 3 mm thick (which is never "deep"), and lost.
        -> a Way, or None: nothing of that kind, looked for as before."""
        side, at_port = goals[0][0], bool(sc.__dict__.get("at_port"))
        out, into = (self._line_out(mv, sc, X[0], side) if legs[0] is None else legs[0]), (self._line_out(mv, sc, X[-1], side, True) if legs[1] is None else legs[1])
        lever = np.array([self.b["lever"][n] for n in joints])
        for leg in (out, None if into is None else into[::-1]):              # its middle line has to pass the opening
            if leg is not None:
                Y, _s = self._dense(mv, leg, lever)
                d = np.concatenate([[0.0], np.cumsum((np.abs(np.diff(Y, axis=0)) * lever).sum(1))])
                if not self._slides(mv, sc, Y, d)[sc.is_held].any():
                    return None
        if out is None and into is None:
            return None
        a, b = X[0] if out is None else out[-1], X[-1] if into is None else into[-1]
        (P,), (R,) = mv.at(mv.fk(b[None]), *self.b["palms"][side])
        w = self.way(joints, dict(q, **{j: float(v) for j, v in zip(joints, a)}), np.stack([a, b]), [(side, P, R)], root, held, palm_w, speed, dt, limit_s,
                     fixed=into is not None, q_to=q_to, asks=asks) if float(np.abs(b - a).max()) > 1e-6 else None
        if w is not None and (w.Q is None or w.goals):
            return None                                      # no way to that line: as before
        W = np.concatenate(([] if out is None else [out[:-1]]) + [np.stack([a, b]) if w is None else np.asarray(w.Q, float)] + ([] if into is None else [into[::-1][1:]]))
        W = W[np.concatenate([[True], np.abs(np.diff(W, axis=0)).max(1) > 1e-7])]
        (cum, length, straight), led = self._due(mv, W, goals, joints, True, speed, dt), None
        if into is not None and at_port:
            cum, led = PA.slowly(cum, len(into) - 1, SLIDE_STEP_M, dt), len(W) - len(into)
        info.update(hand_path_m=round(length, 3), extra_m=round(length - straight, 3), way="along its own axis " + " and ".join((["out of"] if out is not None else []) + (["into"] if into is not None else [])) + " the opening",
                    went_around=names[:4], plan_ms=round((time.perf_counter() - t0) * 1e3))
        w = Way(info, W, cum, None, joints)
        w.led_from = led
        return w

    def _found_by_the_mouth(self, mv, sc, joints, q, W, goals, root, held, palm_w, speed, dt, limit_s, info, names, t0, q_to, asks):
        """HOST2_TIP_LINE: a way W that was found round something else, whose tip goes through the wall of a mouth it leaves or comes into: with those ends along the axis -> a Way, or None: it does not, or no such way (then W, as before)."""
        side, lever = goals[0][0], np.array([self.b["lever"][n] for n in joints])
        ends = [self._mouth_out(mv, sc, W[e], side) for e in (0, -1)]
        if not (ends[0] is not None and self._through_the_rim(mv, sc, W, side, *ends[0], lever) is not None
                or ends[1] is not None and self._through_the_rim(mv, sc, W[::-1], side, *ends[1], lever, tip_near()) is not None):
            return None
        return self._by_its_line(mv, sc, joints, q, W, goals, root, held, palm_w, speed, dt, limit_s, info, names, t0, q_to, asks, tuple(None if e is None else e[0] for e in ends))

    def _palm_of(self, mv, sc, i):
        """(link, point) of the palm that link i of the picture hangs on; None: not on a palm."""
        for s in self.b["palms"]:
            if sc.on[i] == self.b["palms"][s][0]:
                return self.b["palms"][s]
        return None

    @staticmethod
    def asked_bodies(room, asks):
        """{index of the rigid body: sense} of the parts the open step asks a hand to move (asks: rua/host2/asked.py parts()); None: not known, every part that can gives way."""
        if asks is None:
            return None
        return {i: s for i, b in enumerate(room.bodies) for root, links, s in asks if f"/{root}/" in str(b) and str(b).rsplit("/", 1)[-1] in links}

    def _hits(self, mv, sc, X, table, works, ask=None):
        """Arm poses of X that meet something of the room, things that give way to the hand in the direction of its motion left out (a door or
        drawer that a hand pulls or pushes along its joint is worked, not met; works: the links that may do that, the moving hands and what
        they hold).  ask: {body: sense} of what the open step asks to move - only that gives way, only in that sense; None: whatever can.
        -> (indices, link index, thing index, columns of the things that give)."""
        gives = np.zeros(sc.n, bool)
        R, t, Rr, pr = sc.pose
        for _n in range(6):
            v, l, p = sc.clear(X, sc.req(table), stop=False)
            hit = np.nonzero(v < 0.0)[0]
            if not len(hit):
                return hit, l, p, gives
            more = False
            for i in hit[np.unique(sc.of_body[p[hit]], return_index=True)[1]]:
                b = sc.of_body[p[i]]
                if b < 0 or not works[l[i]] or (ask is not None and int(b) not in ask):
                    continue
                at = sc.face(mv.fk(X[[i]]), l[i], p[i])      # which way the arm pushes the thing: square to the face it meets
                if at is None:
                    continue
                f, v = sc.lf[l[i]], []
                for j in (max(0, i - 1), min(len(X) - 1, i + 1)):
                    F = mv.fk(X[[i, j]])                     # the same spot of the link a step before and after
                    v.append(F[1][f][1] + F[0][f][1] @ (F[0][f][0].T @ (at[0] - F[1][f][0])))
                v = v[1] - v[0]
                c = float(v @ at[1])
                if abs(c) > 0.1 * float(np.linalg.norm(v)) and sc.room.gives(int(b), R, t, pr + Rr @ at[0], Rr @ at[1] * math.copysign(1.0, c), (ask or {}).get(int(b), 0)):
                    gives |= sc.of_body == b
                    table[np.ix_(works, sc.of_body == b)] = -1.0
                    more = True
            if not more:
                break
        return hit, l, p, gives

    def way(self, joints, q, Q, goals, root, held=None, palm_w=None, speed=(0.4, 90.0), dt=1 / 120, limit_s=1.2, keep=False, both=False, fixed=False, idle=None, exact=False, q_to=None, asks=None):
        """The way of a motion the session has solved.  joints: the moving joints; q: every joint now (name -> angle; the moving ones where
        the path starts); Q (k + 1, n): the joint path as it would be run; goals: [(side, point, palm rotation)] in the ROOT frame, one per
        hand that goes somewhere; root = (R, p) of the root link in the world; held {side: [prim paths]}; palm_w {side: (R, p)} world.
        keep: another hand must stay where it is (only ways of the arm alone); both: the two hands carry one thing (checked, not re-planned);
        fixed: the end is this arm pose itself (Q's last row), not any arm pose with the hand there; idle: the side of an empty hand that goes
        with the torso in this motion and may be kept out of the way by its own joints (the Way then has them among its joints); exact: it ends
        at the goal or nowhere (the start of a press's stroke): never at a clear place near it; q_to: see picture(); asks: what the open step
        asks a hand to move (asked(), 12-22): a door or drawer gives way to a moving hand only then and only in that sense.
        -> None: free, run it as it is.  Else a Way."""
        limit_s = max(limit_s, HELD_LIMIT_S) if held else limit_s
        t0 = time.perf_counter()
        joints = list(joints)
        if idle:
            joints += self.b["arms"][idle]
            Q = np.concatenate([Q, np.tile([float(q[j]) for j in self.b["arms"][idle]], (len(Q), 1))], 1)
        rides = not any(js[0] in joints for js in self.b["arms"].values())
        mv, sc = self.picture(joints, q, root, held, palm_w, q_to, np.asarray(Q, float)[np.linspace(0, len(Q) - 1, 5).astype(int)] if rides else None, [s for s, _p, _R in goals])
        lever = np.array([self.b["lever"][n] for n in joints])
        tim = {"picture_ms": round((time.perf_counter() - t0) * 1e3, 1)}
        self.last = tim
        X, _seg = self._dense(mv, Q, lever)
        Ds = sc.pairs(X[[0]])[0]
        works = np.isin(sc.lf, [] if fixed else [mv.link[self.b["palms"][s][0]][0] for s, _p, _R in goals])
        d = np.concatenate([[0.0], np.cumsum((np.abs(np.diff(X, axis=0)) * lever).sum(1))])          # link travel up to each arm pose
        ask = self.asked_bodies(sc.room, asks)
        if held and getattr(self, "goal_only", False) == "thin":          # HOST2_STAND_FRONT: only the place is asked, for every ball of the held thing by itself
            w = TH.at_goal(self, mv, sc, X[[-1]])
            if w is not None:
                return Way({"goal_inside": {"part": sc.links[w[0]], "thing": self.thing(sc, w[1]), "depth_mm": max(1, round(1e3 * w[2]))}, "way": "only the place was asked"})
        port = PA.on() and held and len(goals) == 1 and held.get(goals[0][0]) and not (fixed or exact or keep or both) and PA.at_port(self, mv, sc, X[-1], goals[0][0], held, palm_w, OPENING_M, FREE_TOL_HELD_M, HOLE_HALF_M)
        slides = self._slides(mv, sc, X, d)
        t = self._free_table(sc, Ds)
        t[slides] = np.minimum(t[slides], -FREE_TOL_HELD_M)
        cap = CO.pairs(self, mv, sc, X)                      # HOST2_CAP_STRAIGHT: a held cap coming down over its own container's mouth
        if cap is not None:
            t[cap] = -1.0
        hit, l, p, gives = self._hits(mv, sc, X, t, works, ask)
        graze = not len(hit)
        if graze:                                            # past the first and before the last centimetres nothing is passed at a hair's breadth
            mid = np.nonzero((d > LEAVE_M) & (d < d[-1] - LEAVE_M))[0]
            if len(mid):
                t = np.full(Ds.shape, PASS_M)
                t[sc.is_held] = -sc.slim
                t[slides] = -FREE_TOL_HELD_M
                if cap is not None:
                    t[cap] = -1.0
                t[sc.solid] = np.minimum(PASS_M, Ds)[sc.solid]
                t[sc.ghost] = -1.0
                t[np.ix_(works, gives)] = -1.0
                k, l, p, more = self._hits(mv, sc, X[mid], t, works, ask)
                hit, gives = mid[k], gives | more
                l, p = np.concatenate([np.zeros(mid[0], int), l]), np.concatenate([np.zeros(mid[0], int), p])          # (by index of X)
        if not len(hit) and held and TH.on():                # HOST2_THIN_HELD: the held thing's thin part by itself, looked at more finely
            thin = TH.through(self, mv, sc, Q, X, lever, Ds, slides, gives if cap is None else gives | cap.any(0))
            if thin is not None:
                (hit, l, p), graze, limit_s = thin, False, TH.look_s(limit_s)          # (=2: 6 s round something thin, seen from close by: 2.4 s were too short for 1 of 3)
        rub = None
        if not len(hit) and held and fork_on() and len(goals) == 1 and held.get(goals[0][0]) and not (fixed or exact or keep or both):
            rub = self._rubs(mv, sc, X, goals[0][0])
            if rub is not None:
                hit, l, p = np.array([rub[0]]), np.full(len(X), rub[1]), np.full(len(X), rub[2])
                tim["fork_rub"] = 1
        legs, rim, others = (None, None), None, None
        if held and tip_line_on() and len(goals) == 1 and held.get(goals[0][0]) and not (fixed or exact or keep or both):
            ends = [None if port and e else self._mouth_out(mv, sc, X[e], goals[0][0]) for e in (0, -1)]          # (HOST2_PORT_AXIS: into a port that shuts round a thick thing by PA.legs)
            if ends[0] is not None or ends[1] is not None:
                legs = tuple(None if e is None else e[0] for e in ends)
                if not len(hit):
                    rim = self._through_the_rim(mv, sc, X, goals[0][0], *ends[0], lever) if ends[0] is not None else None
                    if rim is None and ends[1] is not None:
                        rim = self._through_the_rim(mv, sc, X[::-1], goals[0][0], *ends[1], lever, tip_near())
                        rim = rim and (len(X) - 1 - rim[0], *rim[1:])
                    if rim is not None:
                        hit, l, p = np.array([rim[0]]), np.full(len(X), rim[1]), np.full(len(X), rim[2])
                tim["mouth"] = "".join(c for c, e in zip("oi", ends) if e is not None) + ("r" if rim is not None else "")
        if port and rim is None and legs[1] is None:
            others = PA.legs(self, mv, sc, X, goals[0][0])
            into = next(others, None)
            if into is not None:
                legs = (legs[0], into)
                if not len(hit):                             # nothing is met by more than the held thing's tolerance, but it comes in beside the axis
                    rim = PA.beside(self, mv, sc, X, goals[0][0], into, OVER_RIM_M)
                    if rim is not None:
                        hit, l, p = np.array([rim[0]]), np.full(len(X), rim[1]), np.full(len(X), rim[2])
                tim["port"] = "r" if rim is not None else "i"
        slim = held and tip_strict() and len(goals) == 1 and held.get(goals[0][0]) and not (fixed or exact or keep or both)
        if slim and len(hit):
            Y = self._arm_alone(mv, sc, X, goals[0][0], goals[0][1:], lever)
            if Y is not None:
                cum, length, straight = self._due(mv, Y, goals, joints, True, speed, dt)
                return Way({"way": "straight, by the arm alone", "hand_path_m": round(length, 3), "extra_m": round(length - straight, 3), "plan_ms": round((time.perf_counter() - t0) * 1e3)}, Y, cum, None, joints)
        if len(hit) and held and short_on() and rim is None and legs[0] is None and legs[1] is None and len(goals) == 1 and held.get(goals[0][0]) and not (fixed or exact or keep or both) and self._stays_in(mv, sc, X, goals[0][0], hit, l, p, Ds):
            return None
        tim["check_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        while True:
            tips, lands = None, None
            if not len(hit):
                if held and len(goals) == 1 and not (fixed or exact or keep or both):
                    tips = self._tips(mv, X, goals[0][0], held)
                    if land_on() and held.get(goals[0][0]):
                        lands = self._slides_in(mv, sc, X, goals[0][0])          # free, but it comes in along what the held thing will stand on
                if tips is None and lands is None:
                    return None
                if tips is not None:
                    hit, l, p = np.array([tips[0]]), np.zeros(1, int), np.zeros(1, int)
                else:
                    hit, l, p = np.array([lands[0]]), np.full(len(X), lands[1]), np.full(len(X), lands[2])
                if lands is not None:
                    tim["land_free_way"] = 1
            names, parts = [], []
            for i in hit if tips is None and lands is None else ():
                n, part = HS.carrier(sc, l[i], p[i]) or (self.thing(sc, p[i]), sc.links[l[i]])
                if n not in names:
                    names.append(n)
                    parts.append(part)
            info = {"in_the_way": names[:4], "part": sc.links[l[hit[0]]], "at_share": round(float(hit[0]) / max(1, len(X) - 1), 2)} if tips is None else {
                "in_the_way": [], "leans_deg": round(tips[1]), "at_share": round(float(hit[0]) / max(1, len(X) - 1), 2)}
            if part_on() and names:
                info["way_parts"] = parts[:4]
            if lands is not None:
                info.pop("part", None)                           # (nothing stands in the way: nothing is named)
            if both:
                info["way"] = "not looked for: both hands carry one thing"
                return Way(info)
            if held and len(goals) == 1 and not (fixed or exact or keep):
                w = self._by_its_line(mv, sc, joints, q, X, goals, root, held, palm_w, speed, dt, limit_s, info, names, t0, q_to, asks, legs)
                for into in itertools.islice(others or (), PA.MORE if w is None else 0):          # HOST2_PORT_AXIS: the arm does not come to the beginning of that line, bent so
                    w = self._by_its_line(mv, sc, joints, q, X, goals, root, held, palm_w, speed, dt, limit_s, info, names, t0, q_to, asks, (legs[0], into))
                    if w is not None:
                        break
                if w is not None:
                    return w
                if rim is not None:                              # HOST2_TIP_LINE: no such way: looked at as a way that touches nothing, as before (it ended here, before _tips and _slides_in)
                    hit, rim = np.zeros(0, int), None
                    continue
            break
        before = dict(info)
        got = self._search(mv, sc, joints, X, goals, Ds, held, lever, info, max(t0 + limit_s, time.perf_counter() + 0.6 * limit_s), keep, fixed, gives, idle, exact)
        if look_again() and held and tips is None and not (fixed or exact) and "goal_inside" not in info and (got[0] is None and info.get("way") == "none found" or info.get("way") == "part of it"):
            for n in range(1, look_again() + 1):             # HOST2_LOOK_AGAIN: a goal that has room, and no way there: the same search from other samples
                new = dict(before)
                g2 = self._search(mv, sc, joints, X, goals, Ds, held, lever, new, time.perf_counter() + limit_s, keep, fixed, gives, idle, exact, seed=n)
                if g2[0] is not None and new.get("way") != "part of it" and "goal_inside" not in new:
                    info.clear()
                    info.update(new)
                    got = g2
                    got[1]["again"] = n
                    break
        tim.update({k: got[1][k] for k in got[1]})
        if lands is not None and tips is None and (got[0] is None or info.get("short") or info.get("way") == "part of it" or not got[1].get("land")):
            return None                                      # no way in from over it (or only one of the old kind): as planned, as before (never a new dead end)
        if rub is not None and (got[0] is None or info.get("short") or info.get("way") == "part of it"):
            return None                                      # HOST2_FORK_LINES: no better way out of the fork in the time: as planned, as before (never a new dead end)
        if got[0] is None and info.get("way") == "none found" and (rides or not fixed) and not (exact or graze):
            i = int(np.nonzero(d <= max(0.0, d[hit[0]] - STOP_SHORT_M))[0][-1])          # no way: the straight way up to just before what stands in it, not into it
            b = sc.of_body[p[hit[0]]]
            has = b >= 0 and works.any() and bool((Ds[np.ix_(works, sc.of_body == b)] < 0.01).any())
            if (d[i] >= SHUT_IN_M or held and self._runs_into(sc, X, hit[0], Ds)) and not has:          # (held fast at the start, or what stands in the way is what the hand has - a door's grip: as before, that is a pull or a push)
                F = mv.fk(X[[i]])
                info["short"] = [(s, *(v[0] for v in mv.at(F, *self.b["palms"][s]))) for s, _p, _R in goals]
                info["way"], got = "part of it", (X[: i + 1] if i else X[[0, 0]], got[1])
        info["plan_ms"] = round((time.perf_counter() - t0) * 1e3)
        if tips is not None and (got[0] is None or info.get("short")):          # no level way all the way there: as before, and it is said (never a new dead end)
            return Way({k: info[k] for k in ("in_the_way", "leans_deg", "at_share", "plan_ms")})
        if got[0] is None:
            info.pop("short", None)
            if fixed and len(hit) and tips is None and self._runs_into(sc, X, hit[0], Ds):
                info["runs_into"] = True                     # more than a rub: see shut()
            info["note"] = " ".join(f"{k}={v}" for k, v in tim.items() if k in ("shut_in", "pushed_aside", "rounds", "nodes", "edge_checks", "solved"))
            return Way(info)
        W = got[0]
        if tip_line_on() and held and len(goals) == 1 and held.get(goals[0][0]) and tips is None and not (fixed or exact or keep or both) and not info.get("short") and info.get("way") != "part of it":
            w = self._found_by_the_mouth(mv, sc, joints, q, W, goals, root, held, palm_w, speed, dt, limit_s, dict(info), names, t0, q_to, asks)
            if w is not None:
                return w
            if slim and self._rim_met(mv, sc, W, goals[0][0], lever, True):          # =3: a way INTO a mouth through its rim is no way (out of one it goes as with 2: a tip is never shut in)
                if graze and not self._rim_met(mv, sc, X, goals[0][0], lever, True):
                    return None                              # (the plan itself only comes near something, and its tip keeps to the opening: as planned)
                info.pop("short", None)
                info.update(way="none found", plan_ms=round((time.perf_counter() - t0) * 1e3))
                return Way(info)
        if keep and still_hand():
            paths, off = self.kept(mv, W, [s for s in self.b["arms"] if all(s != g[0] for g in goals)][0])
            rq = sc.req(np.minimum(self._free_table(sc, Ds), 0.0))
            was = sc.clear(W, rq)[0] if paths else None
            for Z in paths:                                  # (as clear of everything as the way was that was found)
                if ((sc.clear(Z, rq)[0] >= 0) | (was < 0)).all():
                    W, off = Z, 0.0
                    break
            if off > KEPT_OFF_M:                             # never a new dead end: the way is gone, and it is said
                info["other_hand_off_mm"] = round(1e3 * off)
        cum, length, straight = self._due(mv, W, goals, joints, bool(held), speed, dt)
        short = info.pop("short", None)
        info.update(hand_path_m=round(length, 3), extra_m=round(length - straight, 3))
        if (info["extra_m"] > 0.01 or not short) and info.get("way") != "part of it" and tips is None:
            info["went_around"] = names[:4]
        if tips is not None:
            info.pop("leans_deg")                            # the way that is gone keeps it upright
        return Way(info, W, cum, short, joints)

    def _tips(self, mv, X, side, held):
        """12-22: a way that touches nothing but turns what the hand holds over: (the first arm pose where it leans TILT_FREE_DEG more than at the start and the
        goal, its largest lean in deg), or None.  Without a joint solution all along the straight line the arm swings to the goal in joint space; only contacts were looked
        for on that swing: a plate carried level from one level pose to the next, 0.35 m away, was turned over to 158 deg and its powder was gone."""
        if not held.get(side) or os.environ.get("HOST2_SWING_LEVEL", "1") != "1":
            return None
        up = mv.at(mv.fk(X[[0]]), *self.b["palms"][side])[1][0].T @ np.array([0.0, 0.0, 1.0])
        a = np.degrees(self._tilt(mv, X, side, up))
        over = np.nonzero(a > a[-1] + TILT_FREE_DEG + 1.0)[0]
        return (int(over[0]), float(a.max())) if len(over) else None

    def _landing(self, mv, sc, x, side, D0=None):
        """HOST2_LAND_FROM_ABOVE: what the thing in hand `side` stands on at the arm pose x -> bool (links, things) or None: pairs (held link, thing of the
        room) nearer than LAND_NEAR_M there whose distance grows by LAND_GAIN of the lift when the hand alone is put LAND_LIFT_M higher (a wall beside
        it, the rim it leans on do not: they stay as near)."""
        x = np.asarray(x, float)
        D0 = sc.pairs(x[None])[0] if D0 is None else D0
        h = self.b["palms"][side]
        f = mv.link[h[0]][0]
        row = sc.is_held & (sc.lf == f)
        near = row[:, None] & (D0 < LAND_NEAR_M) & ~sc.own[None]
        if not near.any():
            return None
        F = mv.fk(x[None])
        p, R = mv.at(F, *h)
        cost = np.array([self.b.get("cost", {}).get(j, 1.0) for j in mv.joints])
        y, ok = mv.solve(x[None], [h], [(p + np.array([0.0, 0.0, LAND_LIFT_M]), R)], cost, iters=30, null=0.02)
        if not ok[0]:
            return None
        land = near & (sc.pairs(y)[0] - D0 > LAND_GAIN * LAND_LIFT_M)
        return land if land.any() else None

    def _slides_in(self, mv, sc, X, side):
        """HOST2_LAND_FROM_ABOVE: a way as planned (dense X) that brings the thing in the hand in along what it will stand on: (index of the first such arm
        pose, link index, thing index), or None.  Looked at: the last LAND_LOOK_M of the hand's way up to LAND_RUN_M before its end."""
        land = self._landing(mv, sc, X[-1], side)
        if land is None:
            return None
        p = mv.at(mv.fk(X), *self.b["palms"][side])[0]
        far = np.linalg.norm(p - p[-1], axis=1)
        k = np.nonzero((far >= LAND_RUN_M) & (far <= LAND_LOOK_M))[0]
        if not len(k):
            return None
        D = np.where(land[None], sc.pairs(X[k]), 1.0)
        low = np.nonzero(D.reshape(len(k), -1).min(1) < LAND_M)[0]
        if not len(low):
            return None
        a, b = np.unravel_index(int(D[low[0]].argmin()), D[low[0]].shape)
        return int(k[low[0]]), int(a), int(b)

    def _runs_into(self, sc, X, k, Ds):
        """A way that meets something at pose k at once: does its rest go deep into anything (then a full hand stays where it is: what it carries would be turned
        in the grip or torn out), or does it only rub along (a tube that leans in its hole, a bottle beside the next one: as before, on until the contact)?"""
        D = np.array(sc.pairs(X[np.unique(np.linspace(k, len(X) - 1, 24).astype(int))]), float)
        D[:, sc.ghost] = 1.0
        return float((D - np.minimum(Ds, 0.0)[None]).min()) < -RUN_INTO_M

    def _due(self, mv, W, goals, joints, held, speed, dt):
        """Physics steps at which each point of the path is due (hand speed, hand turning speed, joint rates), the hand's path length, the straight distance."""
        F = mv.fk(W)
        per, length, line = np.abs(np.diff(W, axis=0)) / (self._times(joints, held) * dt), 0.0, 0.0
        need = per.max(1)
        for side, _p, _R in goals:
            p, R = mv.at(F, *self.b["palms"][side])
            d = np.linalg.norm(np.diff(p, axis=0), axis=1)
            a = np.degrees(np.linalg.norm(rotvec_b(R[1:] @ np.swapaxes(R[:-1], 1, 2)), axis=1))
            need = np.maximum(need, np.maximum(d / (speed[0] * dt), a / (speed[1] * dt)))
            length, line = max(length, float(d.sum())), max(line, float(np.linalg.norm(p[-1] - p[0])))
        turn = np.zeros(len(W))                              # a bend of the path is taken as slowly as the joints can change their speed
        turn[1:-1] = np.sqrt(np.abs(W[2:] - 2 * W[1:-1] + W[:-2]).max(1) / BEND_RADS2) / dt
        need = np.maximum(need, np.maximum(turn[:-1], turn[1:]))
        return np.concatenate([[0.0], np.cumsum(np.maximum(need, 1e-3))]), length, line

    # ---- the search
    def _fork(self, mv, sc, x, hand):
        """HOST2_FORK_LINES: at arm pose x what the hand holds stands in a fork -> {"u": the level unit direction (ROOT frame) with the most air sideways on the first 3 cm, "room": that air (m), "air": a
        function (level offsets (n, 2)) -> the air there, "rq": the table it is measured with}, else None."""
        D0 = np.array(sc.pairs(x[None])[0], float)
        held = np.nonzero(sc.is_held & np.array([o == hand[0] for o in sc.on]))[0]
        things = ~(sc.own | sc.rides | sc.ghost.any(0))
        if not len(held) or not things.any() or not (D0[np.ix_(held, things)] < FORK_NEAR_M).any():
            return None
        t = np.full(D0.shape, -1.0)
        t[np.ix_(held, things)] = 0.0
        rq, F, f = sc.req(t), mv.fk(x[None]), mv.link[hand[0]][0]
        R, p = F[0][f][0], F[1][f][0]
        air = lambda o: sc.clear_at(f, R, p + np.concatenate([o, np.full((len(o), 1), FORK_LIFT_M)], 1), rq, far=0.03)  # noqa: E731
        a = 2.0 * np.pi * np.arange(FORK_DIRS) / FORK_DIRS
        U = np.stack([np.cos(a), np.sin(a)], 1)
        v, v0 = np.stack([air(k * U) for k in FORK_LOOK_M], 1), float(air(np.zeros((1, 2)))[0])
        room = v.min(1)
        if np.mean(v.min(1) < v0 - FORK_SHUT_M) < 0.5 or v[:, -1].max() < v0 + 0.001:
            return None
        k, lo, hi = int(room.argmax()), 0, 0                 # the middle of the best directions side by side
        while hi < FORK_DIRS // 4 and room[(k + hi + 1) % FORK_DIRS] > room[k] - 0.0004:
            hi += 1
        while lo < FORK_DIRS // 4 and room[(k - lo - 1) % FORK_DIRS] > room[k] - 0.0004:
            lo += 1
        b = 2.0 * np.pi * (k + 0.5 * (hi - lo)) / FORK_DIRS
        u = np.array([np.cos(b), np.sin(b), 0.0])
        return {"u": u, "room": float(air(np.outer(FORK_LOOK_M, u[:2])).min()), "air": air, "rq": rq}

    def _rubs(self, mv, sc, X, side):
        """HOST2_FORK_LINES: (index, link, thing) of the arm poses X at which a way as planned rubs along the side of the fork that the held thing comes out of or goes into, else None."""
        h = self.b["palms"][side]
        p, _R = mv.at(mv.fk(X), h[0], (0.0, 0.0, 0.0))
        for e in (0, len(X) - 1):
            o = (p - p[e])[:, :2]
            d = np.linalg.norm(o, axis=1)
            near = np.linalg.norm(p - p[e], axis=1) <= FORK_LOOK_M[-1] + 0.005
            k = np.nonzero(near & (d > 0.004) & (d <= FORK_LOOK_M[-1]))[0]
            fk = self._fork(mv, sc, X[e], h) if len(k) and d[near].max() > FORK_ASIDE_M else None
            if fk is None:
                continue
            i = int(fk["air"](o[k]).argmin())
            if float(fk["air"](o[k[[i]]])[0]) < fk["room"] - FORK_ROOM_M:
                _v, l, q = sc.clear(X[k[[i]]], fk["rq"], stop=False, far=0.03)
                return int(k[i]), int(l[0]), int(q[0])
        return None

    def _lines(self, mv, sc, ends, hands, cost, rate, rng, n_free=16, press=None, fine=False, out=None):
        """Ways out of the arm poses `ends` (S, n; the first is the start): straight hand lines in 26 directions, the hands' turn kept, and
        n_free straight lines in joint space (press: at the start, first of all the direction that takes the pressed parts off what they
        press on).  fine (HOST2_FINE_LINES): solved to FINE_POS_M, and for one hand that holds something also level lines that rise a little first.
        -> lines (L, steps + 1, n), how many steps of each are solved (L), the end each belongs to (L)."""
        D, rise = DIRS, np.zeros(len(DIRS))
        if fine and len(hands) == 1 and sc.is_held.any():
            flat = DIRS[DIRS[:, 2] == 0.0]
            D, rise = np.concatenate([DIRS] + [flat] * len(FINE_RISE_M)), np.concatenate([rise, np.repeat(FINE_RISE_M, len(flat))])
        if out is not None:                                  # HOST2_FORK_LINES: along this one direction only
            D, rise = np.repeat(out[None], len(FORK_RISE_M), 0), np.array(FORK_RISE_M)
        S, m, nD = len(ends), int(round(ESCAPE_M / ESCAPE_STEP_M)), len(D)
        B = S * nD
        F = mv.fk(ends)
        at = [mv.at(F, *h) for h in hands]
        X = np.empty((B, m + 1, mv.n))
        X[:, 0] = np.repeat(ends, nD, 0)
        good, live = np.zeros(B, int), np.ones(B, bool)
        d, rise = np.tile(D, (S, 1)), np.tile(rise, S)
        how = dict(iters=FINE_ITERS, null=0.02, pos_tol=FINE_POS_M, rot_tol=FINE_ROT) if fine else dict(iters=8, null=0.02, pos_tol=0.006, rot_tol=0.08)      # (points of a way: near the line is enough)
        step = 2                                             # solved every second step, the ones between by the middle
        for k in range(step, m + 1, step):
            i = np.nonzero(live)[0]
            x = X[:, k - step].copy()
            if len(i):
                g = [(np.repeat(p, nD, 0)[i] + d[i] * (k * ESCAPE_STEP_M), np.repeat(R, nD, 0)[i]) for p, R in at]
                if fine:
                    up = np.outer(rise[i] * min(1.0, k * ESCAPE_STEP_M / FINE_RUN_M), (0.0, 0.0, 1.0))
                    g = [(p + up, R) for p, R in g]
                y, ok = mv.solve(x[i], hands, g, cost, **how)
                x[i[ok]] = y[ok]
                live[i[~ok]] = False
                good[i[ok]] = k
            X[:, k] = x
            X[:, k - 1] = 0.5 * (X[:, k - step] + x)
        if not n_free:
            return X, good, np.repeat(np.arange(S), nD)
        u = rng.normal(size=(S, n_free, mv.n))
        if press is not None:
            q = np.linalg.norm(press)
            if q > 1e-9:
                u[0, : n_free // 2] = press / q * 2.5 + 0.35 * u[0, : n_free // 2]
                u[0, 0] = press
        u = u * rate
        u = u / np.maximum((np.abs(u) / rate).max(2, keepdims=True), 1e-9) * 0.5            # the fastest joint half a second
        Y = ends[:, None, None] + u[:, :, None] * (np.arange(m + 1) / m)[None, None, :, None]
        Y = np.clip(Y.reshape(-1, m + 1, mv.n), mv.lo, mv.hi)
        return np.concatenate([X, Y]), np.concatenate([good, np.full(len(Y), m)]), np.concatenate([np.repeat(np.arange(S), nD), np.repeat(np.arange(S), n_free)])

    def _tilt(self, mv, X, side, up):
        """Lean (rad) of what a hand holds: the angle between the hand's own `up` and the vertical."""
        _p, R = mv.at(mv.fk(X), *self.b["palms"][side])
        return np.arccos(np.clip((R @ up)[:, 2], -1.0, 1.0))

    def _search(self, mv, sc, joints, Xt, goals, Ds, held, lever, info, deadline, keep, fixed=False, gives=None, idle=None, exact=False, seed=0):
        """-> (joint path (k, n) or None, timings)."""
        rng, x0, rate = np.random.default_rng(seed), Xt[0].copy(), self._times(joints, bool(held))
        hands = [self.b["palms"][s] for s, _p, _R in goals]
        arm = np.array([any(j in self.b["arms"][s] for s, _p, _R in goals) for j in joints])
        base = np.array([self.b.get("cost", {}).get(j, 1.0) for j in joints])
        rigid = np.isin(sc.lf, [mv.link[h[0]][0] for h in hands])        # what moves exactly as the hand does: palm, fingers as they are, what it holds
        no = np.zeros((len(sc.links), sc.n), bool)           # pairs that do not count: this body's own parts, what gives way to a hand
        no |= sc.ghost
        if gives is not None:
            no[np.ix_(rigid, gives)] = True
        J = SimpleNamespace(mv=mv, sc=sc, joints=joints, at={j: k for k, j in enumerate(joints)}, x0=x0, xg=Xt[-1], Xt=Xt, goals=goals, hands=hands, Ds=Ds, held=held, lever=lever,
                            rate=rate, arm=arm, cost=np.where(arm, base, 1e7), all_cost=np.where(arm, base, 1e7) if keep else base, rigid=rigid, no=no, keep=keep, fixed=fixed, side=None, stay=fixed or exact, rng=rng, info=info, tim={}, deadline=deadline)
        F = mv.fk(np.stack([x0, Xt[-1]]))
        J.F, J.G0 = F, [(p[0], R[0]) for p, R in (mv.at(F, *h) for h in hands)]
        G = [(p[1], R[1]) for p, R in (mv.at(F, *h) for h in hands)]
        if idle:                                             # the empty hand that goes with the torso
            ia = np.array([j in self.b["arms"][idle] for j in joints])
            J.side = (self.b["palms"][idle], ia, np.where(ia, 1.0, 1e7))

        def room_only(D):
            w = np.array(D, float, copy=True)
            w[..., no] = 1.0
            h_ = w[..., sc.is_held, :]
            w[..., sc.is_held, :] = np.where((sc.half <= FREE_TOL_HELD_M) & (h_ < -sc.gate - 0.0015), h_ - GOAL_DEEP_M, h_ + sc.gate - FREE_TOL_M)      # (a thin thing whose middle line is in the wall is inside it: a 3 mm plate never counted)
            was = (Ds < 0) & (w >= Ds - 0.001)               # pressed at the start, not deeper now
            return np.where(was, np.maximum(w, 0.0), w)

        J.room_only, J.G = room_only, G
        # ---- is the goal itself inside something?
        w0 = room_only(sc.pairs(Xt[[-1]])[0])
        J.w0, tries = w0, [(G, 0.0)]
        only = np.where(rigid[:, None], w0, 1.0)
        if float(only.min()) < -GOAL_DEEP_M:                 # by the hand: however the arm stands
            hard = only.copy()
            hard[:, sc.loose] = 1.0
            inside = float(hard.min()) < -GOAL_DEEP_M and not J.stay          # something that does not give: to the nearest hand poses that are clear of it
            if inside:
                only, tries = hard, self._back(J, F)
            a, b = np.unravel_index(int(only.argmin()), only.shape)
            deep = max(-float(w0[a, b]), tries[0][1] if inside and tries else 0.0)          # (how far the hand must go to be clear of it)
            info["goal_inside"] = {"part": sc.links[a], "thing": self.thing(sc, b), "depth_mm": round(deep * 1e3)}
            if os.environ.get("HOST2_ONE_WORD", "0") == "1":           # the overlap itself, and the way back as a number of its own.  deep is the greater of the two: 5 mm inside a wall was told as 15 mm
                info["goal_inside"].update({"depth_mm": max(1, round(-float(w0[a, b]) * 1e3))}, **({"back_mm": round(tries[0][1] * 1e3)} if inside and tries else {}))
            if not inside:
                met = {sc.of_body[k] if sc.of_body[k] >= 0 else -2 - k for k in np.nonzero((np.where(rigid[:, None], w0, 1.0) < 0).any(0))[0]}
                col = np.array([(sc.of_body[k] if sc.of_body[k] >= 0 else -2 - k) in met for k in range(sc.n)])
                t = self._free_table(sc, Ds)
                t[np.ix_(rigid, col)] = -1.0
                t[no] = -1.0
                if (sc.clear(Xt, sc.req(t))[0] >= 0).all():  # nothing else is met on the way: as it is, straight until the contact
                    info["way"] = "straight"
                    return None, J.tim
        # ---- arm poses that have the hand there and are clear of the room themselves
        blocked, t0, first = True, time.perf_counter(), None
        for G_, _d in tries:
            C, Dc, w, clear = self._poses(J, G_)
            if first is None:
                first = (C, Dc, w)
            if clear:
                blocked = False
                break
        J.tim["goals_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        if blocked:                                          # an arm part is inside something, however the arm stands
            if first is None:                                # (so deep that no place near it is clear)
                C = Xt[[-1]]
                Dc = sc.pairs(C)
                w = np.full((1,) + w0.shape, -1.0)
            else:
                C, Dc, w = first
                a, b = np.unravel_index(int(w[0].argmin()), w[0].shape)
                info.setdefault("goal_inside", {"part": sc.links[a], "thing": self.thing(sc, b), "depth_mm": round(-float(w[0, a, b]) * 1e3)})
            if J.stay or not (w[0][:, ~sc.loose] < -GOAL_DEEP_M).any():         # only things that stand loose: they are pushed
                w0 = w0.copy()
                w0[rigid] = 1.0
                t = np.minimum(self._free_table(sc, Ds), np.where(w0 < 0, -1.0, 1.0))
                t[no] = -1.0
                if (sc.clear(Xt, sc.req(t))[0] >= 0).all():
                    info["way"] = "straight"
                    return None, J.tim
                blocked = False
            C, Dc = C[:1], Dc[:1]
        elif tries[0][1] > 0.0:
            info["short"] = [(s, p, R) for (s, _p, _R), (p, R) in zip(goals, G_)]
        if getattr(self, "goal_only", False):                # (bodies.stands_so): only whether the goal has room was asked; no way there is looked for
            return None, J.tim
        got = self._reach(J, C, Dc, blocked)
        if got is None:
            info.setdefault("way", "none found")
        return got, J.tim

    def _poses(self, J, G):
        """_poses_of(); with HOST2_WIDE_POSES, where none of them is clear at the goal itself (not at a stand-in for a goal the hand does not fit in), the same over the trunk's whole range:
        those are taken only when they are clear and the robot stands with them."""
        got = self._poses_of(J, G)
        if got[3] or not wide_on() or G is not J.G or J.fixed or J.keep or not self.b.get("torso_wide") or not (~J.arm).any():
            return got
        J.tim["wide"] = True
        far = self._poses_of(J, G, True)
        return far if far[3] else got

    def _wide(self, J) -> list:
        """The trunk's settings over its whole range, the rest of the joints as at the start (body["torso_wide"]: (joints that go together, their values) ..)."""
        out = []
        for v in itertools.product(*(vals for _js, vals in self.b["torso_wide"])):
            x = J.x0.copy()
            for (js, _v), a in zip(self.b["torso_wide"], v):
                for j in js:
                    if j in J.at:
                        x[J.at[j]] = a
            out.append(np.clip(x, J.mv.lo, J.mv.hi))
        return out

    def _poses_of(self, J, G, wide=False):
        """Arm poses with the hands at G: the solved one, other places of the elbow, other torso settings, the empty hand with the torso or kept
        where it is.  -> (poses, their distances, their distances to the room with the hand left out, True when they are clear), best first."""
        mv, sc, x0, xg, rng, arm, tor = J.mv, J.sc, J.x0, J.xg, J.rng, J.arm, ~J.arm
        cand = [xg] if G is J.G else []
        if not J.fixed:
            Ts = [x0] if J.keep or not tor.any() else [x0, xg]
            if wide:
                Ts = self._wide(J)
            elif not J.keep and tor.any():
                for i in range(40):
                    y = x0 + (xg - x0) * rng.random() + rng.normal(size=len(x0)) * self._spread(J.joints) * (1.0 if i < 12 else 3.0)
                    Ts.append(np.clip(y, mv.lo, mv.hi))
            S = []
            for n_t, T in enumerate(Ts):
                for sd in (list(self.b.get("seeds", ())) if wide else list(self.b.get("seeds", ())) + [None] * 14 if n_t < 2 else [None] * 4):
                    x = xg.copy() if sd is None and rng.random() < 0.6 else x0.copy()
                    if sd is None:
                        x[arm] += rng.normal(size=int(arm.sum())) * 0.6
                    else:
                        for j, v in sd.items():
                            if j in J.at:
                                x[J.at[j]] = v
                    x[tor] = T[tor]
                    S.append(x)
            S = np.array(S)
            if G is not J.G:
                S = np.concatenate([xg[None], S])
            Z, ok = mv.solve(S, J.hands, [(np.repeat(p[None], len(S), 0), np.repeat(R[None], len(S), 0)) for p, R in G], J.cost, iters=30, null=0.05)
            for z in Z[ok]:
                if all(np.abs(z - c).max() > 0.15 for c in cand):
                    cand.append(z)
            if wide and getattr(self, "stands", None) is not None:       # the robot must not tip with it
                cand = [c for c in cand if self.stands(J.joints, c)]
            if J.keep and tor.any():
                cand = [c for c in cand if np.abs(c[tor] - x0[tor]).max() < 1e-3] or cand[:1]
        if not cand:
            return xg[None], sc.pairs(xg[None]), np.full((1,) + J.w0.shape, -1.0), False
        if J.side is not None:                               # the empty hand: with the torso, or kept where it is, or somewhere near
            h, ia, ic = J.side
            c = np.array(cand)
            p, R = mv.at(mv.fk(x0[None]), *h)
            Y, ok = mv.solve(c, [h], [(np.repeat(p, len(c), 0), np.repeat(R, len(c), 0))], ic, iters=25, null=0.02)
            Z = np.repeat(c, 3, 0)
            Z[:, ia] += rng.normal(size=(len(Z), int(ia.sum()))) * 0.35
            cand = cand + list(Y[ok]) + list(np.clip(Z, mv.lo, mv.hi))
        C = np.array(cand)
        far = (np.abs(C - x0) / J.rate).max(1)
        if len(C) > 24:                                      # the free ones first, then by the time to them
            t = np.full(J.w0.shape, -FREE_TOL_M)
            t[J.rigid] = -1.0
            t[J.no] = -1.0
            v = sc.clear(C, sc.req(t), stop=False)[0]
            k = np.argsort(far + 1000.0 * np.maximum(0.0, -v))[:24]
            C, far = C[k], far[k]
        Dc = sc.pairs(C)
        w = J.room_only(Dc)
        w[:, J.rigid[:, None] & ~sc.rides[None]] = 1.0       # (how near the hand is to the other arm depends on where that arm is)
        deep = w.reshape(len(C), -1).min(1)                  # the deepest overlap of the arm with something of the room at each goal pose
        ok = deep > -FREE_TOL_M
        if not ok.any():
            ok = deep > -GOAL_DEEP_M
        if not ok.any():
            i = np.array([int(np.argmax(deep - 0.002 * far))])
            return C[i], Dc[i], w[i], False
        use = np.nonzero(ok)[0]
        use = use[np.argsort(far[use] - 40.0 * np.minimum(deep[use], 0.012))][:6]
        return C[use], Dc[use], w[use], True

    def _back(self, J, F):
        """Hand poses near the goal's (F: the fk of start and goal) that are clear of the fixed things the hand would be inside there: the hand
        as it is, moved without its arm in 26 directions, its turn kept -> [(hand poses, distance)], nearest first, each in another direction.
        Loose things the hand meets at the goal stay met."""
        sc, mv = J.sc, J.mv
        t = np.full(J.w0.shape, BACK_CLEAR_M)
        t[sc.is_held] = -0.002
        t = np.minimum(t, J.Ds - 0.0005)
        t[J.no] = -1.0
        t[:, sc.loose & ((J.w0 < 0) & J.rigid[:, None]).any(0)] = -1.0
        rq = sc.req(t)
        s = np.arange(1, int(ESCAPE_M / BACK_STEP_M) + 1) * BACK_STEP_M
        off = (DIRS[:, None] * s[None, :, None]).reshape(-1, 3)
        ok = np.ones(len(off), bool)
        for f in {mv.link[h[0]][0] for h in J.hands}:
            ok &= sc.clear_at(f, F[0][f][1], F[1][f][1] + off, rq) >= 0
        ok = ok.reshape(len(DIRS), -1)
        d = np.where(ok.any(1), s[ok.argmax(1)], np.inf)
        u = J.G0[0][0] - J.G[0][0]
        u = u / max(1e-6, float(np.linalg.norm(u)))
        out, stay = [], None
        if nearer_on() and len(J.G) == 1:
            stay = self._nearer(J, F, rq)
        for i in np.argsort(d - 0.004 * (DIRS @ u)):         # towards where the hand comes from first when two are about as near
            if not np.isfinite(d[i]) or len(out) == 4:
                break
            if stay is not None and d[i] >= stay[2]:         # further from the goal than the hand stands now
                break
            if all(float(DIRS[i] @ v) < 0.6 for _g, _d, v in out):
                out.append(([(p + DIRS[i] * d[i], R) for p, R in J.G], float(d[i]), DIRS[i]))
        out = [(g, x) for g, x, _v in out]
        return out if stay is None else sorted(out + [stay[:2]], key=lambda q: q[1])

    def _nearer(self, J, F, rq):
        """HOST2_BACK_NEARER: on the line from the goal to where the hand is now, in steps of 1 mm, turned as asked: the first place clear by the same measure (what the hand is near to now it
        may be as near to); none, and the hand is turned so already (STAY_DEG): where it is now.  -> ([hand pose], its distance from the goal, how far the hand is from the goal now) or
        None: the hand is not near the goal, or nothing on that line."""
        (p1, R1), (p0, R0) = J.G[0], J.G0[0]
        far = float(np.linalg.norm(p0 - p1))
        if not 1e-3 < far <= STAY_M:
            return None
        s = np.append(np.arange(1, int(far / 1e-3) + 1) * 1e-3, far)
        f = J.mv.link[J.hands[0][0]][0]
        ok = J.sc.clear_at(f, F[0][f][1], F[1][f][1] + (p0 - p1)[None] * (s / far)[:, None], rq) >= 0
        if ok.any():
            x = float(s[ok.argmax()])
            return [(p1 + (p0 - p1) * x / far, R1)], x, far
        if np.degrees(np.linalg.norm(rotvec_b((R1 @ R0.T)[None])[0])) <= STAY_DEG:
            return [(p0, R0)], far, far
        return None

    def _reach(self, J, C, Dc, blocked):
        """A way from the start to one of the arm poses C (blocked: none of them can be had, only the nearest place) -> joint path or None."""
        mv, sc, Ds, x0, no, rate = J.mv, J.sc, J.Ds, J.x0, J.no, J.rate
        Dg = Dc.min(0)
        tilt = []
        for s in J.held or ():
            if not J.held[s] or s not in [g[0] for g in J.goals]:
                continue
            _p, R = mv.at(J.F, *self.b["palms"][s])
            up = R[0].T @ np.array([0.0, 0.0, 1.0])
            tilt.append((s, up, float(self._tilt(mv, C, s, up).max()) + math.radians(TILT_FREE_DEG)))

        def upright(X):
            ok = np.ones(len(X), bool)
            for s, up, most in tilt:
                ok &= self._tilt(mv, X, s, up) <= most
            return ok

        J.upright = upright
        press, near = None, (Ds < TOUCH_M) & ~no
        if near.any():                                       # which way takes the pressed parts off: the slope of their distances over the joints
            h = 0.02 * np.ones(len(x0))
            P = np.concatenate([x0 + np.diag(h), x0 - np.diag(h)])
            D = np.minimum(sc.pairs(P), 0.02)[:, near].clip(-0.03).sum(1)
            press = (D[: len(x0)] - D[len(x0):]) / rate
        box = {"ends": np.concatenate([x0[None], C]), "press": press, "line": {}, "nodes": None, "blocked": blocked, "best": None}
        if not J.fixed:                                      # it may end elsewhere when there is no way to the goal itself; points of the way as solved
            box["near"] = J.Xt[np.linspace(0, len(J.Xt) - 1, 14).astype(int)[1:-1]]
        near = np.minimum(Ds, Dg)
        body = lambda c: np.isin(np.where(sc.of_body >= 0, sc.of_body, -2 - np.arange(sc.n)), np.where(sc.of_body >= 0, sc.of_body, -2 - np.arange(sc.n))[c])  # noqa: E731
        met = sc.loose & body(sc.loose & (Dg[J.rigid] < TOUCH_M).any(0))         # what the hand touches at the goal: it may be pushed a little on the way in
        land = None
        if land_on() and tilt and not (blocked or J.stay or J.fixed):
            for s, _up, _most in tilt:
                la = self._landing(mv, sc, C[0], s, Dc[0])
                if la is not None:
                    land = la if land is None else land | la
            if land is not None:
                land &= ~no
                J.tim["land"] = int(land.any(0).sum())
        got, met0, t_land = None, met, time.perf_counter()
        for land_ in ((land, None) if land is not None and land.any() else (None,)):
            part = 0.6 if land_ is not None else 1.0         # (with the rule: not all of the time, the rest is for the search as before)
            met = met0
            tries = ((MARGINS_M[0], 0.45, ""), (MARGINS_M[1], 1.0, ""), (MARGINS_M[1], 1.0, "push"))
            if fine_on():                                    # HOST2_FINE_LINES: before anything is pushed or given up the lines once more, finely, in a time of their own
                tries = tries[:2] + ((MARGINS_M[1], 1.0, "fine"),) + tries[2:]
            for i, (m, share, kind) in enumerate(tries):
                if kind == "push":                                # shut in by things that stand loose (a hand between two bottles): they may be pushed aside a little
                    if not J.tim.get("shut_in") or not sc.loose.any() or (blocked and J.tim["shut_in"] == "goal"):
                        break
                    J.tim["pushed_aside"] = J.tim.pop("shut_in")
                    met = sc.loose
                    into = body(sc.loose & (Dg[J.rigid] < -PUSH_ASIDE_M).any(0)) & sc.loose         # the goal is deep in a loose thing (the palm against a bottle): in by the line that pushes it least
                    if J.tim["pushed_aside"] == "goal" and into.any():
                        into = sc.loose & body(sc.loose & (Dg[J.rigid] < 0.03).any(0))              # (its cap is a thing of its own, and so is its neighbour)
                        box["into"] = np.full(near.shape, -1.0)
                        box["into"][np.ix_(J.rigid, into)] = 0.0
                T = self._table(sc, Ds, Dg if not blocked else Ds, m)
                free = no & ~sc.own[None, :]
                T[free] = np.minimum(T, near)[free] - 1.0
                Tb = np.minimum(T, near - 0.001)                 # on the lines at the start and the goal: as near as the start / the goal itself
                into_ = near - PUSH_ASIDE_M
                a, n_ = np.minimum(HELD_ASIDE_M, sc.half), near[sc.is_held]
                into_[sc.is_held] = np.maximum(n_ - a, np.minimum(n_ - 0.001, -a))          # (never deeper than that because it leans into a wire at the goal)
                Tb[:, met] = np.minimum(Tb, into_)[:, met]
                if "into" in box:
                    Tb[box["into"] == 0.0] = -1.0
                box.pop("wide", None)
                box["far"] = fine_on() and not kind
                if fine_on() and kind:                       # nearer to things, but a line that keeps the distance above is taken first
                    if kind == "fine":
                        box.update(line={}, fine=True)
                    w = Tb.copy()
                    if land_ is not None:
                        w[land] = LAND_M
                    box["wide"], Tb = (sc.req(Tb), sc.req(w)), np.minimum(Tb, FINE_LINE_M)
                box.pop("land", None)
                if land_ is not None:              # nodes and edges stay LAND_M over what it will stand on; so do the lines into the goal from LAND_RUN_M on
                    T[land] = np.maximum(T[land], LAND_M)
                    Tl = Tb.copy()
                    Tl[land] = FINE_LAND_M if box.get("fine") else LAND_M
                    box["land"] = sc.req(Tl)
                t_fine = time.perf_counter()
                till = t_fine + (FINE_S if kind == "fine" else share * part * max(0.15 * i, J.deadline - t_fine))
                got = self._roadmap(J, box, sc.req(T), sc.req(Tb), till, m, 0 if i == 0 or box["far"] else 2 if kind == "push" or blocked or not sc.loose.any() else 1)
                if kind == "fine":
                    J.deadline += time.perf_counter() - t_fine
                if got is not None or box["best"] is not None:
                    break
            if got is not None or land_ is None:
                break
            if box.pop("fine", None):                        # (and the pass without the rule begins as before)
                box["line"] = {}
            box["best"] = None                               # no way in from over it in the time: as before, without the rule (never a new dead end)
            J.tim["land"] = 0
            J.deadline += time.perf_counter() - t_land       # (the time the rule took is given back: the search as before has what it had before)
            for k_ in ("shut_in", "pushed_aside"):
                J.tim.pop(k_, None)
            box.pop("into", None)
        if got is not None:
            J.tim["margin_mm"] = m * 1e3
        elif box["best"] is not None:                        # no way to the goal: to the place nearest to it that can be reached
            got = box["best"]
            F = mv.fk(got[[-1]])
            end = [(p[0], R[0]) for p, R in (mv.at(F, *h) for h in J.hands)]
            if any(np.linalg.norm(p - q) > 0.003 or np.linalg.norm(rotvec_b((R @ Q.T)[None])[0]) > 0.03 for (p, R), (q, Q) in zip(end, J.G)):           # (else: the goal, with another arm pose)
                J.info["short"] = [(s_, p, R) for (s_, _p, _R), (p, R) in zip(J.goals, end)]
                J.info["way"] = "part of it"
        return got

    def _spread(self, joints):
        """How far the torso joints are varied when other goal poses are looked for (rad, m)."""
        s = self.b.get("torso_spread", {})
        return np.array([s.get(j, 0.0) for j in joints])

    def _roadmap(self, J, box, req, rel, deadline, margin, last):
        """A lazy roadmap from box["ends"][0] to any of the others: see the head of this file.  -> joint path or None; the nodes stay in box for
        the next margin.  last: 1 = when no way is found in the time, the way to the reachable node nearest to the goal is left in box["best"];
        2 = also when no line leads into the goal."""
        mv, sc, upright, rate, lever, hands, arm, rng, tim, idle = J.mv, J.sc, J.upright, J.rate, J.lever, J.hands, J.arm, J.rng, J.tim, J.side
        ends = box["ends"]
        x0, C, n_end = ends[0], ends[1:], len(ends)
        direct = (sc.clear(ends, req)[0] >= 0) & upright(ends)
        N, kind = [x for x in ends], [None] * n_end          # nodes; kind = (end, line, step) of a node on a line out of an end
        ei, ej, ec, es = [], [], [], []                      # edges: from, to, seconds, state (1 = checked and free, 0 = not looked at, -1 = blocked)
        need = np.nonzero(~direct)[0]                        # ends that are too near to something for the margin: ways out of them
        if box.get("fine"):                                  # HOST2_FINE_LINES: also out of a goal that stands clear itself: it may stand in a chamber, and none of the nodes has the line through its door
            need = np.nonzero(~direct | (np.arange(n_end) > 0))[0]
        if box["blocked"]:
            need = need[need == 0]
        new = [e for e in need if e not in box["line"]]
        if new:
            t1 = time.perf_counter()
            X, good, lend = self._lines(mv, sc, ends[new], hands, J.all_cost, rate, rng, press=box["press"] if new[0] == 0 else None, **({"fine": True} if box.get("fine") else {}))
            for i, e in enumerate(new):
                box["line"][e] = (X[lend == i], good[lend == i])
                fk = self._fork(mv, sc, ends[e], hands[0]) if fork_on() and J.held and len(hands) == 1 else None
                box.setdefault("fork", {})[e] = fk
                if fk is not None:
                    Z, g_, _o = self._lines(mv, sc, ends[[e]], hands, J.all_cost, rate, rng, n_free=0, fine=True, out=fk["u"])
                    box["line"][e] = (np.concatenate([Z, box["line"][e][0]]), np.concatenate([g_, box["line"][e][1]]))
                    tim["fork"] = tim.get("fork", 0) + 1
            tim["lines_ms"] = round((time.perf_counter() - t1) * 1e3, 1)
        lines = np.zeros((0, 1, mv.n))
        if len(need):
            lines, good = np.concatenate([box["line"][e][0] for e in need]), np.concatenate([box["line"][e][1] for e in need])
            lend = np.concatenate([np.full(len(box["line"][e][0]), e) for e in need])
            L, m1 = lines.shape[:2]
            # how far each line can be gone: its first steps for all of them, the rest only where those are free
            v_rel, v_ord = np.zeros((L, m1), bool), np.zeros((L, m1), bool)
            v_rel[:, 0] = True
            li = np.nonzero(good >= 1)[0]
            for ks in ((1, 3), (2, 5, 8), (4, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16)):
                ks = [k for k in ks if k < m1]
                if not len(li) or not ks:
                    break
                v = (sc.clear(lines[li][:, ks].reshape(-1, mv.n), rel)[0] >= 0).reshape(len(li), len(ks))
                if box.get("land") is not None:              # HOST2_LAND_FROM_ABOVE: a line into the goal leaves what the held thing stands on
                    gl, kl = np.nonzero(lend[li] > 0)[0], [j for j, k in enumerate(ks) if k * ESCAPE_STEP_M >= LAND_RUN_M - 1e-9]
                    if len(gl) and kl:
                        v[np.ix_(gl, kl)] &= (sc.clear(lines[li[gl]][:, [ks[j] for j in kl]].reshape(-1, mv.n), box["land"])[0] >= 0).reshape(len(gl), len(kl))
                v_rel[np.ix_(li, ks)] = v
                li = li[v[:, 0]]
            seg = (np.abs(np.diff(lines, axis=1)) / rate).max(2)
            run = np.cumprod(v_rel[:, 1:] & (np.arange(1, m1)[None] <= good[:, None]), axis=1).sum(1)      # steps that can be gone along each line
            li, ks = np.nonzero((np.arange(m1)[None] <= run[:, None]) & np.isin(np.arange(m1), (2, 4, 6, 9, 12, 16))[None])
            if len(li):
                X = lines[li, ks]
                v_ord[li, ks] = (sc.clear(X, req)[0] >= 0) & upright(X)
            push = np.zeros((L, m1))                         # how far in each line has something loose been pushed (only looked at when that cannot be helped)
            if "into" in box and v_ord.any():
                k = np.nonzero(v_ord.any(1) & (lend > 0))[0]
                push[k] = np.maximum.accumulate(np.maximum(0.0, -sc.clear(lines[k].reshape(-1, mv.n), sc.req(box["into"]), stop=False)[0]).reshape(len(k), m1), axis=1)
            if "wide" in box and v_ord.any():                # HOST2_FINE_LINES: a line that passes something nearer than before counts as so much longer
                k = np.nonzero(v_ord.any(1))[0]
                a = int(round(LAND_RUN_M / ESCAPE_STEP_M))   # (over what it will stand on: from there on)
                near = np.concatenate([sc.clear(lines[k][:, i:j].reshape(-1, mv.n), t)[0].reshape(len(k), -1) < 0.0 for i, j, t in ((0, a, box["wide"][0]), (a, m1, box["wide"][1]))], axis=1)
                near = np.maximum.accumulate(near, axis=1)
                push[k] += near * (FINE_NARROW_S / PUSH_S_PER_M)
            for e in need:                                   # HOST2_FORK_LINES: a line that rubs along the side of the fork counts as so much longer
                fk = (box.get("fork") or {}).get(e)
                k = np.nonzero(v_ord.any(1) & (lend == e))[0]
                if fk is not None and len(k):
                    a = int(round(FORK_LOOK_M[-1] / ESCAPE_STEP_M))
                    at_, _R = mv.at(mv.fk(lines[k][:, :a + 1].reshape(-1, mv.n)), hands[0][0], (0.0, 0.0, 0.0))
                    at_ = at_.reshape(len(k), a + 1, 3)
                    air = fk["air"]((at_[:, 1:] - at_[:, :1])[..., :2].reshape(-1, 2)).reshape(len(k), -1).min(1)
                    push[k] += (air < fk["room"] - FORK_ROOM_M)[:, None] * (FORK_RUB_S / PUSH_S_PER_M)
            for li in range(L):
                ks = np.nonzero(v_ord[li, 1:run[li] + 1])[0] + 1
                for k in sorted({int(ks[0]), int(ks[len(ks) // 2]), int(ks[-1])}) if len(ks) else ():
                    N.append(lines[li, k])
                    kind.append((int(lend[li]), li, k))
                    ei.append(int(lend[li]))
                    ej.append(len(N) - 1)
                    ec.append(0.02 + float(seg[li, :k].sum()) + PUSH_S_PER_M * float(push[li, k]))
                    es.append(1)
        out = direct[0] or any(k and k[0] == 0 for k in kind)
        into = not box["blocked"] and (direct[1:].any() or any(k and k[0] > 0 for k in kind))
        if box.get("far"):                                   # HOST2_FINE_LINES: does one of them lead anywhere?
            out = direct[0] or any(k and k[0] == 0 and run[k[1]] >= FINE_FAR for k in kind)
            into = not box["blocked"] and (direct[1:].any() or any(k and k[0] > 0 and run[k[1]] >= FINE_FAR for k in kind))
        tim["line_nodes"] = len(N) - n_end
        tim.pop("shut_in", None)
        if not out or not into:
            tim["shut_in"] = "goal" if out else "start"
            if not out or last < 2 or J.stay:
                return None                                  # no line leads out of the start / into any goal pose
            deadline = min(deadline, time.perf_counter())    # only the nearest place is looked for
        A = np.array(N)
        joined = np.concatenate([direct, np.ones(len(N) - n_end, bool)])
        Y = [x for x in (box["nodes"], box.get("near")) if x is not None and len(x)]
        if Y:                                                # the nodes of the wider margin, points of the straight way, a clear place near the goal
            Y = np.concatenate(Y)
            Y = Y[(sc.clear(Y, req)[0] >= 0) & upright(Y)]
            A, kind, joined = np.concatenate([A, Y]), kind + [None] * len(Y), np.concatenate([joined, np.ones(len(Y), bool)])
        F0 = mv.fk(ends)
        P0 = [mv.at(F0, *h) for h in hands]
        ei, ej, ec, es = np.array(ei, int), np.array(ej, int), np.array(ec, float), np.array(es, int)
        done, sigma, rounds, checks, sampled, solved = set(), 0.08, 0, 0, 0, 0
        step = max(EDGE_STEP_M, 1.7 * margin)                # at a clearance of m a part may go nearly 2 m between two looks
        jit = 0.5 * self._spread(J.joints) * ~arm
        fresh = np.nonzero(joined)[0]                        # nodes whose neighbours are not looked up yet
        near_n, at_goal = 0, False

        def best(targets, until):
            """The quickest way from the start to one of the target nodes, its unchecked edges looked at until all of them are free -> nodes, or None."""
            nonlocal checks
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import dijkstra

            while time.perf_counter() < until:
                u = es >= 0
                gr = csr_matrix((ec[u] + 1e-9, (ei[u], ej[u])), shape=(len(A), len(A)))
                dist, pre = dijkstra(gr, directed=False, indices=0, return_predecessors=True)
                e = int(targets[int(np.argmin(dist[targets]))])
                if not np.isfinite(dist[e]):
                    return None
                path = [e]
                while path[-1] != 0:
                    path.append(int(pre[path[-1]]))
                path = path[::-1]
                ids = []
                for a, b in zip(path, path[1:]):
                    z = np.nonzero(((ei == a) & (ej == b)) | ((ei == b) & (ej == a)))[0]
                    z = z[es[z] >= 0]
                    ids.append(int(z[np.argmin(ec[z])]))
                todo = [z for z in ids if es[z] == 0]
                if not todo:
                    return path
                Xs, idx = [], []
                for z in todo:
                    d, _s = self._dense(mv, A[[ei[z], ej[z]]], lever, step)
                    Xs.append(d)
                    idx.append(np.full(len(d), len(idx)))
                Xs, idx = np.concatenate(Xs), np.concatenate(idx)
                bad = ~((sc.clear(Xs, req)[0] >= 0) & upright(Xs))
                checks += len(todo)
                hit = np.bincount(idx, bad, minlength=len(todo)) > 0
                for i, z in enumerate(todo):
                    es[z] = -1 if hit[i] else 1
            return None

        finish = lambda path: self._finish(mv, sc, path, A, kind, lines, req, rel, upright, rate, lever, rng, n_end, (box["land"], hands[0]) if box.get("land") is not None and len(hands) == 1 else None)  # noqa: E731
        while True:
            # ---- edges from the fresh nodes to their nearest
            ix = np.nonzero(joined)[0]
            if len(fresh) and len(ix) > 1:
                till = deadline + (0.0 if time.perf_counter() < deadline else PART_S)          # 12-23: this part ends in its time too
                k = min(12, len(ix) - 1)
                nb, c = self._nearest(A, fresh, ix, rate, k, till)
                i, j, c = np.repeat(fresh[:len(nb)], k), ix[nb].ravel(), c.ravel()
                a, b = np.minimum(i, j), np.maximum(i, j)
                if rounds == 0 and direct[0]:                # and the start with every goal that can be reached as such
                    e = 1 + np.nonzero(direct[1:])[0]
                    a, b, c = np.concatenate([a, np.zeros(len(e), int)]), np.concatenate([b, e]), np.concatenate([c, (np.abs(A[e] - A[0]) / rate).max(1)])
                _u, f = np.unique(a * 100000 + b, return_index=True)
                f = f[np.isfinite(c[f])]
                f = np.array([z for z in f if (a[z], b[z]) not in done], int)
                done.update(zip(a[f].tolist(), b[f].tolist()))
                a, b, c, ok = a[f], b[f], c[f], np.ones(len(f), bool)
                for w in ((0.5,), (0.25, 0.75)):             # their middles first, all at once: most edges through something end here
                    i = np.nonzero(ok)[0]
                    if len(i):
                        X = np.concatenate([A[a[i]] + (A[b[i]] - A[a[i]]) * t for t in w])
                        v = np.ones(len(X), bool)            # (not looked at when the time is over: as any other edge, looked at when a way wants it)
                        for z in range(0, len(X), CLEAR_BLOCK):
                            if z and time.perf_counter() > till:
                                break
                            v[z:z + CLEAR_BLOCK] = sc.clear(X[z:z + CLEAR_BLOCK], req)[0] >= 0
                        ok[i] = v.reshape(len(w), -1).all(0)
                ei, ej, ec, es = np.concatenate([ei, a]), np.concatenate([ej, b]), np.concatenate([ec, c]), np.concatenate([es, np.where(ok, 0, -1)])
            if into:
                path = best(np.arange(1, n_end), deadline)
                if path is not None:
                    tim.update(rounds=rounds, nodes=len(A), edge_checks=checks, found_ms=round((time.perf_counter() - deadline) * 1e3))
                    return finish(path)
            now = time.perf_counter()
            if now >= deadline + (PART_S if last and not J.stay else 0.0):
                break
            at_goal = now >= deadline                        # the time for the goal is over: places near it
            # ---- more nodes: hand poses around the straight way, solved from arm poses between start and goal; some arm poses of their own
            B = 120
            g = rng.integers(0, len(C), B)
            u = rng.random(B)
            off = rng.normal(size=(B, 3)) * (NEAR_SPREAD_M[min(near_n, len(NEAR_SPREAD_M) - 1)] if at_goal else sigma)
            off[: B // 3, 2] = np.abs(off[: B // 3, 2]) * 1.6                               # a third of them above, a third nearer to the body
            off[B // 3: 2 * B // 3, 0] = -np.abs(off[B // 3: 2 * B // 3, 0]) * 1.6
            seeds = x0 + (C[g] - x0) * u[:, None]
            if at_goal:
                u, near_n = 1.0 - 0.25 * u * (rng.random(B) < 0.5), near_n + 1
            seeds[:, arm] += rng.normal(size=(B, int(arm.sum()))) * 0.25
            seeds = np.clip(seeds + rng.normal(size=seeds.shape) * jit * (6.0 if at_goal else 1.0), mv.lo, mv.hi)
            turn = rng.normal(size=(B, 3)) * (0.25 if not J.held else 0.0)
            turn[:, 2] = rng.normal(size=B) * 0.35
            tasks = []
            for (p, R) in P0:
                r = rotvec_b(R[1:][g] @ R[0].T)
                tasks.append((p[0] + (p[1:][g] - p[0]) * u[:, None] + off, rot_of(turn) @ rot_of(r * u[:, None]) @ R[0]))
            Y, ok = mv.solve(seeds, hands, tasks, J.cost, iters=10, null=0.03, pos_tol=0.015, rot_tol=0.08)
            sampled, solved = sampled + B, solved + int(ok.sum())
            Y = Y[ok]
            Z = x0 + (C[rng.integers(0, len(C), 40)] - x0) * rng.random(40)[:, None]
            Z[:, arm] += rng.normal(size=(40, int(arm.sum()))) * (0.5 + 0.1 * rounds)
            Y = np.concatenate([Y, np.clip(Z, mv.lo, mv.hi)])
            if idle is not None:                             # the empty hand kept about where it is at the start, on every second one
                k = np.arange(0, len(Y), 2)
                p, R = mv.at(F0, *idle[0])
                p = np.repeat(p[:1], len(k), 0) + np.abs(rng.normal(size=(len(k), 3))) * np.array([0.0, 0.0, 0.03])
                Z, ok = mv.solve(Y[k], [idle[0]], [(p, np.repeat(R[:1], len(k), 0))], idle[2], iters=8, null=0.02, pos_tol=0.03, rot_tol=0.2)
                Y[k[ok]] = Z[ok]
            Y = Y[(sc.clear(Y, req)[0] >= 0) & upright(Y)]
            fresh = np.arange(len(A), len(A) + len(Y))
            A = np.concatenate([A, Y])
            kind += [None] * len(Y)
            joined = np.concatenate([joined, np.ones(len(Y), bool)])
            rounds += 1
            sigma = min(0.28, sigma * 1.35)
        tim.update(rounds=rounds, nodes=len(A), edge_checks=checks, solved=round(solved / max(1, sampled), 2))
        box["nodes"] = A[n_end + tim["line_nodes"]:]
        if last and not J.stay:                              # no way to the goal: to the node nearest to it that has a way
            F, off, off0 = mv.fk(A), np.zeros(len(A)), 0.0
            for h, (p, R), (ps, Rs) in zip(hands, J.G, J.G0):
                a, b = mv.at(F, *h)
                off += np.linalg.norm(a - p, axis=1) + NEAR_TURN_M * np.linalg.norm(rotvec_b(R @ np.swapaxes(b, 1, 2)), axis=1)
                off0 += float(np.linalg.norm(ps - p)) + NEAR_TURN_M * float(np.linalg.norm(rotvec_b((R @ Rs.T)[None])[0]))
            off[~joined] = np.inf
            until = time.perf_counter() + NEAR_S
            for i in np.argsort(off):
                if off[i] > off0 - NEAR_GAIN_M or time.perf_counter() > until:
                    break
                path = best(np.array([i]), until) if i else None
                if path is not None:
                    box["best"], tim["near_ms"] = finish(path), round((time.perf_counter() - until + NEAR_S) * 1e3)
                    break
            if box["best"] is None:                          # nowhere nearer: it stays where it is
                box["best"] = np.stack([x0, x0])
        return None

    def kept(self, mv, W, side):
        """The joint path W (k, n) solved again so that this arm's hand is all along where it is at the first point.  -> ([paths to choose from, best first], how far (m) the hand
        comes off its place on W as it is).  First with this arm alone (body and other arm as in W); where it has no solution for that, with body and both arms together, the other
        hand's point and turn as in W.  A path whose joints jump is left out.  12-23."""
        h, arm = self.b["palms"][side], np.isin(mv.joints, self.b["arms"][side])
        F = mv.fk(W)
        p, R = mv.at(F, *h)
        off, out = float(np.linalg.norm(p - p[0], axis=1).max()), []
        if not arm.any() or (np.ptp(W[:, ~arm], axis=0) < 1e-6).all():
            return out, off
        here, most = (np.repeat(p[:1], len(W), 0), np.repeat(R[:1], len(W), 0)), np.abs(np.diff(W, axis=0)).max() + 0.25
        cost = np.array([self.b["cost"].get(n, 1.0) for n in mv.joints])
        o = next(s for s in self.b["palms"] if s != side)
        for hands, goals, c in (([h], [here], np.where(arm, 1.0, 1e7)), ([h, self.b["palms"][o]], [here, mv.at(F, *self.b["palms"][o])], cost)):
            Z, ok = mv.solve(W, hands, goals, c, iters=60, null=0.0 if len(hands) == 1 else 0.02, pos_tol=0.0005, rot_tol=0.004)
            if len(hands) == 1:
                Z[:, ~arm] = W[:, ~arm]
            Z[0] = W[0]
            if np.linalg.norm(p[-1] - p[0]) < KEPT_OFF_M:    # the end as it was found
                Z[-1], ok[-1] = W[-1], True
            p1, R1 = mv.at(mv.fk(Z), *h)
            if ok[1:].all() and np.linalg.norm(p1 - p[0], axis=1).max() <= KEPT_OFF_M and np.linalg.norm(rotvec_b(R1 @ R[0].T), axis=1).max() <= 0.02 and np.abs(np.diff(Z, axis=0)).max() <= most:
                out.append(Z)
        return out, off

    @staticmethod
    def _nearest(A, fresh, ix, rate, k, till):
        """The k nodes of ix nearest to each fresh node, by the time between them -> (their places in ix (m, k), the times (m, k)); m < len(fresh)
        when the time is over.  In blocks, in memory used again (12-23: the whole table at once grew with the square of the nodes: 4 s of a
        question at 1300 nodes in a simulator, minutes at 10000, and no look at the time in it)."""
        n, B, a, r = len(ix), 64, np.asarray(A[ix], float).T, np.asarray(rate, float)
        f, D, d = np.asarray(A[fresh], float).T, np.empty((B, n)), np.empty((B, n))
        nb, c = np.empty((len(fresh), k), int), np.empty((len(fresh), k))
        for z in range(0, len(fresh), B):
            if z and time.perf_counter() > till:
                return nb[:z], c[:z]
            m = min(B, len(fresh) - z)
            D[:m] = 0.0
            for j in range(len(r)):
                np.subtract(f[j, z:z + m, None], a[j][None], out=d[:m])
                np.abs(d[:m], out=d[:m])
                d[:m] /= r[j]
                np.maximum(D[:m], d[:m], out=D[:m])
            D[:m][fresh[z:z + m, None] == ix[None]] = np.inf
            nb[z:z + m] = np.argpartition(D[:m], k - 1, axis=1)[:, :k]
            c[z:z + m] = np.take_along_axis(D[:m], nb[z:z + m], 1)
        return nb, c

    def _finish(self, mv, sc, path, A, kind, lines, req, rel, upright, rate, lever, rng, n_end, land=None):
        """The found way as one dense joint path: short cuts, then round corners; the lines at the start and the goal stay as they are."""
        head, mid, tail = [A[path[0]]], [], []
        a, b = 1, len(path) - 1
        k = kind[path[1]] if len(path) > 1 else None
        if k is not None and k[0] == 0 and k[0] == path[0]:
            head = list(lines[k[1], :k[2] + 1])
        k = kind[path[-2]] if len(path) > 2 else None
        if k is not None and k[0] == path[-1]:
            tail = list(lines[k[1], :k[2] + 1][::-1])
        else:
            tail = [A[path[-1]]]
        mid = [A[i] for i in path[1:-1]]
        M = [head[-1]] + [x for x in mid if np.abs(x - head[-1]).max() > 1e-9 and np.abs(x - tail[0]).max() > 1e-9] + [tail[0]]
        M = np.array(M)
        free = lambda X: (sc.clear(X, req)[0] >= 0) & upright(X)  # noqa: E731
        cost = lambda X: (np.abs(np.diff(X, axis=0)) / rate).max(1).sum()  # noqa: E731
        until = time.perf_counter() + CUT_S
        for _r in range(6):                                  # short cuts between points of the dense way
            if (len(M) < 3 and _r) or time.perf_counter() > until:
                break
            d, _s = self._dense(mv, M, lever, 0.03)
            m = len(d)
            if m < 4:
                break
            i = rng.integers(0, m - 2, 64)
            j = np.minimum(m - 1, i + rng.integers(2, max(3, m), 64))
            i[0], j[0] = 0, m - 1
            t = np.concatenate([[0.0], np.cumsum((np.abs(np.diff(d, axis=0)) / rate).max(1))])
            gain = t[j] - t[i] - (np.abs(d[j] - d[i]) / rate).max(1)
            k = np.nonzero(gain > 0.01)[0]
            if len(k):                                       # three points of each first
                v = free(np.concatenate([d[i[k]] + (d[j[k]] - d[i[k]]) * u for u in (0.5, 0.25, 0.75)])).reshape(3, -1).all(0)
                k = k[v]
                k = k[np.argsort(-gain[k])][:16]
            if not len(k):
                break
            i, j, gain, Xs, idx = i[k], j[k], gain[k], [], []
            for c in range(len(k)):
                x, _q = self._dense(mv, d[[i[c], j[c]]], lever)
                Xs.append(x)
                idx.append(np.full(len(x), c))
            okp, idx = free(np.concatenate(Xs)), np.concatenate(idx)
            okc = np.bincount(idx, ~okp, minlength=len(k)) == 0
            if not okc.any():
                break
            used, cut = np.zeros(m, bool), []
            for c in np.argsort(-gain):
                if okc[c] and not used[i[c]:j[c] + 1].any():
                    used[i[c] + 1:j[c]] = True
                    used[i[c]] = used[j[c]] = True
                    cut.append((i[c], j[c]))
            drop = np.zeros(m, bool)
            for a_, b_ in cut:
                drop[a_ + 1:b_] = True
            M = d[~drop]
        h, tl = np.array(head), np.array(tail)
        W = np.concatenate([h[:-1], M, tl[1:]])
        W = W[np.concatenate([[True], np.abs(np.diff(W, axis=0)).max(1) > 1e-9])]
        s = np.concatenate([[0.0], np.cumsum((np.abs(np.diff(W, axis=0)) * lever).sum(1))])
        k = max(2, int(np.ceil(s[-1] / STEP_OUT_M)))         # evenly spaced points
        u = np.linspace(0.0, s[-1], k + 1)
        E = np.stack([np.interp(u, s, W[:, j]) for j in range(W.shape[1])], 1)
        sh = float((np.abs(np.diff(h, axis=0)) * lever).sum()) if len(h) > 1 else 0.0
        st = float((np.abs(np.diff(tl, axis=0)) * lever).sum()) if len(tl) > 1 else 0.0
        ends = (u < sh + 0.03) | (u > s[-1] - st - 0.03)     # on the hand lines at the two ends the distances of the ends count
        def fine(Z):  # noqa: E306
            v = sc.clear(Z, req)[0] >= 0
            if ends.any():
                v[ends] |= sc.clear(Z[ends], rel)[0] >= 0
            if land is not None:                             # HOST2_LAND_FROM_ABOVE: on the line into the goal, from LAND_RUN_M on, over what the held thing will stand on
                p = mv.at(mv.fk(Z), *land[1])[0]
                k = (u > s[-1] - st - 0.03) & (np.linalg.norm(p - p[-1], axis=1) >= LAND_RUN_M)
                if k.any() and not (sc.clear(Z[k], land[0])[0] >= 0).all():
                    return False
            return bool((v & (upright(Z) | ends)).all())
        for n in (24, 10, 4):                                # corners rounded: the neighbours' mean, again and again, the ends fixed
            Z = E.copy()
            for _i in range(n):
                Z[1:-1] = 0.25 * Z[:-2] + 0.5 * Z[1:-1] + 0.25 * Z[2:]
            if fine(Z):
                return Z
        return E


from . import picture_keep as _PK  # noqa: E402 - 12-23: HOST2_PICTURE_KEEP

_PK.install(__import__(__name__, fromlist=["x"]))

from . import planwork as _PW  # noqa: E402 - 12-23: HOST2_PLAN_WORK (default 0: nothing is touched); 1: the limits above are counted work, not seconds

_PW.install(__import__(__name__, fromlist=["x"]))
