"""How a hand stands clear at the grip of a part the start text said nothing of (HOST2_FITS_SHUT=1, default 0).

Why: facts.way_lines asks fits_line only for a part that is opened or slides, and fits_line knows a grip only where it stands 20 mm or more out of its leaf.  In the first turns of run4's first round
the list of clear ways was there in 18 of 66 door tries and nothing at all in 42: every hinged part asked SHUT (24), a reactor's vent handle, which is its own leaf (16), a balance's top door,
whose grip stands 10 mm out (6).  The policy took the grip all the same, at its middle, wide open: 23 of those 42 first moves ended with the hand inside something.
The same question to the same check, for the grip the facts name; and how far round each clear hold goes with the leaf (far.held_lines), toward shut as toward open.

HOST2_FITS_SHUT=2: and the side a push opens a shut part by, as far as a finger comes to it.  The mixer's lid has a lip 6 mm high no hand closes round; far.push_lines named its INNER side, which
nobody gets to while it is shut (a side's room is worked out there from the part's own pieces alone: nothing behind a lid, 0 mm under a lip that has not opened yet).  The mixer's block has a hold that
stands clear, but no arm goes round with it, and no side was named.  By hand both open by the fingertips under their front edge (an earlier check 2 of 2 each, an earlier check 2 of 2 each).  Here the room in front of a side
and the way out from there are measured in the scene."""
from __future__ import annotations

import itertools
import os

import numpy as np

ROUND_M = 0.06            # a grip whose second longest side is longer than this is no thing a hand closes round


def on() -> bool:
    return (os.environ.get("HOST2_FITS_SHUT") or "0") not in ("0", "")


SAME_M = 0.010            # the piece grip_index takes and the grip the start text names are one within this


def mark(sess, P, iid, joint, unit=None) -> None:
    """The start text's "Its grip" (_facts.grip_part) is the piece the other lines ask about too.  grip_index takes the piece farthest out of the leaf's plane, on either side: at the mixer's block the end
    of a heater 143 mm under its plate, at its lid the shell behind it, at the photo reactor's lid, the spray dryer's vessel and the tube furnace's seal a piece 94, 76 and 51 mm away from the grip:
    "With its grip point at the middle of its grip a hand touches nothing else there" was true of that place and false of the grip."""
    from rua.host2.labtask.stand_clear import grip_index
    from rua.skills import _facts as AF

    try:
        B, i = P.boxes(P.v0), grip_index(P)
        if i == max(range(len(B)), key=lambda k: float(np.prod(B[k][2]))):
            return                                       # its own leaf: lines() asks at the grip that is named
        q = AF.part_geometry(sess, iid, joint, unit=unit)
        g = q.get("grip") or q.get("was")                # (was: 12-24, a piece that is switched off in the scene)
        if not g:
            return
        c = np.asarray(P.move(np.asarray(g["c"], float), P.v0 - float(q.get("v") or 0.0)), float)      # (where it stands now -> where it stood when the part was read)
        far = [float(np.linalg.norm(np.asarray(b[0], float) - c)) for b in B]
        k = min(range(len(B)), key=lambda n: far[n])
        if far[i] > SAME_M >= far[k]:
            P.grip_i = k
    except Exception:  # noqa: BLE001 - no description: as before
        pass


def lines(sess, P, v, goal) -> list:
    from rua.host2.labtask.stand_clear import grip_index
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF
    from rua.skills.door import far as FAR

    if getattr(P, "hidden", None) and FAR.on() and FAR.shutting(P, v, goal) and not AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit")).get("grip"):
        return FAR.push_lines(sess, P, v, goal)          # HOST2_SHUT_PUSH: what stood out of it is not in the scene: no hold to ask about
    B, i, seen, bar = P.boxes(v), grip_index(P), [], None
    own = i != max(range(len(B)), key=lambda k: float(np.prod(B[k][2])))
    if own and (P.slide or (goal - v) * P.opening(v) > 0.0):
        return []                                        # way_lines has asked already
    if own:
        L, bar = DF.fits_line(sess, P, v, seen), 2.0 * float(min(B[i][2]))
        if L and not seen and not P.slide and FAR.on() and os.environ.get("HOST2_SHUT_PUSH") == "1":      # "a hand touches something else there, however far open" and then nothing: the
            L += FAR.push_lines(sess, P, v, goal)                                                             # mixer's block with a syringe in its port (PLGA k 108), shut by a push on its outer side
    else:
        b = AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit")).get("grip")
        if not b or sorted(2.0 * float(x) for x in b["h"])[1] > ROUND_M:
            return []
        bar = 2.0 * float(min(b["h"]))
        from rua.skills.door import slide_run as SR      # HOST2_SLIDE_RUN: a low knob on a leaf that slides: along which line a closing hand's digits run
        opens = {} if SR.on() and SR.level_knob(sess, P) else None
        L = DF.fits_at(sess, np.asarray(b["c"], float), "the middle of its grip", seen=seen, **({} if opens is None else {"poses": DF.FITS + SR.ACROSS, "opens": opens}))
        L += SR.lines(sess, P, v, opens) if opens is not None else []
        from rua.skills.door import fits_goal as FG      # HOST2_FITS_GOAL: a slide's holds where the asked value takes the grip
        ends = FG.lines(sess, P, v, goal, seen, 2.0 * float(sorted(b["h"])[1])) if FG.on() else []
        L += ends + (FAR.push_lines(sess, P, v, goal) if ends and FAR.on() else [])
    return L + (FAR.held_lines(sess, P, v, goal, seen, bar) if L and FAR.on() else [])


FREE_M = 0.02            # room in front of a side for the end of a finger (swing.FINGER_M)
OUT_M = 0.25             # and from there out, toward the robot or on the leaf's outer side, so that a hand comes to it
LOOK_M = 0.3
GRID = 9
STRIP_M = 0.015          # named as far in from the free edge as a finger's end goes
GAP_M = 0.02             # a thing this wide or wider in between parts it
PUSH, HELD = "A push without a hold moves it", "The grip held so"


def pushed(sess, P, v, goal, at) -> list:
    """The lines so far (facts.way_lines) with the side a finger comes to in place of a shut leaf's inner side, and with one where no hold goes round with the leaf at all."""
    from rua.skills.door import facts as DF
    from rua.skills.door import far as FAR

    if os.environ.get("HOST2_FITS_SHUT") != "2" or not FAR.on():
        return at
    if P.slide and getattr(P, "grip_i", None) is not None and any(x.startswith(PUSH) for x in at):
        return [x for x in at if not x.startswith(PUSH)] + under_lines(sess, P, v, goal, P.grip_i)      # both ways: the walls that hang from a reactor's lid into its box were named, no hand gets to them
    if P.slide or (goal - v) * P.opening(v) <= 0.0:
        return at
    if float(np.linalg.norm(DF.free_edge(P, v) - DF.free_edge(P, P.shut))) > 1e-3 * DF.OPEN_MM:
        return at                                        # it stands open: its inner side is free
    said, held = [x for x in at if x.startswith(PUSH)], [x for x in at if x.startswith(HELD)]
    if said:
        sides = FAR.push_sides(sess, P, v, goal)
        if not sides or float(np.asarray(sides[0][0]["n"], float) @ np.asarray(DF.outward(P, v), float)) > -0.5:
            return at
        return [y for x in at for y in (under_lines(sess, P, v, goal) if x.startswith(PUSH) else [x])]
    if any(x.startswith("Behind the leaf's free edge") for x in at):
        return at                                        # its recess for fingers is named
    if held and not any(" deg in the " in x for x in held) or flat(sess):
        return at + under_lines(sess, P, v, goal)
    return at


def flat(sess) -> bool:
    """Its grip has no room behind it for the end of a finger: what closes round it closes on its edges, and nothing pulls the leaf out."""
    from rua.skills import _facts as AF

    g = sess.step["gesture"]
    q = AF.part_geometry(sess, sess.step["instrument"], g["joint"], unit=g.get("unit"))
    if not q.get("grip") and q.get("was"):               # what stood out of it is switched off in the scene: a plain leaf, held on its edges; the side under it stays named (run6's text of the mixer's block has it)
        return True
    return bool(q.get("grip")) and q.get("gap") is not None and float(q["gap"]) < FREE_M


def _free(o, n, length) -> float:
    """Free way (m) from a point of the scene along n, up to length."""
    from rua.isaac import clearance as CL

    return min([h[0] for h in CL._rays(o, n, length)], default=length)


def under_lines(sess, P, v, goal, only=None) -> list:
    """The side a push on which takes the part toward the asked value and to whose points a finger comes: one line in the form of far.push_lines, or none.  only: of this piece."""
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF
    from rua.skills.door import far as FAR
    from rua.skills.door import swing as SW

    sign, out, o0 = (1.0 if goal >= v else -1.0), np.asarray(DF.outward(P, v), float), np.asarray(sess._o0(), float)
    x, y, _yaw = sess.ad.base_xy_yaw(sess.bs)
    pts = []                                             # (point, normal, share of the push that goes the part's way, room)
    for c0, R, h in (P.boxes(v) if only is None else [P.boxes(v)[only]]):
        for k, q in itertools.product(range(3), (1.0, -1.0)):
            n = q * R[:, k]
            c = c0 + n * h[k]
            t = P.toward(c, sign)
            if t is None or -float(n @ t) < SW.DRIVE_COS:
                continue
            along = np.asarray(P.axis, float) if not P.slide else max((R[:, j] * h[j] for j in range(3) if j != k), key=lambda e: float(np.linalg.norm(e)))
            along = along / float(np.linalg.norm(along))         # what "along the side" is: the hinge line; of a slide the side's longer way
            u, w = [j for j in range(3) if j != k]
            for a, b in itertools.product(np.linspace(-0.95, 0.95, GRID), repeat=2):
                p = c + R[:, u] * h[u] * a + R[:, w] * h[w] * b
                room = _free(p + o0 + 0.002 * n, n, LOOK_M)
                if room < FREE_M:
                    continue
                me = np.array([x, y, p[2] + o0[2]]) - p - o0
                me = me / max(1e-6, float(np.linalg.norm(me)))
                if any(_free(p + o0 + 0.5 * FREE_M * n, d, OUT_M) >= OUT_M for d in (me, out)):
                    pts.append((p, n, -float(n @ P.toward(p, sign)), room, 2.0 * 0.95 / (GRID - 1) * float(np.abs(along @ R[:, [u, w]]) @ h[[u, w]]), along))
    if not pts:
        return []
    if P.slide:
        far = max(pts, key=lambda r: r[2])               # the side the push goes straightest from
        ax, off = far[5], lambda p: 0.0
    else:
        ax = np.asarray(P.axis, float) / float(np.linalg.norm(P.axis))
        edge = np.asarray(DF.free_edge(P, v), float)
        off = lambda p: float(np.linalg.norm(np.cross(np.asarray(p, float) - edge, ax)))         # noqa: E731 - from the free edge, the way along it not counted
        far = min(pts, key=lambda r: (round(off(r[0]), 3), -r[2]))                               # the side at the free edge
    n = far[1]
    ax = ax if abs(float(ax @ n)) < 0.7 else np.cross(n, out)
    side = np.cross(n, ax)
    strip = sorted((r for r in pts if float(r[1] @ n) >= FAR.SAME_COS and abs(float((r[0] - far[0]) @ n)) <= FAR.SAME_M and off(r[0]) <= off(far[0]) + STRIP_M), key=lambda r: float(r[0] @ ax))
    runs = [[strip[0]]]
    for r in strip[1:]:                                  # (what stands in between parts it)
        if float((r[0] - runs[-1][-1][0]) @ ax) > max(1.2 * GAP_M, 1.2 * r[4]):
            runs.append([])
        runs[-1].append(r)
    same = max(runs, key=lambda q: float((q[-1][0] - q[0][0]) @ ax))
    X = np.array([[float(r[0] @ ax), float(r[0] @ side)] for r in same])
    lo, hi = X.min(0), X.max(0)
    mid = same[0][0] + ax * (0.5 * (lo[0] + hi[0]) - float(same[0][0] @ ax)) + side * (0.5 * (lo[1] + hi[1]) - float(same[0][0] @ side))
    near = min(same, key=lambda r: float(np.linalg.norm(r[0] - mid)))
    need = P.friction / (1.0 if P.slide else max(1e-6, P.radius(near[0]))) / max(1e-6, near[2])
    if need > SW.LEVER_N:
        return []
    room = min(r[3] for r in same)
    from rua.skills.door import finger_at as FA          # (HOST2_FINGER_AT)
    a, b = sorted((1e3 * float(q) for q in hi - lo), reverse=True)
    if a < 1.0:
        return []                                        # one point only: no side a finger stands on
    return [f"A push without a hold moves it toward the asked value from where it stands now on: the side of {'it' if only is None else 'its grip'} that looks along {AF.way(sess, n)}, free to a finger over {f'{a:.0f} x {b:.0f} mm' if b >= 1.0 else f'{a:.0f} mm in a line'}, the middle "
            f"of that at {AF.at(sess, near[0])}{'' if room >= LOOK_M else f', {1e3 * room:.0f} mm of room in front of it'}, pushed along {AF.way(sess, -n)}{f' with {need:.0f} N or more' if need >= 1.0 else ''}.{FA.said(sess, near[0], n, (P, v, goal), [q[0] for q in same])}"]
