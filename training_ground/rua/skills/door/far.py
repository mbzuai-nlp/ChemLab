"""HOST2_DOOR_FACTS5=1, default 0: how far a hand gets with a hinged leaf from where the robot stands now.

The text said where the grip stands at the asked opening and that neither hand gets there (true: 588 moves of 149 tries went for that place, 49 of them gained 3 deg); it did not say how
far each hold takes the leaf, nor that an open hand on the inner side has joints for the rest.  the first as it is; the second as a fact of reach in the form of the lines
that are there, a place only as they give one (the grip's place now, the free edge's: facts.fits_at), no place to go to at the end, no order of acts.  Measured on the body's own arm (bodies.HandBody.follows:
the turn control's own plan), nothing moves, nothing is advised.  A body without `follows`: no lines."""
from __future__ import annotations

import math
import os

import numpy as np

IN_M = (0.12, 0.05, 0.20)      # an open hand on the inner side, its fingers along the leaf toward the hinge: how far in from the free edge its grip point is tried
GAP_M = 0.065            # its grip point this far off the leaf's face: the wrist behind the flat hand is thicker than the hand (at 50 mm it stood 10 to 11 mm inside a fridge's leaf in 10 of 10 poses)
FROM_DEG = 15.0          # a leaf that stands open less: no hand behind it
STEP_DEG = 2.0           # what was worked out is told again while the leaf has turned less than this (deg) and base and hands have moved less than this (cm)


def on() -> bool:
    return os.environ.get("HOST2_DOOR_FACTS5", "0") == "1"


def gap(sess) -> float:
    """GAP_M of the body there is (GAP_M is the first one's hand; another body says its own, FLAT_GAP_M in rua/host2/bodies.py)."""
    return float(getattr(sess.ad, "FLAT_GAP_M", GAP_M))


def inside(d) -> str:
    """Whether the part stands where the judge takes it already (its own tolerance, d of the [target] line).  The line gave the asked value, a rounded tolerance and what is left "to go": in run2 and run3
    522 door tries stood inside it after some turn, 145 of them played on for a turn or more, 9 lost it again (standards cabinet: 11 turns at 87 deg, "2.7 deg to go", then 94: DOOR_OVER)."""
    if not on() or d.get("tol") is None or d.get("value") is None or d.get("asked") is None:
        return ""
    return ", inside the tolerance now" if abs(float(d["asked"]) - float(d["value"])) <= float(d["tol"]) else ""


NEAR_M = 0.10            # a hand's point so far over the leaf's edge still counts as at the leaf
SIDE_MM = 8.0            # a side narrower than this is not named
SLANT_COS = 0.05         # a push counts down to this share of it going along the part's motion, as long as the force it then needs stays under swing.LEVER_N
SAME_COS, SAME_M = 0.86, 0.02      # sides that look the same way (30 deg) at the same depth (m) are one: a round wall is many flat pieces


def shutting(P, v, goal) -> bool:
    """HOST2_SHUT_PUSH=1, default 0: a hinged part asked shut: its sides are named among the pieces that are in the scene, with what is known of a hand's room there."""
    return os.environ.get("HOST2_SHUT_PUSH", "0") == "1" and not P.slide and (goal - v) * P.opening(v) < 0.0


def there(P):
    """The part without the pieces that are switched off in the scene (swing.hidden): the mixer's block named its own modelled syringe, a loose real one stood in its place."""
    gone = getattr(P, "hidden", None)
    if not gone:
        return P
    import copy

    Q, keep = copy.copy(P), [i for i in range(len(P._b)) if i not in gone]
    if not keep:
        return P
    Q._b, Q.hidden = [P._b[i] for i in keep], frozenset()
    if getattr(P, "grip_i", None) is not None:
        Q.grip_i = keep.index(P.grip_i) if P.grip_i in keep else None
    return Q


def push_sides(sess, P, v, goal, full=False) -> list:
    """The sides a push on which takes the part toward the asked value from where it stands now, the easiest first (swing.faces: what the reward counts, and slanting ones):
    [(the face of it nearest to the robot, is it its grip's own)]; full: [(face, grip's own, the faces that count as this one side, N the part's friction asks there)]."""
    from rua.host2.labtask.stand_clear import grip_index
    from rua.skills.door import swing as SW

    P = there(P) if shutting(P, v, goal) else P             # (asked open, run6's texts name another place, 5 of 5 done: as before)
    sign, B, rows = (1.0 if goal >= v else -1.0), P.boxes(v), []
    grip, big = grip_index(P), max(range(len(B)), key=lambda k: float(np.prod(B[k][2])))
    x, y, _yaw = sess.ad.base_xy_yaw(sess.bs)
    me = np.array([x, y, 0.0]) - np.asarray(sess._o0(), float)
    for f in SW.faces(P, v, sign, False, cos=SLANT_COS):
        share = -float(f["n"] @ P.toward(f["c"], sign))
        need = P.friction / (1.0 if P.slide else max(1e-6, P.radius(f["c"]))) / share
        if need <= SW.LEVER_N and 2e3 * float(max(f["h"])) >= SIDE_MM:
            rows.append((max(need, 5.0), -round(share, 1), float(np.linalg.norm((f["c"] - me)[:2])), need, f))
    from rua.skills.door import push_room as PR              # HOST2_PUSH_ROOM: not into the part's own bore while another side stands free
    rows, bored = PR.order(rows, me), len(rows)
    bored = len(rows) < bored
    out, left = [], sorted(rows, key=lambda r: r[:3])
    while left and len(out) < 2:
        n, c = left[0][4]["n"], left[0][4]["c"]
        same = [r for r in left if float(r[4]["n"] @ n) >= SAME_COS and abs(float((r[4]["c"] - c) @ n)) <= SAME_M]
        left = [r for r in left if float(r[4]["n"] @ n) < SAME_COS]
        f = PR.pick(sess, same) if bored else min(same, key=lambda r: r[2])[4]
        if len(same) == 1 and 2e3 * float(min(f["h"])) < SIDE_MM:
            continue
        out.append((f, f["box"] == grip and grip != big, len(same), min(r[3] for r in same)))
    return out if full else [r[:2] for r in out]


def push_lines(sess, P, v, goal) -> list:
    """12-23: where no closing hold stands clear at the grip, the sides a push on which takes the part toward the asked value now (push_sides), with the force the part's
    friction asks there.  The furnace door: 10 of 10 first grips of run3 closed at a bar no hold fits, 1 of 10 opened; the Parr's cylinder has no grip at all."""
    from rua.skills import _facts as AF

    from rua.skills.door import push_room as PR

    said, sides, shut = [], [], shutting(P, v, goal)
    for f, own, k, need in push_sides(sess, P, v, goal, True):
        if shut:
            f = dict(f, instead=True)                        # the room of a hand there is asked too (push_room.hand)
        sides.append(f)
        a, b = sorted((2e3 * float(q) for q in f["h"]), reverse=True)
        said.append(f"the side of {'its grip' if own else 'it'} that looks along {AF.way(sess, f['n'])} ({f'{a:.0f} x {b:.0f} mm, its middle' if k == 1 else f'made of {k} pieces, the one nearest to the robot'} at {AF.at(sess, f['c'])}"
                    f"{'' if f['room'] > 0.3 else f', {1e3 * f['room']:.0f} mm of room in front of it'}), pushed along {AF.way(sess, -f['n'])}{f' with {need:.0f} N or more' if need >= 1.0 else ''}{PR.goes(sess, P, f, 1.0 if goal >= v else -1.0)}")
    return ["A push without a hold moves it toward the asked value from where it stands now on: " + "; ".join(said) + "." + (PR.said(sess, sides) or (no_room(sess) if shut else ""))] if said else []


def absent(sess, iid, joint, q) -> set:
    """The links of the hinged part this step turns that are not in the scene (swing.hidden), by HOST2_SHUT_PUSH=1; else none.  "Its grip: a box of 99 x 39 x 5 mm" of the mixer's block was its own modelled
    cartridge, switched off in the scene, asked shut and asked open; asked open the place where it would be is still the one a hand held it at (run6 7 of 7): facts.fits_line names it by its
    coordinates.  q: {"type"} of the joint."""
    g = (getattr(sess, "step", None) or {}).get("gesture") or {}
    if os.environ.get("HOST2_SHUT_PUSH", "0") != "1" or q.get("type") == "prismatic" or g.get("joint") != joint or g.get("target") is None or sess.step.get("instrument") != iid:
        return set()
    from rua.skills.door import swing as SW

    return SW.hidden(iid)


def opened(sess, q) -> bool:
    """The step asks the part for a value away from its shut end (the end nearest to 0)."""
    ends = [float(q[k]) for k in ("lo", "hi") if q.get(k) is not None]
    return abs(float(sess.step["gesture"]["target"]) - (min(ends, key=abs) if len(ends) == 2 else 0.0)) > 1e-3


def no_room(sess) -> str:
    """What is known of a hand's room at the sides named, where push_room found none."""
    from rua.skills.door import push_room as PR

    if not PR.on() or not hasattr(sess.ad, "stands_so"):
        return " Whether a hand has room there was not looked at."
    return " A hand closed to tip, its fingers along the side and its palm to it, was not found to have room at the middle of any of them; other turns and places on them were not looked at."


def frame(sess, P):
    """(a point of the hinge line, its unit axis) in the action frame."""
    from rua.skills import _facts as AF

    c = np.asarray(AF.at(sess, P.point), float)
    k = np.asarray(sess.ad.to_action(sess.bs, P.point + P.axis + np.asarray(sess._o0(), float)), float) - np.asarray(sess.ad.to_action(sess.bs, P.point + np.asarray(sess._o0(), float)), float)
    return c, k / float(np.linalg.norm(k))


LINE_M = 0.03


def turn_line(sess, m, a) -> dict:
    """{"line_off": {"mm", "name"}}: a turn's line, about as the hinge line lies but that far from it (HOST2_HINGE_BESIDE).  run4, rounds 1 to 3: of 49 openings of cabinets and fridges whose first
    turn named the hinge point 37 of 39 came off, of those that left center out (its own grip point) 1 of 10; none of these named the hinge in any later turn, and the answer said only "through its
    own grip point"."""
    from rua.skills.door import beside as BS
    P, _unit, name = m[:3]
    if not BS.on() or not a or a.get("control") != "turn" or P.slide or a.get("axis") is None:
        return {}
    k0 = np.asarray(a["axis"], float)
    (c, k), n = frame(sess, P), float(np.linalg.norm(k0))
    p = a.get("center") or ((((sess.observe() or {}).get("state") or {}).get("hands") or {}).get(a.get("hand")) or {}).get("xyz")      # (about its own grip point: that stays where it is)
    if p is None or n < 1e-6 or abs(float(k0 @ k)) / n < math.cos(math.radians(15.0)):
        return {}
    d = np.asarray(p, float) - c
    off = float(np.linalg.norm(d - k * float(d @ k)))
    return {"line_off": {"mm": round(1e3 * off), "name": name}} if off > LINE_M else {}


ASKED_DEG = 10.0            # so far apart two numbers for one hold are both said


def asked() -> bool:
    """HOST2_HELD_ASKED=1: how far a hold goes round, reckoned from the joints move() itself brings the hand there with.  run5: 268 first turns with a number told, 9 of them over 15 deg short of it (69
    told, 6 had; 89 told, 25 had), each with the trunk leaned 73 to 90 deg forward, where the swinging leaf meets the head; from the trunk's recorded place the same reckoning is within 5 deg in 81 of 85."""
    return os.environ.get("HOST2_HELD_ASKED", "0") == "1"


def held_lines(sess, P, v, goal, seen, bar=None) -> list:
    """How far round each hold of the grip that stands clear (seen: facts.fits_at's rows (hand, fingers, palm, xyz, quaternion, shape, open m)) goes with the leaf; a hold at which the hand has
    room (that is what the line before says) and the rest of the robot has none is named so.  bar (m): how thick the grip is: with HOST2_TURN_LED the turn's own plan is asked, with the
    hand closed on it, and that ends where the hand would meet the robot itself."""
    from rua.host2 import hand_words as HW

    if P.slide or not seen or not hasattr(sess.ad, "follows"):
        return []
    (c, k), deg, ways, done, kept, led = frame(sess, P), math.degrees(goal - v), {}, set(), [], os.environ.get("HOST2_TURN_LED", "0") == "1"
    moved = False
    if getattr(sess, "reward_mem", None) is not None:
        sess.reward_mem["door_bar"] = bar
    o0 = np.asarray(sess._o0(), float) if led else None
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    boxes = [(A(b), np.stack([A(b + R_[:, j]) - A(b) for j in range(3)], axis=1), h_) for b, R_, h_ in P.boxes(v)] if led else None       # the leaf as it stands: it goes round with the hand
    for h, f, m, xyz, q, shape, wide in seen:
        if (f, m, h) in done:
            continue
        done.add((f, m, h))
        how = {"fingers": (shape, bar or wide), "leaf": boxes} if led else {}
        r, d1, most = None, None, None
        if led and asked() and hasattr(sess.ad, "comes_so"):      # from where move() leaves trunk and elbow, not from the joints found first
            r = sess.ad.stands_so(sess.bs, h, xyz, HW.rot(q), shape, wide)
            q1 = sess.ad.comes_so(sess.bs, h, _open_at(sess, h, xyz, q, shape), HW.rot(q)) if r["room"] else None
            d1 = None if q1 is None else sess.ad.follows(sess.bs, h, xyz, HW.rot(q), c, k, deg, **how, q_from=q1)
        d = d1 if d1 is not None and abs(d1) >= abs(deg) - ASKED_DEG else sess.ad.follows(sess.bs, h, xyz, HW.rot(q), c, k, deg, **how)
        if d is None:
            continue
        r = r or sess.ad.stands_so(sess.bs, h, xyz, HW.rot(q), shape, wide)
        if d1 is not None:
            d, most, moved = d1, d if d > d1 + ASKED_DEG else None, True
        kept.append((h, f, m, shape, wide, float(d), bool(r["room"]), hold_at(sess, h, xyz, q, shape)))
        ways.setdefault((f, m), []).append(f"{d:.0f} deg in the {h} hand" + (f" (up to {most:.0f} with trunk and elbow placed otherwise)" if most else "") if r["room"] else f"none in the {h} hand (the robot's {_part(r['part'])} has no room there)")
    if getattr(sess, "reward_mem", None) is not None:
        sess.reward_mem["door_holds"] = (_part_and_base(sess, P, v), kept)      # pose.py: which hold goes farthest is not asked twice
    if not ways:
        return []
    return [f"The grip held so, the arm's joints with column and waist go round with the leaf from here ({'as a move() straight from here leaves trunk and elbow; ' if moved else ''}{'the room not counted' if led else 'nothing in the way counted'}; {abs(deg):.0f} deg asked): "
            + "; ".join(f"fingers {f}, palm {m}: " + ", ".join(x) for (f, m), x in ways.items()) + "."]


def hold_at(sess, hand, xyz, q, shape) -> list:
    """Where the grip point of this shape is when the hand stands at xyz, turned as q (action frame): the place a move() is given for that hold."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF

    C, pts = AF.closing(sess), AF.shape_points(sess) or {}
    return HW.shift(xyz, q, C.of_hand(pts.get(shape) or C.grip_from_point(shape), hand)) if C is not None else list(xyz)


def held_now(sess, m, hand) -> str:
    """'; from the joints the robot stands in now the hand goes round the hinge line with it 22 deg of the 90 deg to go (the room not counted)': the reply of a closing with the leaf between the digits
    (HOST2_HELD_ASKED).  The start's numbers are those of a first move(): in 6 of run5's 9 false ones other moves came between, and the trunk stood elsewhere."""
    P, _unit, _name, v, goal = m
    deg = math.degrees(goal - v)
    if not asked() or P.slide or abs(deg) < 3.0 or not hasattr(sess.ad, "goes_now"):
        return ""
    d = sess.ad.goes_now(sess.bs, hand, *frame(sess, P), deg)
    return "" if d is None else f"; from the joints the robot stands in now the hand goes round the hinge line with it {d:.0f} deg of the {abs(deg):.0f} deg to go (the room not counted)"


def _open_at(sess, hand, xyz, q, shape) -> list:
    """The grasp point of the hand, still open, whose grip point a move() has brought where the grip point of shape is with the hand at xyz (HOST2_HELD_ASKED: the first move of a try)."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF

    C, pts = AF.closing(sess), AF.shape_points(sess) or {}
    return list(xyz) if C is None or "open" not in pts else HW.shift(hold_at(sess, hand, xyz, q, shape), q, C.of_hand(pts["open"], hand), -1.0)


def _part_and_base(sess, P, v) -> list:
    """Where the part and the robot's base stand, as numbers of about a degree's worth each (5 mm of a slide, 1 cm of the base as 2)."""
    x, y, yaw = (float(t) for t in sess.ad.base_xy_yaw(sess.bs))
    return [4e2 * float(v) if P.slide else math.degrees(v), 1e2 * x, 1e2 * y, math.degrees(yaw)]


def _part(name) -> str:
    return str(name or "arm").replace("_link", "").replace("_", " ")


def _vec(v) -> str:
    return "[" + ", ".join(f"{float(x) + 0.0:.2f}" for x in v) + "]"


def flat(sess, P, v, goal, z, room=True) -> dict:
    """{hand: {"at", "fingers", "palm", "to_deg"}}: an open hand flat on the leaf's inner side with the leaf at v, its fingers toward the hinge (action frame), and to what angle its joints go
    round with the leaf from there; of the places tried (IN_M) the one that gets farthest.  room: only where the robot stands clear of the room.  Hands that do not get there are left out."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF

    C, pts = AF.closing(sess), AF.shape_points(sess)
    if C is None or not pts or "open" not in pts or not hasattr(sess.ad, "follows"):
        return {}
    o0 = np.asarray(sess._o0(), float)
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    c, _R, half = P.leaf(v)
    e, n = A(DF.free_edge(P, v, z)), A(c + DF.outward(P, v)) - A(c)                              # n: out of its outer side = the way a push on its inner side goes
    hinge, k = frame(sess, P)
    r = e - hinge
    along = r - k * float(r @ k)
    along -= n * float(along @ n)
    along /= float(np.linalg.norm(along))                                                        # from the hinge to the free edge, in the leaf
    off, deg, need, out = float(np.min(half)) + gap(sess), math.degrees(goal - v), math.degrees(abs(goal - v)) - math.degrees(0.055), {}
    x0, y0, yaw = (float(t) for t in sess.ad.base_xy_yaw(sess.bs))
    here = [math.degrees(v), 1e2 * x0, 1e2 * y0, math.degrees(yaw), 1e2 * z]
    mem = getattr(sess, "reward_mem", None)
    was = (mem or {}).get("door_follow")
    if was is None or max(abs(a - b) for a, b in zip(was[0], here)) >= STEP_DEG:                 # (12-23: a follow() costs up to 0.9 s; it hangs on leaf and base, so it is asked once for them, the room anew)
        was = [here, {}]
        if mem is not None:
            mem["door_follow"] = was

    plans = os.environ.get("HOST2_TURN_LED", "0") == "1"       # the turn control has a led plan too

    def follows(h, s, x, q, led):
        k_ = f"{h} {s} {led}"
        if k_ not in was[1]:
            was[1][k_] = sess.ad.follows(sess.bs, h, x, HW.rot(q), hinge, k, deg, **({"led": led, "fingers": ("open", None)} if plans else {}))
        return was[1][k_]
    for h in sess.ad.hands(sess.bs):
        best = None
        for s in IN_M:
            q = HW.orientation({"fingers": [float(x) for x in -along], "palm": [float(x) for x in n]}, [0.0, 0.0, 0.0, 1.0])
            p = e - along * s - n * off
            x = HW.shift([float(t) for t in p], q, C.of_hand(pts["open"], h), -1.0)
            d = follows(h, s, x, q, False)
            if d is None or (best is not None and d <= best[0] + 1.0) or (room and not sess.ad.stands_so(sess.bs, h, x, HW.rot(q))["room"]):
                continue
            best = (d, p, (h, s, x, q))
            if d >= need:
                break
        if plans and best is not None and best[0] < need:       # the turn control's led plan (HOST2_TURN_LED) for the best place only
            best = (max(best[0], follows(*best[2], True) or 0.0), *best[1:])
        if best is not None:
            out[h] = {"at": best[1], "fingers": -along, "palm": n, "to_deg": math.degrees(abs(v)) + best[0]}
    return out


def start_lines(sess, P, v, goal, z) -> list:
    """At the start, beside the grip's own reach line: the same for an open hand on the inner side, from half the way on (from where the leaf stands when it is further open)."""
    if P.slide or abs(float(P.axis[2])) < 0.9 or (goal - v) * P.opening(v) <= math.radians(2.0):
        return []
    half = P.shut + 0.5 * (goal - P.shut)
    a = v if abs(v - P.shut) > abs(half - P.shut) else half
    F, now = flat(sess, P, a, goal, z, room=False), []
    if math.degrees(abs(v - P.shut)) >= FROM_DEG and (w := flat_words(flat(sess, P, v, goal, z))):      # it stands open already: the [target] line's own words, from the first turn on
        now = [f"As the leaf stands now: {w}."]
    if not F:
        return now
    return now + [f"On the leaf's inner side an open hand lies flat, its fingers toward the hinge: with the leaf at {math.degrees(abs(a)):.0f} deg the arm's joints with column and waist go round with it from "
            "there (from where the robot stands, nothing in the way counted) to " + ", ".join(f"{r['to_deg']:.0f} deg in the {h} hand" for h, r in F.items()) + "."]


def _angles(f, m) -> str:
    """', which is yaw_deg .., pitch_deg .., roll_deg ..': the same turn in the three angles a move also takes.  (an earlier check, an earlier version's trip: 24 of 33 moves to a named place asked angles worked out from
    the two directions, with roll 0: the palm looked down.)"""
    from rua.host2 import hand_words as HW

    q = HW.orientation({"fingers": [float(x) for x in f.strip("[]").split(",")], "palm": [float(x) for x in m.strip("[]").split(",")]}, [0.0, 0.0, 0.0, 1.0])
    return ", which is " + ", ".join(f"{k} {round(a) + 0:d}" for k, a in zip(("yaw_deg", "pitch_deg", "roll_deg"), HW.angles(q)))


def before(sess, P, v, h_xyz) -> bool:
    """Is a hand's point (action frame) in front of the leaf's outline, NEAR_M over its edges counted in?  The side of the leaf's plane alone called a hand behind the robot 'on its inner side'."""
    c, R, h = P.leaf(v)
    o0, k = np.asarray(sess._o0(), float), int(np.argmin(h))
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    d = np.asarray(h_xyz, float) - A(c)
    return all(abs(float(d @ (A(c + R[:, i]) - A(c)))) <= float(h[i]) + NEAR_M for i in range(3) if i != k)


GAP_SAID_M = 0.010


def off_leaf(sess, P, v, hand) -> int | None:
    """mm between this hand as it is now and the leaf (HOST2_DOOR_GAP); None: it is nearer than GAP_SAID_M, or the body does not say.  The place told for an open hand is read as the place for any:
    closed to a pinch the hand stands 45 to 47 mm off the leaf there (run4, 4 of 4), its turn of the last 5 deg goes round and the leaf stands still: flammables k9 13 turns, acids k32 10 turns at 85 of 90 deg."""
    if os.environ.get("HOST2_DOOR_GAP", "0") != "1" or not hasattr(sess.ad, "hand_balls"):
        return None
    b, (c, R, h), o0 = np.asarray(sess.ad.hand_balls(sess.bs, hand), float), P.leaf(v), np.asarray(sess._o0(), float)
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    k = A(c)
    q = np.abs((b[:, :3] - k) @ np.array([A(c + R[:, i]) - k for i in range(3)]).T) - np.asarray(h, float)
    d = float((np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0) - b[:, 3]).min())
    return round(1e3 * d) if d >= GAP_SAID_M else None


def flat_words(F) -> str:
    """flat() in the words of the lines about the grip and the free edge (facts.fits_at): the place, how the hand is turned there, which hand; hands with the same place together."""
    from rua.skills import _now as NW

    rows = {}
    for h, r in F.items():
        rows.setdefault((NW.xyz(r["at"]), _vec(r["fingers"]), _vec(r["palm"])), []).append((h, f"{r['to_deg']:.0f} deg"))
    return "; ".join(f"with its grip point at {p} on its inner side an open hand touches nothing else there when it is turned so: fingers {f} (toward the hinge), palm {m}{_angles(f, m)} "
                     f"({' or '.join(h for h, _d in hs)} hand); from there (nothing in the way counted) its arm's joints with column and waist go round with the leaf to "
                     + (hs[0][1] if len({d for _h, d in hs}) == 1 else ", ".join(f"{d} ({h})" for h, d in hs)) for (p, f, m), hs in rows.items())


def in_way(sess, P, v, goal) -> str:
    """What of the robot but its hands stands in the leaf's way from here on, as it stands now ('' = nothing, or not known): the start's line (facts.way_lines) kept up to date."""
    from rua.skills.door import swing as SW

    share, at, what = SW.free_way(P, v + (goal - v) * 0.04, goal, SW.body_hits(sess, skip=("wrist", "hand")))
    if share is None or share >= 1.0:
        return ""
    return f"the robot's body stands in the leaf's way now: turned to {math.degrees(abs(at)):.0f} deg the leaf would meet it ({_part(what)})"


def _pose(sess) -> list:
    """Where the robot is, as numbers of about a degree's worth each: base (cm, deg), hands (cm)."""
    x, y, yaw = sess.ad.base_xy_yaw(sess.bs)
    st = (sess.observe() or {}).get("state") or {}
    return [1e2 * float(x), 1e2 * float(y), math.degrees(float(yaw))] + [1e2 * float(c) for _k, h in sorted((st.get("hands") or {}).items()) for c in h.get("xyz") or ()]


def now_words(sess, P, v, goal, z) -> str:
    """For the [target] line of a leaf that is being opened and stands open: an open hand flat on its inner side, and what of the robot stands in its way."""
    if P.slide or abs(float(P.axis[2])) < 0.9 or (goal - v) * P.opening(v) <= math.radians(2.0) or math.degrees(abs(v - P.shut)) < FROM_DEG:
        return ""
    was, here = sess.reward_mem.get("door_flat"), [math.degrees(v)] + _pose(sess)
    if was is None or max(abs(a - b) for a, b in zip(was[0], here)) >= STEP_DEG:                # (it hangs on where the robot's arms and trunk are now: worked out again when anything moved)
        F = flat(sess, P, v, goal, z)
        none = [h for h in sess.ad.hands(sess.bs) if h not in F]
        no = f"an open hand flat on its inner side: no room there for the {' or the '.join(none)} hand, or out of its reach" if none else ""
        was = sess.reward_mem["door_flat"] = (here, "; ".join(x for x in (flat_words(F), no) if x))
    w = in_way(sess, P, v, goal)
    return "; ".join(t for t in (was[1], w) if t)
