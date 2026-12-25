"""Where the robot stands when a cap is to come off or go on (setting HOST2_START_REACH_CAPS, default 0 = as before).  The rule of start_reach.py, with a cap's own points.
1 = only the steps whose place in rua/bodies/<body>/start_reach.json was shown by hand ("hand": n of m), the check made again when the step begins; 2 = every step, looked for.

By hand 35 of the uncaps and recaps of the five training tasks were done from another place along the bench than the one a walk ends at.  With the setting on such a verb begins at the place
nearest to the middle of the station's line from which one hand finds a way to all of
  uncap    round the cap on its vessel, in the ways this body's grips from above hold a cap, the fingers open; from there the arm alone swings SWING_DEG about the cap's axis, clear of the room
           (one grip's turn, and the way back of the open hand to the next grip); UP_M straight up; and to a free spot beside the vessel where the cap can lie;
  recap    round the cap where it lies; over the mouth with the same grip; on the mouth, and there the same swing;
  a small vial that stands free (a cap under PAIR_M, for a recap under RECAP_PAIR_M) is taken up into the other hand for that (heldpair.py), so all that is asked of the place is that a hand
           gets at it from above, and at its cap, without a swing;
  a cell's lid, which has no thread: no swing.
Where the present place serves, it stays; it is asked less strictly (a swing of HERE_DEG, some posture for the free spot: the policy lays caps down where the looked-at moves do not get to).  Asked first is whether the body's own moves and turn do it as they are (their choice of trunk and elbow).  Where no place serves so: the nearest from
which some posture of arm and trunk does (the policy can ask for a posture first), wherever the cap is laid; then the same with half the swing; none: as before.  What the check is (the
body's joints, its trunk and balance, the room as it stands), what is not touched, and how a place is taken: start_reach.py."""
from __future__ import annotations

import math

import numpy as np

SETTING = "HOST2_START_REACH_CAPS"
CLASSES = ("uncap", "recap")
SWING_DEG, LEAST_DEG = 60, 30        # one grip's turn: from less than 30 deg 24 of 39 turns of the training ran out of grips, with 60 the cap came off (nearstart.py SPIN_DEG)
HERE_DEG = 45                        # asked of the present place in the first question: two looks at one place differ by up to 15 deg (58 to 74 seen, by hand 2 of 2 from there): no reason to walk
UP_M = {"uncap": 0.030, "recap": 0.045}      # the cap this far straight over its seat: off a mouth that reaches 22 mm into it; as a cap comes to the mouth (skills/recap/above.py)
DOWN_M = 0.020                       # let go this far over the place where it is to lie (a steep hand's fingertips are lower than the cap's foot)
ABOVE_M = 0.06                       # the open hand comes to the lying cap from this far over it
ON = 3                               # places looked at beyond the first that serves, for the one with the most swing
YAWS = tuple(range(-180, 180, 20))   # the hand round the upright cap, 0 = its fingers straight ahead
SPOTS, GRID_M, ROUND_M = 20, 0.05, 0.45      # free spots for the cap that are looked at, the nearest first: the helper's own, then any flat free place this near the vessel, on such a grid
PAIR_M, RECAP_PAIR_M = 0.014, 0.025  # caps narrower than this take two hands, the light vial in one of them (nearstart.py CAP_TWO; heldpair.py: 0 of 19 with one hand, 5 of 6 with two)
FAST = ("clamp", "rack", "zone_")    # a vessel there is held by its place, and so is one that is
TALL = 4.0                           # so many times as tall as wide (a tube in its holder on a pad)


def ranks(port, row, body, NS):
    """[[(hand, says(root), test(root))], ...] for start_reach.place, or a text: not asked."""
    from . import assist as AS

    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    vc, item = row["verb_class"], (row.get("plan") or {}).get("container") or row.get("item")
    n = (getattr(inner.scene, "containers", None) or {}).get(item)
    cap = f"{n}_cap"
    if n is None or cap not in inner.env.scene.rigid_objects.keys():
        return f"no cap of {item} in this scene"
    side, o = NS.body_side(getattr(ad, "name", None)), np.array([float(c) for c in port.SC.env_origin(inner)])
    v, g = NS._pose(inner, cap), NS._pose(inner, n)
    Rc, pc, Rg, pg = side.KM.quat_to_mat(v[3:7]), v[:3], side.KM.quat_to_mat(g[3:7]), g[:3]
    on = inner.cap_on(n) is not False
    if on != (vc == "uncap"):
        return "the cap is " + ("on" if on else "off") + " already"
    if Rc[2, 2] < 0.95 or Rg[2, 2] < 0.95:
        return "the cap or its vessel does not stand upright"
    free = [h for h in ad.hands(bs) if not (ad.holding(bs, h) or ad.gripped(bs, h))]
    if not free:
        return "no free hand"
    of = NS._paths(inner, cap, n)
    wide = float(side.size_of(bs, of[0])[0])
    at = str((row.get("plan") or {}).get("at_text") or "")
    from matterix_tasks.chemlab_embodied import crosswalk as X
    sp = X.asset_spec(inner.scene.assets[n]) if n in inner.scene.assets else {}
    fast = any(w in at for w in FAST) or float(sp.get("height_m") or 0.0) > TALL * 2.0 * float(sp.get("body_radius_m") or sp.get("radius_m") or 1.0)
    from rua.host2 import cell_lid as LD
    lid = LD.on() and inner.scene.assets.get(n) == LD.CELL    # lies on the rim, no thread: it is lifted off by one hand
    pair = "taken up" if not (fast or lid) and wide < (PAIR_M if vc == "uncap" else RECAP_PAIR_M) else ""
    if on:
        seat, spots = pc, free_spots(port, n, item, wide, pg)
        if not spots:
            return "no free spot for the cap"
    else:
        from rua.skills.recap.reward import seat as _seat
        seat, spots = np.array(_seat(inner, n)[0]) + o, []
    c = _Shared(body, bs, vc, of, Rc, pc, Rg, pg, seat, spots, pair, free)
    out = []
    for least, own in ((0, True), (0, False)) if lid or pair == "taken up" else ((SWING_DEG, True), (SWING_DEG, False), (LEAST_DEG, False)):
        out.append([(h, _nothing, _Cap(c, h, least, own)) for h in free])
    return out


def free_spots(port, n, item, wide, foot) -> list:
    """Where the cap can lie (world, its foot): the places the lab's helper would take, and every flat place round the vessel wide enough for it that nothing stands on."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from . import assist as AS

    inner = port._inner()
    o, sp = np.array([float(c) for c in port.SC.env_origin(inner)]), X.asset_spec(inner.scene.assets[n])
    out, r = [np.array(s[0], float) + o for s in AS._beside(port, n)], 0.5 * wide
    top, near, k = float(foot[2]) + float(sp.get("height_m", 0.1)), float(sp.get("radius_m", 0.03)) + r + 0.01, int(ROUND_M / GRID_M)
    grid = sorted((math.hypot(i, j) * GRID_M, i * GRID_M, j * GRID_M) for i in range(-k, k + 1) for j in range(-k, k + 1))
    for d, dx, dy in grid:
        if len(out) >= SPOTS or d > ROUND_M:
            break
        z = AS._flat(foot[0] + dx, foot[1] + dy, top, r + 0.006) if d >= near else None
        if z is not None and abs(z - foot[2]) < 0.06 and all(math.hypot(foot[0] + dx - q[0], foot[1] + dy - q[1]) > 0.02 for q in out):
            out.append(np.array([foot[0] + dx, foot[1] + dy, z + 0.002]))
    return out


def _nothing(_root) -> str:
    return ""


class _Shared:
    """What the tests of one step share: its points, and what was worked out once."""

    def __init__(self, body, bs, vc, of, Rc, pc, Rg, pg, seat, spots, pair, free):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.kept, self.grips, self.palm_x = {}, {}, np.array([1.0, 0.0, 0.0])        # (a palm link's x is the way its fingers point: nearstart.py ways_back)

    def ways(self, h):
        if h not in self.grips:
            self.grips[h] = self.body.cap_grips(self.bs, h, self.Rc, self.pc, self.of if self.vc == "uncap" else self.of[:1], lies=self.vc == "recap")
        return self.grips[h]

    def round(self, w, at) -> list:
        """[(R, p)]: the grip w with the cap's own frame at `at` (world), turned round the upright axis: YAWS."""
        R, p = w["poses"][0]
        a = self.bs.RA.T @ R @ self.palm_x
        r0 = _rz(-math.degrees(math.atan2(a[1], a[0])))
        return [(r @ R, at + r @ (p - self.pc)) for r in (_rz(y) @ r0 for y in YAWS)]

    def once(self, k, f):
        if k not in self.kept:
            self.kept[k] = f()
        return self.kept[k]

    def hand(self, root, h, fingers, of, tucked=False):
        return self.once((root[0], h, tuple(sorted(fingers.items())), len(of), tucked), lambda: self.body.Hand(self.bs, h, root, fingers, of, tucked))


class _Cap:
    """Whether one hand gets through all of the step from a place; '' or what stops it."""

    def __init__(self, c, h, least, own):
        """own: each point as the body's own move and turn take it, and a free spot for the cap; else: some joints of arm and trunk that do it (a posture asked for first), wherever it is laid."""
        self.c, self.h, self.least, self.own, self.way, self.room = c, h, least, own, None, 0

    def __call__(self, root) -> str:
        c, whys = self.c, []
        for i, w in enumerate(c.ways(self.h)):
            for tucked in (False, True):                       # the free arm as it is; where that is what is in the way: tucked
                why = self.through(root, i, w, tucked)
                if f"{'right' if self.h == 'left' else 'left'}_" not in why:
                    break
            if not why:
                self.way = [f"{w['id']} +{w['lift_mm']:g}{' tucked' if tucked else ''}"],
                return ""
            whys.append(why)
        return "; ".join(dict.fromkeys(whys)) or "no hand pose for this cap"

    def through(self, root, i, w, tucked) -> str:
        c, k = self.c, (root[0], self.h, i, tucked, self.own)
        if c.vc == "recap" and (why := c.once((*k, "take"), lambda: self.take(root, w, tucked, k))):
            return why
        poses, self.room = c.round(w, c.seat), 0
        deg, why = c.once((*k, "turn"), lambda: c.body.turnable(c.hand(root, self.h, w["fingers"], c.of, tucked), poses, c.seat, self.own))
        if max(deg.values(), default=-1) < (min(self.least, HERE_DEG) if root[0] == "here" else self.least):
            return f"at the cap on its vessel: {why or 'no more than %d deg in one grip' % max(deg.values())}"
        self.room = max(deg.values())
        return self.rest(root, w, poses, k, tucked)

    def reach(self, k, H, poses, above=0.0, own=True) -> tuple:
        """k: names the question; whether some posture does it is looked at once for all the ranks.  At a cap that lies the fingertips may be down on the bench."""
        some = self.c.once((*k[:-2], k[-1], "some"), lambda: self.c.body.any_way(H, poses, self.c.body.MOST_CAP, 0.0 if k[-1] == "take" else self.c.body.GAP_M))
        return self.c.body.own_way(H, poses, above=above, some=some) if self.own and own else some

    def take(self, root, w, tucked, k) -> str:
        c = self.c
        good, why = self.reach((*k, "take"), c.hand(root, self.h, w["fingers"], c.of[:1], tucked), c.round(w, c.pc), ABOVE_M)
        return "" if good else f"the cap where it lies: {why}"

    def rest(self, root, w, at, k, tucked) -> str:
        """The cap in the fingers: over the mouth, and (uncap) at one of the free spots."""
        c, H = self.c, self.c.hand(root, self.h, w["closed"], self.c.of[:1], tucked)
        good, why = self.reach((*k, "over"), H, [(R, p + [0.0, 0.0, UP_M[c.vc]]) for R, p in at])
        if not good:
            return f"over the mouth: {why}"
        if c.vc == "recap" or not self.own:
            return ""

        def lay():
            whys = []
            for j in range(0, len(c.spots), 10):
                good, why = self.reach((*k, f"lay{j}"), H, [q for s in c.spots[j:j + 10] for q in c.round(w, s + [0.0, 0.0, DOWN_M])[::3]], own=root[0] != "here")
                if good:
                    return ""
                whys.append(why)
            return "the cap laid down: " + "; ".join(dict.fromkeys(whys))
        return c.once((*k, "lay"), lay)


def _rz(deg):
    from .start_reach import rz

    return rz(deg)
