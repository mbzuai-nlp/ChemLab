"""Where the robot stands when a thing in a hand is to be set down (setting HOST2_START_REACH_PLACES, default 0 = as before).  The rule of start_reach.py with a place's points.

24 of 98 first turns of such steps in the training began where the hand, held on as it is, reaches the place in no turn about the upright.  With the setting on the step begins at
the place nearest to the middle of the station's line from which the hand that holds the thing, the thing upright, turned by any angle about the upright axis, stands clear at the point and OVER_M
over it, as the body's own move takes it.  Where the present place serves, it stays; no such place: as before.  Things that lie at their place are not asked."""
from __future__ import annotations

import numpy as np

SETTING = "HOST2_START_REACH_PLACES"
CLASSES = ("place",)
TURNS_DEG = (0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100, 120, -120, 140, -140, 160, -160, 180)      # the thing is round: the hand may stand on any side of it
OVER_M = 0.05                        # it comes down from this far over the point


def ranks(port, row, body, NS):
    """[[(hand, says(root), test(root))]] for start_reach.place, or a text: not asked."""
    from rua.isaac import checks as CH
    from rua.skills import _clear_turn as CT, _reward as RW
    from rua.skills.place import facts as PF

    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    plan = row.get("plan") or {}
    cid = plan.get("container") or row.get("item")
    n = CH.scene_name(inner, cid)
    h = next((s for s in ad.hands(bs) if n in (ad.holding(bs, s), ad.gripped(bs, s))), None)
    if h is None:
        return "the thing is not in a hand"
    t = inner.scene.target(dict(plan.get("to") or {}), cid) if plan.get("to") else None
    if t is None or PF.lies_at(t):
        return "the place has no rest point" if t is None else "it lies there"
    e = int(getattr(inner, "env_index", 0))
    o = np.array([float(c) for c in inner.env.scene.env_origins[e]])
    p, q = inner.pose(n)
    side = NS.body_side(getattr(ad, "name", None))
    up = side.KM.quat_to_mat([float(c) for c in q])[:, 2]
    foot = np.array([float(c) for c in p]) + o - up * float(RW.base_offset(inner, n) or 0.0)
    ph, Rh = bs.hand_pose(h)
    ph, Rh = bs.RA @ np.asarray(ph, float) + bs.oA, bs.RA @ np.asarray(Rh, float)
    goal = np.array([float(c) for c in t.rest_w]) + o
    palm, fingers = body.palm_of(bs, h), body.fingers_now(bs, h)
    poses = [palm(*CT.hand_goal(ph, Rh, foot, up, goal, a)[::-1]) for a in TURNS_DEG]      # the hand with the thing at the point, the palm link of it
    of = tuple(NS._paths(inner, n, f"{n}_cap"))
    found = [None]
    from rua.bodies._twohand import heldroom as HR
    along = {"held": True} if HR.on() else {}            # HOST2_START_HELD: the thing itself needs room there too

    def test(root):
        i, why = body.own_way(body.Hand(bs, h, root, fingers, of=of, **along), poses, above=OVER_M, tried=9)
        found[0] = f"turned {TURNS_DEG[i[0]]}" if i else None
        return why if not i else ""
    test.way = found
    return [[(h, lambda root: "", test)]]
