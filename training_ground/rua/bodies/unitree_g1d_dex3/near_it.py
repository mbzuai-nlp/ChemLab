"""(HOST2_NEAR_SAID, rua/host2/near_it.py): how near the loose things of the room are to one hand of this body, with its wrist and what it holds, as they stand now.  Read from the way finder's picture
(the same balls and distances by which a move is planned); nothing moves."""
import numpy as np


def things(ses, side, within=0.030) -> list | None:
    """[(m, link of this body or "held NAME", path of the thing)] nearest first, one row a thing, of the loose things within `within` of the hand; None: no picture."""
    from . import around as AW
    from .turn_room import _hold

    if not AW.on():
        return None
    f, joints, hold = AW.finder(ses), ses.torso + ses.arm[side], _hold(ses)
    q = ses.qdict()
    mv, sc = f.picture(joints, q, (ses.root_R, ses.root_p), held=hold, palm_w={s: AW._world(ses, s) for s in hold})
    D = sc.pairs([[q[n] for n in joints]], far=within + 0.010)[0]          # "nothing so near" comes back as far itself (single precision): never as within
    palm = f.b["palms"][side][0]
    mine = np.array([str(on) == palm or str(l).startswith((f"{side}_hand", f"{side}_wrist")) for l, on in zip(sc.links, sc.on)])
    cols = np.nonzero(sc.loose & ~sc.own)[0]
    if not len(cols) or not mine.any():
        return []
    best = {}
    for p in cols:
        r = np.where(mine, D[:, p], np.inf)
        i = int(r.argmin())
        if float(r[i]) < within:
            n = f.thing(sc, p)
            if n not in best or float(r[i]) < best[n][0]:
                best[n] = (float(r[i]), sc.links[i], n)
    return sorted(best.values())
