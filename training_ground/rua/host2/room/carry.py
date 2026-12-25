"""What moves with a placed body (HOST2_WALK_PLACE, route.py; a training walk is not driven), body-neutral.

movers(env, held): the scene's rigid objects the hands hold (the body's own grip rule names them), and - to closure - what the lab
keeps on those things: a screw cap that is on its container (ScrewCap.on), the objects a slot rule has in the slots of a held holder
(SlotAttach.attached).  HOST2_CARRY_JOINED=1 (default 0): also the container under a held cap that is ON it: the
simulator joins the two by the thread as long as the cap is on, and a cap set down 15 m from its bottle hung the next physics step for
good (4 of 4; the watchdog ended the simulator).  HOST2_TONGS_ALONG=1 (default 0): also the vessel in the closed jaws of
held tongs: the lab ties the two (the scene's tongs_hold), and tongs set down 0.4 m from their crucible were torn out of the hand by that
tie with 295 N (calcination k 17, played by hand 15:08, by the model 14:47; with the hands kept, a drive, nothing was lost).  None when a held thing is not a rigid object of the scene (the walk is then driven).
move(plan, root0, root1): every mover's root link pose taken through the rigid motion that takes the body's root pose root0 to root1
(x y z qx qy qz qw, world), velocities zero.  Nothing else of the scene is touched.
"""
from __future__ import annotations

import contextlib
import os

import numpy as np


def _t(v):
    v = v.torch if hasattr(v, "torch") else v
    return v.detach().cpu() if hasattr(v, "detach") else v


def q2R(q):
    x, y, z, w = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R2q(R):
    """Rotation matrix -> unit quaternion (x, y, z, w), the largest component first (Shepperd)."""
    t = [R[0, 0], R[1, 1], R[2, 2], R[0, 0] + R[1, 1] + R[2, 2]]
    i = int(np.argmax(t))
    if i == 3:
        w = np.sqrt(1.0 + t[3]) / 2.0
        q = [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    else:
        j, k = (i + 1) % 3, (i + 2) % 3
        a = np.sqrt(max(0.0, 1.0 + R[i, i] - R[j, j] - R[k, k])) / 2.0
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / (4 * a)]
        q[i], q[j], q[k] = a, (R[j, i] + R[i, j]) / (4 * a), (R[k, i] + R[i, k]) / (4 * a)
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


TENTH = 0.1            # of the cap's own turn: the most that may be undone for "closed" (ours)


def on() -> bool:
    return os.environ.get("HOST2_CARRY_JOINED", "0") == "1"


@contextlib.contextmanager
def walking():
    """Around a walk that is set, not driven (labtask/host_side.py r_walk).  The lab counts the turn of the hand on a cap in the room, not against the bottle (Matterix
    caps.ScrewCap, row 5191).  A walk turns the body with hand and bottle together: that counted as 94 to 152 deg of unscrewing (bottle_100ml_1).
    Until the end of the walk the bottle's own turn is taken off (session.CapHand.WALK)."""
    from ..session import CapHand

    CapHand.WALK = on()
    try:
        yield
    finally:
        CapHand.WALK = False


def joined(inner, name) -> bool:
    """The vessel hangs on its own closed cap and a hand is on that cap: with HOST2_CARRY_JOINED=1 the walk's judge takes the two as one thing.
    A cap that came loose on the way, or off: no."""
    cap = f"{name}_cap"
    if not on() or cap not in inner.hand_grips():
        return False
    p, e = inner.P(f"{name}/ScrewCap"), int(getattr(inner, "env_index", 0))
    if p is None:
        return inner.cap_on(name) is True
    return bool(p.on[e]) and abs(float(p.twist[e])) <= TENTH * abs(float(p.cfg.unscrew_rad))


def bystanders(inner, pre) -> dict:
    """The other containers of a walk without those that came along on their closed cap in the hand: what the judge (rua/isaac/checks.py, unchanged) compares with where
    it stood before.  One that tipped over on the way stays in, by the judge's own number; so does one that cannot be read."""
    from rua.isaac.checks import TIP_KNOCK_DEG

    def along(n, a):
        try:
            return joined(inner, n) and not float(inner.tilt_deg(inner.pose(n)[1])) > TIP_KNOCK_DEG >= float(a.get("tilt_deg") or 0.0)
        except Exception:  # noqa: BLE001
            return False
    return {n: a for n, a in (pre or {}).items() if not along(n, a)}


def in_jaws(held, inner) -> list:
    """HOST2_TONGS_ALONG=1: what the closed jaws of these held things have, by the scene's own list (tongs_hold: vessel -> its tongs).  [] with the setting off or no such list."""
    if os.environ.get("HOST2_TONGS_ALONG", "0") != "1":
        return []
    return [o for o, j in (getattr(inner, "tongs_hold", None) or {}).items() if j.get("tongs") in held and o not in held]


def movers(env, held, e=0):
    from .. import scene as SC

    objs = env.scene.rigid_objects
    out = {}
    for n in [*held, *in_jaws(held, SC.STATE.get("inner"))]:
        if n not in objs.keys():
            return None
        out[n] = objs[n]
    if not out:
        return out
    name_of = {id(a): n for n, a in objs.items()}
    caps, slots = SC.semantics_of(env, "ScrewCap"), SC.semantics_of(env, "SlotAttach")
    pair = on()
    grew = True
    while grew:
        grew = False
        ids = {id(a) for a in out.values()}
        for s in caps:
            c = getattr(s, "_cap", None)
            v = getattr(s, "parent_asset", None)
            if pair and c is not None and id(c) in ids and id(v) not in ids and id(v) in name_of and bool(_t(s.on).reshape(-1)[e]):
                out[name_of[id(v)]] = v                # the container under a held cap that is on it
                ids.add(id(v))
                grew = True
            if c is None or id(getattr(s, "parent_asset", None)) not in ids or id(c) in ids or id(c) not in name_of:
                continue
            if bool(_t(s.on).reshape(-1)[e]):
                out[name_of[id(c)]] = c
                grew = True
        for s in slots:
            if id(getattr(s, "parent_asset", None)) not in ids:
                continue
            att = _t(s.attached)[e]
            for i, o in enumerate(s._objects):
                if int(att[i]) >= 0 and id(o) not in ids and id(o) in name_of:
                    out[name_of[id(o)]] = o
                    ids.add(id(o))
                    grew = True
    return out


def move(plan, root0, root1, e=0):
    import torch

    R0, R1 = q2R(root0[3:7]), q2R(root1[3:7])
    D = R1 @ R0.T
    p0, p1 = np.asarray(root0[:3], float), np.asarray(root1[:3], float)
    ids = torch.tensor([e], dtype=torch.long)
    moved = []
    for n, a in plan.items():
        pose = _t(a.data.root_link_pose_w)[e].numpy().astype(np.float64)
        p = D @ (pose[:3] - p0) + p1
        q = R2q(D @ q2R(pose[3:7]))
        new = torch.tensor([[*p, *q]], dtype=torch.float32)
        a.write_root_link_pose_to_sim_index(root_pose=new, env_ids=ids)
        a.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), dtype=torch.float32), env_ids=ids)
        moved.append(n)
    return sorted(moved)
