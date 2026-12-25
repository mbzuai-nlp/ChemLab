"""HOST2_ICE_HOLD=1, default 0: the packed ice of the ice bath holds a round flask as the hand lets it go, leaning too.

The lab's ice bed (the build's ice_bed.py: 12 mm of packed crushed ice with a pit for the bulb, 1 mm wider than it) bears a round flask only through the lab's slot rule: what is let go
within 5 mm across and 10 mm along of the seat, leaning under 10 deg, is written upright onto the seat; what is let go 6 mm beside it is not held at all, and as the 50 mL flask's weight
sits 57 mm up and its bulb's middle 25 mm, it rolls over at once.  Ice does neither: it does not set a flask upright and it does not drop one that stands 6 mm beside.
run6, rounds 1 to 16, 50 mL flask set back at its place: 2 of 8 stood; the simulator's log of the lost ones: 6.0 mm and 3.6 deg, 2.9 mm and 3.9 deg (turning 3.5 rad/s), 5.5 mm and 13.5 deg.

With the switch, for seats of an ice bed only:
  * a thing that a hand has held is taken as it is let go, from the moment the hand is told to open (HandHasIt): how far beside and how far it leans are kept, nothing is set upright; let go over the ice it sinks onto it (an earlier check: the rule takes it up to
    10 mm too high, and it hung there), to the height at which its bulb lies in the pit or on the pit's edge that far beside, never higher than it was let go;
  * within ACROSS_M of the seat (its foot), ALONG_M along it (as before), leaning less than TILT_DEG (as before: the lab's own number, also the judge's);
  * what no hand has held (the start of a scene, a reset, a set-down by order) is put onto the seat as before.
The rule's own limits of speed (0.3 m/s) and turning (3 rad/s) stay: they are there so that a thing flying past is not caught; what turns faster is asked again at the next step.

ACROSS_M: the bulb (radius 25 mm) set down x mm beside the pit's middle rests on the pit's edge; at 10 mm it is 8.7 mm too high, inside the 10 mm the seat takes already (lift_m).  The slope of the
glass there is 30 deg: on wet ice (friction 0.05 to 0.1, ice near 0 C: A. Mills, Phys. Educ. 43/4, doi 10.1088/0031-9120/43/4/006, and Cutnell's table, both read through a search's summary only) a real bulb slides to the middle by itself.
TILT_DEG, ESTIMATE: the friction of ice pressed on the bulb holds the weight's moment (0.63 N at 32 mm over the bulb's middle) up to 6 deg with the flask's own weight alone on the 12 mm bed, to
23 deg with ice packed by hand up to the bulb's middle (0.5 kPa left, friction 0.1).  No measured value was found for a flask in crushed ice."""
import math
import os

ACROSS_M, ALONG_M, TILT_DEG = 0.010, 0.010, 10.0
SETTLE, NEAR_M, NEAR_DEG = 3, 0.003, 2.0                 # for that many steps after it was taken the pose is read anew
BED = "ring_icebed"                                       # the holder's name in the room (the build's flask_rings / ice_bed)
GAP_M, TOP_M = 0.001, 0.012                               # the bed: its pit is that much wider than the bulb it is made for, its top that high over the pan's floor (the build's ice_bed.py)
BULB_M = {"rr99070": 0.02496, "rr99054": 0.03198}         # Radleys catalog body radius, 50 and 100 mL (the build's ice_bed.BEDS)
STATS = dict(beds=0, kept=0, seated=0, sunk=0, waited=0, opened=0)


def on() -> bool:
    return os.environ.get("HOST2_ICE_HOLD", "0") == "1"


def is_bed(sa) -> bool:
    return str(getattr(sa, "name", "") or "").split("/")[0].startswith(BED)


def bulb_of(asset):
    """the radius of the bulb of that flask, or of the bulb a bed is made for, by the asset's name; None: not one of the bed's flasks"""
    return next((r for k, r in BULB_M.items() if k in str(asset or "")), None)


def _asset(sa, name) -> str:
    """what a thing of the room was made from: the path of its file (.../radleys_rr99070_rbf_50ml/..., .../ice_bed_rr99070_half.usda), or ''"""
    try:
        return str(sa.env.scene[name].cfg.spawn.usd_path)
    except Exception:  # noqa: BLE001 - then its height is kept as it was let go
        return ""


def lift_m(x, bulb, made_for=None) -> float:
    """how much higher than in the pit's middle a bulb lies whose middle is x beside it: 0 on the floor, else on the edge of the pit"""
    pit = (made_for or bulb) + GAP_M
    a = max(0.0, math.sqrt(pit * pit - (pit - GAP_M - TOP_M) ** 2) - x)                       # from the bulb's middle out to the pit's edge
    return max(0.0, TOP_M + math.sqrt(max(0.0, bulb * bulb - a * a)) - bulb)


def _sink(sa, e, i, k):
    """the pose kept for thing i, lowered onto the ice"""
    import torch
    from isaaclab.utils.math import quat_apply

    b, m = sa.__dict__["_ice_hold"].get(sa.object_names[i], (None, None))
    if b is None:
        return
    p = sa._rel_pos[e, i]
    up = quat_apply(sa._rel_quat[e, i].unsqueeze(0), torch.tensor([[0.0, 0.0, 1.0]], dtype=p.dtype, device=p.device))[0]
    c = p + (b - float(sa._anchor_offset(k, sa.cfg.objects[sa.object_names[i]]))) * up       # the bulb's middle, told from the seat
    down = float(c[2]) - b - lift_m(math.hypot(float(c[0]), float(c[1])), b, m)
    if down > 0.0:
        sa._rel_pos[e, i, 2] -= down
        STATS["sunk"] += 1


def _seat_pose(sa, i, k):
    """the thing's pose on the seat as the lab writes it, told from the seat: (0, 0, its base's offset), the turn the lab kept"""
    import torch

    off = float(sa._anchor_offset(k, sa.cfg.objects[sa.object_names[i]]))
    return torch.tensor([0.0, 0.0, off], dtype=sa._rel_pos.dtype, device=sa._rel_pos.device), sa._snap_q[:, i]


def _put(sa, e, i, k, as_let_go):
    """thing i has just been taken by seat k of env e: keep the pose the rule read (as let go, down on the ice), or the seat's own; written now, at rest, so that no step of free fall lies between"""
    import torch
    from isaaclab.utils.math import quat_apply, quat_mul

    if not as_let_go:
        p, q = _seat_pose(sa, i, k)
        sa._rel_pos[e, i], sa._rel_quat[e, i] = p, q[e]
    else:
        _sink(sa, e, i, k)
    sp, sq = sa.slot_pose_w(k)
    ids = torch.tensor([e], dtype=torch.long, device=sa.attached.device)
    sa._write(sa._objects[i], ids, sp[ids] + quat_apply(sq[ids], sa._rel_pos[ids, i]), quat_mul(sq[ids], sa._rel_quat[ids, i]))
    STATS["kept" if as_let_go else "seated"] += 1


def _read(sa, e, i, k) -> bool:
    """the pose thing i has now, kept from here on, if the ice moved it by no more than NEAR_M since the last step; False: it is left as it was"""
    from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul

    v = lambda x: x.torch if hasattr(x, "torch") else x      # noqa: E731
    d = sa._objects[i].data
    pos, quat = v(d.root_link_pos_w)[e:e + 1].to(sa._rel_pos.dtype), v(d.root_link_quat_w)[e:e + 1].to(sa._rel_pos.dtype)
    sp, sq = sa.slot_pose_w(k)
    inv = quat_conjugate(sq[e:e + 1])
    p, q = quat_apply(inv, pos - sp[e:e + 1])[0], quat_mul(inv, quat)[0]
    if float((p - sa._rel_pos[e, i]).norm()) > NEAR_M or abs(float((q * sa._rel_quat[e, i]).sum())) < math.cos(math.radians(0.5 * NEAR_DEG)):
        return False
    sa._rel_pos[e, i], sa._rel_quat[e, i] = p, q
    return True


def install(sa) -> bool:
    """once for each slot rule of an ice bed; stays for the life of the room (a flask that leans in the ice between two steps goes on leaning)"""
    if not on() or not is_bed(sa) or "_ice_hold" in sa.__dict__ or not getattr(sa, "object_names", None) or not any(getattr(sa, "_holds", None) or []):
        return False
    ks = [k for k, h in enumerate(sa._holds) if h]
    for i in range(len(sa.object_names)):                 # what sits there now sits on its seat
        for e, k in enumerate(sa.attached[:, i].tolist()):
            if k in ks:
                p, q = _seat_pose(sa, i, k)
                sa._rel_pos[e, i], sa._rel_quat[e, i] = p, q[e]
    sa._seat_tol = sa._seat_tol.clone()
    for k in ks:
        sa._seat_tol[k, 0], sa._seat_tol[k, 1], sa._seat_tol[k, 2] = ACROSS_M, ALONG_M, math.cos(math.radians(TILT_DEG))
    sa._snap_k = [False if k in ks else s for k, s in enumerate(sa._snap_k)]
    step, order, young = sa.step, sa.set_value, {}

    def _step():
        for (e, i), n in list(young.items()):             # just taken: where the ice has pushed it to since is where it lies (a pose read at the touch is a little inside the ice)
            if int(sa.attached[e, i]) not in ks or not _read(sa, e, i, int(sa.attached[e, i])) or n <= 1:
                del young[e, i]
            else:
                young[e, i] = n - 1
        was = sa.attached.tolist()
        out = step()
        for e, (a, b) in enumerate(zip(was, sa.attached.tolist())):
            for i, k in enumerate(b):
                if k in ks and a[i] != k:
                    _put(sa, e, i, k, bool(sa._ever_held[e, i]))
                    if bool(sa._ever_held[e, i]) and i not in sa.__dict__.get("_ice_opening", ()):      # out of a hand that is opening: it stood still, and the fingers' push is not the ice's
                        young[e, i] = SETTLE
        return out

    def _set_value(info):
        out = order(info)
        v = info.value if isinstance(info.value, dict) else {}
        if v.get("action", "detach") == "attach" and v.get("object") in sa.object_names:
            i = sa.object_names.index(v["object"])
            for e, k in enumerate(sa.attached[:, i].tolist()):
                if k in ks and (not getattr(info, "env_ids", None) or e in list(info.env_ids)):
                    _put(sa, e, i, k, False)
        return out

    bed = str(getattr(sa, "name", "")).split("/")[0]
    sa.step, sa.set_value = _step, _set_value
    sa.__dict__["_ice_hold"] = {n: (bulb_of(_asset(sa, n)), bulb_of(_asset(sa, bed))) for n in sa.object_names}
    STATS["beds"] += 1
    return True


class Told:
    """What a hand was last told with its fingers: "shut" (close until they stop, or an opening no wider than they stand now: it presses on), "opens" (wider than they stand now, or a shape without an
    opening), None (joint by joint: not known).  Judged once an order, at its first step, when the fingers stand as they held (22:31: pinch at -0.5 round a neck is a firmer hold, no letting go)."""

    def __init__(self, session):
        self.sess, self.memo = session, {}

    def __call__(self, hand):
        from . import not_opened as NO

        if NO.told_shut(self.sess, hand):
            return "shut"
        if (getattr(self.sess, "hand_told", None) or {}).get(hand) == "fingers":
            return None
        order = (getattr(self.sess, "hand_order", None) or {}).get(hand) or (None, self.sess.shape_cmd.get(hand), 0)
        if self.memo.get(hand, (None,))[0] != order:
            self.memo[hand] = (order, self.judge(hand, *order[:2]))
        return self.memo[hand][1]

    def judge(self, hand, shape, value):
        from . import not_opened as NO

        try:
            most = self.sess.spec.shapes[shape or self.sess.bs.shape[hand]].get("aperture_max_m")
            if most is None or value is None:
                return "opens"
            wide = NO._wide(self.sess, hand)
            return None if wide is None else "opens" if 1e3 * (float(value) + 1.0) / 2.0 * float(most) > wide + NO.STILL_MM else "shut"
        except Exception:  # noqa: BLE001 - a body that cannot say: the lab's own reading, as before
            return None


class HandHasIt:
    """Behind the grips of the slot rule (session._bridge_slots), for a flask that a closed hand (Told: "shut") has or had:
      * the ice does not take it while that hand is told to close and touches it, though the grip does not read for a step;
      * from the step on at which that hand is told to open, the ice may take it, and keeps it, though the fingers still read as a grip.  Before, it had to wait until they no longer did, and the fingers
        that opened threw a flask standing 6 mm beside its pit over before that (22:20 to 22:25: 4 of 4, up to 0.85 m/s and 24 rad/s).  Ice packed round a bulb bears it while the fingers come off.
    A hand that closes again has it again; three steps without a touch end it.  A hand told nothing that can be read (None): the grips, as before."""

    def __init__(self, sa, names, env, who, told, touch, lift=None):
        self.sa, self.names, self.e, self.who, self.told, self.touch, self.lift = sa, names, env, who, told, touch, lift
        self.had = {}                                                     # index of the thing -> [the hands that had it, steps without a touch of theirs]
        sa.__dict__["_ice_opening"] = self.opening = set()                # the things a hand is opening round now

    def __call__(self, h, grips):
        h = h if self.lift is None else self.lift(h, grips)
        for i, n in enumerate(self.names):
            if i >= h.shape[1]:
                break
            if n in grips and (who := self.who(n)) and any(self.told(s) == "shut" for s in who):
                self.had[i] = [who, 0]                                    # in a closed hand now
                self.opening.discard(i)
                continue
            if i not in self.had:
                continue
            sides, seated = self.had[i][0], int(self.sa.attached[self.e, i]) >= 0
            told = {self.told(s) for s in sides}
            quiet = self.had[i][1] = 0 if n in grips or self.touch(sides, n) else self.had[i][1] + 1
            if quiet >= SETTLE or None in told or ("shut" in told and seated):
                del self.had[i]                                           # out of its fingers, or not known
                self.opening.discard(i)
                continue
            keep = "shut" in told                                         # (two hands: the one that stays shut has it)
            if not keep:
                self.opening.add(i)
            if bool(h[self.e, i]) != keep:
                h = h.clone()
                h[self.e, i] = keep
                STATS["waited" if keep else "opened"] += 1
        return h


def hook(session, sa, names, env, lift=None):
    """the thing session._bridge_slots calls behind the grips: what was there before, and for an ice bed also the hand that still has it"""
    if "_ice_hold" not in sa.__dict__:
        return lift
    from . import seat_lift as SL

    return HandHasIt(sa, names, env, lambda n: tuple(s for s in session.ad.hands(session.bs) if session.ad.gripped(session.bs, s) == n),
                     Told(session), lambda sides, n: SL.finger_touch(session.bs, sides, n), lift)


def said(sess, name, rest) -> str:
    """' The ice there keeps ...' for a thing whose place (env frame, its foot) is a seat of an ice bed that takes it, or ''"""
    if not on():
        return ""
    try:
        from rua.host2 import scene as _SC

        e = int(getattr(sess.inner, "env_index", 0))
        for sa in _SC.semantics_of(sess.inner.env, "SlotAttach"):
            if "_ice_hold" not in sa.__dict__ or name not in sa.object_names:
                continue
            fits = (sa.cfg.objects[name] or {}).get("fits")
            for k, s in enumerate(sa.slot_names):
                if fits and s not in fits:
                    continue
                p = (sa.slot_pose_w(k)[0][e] - sess.inner.env.scene.env_origins[e].to(sa.attached.device)).tolist()
                if math.hypot(p[0] - float(rest[0]), p[1] - float(rest[1])) < 0.03 and abs(p[2] - float(rest[2])) < 0.03:
                    return (f" The packed ice there holds {name} as the hand lets it go, not straighter, and it sinks onto the ice: with its foot within {1e3 * ACROSS_M:.0f} mm of that place, at most {1e3 * ALONG_M:.0f} mm over it "
                            f"and leaning less than {TILT_DEG:.0f} deg. Let go otherwise it rolls over.")
    except Exception:  # noqa: BLE001 - a fact for the line, never the end of a turn
        return ""
    return ""
