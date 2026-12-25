"""HOST2_CAP_THREAD=1: a cap that is being screwed on is counted only from where it sits on the thread.

What was wrong.  The lab adds a gripped cap's turn as soon as the cap is in the zone over the mouth (Matterix chemsim/caps.py ScrewCap.step, near: up to capture_axial_m, 30 mm in
these labs, over its seat).  There it touches nothing: 10 of 10 first strokes 10 mm over the seat earned 55 deg by hand; in the training one recap that was judged OK (methanol_hplc_500ml,
k 131) had a turn that began 16 mm over the seat.  The reward never paid for a count there, but the count stayed and paid once the cap was lowered.
Where it sits on the thread, start_m().  The closure's own thread: pitch x turns = lift_at_detach_m of its asset (labware_index.json), never more than the part of the neck that is inside
the cap when it is on (mouth_height_m less the seat's height).  Never less than the lab's own thread_start_m (5 mm): there the lab itself sets every loose cap down and holds it up
(caps.py, clamps._thread_stop), so a lower number would let nothing count.  Of today's 28 closures with a thread length this gives 5 mm for 27 and 5.25 for one
(scp_digitube_50ml); 7 more that the lab screws name none (4 biotage columns, an IKA lid, two push-on caps) and take the lab's 5 mm as well.
How near, limit_m(): 1.2 x that + 1 mm (7 mm) above the seat, along the container's axis.  Not a new number: the reward has always called that "on the thread" (skills/recap/reward.py, as a
straight line from the cap to its seat), and it, the state line (skills/_now.py) and this file now take it from here.  Here only the height counts: a hand draws a cap that sits on the thread up
to 5 mm sideways in its grip (waste_pdc_spent, Parr k 174: 5.4 mm up, 5.0 beside), and with the straight line that honest turn lost 10 of 90 deg.  Sideways the lab's own bound stays.
What it does.  Before the lab's own step: the cap gripped, not on, and higher than limit_m: this step's turn does not count (the lab's own case "not gripped in the step before").
Nothing else changes: the grip, the count so far, the zone, the closing.  A cap that is on is not touched: uncapping stays as it was.  A lid without a thread (cell_lid.py) is left alone.
Not covered: a cap that has turned half way down counts on at any height up to limit_m, not only at the height that belongs to its count.
0 = as before.

HOST2_CAP_HOLD=1, a switch of its own: the thread holds what it has (in the simulator 12-23 11:24).  What was wrong: the lab's own thread joint (clamps.py row 390: no separation, free turn) lets a partly
screwed cap go as soon as a hand has it, and a grip ends only when the last digit is off it (session.CapHand._let_go): between the two the opening fingers lifted caps with 157 and 256 deg
counted off the glass and the count went to 0 (also with 79, 85 and 157, which CATCH_DEG does not catch).  Now: from CATCH_DEG screwed on, the cap on the thread's line (LINE_M, LINE_DEG), that same joint stays on in the hand
as well.  It takes the cap at the height it has and goes down to the lab's height for the count at DOWN_M_S: no jump, nothing is set in place.  Turned back in the grip until less than CATCH_DEG
is left, it is free.  The hand's own turn is read for that (CapHand.turn_rad): the count does not go back (HOST2_CAP_TWO_WAY=0).
0 = as before.

HOST2_CAP_STAYS=1, a switch of its own: a cap on its thread that no hand grips stays where it was turned to.  What was wrong: that thread joint turns without friction.  Fingers that
open after a stroke spring back a little and set the cap spinning the opening way; with nothing touching it any more it went on for 40 to 75 deg while the hand swung back (lab 4, tube_15ml_1, a cap of
20 mm, 12-23 15:58: 7 turns of 41 to 73 deg, each lost again, 503 of 540 at the end, CAP_OFF).  The count takes that off (HOST2_CAP_TRUE_TURN=2), rightly: the cap really turned back.  A real thread
rubs: a cap let go stands still.  Now: while the thread's joint has the cap and no hand grips it, the lab's own friction drive of that joint (clamps.py row 363; the lab uses it, or a lock, for a cap that
is screwed home, for the same reason: "held by the frictionless joint alone any torque spins it without end") is on, up to a push of 0.3 N (tubes, vials) or 2 N (bottles) along the thread's rim (RUBS, rub_nm: 0.0025 N m
for a 15 mL tube, 0.045 for a GL 45; screwed home the lab has 0.5 to 2.9).  A closure's thread locks itself: no load along it turns it, only fingers do, and those that push more than that still turn it.
(Tried first: the friction of the cap's own weight, 5e-5 N m: the jolt of a tube that sinks back into its rack still turned it 40 deg; and 0.3 N for a bottle too: one finger of the open hand that passed the cap of a
250 mL bottle with 0.5 to 1 N took it along, 176 deg of the 180 counted, 17:00.)  No pose or velocity is written, nothing is counted.
0 = as before.
HOST2_CAP_STAYS=2: 1, and that friction holds the angle at which the cap was let go: for the mouths it was shown with (ANGLE_M: the 20 mL vials; every other cap as with 1); 3: for every cap.  What was wrong: with 1 the cap of a vessel that the OTHER HAND holds still turned open by itself.  A vial
held still between two fingers has, in the solver, a speed it does not have (20 mL vial, 12 N a finger: 527 deg/s about its axis, 90 mm/s, its pose the same to 0.1 deg over 14 physics steps).  Once per
environment step the lab writes a let-go cap onto its thread with that speed (caps.py _write_cap), and in that same physics step caprest.sync, which finds the cap written, sets this drive's damping back to 0:
4.6 deg in that one step; in the nine others the damping, which follows the speed and not the place, takes the cap 0.3 deg a step along.  7.4 deg an environment step, 51 deg while a hand opened, 228 deg while it
opened and went up (acetanilide 380).  Now: the drive is a spring towards the angle at which the cap was let go, as caprest holds a cap that is on (WIND_DEG of give), up to the same push
at the rim (RUBS); pushed on with more the cap turns and stays where it stops; and it is put back after caprest.sync, before the physics step.  Nothing is written to cap or vessel, nothing counted.

The lab's helper opens and closes caps without a session: this file does not run then."""
from __future__ import annotations

import math
import os
import sys

from . import cap_real_thread as _RT
from . import cap_true as _TT

ENV, HOLD, STAYS = "HOST2_CAP_THREAD", "HOST2_CAP_HOLD", "HOST2_CAP_STAYS"
_MISSING = object()
CATCH_DEG = 180.0                # screwed on this far the thread holds the cap (a one-start thread keeps a cap from tilting once it touches on two opposite sides, half a turn; the 90 before had no source)
LINE_M, LINE_DEG = 0.003, 5.0    # .. taken in the hand only this near the thread's axis and this upright; else, as before, once no hand has it
DOWN_M_S = 0.01                  # .. and led down to the height of its count at this pace
R_M = 0.010                      # a thread whose radius no table gives
RUBS = ((0.016, 0.3), (math.inf, 2.0))      # HOST2_CAP_STAYS: (mouths up to this radius, m: N) a finger that pushes the cap's rim round with more than this turns it.  Each as it was shown by hand 12-23:
#                                0.3 with 15 mL tubes (8.3 mm; every tube and vial goes with them), 2.0 with GL 45 bottles of 100 and 250 mL (22.5 mm; 0.3 was too little there)
SLIP_RAD_S = 0.05                # the pace at which that friction is reached in full
WIND_DEG = 1.0                   # HOST2_CAP_STAYS=2: phys1214_caprest.WINDUP_DEG, the lab's own number for a cap that is on: so far the thread gives before the cap slips on
ANGLE_2ML_M = (0.0045, 0.0049)   # .. and 4.7 mm, the 2 mL screw vials (lab 1, k 117 and 242; no other vessel of the labs has a mouth of that size)
ANGLE_M = (0.0088, 0.0092)       # .. for mouths of this radius: 9 mm, the 20 mL vials (the tubes of 15 mL have 8.3, of 50 mL 14.8, the GL 45 bottles 22.5: not shown yet)
_CLAMPS = "matterix_tasks.chemlab_embodied.clamps"
_HELD: dict = {}                 # id(ScrewCap) -> Row, while a verb is open


def on() -> bool:
    """no turn counts above limit_m: by this file's count, or by cap_true.py's (HOST2_CAP_TRUE_TURN), which has the same bound"""
    return os.environ.get(ENV, "0") == "1" or _TT.on()


def counts() -> bool:
    """this file's own count is the one in use"""
    return os.environ.get(ENV, "0") == "1" and not _TT.on()


def holds() -> bool:
    return os.environ.get(HOLD, "0") == "1"


def stays() -> bool:
    return os.environ.get(STAYS, "0") in ("1", "2", "3")


def by_angle(r_m=None) -> bool:
    """2 and 3: the friction holds the cap's angle, not only its speed (r_m: this mouth's; None: any cap at all)"""
    v = os.environ.get(STAYS, "0")
    return v == "3" or v == "2" and (r_m is None or ANGLE_M[0] <= r_m <= ANGLE_M[1] or ANGLE_2ML_M[0] <= r_m <= ANGLE_2ML_M[1])


def hold_words(turn_deg=None, cfg=None) -> str:
    """the fact of HOST2_CAP_HOLD, for the cap's thread lines; '' without it, and (HOST2_CAP_WORDS=1) for a cap whose whole turn is no more than that (turn_deg: an NMR tube's 90)"""
    if cfg is not None and _RT.words(cfg):                        # HOST2_CAP_REAL_THREAD: this cap's thread holds from its first engagement
        return _RT.words(cfg)
    if turn_deg is not None and turn_deg <= CATCH_DEG and os.environ.get("HOST2_CAP_WORDS", "0") == "1":
        return ""
    return (f"From {CATCH_DEG:.0f} deg screwed on the thread holds the cap: it cannot be lifted off, in the hand or not, until it is turned back to less than that. " if holds() else "")


def start_m(cfg, spec=None) -> float:
    """m over its seat at which this cap sits on the thread with no turn counted."""
    lab = float(getattr(cfg, "thread_start_m", 0.005))
    own, seat, mouth = ((spec or {}).get("closure") or {}).get("lift_at_detach_m"), (spec or {}).get("cap_seat_m"), (spec or {}).get("mouth_height_m")
    if not own:
        return lab
    if seat and mouth:
        own = min(float(own), float(mouth) - float(seat[2]))
    return max(lab, float(own))


def _mouth_m(inner, n) -> float:
    """radius of container n's mouth (labware_index.json)"""
    X = sys.modules.get("matterix_tasks.chemlab_embodied.crosswalk")
    try:
        return float(X.labware_index()[inner.scene.assets[n]]["mouth_radius_m"]) or R_M
    except Exception:  # noqa: BLE001 - no table, not in it
        return R_M


def limit_m(inner, n, cfg) -> float:
    """m above its seat up to which the cap of container n is on the thread."""
    spec, X = None, sys.modules.get("matterix_tasks.chemlab_embodied.crosswalk")       # the lab's own, loaded in every simulator; never loaded from here (outside one that would start Kit)
    if on() and X is not None:
        try:
            spec = X.labware_index().get(inner.scene.assets[n])
        except Exception:  # noqa: BLE001 - a container without an asset row: the lab's own number
            spec = None
    return 1.2 * start_m(cfg, spec) + 1e-3


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _up(q):
    """the z axis of an orientation (x, y, z, w)"""
    x, y, z, w = (float(v) for v in q)
    return 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)


def up_m(sem, e: int) -> float:
    """m of the cap above its seat, along the container's axis (the lab's own 'along')"""
    import torch

    with torch.inference_mode():
        p, q = sem.seat_pose_w()
        return sum((a - b) * c for a, b, c in zip(_t(sem._cap.data.root_link_pos_w)[e].tolist(), p[e].tolist(), _up(q[e].tolist())))


def off_thread_mm(inner, n, sem, e: int):
    """(mm above its seat, mm from which down it sits on the thread) of a loose cap held higher than that; None: it does, or the switch is off, or it has no thread"""
    from . import cell_lid as _LD

    if not on() or bool(sem.on[e]) or getattr(sem, "_cap", None) is None or _LD.of(sem) is not None:
        return None
    d, lim = up_m(sem, e), limit_m(inner, n, sem.cfg)
    return (1e3 * d, 1e3 * lim) if d >= lim else None


def line(sem, e: int):
    """(m above the seat, m beside the thread's axis, deg of tilt) of the cap"""
    import torch

    with torch.inference_mode():
        p, q = sem.seat_pose_w()
        c, k = sem._cap.data, _up(q[e].tolist())
        d = [a - b for a, b in zip(_t(c.root_link_pos_w)[e].tolist(), p[e].tolist())]
        up = sum(a * b for a, b in zip(d, k))
        cos = sum(a * b for a, b in zip(_up(_t(c.root_link_quat_w)[e].tolist()), k))
    return up, math.sqrt(max(0.0, sum(a * a for a in d) - up * up)), math.degrees(math.acos(max(-1.0, min(1.0, cos))))


class Row:
    """One cap of the open verb; skipped = steps in the grip that did not count."""
    __slots__ = ("sem", "ch", "prev", "had", "e", "lim", "skipped", "theta", "back", "z", "counts", "rub", "most", "r", "drive", "damp", "rest", "stiff")

    def __init__(self, sem, ch, e, lim, r_m=R_M):
        self.sem, self.ch, self.e, self.lim, self.prev, self.had, self.skipped = sem, ch, e, lim, sem.step, sem.__dict__.get("step", _MISSING), 0
        self.counts = counts()                                    # HOST2_CAP_THREAD: the count only on the thread
        self.drive, self.damp = None, 0.0
        self.rub, self.most, self.r = False, 0.0, r_m                          # HOST2_CAP_STAYS: its friction is on; the drive's own limit
        self.rest, self.stiff = None, 0.0                            # HOST2_CAP_STAYS=2: the angle the let-go cap keeps (deg against its vessel); the spring that keeps it
        self.theta, self.back, self.z = None, 0.0, None              # the hand's angle in the last step of this grip; rad turned back since; height at which the thread holds it

    def step(self):
        s, e = self.sem, self.e
        if self.counts and self.ch.closed and not bool(s.on[e]) and bool(s._last_held[e]) and up_m(s, e) >= self.lim:
            import torch

            with torch.inference_mode():
                h = s._last_held.clone()                    # the lab keeps one tensor for "gripped" and "gripped in the step before": only the second changes
                h[e] = False
                s._last_held = h
            self.skipped += 1
        out = self.prev()
        now = float(self.ch.turn_rad) if not _TT.on() and self.ch.closed and not bool(s.on[e]) and float(s.twist[e]) < 0.0 else None
        if now is None:
            self.back = self.back if not bool(s.on[e]) and float(s.twist[e]) < 0.0 else 0.0
        elif self.theta is not None:
            self.back = max(0.0, self.back + now - self.theta)
        self.theta = now
        return out

    def hold(self, eng, rest):
        """The lab's (engaged, height) of the thread joint before a physics step, with a caught cap kept in the hand too."""
        import torch

        s, e = self.sem, self.e
        if bool(s.on[e]) or bool(s._blocked[e]) or -float(s.twist[e]) - self.back < math.radians(CATCH_DEG) - 1e-4:
            self.z = None
            return eng, rest
        z = float(rest[e])
        if self.z is None:
            if bool(eng[e]):                                 # no hand has it: the lab's own joint does
                self.z = z
                return eng, rest
            up, side, tilt = line(s, e)
            if up >= self.lim or side > LINE_M or tilt > LINE_DEG:
                return eng, rest
            self.z = max(up, z)
        else:
            self.z = max(z, self.z - DOWN_M_S * float(self.ch.dt))
        with torch.inference_mode():
            eng, rest = eng.clone(), rest.clone()
            eng[e], rest[e] = True, self.z
            s._eb_thr_eng = eng.clone()
        return eng, rest


    def rubs(self, eng) -> None:
        """HOST2_CAP_STAYS, before a physics step: friction in the thread's joint while it has the cap and no hand grips it (in a grip the turn is the hand's)"""
        s, e = self.sem, self.e
        want = bool(eng[e]) and not self.ch.closed and not bool(s.on[e])
        if want is self.rub:
            if want and self.rest is not None:
                self._follow()
            if want:                                                # the lab wrote the cap's pose and set its joint anew with it (phys1214_caprest.sync): once more
                self.again()
            return
        if want:
            from pxr import UsdPhysics

            d = UsdPhysics.DriveAPI(sys.modules[_CLAMPS]._cap_joint_prim(s, e), "angular")
            if not d or not d.GetMaxForceAttr():                  # a cap without the lab's own friction drive: as before
                return
            t = rub_nm(self.r)
            self.drive, self.most = d, float(d.GetMaxForceAttr().Get())
            d.GetMaxForceAttr().Set(t)
            if by_angle(self.r) and d.GetStiffnessAttr():
                d.GetTargetPositionAttr().Set(0.0)
                self._latch(self._angle())
                d.GetStiffnessAttr().Set(t / WIND_DEG)            # (angular drives are per degree)
                self.stiff = d.GetStiffnessAttr().Get()
                self.damp = d.GetDampingAttr().Get()              # as it is: 0 after a grip
            else:
                d.GetDampingAttr().Set(t / SLIP_RAD_S * math.pi / 180.0)
                self.damp = d.GetDampingAttr().Get()              # as the stage keeps it (single precision)
        else:
            if self.rest is not None:
                self.drive.GetStiffnessAttr().Set(0.0)
                self.rest = None
            self.drive.GetDampingAttr().Set(0.0)
            self.drive.GetMaxForceAttr().Set(self.most)
        self.rub = want

    def again(self) -> None:
        """What rubs() set, once more where the lab has taken it off (phys1214_caprest.sync does for every cap whose pose was written since the last physics step)"""
        if self.rest is not None and self.drive.GetStiffnessAttr().Get() != self.stiff:
            self.drive.GetStiffnessAttr().Set(self.stiff)
        if self.drive.GetDampingAttr().Get() != self.damp:
            self.drive.GetDampingAttr().Set(self.damp)

    def _angle(self) -> float:
        return float(sys.modules[_CLAMPS]._cap_joint_angle_deg(self.sem, self.e))

    def _latch(self, deg: float) -> None:
        """This angle is the spring's zero (as phys1214_caprest._latch: the joint's own frame is turned, the target stays 0, no +-180 deg to cross)"""
        from pxr import Gf, UsdPhysics

        h = math.radians(deg) / 2.0
        UsdPhysics.Joint(sys.modules[_CLAMPS]._cap_joint_prim(self.sem, self.e)).GetLocalRot0Attr().Set(Gf.Quatf(math.cos(h), 0.0, 0.0, math.sin(h)))
        self.rest = deg

    def _follow(self) -> None:
        """Pushed round by more than its friction the cap turns on, and the angle it keeps goes with it."""
        off = (self._angle() - self.rest + 180.0) % 360.0 - 180.0
        if abs(off) > 2.0 * WIND_DEG:                             # (half of it is the thread's give; a new zero for every step of a slip would write the joint 120 times a second)
            self._latch((self.rest + off - math.copysign(WIND_DEG, off) + 180.0) % 360.0 - 180.0)


def rub_nm(r_m: float) -> float:
    """N m up to which the cap stands: the push of RUBS at the rim of a thread of this radius"""
    return next(f for r, f in RUBS if r_m <= r) * r_m


def install(inner, caps, e: int) -> list:
    """caps: [(ScrewCap, CapHand)] of the open verb, after every other wrapper of their step"""
    from . import cell_lid as _LD

    rows = []
    for sem, ch in caps:
        if _LD.of(sem) is not None:
            continue
        cap = str(sem.cfg.cap)
        n = cap[:-4] if cap.endswith("_cap") else cap
        _RT.prepare(inner, n, sem)                                # HOST2_CAP_REAL_THREAD: this closure's own thread start (nothing without it)
        r = Row(sem, ch, e, limit_m(inner, n, sem.cfg), _mouth_m(inner, n))
        sem.step = r.step
        rows.append(r)
    C = sys.modules.get(_CLAMPS)
    if (holds() or stays() or _RT.on()) and rows and hasattr(C, "_thread_engaged"):
        _HELD.clear()
        _HELD.update({id(r.sem): r for r in rows})
        if getattr(C._thread_engaged, "_cap_thread", None) is None:
            lab = C._thread_engaged

            def engaged(sem):
                r, got = _HELD.get(id(sem)), lab(sem)
                if r is None:
                    return got
                if _RT.on() and id(sem) in _RT._ROWS:               # the one rule of HOST2_CAP_REAL_THREAD: the thread's hold from the first engagement, with the open hand's friction
                    got = _RT.hold(r, *got)
                    r.rubs(got[0])
                    return got
                got = r.hold(*got) if holds() else got
                if stays():
                    r.rubs(got[0])
                return got

            engaged._cap_thread = lab
            C._thread_engaged = engaged
        CR = getattr(C, "_CAPREST", None)
        if by_angle() and CR is not None and getattr(CR.sync, "_cap_thread", None) is None:      # it runs after _thread_engaged and before the physics step
            sync_lab = CR.sync

            def sync(*a, **k):
                out = sync_lab(*a, **k)
                for r in _HELD.values():
                    if r.rub:
                        r.again()
                return out

            sync._cap_thread = sync_lab
            CR.sync = sync
    return rows


def uninstall(rows) -> None:
    """before the other wrappers are taken off"""
    C = sys.modules.get(_CLAMPS)
    lab = getattr(getattr(C, "_thread_engaged", None), "_cap_thread", None)
    if lab is not None:
        C._thread_engaged = lab
    CR = getattr(C, "_CAPREST", None)
    if getattr(getattr(CR, "sync", None), "_cap_thread", None) is not None:
        CR.__dict__.pop("sync", None)                            # the class's own again
    _HELD.clear()
    for r in rows or []:
        _RT.restore(r.sem)
        if r.rub:
            r.rubs({r.e: False})
        if r.had is _MISSING:
            r.sem.__dict__.pop("step", None)
        else:
            r.sem.step = r.had
