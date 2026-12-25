"""The lid of the 10 mm quartz cells as a body of its own.  Setting HOST2_CELL_LID=1; default 0 = the cells as shipped
(no lid body, "uncap" / "recap" of a cell done by nobody).

The real part.  Hellma macro cell 100-QS, 10 mm, art. 100-10-40 (45 x 12.5 x 12.5 mm outside, inner width 9.5 mm, floor 1.5 mm, 3500 uL) is closed by a REBATED
LID, not by a ground stopper: Hellma's cell catalogue lists the macro cells "mit Falzdeckel oder Stopfen aus PTFE" and, under "Deckel, Stopfen, Sonstiges", the lid
010.010 "PTFE-Deckel, 10 mm", art. 010-001-10-VE10-72, "fuer Kuevettenmodelle mit 10 mm Schichtdicke"; the ground stoppers 011.001 / 011.002 (NS 5 / NS 7) are for
the cell types 110, 111, 114 ... only (Hellma Analytics, Produktkatalog Kuevetten, DE; pages "Makro-Kuevetten" and "Zubehoer").  A rebated lid lies on the rim with
its rebate in the bore: nothing but its weight holds it, the rebate keeps it from sliding off sideways.  No pull-off force is given by the maker and none exists
beyond the weight (1.9 g = 0.019 N); the 1.5 N of the first plan was an estimate for a ground stopper, which this cell does not have.
Sizes of the lid: the catalogue gives none.  The body is the library's lid of the sister cell 101-QS (labware.hellma_101_10_40_fluorescence_cell__lid, lid.usda:
plate 12.5 x 12.5 x 2 mm over the rim, rebate 6 mm into the bore, 1.865 g, seat z 0.039 m in the cell's frame): the plate's outline is the cell's outside, the
heights and the mass are the library's own and UNSOURCED.

What the lab had wrong: the catalogue row of the 100-QS cell says "PTFE lid" and the text world has the cells closed, but the cell had no lid body, so a hand
could neither take one off nor put one on.

What is built (in memory and on the live stage; no file of the build or of the library changes):
  1. `index`: the 100-QS row gets the lid as its cap body (cap_asset, cap_seat_m) and gives its mass to it (8.243 g -> 6.378 g, as the 101 row).  The build then
     makes `<cell>_cap` as for every capped container.
  2. `author`: the build holds a seated cap by a revolute joint about the container's axis (a thread: no separation, free turn; clamps._author_cap_joint).  A lid
     has no thread.  For this lid the joint is PRISMATIC along the cell's axis, lower stop 0 (the plate on the rim), free travel TRAVEL_M upward, no drive, no
     friction: the bore guiding the rebate.  It is on exactly while the rule says the lid is on (the build's own sync), so whatever raises the lid raises it.
  3. `lid_step`: the rule of this lid in place of the thread count (caps.ScrewCap.step).  It READS where the lid is and names no hand:
       on  -> off  when the lid's seat point is LIFT_OFF_M (the rebate's depth) or more above the seat: the rebate is out of the bore;
       off -> on   when the lid is back in the bore: within PLAY_M of the axis, at most SEAT_AGAIN_M above the seat, tilted less than TILT_DEG.
     Everything else of the lab's cap handling stays the lab's: which hand grips a cap (session.CapHand), the carry of a gripped loose cap (cap_hold), the cap /
     container contact that is off while the cap is on and on once it is clear (clamps.cap_filter_step), the helper's open / close, the judge's reads.
The judge of uncap / recap is unchanged (rua/skills/uncap/judge.py, recap/judge.py): it reads `on`, `opened`, `closed` of this rule as of every cap's.
Lengths in m.  The pure parts (rows, lid_state) are tested without a simulator: rua/tests/test_cell_lid_1223.py."""
from __future__ import annotations

import math
import os

ENV = "HOST2_CELL_LID"
CELL = "labware.hellma_100_10_40_quartz_cuvette"
LID = "labware.hellma_101_10_40_fluorescence_cell__lid"
LID_USD = "hellma_101_10_40_fluorescence_cell/lid.usd"            # .usd / .usda
SEAT_M = (0.0, 0.0, 0.039)        # the lid's origin (the underside of its rebate) in the cell's frame when it lies on the rim (the 101 row's lid_seat_m)
REBATE_M = 0.006                  # how deep the rebate goes into the bore (lid.usda, collider c000)
LID_KG = 0.001865                 # lid.usda
LIFT_OFF_M = REBATE_M             # raised this far the rebate is out of the bore: off
SEAT_AGAIN_M = 0.001              # seated again: its underside at most this far over its place on the rim ('seated within 1 mm, rebate in the bore')
PLAY_M = 0.001                    # ... and this near the cell's axis (the bore is 4.5 mm wide as collided, the rebate 3.5 mm: 0.5 mm of play a side)
TILT_DEG = 10.0
TRAVEL_M = 0.012                  # the guide's free travel: past LIFT_OFF_M, so the lid is let go before it meets a stop
DONE: dict = {"rows": 0, "joints": [], "rules": []}
_NOW: dict = {"usd": None}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ---------------------------------------------------------------- pure (tested without a simulator)
def rows(d: dict) -> bool:
    """The 100-QS row of one copy of the labware index with its lid as cap body.  -> changed."""
    e, lid = d.get(CELL), d.get(LID)
    if not isinstance(e, dict) or not isinstance(lid, dict) or e.get("cap_asset"):
        return False
    e["cap_asset"] = LID
    e["cap_seat_m"] = list(SEAT_M)
    e["closure"] = {"type": "lift_off_lid", "lift_off_m": LIFT_OFF_M, "maker_part": "Hellma 010.010 PTFE-Deckel, 10 mm (art. 010-001-10-VE10-72)"}
    e["mass_kg"] = round(float(e["mass_kg"]) - float(lid.get("mass_kg", LID_KG)), 6)
    e["assumptions"] = list(e.get("assumptions") or []) + [
        "HOST2_CELL_LID (rua/host2/cell_lid.py): the PTFE lid as cap body (the 101 cell's lid asset); the body's mass less the lid's"]
    return True


def lid_state(on_: bool, blocked: bool, along: float, across: float, tilt_deg: float) -> tuple:
    """One step of the lid's rule for one lid.  along / across: its seat point above / beside the seat along / across the cell's axis; blocked: taken off
    and not yet out of the bore's zone (or opened by the lab's own setting).  -> (on, blocked, came off now, went on now).  Pure."""
    off_now = bool(on_) and along >= LIFT_OFF_M
    if off_now:
        on_, blocked = False, True
    zone = across < PLAY_M and -0.005 < along < LIFT_OFF_M and tilt_deg < TILT_DEG
    blocked = bool(blocked) and zone
    on_now = (not on_) and (not blocked) and zone and along <= SEAT_AGAIN_M and along > -0.002
    return (True if on_now else bool(on_)), blocked, off_now, on_now


def progress(along: float) -> float:
    """0 .. 1: how far the rebate is out of the bore."""
    return max(0.0, min(1.0, float(along) / LIFT_OFF_M))


def is_lid_usd(path) -> bool:
    return LID_USD in str(path or "")


# ---------------------------------------------------------------- the library rows of this process
def index() -> dict:
    """`rows` in every loaded copy of the labware index (as rua/host2/paper.py: the list of copies), and `author` put before the build's cap joint.  Once per
    process, before a scene is planned."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    n, said = 0, []
    for name, get in (("json", lambda: X._json("chemsim_labware/labware_index.json")), ("crosswalk", X.labware_index)):
        try:
            n += int(rows(get()))
        except Exception as e:  # noqa: BLE001
            said.append(f"{name}: {type(e).__name__}: {e}")
    try:
        from matterix_tasks.chemlab_embodied import seat_on as SO

        for m in list(getattr(SO, "_MERGED", {}).values()):
            n += int(rows(m))
    except Exception as e:  # noqa: BLE001
        said.append(f"seat_on: {type(e).__name__}: {e}")
    try:
        from matterix_assets.equipment import chemsim_slots as CS
        from matterix_assets.labware import inventory_labware as IL
        from matterix_assets.layout import inventory as INV

        n += int(rows(CS._load(CS.CHEMSIM_LABWARE_INDEX_PATH))) + int(rows(IL._index(os.path.join(IL.CHEMSIM_LABWARE_DIR, "labware_index.json"))))
        f0 = INV.chemsim_labware_index
        if not getattr(f0, "_cell_lid", False):
            def chemsim_labware_index(_f=f0):
                d = _f()
                rows(d)
                return d

            chemsim_labware_index._cell_lid = True
            INV.chemsim_labware_index = chemsim_labware_index
    except Exception as e:  # noqa: BLE001 - no Isaac side in this process (the driver, a test)
        said.append(f"assets: {type(e).__name__}: {e}")
    try:
        from matterix_assets.equipment import chemsim_slots as CS

        for f in (getattr(CS, "labware_spec", None),):                 # a spec parsed before the rows changed would keep the cell without its lid
            if f is not None and hasattr(f, "cache_clear"):
                f.cache_clear()
    except Exception as e:  # noqa: BLE001
        said.append(f"spec cache: {type(e).__name__}: {e}")
    DONE["rows"] += n
    return {"rows": n, "joint": guide(), **({"not": said} if said else {})}


# ---------------------------------------------------------------- the guide (the build's cap joint, for this lid)
def author(stage, cap_path: str, cont_path: str, seat, enabled: bool) -> str:
    """The lid's guide on the stage: a prismatic joint cell -> lid along the cell's axis at the seat, stop at 0, free up to TRAVEL_M, no drive."""
    from matterix_tasks.chemlab_embodied import clamps as CL
    from pxr import Gf, Sdf, UsdPhysics

    b0, b1 = CL._rigid_body_path(stage, cont_path), CL._rigid_body_path(stage, cap_path)
    j = UsdPhysics.PrismaticJoint.Define(stage, f"{cap_path}/{CL.CAP_JOINT_NAME}")
    j.CreateBody0Rel().SetTargets([Sdf.Path(b0)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(b1)])
    j.CreateAxisAttr("Z")
    j.CreateLocalPos0Attr(Gf.Vec3f(float(seat[0]), float(seat[1]), float(seat[2])))
    j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    j.CreateLowerLimitAttr(0.0)
    j.CreateUpperLimitAttr(float(TRAVEL_M))
    j.CreateCollisionEnabledAttr(False)
    j.CreateJointEnabledAttr(bool(enabled))
    j.CreateExcludeFromArticulationAttr(True)
    DONE["joints"].append(str(j.GetPath()))
    return str(j.GetPath())


def guide() -> bool:
    """`author` in place of the build's thread joint for a cap spawned from the lid's file, once per process.  The build's spawn of a filtered cap
    (clamps._filtered_spawn) knows the file; its joint authoring (clamps._author_cap_joint) only the paths: the first tells the second."""
    from matterix_tasks.chemlab_embodied import clamps as CL

    if getattr(CL._author_cap_joint, "_cell_lid", False):
        return False
    a0, f0 = CL._author_cap_joint, CL._filtered_spawn

    def _author_cap_joint(stage, cap_path, cont_path, seat, enabled, hold=(), _o=a0):
        if is_lid_usd(_NOW["usd"]):
            return author(stage, cap_path, cont_path, seat, enabled)
        return _o(stage, cap_path, cont_path, seat, enabled, hold)

    def _filtered_spawn(orig, suffix, *a, _o=f0, **k):
        sp = _o(orig, suffix, *a, **k)

        def spawn(prim_path, cfg, *aa, **kk):
            _NOW["usd"] = getattr(cfg, "usd_path", None)
            try:
                return sp(prim_path, cfg, *aa, **kk)
            finally:
                _NOW["usd"] = None

        spawn.__name__ = getattr(sp, "__name__", "spawn")
        return spawn

    _author_cap_joint._cell_lid = True
    CL._author_cap_joint, CL._filtered_spawn = _author_cap_joint, _filtered_spawn
    return True


# ---------------------------------------------------------------- the rule
def _t(v):
    return v.torch if hasattr(v, "torch") else v


def lid_step(self):
    """The lid's rule, once per env step, in place of caps.ScrewCap.step (module doc, 3).  The hand's grip on the lid is read exactly as the lab's cap rule reads
    it (the same expressions: the carry of a loose cap and the facts use it); it decides nothing here."""
    import torch
    from isaaclab.utils.math import quat_apply

    if self._cap is None:
        return
    n, dev = self.env.num_envs, self.env.device
    seat_p, seat_q = self.seat_pose_w()
    z = torch.tensor([0.0, 0.0, 1.0], device=dev).unsqueeze(0).expand(n, -1)
    axis = quat_apply(seat_q, z)
    cap_p = _t(self._cap.data.root_link_pos_w).to(torch.float32)
    cap_q = _t(self._cap.data.root_link_quat_w).to(torch.float32)
    cap_axis = quat_apply(cap_q, z)
    held = torch.zeros((n,), dtype=torch.bool, device=dev)
    if self._ee is not None:
        ee_p = _t(self._ee.data.target_pos_w)[:, 0, :].to(torch.float32)
        closed = torch.ones((n,), dtype=torch.bool, device=dev)
        if self._grip_ids is not None:
            closed = _t(self._robot.data.joint_pos)[:, self._grip_ids].to(torch.float32).sum(-1) < self.cfg.gripper_closed_m
        dg = cap_p + cap_axis * self.cfg.cap_grasp_m - ee_p
        if self.cfg.grasp_radial_m is not None:
            ax_d = (dg * cap_axis).sum(-1)
            near = (ax_d.abs() < self.cfg.grasp_radius_m) & ((dg - ax_d.unsqueeze(1) * cap_axis).norm(dim=-1) < self.cfg.grasp_radial_m)
        else:
            near = dg.norm(dim=-1) < self.cfg.grasp_radius_m
        self._grip = torch.where(closed & ~self._was_closed, near, self._grip) & closed
        self._was_closed = closed
        held = self._grip
    self._last_held = held
    self.held = held
    on_l, bl_l = [bool(v) for v in self.on.tolist()], [bool(v) for v in self._blocked.tolist()]         # new tensors below, nothing in place: the rule runs in and out of inference mode
    for e, act in list(self._api.items()):                    # the lab's own setting (the helper): open = off wherever the lid is, close = on (the helper has set it on the rim)
        if act == "open":
            on_l[e], bl_l[e] = False, True
        elif act == "close":
            on_l[e], bl_l[e] = True, False
    self._api.clear()
    d = cap_p - seat_p
    along = (d * axis).sum(-1)
    across = (d - along.unsqueeze(1) * axis).norm(dim=-1)
    tilt = torch.rad2deg(torch.acos(torch.clamp((cap_axis * axis).sum(-1), -1.0, 1.0)))
    al, ac, ti, went_off, went_on = along.tolist(), across.tolist(), tilt.tolist(), [0] * n, [0] * n
    for e in range(n):
        on_l[e], bl_l[e], off_now, on_now = lid_state(on_l[e], bl_l[e], float(al[e]), float(ac[e]), float(ti[e]))
        went_off[e], went_on[e] = int(off_now), int(on_now)
        if off_now:
            print(f"[host2] cell lid: env {e}: '{self.cfg.cap}' is off its cell (raised {1e3 * float(al[e]):.1f} mm)", flush=True)
        if on_now:
            print(f"[host2] cell lid: env {e}: '{self.cfg.cap}' is on its cell again ({1e3 * float(al[e]):.1f} mm over the seat, {1e3 * float(ac[e]):.1f} mm off the axis)", flush=True)
    self.on = torch.tensor(on_l, dtype=torch.bool, device=dev)
    self._blocked = torch.tensor(bl_l, dtype=torch.bool, device=dev)
    if any(went_off):
        self.opened = self.opened + torch.tensor(went_off, dtype=torch.long, device=dev)
    if any(went_on):
        self.closed = self.closed + torch.tensor(went_on, dtype=torch.long, device=dev)
    # what the readers of a cap's count get (reward: counted / needed; outcomes): the share of the rebate that is out of the bore, on the rule's own scale
    self.twist = torch.where(self.on, torch.clamp(along / LIFT_OFF_M, 0.0, 1.0) * float(self.cfg.unscrew_rad), torch.zeros_like(self.twist))
    self.__dict__["_cell_lid_now"] = {"along_m": along, "across_m": across, "tilt_deg": tilt}


def rule(env) -> list:
    """`lid_step` as the step of every cap rule whose cap body is this lid, and the rule's zone = the bore.  Before the fast paths wrap the caps' steps."""
    import types

    from rua.host2 import scene as _SC

    out = []
    for sem in _SC.semantics_of(env, "ScrewCap"):
        cap = getattr(sem, "_cap", None)
        if cap is None or sem.__dict__.get("_cell_lid") or not is_lid_usd(getattr(getattr(getattr(cap, "cfg", None), "spawn", None), "usd_path", None)):
            continue
        c = sem.cfg
        c.capture_radial_m, c.capture_axial_m, c.capture_tilt_rad, c.thread_start_m, c.thread_torque_nm = PLAY_M, LIFT_OFF_M, math.radians(TILT_DEG), 0.0, None
        sem.__dict__["_cell_lid"] = {"lift_off_m": LIFT_OFF_M, "seat_again_m": SEAT_AGAIN_M, "play_m": PLAY_M, "tilt_deg": TILT_DEG, "lid_kg": LID_KG}
        sem.step = types.MethodType(lid_step, sem)
        out.append(str(c.cap))
    DONE["rules"] = out
    return out


def of(pr) -> dict | None:
    """The lid's numbers when pr is a lid's rule, else None (facts, outcomes)."""
    return getattr(pr, "__dict__", {}).get("_cell_lid") if pr is not None else None


# ---------------------------------------------------------------- what the model is told (facts only; the words the rule itself uses)
def fact_lines(sess, d, pr, cls) -> list:
    """The lid's lines of an uncap / recap step in place of a thread's (rua/skills/_facts.py thread_lines): what holds the lid, when the lab reads it as off / on.
    d: the step's own container as _facts.item has it (p, axis, n, cap{on, ..}).  The first line begins 'Thread: none' (the session adds a thread rule's numbers
    to cap facts that do not speak of the thread)."""
    import numpy as np

    from rua.isaac import observe as OB
    from rua.skills import _facts as AF

    e = int(getattr(sess.inner, "env_index", 0))
    now = pr.__dict__.get("_cell_lid_now")
    up = max(0.0, float(now["along_m"][e])) if now else 0.0
    L = []
    if d["cap"]["on"]:
        L.append(f"Thread: none. The cap of this cell is a lid: it lies on the rim with a {1e3 * REBATE_M:.0f} mm rebate in the cell's mouth, only its weight ({1e3 * LID_KG:.1f} g) holds it "
                 f"there, and the mouth lets it go only straight up along the cell's axis. The lab reads it as off once it is {1e3 * LIFT_OFF_M:.0f} mm above its place "
                 f"({1e3 * up:.1f} mm now); off, it is a loose body that nothing guides or holds. Outcomes show it as lid raised.")
    if cls == "recap" or not d["cap"]["on"]:
        q = sess.inner.pose(d["n"])[1]
        s_w = d["p"] + OB.qmat([float(x) for x in q]) @ np.asarray([float(x) for x in pr.cfg.seat_pos])
        L.append(("" if L else "Thread: none. The cap of this cell is a lid with a rebate that goes into the cell's mouth; only its weight holds it. ")
                 + f"The lab reads the lid as on when its rebate is back in the mouth: its underside within {1e3 * PLAY_M:.1f} mm of the axis through {AF.at(sess, s_w)} (its place when on), "
                 f"at most {1e3 * SEAT_AGAIN_M:.0f} mm above that place, tilted less than {TILT_DEG:.0f} deg.")
    return L


def outcome(pr, e: int) -> dict:
    """What a robot call's outcome says of the step's own lid (rua/skills/uncap/scene.py outcome_count, for a lid)."""
    now, on_ = pr.__dict__.get("_cell_lid_now"), bool(pr.on[e])
    held = getattr(pr, "held", None)
    out = {"cap_gripped": None if held is None else bool(held[e]), "cap_on": on_, "lid_off_at_mm": round(1e3 * LIFT_OFF_M, 1)}
    if now is not None:
        out["lid_raised_mm"] = math.floor(1e4 * max(0.0, float(now["along_m"][e]))) / 10.0 if on_ else None        # floored: 5.96 mm is not "6.0 of 6"
    return out


def of_item(sess, d):
    """The lid rule's numbers when the item d (rua/skills/_facts.item) is a cell with such a lid, else None.  Never raises."""
    try:
        return of(sess.inner.P(f"{d['n']}/ScrewCap")) if on() else None
    except Exception:  # noqa: BLE001 - an item without a cap, a scene without this rule
        return None


def plate(sess, d) -> tuple | None:
    """HOST2_LID_TRUE=1, default 0: (how wide, how thick) the plate of a lid that lies on its cell is: all of it a hand can touch.  None: the setting is off, no lid, or it is off its cell.
    Why: the facts gave a cuvette's lid as "18 mm across, 8 mm tall", the circle round the 12.5 mm square and the rebate that is inside the cell; the heights they named for tip and nip (0.952, 0.948)
    put the thumb on the glass, 4 to 6 mm under the plate: of 18 tries at the three cells in run4 and run5 one came open, in none was the cause a miss of the named place."""
    c, fp = d.get("cap"), (d.get("spec") or {}).get("footprint_m")
    if os.environ.get("HOST2_LID_TRUE", "0") != "1" or not c or not c["on"] or not fp or of_item(sess, d) is None:
        return None
    return max(float(fp[0]), float(fp[1])), float(c["h"]) - REBATE_M


def plate_line(sess, d, pl) -> str:
    from rua.skills import _facts as F
    c = d["cap"]
    hi, ax = F.at(sess, c["hi"]), c["axis"]
    mid = F.at(sess, [float(c["hi"][i]) - 0.5 * pl[1] * float(ax[i]) for i in range(3)])
    return (f"Its cap: a lid, a square plate {1e3 * pl[0]:.1f} x {1e3 * pl[0]:.1f} mm and {1e3 * pl[1]:.0f} mm thick, centred at {mid} (z {hi[2] - pl[1]:.3f} to {hi[2]:.3f}); it lies loose on the cell's rim, "
            f"level with the glass on all four sides, and {1e3 * REBATE_M:.0f} mm more of it are inside the cell.")


def cap_words(lid, on_) -> str:
    """How the cap line ends for a lid (the plate is 2 mm of the 8: the rest is the rebate, inside the cell while it is on)."""
    return (f"a loose lid that lies on the cell's rim, its lower {1e3 * REBATE_M:.0f} mm inside the cell." if on_ else "a loose lid, off its cell.")
