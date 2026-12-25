"""panel keys that no fingertip can bring home, repaired from the maker's papers.  HOST2_ALICAT_FIX (default 0 = nothing, the scene exactly as it
was; 1 = on).  The same switch puts the Alicat of lab 3 on a laboratory jack in place of the shop-made stand (rua/host2/gas_cage.py JACK).

Alicat MC (alicat_mc_1slpm_rev6).  What the maker shows: the operating manual (DOC-MANUAL-MC, rev. 4 of 2021-05-25) draws the front as one flat printed face with
the six softkeys and the logo marked on it (p. 5, "Softkey Controls", "Light Switch") and writes under the photo of p. 6 "Note the button behind the logo": the
switches sit BEHIND a flat overlay, a membrane keypad.  A finger presses such a key through the overlay; nothing stands proud and nothing is recessed.
What the build's model has: each key is a rigid cap flush in a rigid faceplate opening of 13.4 x 6.3 mm with 1.5 mm of travel behind it
(matterix_assets chemsim_articulated.alicat_key_seats: "the depth behind the keys is an assumption (no drawing of the keypad's inside)"), on a 400 N/m spring
(0.6 N at the end).  The panel counts a key as down from half its travel (PanelInput: 0.75 mm).  Measured with the Dex3-1 fingertip (a record of the project
press_alicat_sk_br_k52.json: ten ways, 11 to 26 N at the tip): the key goes 0.51 to 0.63 mm, then the round fingertip stands on the faceplate round the opening.
A person's fingertip (15 to 20 mm wide) is no narrower, so the 1.5 mm is what is wrong, not the finger.

The repair: the travel and the force of the dome switches that sit under such overlays: C&K ED series (data sheet ckswitches.com/media/1336/ed.pdf): travel
0.3 mm +/- 0.15, operating force 2.4 N +/- 25 %.  Which switch Alicat fits is not published; this is the common part of that kind, and the value is stated as
such.  Here: travel 0.3 mm, and a spring that reaches 2.4 N at the end of it (8000 N/m; the dome's snap is not modelled).  The panel's rule (down from half
the travel) and the judge are not touched: half of 0.3 mm now.  Measured by hand with these two values set in a running lab 3 (default press, force_n 5):
the key goes home (travel 1.0 of 1.0, 5 to 7 N at the tip), judge OK.

Three places, so that every reader of the travel sees the same number:
  * index():   the joint rows of the build's articulation table in this process, both loaded copies (the panel map's copy is the one
               gestures._press_targets reads: the step's facts "it moves 0.3 mm" and the depth of the build's own press gesture); nothing on disk changes;
  * on_spawn:  the key joints' upper limit on the stage, before physics starts;
  * apply:     the spring of the key joints in the instrument's actuator group.
"""
from __future__ import annotations

import os

ENV = "HOST2_ALICAT_FIX"
# {instrument: (joint name stem, travel m, force N at the end of the travel)}
KEYS = {"alicat_mc_1slpm_rev6": ("btn_control_pad_", 0.0003, 2.4)}
DONE = {}


def on() -> bool:
    return os.environ.get(ENV, "0").strip() not in ("", "0")


def _mine(iid, name) -> bool:
    return str(name).startswith(KEYS[iid][0])


def stiffness(iid) -> float:
    _, travel, force = KEYS[iid]
    return float(force) / float(travel)


def travel_rows(iid, joints) -> dict:
    """The key rows of an instrument's joint table: upper = lower + travel (the table's own value kept beside it).  -> {joint: upper}.  Idempotent."""
    out, travel = {}, KEYS[iid][1]
    for j in joints or []:
        if _mine(iid, j.get("name")) and j.get("type") == "prismatic":
            lo = float(j.get("lower") or 0.0)
            if abs(float(j.get("upper") or 0.0) - (lo + travel)) > 1e-9:
                j["upper_table"] = j.get("upper")
                j["upper"] = lo + travel
            out[j["name"]] = j["upper"]
    return out


def table_rows(joints) -> None:
    """The rows as the table had them (tests)."""
    for j in joints or []:
        if "upper_table" in j:
            j["upper"] = j.pop("upper_table")


def index() -> dict:
    """The travel in the joint rows of the build's two loaded copies of the articulation table in this process, before a scene is planned: the one the
    instrument's cfg is made from (chemsim_articulated) and the one the panel map reads (chemsim_panel: gestures._press_targets, so the step's facts say
    "it moves 0.3 mm" and the build's own press gesture goes that deep)."""
    from matterix_assets.equipment import chemsim_articulated as CA
    from matterix_tasks.chemlab_embodied import gestures as G

    out = {}
    cp = G.panel_module()
    for iid in KEYS:
        tid = "instrument." + iid
        out[iid] = travel_rows(iid, (CA.articulation_entry(tid) or {}).get("joints"))
        out[iid + ": panel map rows"] = len(travel_rows(iid, cp._joints(tid) if hasattr(cp, "_joints") else []))
        try:                                                     # (a readout only: what the press rule's map now says)
            out[iid + ": press targets"] = sorted({round(float(t.get("travel") or 0.0), 6) for t in (G._press_targets(iid) or {}).values()
                                                  if isinstance(t, dict) and _mine(iid, t.get("joint") or "")})
        except Exception as exc:  # noqa: BLE001
            out[iid + ": press targets"] = f"not read: {exc!r}"[:160]
    return out


def limits(stage, root: str, iid: str) -> dict:
    """The key joints under root: upper limit = lower + travel.  -> {joint: (before, after)}"""
    from pxr import Usd, UsdPhysics

    out, travel = {}, KEYS[iid][1]
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.IsA(UsdPhysics.PrismaticJoint) and _mine(iid, p.GetName()):
            j = UsdPhysics.PrismaticJoint(p)
            lo, up = float(j.GetLowerLimitAttr().Get() or 0.0), j.GetUpperLimitAttr().Get()
            j.CreateUpperLimitAttr().Set(lo + travel)
            out[p.GetName()] = (None if up is None else round(float(up), 6), round(lo + travel, 6))
    return out


def springs(cfg, iid: str) -> dict:
    """The actuator groups of the instrument's cfg that hold only its keys: the spring that reaches the switch's force at the end of the travel."""
    out = {}
    for name, a in (getattr(cfg, "actuators", None) or {}).items():
        names = list(getattr(a, "joint_names_expr", None) or [])
        if names and all(_mine(iid, n) for n in names) and float(getattr(a, "stiffness", 0.0) or 0.0) > 0.0:
            out[name] = (float(a.stiffness), stiffness(iid))
            a.stiffness = stiffness(iid)
    return out


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart)."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def apply(built):
        n = {}
        for name, cfg in (getattr(built, "articulated_assets", None) or {}).items():
            for iid in KEYS:
                if iid in str(name) or iid in str(getattr(getattr(cfg, "spawn", None), "usd_path", "")):
                    n[str(name)] = springs(cfg, iid)
        print(f"[host2] key repair: springs (N/m before, after): {n}", flush=True)
        return n

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            for iid in KEYS:
                if iid in str(root).rsplit("/", 1)[-1] or any(iid in str(t) for t in (tags or ())):
                    DONE[str(root)] = limits(stage, str(root), iid)
                    print(f"[host2] key repair: {iid}: travel (m before, after): {DONE[str(root)]}", flush=True)
