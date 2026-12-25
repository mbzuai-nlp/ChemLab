"""The room scene's answer to the lab-task session (rua/host2/labtask/scene_port.PORT; interface: checks/room/TASK_SIDE_NEEDS.md).

open(task, start)   the room scene is built through the host's own reset at a CARRIER task's first step (HOST2_ROOM_CARRIER, an index
                    step whose build scene carries the room's units this lab needs: default l4_reaction_monitor_gc_1/1/base, the build twin of the GC-ester task - hood,
                    the storage cabinets, fridge, gas cabinet); the build's scene is placed into the room (room/place.py) and the body
                    swapped in at the start station (HOST2_ROOM_START is set from `start`).  The carrier's gold stays held at its call 1
                    for the whole lab-task episode (nothing of it runs) and is released at close().
session(row, dir)   one verb's TwoHandSession on the live scene (as verb_host's whole-task sessions: the body kept between verbs)
station_ids()       the room's stations (and the chemlab zone names, aliases of the zone-pads stations)
body_of(name)       the scene body of a chemlab name: a build scene entry when the build hosts it, else the room's own stage body
readout(names)      physical facts now; build-hosted items through the build's own where() / held / cap read-out; room-only items
                    through the room's own free-body view (l6_runtime's) against the room's inventory placement; storage doors and the
                    hood sash from their articulation joints
Nothing here names a robot.  Not served (raises / 'missing'): what neither the build scene nor the room has as a body (e.g. a cylinder
valve, which no asset models as a joint).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

CARRIER = "HOST2_ROOM_CARRIER"
CARRIER_DEFAULT = "l4_reaction_monitor_gc_1/1/base"
OPEN_RAD = 0.10          # a door / sash joint counts as open beyond this (rad or m): a reporting threshold of this read-out only
PLACE_TOL_M = 0.05       # a room-only item is AT an inventory home within this horizontal distance (reporting threshold, read-out only)


INVENTORIES = Path(__file__).resolve().parent / "inventories"


DEFAULT_ROOMS = "l6_lab1_gc_monitored_ester=tools"      # 12-22: the room of a task whose variant HOST2_ROOM_INVENTORY does not name (rl_lab/host_up.sh says the same)


def room_file(task_id, env):
    """The file of the task's room when HOST2_ROOM_INVENTORY is env (None = not set): inventory() takes it; rl_lab/fleet.py compares the simulator's with the plan's before a driver starts."""
    v = {**({} if env == "" else dict(x.split("=", 1) for x in DEFAULT_ROOMS.split(","))), **dict(x.split("=", 1) for x in (env or "").split(",") if "=" in x)}.get(str(task_id))
    return INVENTORIES / (f"{task_id}.{v}.json" if v else f"{task_id}.json")


def inventory(task_id):
    """The lab task's own inventory for the room scene (room/inventories/<task>.json: carrier, items, add, bring), None if none.
    12-22: HOST2_ROOM_INVENTORY = '<task>=<variant>,...' (the same for the host and the driver) takes <task>.<variant>.json; a task it does not
    name: DEFAULT_ROOMS; '<task>=' or the variable set to nothing: the file above."""
    f = room_file(task_id, os.environ.get("HOST2_ROOM_INVENTORY"))
    if f.name != f"{task_id}.json" and not f.is_file():
        raise FileNotFoundError(f"HOST2_ROOM_INVENTORY asks for {f.name}: no such file in {INVENTORIES}")
    inv = json.loads(f.read_text()) if f.is_file() else None
    from . import atr_unit as ATR          # (HOST2_ATR_SAMPLE; off or another task: inv as it is): a tool rack beside the infrared spectrometer
    from . import starts as ST

    inv = ATR.inventory(inv)

    return ST.vary(inv, ST.SEEDS[str(task_id)]) if inv and str(task_id) in ST.SEEDS else inv      # 12-22: a start seed (none set: as written)


class RoomPort:
    def __init__(self, *, SR, IDX, Q, swap_in, make_session, SC, log=print, out_dir="."):
        self.SR, self.IDX, self.Q, self.swap_in, self.make_session, self.SC, self.log = SR, IDX, Q, swap_in, make_session, SC, log
        self.out = out_dir
        self.r = None
        self.body = None            # (bs, proxy, station, ga_saved)
        self._hold = None           # round 3: the carrier command limit changed for the episode (restored at close)

    # ---------------------------------------------------------------- open / close
    def open(self, task_id, start_station):
        stale = None
        if self.r is not None:
            # round 3 (R1): the host's lab-task route opens only when the host has no episode open, so a room episode still set here
            # was ended without close() (the host's idle rule ends an idle episode in its own table only): release it now
            stale = self.close()
            self.log(f"[host2 room] a lab-task episode left open (ended by the host without close) released before this open: {stale}")
        inv = inventory(task_id)
        sid = os.environ.get(CARRIER) or (inv or {}).get("carrier") or CARRIER_DEFAULT
        from . import place as P

        os.environ[P.SAME_UNIT] = json.dumps((inv or {}).get("same_unit") or {})      # 12-22: empty for a task that names none
        if inv:                                          # 12-20: the lab task's own inventory into the build (room/place.py)
            os.environ[P.ADD] = json.dumps(inv.get("add") or {})     # round 3: l6_location kept (where() names the room place)
            os.environ[P.BRING] = ",".join(inv.get("bring") or [])
            os.environ[P.ITEMS] = ",".join(inv.get("items") or {})
            os.environ[P.PADS] = ",".join(inv.get("pads") or [])        # round 3 (R4): the task's pads (free + in reach)
            # round 3: every task item's place in the lab task's text world (where() of a room record names that place)
            P.STATE["l6_location"] = {c: dict(e["location"]) for c, e in (inv.get("items") or {}).items() if e and e.get("location")}
            P.STATE["l6_location"].update({c: dict(e["l6_location"]) for c, e in (inv.get("add") or {}).items() if e.get("l6_location")})
        from . import carrier as C

        C.begin(inv)                                     # added instruments, places used, spawn (absent: nothing)
        step = self.IDX.find(sid)
        if step is None:
            raise RuntimeError(f"carrier step {sid!r} is not in the step index")
        if start_station:
            os.environ[self.SC.ROOM_START] = str(start_station)
        t0 = time.time()
        d = os.path.join(self.out, "rua_episodes", f"room_open_{time.strftime('%H%M%S')}")
        os.makedirs(d, exist_ok=True)
        self._hold = self._carrier_hold_on()
        keep = None
        try:                                 # (setting room_keep, default off): the carrier's pre-pass once per host
            from .. import fastpaths as _FP

            if _FP.setting("room_keep") != "0":
                from .. import fastpaths_perf6 as _F6

                keep = _F6.install_prepass_memo(_FP.setting("room_keep"))
        except Exception as exc:  # noqa: BLE001 - the build's own pre-pass stays
            keep = {"room_keep": f"not installed ({type(exc).__name__}: {exc})"[:300]}
        r = self.SR.reset_to_step(step, out_dir=d)
        t1 = time.time()
        row = {"id": f"{task_id}/open", "task": task_id, "verb_class": "base", "station": None}
        bs, proxy, station, swap, ga_saved = self.Q.submit(self.swap_in, r["inner"], row, timeout=1800.0)
        self.r, self.body = r, [bs, proxy, station, ga_saved, station]     # fifth: the station the body's contact sensing was made for (12-22: without it the
        #                                                          first verb after a start in the middle of the task felt only the start station's things)
        try:                                 # round 3 (REQUESTS round 4 item 2): the build executor's station = the room start station
            self.Q.submit(lambda: setattr(r["inner"], "station", station), timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            self.log(f"[host2 room] executor station not set at open: {type(exc).__name__}: {exc}")
        doors = self.Q.submit(self._start_doors, timeout=600.0)
        valves = self.Q.submit(lambda: self._start_valves(inv), timeout=600.0)
        try:                                 # round 3 (R8): the task's containers hold what the lab task's inventory says at start
            contents = self.Q.submit(lambda: self._task_contents(r["inner"], task_id, inv), timeout=600.0)
        except Exception as exc:  # noqa: BLE001
            contents = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if "2" == os.environ.get("HOST2_HAND_PARTS", "0") or os.environ.get("HOST2_GLASS_SCREWED", "0") == "1":  # glass fitted on a vessel (a reflux tube screwed on its flask) goes with it
            try:
                from . import fitted as FI

                self.log(f"[host2 room] fitted glass: {self.Q.submit(lambda: FI.install(r['inner'], bs), timeout=60.0)}")
            except Exception as exc:  # noqa: BLE001
                self.log(f"[host2 room] fitted glass not installed: {type(exc).__name__}: {exc}"[:300])
        try:                                 # places in a bore that runs level (a tube furnace, a front port); none: nothing
            from . import bores as BO, holds as HO, on_carrier as OC

            self.Q.submit(lambda: OC.off(r["inner"]), timeout=60.0)                         # it goes on last
            self.Q.submit(lambda: HO.install(r["inner"]), timeout=60.0)                     # a clamp's pin ends with its record
            bores = self.Q.submit(lambda: BO.install(r["inner"], (inv or {}).get("uses") or [], self._location), timeout=300.0)
        except Exception as exc:  # noqa: BLE001
            bores = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        try:                                 # a place on top of another container goes where that one stands (HOST2_ON_CARRIER; 0: nothing)
            from . import on_carrier as OC

            if self.Q.submit(lambda: OC.install(r["inner"]), timeout=60.0):
                self.log("[host2 room] places on top of a container go with it")
        except Exception as exc:  # noqa: BLE001
            self.log(f"[host2 room] on_carrier not installed: {type(exc).__name__}: {exc}"[:300])
        try:                                 # caps too light for a finger contact (inventory field cap_mass_min_kg; absent: nothing)
            from . import light_caps as LC

            light = self.Q.submit(lambda: LC.install(r["inner"], inv), timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            light = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if light:
            self.log(f"[host2 room] light caps: {light}")
        try:                                 # the round end of a tube the build's collision model cuts off flat (inventory field round_ends; absent: nothing)
            from . import round_ends as RE

            ends_ = self.Q.submit(lambda: RE.install(r["inner"], inv), timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            ends_ = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if ends_:
            self.log(f"[host2 room] round ends: {ends_}")
        try:                                 # the round side of a tube the build's collision model makes of eight flat strips (HOST2_ROUND_SIDE; 0: nothing)
            from . import round_sides as RS

            sides_ = self.Q.submit(lambda: RS.install(r["inner"], inv), timeout=60.0) if RS.mode() else {}
        except Exception as exc:  # noqa: BLE001
            sides_ = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if sides_:
            self.log(f"[host2 room] round sides: {sides_}")
        try:                                 # the bore of a thin tube as wide as it is drawn (HOST2_TUBE_BORE; 0: nothing): a pipette's tip goes in
            from . import tube_bore as TB

            bores_ = self.Q.submit(lambda: TB.install(r["inner"], inv), timeout=60.0) if TB.on() else {}
        except Exception as exc:  # noqa: BLE001
            bores_ = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if bores_:
            self.log(f"[host2 room] tube bores: {bores_}")
        try:                                 # a container weighs its glass and what is in it (HOST2_CONTENT_MASS; 0: nothing)
            from . import content_mass as CMA

            full = self.Q.submit(lambda: CMA.start(r["inner"], inv, self.body[0]), timeout=60.0) if CMA.on() else {}
        except Exception as exc:  # noqa: BLE001
            full = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if full:
            self.log(f"[host2 room] contents weigh (g, empty / now): {full}")
        try:                                 # a narrow bore the instrument's collision model lacks (inventory field bore_guides; absent: nothing)
            from . import bore_guides as BG

            guides = self.Q.submit(lambda: BG.install(r["inner"], inv, self._location), timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            guides = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if guides:
            self.log(f"[host2 room] bore guides: {guides}")
        try:                                 # a rest under a flat or low thing (inventory field rests, setting HOST2_RESTS; absent: nothing)
            from . import rests as RST

            rests = self.Q.submit(lambda: RST.install(r["inner"], inv, self._location), timeout=120.0)
        except Exception as exc:  # noqa: BLE001
            rests = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if rests:
            self.log(f"[host2 room] rests: {rests}")
        try:                                 # a syringe holder at the 2 mL syringe's place (HOST2_SYRINGE_STAND=1 and a place named in room/syringe_stand.py PLACES; else nothing)
            from . import syringe_stand as SYS

            sstands = self.Q.submit(lambda: SYS.install(r["inner"], inv, self._location), timeout=120.0) if SYS.on() else {}
        except Exception as exc:  # noqa: BLE001
            sstands = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if sstands:
            self.log(f"[host2 room] syringe stands: {sstands}")
        try:                                 # a rack round the place of a 20 mL vial whose cap is turned (HOST2_VIAL_RACK20=1 and a place named in room/vial_rack20.py PLACES; else nothing)
            from . import vial_rack20 as VR20

            vracks20 = self.Q.submit(lambda: VR20.install(r["inner"], inv, self._location), timeout=120.0) if VR20.on() else {}
        except Exception as exc:  # noqa: BLE001
            vracks20 = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if vracks20:
            self.log(f"[host2 room] vial racks 20 mL: {vracks20}")
        try:                                 # the MiniFlex's stage with its channel lengthwise (setting HOST2_XRD_STAGE; off: nothing): the lab's own placing lays the plate so too
            from .. import xrd_stage as XG

            if XG.on():
                self.log(f"[host2 room] xrd stage: {self.Q.submit(lambda: XG.install(r['inner']), timeout=60.0)}")
        except Exception as exc:  # noqa: BLE001 - the room opens without it, said aloud
            self.log(f"[host2 room] xrd stage: NOT installed: {type(exc).__name__}: {exc}"[:300])
        try:                                 # the infrared spectrometer's ATR unit in its compartment, the watch glass's place beside it (HOST2_ATR_SAMPLE; off: nothing)
            from . import atr_unit as ATR

            atr = self.Q.submit(lambda: ATR.install(r["inner"], inv), timeout=60.0) if ATR.on() else {}
        except Exception as exc:  # noqa: BLE001
            atr = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if atr:
            self.log(f"[host2 room] ATR unit: {atr}")
        try:                                 # a vessel that is a part of an instrument (the Parr cylinder ...) is planned where the instrument stands in the room
            from . import parts as RP

            parts = self.Q.submit(lambda: RP.install(r["inner"]), timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            parts = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if parts:
            self.log(f"[host2 room] instrument parts: {parts}")
        try:                                 # a draw out of a source 1.3 to 1.5 mm deep is planned too (room/last_film.py; setting HOST2_LAST_FILM; off: nothing)
            from . import last_film as LF

            if LF.on():
                self.log(f"[host2 room] last film: {self.Q.submit(lambda: LF.install(self.log), timeout=60.0)}")
        except Exception as exc:  # noqa: BLE001 - the room opens without it, said aloud
            self.log(f"[host2 room] last film: NOT installed: {type(exc).__name__}: {exc}"[:300])
        try:                                 # the gas lines' tube ends and their pad beside the instrument they plug into (room/plug2.py)
            from . import place as _PL
            from . import plug2 as RP2

            ends = self.Q.submit(lambda: RP2.place(r["inner"], _PL.STATE.get("room")), timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            ends = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if ends:
            self.log(f"[host2 room] tube ends: {ends}")
        try:                                 # the tube furnace's hook on its rest (rua/host2/furnace_hook.py; setting HOST2_FURNACE_HOOK and a task that uses the tube; else nothing)
            from .. import furnace_hook as FH

            hook = self.Q.submit(lambda: FH.install(r["inner"], inv), timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            hook = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if hook:
            self.log(f"[host2 room] furnace hook: {hook}")
        try:                                 # the gas sorption cells as vessels for the pour's liquid model (rua/host2/autosorb_cell.py; setting HOST2_AUTOSORB_CELL, else nothing)
            from .. import autosorb_cell as AC

            cellm = AC.install() if AC.on() else None
            if AC.shoulder_on():             # its second setting HOST2_AUTOSORB_SHOULDER: the bulb's shoulder in the collision body
                cellm = dict(cellm or {}, shoulder=self.Q.submit(lambda: AC.shoulder_install(r["inner"]), timeout=60.0))
        except Exception as exc:  # noqa: BLE001
            cellm = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        try:                                 # the analyser's port takes a cell pushed home, a hand on it or not (rua/host2/cell_fit.py; setting HOST2_AUTOSORB_PORT_FIT, else nothing)
            from .. import cell_fit as _CF

            if _CF.on():
                cellm = dict(cellm or {}, port_fit={"new": _CF.install()})
        except Exception as exc:  # noqa: BLE001
            cellm = dict(cellm or {}, port_fit_error=f"{type(exc).__name__}: {exc}"[:300])
        if cellm:
            self.log(f"[host2 room] autosorb cell: {cellm}")
        try:                                 # the muffle furnace's bow tongs as a true pair (rua/host2/tongs_hinge.py; setting HOST2_TONGS_HINGE, else nothing)
            from .. import tongs_hinge as TH

            pair = self.Q.submit(lambda: TH.install(r["inner"], self.body[0]), timeout=120.0) if TH.on() else None
        except Exception as exc:  # noqa: BLE001
            pair = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if pair:
            self.log(f"[host2 room] tongs hinge: {pair}")
        try:                                 # the 10 mL syringe's plunger slides (rua/host2/syringe_plunger.py; setting HOST2_SYRINGE_PLUNGER, else nothing)
            from .. import syringe_plunger as SPL

            plg = self.Q.submit(lambda: SPL.install(r["inner"], self.body[0]), timeout=120.0) if SPL.on() else None
        except Exception as exc:  # noqa: BLE001
            plg = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if plg:
            self.log(f"[host2 room] syringe plunger: {plg}")
        try:                                 # LAST of the open: what an install stood on a body it made is kept until the physics has that body, then checked (room/standing.py)
            from . import standing as STD

            ad_, bs_, dec_ = self.SC.STATE["adapter"], self.body[0], int(getattr(self.body[1], "dec", 1) or 1)
            stood = self.Q.submit(lambda: STD.settle(r["inner"], lambda n: ad_.hold(bs_, int(n) * dec_)), timeout=300.0)
        except Exception as exc:  # noqa: BLE001
            stood = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        if stood:
            self.log(f"[host2 room] start check: {stood}")
            if not stood.get("ok"):
                self.log("[host2 room] !!!!!!!! START CHECK FAILED: something the start stood on a new body does not stand there: " + str({k: stood.get(k) for k in ("fell", "moved", "bodies_the_physics_does_not_have", "error") if stood.get(k)})[:900])
        try:                                 # a hand-made arrangement (inventory 'arrange') the room did not take: a loud line, the start check not ok (room/arranged.py; HOST2_ARRANGE_CHECK, else nothing)
            from . import arranged as ARR

            stood = ARR.check(stood, P.STATE.get("report"), inv, self.log) if ARR.on() else stood
        except Exception as exc:  # noqa: BLE001
            self.log(f"[host2 room] arrangement check: {type(exc).__name__}: {exc}"[:240])
        return {"station": station, "carrier": sid, "reset_wall_s": round(t1 - t0, 1), "swap_wall_s": round(time.time() - t1, 1),
                "room": {k: v for k, v in (P.STATE.get("report") or {}).items() if k in ("lab", "units", "unmapped", "records_exact", "parked",
                                                                                         "on_zone_pads", "brought", "zone_pads", "under_zone_pads",
                                                                                         "pad_fit", "task_pads")},
                "added_containers": P.STATE.get("added_containers"), "lab_world": P.STATE.get("lab_world"), "inventory": self.inventory_map(task_id),
                "runtime": self.SC.STATE.get("room_runtime"), "swap": {k: v for k, v in swap.items() if k != "spawn"}, "doors": doors, "valves": valves, "contents": contents, "level_bores": bores,
                "carrier_hold": self._hold, "stale_closed": stale, "room_keep": keep, "start_check": stood}

    def _carrier_hold_on(self):
        """12-20 round 3: the carrier's gold call is held inside ONE shell command of the build host's episode (its gold line), and that
        command has the host's per-command limit (embodied host --cmd_timeout_s, 7200 s by default): in the round-2 timing run the
        carrier episode ended at 7444.5 s (submit after the timed-out command: executor.end_episode, gold shim switched off) while the lab
        task went on.  For the lab-task episode the carrier's command limit is the host's own whole-task limit (--task_timeout, 8 h by
        default; HOST2_ROOM_HOLD_S overrides); the host's value is put back at close().  -> what was changed (for the record)."""
        h = (getattr(self.SR, "NS", None) or {}).get("host")
        my = getattr(h, "my", None)
        if my is None or not hasattr(my, "cmd_timeout_s"):
            return {"changed": False, "why": "no embodied host namespace with cmd_timeout_s"}
        want = float(os.environ.get("HOST2_ROOM_HOLD_S") or getattr(my, "task_timeout", 0.0) or my.cmd_timeout_s)
        env = (getattr(h, "CUR", None) or {}).get("env")
        old = {"my": float(my.cmd_timeout_s), "env": None if env is None else float(getattr(env, "cmd_timeout_s", my.cmd_timeout_s))}
        if want <= old["my"]:
            return {"changed": False, "cmd_timeout_s": old["my"]}
        my.cmd_timeout_s = want
        if env is not None and hasattr(env, "cmd_timeout_s"):
            env.cmd_timeout_s = want
        return {"changed": True, "old": old, "cmd_timeout_s": want}

    def _carrier_hold_off(self):
        hold = getattr(self, "_hold", None) or {}
        if not hold.get("changed"):
            return
        h = (getattr(self.SR, "NS", None) or {}).get("host")
        my = getattr(h, "my", None)
        if my is not None:
            my.cmd_timeout_s = hold["old"]["my"]
        env = (getattr(h, "CUR", None) or {}).get("env")
        if env is not None and hasattr(env, "cmd_timeout_s"):
            env.cmd_timeout_s = hold["old"]["env"] if hold["old"]["env"] is not None else hold["old"]["my"]
        self._hold = None

    def _start_valves(self, inv):
        """12-20: every hosted cylinder the lab task's text world has open at the start gets its handwheel at the open start position
        (rua/skills/valve/state.set_start; the joint spawns at its closed stop).  The open ones come from the inventory file
        ('valves_open_at_start'), the text world's start state."""
        from rua.skills.valve import state as VS

        out = {}
        for cid in (inv or {}).get("valves_open_at_start") or []:
            out[cid] = VS.set_start(self._inner(), cid, True)
        return out

    @staticmethod
    def _task_contents(inner, task_id, inv) -> dict:
        """12-21 round 3 (R8): every task container's contents in the executor's chemlab world (what facts, tool plans and judges read)
        made equal to the lab task's own inventory record at start (chemlab level6.inventory_of: the lab's inventory file; the record's
        amounts in kg by chemlab's own world.amount_kg, as World._load_inventory loads them).  A container the build's world lacks (one
        added through WorldSpec.from_world) is made by the world's own new_container at its build place.  -> {cid: what was done}."""
        import json as _json

        from pathlib import Path as _P

        from chemlab.world import world as W

        from . import place as P

        world = getattr(inner, "world", None)
        room = P.STATE.get("room")
        if world is None or not inv or room is None:
            return {"skipped": "no executor world, inventory or room"}
        # the lab's inventory file next to the room's tables (showcase_labs/l6/<lab>/inventory_<lab>.json, the file chemlab's
        # level6.inventory_of names; the build's frozen chemlab has no level6)
        # + its ledger file (inventory_<lab>.ledger.json: the lab's waste bottles and other ledger-only records)
        files = sorted(f for f in _P(room.lab["tables"]).glob("inventory_*.json") if "placement" not in f.name)
        if not files:
            return {"skipped": f"no inventory file in {room.lab['tables']}"}
        recs = {}
        for f in sorted(files, key=lambda f: "ledger" in f.name, reverse=True):          # the main inventory file wins
            recs.update({r.get("id"): r for r in (_json.loads(f.read_text()).get("containers") or [])})
        out = {}
        for cid, e in (inv.get("items") or {}).items():
            r = recs.get(cid)
            add = (inv.get("add") or {}).get(cid)
            if (e or {}).get("masses") is not None:      # the text world's own contents at the start (made by the task, not in the lab's inventory file)
                want = {k: float(v) for k, v in e["masses"].items() if W.S.known(k)}
                if cid not in world.containers:
                    world.new_container(cid, e["type"], dict((add or {}).get("location") or e["location"]), label="", masses=want, cap=e.get("cap"))
                    out[cid] = {"made": want}
                else:
                    m = world.containers[cid].masses
                    m.clear()
                    m.update(want)
                    out[cid] = {"now": want}
                left = sorted(set(e["masses"]) - set(want))
                if left:
                    out[cid]["substances the build's chemlab does not know"] = left
                continue
            if r is None and add and cid not in world.containers:
                try:                         # an added container with no inventory record (a waste bottle the task world makes empty)
                    world.new_container(cid, add["type"], dict(add.get("location") or {}), label="", masses={}, cap=add.get("cap"))
                    out[cid] = {"made": {}, "why": "added, no inventory record: empty"}
                except Exception as exc:  # noqa: BLE001
                    out[cid] = f"not made: {type(exc).__name__}: {exc}"[:200]
                continue
            if r is None or r.get("storage_class") == "compressed_gas" or r.get("units") or r.get("count"):
                out[cid] = "no ledger record in the lab inventory" + ("" if cid in world.containers else " (not in the executor world)")
                continue
            want = {}
            for it in r.get("contents") or []:
                sid, am = it.get("substance"), it.get("amount")
                if sid and am and W.S.known(sid):
                    want[sid] = want.get(sid, 0.0) + W.amount_kg(sid, am)
            c = world.containers.get(cid)
            if c is None:
                loc = dict((inv.get("add") or {}).get(cid, {}).get("location") or (e or {}).get("location") or {})
                try:
                    world.new_container(cid, r["type"], loc, label=r.get("label") or "", masses=want, cap=r.get("cap"))
                    out[cid] = {"made": {k: round(v, 6) for k, v in want.items()}}
                except Exception as exc:  # noqa: BLE001
                    out[cid] = f"not made: {type(exc).__name__}: {exc}"[:200]
                continue
            have = {k: float(v) for k, v in c.masses.items()}
            if all(abs(have.get(k, 0.0) - want.get(k, 0.0)) < 1e-7 for k in set(have) | set(want)):
                out[cid] = "as the inventory"
                continue
            c.masses.clear()
            for k, v in want.items():
                c.masses[k] = float(v)
            out[cid] = {"was": {k: round(v, 6) for k, v in have.items()}, "now": {k: round(v, 6) for k, v in want.items()}}
        return out

    def _start_doors(self):
        """Start state of the storage doors: the lab task's text world has every cabinet and fridge door shut at the start
        (l6_lab1 intro: 'Cabinet and fridge doors are shut until you open them'), the room's door table says the same
        (robot_stations.json doors: 'shut at the start as in the stage').  The build units standing in for those room units come from
        the carrier's step and may hold a door open: their door joints are set to 0 (shut) with zero speed and a matching target.
        A start state, not a placement change."""
        import torch

        from . import place as P

        room = P.STATE.get("room")
        out = {}
        if room is None:
            return out
        for place in (room.stations_tab.get("doors") or {}).get("stations") or []:
            art = self._articulation(place)
            if art is None:
                out[place] = "no build articulation"
                continue
            a, key = art
            names = list(a.joint_names)
            ids = [i for i, j in enumerate(names) if "door" in j]
            if not ids:
                out[place] = f"{key}: no door joint"
                continue
            q = a.data.joint_pos
            q = (q.torch if hasattr(q, "torch") else q)
            before = {names[i]: round(float(q[0, i]), 4) for i in ids}
            dev = q.device
            pos = torch.zeros((1, len(ids)), device=dev)
            env_ids = torch.arange(1, device=dev)
            a.write_joint_position_to_sim_index(position=pos, joint_ids=ids, env_ids=env_ids)
            a.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(pos), joint_ids=ids, env_ids=env_ids)
            if hasattr(a, "set_joint_position_target_index"):
                a.set_joint_position_target_index(target=pos, joint_ids=ids)
            elif hasattr(a, "set_joint_position_target"):
                a.set_joint_position_target(pos, joint_ids=ids)
            out[place] = {"unit": key, "before": before}
        return out

    def inventory_map(self, task_id):
        """{item: how it stands in the room} for the lab task's items: 'record' (build body at the room's body of the same id),
        'zone_pads' (build body on its zone's room bench with the zone's bench top), 'brought' (build body, front row of its zone's room
        bench), 'parked' (build body outside the room), 'room_only' (only the room's own body: no build rule) or 'missing'."""
        from . import place as P

        inv = inventory(task_id) or {}
        rep = P.STATE.get("report") or {}
        sc = self.r["inner"].scene if self.r else None
        cont = getattr(sc, "containers", {}) or {}
        out = {}
        cyls = getattr(sc, "cylinders", None) or {}
        for c in inv.get("items") or {}:
            n = cont.get(c)
            if n is None and c in cyls:
                out[c] = "cylinder" if (rep.get("cylinders") or {}).get(c) else "parked"
            elif n is None:
                room = P.STATE.get("room")
                out[c] = "room_only" if room is not None and c in set(room.stage_children("Labware")) else "missing"
            elif n in (rep.get("records_exact") or {}):
                out[c] = "record"
            elif n in (rep.get("brought") or []):
                out[c] = "brought"
            elif n in (rep.get("on_zone_pads") or []):
                out[c] = "zone_pads"
            elif n in (rep.get("parked") or []):
                out[c] = "parked"
            else:
                out[c] = "moved"
        inroom = sum(1 for v in out.values() if v in ("record", "brought", "zone_pads", "moved", "cylinder"))
        return {"items": out, "build_bodies_in_room": f"{inroom}/{len(out)}"}

    def close(self):
        out = {}
        if self.r is not None:
            try:
                out["released"] = bool(self.SR.release(None, self.r["gold"], wait_s=600.0) is not None)
            except Exception as exc:  # noqa: BLE001
                out["release_error"] = f"{type(exc).__name__}: {exc}"[:300]
            try:
                out["carrier_hold"] = self._hold
                self._carrier_hold_off()                 # round 3: the host's own command limit back
            except Exception as exc:  # noqa: BLE001
                out["hold_restore_error"] = f"{type(exc).__name__}: {exc}"[:300]
        self.r, self.body = None, None
        from . import carrier as C

        C.end()
        return out

    # ---------------------------------------------------------------- verbs
    def _inner(self):
        if self.r is None:
            raise RuntimeError("no lab-task episode is open on the room scene")
        return self.r["inner"]

    def no_body(self, cid):
        """why no body can ever stand for this container of the task (its type has no asset in the build's library: an instrument's own part), or None."""
        from matterix_tasks.chemlab_embodied import crosswalk as X

        from . import carrier as C

        items = (C.STATE.get("inv") or {}).get("items") or {}
        if items and cid not in items and cid not in (getattr(self._inner().scene, "containers", None) or {}):       # a loop of the task over
            return f"no body in this scene: {cid} is not among the items the room was built with"                    # NMR tubes went on to a sixth one
        t = (items.get(cid) or {}).get("type")
        return f"no body in this scene: the build has no asset of type {t}" if t and X.container_asset(t) is None else None

    def _own_tool_set(self, inner, row):
        """inventory field 'tool_set_of' {instrument: zone}: a pipetting out of a container that stands in this instrument takes the pipettes of that
        zone's stand, i.e. those beside it in this room.  Without the field (every inventory but a variant that says so) the build's own rule: the zone the instrument
        has in the build (the photoreactor: the fume hood, 8 m away in lab 4).  Holds while the verb's tool is chosen.  -> the call that ends it, or None."""
        from . import carrier as C

        pl = row.get("plan") or {}
        at = pl.get("source_at") if isinstance(pl.get("source_at"), dict) else {}
        z = ((C.STATE.get("inv") or {}).get("tool_set_of") or {}).get(at.get("instrument"))
        if not z:
            return None

        def put():
            t = inner.scene.target(dict(at), pl.get("source"))
            old, t.station = t.station, z
            return lambda: setattr(t, "station", old)
        return self.Q.submit(put, timeout=60.0)

    def session(self, row, out_dir=None):
        inner = self._inner()
        row = dict(row)
        # the lab-task verb in the index-step form the skill packs read (base: args [station]; pick / uncap / recap: the container;
        # place / pour: plan 'to' = the target place); nothing else is filled in
        cls = row.get("verb_class")
        if cls == "base" and not row.get("args") and row.get("station"):
            row["args"] = [row["station"]]
        if row.get("item") and not row.get("container") and cls in ("pick", "place", "uncap", "recap", "pour", "pipette"):
            row["container"] = row["item"]
        if cls == "regulator" and not row.get("args") and row.get("item"):       # [cylinder, setting], as the pack reads them
            row["args"] = [row["item"], str(row.get("target") or "0")]
        if cls == "valve" and not row.get("args") and row.get("item"):
            # round 3 (R6): the valve pack reads args [cylinder, open | close] (index-step form); the lab-task verb names them as
            # item / target ('close') or plan 'open'
            to = row.get("target") or ("open" if (row.get("plan") or {}).get("open") else "close")
            row["args"] = [row["item"], str(to)]
        if cls in ("uncap", "recap") and not row.get("args") and row.get("item"):
            row["args"] = [row["item"]]
        if cls == "place" and row.get("target") and not (row.get("plan") or {}).get("to"):
            row["plan"] = dict(row.get("plan") or {}, to=self._location(inner, row["target"]))
        on = ((row.get("plan") or {}).get("to") or {}).get("on") if cls == "place" and isinstance((row.get("plan") or {}).get("to"), dict) else None
        if on:                                           # 12-22: the seat is where its container stands NOW (the build reads its start place)
            self.Q.submit(lambda: self._locate(inner, on), timeout=600.0)
        if cls in ("pipette", "scrape"):
            # 12-20 round 3: the lab task's text world gives no source_at / target_at (its robot verb names the containers only); the
            # tool planner looks a container up at a world location, so each one gets the place where it physically stands now (the
            # build's own where(), else the build's bookkeeping) - nothing else of the plan is changed
            pl = dict(row.get("plan") or {})
            src = pl.get("source") or pl.get("container") or row.get("item")
            dst = pl.get("target") or row.get("target")
            pl.setdefault("source", src)
            pl.setdefault("container", src)
            pl.setdefault("target", dst)
            want = [(k, c) for k, c in (("source_at", src), ("target_at", dst)) if c and not pl.get(k)]
            if want:
                got = self.Q.submit(lambda: {k: self._loc_now(inner, c) for k, c in want}, timeout=600.0)
                pl.update({k: v for k, v in got.items() if v})
            row["plan"] = pl
        if cls == "pour" and row.get("target") and not (row.get("plan") or {}).get("target"):
            row["plan"] = dict(row.get("plan") or {}, target=row["target"])      # the pour pack's receiving container
        g = row.get("gesture")
        if cls == "door" and isinstance(g, dict) and not g.get("joint") and row.get("instrument"):
            art = self._articulation(row["instrument"])     # 12-20: a storage door's joint by name (the swing gesture has none)
            if art is not None:
                part = str(g.get("part") or "door")
                js = [j for j in art[0].joint_names if part in j]
                if js:
                    row["gesture"] = dict(g, joint=js[0])
        if len(self.body) < 5:
            self.body.append(self.body[2])                 # the station whose objects the body's contact sensing watches
        if self.body[2] and self.body[2] != self.body[4] and hasattr(self.SC, "objects"):
            try:
                info = self.Q.submit(lambda: self._rewatch(inner), timeout=600.0)
            except Exception as exc:  # noqa: BLE001 - the verb goes on with the sensing it had; the log says why
                info = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            self.log(f"[host2 room] contact sensing re-made for {self.body[2]}: {str(info)[:600]}")
        bs, proxy, station, ga_saved = self.body[:4]
        if ga_saved is None:                             # the first verb takes the swap's saved switches; later verbs switch off again
            ga_saved = self.Q.submit(self.SC.ga_off, inner, timeout=600.0)
        self.body[3] = None
        own = self._own_tool_set(inner, row) if cls == "pipette" else None
        try:
            sess = self.make_session(inner, row, out_dir or self.out, bs, proxy, station, ga_saved)
        finally:
            if own is not None:
                own()
        keep = sess._cleanup
        done = None
        if cls in ("pick", "place"):                     # a decapping clamp closes on / opens for the hand of this verb
            from . import holds as HO

            to = (row.get("plan") or {}).get("to")
            done = self.Q.submit(lambda: HO.verb(inner, cls, row.get("item"), to if cls == "place" else None, sess), timeout=60.0)

        def _cleanup():
            try:
                keep()
            finally:
                if done is not None:
                    done()
                self.body[2] = sess.station           # the next verb starts where this one left the body
        sess._cleanup = _cleanup
        return sess

    def _rewatch(self, inner):
        """12-21 round 3 (R3): (main thread) the body's contact sensing (which objects its hands and body feel, by name) re-made for the
        station the body stands at now: the room's objects near that station (scene.objects, as the host's swap does for the start
        station) plus whatever a hand holds now.  The body keeps its session, joint targets and pose (adapter.rewatch); only an adapter
        without rewatch gets its session made again by make_session (targets from the joints as they are)."""
        SC = self.SC
        ad = SC.STATE["adapter"]
        old = self.body[0]
        station = self.body[2]
        stations = SC.stations(inner)
        if station not in stations:
            return {"skipped": f"no station {station!r}"}
        objs = SC.objects(inner, station_x=stations[station]["origin_xy"][0])
        held = []
        for hand in getattr(ad, "HANDS", ()) or ():
            try:
                o = ad.gripped(old, hand)
            except Exception:  # noqa: BLE001
                o = None
            for n in ((o, f"{o}_cap", *getattr(old, "fitted", lambda _n: ())(o)) if o else ()):         # with its cap, which is a rigid body of its own (and the glass fitted on it)
                if n in objs:
                    continue
                try:
                    a = inner.env.scene[n]
                    p = (getattr(old, "objects", {}) or {})[n]
                    objs[n] = (a, p[-1] if isinstance(p, tuple) else p)      # 12-22: a session keeps {name: path} or {name: (asset, path)}
                    held.append(n)
                except Exception:  # noqa: BLE001
                    pass
        if hasattr(ad, "rewatch"):
            # the same session with new contact views (bodies.HandBody.rewatch), its joint targets kept.  A session made
            # again starts its targets from the measured joints: the closed fingers lost their squeeze and a carried item fell to the
            # floor when the first verb at the new station opened (measured: vial_2ml_1 after pick + base, verb 112)
            ad.rewatch(old, objs)
            self.body[4] = station
            return {"station": station, "objects": len(objs), "held_kept": held, "session": "kept", "left_out": SC.STATE.get("objects_why")}
        art = inner.env.scene[SC.BODY_KEY]
        path = art.cfg.prim_path.replace("env_.*", f"env_{int(getattr(inner, 'env_index', 0))}")
        bs = ad.make_session(self.body[1], art, path, stations=stations, objects=objs, station=station, floor_z=SC.env_origin(inner)[2],
                             log=self.log)
        self.body[0], self.body[4] = bs, station
        return {"station": station, "objects": len(objs), "held_kept": held, "left_out": SC.STATE.get("objects_why")}

    @classmethod
    def _locate(cls, inner, cid):
        """12-22: the build scene's record of where container cid is now (scene.current_locs, read for targets on that container) set
        from where it physically stands; the build's executor sets it from its own world before each of its verbs."""
        loc = cls._loc_now(inner, cid)
        locs = getattr(inner.scene, "current_locs", None)
        if loc and isinstance(locs, dict):
            locs[cid] = dict(loc)
        return loc

    @staticmethod
    def _loc_now(inner, cid):
        """World location dict of a hosted container now: the build's physical where() (main thread), else its bookkeeping; None if
        the build does not host it or it is in a hand."""
        sc = inner.scene
        n = (getattr(sc, "containers", None) or {}).get(cid)
        if n is None:
            return None
        try:
            loc = inner.where(n)[0]
        except Exception:  # noqa: BLE001
            loc = None
        if loc and not loc.get("robot"):
            return dict(loc)
        try:
            loc = sc.loc_now(cid)
        except Exception:  # noqa: BLE001
            loc = None
        return dict(loc) if loc and not loc.get("robot") else None

    @staticmethod
    def _location(inner, target):
        """A lab-task target name as the world location the packs take: 'iid:slot' of a scene instrument -> {instrument, slot};
        'place:position' -> {place, position} (the position may hold a colon: 'acids_cabinet:A:S2-02'); 'place' -> {place}; a
        container id (a pour into it) stays the name."""
        t = str(target)
        if not isinstance(target, str):
            return target
        head, _, rest = t.partition(":")
        if head in (getattr(inner.scene, "instruments", None) or {}):
            return {"instrument": head, "slot": rest or None}
        if head in (getattr(inner.scene, "containers", None) or {}) and not rest:
            return t
        if head in (getattr(inner.scene, "containers", None) or {}) and rest == "top":
            return {"on": head}                          # 12-22: 'filter_flask_1:top' (chemlab's text of an 'on' location)
        return {"place": head, "position": rest} if rest else {"place": head}

    def station_ids(self):
        return sorted(self.SC.room_stations(self._inner() if self.r else None))

    # ---------------------------------------------------------------- names -> bodies, read-out
    def _scene_name(self, name):
        inner = self._inner()
        sc = inner.scene
        if name in getattr(sc, "containers", {}):
            return sc.containers[name]
        keys = set(inner.env.scene.keys())
        return name if name in keys else None

    def body_of(self, name):
        from . import place as P

        base = name.split(":")[0]
        if base in (getattr(self._inner().scene, "cylinders", None) or {}):        # 12-20: a hosted cylinder = its valve head
            return f"scene:valvehead_{base}"
        n = self._scene_name(base)
        if n is None and base in (P.STATE.get("same_unit") or {}):                 # 12-22: a place of the lab served by a build unit of another name
            n = P.STATE["same_unit"][base]["furniture"]
        if n is not None:
            return f"scene:{n}" + (name[len(base):] if ":" in name else "")
        room = P.STATE.get("room")
        if room is not None:
            if room.record(base):
                return f"room:/World/L6/Labware/{base}"
            u = room.unit_of_instrument(base) or room.unit_of_place(base)
            if u:
                return f"room:/World/L6/{room.unit_kind_dir(u) or 'Storage'}/{u}" + (name[len(base):] if ":" in name else "")
        return None

    # 12-21 (mirror1, labtask side): instrument calls the lab task's text world completed -> the carrier's world (scene_port.
    # apply_world_calls: chemlab's evaluator instrument_call), so the build's joint mirror (BridgedJointSync) moves the parts; then
    # the body holds still for MIRROR_SETTLE_S of physics (the session's own executor.hold replacement: adapter.hold) so the mirror
    # drives them now, not at the next verb.  Added method only; nothing else of the port changed.
    MIRROR_SETTLE_S = float(os.environ.get("HOST2_MIRROR_SETTLE_S", "1.5"))
    # HOST2_MIRROR_QUIET=n (training hosts; 0 = off, the whole time as before): the hold ends as soon as no joint of the scene's
    # instruments and cupboards has moved for n environment steps - most calls (a clock, a temperature, a method) move none
    MIRROR_QUIET = int(os.environ.get("HOST2_MIRROR_QUIET", "0"))

    def _still_joints(self, inner):
        """Every joint angle of the scene's articulations but the robots' (one flat list)."""
        sc, e, out = inner.env.scene, int(getattr(inner, "env_index", 0)), []
        for k in sc.articulations.keys():
            if "robot" not in k:
                q = sc[k].data.joint_pos
                out += [float(v) for v in (q.torch if hasattr(q, "torch") else q)[e].detach().cpu()]
        return out

    def retarget(self, m):
        """12-22: a part the text world moved stays where it put it.  The joint mirror writes the joint's position; where the joint has a position drive of its own
        (a lid on a friction hinge, target: shut) the drive pulled it back within a second (Litesizer sample lid: 97 deg in the text world, 0 in the scene), and no hand could
        put anything in.  The drive's target follows the text world's value, for the parts these calls (or the lab time that passed) changed."""
        import torch

        ch, out = {}, {}
        for x in m.get("applied") or []:
            ch.setdefault(x.get("instrument"), set()).update(x.get("changed") or {})
        for i, c in ((m.get("advance") or {}).get("changed") or {}).items():
            ch.setdefault(i, set()).update(c or {})
        t_ = lambda v: v.torch if hasattr(v, "torch") else v  # noqa: E731
        for i, keys in ch.items():
            a = (self._articulation(i) or (None,))[0] if i and keys else None
            for sem in (getattr(a, "semantic_list", None) or []) if a is not None else []:
                for r in getattr(sem, "_resolved", None) or [] if type(sem).__name__ == "BridgedJointSync" else []:
                    if r["kind"] == "velocity" or r.get("state") not in keys or r.get("hold") or (r.get("ramp_speed") or 0.0) > 0.0:
                        continue
                    j = int(r["idx"])
                    lo, hi = (float(c) for c in t_(a.data.joint_pos_limits)[0, j])
                    v = sem._to_joint(r, sem._runtime_value(0, r["state"]), lo, hi)
                    if v is None or float(t_(a.data.joint_stiffness)[0, j]) <= 0.0 or abs(float(t_(a.data.joint_pos_target)[0, j]) - v) < 1e-4:
                        continue
                    dev = t_(a.data.joint_pos).device
                    a.set_joint_position_target_index(target=torch.full((1, 1), float(min(max(v, lo), hi)), device=dev), joint_ids=[j], env_ids=torch.arange(1, device=dev))
                    out[f"{i}:{r['joint']}"] = round(float(v), 4)
        return out

    def apply_calls(self, calls, advance_s=0.0):
        from rua.host2.labtask import scene_port as LSP
        from rua.host2.labtask import told as TD

        person = [c for c in calls if c.get("robot_verb")]           # 12-22: a person's step of the text world (person-load / person-unload)
        calls = [c for c in calls if not c.get("robot_verb")]

        def job():
            inner = self._inner()
            world = getattr(inner, "world", None)
            if world is None:
                return {"skipped": "the carrier scene has no chemlab world attached"}
            steps = [self._person_step(inner, world, c) for c in person]
            if steps and not calls and not advance_s:
                return {"person_steps": steps}
            iids = sorted({c.get("instrument") for c in calls if c.get("instrument")})
            before = {i: self._fact(i) for i in iids if self._articulation(i) is not None}
            # (HOST2_PARTS_TOLD, labtask/told.py): a call whose part a hand moved (by_hand) is told and moves nothing
            told = TD.on() or any(c.get("by_hand") for c in calls)
            m = TD.mirror_into(self, world, calls, advance_s, tag="l6mirror") if told else LSP.mirror_into(world, calls, advance_s, tag="l6mirror")
            res = m["applied"]
            held = self.retarget(m["own"] if told else m)                          # 12-22: the moved parts' own drives hold them where the text world has them
            settle = None
            if m["changed_any"] and self.MIRROR_SETTLE_S > 0 and self.body:
                try:
                    ad = self.SC.STATE["adapter"]
                    bs, proxy = self.body[0], self.body[1]
                    n_env = max(1, int(self.MIRROR_SETTLE_S / float(getattr(inner, "dt", 0.0) or proxy.dec * float(ad.physics_dt))))
                    if self.MIRROR_QUIET > 0:
                        was, quiet, n_done = self._still_joints(inner), 0, 0
                        while n_done < n_env and quiet < self.MIRROR_QUIET:
                            ad.hold(bs, int(proxy.dec))
                            now, n_done = self._still_joints(inner), n_done + 1
                            quiet = quiet + 1 if max((abs(a - b) for a, b in zip(was, now)), default=0.0) < 1e-3 else 0
                            was = now
                        settle = {"s": round(n_done * float(getattr(inner, "dt", 0.0) or proxy.dec * float(ad.physics_dt)), 3), "env_steps": n_done}
                    else:
                        ad.hold(bs, n_env * int(proxy.dec))
                        settle = {"s": self.MIRROR_SETTLE_S, "env_steps": n_env}
                except Exception as exc:  # noqa: BLE001 - the joints then follow at the next verb's physics
                    settle = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            after = {i: self._fact(i) for i in before}
            return {"applied": res, "advance": m["advance"], "settle": settle, **({"held": held} if held else {}), **({"by_hand": m["by_hand"]} if m.get("by_hand") else {}), "joints_before": {i: f.get("joint") for i, f in before.items()},
                    "joints_after": {i: f.get("joint") for i, f in after.items()}, **({"person_steps": steps} if steps else {})}
        return self.Q.submit(job, timeout=600.0)

    def _person_step(self, inner, world, c):
        """12-22: {robot_verb: person-load | person-unload, args: [flask, place]} - a step the text world gives to the lab's person (a
        flask set into / taken out of an instrument whose fixed head no hand passes it through), carried out in the scene by the build's
        own handler of it (mya4_setup.run: out of its slot hold, written at the place with what rides on it, the zone's hold takes it).
        The robot body holds still meanwhile; no robot verb, nothing judged."""
        from matterix_tasks.chemlab_embodied import mya4_setup as M4

        verb, args = str(c.get("robot_verb")), [str(a) for a in c.get("args") or []]
        if verb not in M4.VERBS or len(args) < 2 or args[0] not in (getattr(inner.scene, "containers", None) or {}):
            return {"robot_verb": verb, "args": args, "skipped": "not a person's step of a container this scene has"}
        ad, had = self.SC.STATE["adapter"], inner.__dict__.get("hold")
        bs, proxy = self.body[0], self.body[1]

        def hold(seconds):
            n_env = max(1, int(float(seconds) / float(getattr(inner, "dt", 0.0) or proxy.dec * float(ad.physics_dt))))
            ad.hold(bs, n_env * int(proxy.dec))
        inner.hold = hold
        try:
            res = M4.run(inner, world, verb, args, {}, {})
        finally:
            if had is None:
                inner.__dict__.pop("hold", None)
            else:
                inner.hold = had
        det = dict(getattr(res, "details", None) or (M4.LOG[-1] if M4.LOG else {}))
        loc = self._location(inner, args[1])
        if args[0] in world.containers and isinstance(loc, dict):
            world.containers[args[0]].location = dict(loc)
        return {"robot_verb": verb, "args": args, "after": self._fact(args[0]), "riders": det.get("riders"), "seat": det.get("seat"),
                "xy_err_mm": det.get("xy_err_mm"), "dz_mm": det.get("dz_mm"), "tilt_deg": det.get("tilt_deg"), "scene": det.get("scene")}

    def readout(self, names):
        return self.Q.submit(lambda: self._readout(names), timeout=600.0)

    def _readout(self, names):
        out = {}
        for n in names:
            try:
                out[n] = self._fact(n)
            except Exception as exc:  # noqa: BLE001
                out[n] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        return out

    def _fact(self, name):
        import numpy as np

        inner = self._inner()
        sc = inner.scene
        base = name.split(":")[0]
        if base in (getattr(sc, "cylinders", None) or {}):                         # 12-20: the valve's joint (the judge's reading)
            from rua.skills.valve import state as VS

            return VS.read(inner, base)
        if base in getattr(sc, "containers", {}):
            n = sc.containers[base]
            held = bool(inner.held(n))
            loc, text, nums = inner.where(n)
            p, q = inner.pose(n)
            cap = None
            try:
                cap = bool(inner.cap_on(n)) if f"{n}_cap" in inner.env.scene.keys() else None
            except Exception:  # noqa: BLE001
                cap = None
            place = "hand" if held else (text if loc else ("floor" if float(p[2]) < 0.05 else "loose"))
            return {"place": place, "upright": float(inner.tilt_deg(q)) < 15.0, "capped": cap, "held": held, "body": f"scene:{n}",
                    "numbers": nums}
        art = self._articulation(base)
        if art is not None:
            a, key = art
            q = a.data.joint_pos
            q = (q.torch if hasattr(q, "torch") else q)[0].detach().cpu().numpy()
            names = list(a.joint_names)
            want = [j for j in names if ("door" in j or "sash" in j or "drawer" in j)]
            if ":" in name:
                part = name.split(":", 1)[1]
                want = [j for j in names if part in j] or want
            if not want:
                return {"missing": True, "why": f"{key} has no door / sash joint"}
            vals = {j: round(float(q[names.index(j)]), 4) for j in want}
            return {"joint": vals, "open": any(abs(v) > OPEN_RAD for v in vals.values()), "body": f"scene:{key}"}
        return self._room_fact(base, np)

    def _articulation(self, base):
        inner = self._inner()
        keys = set(inner.env.scene.keys())
        if base in keys:
            a = inner.env.scene[base]
            if hasattr(a, "joint_names"):
                return a, base
        from . import place as P

        for k, (unit, _path, _T) in (P.STATE.get("anchors", {}).get("units") or {}).items():
            room = P.STATE.get("room")
            if room is not None and (room.unit_of_place(base) == unit or room.unit_of_instrument(base) == unit) and k in keys:
                return inner.env.scene[k], k
        return None

    def _room_fact(self, base, np):
        """A room-only body: its pose from the room's free-body view (l6_runtime's), its place = the inventory home it stands at."""
        from . import place as P

        room, h = P.STATE.get("room"), P.STATE.get("hook")
        if room is None or h is None or h.follow is None:
            return {"missing": True}
        root = (P.STATE.get("root") or "") + "/L6/Labware/"
        names = h.follow.names
        if root + base not in names:
            return {"missing": True}
        tr = h.follow._tr()
        i = names.index(root + base)
        p, q = tr[i, :3], tr[i, 3:7]
        R = P.q2R(q)
        upright = float(R[2, 2]) > math.cos(math.radians(15.0))
        rp = (float(p[0]) - P.ROOM_OFFSET[0], float(p[1]) - P.ROOM_OFFSET[1], float(p[2]))
        place = "floor" if rp[2] < 0.05 else "loose"
        rec = room.record(base)
        if rec is not None:
            M = np.asarray(rec["M"], float)
            if math.hypot(M[0, 3] - rp[0], M[1, 3] - rp[1]) < PLACE_TOL_M:
                place = f"{rec['place']}:{rec['position']}"
        cap = root + base + "_cap"
        cap_m = None
        if cap in names:
            cap_m = round(float(np.linalg.norm(tr[names.index(cap), :3] - p)), 4)
        return {"place": place, "upright": upright, "capped": None, "cap_to_body_m": cap_m, "held": False, "body": f"room:/World/L6/Labware/{base}",
                "note": "room-only body: no build rule on it (not hosted by the carrier scene)"}
