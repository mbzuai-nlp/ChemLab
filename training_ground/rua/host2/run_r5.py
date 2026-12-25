"""Round-5 smokes of host2 (no model), driven one action at a time like round 4 (rua/host2/run_r4.py, whose log class is reused):
the driver decides the next action from the last outcome, as a sensible agent would; nothing about the scene, its rules or its judges
is changed.  Every action and outcome is appended to rua/host2/checks/<body>_r5_<tag>.jsonl (the only artefact; not a scripted
program for training).

    python -m rua.host2.run_r5 PORT BODY TAG reset STEP_ID | act '<action json>' | keys | tips | check | items | close | note '<text>'
    python -m rua.host2.run_r5 PORT BODY TAG item NAME           a scene item's box now (/rua/x/item)
    python -m rua.host2.run_r5 PORT BODY TAG press2 [HOLD_S]     the two-key step l4_dls_sol_1/2/press with the hold measured on both keys
    python -m rua.host2.run_r5 PORT BODY TAG drive               G1-D: round 3's straight drive bench -> storage (the storage table is in the way)
"""
from __future__ import annotations

import json
import math
import sys
import time

from rua.host2 import run_r4
from rua.host2.client import HostError

run_r4.KEEP = tuple(run_r4.KEEP) + ("hold_force_n", "hold_peak_n", "touch_force_n", "held_s", "hold", "base_err_mm", "contact_limit", "moved_m", "phase")
STEP_PRESS = run_r4.STEP_PRESS
STEP_BASE = "l4_gc_calibration_curve_1/1/base"
G1D = "unitree_g1d_dex3"


class Log(run_r4.Log):
    def __init__(self, port, body, tag):
        super().__init__(port, body, tag)
        self.path = run_r4.CHECKS / f"{body}_r5_{tag}.jsonl"
        self.ep = None
        if self.path.exists():
            for ln in self.path.read_text().splitlines():
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if r.get("ep"):
                    self.ep = r["ep"]
                if r.get("what") == "close":
                    self.ep = None

    def act(self, a):
        t = time.time()
        try:
            r = self.c.post("/rua/act", {"ep": self.ep, "action": a})
        except HostError as e:
            self.put("act", action=a, error=e.body, wall_s=round(time.time() - t, 1))
            return None, None
        o, st = r["outcome"], r["state"]
        self.base = (st.get("base") or {}).get("pose_world") or (st.get("base") or {}).get("T_world_base")
        self.put("act", action=a, outcome={k: o.get(k) for k in run_r4.KEEP if k in o}, hands={h: st["hands"][h]["xyz"] for h in st["hands"]},
                 posture=st.get("posture"), u_m=(st.get("base") or {}).get("u_m"), base=self.base,
                 over=(st.get("episode") or {}).get("over") or st.get("over"), wall_s=round(time.time() - t, 1))
        return o, st

    def item(self, name):
        """The item's box in the action frame and, with the base pose of the last action's state, its centre in the world."""
        def keep(r):
            out = dict(r)
            b = getattr(self, "base", None)
            if isinstance(b, dict) and b.get("xyz") is not None and b.get("yaw_deg") is not None:
                c, yaw = r["center"], math.radians(b["yaw_deg"])
                out["center_world"] = [round(b["xyz"][0] + c[0] * math.cos(yaw) - c[1] * math.sin(yaw), 4),
                                       round(b["xyz"][1] + c[0] * math.sin(yaw) + c[1] * math.cos(yaw), 4), round(c[2], 4)]
            return out
        return self.post("item", "/rua/x/item", {"name": name}, keep=keep)


def _ok(o):
    return bool(o) and o.get("status") in ("reached", "contact", "done")


def press2(L, hold_s):
    """Both door keys of the balance with the right index finger from one base place between them, each press with hold_s: the way
    round 4 completed the step on each body (H2 Plus: whole-body moves; G1-D: posture first, then the arm alone)."""
    L.reset(STEP_PRESS)
    L.act({"control": "tuck", "hand": "both"})
    k = L.post("keys", "/rua/x/keys", keep=lambda r: {n: v for n, v in r["keys"].items() if n.startswith("key_door")})
    kk = k["keys"]
    u_mid = round((kk["key_door_left"]["u_m"] + kk["key_door_right"]["u_m"]) / 2, 4)
    L.act({"control": "base", "station": k["station"], "u_m": u_mid})
    kk = L.post("keys", "/rua/x/keys", keep=lambda r: {n: v for n, v in r["keys"].items() if n.startswith("key_door")})["keys"]
    _o, st = L.act({"control": "hold", "steps": 1})
    x0, y0, z0 = st["hands"]["right"]["xyz"]
    up = {"control": "move", "max_steps": 600, "hand": "right", "xyz": [x0, y0, max(z0 + 0.05, 1.05)], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "arm"}
    L.act(up)
    arm_only = L.body == G1D
    if arm_only:
        L.act({"control": "posture", "height_m": 0.25})
        L.act({"control": "posture", "lean_deg": 40})
    for name in ("key_door_left", "key_door_right"):
        p, ax = kk[name]["xyz"], kk[name]["axis"]
        via = {"control": "move", "max_steps": 600, "hand": "right", "xyz": [round(p[i] - ax[i] * 0.10 + (0.05 if i == 2 else 0.0), 5) for i in range(3)]}
        if arm_only:
            via.update(yaw_deg=0, pitch_deg=0, roll_deg=0, use="arm")
        L.act(via)                                           # a stop on the way is recorded; the press makes its own approach
        L.act({"control": "press", "hand": "right", "xyz": p, "axis": ax, "finger": "index", "hold_s": hold_s})
        L.post("tips", "/rua/x/tips", keep=lambda r: {"right_index": r["tips"]["right"]["index"], "hits": r.get("hits")})
        L.post("check", "/rua/check", keep=lambda r: r.get("readout"))
    L.post("close", "/rua/close", keep=lambda r: {k_: r.get(k_) for k_ in ("readout", "sim_s", "wall_s")})


def drive(L):
    """Round 3's 'stand' drive again (checks/unitree_g1d_dex3_r3_stand.json): tuck, 0.30 m along the bench line, then straight to the
    storage line at u 0 - the storage table stands on that way.  The table's box is read before and after."""
    L.reset(STEP_BASE)
    _o, st = L.act({"control": "hold", "steps": 1})
    for n in ("post_place_bench_storage", "post_place_bench_bench"):
        L.item(n)
    L.act({"control": "tuck", "hand": "both"})
    u = float((st.get("base") or {}).get("u_m") or 0.0)
    L.act({"control": "base", "station": "bench", "u_m": round(u + 0.30, 3)})
    L.item("post_place_bench_storage")
    L.act({"control": "base", "station": "storage", "u_m": 0.0})
    L.item("post_place_bench_storage")
    L.act({"control": "hold", "steps": 120})
    L.item("post_place_bench_storage")
    L.post("check", "/rua/check", keep=lambda r: r.get("readout"))
    L.post("close", "/rua/close", keep=lambda r: {k_: r.get(k_) for k_ in ("readout", "sim_s", "wall_s")})


def main(argv):
    port, body, tag, cmd = argv[0], argv[1], argv[2], argv[3]
    L = Log(port, body, tag)
    if cmd == "reset":
        L.reset(argv[4])
    elif cmd == "act":
        L.act(json.loads(argv[4]))
    elif cmd == "note":
        L.put("note", text=argv[4])
    elif cmd == "keys":
        L.post("keys", "/rua/x/keys")
    elif cmd == "tips":
        L.post("tips", "/rua/x/tips")
    elif cmd == "item":
        L.item(argv[4])
    elif cmd == "items":
        L.post("items", "/rua/x/items", keep=lambda r: {"station": r.get("station"), "items": [{k: i.get(k) for k in ("name", "center", "size", "where")} for i in r.get("items", [])]})
    elif cmd == "check":
        L.post("check", "/rua/check", keep=lambda r: r.get("readout"))
    elif cmd == "close":
        L.post("close", "/rua/close", keep=lambda r: {k: r.get(k) for k in ("readout", "sim_s", "wall_s")})
    elif cmd == "press2":
        press2(L, float(argv[4]) if len(argv) > 4 else 1.0)
    elif cmd == "drive":
        drive(L)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except HostError as e:
        print("HOST ERROR", str(e.body)[:600], flush=True)
        raise SystemExit(2)
