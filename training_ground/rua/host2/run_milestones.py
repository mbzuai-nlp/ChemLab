"""Coupling smoke checks of host2 on one body (no model; a few control calls written from the reset's facts and the train-only
/rua/x/keys and /rua/x/item routes).  Not a scripted program: each check runs once and records what happened, pass or not.

    python3 -m rua.host2.run_milestones PORT BODY m1|press|pick

  m1     l4_gc_calibration_curve_1/1/base  live reset of a task's first step; 5 s still; state; one move; tuck; one base along the line
  press  l4_dls_sol_1/2/press              (start: the bank's step start, whose one earlier call is `goto bench`) one press on the
                                           XPR204E's key_door_left; the scene's press rule (PressWatch) judges
  pick   l4_gc_calibration_curve_1/2/pick  (start: the same, earlier call `goto bench`) open, over the bottle, down, close, lift;
                                           the scene's pick rule judges
Results: rua/host2/checks/<BODY>_<check>.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from rua.host2.client import Client, HostError

CHECKS = Path(__file__).resolve().parent / "checks"
STEPS = {"m1": "l4_gc_calibration_curve_1/1/base", "press": "l4_dls_sol_1/2/press", "pick": "l4_gc_calibration_curve_1/2/pick"}
KEEP = ("control", "status", "reason", "steps", "sim_s", "message", "pos_err_mm", "rot_err_deg", "peak_force_n", "depth_m", "travel_m",
        "stop", "holding", "base_err_mm", "station", "u_m", "v_m", "contact", "opening_m", "fingers_stopped", "held")


class Run:
    def __init__(self, port, body, name):
        self.c, self.body, self.name = Client(port), body, name
        self.rec = {"body": body, "check": name, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "actions": []}
        self.ep = None

    def act(self, a):
        t = time.time()
        try:
            r = self.c.post("/rua/act", {"ep": self.ep, "action": a})
        except HostError as e:
            self.rec["actions"].append({"action": a, "error": e.body, "wall_s": round(time.time() - t, 1)})
            print("ACT ERROR", a.get("control"), e.body, flush=True)
            return None
        o = r["outcome"]
        self.state = r["state"]
        self.rec["actions"].append({"action": a, "outcome": {k: o.get(k) for k in KEEP if k in o}, "wall_s": round(time.time() - t, 1),
                                    "base": (self.state.get("base") or {}).get("pose_world"), "balance": self.state.get("balance")})
        print(a["control"], json.dumps(self.rec["actions"][-1], default=str)[:900], flush=True)
        return o

    def reset(self, sid):
        t = time.time()
        r = self.c.post("/rua/reset", {"step_task": sid})
        self.ep, self.state = r["ep"], r["state"]
        self.rec.update(step=sid, ep=self.ep, reset_wall_s=round(time.time() - t, 1), swap=r["reset"].get("swap"),
                        instruction=r.get("instruction"), facts=r.get("facts"),
                        start_state={k: r["state"].get(k) for k in ("base", "balance", "posture")})
        print("reset", sid, self.rec["reset_wall_s"], "s", flush=True)
        return r

    def readout(self):
        self.rec["readout"] = self.c.post("/rua/check", {"ep": self.ep}).get("readout")
        print("readout", json.dumps(self.rec["readout"], default=str)[:1500], flush=True)

    def save(self):
        if self.ep:
            try:
                out = self.c.post("/rua/close", {"ep": self.ep})
                self.rec["close"] = {k: out.get(k) for k in ("readout", "sim_s", "wall_s")}
            except HostError as e:
                self.rec["close"] = {"error": e.body}
        CHECKS.mkdir(parents=True, exist_ok=True)
        p = CHECKS / f"{self.body}_{self.name}.json"
        p.write_text(json.dumps(self.rec, indent=1, default=str))
        print("saved", p, flush=True)


def _rest_contact(R):
    hands = R.state.get("hands") or {}
    R.rec["rest_contact"] = {h: {"finger_contact": (hands.get(h) or {}).get("finger_contact"), "contact": (hands.get(h) or {}).get("contact")} for h in hands}


def run_m1(R):
    R.reset(STEPS["m1"])
    _rest_contact(R)
    if R.body == "unitree_h2plus":
        R.rec["rest_drift_lab"] = R.c.post("/rua/x/rest_drift", {"ep": R.ep, "seconds": 5.0})
        print("rest_drift", json.dumps(R.rec["rest_drift_lab"])[:600], flush=True)
    n = 300 if R.body == "unitree_g1d_dex3" else 125          # 2 x 2.5 s (G1-D: physics steps at 1/120; H2 Plus: control steps of 0.02 s)
    R.act({"control": "hold", "steps": n})
    R.act({"control": "hold", "steps": n})
    h = R.state["hands"]["right"]["xyz"]
    R.act({"control": "move", "hand": "right", "xyz": [h[0] + 0.05, h[1], h[2] + 0.10]})
    R.act({"control": "tuck", "hand": "both"})
    u = float((R.state.get("base") or {}).get("u_m") or 0.0)
    R.act({"control": "base", "station": "bench", "u_m": round(u + 0.30, 3)})
    R.act({"control": "base", "station": "storage", "u_m": 0.0})
    R.act({"control": "hold", "steps": n})
    R.readout()


def run_press(R):
    R.reset(STEPS["press"])
    _rest_contact(R)
    k = R.c.post("/rua/x/keys", {"ep": R.ep})
    R.rec["keys"] = k
    R.act({"control": "tuck", "hand": "both"})
    R.act({"control": "base", "station": k["station"], "u_m": k["keys"]["key_door_left"]["u_m"]})
    key = R.c.post("/rua/x/keys", {"ep": R.ep})["keys"]["key_door_left"]
    R.rec["key_after_base"] = key
    hand = "left" if key["xyz"][1] > 0 else "right"
    R.act({"control": "press", "hand": hand, "xyz": key["xyz"], "axis": key["axis"], "finger": "index"})
    R.readout()


def run_pick(R):
    R.reset(STEPS["pick"])
    _rest_contact(R)
    its = R.c.post("/rua/x/items", {"ep": R.ep})["items"]
    R.rec["items_seen"] = len(its)
    R.rec["items_list"] = [{k: i[k] for k in ("name", "center", "size", "where")} for i in its][:40]
    # an item standing on the bench top itself (bench / bench_pad, not a shelf, rack or holder), within 0.65 m forward of the body's
    # frame origin (the bench front is 0.30-0.33 m ahead of it), small enough for one hand
    cand = [i for i in its if max(i["size"][0], i["size"][1]) <= 0.10 and 0.03 <= i["size"][2] <= 0.30 and abs(i["bottom_z"] - 0.857) < 0.03
            and str(i.get("where") or "").split(":")[0] in ("bench", "bench_pad") and i["center"][0] <= 0.65]
    if not cand:     # this bench holds nothing loose on its top: an item standing in a rack on it (the nearest one forward)
        cand = [i for i in its if max(i["size"][0], i["size"][1]) <= 0.10 and 0.03 <= i["size"][2] <= 0.30 and i["center"][0] <= 0.70
                and "rack" in str(i.get("where") or "").split(":")[0]]
        R.rec["item_rule"] = "no loose item on the bench top; nearest item standing in a rack"
    if not cand:
        R.rec["error"] = "no graspable item standing on the bench top at this station"
        return
    it = cand[0]
    name = it["name"]
    R.rec["item"] = it
    R.act({"control": "tuck", "hand": "both"})
    R.act({"control": "base", "station": R.c.post("/rua/x/items", {"ep": R.ep})["station"], "u_m": it["u_m"]})
    it = [i for i in R.c.post("/rua/x/items", {"ep": R.ep})["items"] if i["name"] == name][0]
    R.rec["item_after_base"] = it
    R.c.post("/rua/x/pick_check", {"ep": R.ep, "name": name, "mark": True})
    c, sz = it["center"], it["size"]
    hand = "left" if c[1] > 0 else "right"
    top = c[2] + 0.5 * sz[2]
    shape = "pinch" if max(sz[0], sz[1]) < 0.04 else "power"
    R.act({"control": "hand", "hand": hand, "shape": shape, "value": 1.0})
    R.act({"control": "move", "hand": hand, "xyz": [c[0], c[1], top + 0.10], "yaw_deg": 0.0})
    R.act({"control": "move", "hand": hand, "xyz": [c[0], c[1], top - 0.04], "yaw_deg": 0.0, "speed_m_s": 0.05})
    R.act({"control": "hand", "hand": hand, "shape": shape, "value": -1.0})
    R.act({"control": "move", "hand": hand, "xyz": [c[0], c[1], top + 0.06], "yaw_deg": 0.0, "speed_m_s": 0.05})
    R.rec["pick_rule"] = R.c.post("/rua/x/pick_check", {"ep": R.ep, "name": name})
    print("pick_rule", json.dumps(R.rec["pick_rule"], default=str)[:800], flush=True)
    R.act({"control": "actuate", "hand": hand, "tool": name, "action": "draw"})
    R.readout()


def main(argv):
    port, body, which = int(argv[0]), argv[1], argv[2]
    R = Run(port, body, which)
    try:
        globals()["run_" + which](R)
    except Exception as exc:  # noqa: BLE001
        R.rec["error"] = f"{type(exc).__name__}: {exc}"[:1500]
        print("ERROR", R.rec["error"], flush=True)
    finally:
        R.save()


if __name__ == "__main__":
    main(sys.argv[1:])
