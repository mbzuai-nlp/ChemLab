"""Round-4 smokes of host2 (no model), driven one action at a time: the driver decides the next action from the last outcome, as a
sensible agent would; nothing about the scene, its rules or its judges is changed.  Every action and outcome is appended to
rua/host2/checks/<body>_r4_<tag>.jsonl (the only artefact; not a scripted program for training).

    python -m rua.host2.run_r4 PORT BODY TAG reset STEP_ID      open an episode (the id is kept in the log)
    python -m rua.host2.run_r4 PORT BODY TAG act '<action json>' one action
    python -m rua.host2.run_r4 PORT BODY TAG keys | tips | check | items | close
    python -m rua.host2.run_r4 PORT BODY TAG note '<text>'      a line of the driver's reasoning into the log
    python -m rua.host2.run_r4 PORT BODY TAG reach               G1-D: round 3's whole-body reach over the bench, action for action
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from rua.host2.client import Client, HostError

CHECKS = Path(__file__).resolve().parent / "checks"
KEEP = ("control", "status", "reason", "steps", "sim_s", "message", "pos_err_mm", "rot_err_deg", "peak_force_n", "depth_m", "travel_m", "stop",
        "holding", "base_err_mm", "station", "u_m", "v_m", "contact", "est_force_n", "opening_m", "fingers_stopped", "held", "hit", "hit_peak", "watched",
        "contact_by", "contact_on", "contact_with", "contact_at", "contact_value", "contact_force_n", "contact_peak_n", "contact_peak_body_n",
        "touched", "force_at_stop_n", "retracted", "finger", "path", "wall_s")
STEP_PRESS = "l4_dls_sol_1/2/press"


class Log:
    def __init__(self, port, body, tag):
        self.c, self.body, self.tag = Client(int(port)), body, tag
        self.path = CHECKS / f"{body}_r4_{tag}.jsonl"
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

    def put(self, what, **kw):
        rec = {"t": time.strftime("%H:%M:%S"), "what": what, **kw}
        CHECKS.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(json.dumps(rec, default=str)[:2400], flush=True)
        return rec

    def post(self, what, path, body=None, keep=None):
        t = time.time()
        try:
            r = self.c.post(path, dict(body or {}, ep=self.ep))
        except HostError as e:
            self.put(what, error=e.body, wall_s=round(time.time() - t, 1))
            return None
        self.put(what, result=(keep(r) if keep else r), wall_s=round(time.time() - t, 1))
        return r

    def reset(self, sid):
        t = time.time()
        r = self.c.post("/rua/reset", {"step_task": sid})
        self.ep = r["ep"]
        st = r["state"]
        self.put("reset", step=sid, ep=self.ep, wall_s=round(time.time() - t, 1), swap=r["reset"].get("swap"),
                 base=(st.get("base") or {}).get("pose_world") or (st.get("base") or {}).get("T_world_base"), u_m=(st.get("base") or {}).get("u_m"),
                 hands={h: st["hands"][h]["xyz"] for h in st["hands"]}, posture=st.get("posture"))
        return r

    def act(self, a):
        t = time.time()
        try:
            r = self.c.post("/rua/act", {"ep": self.ep, "action": a})
        except HostError as e:
            self.put("act", action=a, error=e.body, wall_s=round(time.time() - t, 1))
            return None, None
        o, st = r["outcome"], r["state"]
        self.put("act", action=a, outcome={k: o.get(k) for k in KEEP if k in o}, hands={h: st["hands"][h]["xyz"] for h in st["hands"]},
                 posture=st.get("posture"), u_m=(st.get("base") or {}).get("u_m"), over=(st.get("episode") or {}).get("over") or st.get("over"))
        return o, st


def reach(L):
    """Round 3's G1-D press try 1 again (checks/unitree_g1d_dex3_r3_press.json, the try in which the tucked left arm was pressed into
    the bench top): tuck, base to the middle of the two door keys, the right hand up beside the body, the whole-body move to the point
    above key_door_left, the press.  Stops are recorded as they come; nothing is retried here."""
    L.reset(STEP_PRESS)
    L.act({"control": "tuck", "hand": "both"})
    k = L.post("keys", "/rua/x/keys", keep=lambda r: {n: v for n, v in r["keys"].items() if n.startswith("key_door")})
    kk = k["keys"]
    u_mid = round((kk["key_door_left"]["u_m"] + kk["key_door_right"]["u_m"]) / 2, 4)
    L.act({"control": "base", "station": k["station"], "u_m": u_mid})
    kk = L.post("keys", "/rua/x/keys", keep=lambda r: {n: v for n, v in r["keys"].items() if n.startswith("key_door")})["keys"]
    _o, st = L.act({"control": "hold", "steps": 1})
    x0, y0, z0 = st["hands"]["right"]["xyz"]
    L.act({"control": "move", "max_steps": 600, "hand": "right", "xyz": [x0, y0, max(z0 + 0.05, 1.05)], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "arm"})
    p, ax = kk["key_door_left"]["xyz"], kk["key_door_left"]["axis"]
    via = [p[0] - ax[0] * 0.10, p[1] - ax[1] * 0.10, p[2] - ax[2] * 0.10 + 0.05]
    L.put("note", text="the reach of round 3: whole-body move of the right hand to the point above key_door_left")
    L.act({"control": "move", "max_steps": 600, "hand": "right", "xyz": via})
    L.post("tips", "/rua/x/tips")
    L.act({"control": "press", "hand": "right", "xyz": p, "axis": ax, "finger": "index"})
    L.post("check", "/rua/check", keep=lambda r: r.get("readout"))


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
    elif cmd == "items":
        L.post("items", "/rua/x/items", keep=lambda r: {"station": r.get("station"), "items": [{k: i.get(k) for k in ("name", "center", "size", "where")} for i in r.get("items", [])]})
    elif cmd == "check":
        L.post("check", "/rua/check", keep=lambda r: r.get("readout"))
    elif cmd == "close":
        L.post("close", "/rua/close", keep=lambda r: {k: r.get(k) for k in ("readout", "sim_s", "wall_s")})
    elif cmd == "reach":
        reach(L)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
