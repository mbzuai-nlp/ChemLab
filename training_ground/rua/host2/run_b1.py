"""bridges1 smokes of host2 (no model), driven one action at a time: the driver decides the next action from the last outcome, as a
sensible agent would (step, stand point, hand, via-points); nothing about the scene, its rules, thresholds or judges is changed.
Every call and its outcome is appended to rua/host2/checks/<body>_b1_<tag>.jsonl (the only artefact; not a program for training).

    python -m rua.host2.run_b1 PORT BODY TAG reset STEP_ID           open an episode (the id is kept in the log)
    python -m rua.host2.run_b1 PORT BODY TAG act '<action json>'      one action
    python -m rua.host2.run_b1 PORT BODY TAG items | tips | check | close | state
    python -m rua.host2.run_b1 PORT BODY TAG item NAME                one item's box (action frame)
    python -m rua.host2.run_b1 PORT BODY TAG pick_check NAME [mark]   the scene's pick rule for an item (mark: its start position)
    python -m rua.host2.run_b1 PORT BODY TAG truth '<queries json>'   /rua/truth
    python -m rua.host2.run_b1 PORT BODY TAG note '<text>'            a line of the driver's reasoning into the log
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from rua.host2.client import Client, HostError
from rua.host2.run_r4 import KEEP

CHECKS = Path(__file__).resolve().parent / "checks"


class Log:
    def __init__(self, port, body, tag):
        self.c, self.body, self.tag = Client(int(port)), body, tag
        self.path = CHECKS / f"{body}_b1_{tag}.jsonl"
        self.ep = None
        if self.path.exists():
            for ln in self.path.read_text().splitlines():
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if r.get("ep"):
                    self.ep = r["ep"]
                if r.get("what") in ("close", "reset_refused"):
                    self.ep = None
                if r.get("what") == "act" and r.get("over"):
                    self.ep = self.ep        # an episode over at the cap stays readable (check / close)

    def put(self, what, **kw):
        rec = {"t": time.strftime("%H:%M:%S"), "what": what, **kw}
        CHECKS.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(json.dumps(rec, default=str)[:3000], flush=True)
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
        try:
            r = self.c.post("/rua/reset", {"step_task": sid})
        except HostError as e:
            self.put("reset_refused", step=sid, error=e.body, wall_s=round(time.time() - t, 1))
            return None
        self.ep = r["ep"]
        st = r["state"]
        sw = r["reset"].get("swap") or {}
        self.put("reset", step=sid, ep=self.ep, wall_s=round(time.time() - t, 1), reset_wall_s=r["reset"].get("wall_s"),
                 swap={k: v for k, v in sw.items() if k != "spawn"}, held_at_start=r.get("held_at_start"), facts=r.get("facts"),
                 instruction=r.get("instruction"), base=st.get("base", {}).get("u_m"),
                 hands={h: {"xyz": st["hands"][h]["xyz"], "holding": st["hands"][h].get("holding")} for h in st["hands"]})
        return r

    def act(self, a):
        t = time.time()
        try:
            r = self.c.post("/rua/act", {"ep": self.ep, "action": a})
        except HostError as e:
            self.put("act", action=a, error=e.body, wall_s=round(time.time() - t, 1))
            return None, None
        o, st = r["outcome"], r["state"]
        self.put("act", action=a, outcome={k: o.get(k) for k in KEEP if k in o},
                 hands={h: {"xyz": st["hands"][h]["xyz"], "holding": st["hands"][h].get("holding")} for h in st["hands"]},
                 u_m=(st.get("base") or {}).get("u_m"), over=st.get("over"))
        return o, st


def main(argv):
    port, body, tag, cmd = argv[0], argv[1], argv[2], argv[3]
    L = Log(port, body, tag)
    if cmd == "reset":
        L.reset(argv[4])
    elif cmd == "act":
        L.act(json.loads(argv[4]))
    elif cmd == "note":
        L.put("note", text=argv[4])
    elif cmd == "tips":
        L.post("tips", "/rua/x/tips")
    elif cmd == "items":
        L.post("items", "/rua/x/items", keep=lambda r: {"station": r.get("station"), "items": [{k: i.get(k) for k in ("name", "center", "size", "u_m", "where")}
                                                                                              for i in r.get("items", [])][:40]})
    elif cmd == "item":
        L.post("item", "/rua/x/item", {"name": argv[4]})
    elif cmd == "pick_check":
        L.post("pick_check", "/rua/x/pick_check", {"name": argv[4], "mark": len(argv) > 5 and argv[5] == "mark"})
    elif cmd == "truth":
        L.post("truth", "/rua/truth", {"queries": json.loads(argv[4])})
    elif cmd == "state":
        L.post("state", "/rua/observe", keep=lambda r: {"hands": {h: {k: r["state"]["hands"][h].get(k) for k in ("xyz", "holding", "opening_m")}
                                                                  for h in r["state"]["hands"]}, "base": {k: r["state"].get("base", {}).get(k) for k in ("u_m", "v_m", "station")}})
    elif cmd == "check":
        L.post("check", "/rua/check", keep=lambda r: r.get("readout"))
    elif cmd == "close":
        L.post("close", "/rua/close", keep=lambda r: {k: r.get(k) for k in ("readout", "sim_s", "wall_s")})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
