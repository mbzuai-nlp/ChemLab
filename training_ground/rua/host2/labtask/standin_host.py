"""An in-process stand-in of a host2 host for lab-task runs with no simulator (tests, no-robot smokes): the real lab-task routes
(host_side.LabTaskRoutes) on a stand-in scene port, plus the core routes a step session uses (/rua/act, /rua/check, /rua/observe,
/rua/info, /rua/x/manual, /rua/close).  Same get / post interface as rua.host2.client.Client; errors as client.HostError with the
status of rua.api.HOST_ERRORS."""
from __future__ import annotations

import threading
from pathlib import Path

from rua.bodies._twohand import contract as TC


class _Err(Exception):
    def __init__(self, code, message=""):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


class StandInHost:
    def __init__(self, port, out_dir, body="standin-body", manual="(stand-in manual)"):
        from .host_side import LabTaskRoutes
        self.EP = {"id": None, "sess": None, "gold": None, "step": None, "split": None, "t_last": None, "reset": None, "t0": None,
                   "kind": None}
        self.rows, self.calls, self.manual_text = [], [], manual
        self.LT = LabTaskRoutes(self.EP, threading.RLock(), _Err, out_dir=out_dir, body=body, record=self.rows.append,
                                log=lambda m: None, port=port)
        self.other_log, self.others = Path(out_dir) / "next_places.log", 0
        port.other_step = self._other_step

    def _other_step(self, line):
        """A step that the task's own list has under another number (skills/_next_place.py): harmless here, so it goes to a file and the screen gets one line at the end (others_said).
        A room has no such file: there the line means that a thing's next place is not told, and it stays on the screen."""
        self.other_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.other_log, "a" if self.others else "w") as f:
            f.write(line + "\n")
        self.others += 1

    def others_said(self):
        if self.others:
            print(f"[rua] next places: {self.others} steps asked differ from the task's list, see {self.other_log}; harmless on the stand-in, explained in rua/GUIDE.md", flush=True)

    def _sess(self, req):
        if self.EP["id"] is None or req.get("ep") != self.EP["id"]:
            raise _Err("NO_EPISODE", "no open episode")
        return self.EP["sess"]

    def get(self, path):
        self.calls.append(path)
        if path == "/rua/info":
            return {"contract": "twohand", "controls": list(TC.CONTROLS), "caps": {"max_primitives": 60, "step_wall_s": 900}}
        if path == "/rua/health":
            return {"ok": True, "ep": self.EP["id"]}
        raise AssertionError(path)

    def post(self, path, body=None):
        from rua import api as A
        from rua.host2.client import HostError
        body = dict(body or {})
        self.calls.append(path)
        try:
            routes = self.LT.routes()
            if path in routes:
                return routes[path](body)
            if path == "/rua/close":
                return self.LT.r_close(body)
            if path == "/rua/x/manual":
                return {"text": self.manual_text}
            s = self._sess(body)
            if path == "/rua/act":
                try:
                    return s.act(body.get("action"))
                except TC.ContractError as exc:
                    raise _Err("CONTRACT", str(exc)) from None
                except Exception as exc:  # noqa: BLE001
                    if type(exc).__name__ == "EpisodeOver":
                        raise _Err("EPISODE_OVER", str(exc)) from None
                    raise
            if path == "/rua/check":
                return s.check()
            if path == "/rua/observe":
                return s.observe()
            if path == "/rua/next":
                raise _Err("CONTRACT", "/rua/next is for an episode this host started with /rua/reset")
            raise AssertionError(path)
        except _Err as e:
            raise HostError(A.HOST_ERRORS.get(e.code, (500, True))[0], {"error": e.code, "message": e.message}) from None
