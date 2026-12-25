"""eyes.py - the driver's side: the body's camera pictures now, as JPEG bytes, and what the cameras measure.

Eyes(url).frames(link): the host's /rua/vision/poses (through the step session's HostLink) -> the picture program's /render.
Eyes(url).locate(link, names) / .seen(link): the same poses -> the picture program's /locate: where a named thing is, in the
action frame, as the cameras see it now (locate.py); a thing no camera sees has no position.
12-23: RUA_CLOSE_VIEW=1: about(instruction, body, base) of the step session, then frames() gives two cut-outs around the things the step names, of
the cameras that show them best (zoom.py; the robot's own and two fixed ones a station), each with a line on what it shows; locate() and seen() use the same
cameras.  0 (default) = the body's three whole pictures.  A step whose things have no place in the room gets the three pictures too.
default() reads RUA_VISION_URL (unset = no pictures, the step session is then text only as before)."""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request


class EyesError(RuntimeError):
    pass


NO_FIXED = set()           # stations of this process where nothing nameable stands: no fixed cameras, not asked again


def close_view() -> bool:
    return os.environ.get("RUA_CLOSE_VIEW", "0") == "1"


GONE_WAIT_S = 90.0         # nobody listens there: the fleet's repair starts a picture program that died again within about 40 s (fleet.py eyes_up); the verb waits for it


class Eyes:
    def __init__(self, url, timeout=120.0, tries=3):
        self.url, self.timeout, self.tries = url.rstrip("/"), float(timeout), int(tries)
        self.n, self.wall, self.n_locate = 0, 0.0, 0
        self.step, self.note, self.keep = None, None, None

    def about(self, instruction, body, base):
        """What the step names, whose cameras they are, and base() -> where the robot stands now (the state's "base")."""
        from . import zoom as ZO
        names = ZO.things(instruction)
        real = ZO.real_cameras(body) if close_view() and names else None                  # a step that names nothing: the whole pictures and their note
        self.step = {"instruction": instruction, "things": names, "real": real, "base": base} if real else None
        self.note, self.keep = ZO.note() if real else None, None

    def _ask(self, path, body) -> dict:
        data, err, t0, k = json.dumps(body).encode(), None, time.time(), -1
        while k + 1 < self.tries or (isinstance(getattr(err, "reason", err), ConnectionError) and time.time() - t0 < GONE_WAIT_S):
            k += 1
            try:
                req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
                return json.loads(urllib.request.urlopen(req, timeout=self.timeout).read())
            except urllib.error.HTTPError as exc:
                err = exc
                if exc.code == 404:
                    break
            except Exception as exc:      # noqa: BLE001 - retried, then the caller decides
                err = exc
            time.sleep(min(6.0, 2.0 * (k + 1)))
        raise EyesError(f"no answer from the picture program {self.url}{path}: {type(err).__name__}: {err}")

    def frames(self, link) -> list:
        """-> [(camera name, jpeg bytes), ...] in the order of the body's cameras.json; with about(): two cut-outs, the name is then the whole line"""
        t0 = time.time()
        if self.step:
            shots = self._cut_out(link)
            if shots:
                self.n += 1
                self.wall += time.time() - t0
                return shots
        r = link._post("/rua/vision/poses")
        ans = self._ask("/render", {"geom": r["geom"], "poses": r["poses"], "cams": r["cams"], "marks": r.get("marks") or []})
        if len(ans.get("images") or {}) < len(r["cams"]):
            raise EyesError(f"no pictures from {self.url}: {str(ans)[:200]}")
        self.n += 1
        self.wall += time.time() - t0
        return [(c["name"], base64.b64decode(ans["images"][c["name"]])) for c in r["cams"]]

    def _cut_out(self, link) -> list:
        from . import zoom as ZO
        s = self.step
        for names in (False, True):                               # the table of names is sent once, when a station has no fixed cameras yet (zoom.fixed_pair)
            r = link._post("/rua/vision/poses", {"cams": s["real"], "find": s["things"], **({"names": True} if names else {})})
            if not r.get("frame") or all(t.get("why") for t in r.get("targets") or []):
                return []
            q = ZO.request(r, s["instruction"], s["base"]())
            place = (r["geom"], (q.get("station") or {}).get("name"))
            ans = self._ask("/render", {"geom": r["geom"], "poses": r["poses"], "cams": [], "marks": r.get("marks") or [], "zoom": {**q, "robot": r["cams"], "keep": self.keep, "no_pair": names or place in NO_FIXED}})
            z = ans.get("zoom") or {}
            if z.get("fixed") or place[1] is None or place in NO_FIXED:
                break
            if names:
                NO_FIXED.add(place)
        if not z.get("views"):
            return []
        self.keep = z["views"][0]["camera"]
        return [(ZO.label(v), base64.b64decode(ans["images"][f"zoom {k + 1}"])) for k, v in enumerate(z["views"])]

    def _measure(self, link, **what) -> tuple:
        if self.step:
            what["cams"] = self.step["real"]
        r = link._post("/rua/vision/poses", what)
        if not r.get("frame"):
            raise EyesError(r.get("named_error") or "this simulator does not serve names")
        self.n_locate += 1
        body = {"geom": r["geom"], "poses": r["poses"], "cams": r["cams"], "frame": r["frame"]}
        if self.step:
            from . import zoom as ZO
            q = ZO.request(r, None, self.step["base"]())
            body["zoom"] = {"station": q.get("station"), **({"third": True} if q.get("third") else {})}
        return r, body

    def locate(self, link, names) -> list:
        """One dict per name, in order: {"name", "kind", "seen": True, "xyz", "size_m", ..., "by": {camera: share}} in the action
        frame, or {"name", "seen": False, "why"}."""
        r, body = self._measure(link, find=list(names))
        T = r.get("targets") or []
        ask = [t for t in T if not t.get("why")]
        got = iter(self._ask("/locate", {**body, "targets": ask})["targets"] if ask else [])
        return [{"name": t["name"], "seen": False, "why": t["why"]} if t.get("why") else next(got) for t in T]

    def seen(self, link, limit=20) -> dict:
        """{"things": [{"name", "xyz", "by": [cameras]}] nearest first, "more": n not listed} of what the cameras see now."""
        r, body = self._measure(link, names=True)
        ans = self._ask("/locate", {**body, "names": r.get("names") or {}, "targets": r.get("parts") or [], "near_xyz": r["cams"][0]["pos"], "last": r.get("last") or [],
                                    "limit": limit})
        rows = [{"name": t["name"], "xyz": t["xyz"], "by": sorted(t["by"])} for t in ans.get("targets") or [] if t.get("seen")]
        return {"things": (ans.get("seen") or []) + rows, "more": max(0, int(ans.get("seen_total") or 0) - len(ans.get("seen") or []))}


def default():
    url = os.environ.get("RUA_VISION_URL")
    return Eyes(url) if url else None
