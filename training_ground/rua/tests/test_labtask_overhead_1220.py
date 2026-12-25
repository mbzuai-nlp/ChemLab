"""12-20 round 2 (lab-task per-verb overhead): timing-only changes keep every result the same.

- phase_timer.timed: the same session class, its main-thread jobs timed by name (outermost only), values and errors passed through
- host_side: each verb's entry carries 'timing'; labtask.json is rewritten at most every WRITE_EVERY_S (and at open / finish / close),
  each entry appended to verbs.jsonl at once; the final file holds the same verbs / verdicts as with a rewrite per verb
- run.HostRunner: the body's manual fetched once per verb class (the same text the per-verb fetch gave)
No simulator, no model."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASK = "l6_lab1_gc_monitored_ester"


# ------------------------------------------------------------------------------------------------ phase_timer
class _Q:
    """Main-thread queue stand-in: runs a job on a worker thread (as the host's main thread would), returns / raises its result."""

    def __init__(self):
        self.owner = threading.current_thread()
        self.jobs = 0

    def on_owner(self):
        return threading.current_thread() is self.owner

    def submit(self, fn, *a, timeout=None, **k):
        box = {}

        def w():
            try:
                box["r"] = fn(*a, **k)
            except BaseException as exc:  # noqa: BLE001
                box["e"] = exc
        self.jobs += 1
        t = threading.Thread(target=w)
        t.start()
        t.join()
        if "e" in box:
            raise box["e"]
        return box["r"]


class _Base:
    """The EpisodeBase plumbing in small: _main on the queue; a start job in __init__; a job that calls _main again inside."""

    def __init__(self, q, d):
        self.q, self.dir, self.cleaned = q, d, 0
        self._main(self._start)

    def _main(self, fn, *a, **k):
        if self.q.on_owner():
            return fn(*a, **k)
        return self.q.submit(fn, *a, **k)

    def _start(self):
        self.started = True

    def nested(self):
        return self._main(lambda: 1 + self._main(lambda: 41))

    def fails(self):
        def boom():
            raise ValueError("physics said no")
        return self._main(boom)

    def _cleanup(self):
        self.cleaned += 1


def test_timed_session_same_values_and_errors(tmp_path):
    from rua.host2.labtask import phase_timer as PT
    T = PT.timed(_Base)
    q = _Q()
    s = T(q, str(tmp_path))
    assert s.started is True and isinstance(s, _Base)
    owner = threading.Thread(target=lambda: None)
    q.owner = owner                          # calls now come from 'another thread' (the HTTP thread): jobs go through the queue
    assert s.nested() == 42
    with pytest.raises(ValueError, match="physics said no"):
        s.fails()
    s._cleanup()
    assert s.cleaned == 1
    names = set(s.phase_s)
    assert any(n.endswith("_start") for n in names)
    assert any("nested" in n for n in names) and not any(n.count("lambda") > 1 for n in names)   # the inner job is not counted apart
    assert any("fails" in n for n in names)
    assert sum(s.phase_n.values()) == 3
    assert not (tmp_path / "profile.txt").exists()


def test_timed_session_profile_file(tmp_path, monkeypatch):
    from rua.host2.labtask import phase_timer as PT
    monkeypatch.setenv(PT.PROFILE_ENV, "1")
    s = PT.timed(_Base)(_Q(), str(tmp_path))
    s._cleanup()
    assert (tmp_path / "profile.txt").is_file() and "_start" in (tmp_path / "profile.txt").read_text()


# ------------------------------------------------------------------------------------------------ host_side record
def _verbs(n):
    out = []
    for k in range(1, n + 1):
        cls = "base" if k % 3 == 1 else ("pick" if k % 3 == 2 else "place")
        out.append({"verb_class": cls, "verb": cls, "args": [f"s{k}"], "station": f"s{k}", "item": f"vial_{k}",
                    "instruction": f"{cls} {k}", "k": k})
    return out


def _drive(h, ep, specs, fail_every=4):
    seen = []
    for spec in specs:
        st = h.post("/rua/labtask/verb", {"ep": ep, "spec": spec})
        h.post("/rua/act", {"ep": ep, "action": {"control": "done"}})
        e = h.post("/rua/labtask/end_verb", {"ep": ep})
        seen.append((st["facts"], st["instruction"], st["state"], e["verdict"], e["readout"]))
    return seen


def _host(tmp_path, every):
    from rua.host2.labtask import scene_port as SP
    from rua.host2.labtask import standin_host as SH
    port = SP.StandInPort(verdict=lambda row: True if row["n"] % 4 else {"code": "PICK_FAILED", "message": "not lifted"})
    h = SH.StandInHost(port, str(tmp_path))
    h.LT.WRITE_EVERY_S = every
    return h


def test_record_same_with_throttled_writes(tmp_path):
    out = {}
    for name, every in (("per_verb", 0.0), ("throttled", 3600.0)):
        h = _host(tmp_path / name, every)
        ep = h.post("/rua/labtask/open", {"task": TASK, "start_station": "pads_bench"})["ep"]
        seen = _drive(h, ep, _verbs(40))
        d = tmp_path / name / "rua_episodes" / ep
        mid = json.loads((d / "labtask.json").read_text())
        h.post("/rua/labtask/finish", {"ep": ep})
        h.post("/rua/close", {"ep": ep})
        rec = json.loads((d / "labtask.json").read_text())
        lines = [json.loads(x) for x in (d / "verbs.jsonl").read_text().splitlines()]
        out[name] = (seen, rec, lines, mid)
    a, b = out["per_verb"], out["throttled"]
    assert a[0] == b[0]                                            # facts, instruction, state, verdict, read-out: the same
    strip = lambda vs: [{k: v for k, v in e.items() if k not in ("timing", "wall_s")} for e in vs]   # noqa: E731
    assert strip(a[1]["verbs"]) == strip(b[1]["verbs"]) and len(b[1]["verbs"]) == 40
    assert strip(b[2]) == strip(b[1]["verbs"])                     # verbs.jsonl = the final record's verbs
    assert len(a[3]["verbs"]) == 40 and len(b[3]["verbs"]) == 0    # throttled: the mid-run file was the open one
    assert b[1]["finished"] is True and b[1].get("port_close") == {} and not any(k.startswith("_") for k in b[1])
    t = b[1]["verbs"][0]["timing"]
    assert {"session_s", "facts_s", "state_s", "close_s", "record_s"} <= set(t)
    codes = [e["verdict"]["code"] for e in b[1]["verbs"]]
    assert codes.count("PICK_FAILED") == 10 and codes.count("OK") == 30


def test_per_verb_record_cost_does_not_grow(tmp_path):
    """364 verbs (the GC-ester task): the record's cost per verb stays flat (the old rewrite grew with the run)."""
    h = _host(tmp_path, 3600.0)
    ep = h.post("/rua/labtask/open", {"task": TASK, "start_station": "pads_bench"})["ep"]
    _drive(h, ep, _verbs(364))
    vs = h.EP["labtask"]["verbs"]
    first = sum(e["timing"]["record_s"] for e in vs[:50]) / 50
    last = sum(e["timing"]["record_s"] for e in vs[-50:]) / 50
    assert last < max(0.005, 4 * first), (first, last)


# ------------------------------------------------------------------------------------------------ HostRunner manual cache
def test_manual_fetched_once_per_class(tmp_path):
    from rua.host2 import step_session as SS
    from rua.host2.labtask import run as LR
    from rua.host2.labtask import scene_port as SP
    from rua.host2.labtask import standin_host as SH
    h = SH.StandInHost(SP.StandInPort(), str(tmp_path), manual="(the body's manual)")
    r = LR.HostRunner(h, lambda st: SS.StandIn(["```python\ndone()\n```"]), out_dir=str(tmp_path / "s"), log=lambda m: None)
    r.start(TASK, None, "pads_bench")
    specs = _verbs(12)
    for s in specs:
        assert r.run(s, None)["success"] is True
    assert h.calls.count("/rua/x/manual") == len({s["verb_class"] for s in specs}) == 3
    sysd = [json.loads(p.read_text())["system"] for p in sorted((tmp_path / "s").glob("*.json"))]
    assert len(sysd) == 12 and all("(the body's manual)" in t for t in sysd)


def test_timer_names_no_robot():
    words = ("unitree", "g1d", "h2plus", "dex3", "franka", "panda")
    text = (ROOT / "rua/host2/labtask/phase_timer.py").read_text().lower()
    assert not [w for w in words if w in text]
