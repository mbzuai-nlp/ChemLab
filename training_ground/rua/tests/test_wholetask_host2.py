"""12-19 whole task on host2 (no simulator, no model): the gold gate's go-on (step_reset.advance), the whole-task bookkeeping
(rua/host2/wholetask_host.py), the per-step judge, the two-handed step session's namespace built from each body's contract, the
whole-task driver against a fake host, the executor's host2 route, and no robot names in the new code."""
import json
import threading
import time
import types
from pathlib import Path

import pytest

from rua.bodies._twohand import contract as TC
from rua.host2 import step_session as SS
from rua.host2 import wholetask_host as WT

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("unitree_g1d_dex3", "unitree_h2plus")
NEW_FILES = ("rua/host2/step_session.py", "rua/host2/wholetask.py", "rua/host2/wholetask_host.py", "rua/host2/sandbox.py",
             "rua/host2/verb_host.py")


def _rows(task, spec):
    return [{"id": f"{task}/{n}/{c}", "task": task, "n": n, "verb_class": c, "call": "goto" if c == "base" else "execute",
             "verb": "goto" if c == "base" else c, "args": [a], "instrument": None, "phase": None, "split": "train",
             "instruction": f"{c} {a}"} for n, c, a in spec]


# ------------------------------------------------------------------------------------------------ next-step bookkeeping


class _FakeSess:
    def __init__(self, d, acts):
        self.dir, self.over = d, "done"
        self.log = [{"i": i + 1, "action": a, "outcome": {"status": "reached", "steps": 10, "wall_s": 1.0}} for i, a in enumerate(acts)]


def test_episode_record_carries_every_step(tmp_path):
    rows = _rows("t", [(1, "base", "bench"), (2, "pick", "x")])
    wt = WT.new_record("ep1", rows[0], "body", {"speed": {"idle_skip": "1"}, "wall_s": 9.0}, str(tmp_path))
    s1 = _FakeSess(str(tmp_path), [{"control": "base", "station": "bench", "u_m": 0.0}, {"control": "done"}])
    WT.begin_step(wt, WT.step_row(rows[0], {"plan": {"to": "bench"}}), s1)
    WT.end_step(wt, s1, {"readout": {"success": True, "code": "OK", "progress": 1.0, "end": "done"}, "sim_s": 3.0, "wall_s": 2.0,
                         "primitive_counts": {"base": 1, "done": 1}}, "next")
    s2 = _FakeSess(str(tmp_path / "s2"), [{"control": "done"}])
    WT.begin_step(wt, WT.step_row(rows[1], {"plan": {"container": "x"}}), s2, between=[{"n": 3, "ok": True}], advance_wall_s=1.5)
    WT.end_step(wt, s2, {"readout": {"success": False, "code": "NOT_HELD", "progress": 0.0}, "sim_s": 0.5, "wall_s": 0.1}, "closed")
    WT.write(wt)
    rec = json.loads((tmp_path / "episode.json").read_text())
    assert [s["id"] for s in rec["steps"]] == ["t/1/base", "t/2/pick"]
    assert [s["verb_class"] for s in rec["steps"]] == ["base", "pick"]
    assert rec["steps"][0]["verdict"] == {"success": True, "code": "OK", "progress": 1.0}
    assert rec["steps"][1]["verdict"]["code"] == "NOT_HELD" and rec["steps"][1]["between_calls"] == [{"n": 3, "ok": True}]
    assert rec["steps"][0]["actions"][0]["action"]["control"] == "base" and rec["steps"][0]["sim_s"] == 3.0
    assert all("wall_s" in s for s in rec["steps"]) and rec["speed"] == {"idle_skip": "1"}
    assert WT.next_step_of(wt["steps"][-1], rows) is None and WT.next_step_of(wt["steps"][0], rows)["n"] == 2   # entries carry the task
    row = WT.episode_row(wt)
    assert row["kind"] == "task" and [s["success"] for s in row["steps"]] == [True, False]


def test_each_step_is_judged_by_its_own_pack(monkeypatch):
    """The session of a step judges with that step's class (rua.isaac.checks.check -> the class's skill pack)."""
    from rua.host2 import session as HS
    from rua.isaac import checks as CH

    seen = []
    monkeypatch.setattr(CH, "check", lambda cls, inner, step, ctx: seen.append(cls) or {"success": True, "code": "OK"})
    for c in ("base", "pick", "place"):
        s = HS.TwoHandSession.__new__(HS.TwoHandSession)
        s.step, s.ctx, s.over, s.counts, s.final = {"verb_class": c}, {}, "done", {"move": 1}, None
        s.ad = types.SimpleNamespace(grasp_w=lambda bs, h: __import__("numpy").zeros(3), holding=lambda bs, h: None,
                                     hands=lambda bs: ("left", "right"), observe=lambda bs: {"base": {}})
        s.bs, s.shape_cmd, s.inner = None, {}, object()
        s._hand_near = lambda: "left"
        s._o0 = lambda: __import__("numpy").zeros(3)
        s._readout()
    assert seen == ["base", "pick", "place"]


def test_host_routes_next_and_close_and_error_codes():
    from rua import api as A
    src = (ROOT / "rua/host2/host.py").read_text()
    assert '"/rua/next": r_next' in src and '"/rua/close": r_close' in src
    assert "SR.advance(nxt)" in src and "TwoHandSession(s.inner, step_task=row" in src
    assert "FIRST_STEP_N" in src and "NOT_FIRST_STEP" in src                  # the reset rule stays
    for code in ("TASK_FINISHED", "TASK_STOPPED", "UNINDEXED_ROBOT_CALL", "NO_HELD_CALL"):
        assert code in A.HOST_ERRORS


# ------------------------------------------------------------------------------------------------ the gold gate goes on
class _Base:
    def execute(self, world, verb, args, kwargs, plan=None):
        return {"ok": True, "code": "OK", "real": verb}

    def goto(self, world, station):
        return {"ok": True, "code": "OK", "real": "goto"}

    def instrument(self, world, iid, phase, request):
        return {"ok": True, "code": "OK", "real": "instrument"}


def _gold(calls, out):
    from rua.isaac import step_reset as SR
    ex = SR.make_intercept_class(_Base)()

    def run():
        for c in calls:
            if c[0] == "goto":
                out.append(ex.goto(None, c[1]))
            elif c[0] == "instrument":
                out.append(ex.instrument(None, c[1], "before", {}))
            else:
                out.append(ex.execute(None, c[0], [c[1]], {}, {"container": c[1]}))
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


@pytest.fixture
def gate():
    from rua.isaac import step_reset as SR
    SR.NS["host"] = None
    SR.GATE.clear()
    yield SR
    SR.GATE.after = True
    SR.GATE.released.set()
    SR.GATE.closed.set()
    time.sleep(0.05)
    SR.GATE.clear()


def test_advance_holds_the_next_step_and_runs_instrument_calls_between(gate):
    SR = gate
    rows = _rows("t", [(1, "base", "bench"), (2, "pick", "x"), (4, "place", "bench_pad:P1")])
    out = []
    SR.GATE.target, SR.GATE.task_id = SR.target_of(rows[0]), "t"
    t = _gold([("goto", "bench"), ("pick", "x"), ("instrument", "bal"), ("place", "bench_pad:P1"), ("pick", "y")], out)
    assert SR.GATE.hit.wait(5) and SR.GATE.captured["verb"] == "goto"
    a = SR.advance(rows[1], timeout_s=5)
    assert a["captured"]["verb"] == "pick" and a["captured"]["plan"] == {"container": "x"} and a["between"] == []
    assert _code(out[0]) == "OK"                              # call n returned OK to the text world (verdict recorded, not enforced)
    b = SR.advance(rows[2], timeout_s=5)
    assert b["captured"]["verb"] == "place" and [x["n"] for x in b["between"]] == [3]
    assert out[2]["real"] == "instrument"                     # the instrument call between ran as the gold's own
    with pytest.raises(SR.ResetError) as e:
        SR.advance(rows[0], timeout_s=1)                      # not a later step
    assert e.value.code == "CONTRACT"
    SR.GATE.outcome = SR._outcome(True, "OK")
    SR.GATE.released.set()
    t.join(5)
    assert len(out) == 5 and _code(out[4]) == "RUA_STEP_OVER"   # after the last held step nothing runs


def _code(o):
    return o.get("code") if isinstance(o, dict) else getattr(o, "code", None)


def test_advance_refuses_robot_work_between_index_steps(gate):
    SR = gate
    rows = _rows("t", [(1, "base", "bench"), (3, "place", "p")])
    out = []
    SR.GATE.target, SR.GATE.task_id = SR.target_of(rows[0]), "t"
    t = _gold([("goto", "bench"), ("swirl", "x"), ("place", "p")], out)
    assert SR.GATE.hit.wait(5)
    with pytest.raises(SR.ResetError) as e:
        SR.advance(rows[1], timeout_s=5)
    assert e.value.code == "UNINDEXED_ROBOT_CALL"
    t.join(5)
    assert [_code(o) for o in out[1:]] == ["RUA_STEP_OVER", "RUA_STEP_OVER"]   # the gold's robot verb never ran


# ------------------------------------------------------------------------------------------------ the step session
class _Link:
    def __init__(self, body):
        from rua.host2 import bodies as B
        from rua.host2 import manual as M
        self.spec, self.body, self.acts = B.get(body).spec, body, []
        self._manual = M.text(body)

    def info(self):
        return {"controls": list(TC.CONTROLS), "caps": {"max_primitives": 60, "step_wall_s": 3600}}

    def manual(self, verb_class):
        return self._manual

    def act(self, action):
        try:
            a = TC.validate_action(action, self.spec)
        except TC.ContractError as exc:
            raise SS.SB.ActionError(f"CONTRACT: {exc}") from None
        self.acts.append(a)
        over = "done" if a["control"] == "done" else None
        return {"outcome": {"control": a["control"], "status": "done" if over else "reached", "steps": 5}, "state": {"over": over, "hands": {}}}

    def observe(self):
        return {"state": {"hands": {"left": {"xyz": [0.3, 0.2, 1.0], "holding": None}}, "base": {"u_m": 0.0}}}


@pytest.mark.parametrize("body", NAMES)
def test_session_namespace_is_the_bodys_contract(body):
    link = _Link(body)
    s = SS.StepSession(link, {"step_task": "t/1/base", "verb_class": "base", "instruction": "Move the robot to bench.", "facts": "- f",
                              "state": {}}, SS.StandIn([]))
    assert set(s.box.table) == set(TC.CONTROLS) | {"state"}
    for c in TC.CONTROLS:
        sig = s.box.table[c][1]
        assert all(f in sig for f in TC.FIELDS[c]), (c, sig)
        assert set(SS.positional(c)) == set(TC.REQUIRED[c]), c
        assert s.box.table[c][2], f"no meaning for {c} in the contract text"
    text = s.system()
    assert link._manual.strip()[:200] in text and all(s.box.table[c][1] in text for c in TC.CONTROLS)


@pytest.mark.parametrize("body", NAMES)
def test_standin_session_runs_controls_through_the_contract(body, tmp_path):
    link = _Link(body)
    shape = sorted(k for k, v in link.spec.shapes.items() if v.get("aperture_max_m"))[0]
    replies = ["```python\nr = base('bench', 0.5)\nr['status']\n```",
               "```python\nhold(steps='long')\n```",                                    # the contract refuses: ActionError (a number outside its range is set to the nearest allowed one)
               "```python\ntry:\n    hold('long')\nexcept ActionError as e:\n    print('refused')\nhand('left', '" + shape + "', value=1.0)\nstate()\n```",
               "```python\ndone()\nprint('not reached')\n```"]
    s = SS.StepSession(link, {"step_task": "t/1/base", "verb_class": "base", "instruction": "i", "state": {}}, SS.StandIn(replies),
                       out_dir=str(tmp_path))
    r = s.run()
    assert [a["control"] for a in link.acts] == ["base", "hand", "done"]
    assert r["end"] == "done" and r["done_called"] and r["turns"] == 4 and r["errors"] == 1
    fb = [it["text"] for it in s.items if it["kind"] == "result"]
    assert "'reached'" in fb[0] and "ActionError" in fb[1] and "refused" in fb[2] and "not reached" not in fb[3]
    assert (tmp_path / "t__1__base.json").is_file()


# ------------------------------------------------------------------------------------------------ the whole-task driver
class _FakeHost:
    def __init__(self, n_steps=3):
        self.n, self.k, self.calls = n_steps, 1, []

    def _start(self):
        c = ("base", "pick", "place", "pick")[self.k - 1]
        return {"ep": "e1", "step_task": f"t/{self.k}/{c}", "verb_class": c, "instruction": c, "facts": "", "state": {},
                "n": self.k, "last_step": self.k == self.n}

    def get(self, path):
        return {"controls": list(TC.CONTROLS), "caps": {}}

    def post(self, path, body=None):
        from rua.host2.client import HostError
        self.calls.append(path)
        if path == "/rua/reset":
            return self._start()
        if path == "/rua/next":
            if self.k >= self.n:
                raise HostError(409, {"error": "TASK_FINISHED", "message": "last step"})
            self.k += 1
            return self._start()
        if path == "/rua/x/manual":
            return {"text": "manual"}
        if path == "/rua/act":
            return {"outcome": {"status": "done"}, "state": {"over": "done"}}
        if path == "/rua/close":
            return {"steps": [{"n": i + 1} for i in range(self.k)], "task_finished": self.k == self.n, "readout": {"success": True}}
        raise AssertionError(path)


def test_driver_runs_reset_session_next_until_the_task_ends(tmp_path):
    from rua.host2 import wholetask as W
    h = _FakeHost(3)
    rec = W.run_task(h, "t/1/base", lambda st: SS.StandIn(["```python\ndone()\n```"]), out_dir=str(tmp_path))
    assert [s["verb_class"] for s in rec["steps"]] == ["base", "pick", "place"]
    assert rec["end"] == "task_finished" and rec["task_finished"] is True and rec["next_error"]["error"] == "TASK_FINISHED"
    assert h.calls.count("/rua/reset") == 1 and h.calls.count("/rua/next") == 3 and h.calls[-1] == "/rua/close"
    rec2 = W.run_task(_FakeHost(4), "t/1/base", lambda st: SS.StandIn(["```python\ndone()\n```"]), out_dir=str(tmp_path / "b"), max_steps=2)
    assert rec2["end"] == "max_steps" and len(rec2["steps"]) == 2


# ------------------------------------------------------------------------------------------------ chemlab terminal side
def test_executor_session_policy_routes_to_host2(monkeypatch, tmp_path):
    from robot_harness.executors import rua as RE
    from rua.host2 import verb_host as VH

    ex = RE.RuaExecutor(policy="session", fallback="scripted", rows_path=str(tmp_path / "tasks.jsonl"),
                        session_cfg={"backend": "standin", "standin_replies": ["```python\ndone()\n```"]})
    ex.task_id, ex.task_split, ex.ep_dir, ex.inner = "t", "train", str(tmp_path), object()
    made, attached = [], []

    (tmp_path / "v").mkdir()

    class FakeSess:
        dir = str(tmp_path / "v")
        log = []

        def facts(self):
            return "- a fact"

        def close(self):
            return {"readout": {"success": True, "code": "OK"}, "primitive_counts": {"done": 1}, "sim_s": 0.0}

    monkeypatch.setattr(VH, "HOOK", {"make": lambda row, sub, split: made.append((row, sub, split)) or FakeSess(),
                                     "url": "http://127.0.0.1:1"})
    monkeypatch.setattr(RE, "_va_attach", lambda sess, meta: attached.append(meta) or "v1", raising=False)
    monkeypatch.setattr(RE, "_va_detach", lambda ep: {"readout": {"success": True, "code": "OK"}, "primitive_counts": {"done": 1},
                                                      "sim_s": 0.0}, raising=False)
    ran = []
    monkeypatch.setattr(RE, "_run_host2_verb", lambda meta, cfg, sub: ran.append(meta) or {"end": "done", "turns": 1}, raising=False)
    row, rec = ex._run_session({"verb_class": "pick", "args": ["x"], "instruction": "Pick up x.", "verb": "pick"}, None)
    assert made and made[0][0]["verb_class"] == "pick" and made[0][2] == "train"
    assert attached and attached[0]["facts"] == "- a fact" and ran and ran[0]["ep"] == "v1"
    assert rec["end"] == "done" and rec["readout"]["success"] is True and rec["step_id"].startswith("t/")


# ------------------------------------------------------------------------------------------------ no robot names
def test_new_code_names_no_robot():
    words = ("unitree", "g1d", "g1_d", "g1-d", "h2plus", "h2_plus", "h2 plus", "dex3", "franka", "panda")
    for f in NEW_FILES:
        text = (ROOT / f).read_text().lower()
        assert not [w for w in words if w in text], (f, [w for w in words if w in text])
