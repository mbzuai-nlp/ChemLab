"""12-22: a step that is already done when it begins (a door found open, a line that is off already) is judged as it stands: no turn is
asked, the row carries no weight, and everything that reads the rows takes one without turns.  No simulator, no model."""
import json
from types import SimpleNamespace as NS

import pytest

from rua.host2 import step_session as SS
from rua.host2.labtask import run as LR
from rua.rl_lab import reward as R
from rua.tests import test_why_pipette_1222 as TP

SPEC = {"k": 9, "verb_class": "door", "instruction": "Open the door of acids_cabinet to 1.571 rad.", "station": "acids"}


@pytest.mark.parametrize("first, asked", [({"phi": 1.0, "stage": "done"}, False), ({"phi": 0.95, "stage": "swing"}, True), ({"lost": "TimeoutError: x"}, True)])
def test_a_step_already_done_when_it_begins_takes_no_turn(first, asked):
    s, host = TP.session([TP.code("tuck()"), TP.code("done()")])
    s.link.reward = lambda: dict(first)
    r = s.run()
    assert r["error"] is None and bool(r["turns"]) is asked and bool(host.acts) is asked
    assert r["end"] == ("done" if asked else "given") and r["reward"][0]["turn"] == 0


class Client:
    """What the driver asks a simulator for one verb; end = (the judge's word, the signal read with it)."""

    def __init__(self, ok, phi):
        self.ok, self.phi, self.asked = ok, phi, []

    def get(self, _path):
        return {}

    def post(self, path, body=None):
        self.asked.append(path)
        if path.endswith("/verb"):
            return {"step_task": "t/v9/door", "verb_class": "door", "instruction": SPEC["instruction"], "facts": "- F", "state": {"hands": {"left": {"holding": "flask"}}}}
        if path.endswith("/x/reward"):
            return {"phi": 1.0, "stage": "done", "terms": {}}
        if path.endswith("/end_verb"):
            return {"readout": {"success": self.ok, "code": "OK" if self.ok else "DOOR_SHORT", "progress": self.phi}, "reward": {"phi": self.phi, "stage": "done" if self.ok else "swing"}, "verdict": {}}
        if path.endswith("/x/manual"):
            return {"text": "M"}
        raise AssertionError(path)


def row_of(ok, phi):
    c = Client(ok, phi)

    def model(_start):
        raise_ = lambda *a, **k: (_ for _ in ()).throw(AssertionError("the model was asked"))
        return NS(generate=raise_, provider="p", model="m")
    r = LR.HostRunner(c, model, log=lambda *a: None)
    r.ep = "e"
    v = r.run(SPEC, None)
    assert c.asked[-1].endswith("/end_verb") and v["turns"] == 0 and v["end"] == "given" and not v.get("infra")
    return v, {"round": 0, "ep": "e", "n": 4, "k": 9, "key": "0|" + SPEC["instruction"], "command": 0, "verb_class": "door", "verdict": {k: v.get(k) for k in ("success", "code", "progress", "end")}, "end": v["end"],
               "reward": v["reward"], "turns": v["turns"], "timing": v["timing"], "controls": v["controls"], "start": "far", "assisted": False}


def test_it_is_judged_as_it_stands_and_teaches_nothing():
    v, row = row_of(True, 1.0)
    assert v["success"] and v["in_hands"] == {"left": "flask"} and [(x["turn"], x["phi"]) for x in v["reward"]] == [(0, 1.0)]
    x = R.verb_of(row)
    assert x["given"] and x["w"] == 0.0 and x["outcome"] == 0.0 and x["ok"] and not x["infra"] and x["phi"] == [1.0] and R.turn_costs(x, {}) == []
    v, row = row_of(False, 0.7)                                         # it did not stay so while the judge waited: not done, still no turn, no training row
    x = R.verb_of(row)
    assert not v["success"] and not x["given"] and x["turns"] == 0 and x["R"] == 0.0 and x["phi"] == [0.7]


def test_a_round_with_such_rows_is_scored_planned_and_shown(tmp_path):
    from rua.rl_lab import nearstart as NS_, progress as P, reward_check as RC
    d = tmp_path / "drivers" / "slot1"
    d.mkdir(parents=True)
    (tmp_path / "fleet.json").write_text(json.dumps({"driver": {"task": "t"}, "slots": {"1": {}}}))
    gone = dict(row_of(True, 1.0)[1], n=6, k=98, key="0|gone", verb_class="pipette", end="not_available", verdict={"success": False, "code": "NO_TOOL_PLAN"}, reward=[{"turn": 0, "phi": 0.0, "stage": "not_available"}])
    tried = dict(row_of(True, 1.0)[1], n=7, k=10, key="0|tried", end="done", turns=2, reward=[{"turn": t, "phi": p} for t, p in enumerate((0.1, 0.5, 1.0))], timing=[{"turn": 1, "n_prims": 1}, {"turn": 2, "n_prims": 1}],
                 controls=["move:reached"])
    rows = [row_of(True, 1.0)[1], dict(row_of(False, 0.7)[1], n=5, k=11, key="0|slipped"), gone, tried]
    (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls = [{"reply": "x", "prompt": [], "meta": {"round": 0, "ep": "e", "key": "0|tried", "k": 10, "turn": t, "verb_class": "door", "step_task": "t/v10/door"}} for t in (1, 2)]
    (d / "samples_r0000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in calls))
    for credit in ("returns", "gae"):
        st = R.score_round(tmp_path, 0, credit=credit)
        assert st["samples"] == 2 and st["asked"] == 2 and st["ok"] == 1 and st["shortcuts"]["already_done_at_start"] == 1 and len(st["not_available"]) == 1, st
    assert [t["key"] for t in P.tries(tmp_path)] == ["0|tried"] and P.lines(P.report(tmp_path)) is not None
    assert {c: {s: len(x) for s, x in m.items()} for c, m in NS_.tries(tmp_path).items()} == {"door": {"far": 1}}
    assert callable(getattr(RC, "main", None))


def test_the_outside_interface_keeps_the_last_reward_of_a_verb_followed_by_one_of_no_turns():
    from rua.rl_lab import env as E
    t = E._Talk(lambda m: None, None, E.turn_reward)
    t.asked = 1
    t.verb(dict(k=1, n=1, step=0, instruction="a", verb_class="door", verdict={"success": True}, turns=1, reward=[{"turn": 0, "phi": 0.2}, {"turn": 1, "phi": 1.0}], timing=[{"n_prims": 1}], controls=["move:reached"]))
    t.verb(dict(k=2, n=2, step=0, instruction="b", verb_class="door", verdict={"success": True}, turns=0, reward=[{"turn": 0, "phi": 1.0}], timing=[]))
    r, info = t.result(None)
    assert r == pytest.approx(0.8) and info["verb"]["k"] == 1 and [(b["key"], b["verdict"]["success"]) for b in info["between"]] == [("0|b", True)]
