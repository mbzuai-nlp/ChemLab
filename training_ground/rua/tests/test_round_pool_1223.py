"""12-23: a round is a number of model calls of all drivers together, nobody waits (gate.json "pool", loop.py --pool-calls); a verb counts in the round it ends in."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "rua/rl_lab")]

from rua.tests.test_round_overlap_1222 import _gate, _rounds, _verb  # noqa: E402


def test_a_driver_in_a_pool_never_waits_and_changes_with_the_gate(tmp_path, monkeypatch):
    drv, put = _gate(tmp_path, monkeypatch, round=3, quota_verbs=2, quota_calls=6, ahead=1, state="run", pool=30)
    assert [_verb(drv, i) for i in range(7)] == [3] * 7
    put(round=4)
    assert [_verb(drv, i) for i in range(7, 9)] == [4, 4] and drv.p["verbs_in_round"] == 2 and drv.p["calls_total"] == 27
    put(round=7)                                                        # it was away for some rounds
    assert _verb(drv, 9) == 7 and drv.coming() == 7
    put(pool=None)                                                      # back to quotas: as before
    assert [_verb(drv, i) for i in range(10, 13)] == [7, 8, "waits"]
    put(state="stop")
    assert _verb(drv, 12) == "stop"
    assert _rounds(tmp_path) == [3] * 7 + [4, 4, 7, 7, 8]


def test_a_verb_under_way_counts_in_the_round_it_ends_in(tmp_path, monkeypatch):
    drv, put = _gate(tmp_path, monkeypatch, round=3, quota_verbs=2, state="run", pool=30)
    ex = SimpleNamespace(n_verb=0, paused_since=None, paused_s=0.0, stopping=None)
    assert drv(ex, {"instruction": "x"}, SimpleNamespace(step=0))
    put(round=4)
    drv.verb({"step": 0, "instruction": "x", "verb_class": "pick", "n": 0, "k": 0, "turns": 3, "verdict": {"success": False, "code": "NO"}})
    r = json.loads((tmp_path / "d" / "verbs.jsonl").read_text())
    assert (r["round"], r["began"]) == (4, 3) and drv.counts_in() == 4
    assert _verb(drv, 1) == 4 and "began" not in json.loads((tmp_path / "d" / "verbs.jsonl").read_text().splitlines()[1])


def test_without_a_pool_the_row_keeps_the_round_it_began_in(tmp_path, monkeypatch):
    drv, put = _gate(tmp_path, monkeypatch, round=3, quota_verbs=2, state="run", ahead=1)
    ex = SimpleNamespace(n_verb=0, paused_since=None, paused_s=0.0, stopping=None)
    assert drv(ex, {"instruction": "x"}, SimpleNamespace(step=0))
    put(round=4)
    drv.verb({"step": 0, "instruction": "x", "verb_class": "pick", "n": 0, "k": 0, "turns": 3, "verdict": {"success": False, "code": "NO"}})
    r = json.loads((tmp_path / "d" / "verbs.jsonl").read_text())
    assert r["round"] == 3 and "began" not in r


def test_the_loop_counts_the_calls_of_all(tmp_path):
    import loop as LP
    p = lambda total, state="running", alive=True: ({"round": 5, "state": state, "calls_total": total}, alive)
    P = {"slot1": p(130), "slot2": p(45), "slot3": p(7), "slot4": p(0, "no_host"), "slot5": p(20, alive=False)}
    base = {"slot1": 100, "slot2": 40, "slot3": 90}                                     # slot 3's folder began anew, 4 and 5 came later
    over, why, _, c = LP.pool_over(P, 5, 62, base, 0.0, 100.0, 1000.0)
    assert over and why == "enough calls" and c == {"planned": 5, "live": 3, "calls": 62, "of": 62, "least": 0, "most": 30}
    assert not LP.pool_over(P, 5, 63, base, 0.0, 100.0, 1000.0)[0]
    assert LP.pool_over(P, 5, 63, base, 0.0, 1000.0, 1000.0)[:2] == (True, "longest time")


def test_the_loop_opens_a_pool_and_remembers_where_each_driver_stood(tmp_path):
    import loop as LP
    run = tmp_path / "r"
    (run / "drivers" / "slot1").mkdir(parents=True)
    (run / "drivers" / "slot1" / "progress.json").write_text(json.dumps({"calls_total": 17}))
    (run / "fleet.json").write_text(json.dumps({"slots": {"1": {}, "2": {}}}))
    a = LP.parser().parse_args(["--run", str(run), "--policy", "http://127.0.0.1:1/v1", "--train-cards", "5", "--pool-calls", "900"])
    a.ensure = ""
    lp = LP.Loop(a)
    lp.open(0)
    g = json.loads((run / "gate" / "gate.json").read_text())
    assert g["pool"] == 900 and lp.s["pool_from"] == {"slot1": 17, "slot2": 0}
    (run / "drivers" / "slot1" / "progress.json").write_text(json.dumps({"calls_total": 60}))
    lp.open(0)                                                          # opened again before the wait: the count goes on from where the round began
    assert lp.s["pool_from"]["slot1"] == 17
    lp.lock.close()
    b = LP.parser().parse_args(["--run", str(tmp_path / "q"), "--policy", "http://127.0.0.1:1/v1", "--train-cards", "5"])
    b.ensure = ""
    lq = LP.Loop(b)
    lq.open(0)
    assert "pool" not in json.loads((tmp_path / "q" / "gate" / "gate.json").read_text())


def test_the_scorer_finds_the_calls_of_a_verb_in_the_file_of_the_round_it_began_in(tmp_path):
    from rua.rl_lab import reward as RW
    d = tmp_path / "drivers" / "slot1"
    d.mkdir(parents=True)
    rows = [{"round": 3, "ep": "L", "k": 1, "key": "1|a", "verb_class": "pick", "turns": 1}, {"round": 4, "began": 3, "ep": "L", "k": 2, "key": "2|b", "verb_class": "pick", "turns": 1},
            {"round": 4, "ep": "L", "k": 3, "key": "3|c", "verb_class": "pick", "turns": 1}]
    sig = [{"turn": 0, "phi": 0.0, "events": []}, {"turn": 1, "phi": 0.4, "events": []}]
    (d / "verbs.jsonl").write_text("".join(json.dumps(dict(r, reward=sig, command=r["k"], instruction=r["key"], verdict={"success": False, "code": "NO"}, assisted=False)) + "\n" for r in rows))
    say = lambda k, rnd: json.dumps({"messages": [], "reply": "```python\nmove('left', [1, 0, 1])\n```", "reply_ids": [1], "reply_lp": [-0.1], "meta": {"ep": "L", "k": k, "turn": 1, "round": rnd, "policy": "it_0001", "verb_class": "pick"}}) + "\n"
    (d / "samples_r0003.jsonl").write_text(say(1, 3) + say(2, 3))
    (d / "samples_r0004.jsonl").write_text(say(3, 4))
    got = {}
    for k in (3, 4):
        RW.score_round(tmp_path, k, tmp_path / f"o{k}")
        got[k] = [json.loads(x)["meta"]["k"] for x in open(tmp_path / f"o{k}" / "samples.jsonl")]
    assert got == {3: [1], 4: [2, 3]}                                   # every call once
    left = {k: json.loads((tmp_path / f"o{k}" / "stats.json").read_text())["left_out"] for k in (3, 4)}
    assert left[3] == {"verb not judged": 1} and left[4] == {}          # round 3's file is read again for verb 2; its first call was scored in round 3 and is nobody's loss in round 4


def test_a_walk_before_the_first_asked_verb_has_the_gates_round(tmp_path, monkeypatch):
    """the row said {"round": null, "began": 1}, also without a pool"""
    for i, pool in enumerate((None, 30)):
        d = tmp_path / str(i)
        d.mkdir()
        drv, _put = _gate(d, monkeypatch, round=1, quota_verbs=2, state="run", pool=pool)
        drv.verb({"step": 0, "instruction": "Move the robot to X", "verb_class": "base", "by": "auto", "n": 0, "k": 0, "turns": 0, "verdict": {"success": True}})
        drv.verb({"step": 0, "instruction": "Pick up Y", "verb_class": "pick", "assisted": True, "n": 1, "k": 1, "turns": 0, "verdict": {"success": False, "code": "ASSISTED"}})
        rows = [json.loads(x) for x in open(d / "d" / "verbs.jsonl")]
        assert [r["round"] for r in rows] == [1, 1] and not any("began" in r for r in rows)
