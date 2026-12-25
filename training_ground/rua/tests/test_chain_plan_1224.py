"""chains that grow with the run (rua/rl_lab/chainplan.py, "chain_plan" in control.json).  Not set: rest.json and the loop's commands are the same bytes as before."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "rua" / "tests")]
from rua.rl_lab import chainplan as CP, chains as CH, curriculum as CU, fleet as FL, loop as LP  # noqa: E402
from test_chains_1223 import ALL, FLOORS, LIST, T1, T3, gate_of, hand, judged, run_of, tried  # noqa: E402

ROUND = {"share": [0.4, 0.8], "len": [5, 20], "by": "round", "at": [1, 11]}
OWN = {"share": [0.4, 0.8], "len": [5, 20], "by": "own", "at": [0.7, 0.9], "step": 0.2}


def rows(good=0.5):
    """Three ways through the first 90 steps, one step after the other by the model: so nearly every one begins on its own last step."""
    verbs = [x for x in FL.verb_list(T1) if x["verb_class"] != "base"][:90]
    return [dict(tried(x["n"], x, 1, (x["n"] * 7 + j) % 10 < 10 * good, turns=3 + x["n"] % 9), ep=f"e{j}") for j in range(3) for x in verbs]


def test_a_plan_is_read_from_a_dict_and_from_a_word_and_a_wrong_one_is_named():
    p = CP.plan_of("share=.4-.8,len=5-20,by=own,at=.7-.9,step=.2")
    assert p == CP.plan_of(OWN) == CP.plan_of(json.dumps(OWN)) and (p["link"], p["fail"], p["front"]) == ("list", "go", True)
    assert CP.plan_of("front=0")["front"] is CP.plan_of({"front": False})["front"] is False and CP.plan_of("front=1")["front"] is True
    assert CP.plan_of(None) is CP.plan_of({}) is CP.plan_of("") is None and CP.plan_of({"share": 0.6, "len": 10})["share"] == [0.6, 0.6]
    for bad in ({"shares": 1}, {"share": [0.4, 1.2]}, {"by": "luck"}, {"len": [1, 5]}, "share", {"at": [9, 1]}, {"share": "much"}, [1], {"share": []}, {"len": None}, {"front": "yes"}):
        with pytest.raises(ValueError):
            CP.plan_of(bad)


def test_by_the_round_it_goes_evenly_from_the_one_end_to_the_other():
    p = CP.plan_of(ROUND)
    got = [CP.now("nowhere", k, p, ["T"])["T"] for k in (1, 6, 11, 40)]
    assert [(x["share"], x["len"]) for x in got] == [(0.4, 5), (0.6, 12), (0.8, 20), (0.8, 20)]


def test_by_its_own_success_every_task_goes_its_own_way_in_small_steps_and_back():
    p, seen = CP.plan_of(OWN), {"A": [96.0, 100], "B": [40.0, 100]}
    a = CP.now("nowhere", 1, p, ["A", "B", "C"], {}, seen)
    assert a["A"]["x"] == 0.2 and a["A"]["share"] == 0.48 and a["A"]["len"] == 8 and a["B"]["x"] == a["C"]["x"] == 0.0 and a["C"]["tries"] == 0 and a["C"]["done"] == pytest.approx(0.68)
    b = CP.now("nowhere", 2, p, ["A", "B", "C"], {"1": a}, seen)
    assert b["A"]["x"] == 0.4 and CP.now("nowhere", 3, p, ["A"], {"1": a, "2": b, "3": a}, {"A": [10.0, 100]})["A"]["x"] == pytest.approx(0.2)      # never from a round's own entry; back when it falls
    assert CP.now("nowhere", 1, p, ["A"], {}, {})["A"] == {"x": 0.0, "share": 0.4, "len": 5} and CP.now("nowhere", 9, p, ["A"], {"8": b}, {})["A"]["x"] == 0.4      # nothing seen yet: it stays where it is


def test_over_the_edge_of_things_but_not_over_a_step_the_helper_does():
    flat = lambda r: [[n for a in x for n in a] for x in r]      # noqa: E731
    assert flat(CH.runs(LIST, ALL)) == [[2, 3, 5, 6, 7, 8, 9, 10, 11], [12], [13, 14, 15], [16, 18]]
    assert flat(CH.runs(LIST, ALL, link="list")) == [ALL] and [16, 18] in CH.runs(LIST, ALL, link="list")[0]                    # the key presses are stepped over
    assert flat(CH.runs(LIST, [n for n in ALL if n != 12], link="list")) == [[2, 3, 5, 6, 7, 8, 9, 10, 11], [13, 14, 15, 16, 18]]


def test_without_a_plan_nothing_differs_and_with_one_the_calls_stay_the_same(tmp_path):
    a, b, c = (run_of(tmp_path / w, rows()) for w in "abc")
    CU.plan(a, 2, 0.3, 0.05, said=FLOORS, chains=0.4, chain_len=5, chain_fail="end")
    CU.plan(b, 2, 0.3, 0.05, said=FLOORS, chains=0.4, chain_len=5, chain_fail="end", chain_plan=None)
    assert (a / "gate" / "rest.json").read_bytes() == (b / "gate" / "rest.json").read_bytes() and "chain_plan" not in json.loads((a / "gate" / "rest.json").read_text())
    d1 = CU.plan(c, 2, 0.3, 0.05, said=FLOORS, chain_plan=CP.plan_of(dict(ROUND, at=[2, 3])))
    d2 = CU.plan(c, 3, 0.3, 0.05, said=FLOORS, chain_plan=CP.plan_of(dict(ROUND, at=[2, 3])))
    assert d1["chain_fail"] == "go" and [d2["chain_plan"][k][T1]["len"] for k in "23"] == [5, 20] and sorted(d2["chain_plan"]) == ["2", "3"]
    small, big = d2["chains"]["2"][T1], d2["chains"]["3"][T1]
    assert max(map(len, big)) > max(map(len, small)) and sum(map(len, big)) > 1.4 * sum(map(len, small))
    asked = [sum(x[0] for x in d["asked"][k][T1].values()) for d, k in ((d1, "2"), (d2, "3"))]
    assert abs(asked[0] - asked[1]) < 0.25 * asked[0]                                              # the calls are what they were, so the tries nearly
    for t in (T1, T3):
        assert all(n not in d2["rounds"]["3"][t] for ch in d2["chains"]["3"][t] for n in ch)


def test_the_front_is_always_asked_as_far_as_the_round_says_and_costs_no_more(tmp_path):
    a, b = (run_of(tmp_path / w, rows()) for w in "ab")
    no, yes = (CU.plan(r, 2, 0.3, 0.05, said=FLOORS, chain_plan=CP.plan_of({"share": 0.6, "len": 12, "front": f})) for r, f in ((a, False), (b, True)))
    may = [x["n"] for x in FL.verb_list(T1, FL.verbs_file(T1, None)) if x["verb_class"] != "base" and FLOORS.get(x["verb_class"], 1) > 0]
    from rua.host2.labtask import doable as DO
    cannot, raw = DO.impossible(CU.BODY, T1), [v for c in json.loads(Path(FL.verbs_file(T1, None)).read_text())["commands"] for v in c.get("verbs") or []]
    can = [n for n in may if not cannot(raw[n - 1])]
    rest = {k: set(d["rounds"]["2"][T1]) for k, d in (("no", no), ("yes", yes))}
    assert not rest["yes"] & set(can[:12]) and rest["no"] & set(can[:12])                          # every one of the first 12 the body can do; without it some rest
    assert not any(c[0] < n < c[-1] for c in yes["chains"]["2"][T1] for n, x in enumerate(raw, 1) if x["verb_class"] not in ("base", "press") and n not in can)      # never over a step the helper does
    n = [sum(x[0] for x in d["asked"]["2"][T1].values()) for d in (no, yes)]
    assert abs(n[0] - n[1]) < 0.25 * n[0]
    assert len([n for c in yes["chains"]["2"][T1] for n in c]) == len({n for c in yes["chains"]["2"][T1] for n in c})      # no step in two chains
    assert [list(x) for x in CH.choose(LIST, *_plain(), 0.5)] == [list(x) for x in CH.choose(LIST, *_plain(), 0.5, link="things", front=False)]


def _plain():
    verbs = [{"n": n, "verb_class": LIST[n - 1]["verb_class"]} for n in ALL]
    return verbs, {n: 0.1 + n % 3 for n in ALL}, set(ALL[::2])


def test_by_own_success_from_a_runs_records(tmp_path):
    good, bad = run_of(tmp_path / "g", rows(1.0)), run_of(tmp_path / "b", rows(0.3))
    g, b = (CU.plan(r, 2, 0.3, 0.05, said=FLOORS, chain_plan=CP.plan_of(OWN))["chain_plan"]["2"] for r in (good, bad))
    assert g[T1]["x"] == 0.2 and g[T1]["tries"] > 100 and g[T1]["done"] == 1.0 and b[T1]["x"] == 0.0 and b[T1]["done"] < 0.7
    assert CU.plan(good, 3, 0.3, 0.05, said=FLOORS, chain_plan=CP.plan_of(OWN))["chain_plan"]["3"][T1]["x"] == 0.4      # the round before is remembered in rest.json


def test_a_slip_in_the_plan_does_not_cost_the_round_its_choice(tmp_path, capsys):
    r = run_of(tmp_path, rows())
    CU.main(["plan", "--run", str(r), "--round", "2", "--share", "0.3", "--explore", "0.05", "--chains", "0.4", "--chain-plan", '{"shares": 1}'])
    d = json.loads((r / "gate" / "rest.json").read_text())
    assert "NOT TAKEN" in capsys.readouterr().out and d["rounds"]["2"][T1] and d["chains"]["2"][T1] and "chain_plan" not in d and d["chain_fail"] == "end"


def test_in_a_chain_that_goes_on_a_step_done_after_a_miss_is_its_own_again(tmp_path):
    G, say = gate_of(tmp_path, "go")
    assert say(hand(2)) is None and judged(G, 2, False) and say(hand(3)) is None and not G.follows(hand(3)) and judged(G, 3, True)
    assert say(hand(5)) is None and G.follows(hand(5))
    G, say = gate_of(tmp_path / "x", "end") if (tmp_path / "x").mkdir() is None else None
    assert say(hand(2)) is None and judged(G, 2, False) and say(hand(3)) == "resting" and not G.follows(hand(5))


def test_the_loop_hands_it_on_and_says_what_came_of_it(tmp_path):
    base, said, log = {"focus": 0.3, "explore": 0.05, "focus_from": "", "floors": {}, "chains": 0.4, "chain_len": 5, "chain_fail": "end"}, [], []

    def rest(plan, out=None):
        (tmp_path / "gate").mkdir(exist_ok=True)
        (tmp_path / "gate" / "rest.json").unlink(missing_ok=True)

        def child(cmd, _out):
            said.append([str(x) for x in cmd])
            if out:
                (tmp_path / "gate" / "rest.json").write_text(json.dumps({"rounds": {"4": {T1: [1]}}, "asked": {"4": {T1: {"pick": [1, 2]}}}, **out}))
        LP.Loop.rest(NS(run=tmp_path, a=NS(**base, **plan), child=child, finish=lambda *_: 0, log=log.append), 4)
    rest({})
    rest({"chain_plan": None})
    rest({"chain_plan": OWN}, {"chain_plan": {"4": {T1: {"x": 0.2, "share": 0.48, "len": 8, "done": 0.81, "tries": 40}}}})
    rest({"chain_plan": {"shares": 1}}, {})
    assert said[0] == said[1] and said[2][:-2] == said[0] and said[2][-2] == "--chain-plan" and CP.plan_of(said[2][-1]) == CP.plan_of(OWN)
    assert any("round 4, chains: lab1_gc: 0.48 in chains of 8 (own steps done 0.81, 40 tries)" in x for x in log) and any("NOT taken" in x for x in log)
    assert "chain_plan" in LP.CONTROL and LP.parser().parse_args(["--run", "r", "--policy", "p", "--train-cards", "4"]).chain_plan is None
