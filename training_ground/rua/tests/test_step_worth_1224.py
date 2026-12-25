"""how often a step is asked follows what it gives a row of own steps in the whole task (rua/rl_lab/stepworth.py, "step_worth" in control.json).  Not set: rest.json and the loop's command are the same bytes as before."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "rua" / "tests")]
from rua.rl_lab import curriculum as CU, fleet as FL, loop as LP, stepworth as SW  # noqa: E402
from test_chains_1223 import FLOORS, T1, T3, run_of, tried  # noqa: E402

PLAN = SW.plan_of("top=4,every=10,min=20")


def rows():
    """Four tries of every hand step of the task; one step in seven is never done, one done half the time, the others three times in four or always."""
    return [dict(tried(x["n"], x, 1, j < {0: 0, 1: 2, 2: 3, 3: 3}.get(x["n"] % 7, 4), turns=3 + x["n"] % 9), ep=f"e{j}") for j in range(4) for x in FL.verb_list(T1) if x["verb_class"] != "base"]


def planned(run, k, plan=PLAN, **kw):
    return CU.plan(run, k, 0.3, 0.05, said=FLOORS, step_worth=plan, **kw)


def state(run):
    return json.loads((run / "gate" / "stepworth.json").read_text())


def test_a_plan_is_read_and_a_wrong_one_named():
    assert SW.plan_of("top=4") == SW.plan_of({"top": 4}) == SW.plan_of('{"top": 4}') == SW.SAID and SW.plan_of(None) is SW.plan_of({}) is SW.plan_of("") is None
    for bad in ({"tops": 4}, "top", {"top": 0.5}, {"every": 0}, {"first": 2}, {"top": "much"}, [4]):
        with pytest.raises(ValueError):
            SW.plan_of(bad)


def test_what_one_point_more_gives_is_the_rows_own_slope():
    ps = [0.9, 0.5, None, 0.8, 0.3, 0.95]

    def row(q, i):                                                      # own steps in a row from step i on, the helper's step stepped over
        return 0.0 if i == len(q) else row(q, i + 1) if q[i] is None else q[i] * (1 + row(q, i + 1))
    every = lambda q: sum(row(q, i) for i in range(len(q)) if q[i] is not None) / 5      # noqa: E731
    a, b = SW.gains(ps)
    for i, p in enumerate(ps):
        if p is None:
            assert a[i] == b[i] == 0.0
            continue
        up, down = ([*ps[:i], p + d, *ps[i + 1:]] for d in (1e-4, -1e-4))
        assert a[i] == pytest.approx((row(up, 0) - row(down, 0)) / 2e-4, abs=1e-6) and b[i] == pytest.approx((every(up) - every(down)) / 2e-4, abs=1e-6)
    w = SW.weights(ps)
    assert sum(w) / 5 == pytest.approx(1.0) and w[2] == 0.0 and w[1] == max(w)


def test_not_the_first_bench_only():
    ps = [0.8] * 100
    first, both = SW.weights(ps, 1.0), SW.weights(ps, 0.5)
    assert sum(first[:15]) > 90 and 40 < sum(both[15:]) < 60


def test_the_shares_keep_the_calls_and_the_bounds():
    s, w = {1: 1.0, 2: 0.05, 3: 0.4, 4: 0.2, 5: 0.6}, {1: 0.1, 2: 9.0, 3: 2.0, 4: 1.0, 5: 0.0}
    calls, most, least = {1: 6.0, 2: 12.0, 3: 8.0, 4: 7.0, 5: 5.0}, {1: 1.0, 2: 0.2, 3: 1.0, 4: 0.2, 5: 1.0}, {1: 0.35, 2: 0.05, 3: 0.1, 4: 0.05, 5: 0.15}
    t = SW.shares(s, w, calls, most, least)
    assert sum(t[n] * calls[n] for n in t) == pytest.approx(sum(s[n] * calls[n] for n in s), rel=1e-3) and all(least[n] - 1e-9 <= t[n] <= most[n] + 1e-9 for n in t) and t[2] == 0.2 and t[5] == 0.15


@pytest.mark.parametrize("chained", [False, True])
def test_the_asks_go_where_the_shares_say_and_the_rest_stays(tmp_path, chained):
    kw = {"chains": 0.4, "chain_len": 5, "chain_fail": "end"} if chained else {}
    a, b, c = (run_of(tmp_path / w, rows()) for w in "abc")
    CU.plan(a, 2, 0.3, 0.05, said=FLOORS, **kw)
    CU.plan(b, 2, 0.3, 0.05, said=FLOORS, step_worth=None, **kw)
    assert (a / "gate" / "rest.json").read_bytes() == (b / "gate" / "rest.json").read_bytes() and not (a / "gate" / "stepworth.json").exists()
    off, on = {}, {}
    for k in range(2, 12):
        for run, d, out in ((a, CU.plan(a, k, 0.3, 0.05, said=FLOORS, **kw), off), (c, planned(c, k, **kw), on)):
            for n in {v for v in range(1, 400)} - set(d["rounds"][str(k)][T1]):
                out[n] = out.get(n, 0) + 1
    x = state(c)[T1]
    ns = [int(n) for n in x["share"]]
    assert x["round"] == 2 and sorted(map(int, x["asked"])) == list(range(2, 12)) and T3 not in state(c)                 # no tries of its own yet: the planner's choice
    assert all(x["share"][str(n)] <= min(1.0, 4 * x["own"][str(n)]) + 1e-3 for n in ns)
    up = [n for n in ns if x["share"][str(n)] > 1.5 * x["own"][str(n)]]
    down = [n for n in ns if x["share"][str(n)] < 0.6 * x["own"][str(n)]]
    assert len(up) > 10 and down and sum(on.get(n, 0) for n in up) > 1.3 * sum(off.get(n, 0) for n in up)
    miss = lambda o: sum(abs(o.get(n, 0) / 10 - x["share"][str(n)]) for n in ns) / len(ns)      # noqa: E731
    assert miss(on) < 0.12                                                              # the steps are asked as often as their shares say
    n_off, n_on = (sum(o.get(n, 0) for n in ns) for o in (off, on))
    assert abs(n_on - n_off) < 0.12 * n_off


def test_set_anew_every_so_many_rounds_and_the_same_round_twice_is_the_same(tmp_path):
    r = run_of(tmp_path, rows())
    one = planned(r, 2)
    was = (r / "gate" / "stepworth.json").read_text()
    again = planned(r, 2)
    assert one["rounds"]["2"] == again["rounds"]["2"] and (r / "gate" / "stepworth.json").read_text() == was and one["step_worth"]["2"].startswith("lab1_gc: ")
    assert planned(r, 3)["step_worth"] == {"3": ""} and state(r)[T1]["round"] == 2
    assert planned(r, 12)["step_worth"]["12"] and state(r)[T1]["round"] == 12 and list(state(r)[T1]["asked"]) == ["12"]
    assert planned(r, 13, SW.plan_of("top=2,min=20"))["step_worth"]["13"]                                                 # another plan holds at once


def test_a_step_nobody_has_done_gets_no_more_than_before(tmp_path):
    lost = 6
    r = run_of(tmp_path, [dict(x, reward=[{"turn": 0, "phi": 0.0}, {"turn": 1, "phi": 0.0}], verdict={"success": False, "code": "X"}) if x["n"] == lost else x for x in rows()])
    from rua.host2.labtask import doable as DO
    match, DO.match = DO.match, lambda key, spec, task=None: spec["n"] != lost and match(key, spec, task) if "n" in spec else False
    try:
        planned(r, 2)
    finally:
        DO.match = match
    x = state(r)[T1]
    assert lost in x["nobody"] and x["share"][str(lost)] <= x["own"][str(lost)] + 1e-3


def test_a_slip_costs_nothing_and_the_loop_hands_it_on(tmp_path, capsys):
    a, b = run_of(tmp_path / "a", rows()), run_of(tmp_path / "b", rows())
    word = ["--round", "2", "--share", "0.3", "--explore", "0.05"]
    CU.main(["plan", "--run", str(a), *word])
    CU.main(["plan", "--run", str(b), *word, "--step-worth", '{"tops": 4}'])
    assert "NOT TAKEN" in capsys.readouterr().out and (a / "gate" / "rest.json").read_bytes() == (b / "gate" / "rest.json").read_bytes()
    said, log = [], []

    def rest(plan, out=None):
        (tmp_path / "gate").mkdir(exist_ok=True)
        (tmp_path / "gate" / "rest.json").unlink(missing_ok=True)

        def child(cmd, _out):
            said.append([str(x) for x in cmd])
            if out is not None:
                (tmp_path / "gate" / "rest.json").write_text(json.dumps({"rounds": {"4": {T1: [1]}}, "asked": {"4": {T1: {"pick": [1, 2]}}}, **out}))
        LP.Loop.rest(NS(run=tmp_path, a=NS(focus=0.3, explore=0.05, focus_from="", floors={}, chains=0.4, chain_len=5, chain_fail="end", **plan), child=child, finish=lambda *_: 0, log=log.append), 4)
    rest({})
    rest({"step_worth": None})
    rest({"step_worth": {"top": 4}}, {"step_worth": {"4": "lab1_gc: 9 steps up"}})
    rest({"step_worth": {"top": 4}}, {"step_worth": {"4": ""}})
    rest({"step_worth": {"tops": 4}}, {})
    assert said[0] == said[1] and said[2][:-2] == said[0] and said[2][-2:] == ["--step-worth", '{"top": 4}']
    assert sum("step_worth" in x for x in log) == 2 and any("round 4, step_worth: lab1_gc: 9 steps up" in x for x in log) and any("NOT taken" in x for x in log)
    assert "step_worth" in LP.CONTROL and LP.parser().parse_args(["--run", "r", "--policy", "p", "--train-cards", "4"]).step_worth is None
