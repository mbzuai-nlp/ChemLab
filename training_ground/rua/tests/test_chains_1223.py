"""hand verbs that belong together are asked together (rua/rl_lab/chains.py, curriculum.py --chains, labtask/gate.py).  Off: the lists are the same bytes as before."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "rua" / "tests")]
from rua.host2.labtask import gate as GT  # noqa: E402
from rua.rl_lab import chains as CH, curriculum as CU, fleet as FL, progress as PR  # noqa: E402

T1, T3 = "l6_lab1_gc_monitored_ester", "l6_lab3_calcination"


def v(cls, item=None, target=None, inst=None, src=None):
    return {"verb_class": cls, "item": item, "target": target, "instrument": inst, "from_place": src, "instruction": f"{cls} {item} {target} {inst} {src}"}


# open the cupboard, take the bottle, set it down, uncap, pipette, recap, take, put back, close; then something else; a flask whose cap goes first; a take with a key press inside
LIST = [v("base", target="cab"), v("door", "cab:door", "open", "cab"), v("pick", "b1", src="cab:S1"), v("base", target="hood"), v("place", "b1", "hood_pad:P1"), v("uncap", "b1"),
        v("pipette", "b1", "flask"), v("recap", "b1"), v("pick", "b1", src="hood_pad:P1"), v("place", "b1", "cab:S1"), v("door", "cab:door", "shut", "cab"),
        v("valve", "cyl", "open"),
        v("uncap", "f2"), v("uncap", "b2"), v("pour", "b2", "f2"),
        v("pick", "c1", src="rack:P1"), v("press", "key_door", "key_door", "balance"), v("place", "c1", "balance:pan"), v("press", "key_tare", "key_tare", "balance")]
ALL = [n for n, x in enumerate(LIST, 1) if x["verb_class"] not in ("base", "press")]


def test_what_belongs_together_is_found_from_the_list():
    r = CH.runs(LIST, ALL)
    assert [[n for a in x for n in a] for x in r] == [[2, 3, 5, 6, 7, 8, 9, 10, 11], [12], [13, 14, 15], [16, 18]]
    assert [3, 5] in r[0] and [9, 10] in r[0] and r[3] == [[16, 18]]                                # with the thing in the hand from one to the next: never cut there, the key press is stepped over
    u = CH.changed(LIST)
    assert CH.things(LIST[1], u) == {"cab"} and CH.things(LIST[2], u) == {"b1", "cab"} and CH.things(LIST[4], u) == {"b1", "hood_pad:P1"} and CH.things(LIST[11], u) == {"cyl"}      # "open" is no thing


def test_a_run_is_cut_into_pieces_and_never_with_something_in_the_hand():
    import random
    whole, held = CH.runs(LIST, ALL)[0], [{3, 5}, {9, 10}]
    first = set()
    for seed in range(40):
        c = CH.cut(whole, 4, random.Random(seed))
        assert [n for x in c for n in x] == [2, 3, 5, 6, 7, 8, 9, 10, 11] and all(h <= set(x) or not h & set(x) for h in held for x in c) and all(len(x) <= 5 for x in c)
        first.add(len(c[0]))
    assert len(first) > 2                                                                           # the first cut falls elsewhere every time


def run_of(tmp_path, rows=()):
    (tmp_path / "drivers" / "slot1").mkdir(parents=True, exist_ok=True)
    (tmp_path / "fleet.json").write_text(json.dumps({"slots": {"1": {"driver": {"task": T1}}, "2": {"driver": {"task": T3}}}, "driver": {"task": T1, "tasks": f"{T1},{T3}"}}))
    with open(tmp_path / "drivers" / "slot1" / "verbs.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return tmp_path


def tried(n, x, k, ok, turns=5, **more):
    return {"round": k, "key": f"{x['command']}|{x['key'].split('|', 1)[1]}", "ep": "e1", "n": n, "k": n, "verb_class": x["verb_class"], "instruction": x["key"].split("|", 1)[1], "item": x["item"],
            "verdict": {"success": ok, "code": "OK" if ok else "NO", "progress": float(ok)}, "turns": turns, "start": "far", "t0": float(n), **more}


FLOORS = {"press": 0.0, "scrape": -1.0, "door": 0.35, "recap": 0.3, "pour": 0.5}


def test_off_is_the_same_file_and_on_costs_as_many_calls(tmp_path):
    verbs = [x for x in FL.verb_list(T1) if x["verb_class"] != "base"]
    rows = [tried(x["n"], x, 0, (x["n"] + j) % 3 == 0, turns=3 + x["n"] % 9) for x in verbs[:90] for j in range(3)]
    a, b, c = (run_of(tmp_path / w, rows) for w in "abc")
    CU.plan(a, 1, 0.3, 0.05, said=FLOORS)
    CU.plan(b, 1, 0.3, 0.05, said=FLOORS, chains=0.0, chain_len=7, chain_fail="end")
    assert (a / "gate" / "rest.json").read_bytes() == (b / "gate" / "rest.json").read_bytes() and list(json.loads((a / "gate" / "rest.json").read_text())) == ["rounds", "asked", "share", "explore", "best"]
    off = json.loads((a / "gate" / "rest.json").read_text())
    for fail in ("go", "end"):
        d = CU.plan(c, 1, 0.3, 0.05, said=FLOORS, chains=0.6, chain_fail=fail)
        assert d["chain_fail"] == fail and d["rounds"] == CU.plan(c, 1, 0.3, 0.05, said=FLOORS, chains=0.6, chain_fail=fail)["rounds"]      # drawn by task and round, not by chance
        for task in (T1, T3):
            raw = [x for q in json.loads(Path(FL.verbs_file(task, None)).read_text())["commands"] for x in q.get("verbs") or []]
            all_, rest = {n for n, x in enumerate(raw, 1) if x["verb_class"] != "base"}, set(d["rounds"]["1"][task])
            its = d["chains"]["1"][task]
            assert len(its) > 3 and all(len(x) > 1 and x == sorted(x) and not set(x) & rest for x in its) and len({n for x in its for n in x}) == sum(map(len, its))      # asked, in order, none twice
            assert not [n for x in its for n in x if raw[n - 1]["verb_class"] in ("press", "scrape", "base")] and d["asked"]["1"][task].get("scrape", [0])[0] == 0
            if task == T1:                                                  # calls one way through the task, a chain only as far as it gets
                hand = [{"n": n, "verb_class": raw[n - 1]["verb_class"]} for n in all_]
                cost, done = CH.calls_of([t for t in PR.tries(c, near=True) if t["task"] == task], hand)
                old = sum(cost[n] for n in all_ - set(off["rounds"]["1"][task]) if raw[n - 1]["verb_class"] != "scrape")
                inside = {n for x in its for n in x}
                new = sum(p * cost[n] for x in its for n, p in zip(x, CH.reach(x, done, fail))) + sum(cost[n] for n in all_ - rest - inside if raw[n - 1]["verb_class"] != "scrape")
                assert abs(new - old) < 0.12 * old + 15 * (fail == "end"), (fail, new, old)


def test_the_floors_hold_for_what_is_really_reached():
    verbs = [{"n": n, "verb_class": LIST[n - 1]["verb_class"]} for n in ALL]
    u, calls, done = {n: 0.1 for n in ALL}, {n: 5.0 for n in ALL}, {n: 0.5 for n in ALL}
    for fail in ("go", "end"):
        for seed in range(25):
            ask, its = CH.choose(LIST, verbs, u, set(ALL[:7]), 0.5, 4, fail, 0.0, {"pour": 1.0, "recap": 1.0, "valve": -1.0}, 0.15, str(seed), calls, done)
            assert {8, 15} <= ask and 12 not in ask
            at = {n: p for c in its for n, p in zip(c, CH.reach(c, done, fail))}
            assert at.get(8, 1.0) == at.get(15, 1.0) == 1.0                                         # every one of the class is wanted: it stands first in its chain, not behind verbs that may fail
    assert CH.reach([1, 2, 3], {1: 0.5, 2: 0.4, 3: 1.0}, "end") == [1.0, 0.5, 0.2] and CH.reach([1, 2], {1: 0.5, 2: 0.4}, "go") == [1.0, 1.0]


# ------------------------------------------------------------------------------------------------ the driver
def gate_of(tmp_path, fail, rnd=3, **more):
    (tmp_path / "gate").mkdir(exist_ok=True)
    GT.write_json(tmp_path / "gate" / "gate.json", {"round": rnd, "state": "run", "pool": 3000, **more})
    (tmp_path / "gate" / "rest.json").write_text(json.dumps({"rounds": {"3": {"T": [1, 7, 8]}, "4": {"T": [1, 2, 3, 4, 5, 8]}}, "chains": {"3": {"T": [[2, 3, 5]]}, "4": {"T": [[6, 7]]}}, "chain_fail": fail}))
    G = GT.Gate(tmp_path / "gate", tmp_path / "out")
    G.save(round=rnd, ep="e1", state="running")
    return G, G.rests("T")


def judged(G, k, ok, cls="pick", **more):
    asked = not more.get("assisted")
    G.verb({"k": k, "n": k, "step": 1, "instruction": f"v{k}", "verb_class": cls, "verdict": {"success": ok, "code": "OK" if ok else "NO"}, "turns": 3 if asked else None, **more})
    return json.loads((G.out / "verbs.jsonl").read_text().splitlines()[-1])


hand = lambda k, cls="pick": {"k": k, "verb_class": cls, "instruction": f"v{k}"}      # noqa: E731


def test_a_chain_once_begun_goes_to_its_end_though_the_round_turns(tmp_path):
    G, say = gate_of(tmp_path, "go")
    assert say(hand(1)) == "resting" and say(hand(2)) is None and judged(G, 2, True)["chain"] == {"head": 2, "at": 1, "of": 3}
    GT.write_json(tmp_path / "gate" / "gate.json", {"round": 4, "state": "run", "pool": 3000})
    G.save(round=4)
    assert say(hand(3)) is None and judged(G, 3, False)["chain"]["at"] == 2                         # round 4's list says 3 rests: the chain of round 3 goes on, also after the failure
    assert say(hand(4, "press")) == "resting" and "chain" not in judged(G, 4, False, "press", assisted=True, because="impossible: resting")      # between two of the chain
    assert say(hand(5)) is None and judged(G, 5, True)["chain"]["at"] == 3
    assert say(hand(6)) is None and say(hand(7)) is None and judged(G, 7, True)["chain"] == {"head": 6, "at": 2, "of": 2} and say(hand(8)) == "resting"


@pytest.mark.parametrize("how", ["failed", "helper", "walk"])
def test_with_end_the_rest_of_a_broken_chain_is_the_helpers(tmp_path, how):
    G, say = gate_of(tmp_path, "end")
    assert say(hand(2)) is None and judged(G, 2, how != "failed", **({"assisted": True, "because": "1"} if how == "helper" else {}))
    if how == "walk":
        assert say(hand(9, "base")) is None
        judged(G, 9, False, "base", by="auto", event="item_dropped")
    assert say(hand(3)) == say(hand(5)) == "resting" and judged(G, 5, False, assisted=True, because="impossible: resting")["chain"]["at"] == 3
    G.save(ep="e2")
    assert say(hand(2)) is None and judged(G, 2, True) and say(hand(3)) is None                     # a new episode: a new chain


def test_one_policy_plays_a_whole_chain(tmp_path):
    class Ctx:
        step = 1

    seen = set()
    for i in range(12):
        G, say = gate_of(tmp_path, "go", frozen={"policy": "it_0001", "share": 0.5})
        G.save(ep=f"e{i}")
        its = []
        for k in (2, 3, 5):
            say(hand(k))
            its.append(G.marks(hand(k), Ctx, {})["frozen"])
        assert len(set(its)) == 1
        seen.add(its[0])
    assert seen == {None, "it_0001"}


def test_nothing_is_moved_before_a_verb_that_begins_from_the_models_own_step(tmp_path):
    G, say = gate_of(tmp_path, "end")                                                               # the chain 2, 3, 5 of round 3
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"pick": {"mishap": 1.0}, "place": {"aside": 1.0}, "pour": {"held": 1.0}}}}))
    near = G.near("T")
    assert say(hand(2)) is None and near(hand(2)).startswith("mishap:")                             # its first verb begins from what the helper left: as every verb does
    judged(G, 2, True)
    assert say(hand(3, "place")) is None and near(hand(3, "place")) is None and near(hand(3)) is None
    assert near(hand(3, "pour")) == "held"                                                          # in the grip the vessel came in
    judged(G, 3, False, "place")
    assert say(hand(5, "place")) == "resting" and not G.follows(hand(5)) and near(hand(5, "place")) == "aside"


def test_a_recap_on_the_models_own_steps_never_begins_with_the_cap_taken_anew(tmp_path):
    G, say = gate_of(tmp_path, "end")
    f = tmp_path / "gate" / "near.json"
    f.write_text(json.dumps({"rounds": {"3": {"recap": {"held": 1.0}, "uncap": {"held": 1.0}}}}))
    near = G.near("T")
    assert say(hand(2, "recap")) is None and near(hand(2, "recap")) == "held"                       # the chain's first verb, and one in no chain: as the stage says
    assert near(hand(1, "recap")) == "held"
    judged(G, 2, True)
    assert say(hand(3, "recap")) is None and near(hand(3, "recap")) == "near2" and near(hand(3, "uncap")) == "held"
    f.write_text(json.dumps({"rounds": {"3": {"recap": {"near1": 1.0}}}}))
    assert G.near("T")(hand(3, "recap")) == "near1"
    f.write_text(json.dumps({"rounds": {"3": {}}}))
    assert G.near("T")(hand(3, "recap")) is None                                                    # no share: far, as before


def test_a_list_without_chains_is_read_as_before(tmp_path):
    G, say = gate_of(tmp_path, "go")
    (tmp_path / "gate" / "rest.json").write_text(json.dumps({"rounds": {"3": {"T": [1]}}}))
    G, say = GT.Gate(tmp_path / "gate", tmp_path / "out"), None
    G.save(round=3, ep="e1")
    say = G.rests("T")
    assert say(hand(1)) == "resting" and say(hand(2)) is None and G.chain is None and "chain" not in judged(G, 2, True)


def test_what_a_verb_began_from_is_read_back(tmp_path):
    x = {y["n"]: y for y in FL.verb_list(T1)}
    ns = [n for n in sorted(x) if x[n]["verb_class"] != "base"]
    i = next(i for i, n in enumerate(ns[:-1]) if x[n]["verb_class"] == "pick" and x[ns[i + 1]]["verb_class"] == "place" and x[n]["item"] == x[ns[i + 1]]["item"])
    a, b = ns[i], ns[i + 1]
    rows = [tried(a, x[a], 1, True, chain={"head": a, "at": 1, "of": 2}), tried(b, x[b], 1, False, chain={"head": a, "at": 2, "of": 2})]
    rows += [dict(tried(a, x[a], 2, False), ep="e2"), dict(tried(b, x[b], 2, True), ep="e2")]
    got = CH.began(run_of(tmp_path, rows))
    assert [(t["src"], t["own"], t["row"]) for t in got] == [(None, 0, 0), ("own", 1, 1), (None, 0, 0), ("helper", 0, 1)]
    text = "\n".join(CH.report(got))
    assert "chains begun by the trained policies: 1, whole 0, done from the first verb on 1.00 of 2.00 verbs" in text


def test_chains_and_the_pay_for_a_blocked_grip_know_nothing_of_each_other(tmp_path):
    """chains go in without --blocked-grip.  Neither reads what the other writes: the pay does not see "chain", the choice of verbs does not see the pay."""
    from rua.rl_lab import reward as R
    x = {y["n"]: y for y in FL.verb_list(T1)}
    ns = [n for n in sorted(x) if x[n]["verb_class"] != "base"][:40]
    rows = [tried(n, x[n], k, (n + k) % 3 > 0) for k in (1, 2) for n in ns]
    assert [R.verb_of(dict(r, chain={"head": 1, "at": 2, "of": 3})) for r in rows] == [R.verb_of(r) for r in rows]
    out = []
    for name in ("without", "with"):
        run = run_of(tmp_path / name, rows)
        if name == "with":
            (run / "round_0002").mkdir()
            (run / "round_0002" / "stats.json").write_text(json.dumps({"blocked_grips": {"picks": 9, "blocked": 9}, "grip_fits_at": [], "S": 0.0}))
            (run / "control.json").write_text(json.dumps({"blocked_grip": 0.5}))
        CU.plan(run, 3, share=0.3, explore=0.05, chains=0.4)
        out.append((run / "gate" / "rest.json").read_text())
    assert out[0] == out[1] and json.loads(out[0])["chains"]["3"][T1]


def test_the_loop_says_it_only_when_it_is_set(tmp_path):
    from types import SimpleNamespace as NS

    from rua.rl_lab import loop as LP

    said = []
    for a in ({"chains": 0.0}, {"chains": None}, {"chains": 0.5}, {"chains": 0.5, "chain_len": 6, "chain_fail": "end"}):
        a = NS(**{"focus": 0.3, "explore": 0.05, "focus_from": "", "floors": {"press": 0}, "chain_len": None, "chain_fail": None, **a})
        LP.Loop.rest(NS(run=tmp_path, a=a, child=lambda cmd, out: said.append([str(x) for x in cmd]), finish=lambda *_: 0, log=lambda *_: None), 4)
    plain = said[0]
    assert "--chains" not in plain and plain == said[1] and said[2] == plain + ["--chains", "0.5"] and said[3] == plain + ["--chains", "0.5", "--chain-len", "6", "--chain-fail", "end"]
    assert {"chains", "chain_len", "chain_fail"} <= set(LP.CONTROL)
    p = LP.parser().parse_args(["--run", "r", "--policy", "p", "--train-cards", "4"])
    assert not p.chains and p.chain_len is None and p.chain_fail is None
