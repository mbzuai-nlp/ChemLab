"""how far the model's own steps carry (rua/rl_lab/carry.py; chains.began; progress.py and loop.py --carry-base).  Off: progress.py and the loop's call are as before."""
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "rua" / "tests")]
from rua.rl_lab import carry as CA, chains as CH  # noqa: E402
from test_chains_1223 import LIST, v  # noqa: E402

T = "l6_lab1_gc_monitored_ester"


def run_of(tmp_path, episodes, lst=LIST, monkeypatch=None):
    """episodes: [{n: "own" | "miss" | "helper" | "held" (done from a held start) | "walk" (its thing lost on the way there), ..}], in the list's order"""
    (tmp_path / "drivers" / "slot1").mkdir(parents=True, exist_ok=True)
    (tmp_path / "fleet.json").write_text(json.dumps({"slots": {"1": {"driver": {"task": T}}}, "driver": {"task": T}}))
    t, rows = 0.0, []
    for i, ep in enumerate(episodes):
        for n in sorted(ep):
            x, how, t = lst[n - 1], ep[n], t + 1.0
            row = {"round": 1 + i, "ep": f"e{i}", "n": n, "k": n, "key": f"1|{x['instruction']}", "verb_class": x["verb_class"], "instruction": x["instruction"], "item": x["item"], "instrument": x["instrument"],
                   "target": x["target"], "t0": t}
            if how == "walk":
                rows.append(dict(row, by="auto", event="item_dropped", item="b1", verdict={"success": True}))
            elif how == "helper":
                rows.append(dict(row, assisted=True, because="impossible: resting", turns=None, verdict={"success": False}))
            else:
                rows.append(dict(row, start="held" if how == "held" else "far", turns=4, verdict={"success": how != "miss", "code": "OK" if how != "miss" else "NO", "progress": float(how != "miss")}))
    (tmp_path / "drivers" / "slot1" / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if monkeypatch:
        monkeypatch.setattr(CH, "lists_of", lambda run, tasks, env=None: {t: lst for t in tasks if t})
    return tmp_path


def beneath(run):
    return {(t["ep"], t["n"]): (t["src"], t["beneath"]) for t in CH.began(run)}


def test_so_many_own_steps_lie_beneath_a_verb(tmp_path, monkeypatch):
    got = beneath(run_of(tmp_path, [{2: "own", 3: "own", 5: "own", 6: "own", 7: "miss", 8: "own"}, {2: "own", 3: "helper", 5: "own", 6: "own"}, {16: "own", 17: "helper", 18: "own"},
                                    {16: "own", 17: "own", 18: "own"}, {3: "own", 4: "walk", 5: "own"}, {6: "own", 8: "held", 9: "own"}], monkeypatch=monkeypatch))
    e = lambda i: [got[k] for k in sorted(got) if k[0] == f"e{i}"]      # noqa: E731
    assert e(0) == [(None, 0), ("own", 1), ("own", 2), ("own", 3), ("own", 4), ("helper", 0)]       # open, take, set down, uncap, pipette (missed: the helper puts it right), recap
    assert e(1) == [(None, 0), ("helper", 0), ("own", 1)]
    assert e(2) == [(None, 0), ("own", 1)]                                                          # the helper's key press before the pan leaves the grip as it was
    assert e(3)[-1] == ("own", 1)                                                                   # and an own one is no step of a row
    assert e(4) == [(None, 0), ("helper", 0)]                                                       # lost on the walk: it lies in the helper's grip
    assert e(5) == [(None, 0), ("start", 0), ("own", 1)]                                            # a held recap took the cap anew


def test_a_verb_the_helper_does_ends_the_watching_not_the_row():
    t = lambda d, ok: {"src": "own", "beneath": d, "ok": float(ok), "frozen": False, "cls": "pick", "start": "far", "task": T, "round": 1, "instruction": "i"}      # noqa: E731
    ts = [t(1, i < 6) for i in range(10)] + [t(2, i < 2) for i in range(4)] + [dict(t(1, 0), frozen=True), dict(t(1, 1), cls="press"), dict(t(1, 0), src="helper")]
    c = CA.curve(CA.own(ts))
    assert [(x["asked"], x["missed"], x["going"]) for x in c] == [(10, 4, 0.6), (4, 2, 0.3)]
    assert c[0]["err"] == pytest.approx(math.sqrt(0.6 * 0.4 / 10), abs=1e-3)
    assert CA.say(c).startswith("1: 60") and "2:" not in CA.say(c)                                  # nothing is said that rests on fewer than FEW tries


def test_the_chains_of_a_kind_come_from_the_list(tmp_path, monkeypatch):
    k = CA.kinds(LIST)
    assert k["pick - place"] == [[(3, "pick"), (5, "place")], [(9, "pick"), (10, "place")], [(16, "pick"), (18, "place")]]
    assert k["uncap - recap"] == [[(6, "uncap"), (7, "in between"), (8, "recap")]]                  # f2 and b2 stay open: no whole chain
    assert k["open - shut"] == [[(2, "open"), (3, "in or out"), (10, "in or out"), (11, "shut")]]
    two = [v("door", "cab:door", "open", "cab"), v("door", "cab:door_right", "open", "cab"), v("pick", "b1", src="cab:S1"), v("door", "cab:door_right", "shut", "cab"), v("door", "cab:door", "shut", "cab")]
    for x, w in zip(two, ("Open", "Open", "", "Close", "Close")):
        x["instruction"] = f"{w} {x['instruction']}"
    assert [n for n, _ in CA.kinds(two)["open - shut"][0]] == [1, 2, 3, 4, 5]                       # to the last leaf shut
    run = run_of(tmp_path, [{3: "own", 5: "own"}, {3: "own", 5: "miss"}, {3: "miss"}, {3: "own", 5: "helper"}, {3: "own", 4: "walk", 5: "own"}, {3: "helper", 5: "own"}], monkeypatch=monkeypatch)
    w = CA.whole(CH.began(run), {T: k})["pick - place"]
    assert (w["begun"], w["whole"], w["cut"], w["roles"]) == (5, 1, 2, {"pick": [5, 4], "place": [2, 1]}) and w["if_asked"] == pytest.approx(0.4)


def test_the_same_verbs_then_and_now(tmp_path, monkeypatch):
    run = run_of(tmp_path, [{3: "own", 5: "own" if i % 2 else "miss", 6: "helper", 7: "own"} for i in range(40)], monkeypatch=monkeypatch)
    b = CA.base(run)
    assert b["tries"] == 40 and b["own"]["verbs"][f"{T}|{LIST[4]['instruction']}|"] == [20, 40] and list(b["helper"]["classes"]) == ["pipette|far"]
    ts = CH.began(run)
    d, err, n, of = CA.against(CA.own(ts), b["own"])
    assert abs(d) < 1e-9 and 0.05 < err < 0.15 and n == of == 40
    better = CA.against([dict(t, ok=1.0) for t in CA.own(ts)], b["own"])
    assert better[0] == pytest.approx(0.5) and better[0] > 4 * better[1]
    assert CA.against([dict(t, cls="scrape") for t in CA.own(ts)], b["own"]) is None                # nothing like it there: nothing said
    text = CA.line(ts, b, rounds=40)
    assert "on top of an own step" in text and "of the helper's" in text and "rounds 1-40" in text


def test_progress_and_the_loop_say_it_only_when_asked(tmp_path, monkeypatch):
    from rua.rl_lab import loop as LP
    run = run_of(tmp_path / "run", [{3: "own", 5: "own"} for _ in range(12)])
    go = lambda *a: subprocess.run([sys.executable, "-B", str(REPO / "rua" / "rl_lab" / "progress.py"), str(run), "--json", str(tmp_path / "l.json"), *a], capture_output=True, text=True, check=True)      # noqa: E731
    plain = go().stdout
    assert "own steps" not in plain and "carry" not in json.loads((tmp_path / "l.json").read_text())
    (tmp_path / "b.json").write_text(json.dumps(CA.base(run)))
    more = go("--carry-base", str(tmp_path / "b.json")).stdout
    assert more.startswith(plain) and more[len(plain):].startswith("own steps, rounds 10-12") and json.loads((tmp_path / "l.json").read_text())["carry"] in more
    assert "no base: FileNotFoundError" in go("--carry-base", "nowhere.json").stdout                # a report never stops a run
    said, log = [], []
    for base in (None, "", "b.json"):
        LP.Loop.compare(NS(run=tmp_path, a=NS(carry_base=base), child=lambda cmd, out: said.append([str(x) for x in cmd]), finish=lambda *_: 0, log=log.append), 4)
    assert "--carry-base" not in said[0] and said[0] == said[1] and said[2] == said[0] + ["--carry-base", "b.json"] and len(log) == 4 and "own steps" in log[-1]
    assert "carry_base" in LP.CONTROL and LP.parser().parse_args(["--run", "r", "--policy", "p", "--train-cards", "4"]).carry_base is None


def test_a_run_is_read_by_the_lists_of_its_own_code(tmp_path):
    code = tmp_path / "code" / "rua" / "rl_lab"
    code.mkdir(parents=True)
    (tmp_path / "code" / "rua" / "__init__.py").write_text("")
    (code / "__init__.py").write_text("")
    (code / "l.json").write_text(json.dumps({"commands": [{"verbs": LIST[:3]}]}))
    (code / "fleet.py").write_text("from pathlib import Path\ndef verbs_file(task, env=None):\n    return Path(__file__).with_name('l.json') if env == {'A': '1'} else None\n")
    assert CH.lists_of(tmp_path, {T, None}, {"A": "1"}) == {T: json.loads(json.dumps(LIST[:3]))} and CH.lists_of(tmp_path, {T}) == {T: []}
