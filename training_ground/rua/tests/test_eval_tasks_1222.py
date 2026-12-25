"""An exam over several whole-lab tasks, and the shorter exam (--verbs-each): who does what, which list counts, how the numbers add up.  No simulator."""
import json

import pytest

from rua.rl_lab import evaluate as EV
from rua.rl_lab import fleet as FL

A, B = "l6_lab2_icp_calibration", "l6_lab5_spray_dried_mannitol"


def hand(vs):
    return [v for v in vs if v["verb_class"] != "base"]


def row(v, ok, phi=0.5):
    return {"ep": "e", "k": v["k"], "n": v["n"], "key": v["key"], "command": v["command"], "verb_class": v["verb_class"], "turns": 1, "assisted": False,
            "verdict": {"success": ok, "code": "OK" if ok else "SHORT"}, "reward": [{"turn": 0, "phi": 0.1}, {"turn": 1, "phi": 1.0 if ok else phi}]}


def test_a_shorter_exam_is_spread_over_the_task_and_never_starts_in_a_carry():
    vs = EV.verb_list(A)
    j = EV.jobs(vs, range(1, 9), 0, 1, each=10)
    cut = sorted((d["start_verb"], d["stop_verb"]) for d in j.values())
    assert len(j) == 8 and cut[0][0] <= hand(vs)[0]["n"] and cut[-1][1] == len(vs) + 1 and all(a[1] <= b[0] for a, b in zip(cut, cut[1:]))
    n = [sum(1 for v in hand(vs) if a <= v["n"] < b) for a, b in cut]
    assert 40 <= sum(n) <= 120 and max(n) <= 20
    assert len(EV.asked_list(vs, j.values())) < len(vs) and len(hand(EV.asked_list(vs, j.values()))) == sum(n)
    assert EV.asked_list(vs, [{"on_fail": "refuse"}]) == vs


def test_several_tasks_each_on_its_own_and_together(tmp_path):
    from rua.rl_lab import reward as RW
    lists = {t: EV.verb_list(t) for t in (A, B)}
    share = EV.shared_out(range(1, 7), [A, B])
    assert share == {A: [1, 2, 3], B: [4, 5, 6]}
    slots = {}
    for t, mine in share.items():
        for s, d in EV.jobs(lists[t], mine, 0, 1, 6).items():
            slots[str(s)] = {"driver": {**d, "task": t}}
    plan = {"driver": {"task": A, "model": "rl", "verbs_each": 6}, "slots": slots}
    R, good = tmp_path / "x", {A: 0, B: 0}
    for s, v in slots.items():
        d = R / "drivers" / f"slot{s}"
        d.mkdir(parents=True)
        t = v["driver"]["task"]
        mine = [x for x in hand(lists[t]) if v["driver"]["start_verb"] <= x["n"] < v["driver"]["stop_verb"]]
        good[t] += sum(1 for x in mine if x["verb_class"] == "pick")
        (d / "verbs.jsonl").write_text("\n".join(json.dumps(row(x, x["verb_class"] == "pick", 0.1)) for x in mine))
        FL.write(d / "progress.json", {"state": "done"})
    r = EV.full(R, plan, lists)
    assert r["task"] == [A, B] and r["not_finished"] == [] and r["skill"]["done"] == sum(good.values()) > 0
    assert r["skill"]["asked"] == r["hand_verbs"] == sum(x["hand_verbs"] for x in r["tasks"].values()) < sum(len(hand(v)) for v in lists.values())
    w = {t: sum(RW.weight(v["verb_class"]) for v in EV.asked_list(lists[t], [v["driver"] for v in slots.values() if v["driver"]["task"] == t])) for t in lists}
    assert r["skill"]["S"] == pytest.approx(sum(w[t] * r["tasks"][t]["skill"]["S"] for t in w) / sum(w.values()), abs=2e-4)
    assert r["skill"]["by_class"]["pick"]["share_done"] == 1.0 and r["skill"]["by_class"]["pick"]["done"] == sum(good.values())
    assert "x" in EV.table([r])


def test_one_task_and_the_whole_list_stay_as_they_were(tmp_path):
    vs = EV.verb_list(A)
    plan = {"driver": {"task": A, "model": "rl"}, "slots": {"1": {"driver": {"on_fail": "assist", "start_verb": 1, "stop_verb": len(vs) + 1}}}}
    d = tmp_path / "y" / "drivers" / "slot1"
    d.mkdir(parents=True)
    (d / "verbs.jsonl").write_text(json.dumps(row(hand(vs)[0], True)))
    FL.write(d / "progress.json", {"state": "done"})
    a, b = EV.summary(tmp_path / "y", plan, vs), EV.full(tmp_path / "y", plan, {A: vs})
    a.pop("made"), b.pop("made")
    assert a == b and b["hand_verbs"] == len(hand(vs))
