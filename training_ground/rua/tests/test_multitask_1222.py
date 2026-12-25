"""One training over several whole-lab tasks: fleet.py plan shares the simulators out, one task per simulator; the scores keep the tasks apart."""
import json
import types

from rua.rl_lab import fleet as FL, reward as RW

A, B, C = "l6_lab1_gc_monitored_ester", "l6_lab2_water_panel", "l6_lab5_spray_dried_mannitol"


def plan(tmp_path, name, **kw):
    a = dict(run=str(tmp_path / name), cards="4,5,6,7", card=None, slots="1-32", starts=8, task=None, host_env=None, policy="", vision="", verbs=407)
    a.update({k: None for k in ("on_fail", "model", "turns", "verb_calls", "verb_wall_s", "reply_tokens", "doable", "hand_over")}, **kw)
    FL.cmd_plan(types.SimpleNamespace(**a))
    return json.loads((tmp_path / name / "fleet.json").read_text())


def test_one_task_is_planned_as_before(tmp_path):
    p = plan(tmp_path, "one", task=A)
    first = [x for x, _ in FL.stretches(FL.verb_list(A), 8)]
    assert p["driver"] == {"task": A} and all("driver" not in v for v in p["slots"].values())
    assert [v["start_verb"] for v in p["slots"].values()] == [1] * 4 + [x for x in first[1:] for _ in range(4)]
    assert [v["card"] for v in p["slots"].values()] == [4, 5, 6, 7] * 8
    assert plan(tmp_path, "one")["slots"] == p["slots"]                                    # planned again without --task: the same


def test_the_simulators_are_shared_out(tmp_path):
    p = plan(tmp_path, "three", task=f"{A},{B},{C}", starts=6)
    of = {}
    for s, v in p["slots"].items():
        of.setdefault(v["driver"]["task"], []).append(v)
    assert list(of) == [A, B, C] and sum(map(len, of.values())) == 32 and {len(v) for v in of.values()} <= {10, 11}
    for t, vs in of.items():
        st = [v["start_verb"] for v in vs]
        assert st[0] == 1 and len(set(st)) == 2 and set(st) <= {x["n"] for x in FL.verb_list(t)}      # two places of this task's own list
        assert min(st.count(x) for x in set(st)) >= 5 and len({v["card"] for v in vs}) == 4             # several tries of a verb, on all cards
    q = plan(tmp_path, "three", starts=6)                                                  # planned again: the tasks are remembered
    assert q["slots"] == p["slots"] and q["driver"]["tasks"] == f"{A},{B},{C}"


def test_a_task_named_twice_gets_twice_the_simulators_and_twice_the_places(tmp_path):
    p = plan(tmp_path, "twice", task=f"{A},{A},{B},{C}", slots="1-32", starts=16)
    at = {}
    for v in p["slots"].values():
        at.setdefault(v["driver"]["task"], []).append(v["start_verb"])
    assert {t: len(x) for t, x in at.items()} == {A: 16, B: 8, C: 8}
    assert {t: len(set(x)) for t, x in at.items()} == {A: 8, B: 4, C: 4}                    # two tries of every verb per round, in every task


def test_a_task_needs_a_simulator(tmp_path):
    try:
        plan(tmp_path, "few", task=f"{A},{B},{C}", slots="1-2")
    except SystemExit as exc:
        assert "3 tasks for 2 simulators" in str(exc)
    else:
        raise AssertionError("planned")


def row(k, phi, ok=False):
    sig = [{"turn": i, "phi": p, "stage": "reach", "events": []} for i, p in enumerate(phi)]
    return {"round": 0, "ep": f"e{k}{phi[-1]}", "k": k, "n": k, "key": f"{k}|Pick up x.", "command": k, "verb_class": "pick", "assisted": False, "turns": len(phi) - 1, "reward": sig,
            "verdict": {"success": ok, "code": "OK" if ok else "PICK_FAILED", "end": "turns_used"}, "end": "turns_used"}


def test_the_same_words_in_two_tasks_are_two_verbs(tmp_path):
    (tmp_path / "fleet.json").write_text(json.dumps({"slots": {"1": {"driver": {"task": A}}, "2": {"driver": {"task": A}}, "3": {"driver": {"task": B}}}, "driver": {"task": A}}))
    for s, phi in ((1, [0.0, 0.2]), (2, [0.0, 0.4]), (3, [0.0, 0.9])):
        d = tmp_path / "drivers" / f"slot{s}"
        d.mkdir(parents=True)
        (d / "verbs.jsonl").write_text(json.dumps(row(7, phi)) + "\n")
        (d / "samples_r0000.jsonl").write_text(json.dumps({"reply": "```python\nmove('left', [0.5, 0, 1])\n```", "meta": {"ep": f"e7{phi[-1]}", "k": 7, "turn": 1}}) + "\n")
    st = RW.score_round(tmp_path, 0)
    assert st["groups"] == 2 and {t: x["asked"] for t, x in st["by_task"].items()} == {A: 2, B: 1}
    rows = {json.loads(x)["meta"]["driver"]: json.loads(x) for x in (tmp_path / "round_0000/samples.jsonl").read_text().splitlines()}
    G = {n: r["ret"] for n, r in rows.items()}
    prior = lambda n: sum(g for m, g in G.items() if m != n) / 2                              # the class's mean at this turn, of the others
    assert abs(rows["slot1"]["meta"]["baseline"] - (G["slot2"] + prior("slot1")) / 2) < 1e-3   # beside the other try of ITS task
    assert abs(rows["slot3"]["meta"]["baseline"] - prior("slot3")) < 1e-3                      # no other try: the class's mean only


def test_a_simulators_driver_gets_its_own_task(tmp_path, monkeypatch):
    """the start of a driver: the simulator's own task wins over the run's (was: TypeError, the same name given twice)"""
    from rua.rl_lab import fleet as F
    got = []

    class P:
        pid = 1

        def __init__(self, cmd, **k):
            got.append(cmd)
    monkeypatch.setattr(F.subprocess, "Popen", P)
    plan = {"slots": {"1": {"card": 4, "port": 19101, "driver": {"task": "B"}}, "2": {"card": 5, "port": 19102}}, "driver": {"task": "A", "tasks": "A,B"}}
    for s, v in plan["slots"].items():
        F.driver_up(tmp_path, s, v, plan)
    assert [c[c.index("--task") + 1] for c in got] == ["B", "A"]
