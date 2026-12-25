"""a run with several robots (rua/rl_lab/bodybook.py): a body per simulator, and what is counted kept per body.  Unset: not one word of the plan, the gate's files and the scores changes.
No simulator."""
import json
import os
import types
from pathlib import Path

import pytest

from rua.host2.labtask import gate as GT
from rua.rl_lab import advantage as AD, bodybook as BB, curriculum as CU, evaluate as EV, fleet as FL, lead as LD, nearstart as NR, progress as PR, reward as RW

A, B = "l6_lab1_gc_monitored_ester", "l6_lab5_spray_dried_mannitol"
G1, H2 = "unitree_g1d_dex3", "unitree_h2plus"


@pytest.fixture(autouse=True)
def nothing_from_outside(monkeypatch):
    for k in ("RL_BODIES", "RL_BODY", BB.ENV):
        monkeypatch.delenv(k, raising=False)


def plan(root, **kw):
    a = dict(run=str(root), cards="4,5", card=None, slots="1-16", starts=8, task=None, host_env=None, policy="", vision="", verbs=407, bodies=None)
    a.update({k: None for k in ("on_fail", "model", "turns", "verb_calls", "verb_wall_s", "reply_tokens", "doable", "hand_over")}, **kw)
    FL.cmd_plan(types.SimpleNamespace(**a))
    return json.loads((Path(root) / "fleet.json").read_text())


def row(n=7, phi=(0.0, 0.2), ok=False, body=None, rnd=0, cls="pick", ep=None, **kw):
    sig = [{"turn": i, "phi": p, "stage": "reach", "events": []} for i, p in enumerate(phi)]
    return {"round": rnd, **({"body": body} if body else {}), "ep": ep or f"e{n}{phi[-1]}{body}{rnd}", "k": n, "n": n, "key": f"{n}|Pick up x{n}.", "command": n, "verb_class": cls, "instruction": f"Pick up x{n}.",
            "assisted": False, "turns": len(phi) - 1, "reward": sig, "start": "far", "verdict": {"success": ok, "code": "OK" if ok else "PICK_FAILED", "end": "turns_used"}, "end": "turns_used", **kw}


def put(run, slot, rows):
    d = Path(run) / "drivers" / f"slot{slot}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for k in {r["round"] for r in rows}:
        (d / f"samples_r{k:04d}.jsonl").write_text("".join(json.dumps({"reply": "```python\nmove('left', [0.5, 0, 1])\n```", "meta": {"ep": r["ep"], "k": r["k"], "turn": t}}) + "\n" for r in rows if r["round"] == k
                                                           for t in range(1, r["turns"] + 1)))


# ------------------------------------------------------------------------------------------------ the plan and the simulators
def test_no_bodies_no_word_of_them(tmp_path):
    p = plan(tmp_path, task=f"{A},{B}")
    assert not {"bodies", "body"} & set(p) and all("body" not in v for v in p["slots"].values())
    assert BB.books(p) == [(A, A, None), (B, B, None)] and BB.others(p) == [] and BB.host_env(None) == {} and BB.shared([1, 2], {}) == [(None, [1, 2])]


def test_the_simulators_of_every_task_are_shared_out_among_the_robots(tmp_path, monkeypatch):
    p = plan(tmp_path / "a", task=f"{A},{B}", bodies=f"{G1}=3,{H2}=1")
    of = {}
    for v in p["slots"].values():
        of.setdefault((v["driver"]["task"], v["body"]), []).append(v)
    assert {k: len(v) for k, v in of.items()} == {(A, G1): 6, (A, H2): 2, (B, G1): 6, (B, H2): 2} and p["body"] == G1 and BB.others(p) == [H2]
    assert all(vs[0]["start_verb"] == 1 for vs in of.values())                                                       # each robot's simulators cover the task from its beginning
    assert [b for b, _t, _x in BB.books(p)] == [A, f"{A}@{H2}", B, f"{B}@{H2}"]
    assert plan(tmp_path / "a", bodies=None)["slots"] == p["slots"]                                                   # planned again: remembered
    monkeypatch.setenv("RL_BODIES", f"{H2},{G1}")
    q = plan(tmp_path / "b", task=A)
    assert [v["body"] for v in q["slots"].values()] == [H2] * 8 + [G1] * 8 and q["body"] == G1                        # by env; the run's own stays the training's robot
    monkeypatch.setenv("RL_BODIES", H2)
    assert BB.others(plan(tmp_path / "c", task=A)) == []                                                              # one robot alone is the run's own, whichever it is


@pytest.mark.parametrize("said", ["unitree_h9=1", f"{H2}=0"])
def test_a_robot_nobody_has_stops_the_start(tmp_path, said):
    with pytest.raises(SystemExit):
        plan(tmp_path, task=A, bodies=said)
    with pytest.raises(SystemExit):
        BB.shared([1], {G1: 1, H2: 1})


def test_a_simulator_and_its_driver_get_the_slots_robot_and_its_settings(tmp_path, monkeypatch):
    p = {"slots": {"1": {"card": 4, "port": 19101, "body": G1}, "2": {"card": 4, "port": 19102, "body": H2}, "3": {"card": 4, "port": 19103}}, "body": G1, "driver": {"task": A},
         "host_env": {"HOST2_WALK_ROOM": "0", "HOST2_X": "1"}}
    ups, drivers = [], []
    monkeypatch.setattr(FL.subprocess, "run", lambda cmd, **k: ups.append((cmd, k["env"])) or types.SimpleNamespace(returncode=1))
    monkeypatch.setattr(FL.subprocess, "Popen", lambda cmd, **k: drivers.append(k["env"]) or types.SimpleNamespace(pid=1))
    monkeypatch.setattr(FL, "eyes_up", lambda *a, **k: {})
    monkeypatch.setattr(FL, "health", lambda port, timeout=5: None)
    monkeypatch.setenv(BB.ENV, "left over from the caller")
    FL.write(tmp_path / "fleet.json", p)
    FL.main(["ensure", "--run", str(tmp_path), "--hosts-only"])
    said = {c[1]: ([x for x in c if x.startswith("HOST2_WALK_ROOM")], e.get("RL_BODY")) for c, e in ups}
    assert said == {"1": (["HOST2_WALK_ROOM=0"], G1), "2": (["HOST2_WALK_ROOM=1"], H2), "3": (["HOST2_WALK_ROOM=0"], None)}
    for s, v in p["slots"].items():
        FL.driver_up(tmp_path, s, v, p)
    assert [(e["HOST2_WALK_ROOM"], e["HOST2_X"], e.get(BB.ENV)) for e in drivers] == [("0", "1", None), ("1", "1", H2), ("0", "1", None)]


def test_a_simulator_that_is_another_robot_gets_no_driver(tmp_path, monkeypatch):
    FL.write(tmp_path / "fleet.json", {"slots": {"1": {"card": 4, "port": 19101, "body": H2}, "2": {"card": 4, "port": 19102, "body": G1}}, "body": G1, "driver": {"task": A}})
    up = []
    monkeypatch.setattr(FL, "eyes_up", lambda *a, **k: {})
    monkeypatch.setattr(FL, "health", lambda port, timeout=5: {"ok": True, "body": G1})
    monkeypatch.setattr(FL, "driver_up", lambda R, s, v, plan: up.append(s))
    assert FL.main(["ensure", "--run", str(tmp_path)]) == 1
    assert up == [2] and "is a unitree_g1d_dex3, the plan says unitree_h2plus" in (tmp_path / "ALERT").read_text()


# ------------------------------------------------------------------------------------------------ the driver
def gate_at(root, name, rnd=3):
    (root / "gate").mkdir(exist_ok=True)
    g = GT.Gate(root / "gate", root / name)
    g.save(round=rnd)
    return g


def test_the_driver_of_another_robot_reads_and_writes_its_own_books(tmp_path, monkeypatch):
    own = gate_at(tmp_path, "own")
    monkeypatch.setenv(BB.ENV, H2)
    its = gate_at(tmp_path, "its")
    (tmp_path / "gate" / "rest.json").write_text(json.dumps({"rounds": {"3": {A: [1], f"{A}@{H2}": [2]}}}))
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"pick": {"held": 1.0}}}, "bodies": {H2: {"rounds": {"3": {"pick": {"near1": 1.0}}}}}}))
    v = [{"k": k, "verb_class": "pick", "instruction": "Pick up x."} for k in (1, 2)]
    assert [own.rests(A)(s) for s in v] == ["resting", None] and [its.rests(A)(s) for s in v] == [None, "resting"]
    assert own.near(A)(v[0]) == "held" and its.near(A)(v[0]) == "near1"
    (tmp_path / "gate" / "near.json").write_text(json.dumps({"rounds": {"3": {"pick": {"held": 1.0}}}}))
    os.utime(tmp_path / "gate" / "near.json", (1, 1))
    assert its.near(A)(v[0]) is None                                                                                   # nobody decided about this robot: it begins far
    e = {"step": 0, "instruction": "Pick up x.", "verb_class": "pick", "n": 1, "k": 1, "verdict": {"success": False}, "turns": 2}
    own.verb(e), its.verb(e)
    rows = [json.loads((tmp_path / n / "verbs.jsonl").read_text()) for n in ("own", "its")]
    assert "body" not in rows[0] and rows[1]["body"] == H2 and {**rows[1], "body": 0, "t0": 0} == {**rows[0], "body": 0, "t0": 0}


# ------------------------------------------------------------------------------------------------ the books
def two_robots(run):
    FL.write(run / "fleet.json", {"slots": {"1": {"driver": {"task": A}, "body": G1}, "2": {"driver": {"task": A}, "body": G1}, "3": {"driver": {"task": A}, "body": H2}}, "body": G1, "driver": {"task": A}})


def test_the_same_verb_of_two_robots_is_two_verbs(tmp_path):
    two_robots(tmp_path)
    put(tmp_path, 1, [row(phi=(0.0, 0.2))]), put(tmp_path, 2, [row(phi=(0.0, 0.4))]), put(tmp_path, 3, [row(phi=(0.0, 0.9), body=H2)])
    st = RW.score_round(tmp_path, 0)
    rows = {json.loads(x)["meta"]["driver"]: json.loads(x) for x in (tmp_path / "round_0000/samples.jsonl").read_text().splitlines()}
    G = {n: r["ret"] for n, r in rows.items()}
    assert rows["slot1"]["meta"]["baseline"] == pytest.approx(G["slot2"], abs=1e-3)                                    # the other try, and the class of ITS robot only
    assert rows["slot3"]["meta"]["baseline"] == 0.0
    assert {b: (x["asked"], x["S"]) for b, x in st["by_body"].items()} == {"own": (2, 0.15), H2: (1, 0.45)} and st["groups"] == 2


def test_which_robot_it_was_teaches_nothing():
    turns = [{"id": (b, i), "cls": "pick", "verb": f"{BB.book(A, b)}|{i % 5}|Pick up.", "phi": [0.0, 0.1 + 0.7 * (b == "")], "r": [0.1 + 0.7 * (b == "") + 0.01 * (i % 7)], "cost": [0.0], "done": False}
             for b in ("", H2) for i in range(40)]
    adv, _ = AD.estimate(turns)
    for b in ("", H2):
        assert abs(sum(adv[((b, i), 1)] for i in range(40))) < 1e-9                                                     # each robot's calls around its own mean


def test_the_verbs_that_rest_are_chosen_by_each_robots_own_tries(tmp_path):
    two_robots(tmp_path)
    vs = [v for v in FL.verb_list(A, FL.verbs_file(A)) if v["verb_class"] == "pick"]
    a, b = vs[0]["n"], vs[1]["n"]
    mixed = lambda n, body=None: [row(n, (0.0, 0.1 + 0.8 * (i % 2)), i % 2 == 1, body, ep=f"{n}{body}{i}") for i in range(8)]
    same = lambda n, body=None: [row(n, (0.0, 0.1), False, body, ep=f"{n}{body}s{i}") for i in range(8)]
    put(tmp_path, 1, mixed(a) + same(b)), put(tmp_path, 3, mixed(b, H2) + same(a, H2))
    d = CU.plan(tmp_path, 1, share=0.5, explore=0.0)
    best = {t: [x[0] for x in xs[:1]] for t, xs in d["best"].items()}
    assert best == {A: [a], f"{A}@{H2}": [b]} and set(d["rounds"]["1"]) == {A, f"{A}@{H2}"}
    alone = tmp_path / "alone"
    FL.write((alone / "x").parent / "fleet.json", {"slots": {"1": {"driver": {"task": A}}}, "driver": {"task": A}}) if alone.mkdir() is None else None
    put(alone, 1, mixed(a) + same(b))
    e = CU.plan(alone, 1, share=0.5, explore=0.0)
    assert e["rounds"]["1"][A] == d["rounds"]["1"][A] and set(e["rounds"]["1"]) == {A}                                  # the other robot changes nothing in the run's own


def test_each_robot_goes_its_own_way_from_the_near_start_to_the_far(tmp_path):
    two_robots(tmp_path)
    NR.plan(tmp_path, 0, 0.8, "near2")
    put(tmp_path, 1, [row(n, (0.0, 1.0), True, start="near2", ep=f"g{n}") for n in range(10)])
    put(tmp_path, 3, [row(n, (0.0, 0.1), False, H2, start="near2", ep=f"h{n}") for n in range(10)])
    o = NR.plan(tmp_path, 1, 0.8, "near2")
    assert o["rounds"]["1"]["pick"] == {"held": 0.0, "near2": 0.4, "near1": 0.4} and o["bodies"][H2]["rounds"]["1"]["pick"] == {"held": 0.0, "near2": 0.8, "near1": 0.0}
    assert [s for s in o["said"] if s.startswith(f"round 0 {H2} pick")] and CU.near_floors(tmp_path, 1, H2)["pick"] == CU.near_floors(tmp_path, 1)["pick"] == CU.NEAR_FLOOR
    assert NR.main(["show", "--run", str(tmp_path)]) == 0
    FL.write(tmp_path / "one" / "fleet.json", {"slots": {}}) if (tmp_path / "one").mkdir() is None else None
    assert "bodies" not in NR.plan(tmp_path / "one", 0, 0.8)


def test_the_reports_keep_them_apart(tmp_path):
    two_robots(tmp_path)
    put(tmp_path, 1, [row(n, (0.0, 0.1 + 0.1 * r), rnd=r, ep=f"g{n}{r}") for n in (1, 2) for r in (0, 1)])
    put(tmp_path, 3, [row(n, (0.0, 0.5 - 0.1 * r), body=H2, rnd=r, ep=f"h{n}{r}") for n in (1, 2) for r in (0, 1)])
    g = PR.report(tmp_path)["groups"]
    assert g["body own"]["R"]["per_10_rounds"] == pytest.approx(0.5) and g[f"body {H2}"]["R"]["per_10_rounds"] == pytest.approx(-0.5) and g["all"]["verbs"] == 4
    T = LD.tries(tmp_path, 1)
    assert len({t["verb"] for t in T}) == 4
    LD.rest(T)


def test_an_exam_never_mixes_two_robots(tmp_path):
    vs = [v for v in EV.verb_list(A) if v["verb_class"] != "base"]
    p = {"driver": {"task": A, "model": "rl"}, "bodies": {G1: 1, H2: 1}, "body": G1, "slots": {"1": {"driver": {"on_fail": "assist"}, "body": G1}, "2": {"driver": {"on_fail": "assist"}, "body": H2}}}
    for s, share in (("1", 1), ("2", 2)):
        put(tmp_path, s, [row(v["n"], (0.0, 1.0), i % share == 0, H2 if s == "2" else None, cls=v["verb_class"], key=v["key"]) for i, v in enumerate(vs)])
        FL.write(tmp_path / "drivers" / f"slot{s}" / "progress.json", {"state": "done"})
    r = EV.full(tmp_path, p, {A: EV.verb_list(A)})
    one = EV.full(tmp_path, {"driver": p["driver"], "slots": {"1": {"driver": {"on_fail": "assist"}}}}, {A: EV.verb_list(A)})
    assert {k: v for k, v in r.items() if k not in ("body", "bodies", "made")} == {k: v for k, v in one.items() if k != "made"}      # the run's own: as an exam without the other
    assert r["skill"]["done"] == len(vs) and r["bodies"][H2]["skill"]["done"] == (len(vs) + 1) // 2 and "bodies" not in r["bodies"][H2]
    assert len(EV.table([r]).splitlines()) == len(EV.table([one]).splitlines()) + 2                                    # a line each
