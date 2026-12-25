"""The learner's parts added on 12-22 for run2: advantages from a state's value, the choice of rows, the figures that say whether it learns, resting verbs."""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rua/rl_lab"), str(ROOT / "rua/tests")]
import advantage as AD  # noqa: E402
import test_rl_trainer_1222 as TR  # noqa: E402
import train_ppo as TP  # noqa: E402
from test_rl_trainer_1222 import lab  # noqa: E402,F401

from rua.host2.labtask import gate as GT  # noqa: E402
from rua.rl_lab import curriculum as CU, fleet as FL, progress as PR, reward as RW  # noqa: E402

T0 = "l6_lab1_gc_monitored_ester"


# ------------------------------------------------------------------------------------------------ advantage.py
def world(n=160, turns=8, seed=0, good=0.5):
    """Verbs in which one choice per turn (good or bad) moves phi up by about 0.05 or not at all, and luck moves it as well."""
    rng = np.random.default_rng(seed)
    out, choice = [], {}
    for i in range(n):
        phi = [0.05]
        for t in range(1, turns + 1):
            g = rng.random() < good
            choice[(i, t)] = g
            phi.append(float(np.clip(phi[-1] + 0.05 * g + rng.normal(0, 0.05), 0, 0.95)))
        r = [b - a for a, b in zip(phi, phi[1:])]
        r[-1] += 0.5 * max(0.0, phi[-1] - phi[0])
        out.append({"id": i, "cls": "door", "verb": f"T|{i % 40}", "phi": phi, "r": r, "cost": [0.0] * turns, "done": False})
    return out, choice


def told_apart(A, choice):
    a, b = [x for k, x in A.items() if choice[k]], [x for k, x in A.items() if not choice[k]]
    return (np.mean(a) - np.mean(b)) / np.sqrt(np.var(a) / len(a) + np.var(b) / len(b))


def test_a_shorter_credit_tells_a_good_turn_from_luck_better_than_the_full_return():
    turns, choice = world()
    z = {lam: told_apart(AD.estimate(turns, lam=lam)[0], choice) for lam in (0.0, 0.5, 1.0)}
    assert z[0.5] > 1.3 * z[1.0] and z[1.0] > 2, z


def test_the_value_is_never_fitted_on_the_try_it_is_used_for():
    turns, _ = world(n=48)
    a = AD.values(turns)
    turns[5] = dict(turns[5], r=[9.0] * 8)                                       # a wild try changes the value of the others, not its own
    b = AD.values(turns)
    assert np.allclose(a[5], b[5]) and not np.allclose(a[6], b[6])


def test_a_turns_cost_is_its_own_and_a_class_is_centred():
    turns, _ = world(n=40)
    turns[3]["cost"] = [0.0] * 4 + [0.3] + [0.0] * 3
    A, _ = AD.estimate(turns)
    turns[3]["cost"] = [0.0] * 8
    B, _ = AD.estimate(turns)
    d = {k: A[k] - B[k] for k in A}
    assert d[(3, 5)] < -0.29 and all(abs(x) < 0.01 for k, x in d.items() if k != (3, 5))
    assert abs(sum(A.values())) < 1e-6


def test_the_value_follows_the_returns_through_verbs_of_more_than_twelve_turns():
    turns, _ = world(n=200, turns=24)                                            # a pipetting may take 24 turns: the value must know turn 14 from turn 22
    for v in turns:
        v["r"] = [b - a for a, b in zip(v["phi"], v["phi"][1:])]                 # no payment at the end: what is left goes down turn by turn
    V, G = AD.values(turns), [AD.returns(v) for v in turns]
    m, g = np.mean([V[i] for i in range(200)], 0), np.mean(G, 0)
    assert np.abs(m - g).max() < 0.03 and m[12] - m[21] > 0.05
    assert AD.features([0.1] * 25, 14, 24)[1] > AD.features([0.1] * 25, 20, 24)[1] > 0


def test_full_credit_is_the_return_minus_the_value():
    turns, _ = world(n=40)
    A, V = AD.estimate(turns, lam=1.0)
    d = [AD.returns(v)[t - 1] - V[(v["id"], t)] - A[(v["id"], t)] for v in turns for t in range(1, 9)]
    assert max(d) - min(d) < 1e-9                                                # the same up to the class's centre


def test_a_class_seen_once_or_twice_gives_finite_numbers_and_earlier_rounds_help(tmp_path):
    turns, _ = world(n=2)
    A, _ = AD.estimate(turns)
    assert np.isfinite(list(A.values())).all()
    (tmp_path / "round_0004").mkdir()
    AD.keep(tmp_path / "round_0004" / "turns.json", world(n=60, seed=3)[0])
    h = AD.past(tmp_path, 5)
    assert [a for a, _ in h] == [1] and len(h[0][1]) == 60 and "id" not in h[0][1][0]
    B, V = AD.estimate(turns, h)
    assert np.isfinite(list(B.values())).all() and V[(0, 1)] > V[(0, 8)]          # early in a verb there is more to come


# ------------------------------------------------------------------------------------------------ reward.py --credit gae
def test_scoring_both_ways_gives_the_same_rows(tmp_path):
    rng = random.Random(1)
    d = tmp_path / "drivers" / "slot1"
    d.mkdir(parents=True)
    (tmp_path / "fleet.json").write_text(json.dumps({"slots": {"1": {}}, "driver": {"task": "T"}}))
    with open(d / "verbs.jsonl", "w") as f, open(d / "samples_r0003.jsonl", "w") as g:
        for k in range(1, 31):
            phi = [0.02]
            for _ in range(5):
                phi.append(min(0.9, max(0.0, phi[-1] + rng.uniform(-0.05, 0.1))))
            f.write(json.dumps({"round": 3, "key": f"{k % 6}|Open it", "ep": "E", "k": k, "n": k, "command": k, "verb_class": "door", "verdict": {"success": False, "code": "DOOR_SHORT"}, "end": "turns", "turns": 5,
                                "reward": [{"turn": t, "phi": p, "stage": "reach"} for t, p in enumerate(phi)], "controls": ["move:x"]}) + "\n")
            for t in range(1, 6):
                g.write(json.dumps({"messages": [], "reply": "```python\nmove(x_m=0)\n```", "reply_ids": [1, 2], "reply_lp": [0.0, 0.0],
                                    "meta": {"round": 3, "ep": "E", "k": k, "key": f"{k % 6}|Open it", "turn": t, "verb_class": "door", "finish": "stop", "tokens_out": 2}}) + "\n")
    st = {c: RW.score_round(tmp_path, 3, tmp_path / c, credit=c) for c in ("returns", "gae")}
    rows = {c: [json.loads(x) for x in open(tmp_path / c / "samples.jsonl")] for c in st}
    assert st["gae"]["samples"] == st["returns"]["samples"] == 150 and st["gae"]["S"] == st["returns"]["S"] and st["gae"]["credit"] == "gae"
    assert [r["ret"] for r in rows["gae"]] == [r["ret"] for r in rows["returns"]] and [r["adv"] for r in rows["gae"]] != [r["adv"] for r in rows["returns"]]
    assert abs(np.mean([r["adv"] for r in rows["gae"]])) < 0.05 and len(json.loads((tmp_path / "gae" / "turns.json").read_text())) == 30
    RW.main(["score", "--run", str(tmp_path), "--round", "3", "--out", str(tmp_path / "by_hand")])                      # nothing said: as the loop asks for it
    assert json.loads((tmp_path / "by_hand" / "stats.json").read_text())["credit"] == "gae" == TR.LP.parser().get_default("credit")


# ------------------------------------------------------------------------------------------------ train_ppo.py: did it move the right way?
def test_learned_sees_a_move_toward_the_better_replies_and_not_a_mere_drift():
    rng = random.Random(0)
    rows = [{"epoch": 0, "adv": a, "cls": c, "try": f"{c}{i // 6}", "moved": -4.0 + rng.gauss(0, 2) + push * a} for c, push in (("door", 1.5), ("pick", 0.0)) for i, a in enumerate(rng.gauss(0.2, 1) for _ in range(300))]
    r = TP.learned(rows)
    assert r["door"]["z"] > 4 and r["door"]["gain"] > 0.8 and abs(r["pick"]["z"]) < 2.5 and r["all"]["rows"] == 600 and r["pick"]["moved"] < -3
    assert TP.learned([dict(x, epoch=1) for x in rows]) == {"all": {"rows": 0, "gain": None, "z": None, "moved": 0.0}}


# ------------------------------------------------------------------------------------------------ progress.py
def test_the_same_verb_early_and_late_shows_learning_whatever_the_mix_of_verbs():
    rng, ts = random.Random(2), []
    for r in range(12):
        for n in range(20):
            if (n + r) % 4 == 0:                                                 # every round holds other verbs, some worth much more than others
                for _ in range(4):
                    ts.append({"task": "T", "key": f"k{n}", "n": n, "cls": "door", "round": r, "R": 0.05 * n + 0.01 * r + rng.gauss(0, 0.03), "best": 0.1, "done": 0.0})
    s, e, n = PR.slope(ts, "R")
    assert abs(s - 0.1) < 3 * e and e < 0.03 and n == 20
    p = PR.pairs(ts, 6)
    assert p["verbs"] == 20 and p["R"][1] - p["R"][0] == pytest.approx(0.06, abs=0.02)


# ------------------------------------------------------------------------------------------------ curriculum.py and the driver's side
def test_verbs_whose_tries_differ_are_asked_the_others_rest_and_come_back_now_and_then():
    verbs = [{"n": n, "verb_class": "door" if n <= 20 else "pick", "key": str(n)} for n in range(1, 41)]
    ts = [{"n": n, "cls": "door", "R": r} for n in range(1, 41) for r in ([0.0, 1.0, 0.0, 1.0] if n in (3, 7) else [1.0] * 8 if n == 5 else [0.02, 0.03, 0.02, 0.02])]
    u = CU.worth(ts, verbs)
    assert min(u[3], u[7]) > 3 * max(u[1], u[5])
    rest = [CU.choose(verbs, u, 0.3, 0.2, f"T {k}") for k in range(30)]
    assert all(not {3, 7} & r for r in rest) and rest[0] == CU.choose(verbs, u, 0.3, 0.2, "T 0")
    assert all(any(n not in r for r in rest) for n in range(1, 41)) and all(12 <= len(r) <= 28 for r in rest)
    assert all(any(n not in r for n in range(21, 41)) for r in rest)              # no class goes to sleep


def gate_at(tmp_path, rnd=None, **p):
    G = GT.Gate(tmp_path / "gate", tmp_path / "out")
    (tmp_path / "gate").mkdir(exist_ok=True)
    if rnd is not None:
        GT.write_json(tmp_path / "gate" / "gate.json", {"round": rnd, "quota_verbs": 4, "state": "run", "ahead": 4})
    G.save(**p)
    return G


def test_the_driver_takes_the_list_of_the_round_its_next_verb_belongs_to(tmp_path):
    G = gate_at(tmp_path, 7, round=7, verbs_in_round=1)
    f, say = tmp_path / "gate" / "rest.json", G.rests("T")
    pick = {"k": 4, "verb_class": "pick"}
    assert say(pick) is None                                                     # no file: every verb is asked
    f.write_text(json.dumps({"rounds": {"6": {"T": [9]}, "7": {"T": [4], "U": [5]}, "8": {"T": [6]}}}))
    assert say(pick) == "resting" and say({"k": 5, "verb_class": "pick"}) is None and say({"k": 4, "verb_class": "base"}) is None
    G.save(verbs_in_round=4)                                                     # its quota is done: the next verb is round 8's
    assert G.coming() == 8 and say(pick) is None and say({"k": 6, "verb_class": "door"}) == "resting"
    G.save(round=9, verbs_in_round=0)                                            # no list for it yet: the last one before it
    GT.write_json(tmp_path / "gate" / "gate.json", {"round": 9, "quota_verbs": 4, "state": "run"})
    assert G.coming() == 9 and say({"k": 6, "verb_class": "door"}) == "resting"
    time.sleep(0.02)
    f.write_text("{")
    assert say({"k": 6, "verb_class": "door"}) == "resting"                      # half written: what was read last stays


def test_plan_keeps_one_list_per_round_and_the_loop_writes_it_once(tmp_path):
    (tmp_path / "drivers").mkdir()
    (tmp_path / "fleet.json").write_text(json.dumps({"slots": {"1": {"driver": {"task": T0}}}, "driver": {"task": T0}}))
    a = CU.plan(tmp_path, 0, 0.5, 0.0)
    b = CU.plan(tmp_path, 1, 0.5, 0.3)
    hand = [v for v in FL.verb_list(T0) if v["verb_class"] != "base"]
    assert set(b["rounds"]) == {"0", "1"} and b["rounds"]["0"] == a["rounds"]["0"] and 0.35 * len(hand) < len(a["rounds"]["0"][T0]) <= 0.5 * len(hand) + 1
    assert len(b["rounds"]["1"][T0]) < len(a["rounds"]["0"][T0]) and {str(k) for k in (3, 4, 5, 6)} == set([CU.plan(tmp_path, k, 0.5, 0.0) for k in (2, 3, 4, 5, 6)][-1]["rounds"])
    assert CU.plan(tmp_path, 7, 1.0)["rounds"]["7"] == {T0: []}


# ------------------------------------------------------------------------------------------------ loop.py: the learning rate follows the KL, a round's verbs are chosen once
PLAN = """
import json, os, sys
a = dict(zip(sys.argv[2::2], sys.argv[3::2])); f = os.path.join(a["--run"], "gate", "rest.json"); k = a["--round"]
d = json.load(open(f)) if os.path.exists(f) else {"rounds": {}, "asked": {}}
assert k not in d["rounds"]
d["rounds"][k] = {"T": [1]}; d["asked"][k] = {"T": {"door": [2, 3]}}
json.dump(d, open(f, "w")); open(os.path.join(a["--run"], "planned.txt"), "a").write(k + " " + a["--share"] + chr(10))
"""


def test_the_rate_follows_the_kl_and_a_rounds_verbs_are_chosen_once_and_in_time(lab):
    LP = TR.LP
    f = LP.HERE / "train_ppo.py"
    f.write_text(f.read_text().replace('"kl": 0.01', '"kl": 0.01, "kl_last": 0.01'))
    (LP.HERE / "curriculum.py").write_text(PLAN)
    more = ("--kl-aim", "0.04", "--lr", "1e-4", "--focus", "0.5")
    assert lab.start("--rounds", "3", *more) == 0
    assert [x.split()[-1] for x in lab.trained()] == ["0.0001", "0.00014"] and LP.read_json(lab.run / "state.json")["lr_now"] == pytest.approx(1.96e-4)
    assert (lab.run / "planned.txt").read_text().splitlines()[:4] == ["0 0.5", "1 0.5", "2 0.5", "3 0.5"]
    (lab.run / "control.json").write_text(json.dumps({"lr": 5e-5, "kl_aim": 0.01}))
    assert lab.start("--rounds", "5", *more) == 0                                 # started again: goes on, takes a said lr once, then follows again (KL = aim: stays)
    assert [x.split()[-1] for x in lab.trained()][2:] == ["5e-05", "5e-05"]
    ks = [x.split()[0] for x in (lab.run / "planned.txt").read_text().splitlines()]
    assert ks == sorted(set(ks), key=int)


def test_without_focus_no_list_is_written(lab):
    (TR.LP.HERE / "curriculum.py").write_text("raise SystemExit(1)")
    assert lab.start("--rounds", "2") == 0 and not (lab.run / "gate" / "rest.json").exists() and not (lab.run / "curriculum.out").exists()


# ------------------------------------------------------------------------------------------------ tree_lm.py: every reply a node of its own, the prompts before them
def rows_with_shared_prompts():
    rng = np.random.default_rng(4)
    manual, out = rng.integers(0, 9999, 700), []
    for verb in range(3):
        facts = np.concatenate([manual, rng.integers(0, 9999, 300 + 64 * verb)])
        for _ in range(3):
            prompt = np.concatenate([facts, rng.integers(0, 9999, rng.integers(5, 200))])
            reply = rng.integers(0, 9999, rng.integers(2, 150))
            ids = np.concatenate([prompt, reply[:-1]])
            out.append({"ids": ids.astype(np.int32), "cid": ids.astype(np.int64), "pos": np.tile(np.arange(len(ids)), (3, 1)), "n_prompt": len(prompt), "reply_ids": reply})
    return out


def test_a_split_tree_holds_every_row_whole_and_its_replies_apart():
    import tree_lm as M
    rows = rows_with_shared_prompts()
    G, S = M.Group(rows, prompt_grad=False), None
    S, full, T0 = G.split, M.Group(rows), G.split["T0"]
    t = M.Tree([s["cid"] for s in rows], cuts=[(s["n_prompt"] - 1) // 64 * 64 for s in rows])
    assert t.n_shared == G.n_nodes - len(rows) and sorted(t.leaf) == list(range(t.n_shared, G.n_nodes)) and G.T <= full.T + 64 * len(rows)
    ids, b = G.t["ids"].numpy(), S["b"]
    for i, s in enumerate(rows):
        r, x, y = t.seg[t.leaf[i]]
        assert r == i and x == (s["n_prompt"] - 1) // 64 * 64 and y == len(s["ids"])
        j = t.leaf[i] - t.n_shared
        path = ids[b["kv"].numpy()[b["cu_k"][j]:b["cu_k"][j + 1]]]                 # what the row's reply looks at: its whole prompt and itself
        assert (path == s["ids"]).all() and b["cu_q"][j + 1] - b["cu_q"][j] == y - x
        assert (ids[S["tail"].numpy()[3 * j:3 * j + 3]] == s["ids"][x - 3:x]).all()      # the convolution's three tokens before it
        if t.parent[t.leaf[i]] >= 0:
            q, _, z = t.seg[t.parent[t.leaf[i]]]
            assert int(S["from"][j]) == t.parent[t.leaf[i]] and z == x and (rows[q]["ids"][:z] == s["ids"][:z]).all()
        at = G.t["where"].numpy()[G.t["row"].numpy() == i]
        assert at.min() >= T0 and (ids[at][1:] == s["reply_ids"][:-1]).all() and ids[at[0]] == s["ids"][s["n_prompt"] - 1]
    # the convolution of the replies: [3 tokens before | own] of every one, and only the own ones kept
    m, ext = len(rows), np.concatenate([ids[S["tail"].numpy()], ids[T0:]])
    y = ext[b["conv"].numpy()]
    assert (y[b["keep"].numpy()] == ids[T0:]).all() and len(y) == G.T - T0 + 3 * m
    a, ext = S["a"], np.concatenate([ids[:T0], [-1]])
    y = ext[a["conv"].numpy()]
    assert (y[a["keep"].numpy()] == ids[:T0]).all() and (y[:3] == -1).all()
    assert [lv["b"] for lv in S["levels"]][-1] == T0 and all(lv["par"] is None or lv["par"].min() >= 0 for lv in S["levels"])


def test_the_learning_rate_follows_the_kl_but_not_up_after_a_warm_up():
    from types import SimpleNamespace as NS
    from rua.rl_lab import loop as LP
    me = NS(a=NS(kl_aim=0.02, lr=None, lr_min=5e-6, lr_max=5e-4, warmup=None), s={}, log=lambda *_: None)

    def after(**log):
        me.a.lr = 1e-4
        LP.Loop.follow_kl(me, log)
        return me.a.lr
    assert after(kl_last=0.002, steps_done=8, opt_steps_total=8) == pytest.approx(1e-4)               # small because the rate was still rising: says nothing
    assert after(kl_last=0.002, steps_done=8, opt_steps_total=30) == pytest.approx(1.4e-4)
    assert after(kl_last=0.18, steps_done=1, opt_steps_total=1, stopped="kl") == pytest.approx(5e-5)  # far too high: halved, also in the first update
    assert after(kl_last=None, steps_done=0, opt_steps_total=0) == pytest.approx(1e-4)


def test_verbs_never_tried_are_drawn_from_the_whole_task():
    verbs = [{"n": n, "verb_class": "pick"} for n in range(1, 101)]
    u = CU.worth([], verbs)
    asked = [set(range(1, 101)) - CU.choose(verbs, u, 0.4, 0.0, f"task {k}") for k in (0, 0, 1)]
    assert asked[0] == asked[1] != asked[2] and all(len(a) == 40 for a in asked)              # the same draw for every reader of a round, another one in the next
    assert 10 <= len([n for n in asked[0] if n > 50]) <= 30                                   # not the first forty


def test_every_epoch_measures_the_kl_to_the_base_model():
    import random
    use, w = TP.ref_groups(16, 3, 0.1, random.Random(1))
    assert len(use) == 48 and [sum(use[i:i + 16]) for i in (0, 16, 32)] == [2, 2, 2] and w == 8.0
    use, w = TP.ref_groups(4, 1, 0.1, random.Random(1))
    assert sum(use) == 1 and w == 4.0                                                          # never none: the guard needs the figure
    assert TP.ref_groups(4, 2, 0.0, random.Random(1)) == ([False] * 8, 0.0)


def two_labs(seed, n=40):
    """The same class in two tasks: in A half of the turns bring something, in B hardly any."""
    out = []
    for name, good in (("A", 0.8), ("B", 0.1)):
        for v in world(n=n, seed=seed, good=good)[0]:
            out.append(dict(v, id=(name, v["id"]), verb=v["verb"].replace("T|", name + "|")))
    return out


def test_the_same_class_in_two_labs_has_two_values():
    now, before = two_labs(0), [(1, two_labs(1)), (2, two_labs(2))]
    V = AD.values(now, before)
    mean = lambda name, x: np.mean([x(v)[0] for v in now if v["id"][0] == name])
    for name in "AB":
        got, true, mixed = mean(name, lambda v: V[v["id"]]), mean(name, AD.returns), np.mean([AD.returns(v)[0] for v in now])
        assert abs(got - true) < 0.5 * abs(mixed - true)                                       # much nearer to its own lab's than to the mean of both


def test_a_class_may_be_missing_in_a_round_or_be_new_in_it():
    turns, _ = world(n=30, seed=3)
    new = [dict(v, id=("new", v["id"]), cls="valve", verb=f"B|{v['id']}") for v in world(n=2, seed=4)[0]]           # two tries of a class never seen before
    old = [dict(v, cls="press") for v in world(n=30, seed=5)[0]]                                                      # presses only in the round before
    for now, before in ((turns + new, [(1, old)]), (turns + new[:1], [(1, old)]), (new[:1], []), ([], [(1, old)])):
        A, V = AD.estimate(now, before)
        assert set(A) == {(v["id"], t) for v in now for t in range(1, 9)} and all(np.isfinite(list(A.values()) + list(V.values())))


def test_what_the_body_cannot_do_is_neither_asked_nor_resting(tmp_path):
    from rua.host2.labtask import doable as DO0
    # 12-22: a task that has such verbs today (Parr's were the verbs behind the lab's cage: its gate opens now)
    task = next(t for t in FL.VERBS if any(DO0.impossible(CU.BODY, t)(v) for c in json.loads(Path(FL.verbs_file(t)).read_text())["commands"] for v in c.get("verbs") or [] if v["verb_class"] != "base"))
    (tmp_path / "gate").mkdir()
    (tmp_path / "fleet.json").write_text(json.dumps({"slots": {"1": {"card": 4, "port": 18701}}, "driver": {"task": task}}))
    d = CU.plan(tmp_path, 0, share=0.6)
    from rua.host2.labtask import doable as DO
    cannot = DO.impossible(CU.BODY, task)
    raw = [v for c in json.loads(Path(FL.verbs_file(task)).read_text())["commands"] for v in c.get("verbs") or []]
    out = {v["n"] for v, r in zip(FL.verb_list(task), raw) if v["verb_class"] != "base" and cannot(r)}
    hand = {v["n"] for v in FL.verb_list(task) if v["verb_class"] != "base"}
    assert out and not out & set(d["rounds"]["0"][task]) and sum(n for _, n in d["asked"]["0"][task].values()) == len(hand - out)


# ------------------------------------------------------------------------------------------------ the lists say where a picked thing stands
def raw_verbs(f):
    return [v for c in json.loads(Path(f).read_text())["commands"] for v in c.get("verbs") or []]


def test_every_recorded_pick_has_its_place():
    """Many rows of the doable table name a pick by the place it is picked from: without the place in the lists, half of the picks done by hand did not count."""
    lists = [FL.verbs_file(t) for t in FL.VERBS] + [FL.verbs_file(T0, {"HOST2_ROOM_INVENTORY": f"{T0}=tools_hexane"})]
    assert len(set(lists)) == 11
    for f in lists:
        for v in raw_verbs(f):
            assert bool(v.get("from_place")) == (v["verb_class"] == "pick"), (f.name, v)


def test_what_the_hand_can_do_is_counted_by_that_place(tmp_path, monkeypatch, capsys):
    from rua.host2.labtask import doable as DO
    pick = {"verb_class": "pick", "item": "vial_1", "instruction": "Pick up vial_1."}
    (tmp_path / "list.json").write_text(json.dumps({"commands": [{"i": 1, "verbs": [dict(pick, from_place="hood_pad:P1"), {"verb_class": "base"}, dict(pick, from_place="gc:tray"), dict(pick, from_place="cupboard:T1")]}]}))
    (tmp_path / "hand.json").write_text(json.dumps({"_what": "rows", "pick|vial_1|hood_pad:*": {"state": "shown"}, "pick|vial_1|gc:tray": {"state": "impossible"}}))
    monkeypatch.setattr(DO, "FOLDER", tmp_path)
    monkeypatch.setattr(FL, "VERBS", {T0: tmp_path / "list.json"})
    n = CU.tasks_for("hand", 1)["tasks"][T0]
    assert set(n) == {"pick"} and [n["pick"][k] for k in ("shown", "not_shown", "impossible", "unseen")] == [1, 0, 1, 1]
    CU.main(["tasks", "--body", "hand", "--pick", "1"])
    out = capsys.readouterr().out.splitlines()
    assert "all 3 hand verbs: 1 of a kind" in out[-2] and "1 impossible, 1 without a row" in out[-2] and out[-1] == "TASK=" + T0


def test_a_new_list_keeps_the_place():
    from types import SimpleNamespace as NS
    from rua.host2.labtask import compile as CP
    verb = {"k": 1, "verb_class": "pick", "verb": "pick", "item": "vial_1", "target": None, "station": "hood", "instruction": "Pick up vial_1.", "source": "executor tables"}
    ex = NS(trace=[{"step": 1, "status": "verbs", "call": {}, "verbs": [dict(verb, from_place="hood_pad:P1"), dict(verb, k=2)]}], world=None, ex=NS(start_station="hood", unexpanded=[]))
    a, b = CP.worklist(T0, {}, ex, [{"tool": "bash", "step": 1, "command": "chemlab move"}])["commands"][0]["verbs"]
    assert a["from_place"] == "hood_pad:P1" and "from_place" not in b
