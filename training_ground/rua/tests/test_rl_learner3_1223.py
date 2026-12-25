"""more use of a row (rows of two rounds in an update), the rate's KL rule, the weight of the words before the code, near starts and floors by class,
the one-line thought.  Every switch at its default leaves things as they were."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rua/rl_lab"), str(ROOT / "rua/tests")]
from rua.tests import needs  # noqa: E402
needs.model()
import train_ppo as TP  # noqa: E402
import test_rl_trainer_1222 as TR  # noqa: E402
from test_rl_trainer_1222 import lab  # noqa: E402,F401

from rua.host2 import step_session as SS  # noqa: E402
from rua.rl_lab import curriculum as CU, loop as LP, nearstart as NR  # noqa: E402


# ------------------------------------------------------------------------------------------------ rows of several rounds
def prepared(tmp_path, monkeypatch, files, *more):
    import multiprocessing as mp

    import rows as R

    def enc(line):
        d = json.loads(line)
        ids = np.arange(200) + 1000 * d["i"]
        return {"ids": ids, "cid": ids.astype(np.int64), "pos": np.tile(np.arange(200), (3, 1)), "n_prompt": 191, "reply_ids": np.arange(10), "old_lp": np.zeros(10, np.float32),
                "adv": d["adv"], "cls": "pick", "cut": False, "temperature": 1.0, "images": [], "meta": {"policy": "it_0003"}}

    class Pool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def map(self, fn, xs, chunksize=1): return [fn(x) for x in xs]
    monkeypatch.setattr(R, "encode_line", enc)
    monkeypatch.setattr(mp, "get_context", lambda *_: type("C", (), {"Pool": Pool}))
    names = []
    for n, advs in enumerate(files):
        f = tmp_path / f"s{n}.jsonl"
        f.write_text("".join(json.dumps({"i": 100 * n + i, "adv": a}) + "\n" for i, a in enumerate(advs)))
        names.append(str(f))
    info = TP.prepare(TP.parser().parse_args(["--samples", ",".join(names), "--out", str(tmp_path / "o"), "--cards", "0", *more]), 1, str(tmp_path))
    import pickle
    return info, pickle.load(open(tmp_path / "plan.pkl", "rb"))["samples"]


def test_each_round_is_cut_by_its_own_measure_and_the_older_rows_are_marked(tmp_path, monkeypatch):
    info, S = prepared(tmp_path, monkeypatch, ([.1, .2, .3, .4], [2., 3., .5, .6]), "--keep-share", "0.5")
    assert info["rows_read"] == 8 and info["rows_used"] == 4 and info["rows_older"] == 2                   # (cut together, the new round would have kept none)
    assert sorted((s["age"], s["adv"]) for s in S) == [(0, .3), (0, .4), (1, 2.), (1, 3.)]
    info, S = prepared(tmp_path, monkeypatch, ([.1, .2, .3, .4],), "--keep-share", "0.5")
    assert "rows_older" not in info and [s["age"] for s in S] == [0, 0] and "code_at" not in S[0]          # one round: as before


def test_a_row_seen_before_does_not_count_as_learned():
    rows = [{"epoch": 0, "adv": a, "cls": "door", "try": f"t{i}", "moved": m, **g} for i, (a, m, g) in enumerate([(1, -1, {}), (-1, 1, {}), (1, 9, {"age": 1}), (-1, -9, {"age": 1})])]
    r = TP.learned(rows)["all"]
    assert r["rows"] == 2 and r["gain"] == pytest.approx(-1)


def test_the_loop_gives_an_update_the_last_rounds_and_leaves_out_a_round_that_was_taken_back(lab, monkeypatch):      # noqa: F811
    f = TR.LP.HERE / "train_ppo.py"                                                                        # the stand-in's folder (TR.LP, not LP: the fixture moves that one)
    assert str(ROOT) not in str(f)
    f.write_text(f.read_text() + 'open(os.path.join(os.path.dirname(out), "from.txt"), "a").write(" ".join(os.path.basename(os.path.dirname(x)) for x in a["--samples"].split(",")) + "\\n")\n')
    assert lab.start("--rounds", "2") == 0 and (lab.run / "from.txt").read_text().split("\n")[:1] == ["round_0000"]
    (lab.run / "control.json").write_text(json.dumps({"rows_rounds": 2, "words_weight": 0.3, "lr_max": 1e-4}))
    assert lab.start("--rounds", "4") == 0
    assert (lab.run / "from.txt").read_text().splitlines()[1:] == ["round_0001 round_0000", "round_0002 round_0001"]
    me = NS(a=NS(rows_rounds=3), s={"skipped": {"3": "the round was judged bad"}}, rd=lambda k: lab.run / f"round_{k:04d}")
    assert [p.parent.name for p in LP.Loop.samples_for(me, 4)] == ["round_0003", "round_0001"]
    assert [p.parent.name for p in LP.Loop.samples_for(me, 1)] == ["round_0000"]


# ------------------------------------------------------------------------------------------------ the rate
def test_the_tail_rule_takes_the_last_third_and_does_not_rise_on_the_policys_own_rows():
    me = NS(a=NS(kl_aim=0.02, lr=None, lr_min=5e-6, lr_max=5e-4, warmup=None, kl_rule="tail"), s={}, log=lambda *_: None)

    def after(**log):
        me.a.lr = 1e-4
        LP.Loop.follow_kl(me, dict({"steps_done": 8, "opt_steps_total": 30}, **log))
        return me.a.lr
    assert after(kl_last=0.08, kl_tail=0.02, tail_own_share=0.1) == pytest.approx(1e-4)
    assert after(kl_last=0.02, kl_tail=0.08, tail_own_share=0.1) == pytest.approx(5e-5)
    assert after(kl_last=0.02, kl_tail=0.005, tail_own_share=0.1) == pytest.approx(1.4e-4)
    assert after(kl_last=0.02, kl_tail=0.005, tail_own_share=0.8) == pytest.approx(1e-4)
    assert after(kl_last=0.02, kl_tail=0.08, tail_own_share=0.8) == pytest.approx(5e-5)
    me.a.kl_rule = "last"
    assert after(kl_last=0.08, kl_tail=0.02) == pytest.approx(5e-5)
    a = LP.parser().parse_args(["--run", "r", "--policy", "p", "--train-cards", "0"])
    assert (a.kl_rule, a.rows_rounds, a.words_weight, a.floors, a.near_share) == ("last", 1, None, None, None)


# ------------------------------------------------------------------------------------------------ near starts and floors by class
def test_the_near_share_may_be_said_by_class(tmp_path):
    assert NR.share_word("0.8") == NR.share_word(0.8) == 0.8 and NR.share_word("recap=1, pour=0.5") == {"recap": 1.0, "pour": 0.5} == NR.share_word({"recap": 1, "pour": 0.5})
    for bad in ("recap=2", "nothing=1", {"door ": 0.5, "x": 1}):
        with pytest.raises(ValueError):
            NR.share_word(bad)
    stage = "recap=held,pour=held,pipette=held"
    o = NR.plan(tmp_path, 1, {"recap": 1.0, "pour": 0.5}, stage)["rounds"]["1"]
    assert set(o) == {"recap", "pour"} and o["recap"]["held"] == 1.0 and o["pour"]["held"] == 0.5
    old = NR.plan(tmp_path / "b", 1, 0.8, stage, ["recap", "pour", "pipette"])["rounds"]["1"]
    assert {c: x["held"] for c, x in old.items()} == {"recap": 0.8, "pour": 0.8, "pipette": 0.8}
    assert NR.plan(tmp_path / "c", 1, {"recap": 0}, stage)["rounds"]["1"] == {}


def test_a_class_may_be_left_to_the_helper_or_to_its_spread():
    verbs = [{"n": n, "verb_class": c} for n, c in enumerate(["pick"] * 40 + ["scrape"] * 10 + ["recap"] * 10, 1)]
    u = {v["n"]: {"pick": 0.3, "scrape": 0.1, "recap": 0.1}[v["verb_class"]] for v in verbs}
    of = lambda rest, c: sum(v["verb_class"] == c and v["n"] not in rest for v in verbs)
    was = CU.choose(verbs, u, 0.3, 0.0, "s")
    assert (of(was, "pick"), of(was, "scrape"), of(was, "recap")) == (18, 2, 2)
    now = CU.choose(verbs, u, 0.3, 1.0, "s", {"scrape": -1})
    assert of(now, "scrape") == 0 and of(now, "pick") == 40 and of(now, "recap") == 10                     # never asked, whatever the lot says
    assert of(CU.choose(verbs, u, 0.3, 0.0, "s", {"scrape": 0, "recap": 0.5}), "scrape") == 0 and of(CU.choose(verbs, u, 0.3, 0.0, "s", {"scrape": 0, "recap": 0.5}), "recap") == 5
    assert LP.floors_of({"scrape": -1}) == LP.floors_of("scrape=-1") == {"scrape": -1.0} and LP.floors_of(None) == {}


# ------------------------------------------------------------------------------------------------ the text and the words' weight
def test_one_short_line_is_said_in_both_places_only_when_asked(monkeypatch):
    monkeypatch.delenv("RUA_THOUGHT", raising=False)
    assert SS.thought() == ("at most five short lines of thought", "At most five short lines") and SS.SYSTEM.count(SS.THOUGHT["five"][0]) == 1
    monkeypatch.setenv("RUA_THOUGHT", "one")
    assert SS.thought() == ("one short line of thought", "One short line")
    from test_stop_on_miss_1223 import Short, code, session
    s, _ = session([code("done()")], Short())
    assert "Each reply: one short line of thought, then ONE" in s.system() and "five short" not in s.system()
    s.run()
    assert "five short lines" not in json.dumps(s.model.seen if hasattr(s.model, "seen") else "")
    monkeypatch.setenv("RUA_THOUGHT", "nonsense")
    assert SS.thought() == SS.THOUGHT["five"]


def test_the_code_begins_at_its_fence(monkeypatch):
    import rows as R
    words = ["I ", "open ", "it.\n\n", "```", "python\n", "move()", "\n", "```", "<end>"]
    split = ["a ", "``", "`python\n", "x"]
    for w, want in ((words, 3), (split, 1), (["no ", "code"], 2), (["a `b` c ", "```", "x"], 1)):
        monkeypatch.setattr(R, "_TOK", NS(decode=lambda ids, w=w: "".join(w[i] for i in ids)))
        assert R.code_start(list(range(len(w)))) == want


# ------------------------------------------------------------------------------------------------ the surrogate
def test_a_row_of_an_older_policy_pulls_back_with_the_clip_and_not_with_the_weight():
    """A token distribution that has moved since the row was sampled; the advantage is a coin flip that has nothing to do with the token.  The expected
    gradient (exact: summed over the tokens under the old policy) must be nothing.  With the clip it points back to the old policy."""
    import torch
    torch.manual_seed(0)
    old = torch.randn(50)
    now = (old + 0.35 * torch.randn(50)).requires_grad_(True)
    p_old = old.softmax(0)

    def step(loss):
        g = torch.zeros(50)
        for a in (1.0, -1.0):
            lp = now.log_softmax(0)
            g += torch.autograd.grad((p_old * loss(old.log_softmax(0), lp, torch.full((50,), a))).sum(), now)[0]
        return -g                                                                                        # what the optimizer would add
    moved = (now - old).detach()
    clip, weight = step(lambda o, n, a: TP.clipped_loss(o, n, a, 0.2)[0]), step(lambda o, n, a: TP.weighted_loss(o, n, a, 100.0)[0])
    assert float(clip @ moved) < 0 and float(torch.cosine_similarity(clip, moved, 0)) < -0.2
    assert float(weight.abs().max()) < 1e-6 and float(clip.abs().max()) > 1e-2
    capped = step(lambda o, n, a: TP.weighted_loss(o, n, a, 3.0)[0])
    assert float(capped.norm()) < 0.05 * float(clip.norm())


def test_the_weighted_loss_is_the_plain_gradient_when_nothing_moved():
    import torch
    lp = torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
    adv = torch.tensor([1.0, -2.0, 0.5])
    v, ratio, lr, cut = TP.weighted_loss(lp.detach(), lp, adv, 3.0)
    v.sum().backward()
    assert torch.allclose(lp.grad, -adv) and torch.allclose(v.detach(), -adv) and not cut.any() and torch.allclose(ratio, torch.ones(3))
    v, _, _, cut = TP.weighted_loss(lp.detach() - 2.0, lp, adv, 3.0)
    assert cut.all() and torch.allclose(torch.autograd.grad(v.sum(), lp)[0], -3.0 * adv)


# ------------------------------------------------------------------------------------------------ a run that begins with a learned policy
def test_a_run_may_begin_with_a_learned_policy_and_never_calls_it_the_base_model(lab, tmp_path):                    # noqa: F811
    src = tmp_path / "old" / "it_0043"
    for d in ("adapter", "adapter_srv"):
        (src / d).mkdir(parents=True)
        (src / d / "adapter_model.safetensors").write_text("learned")
    (src / "optimizer.pt").write_text("o")
    assert lab.start("--rounds", "4", "--start-from", str(src)) == 0
    assert (lab.run / "it_0000/adapter_srv/adapter_model.safetensors").read_text() == "0"                   # the base model stays what its name says
    assert (lab.run / "it_0001/adapter/adapter_model.safetensors").read_text() == "learned" and (lab.run / "it_0001/started_from").read_text().strip() == str(src)
    assert [x.split(" lr")[0] for x in lab.trained()] == ["it_0002 from it_0001", "it_0003 from it_0002"]
    assert ("load", "it_0001") in lab.srv.log and [json.loads(x)["round"] for x in (lab.run / "rounds.jsonl").read_text().splitlines()] == [1, 2, 3]
    s = json.loads((lab.run / "state.json").read_text())
    assert s["reference"]["round"] == 1 and s["good"] == "it_0003"
    assert lab.start("--rounds", "5", "--start-from", str(src)) == 0 and lab.trained()[-1].startswith("it_0004 from it_0003")      # a second start goes on


def test_a_run_that_has_begun_takes_no_other_start(lab, tmp_path):                                                # noqa: F811
    assert lab.start("--rounds", "1") == 0
    with pytest.raises(SystemExit, match="has begun already"):
        lab.start("--rounds", "3", "--start-from", str(tmp_path))


# ------------------------------------------------------------------------------------------------ a share of the tries stays with the policy the run began with
def gate_of(tmp_path, frozen=None):
    from rua.host2.labtask import gate as G
    (tmp_path / "gate").mkdir(exist_ok=True)
    G.write_json(tmp_path / "gate/gate.json", {"round": 4, "quota_verbs": 12, "state": "run", **({"frozen": frozen} if frozen else {})})
    g = G.Gate(tmp_path / "gate", tmp_path / "drivers/slot7", log=lambda *_: None)
    g.p.update(round=4, ep="E1")
    return g


def verb_row(g, k):
    n = len((g.out / "verbs.jsonl").read_text().splitlines()) if (g.out / "verbs.jsonl").is_file() else 0
    g.verb({"step": "s", "instruction": f"i{k}", "k": k, "n": k, "verb_class": "pick", "turns": 2, "verdict": {"success": True, "code": "OK"}, "reward": []})
    return json.loads((g.out / "verbs.jsonl").read_text().splitlines()[n])


def test_the_lot_gives_a_share_of_the_tries_to_the_frozen_policy_and_says_so(tmp_path):
    ctx = NS(step="s")
    g = gate_of(tmp_path)
    assert "frozen" not in g.marks({"k": 3, "instruction": "i3"}, ctx, {}) and "frozen" not in verb_row(g, 3)                    # no share: as before
    g = gate_of(tmp_path, {"policy": "it_0001", "share": 0.1})
    m = [g.marks({"k": k, "instruction": f"i{k}"}, ctx, {})["frozen"] for k in range(2000)]
    assert set(m) == {None, "it_0001"} and 0.07 < sum(x is not None for x in m) / 2000 < 0.13
    a, b = m.index("it_0001"), m.index(None)
    for k, want in ((a, "it_0001"), (b, None)):
        assert g.marks({"k": k, "instruction": f"i{k}"}, ctx, {})["frozen"] == want and verb_row(g, k).get("frozen") == want      # the same lot again
    g.marks({"k": a, "instruction": "x"}, ctx, {})
    assert "frozen" not in verb_row(g, b)                                                                                       # another verb's draw is not taken for this one
    g = gate_of(tmp_path, {"policy": "it_0001", "share": 0.1})
    g.marks({"k": a, "instruction": "x"}, ctx, {})
    (tmp_path / "gate/gate.json").write_text(json.dumps({"round": 4, "state": "run"}))
    assert g.marks({"k": a, "instruction": "x"}, ctx, {})["frozen"] is None                                                      # taken back: the client's old mark goes too


def test_the_client_asks_the_older_policy_only_for_those_tries(tmp_path, monkeypatch):
    p, box = TR._client(tmp_path, monkeypatch, [TR._answer()])
    box["adapters"], p.stray_s = ["it_0001", "it_0007"], 0.05
    for f in (None, "it_0001", None, "it_0004"):                      # the last one is not on the server: the newest answers after a while, and the try says so (test_strayed_1223.py)
        p.context(round=1, ep="e", key="k", frozen=f)
        TR._ask(p)
    assert [b["lora_path"] for b in box["bodies"]] == ["it_0007", "it_0001", "it_0007", "it_0007"] and p.strayed["asked"] == "it_0004"


def test_the_older_policy_stays_on_the_server_beside_the_newest_two(tmp_path, monkeypatch):
    import serving as SV
    srv = TR._Server(["it_0000"])
    monkeypatch.setattr(SV, "call", srv)
    first = TR._update(tmp_path, "it_0001")
    SV.load("u", first, 2, ("it_0001",))
    for n in ("it_0002", "it_0003", "it_0004"):
        SV.load("u", TR._update(tmp_path, n), 2, ("it_0001",))
    assert SV.adapters("u") == ["it_0001", "it_0003", "it_0004"]       # three: what the server has room for
    SV.load("u", tmp_path / "it_0003", 1, ("it_0001",))
    assert SV.adapters("u") == ["it_0001", "it_0003"] and SV.pin("u", first) is None
    srv.names.remove("it_0001")
    assert SV.pin("u", first) is not None and sorted(srv.names) == ["it_0001", "it_0003"]


def frozen_round(tmp_path, frozen):
    from rua.rl_lab import reward as RW
    d = tmp_path / "drivers/slot1"
    d.mkdir(parents=True)
    rows, calls = [], []
    for k in range(30):
        f = {"frozen": "it_0001"} if frozen and k % 5 == 0 else {}
        rows.append({"round": 2, "ep": "e", "k": k, "n": k, "key": f"s|i{k}", "command": "s", "verb_class": "pick", "instruction": f"i{k}", "turns": 1, "verdict": {"success": k % 2 == 0, "code": "OK" if k % 2 == 0 else "X"},
                     "reward": [{"turn": 0, "phi": 0.0}, {"turn": 1, "phi": 0.5}], "timing": [{"turn": 1, "n_prims": 1}], "controls": ["move:reached"], "start": "far", "end": "done", **f})
        calls.append({"messages": [], "reply": "```python\nmove()\n```", "reply_ids": [1], "reply_lp": [0.0], "meta": {"round": 2, "ep": "e", "k": k, "key": f"s|i{k}", "turn": 1, "verb_class": "pick", **f}})
    (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "samples_r0002.jsonl").write_text("".join(json.dumps(r) + "\n" for r in calls))
    st = RW.score_round(tmp_path, 2, tmp_path / "round_0002", credit="gae", lam=0.85)
    return st, [json.loads(x)["meta"]["k"] for x in (tmp_path / "round_0002/samples.jsonl").read_text().splitlines()]


def test_nothing_is_learned_from_the_frozen_tries(tmp_path):
    st, ks = frozen_round(tmp_path / "a", True)
    assert len(ks) == 24 and not any(k % 5 == 0 for k in ks) and st["left_out"] == {"frozen policy": 6} and st["asked"] == 24
    assert len(json.loads((tmp_path / "a/round_0002/turns.json").read_text())) == 24                       # nor does the value see them
    st, ks = frozen_round(tmp_path / "b", False)
    assert len(ks) == 30 and st["left_out"] == {} and st["asked"] == 30


def test_the_loop_keeps_the_first_policy_loaded_and_tells_the_drivers(lab, tmp_path):                           # noqa: F811
    src = tmp_path / "old" / "it_0043"
    for d in ("adapter", "adapter_srv"):
        (src / d).mkdir(parents=True)
        (src / d / "adapter_model.safetensors").write_text("learned")
    assert lab.start("--rounds", "8", "--start-from", str(src), "--frozen-share", "0.1") == 0
    assert json.loads((lab.run / "gate/gate.json").read_text())["frozen"] == {"policy": "it_0001", "share": 0.1}
    assert lab.srv.names[0] == "it_0001" and len(lab.srv.names) == 3 and lab.srv.names[-1] == "it_0007"
    assert (lab.run / "it_0001/adapter_srv").is_dir() and not (lab.run / "it_0002/adapter_srv").is_dir()    # its copy for the servers is not cleaned away


def test_the_lead_is_found_when_there_is_one_and_not_when_there_is_none(tmp_path):
    from rua.rl_lab import lead as LD
    rng = np.random.default_rng(3)
    for name, gain in (("a", 0.0), ("b", 0.3)):
        for s in range(8):
            d = tmp_path / name / "drivers" / f"slot{s}"
            d.mkdir(parents=True)
            with open(d / "verbs.jsonl", "w") as f:
                for r in range(1, 21):
                    for k in range(12):
                        fr = rng.random() < 0.1
                        ok = bool(rng.random() < 0.1 + 0.05 * k + (0 if fr else gain))
                        f.write(json.dumps({"round": r, "ep": "e", "k": k, "key": f"s|{k}", "verb_class": "pick" if k % 2 else "place", "turns": 2, "verdict": {"success": ok, "code": "OK" if ok else "X"}, "start": "far",
                                            "timing": [{"n_prims": 2}], "controls": ["move:stopped", "hand:reached"] if fr else ["move:stopped", "look:ok"], **({"frozen": "it_0001"} if fr else {})}) + "\n")
    a, b = LD.report(tmp_path / "a", 20), LD.report(tmp_path / "b", 20)
    assert abs(a["whole"][0]) < 2.5 * a["whole"][1] and abs(b["whole"][0] - 0.3) < 3 * b["whole"][1] and b["whole"][0] > 4 * b["whole"][1] and b["rounds"] == 20
    assert b["whole"][2] + b["whole"][3] == 1920 and "frozen" in b["line"] and " 0/" in b["line"].split("missed move")[1]
    assert LD.lead([])[0] is None
    # loud: below minus its error from the 10th round on, below its error from the 25th on; not before
    for name, sign in (("worse", 1), ("none", 0)):
        d = tmp_path / name / "drivers/slot1"
        d.mkdir(parents=True)
        with open(d / "verbs.jsonl", "w") as f:
            for r in range(1, 31):
                for i in range(20):
                    ok = (i % 4 < (2 if i % 10 else 4)) if sign else (i + r) % 2 == 0
                    f.write(json.dumps({"round": r, "ep": "e", "k": 1, "key": "s|1", "verb_class": "pick", "turns": 1, "verdict": {"success": ok, "code": "X"}, "start": "far", **({"frozen": "it_0001"} if i % 10 == 0 else {})}) + "\n")
        said = [LD.report(tmp_path / name, r)["loud"] for r in (3, 9, 10, 15, 24, 25)]
        assert said == ([False, False, True, True, True, True] if sign else [False] * 5 + [True]), (name, said)


# ------------------------------------------------------------------------------------------------ the check that the loss does not pull back
def test_the_check_sees_the_clip_pull_back_and_the_weight_not():
    import torch
    torch.manual_seed(1)
    rows, n = 400, 60
    old = -torch.rand(rows, n) * 2
    way = 0.25 * torch.randn(rows, n)                                         # what the updates since the sampling have done to the tokens
    adv = torch.randn(rows)                                                 # luck
    got = {}
    for how in ("clip", "weight"):
        z = TP.push(old, old + way, adv[:, None].expand(rows, n), how, 0.2, 3.0) * way
        got[how] = TP.pull_back({(how, "shuffled"): torch.stack([z.sum(), (z.sum(1) ** 2).sum(), (TP.push(old, old + way, adv[:, None].expand(rows, n), how, 0.2, 3.0) ** 2).sum(), (way ** 2).sum()])})[how]["shuffled"]
    assert got["clip"][1] < -8 and abs(got["weight"][1]) < 3
    new = (old + way).requires_grad_()                                      # push is minus the derivative of the loss that is trained with
    for how, loss in (("clip", TP.clipped_loss(old, new, adv[:, None].expand(rows, n), 0.2)[0]), ("weight", TP.weighted_loss(old, new, adv[:, None].expand(rows, n), 3.0)[0])):
        g, = torch.autograd.grad(loss.sum(), new)
        assert torch.allclose(-g, TP.push(old, new.detach(), adv[:, None].expand(rows, n), how, 0.2, 3.0), atol=1e-5)


def test_the_clean_gain_is_no_longer_above_zero_for_an_update_that_knows_nothing():
    """12-23 an earlier check / an earlier check: long, unsure replies and those of the policy before lose log-prob in any update and have the lower credit."""
    import random
    TP, rng = TR.TP, random.Random(2)

    def rows(push):
        out = []
        for i in range(1600):
            n, new, turn = rng.randint(40, 400), rng.random() < .45, rng.randint(1, 9)
            lp = -n * rng.uniform(.05, .25)
            a = rng.gauss(0, 1) - .004 * (n - 220) + .5 * new
            out.append({"epoch": 0, "adv": a, "cls": rng.choice(("pick", "door")), "try": f"t{i // 4}", "turn": turn, "n": n, "lp": lp, "same": new,
                        "moved": -.3 - 1.2 * (not new) + .02 * lp + rng.gauss(0, 1) + push * a})
        return out
    r = TP.learned(rows(0.0))["all"]
    assert r["z"] > 3 and abs(r["z_clean"]) < 3 and abs(r["clean"]) < .1                                  # the raw one sees learning where there is none
    r = TP.learned(rows(.3))["all"]
    assert r["z_clean"] > 5 and .2 < r["clean"] < .5
    old = [{k: v for k, v in x.items() if k != "lp"} for x in rows(0.0)]
    assert "clean" not in TP.learned(old)["all"]                                                           # an older run's rows: only the raw one
    bad = rows(0.0)
    bad[7]["lp"] = float("nan")
    assert "clean" not in TP.learned(bad)["all"] and TP.learned(bad)["all"]["gain"] is not None              # a report never costs a finished update


def test_a_low_lam_is_refused_at_the_start_and_in_control_json(lab, capsys):      # noqa: F811
    """12-23: .3 taught run2 to let go before looking; left out it was taken without a word."""
    LP = TR.LP
    assert LP.lam_too_low("gae3", .85) == LP.lam_too_low("gae", 1.0) == LP.lam_too_low("returns", None) == ""
    assert "is not given" in LP.lam_too_low("gae", None) and "below" in LP.lam_too_low("gae2", .3)
    lab.run.mkdir(exist_ok=True)
    base = ["--run", str(lab.run), "--policy", "http://x/v1", "--train-cards", "0", "--ensure", ""]
    for more in (["--credit", "gae3"], ["--credit", "gae3", "--lam", "0.3"], []):
        assert LP.main(base + more) == 4 and "letting go before looking" in capsys.readouterr().err
    assert "not started" in (lab.run / "ALERT").read_text() and not (lab.run / "trained.txt").is_file()
    (lab.run / "ALERT").unlink()
    (lab.run / "control.json").write_text(json.dumps({"lam": 0.3}))
    assert lab.start("--rounds", "2", "--credit", "gae3", "--lam", "0.85") == 0
    said = [x for x in (lab.run / "loop.log").read_text().splitlines() if "control: lam" in x]
    assert len(said) == 1 and "not taken" in said[0]                                                       # once, and the run goes on with its own
