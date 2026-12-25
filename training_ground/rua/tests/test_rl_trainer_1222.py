"""The trainer area of the RL training ground (rua/rl_lab: policy, rows, tree_lm, train_ppo, serving, loop) - the parts that need no card.
What needs one: check_parity.py (log-probs = the server's), check_grad.py (gradient = transformers' own), loop_dry.py (rounds end to end)."""
import base64
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[1] / "rl_lab"
sys.path.insert(0, str(LAB))
torch = pytest.importorskip("torch")
from rua.tests import needs  # noqa: E402
needs.model()
import loop as LP  # noqa: E402
import server_adapter as SA  # noqa: E402
import serving as SV  # noqa: E402
import train_ppo as TP  # noqa: E402
import tree_lm as M  # noqa: E402


# ---------------------------------------------------------------- the prefix tree
def _rows(*lens, common=700, seed=0, reply=9):
    """rows with one common beginning, pairs of them with a longer one."""
    r = np.random.default_rng(seed)
    head = r.integers(1, 1000, common)
    mid = [r.integers(1, 1000, 333) for _ in range(len(lens))]
    out = []
    for i, n in enumerate(lens):
        ids = np.concatenate([head, mid[i // 2], r.integers(1, 1000, n)]).astype(np.int64)
        out.append({"ids": ids, "cid": ids, "pos": np.tile(np.arange(len(ids)), (3, 1)), "n_prompt": len(ids) - reply + 1, "reply_ids": np.append(ids[-reply + 1:], 7)})
    return out


def test_every_row_can_be_read_back_from_the_tree_and_segments_start_on_chunk_borders():
    S = _rows(50, 300, 10, 64, 200)
    G = M.Group(S)
    t = M.Tree([s["cid"] for s in S])
    ids, off = G.t["ids"].numpy(), np.cumsum([0] + [b - a for _, a, b in t.seg])
    assert all(a % M.ALIGN == 0 for _, a, _ in t.seg) and G.T < G.n_flat * 0.55
    for i, s in enumerate(S):
        k, parts = t.leaf[i], []
        while k >= 0:
            parts.append(ids[off[k]:off[k + 1]])
            k = t.parent[k]
        assert np.array_equal(np.concatenate(parts[::-1]), s["ids"])
    # the positions that predict the reply: the token there is the one before the target
    w, tgt, row = (G.t[x].numpy() for x in ("where", "tgt", "row"))
    for i, s in enumerate(S):
        assert np.array_equal(tgt[row == i], s["reply_ids"])
        assert np.array_equal(ids[w[row == i]], s["ids"][s["n_prompt"] - 1:])


def test_a_segment_sees_the_three_tokens_before_it_and_its_whole_path():
    S = _rows(100, 100, 100)
    G, t = M.Group(S), M.Tree([s["cid"] for s in S])
    ids = np.append(G.t["ids"].numpy(), -1)                                 # index T = nothing before the first token
    conv, off = G.t["conv"].numpy(), np.cumsum([0] + [b - a for _, a, b in t.seg])
    at = 0
    for k, (r, a, b) in enumerate(t.seg):
        want = np.concatenate([np.full(max(0, 3 - a), -1), S[r]["ids"][max(0, a - 3):b]])
        assert np.array_equal(ids[conv[at:at + 3 + b - a]], want)
        at += 3 + b - a
        kv = G.t["kv"].numpy()[int(G.t["cu_k"][k]):int(G.t["cu_k"][k + 1])]
        assert np.array_equal(ids[kv], S[r]["ids"][:b])
    assert off[-1] == G.T


def test_two_prompts_with_other_pictures_do_not_share_them():
    pix = [np.zeros((64, 64, 3), np.uint8), np.ones((64, 64, 3), np.uint8)]
    S = []
    for i in range(3):
        s = _rows(80, common=640)[0]
        key = min(i, 1)                                                     # rows 1 and 2 show the same picture, row 0 another one
        s["cid"] = s["cid"].copy()
        s["cid"][320:324] = -(key * 4096 + np.arange(4) + 1)
        s["images"] = [(key, 320, 4, pix[key])]
        S.append(s)
    G = M.Group(S)
    assert len(G.pixels) == 2 and len(G.t["img_tok"]) == 8                  # each different picture once, at two places
    assert M.Tree([s["cid"] for s in S]).seg[0][2] == 320                   # what is common ends before the picture


# ---------------------------------------------------------------- groups, steps, loss
def test_every_group_is_trained_exactly_once_per_epoch():
    """12-22: the leftover of the last step replaced the first step's rows instead of joining the last but one."""
    for n in range(1, 40):
        for world in (1, 2, 4):
            costs, rows = [100 + 7 * i for i in range(n)], [6] * n
            for per in (6, 32, 64, 1000):
                steps = TP.make_steps(costs, rows, per, world, seed=n)
                assert sorted(g for s in steps for b in s for g in b) == list(range(n))
                assert all(len(s) == world for s in steps)
    s = TP.make_steps([10.0] * 32, [4] * 32, 64, 4, 1)
    assert [[len(b) for b in x] for x in s] == [[4] * 4] * 2                # even shares


def test_groups_keep_to_the_memory_and_neighbours_share():
    S = _rows(*[60] * 12)
    for kw in ({"room_gb": 1.2}, {"room_gb": 1.6}, {"room_gb": 99.0, "max_tokens": 2500}):
        g = TP.make_groups(S, **kw)
        assert sorted(i for x in g for i in x) == list(range(12)) and 1 < len(g) < 12
        for x in g:
            G = M.Group([S[i] for i in x])
            assert G.T <= kw.get("max_tokens", 1e9) + 64 * len(x)
            assert TP.GB_TREE * G.T + TP.GB_PATH * G.t["kv"].numel() <= kw["room_gb"] * 1.1       # the bound holds for the tree as it is laid out
    assert len(TP.make_groups(S, 99.0, share=False)) == 12 and len(TP.make_groups(S, 99.0, max_rows=5)) == 3


def test_a_tree_too_big_for_the_card_goes_in_parts_with_the_same_sum():
    class G:
        def __init__(self, idx):
            self.idx, self.T = idx, 100 * len(idx)
    flat, said, seen = torch.zeros(3), [], []

    def run(g):
        flat.add_(sum(g.idx))                                               # part of the gradient is there before the memory runs out
        if len(g.idx) > 3:
            raise torch.OutOfMemoryError("CUDA out of memory")
        seen.extend(g.idx)
        return torch.tensor([float(len(g.idx)), float(sum(g.idx))])
    flat.fill_(5.0)                                                         # what earlier trees of this step left
    idx = list(range(1, 12))
    stat = TP.run_safe(idx, G(idx), run, G, flat, torch.empty(3), said.append)
    assert sorted(seen) == idx and flat.tolist() == [5.0 + 66] * 3 and stat.tolist() == [11.0, 66.0] and said
    with pytest.raises(MemoryError):
        TP.run_safe([1], G([1]), lambda g: (_ for _ in ()).throw(torch.OutOfMemoryError("x")), G, flat, torch.empty(3), said.append)


def test_the_loss_is_the_clipped_surrogate():
    old, new = torch.zeros(4), torch.log(torch.tensor([1.5, 1.5, 0.5, 1.1])).requires_grad_()
    loss, ratio, _, clipped = TP.clipped_loss(old, new, torch.tensor([1.0, -1.0, 1.0, 1.0]), 0.2)
    assert torch.allclose(loss, torch.tensor([-1.2, 1.5, -0.5, -1.1])) and clipped.tolist() == [True, False, False, False]
    loss.sum().backward()
    assert new.grad[0] == 0 and torch.allclose(new.grad[1:], torch.tensor([1.5, -0.5, -1.1]))      # pushed far enough: no further


def test_walks_and_rows_without_advantage_are_left_out(tmp_path, monkeypatch):
    import rows as R

    def enc(line):
        d = json.loads(line)
        ids = np.arange(200) + d["i"]
        return {"ids": ids, "cid": ids.astype(np.int64), "pos": np.tile(np.arange(200), (3, 1)), "n_prompt": 191, "reply_ids": np.arange(10), "old_lp": np.zeros(10, np.float32),
                "adv": d["adv"], "cls": d["cls"], "cut": False, "temperature": 1.0, "images": [], "meta": {"policy": "it_0003"}}
    monkeypatch.setattr(R, "encode_line", enc)
    f = tmp_path / "s.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in ({"i": 0, "adv": 1.0, "cls": "door"}, {"i": 1, "adv": -1.0, "cls": "pick"}, {"i": 2, "adv": 1.0, "cls": "base"}, {"i": 3, "adv": 0.0, "cls": "pick"})))

    class Pool:                                                             # in this process: the stand-in encoder is not importable elsewhere
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def map(self, fn, xs, chunksize=1): return [fn(x) for x in xs]
    import multiprocessing as mp
    monkeypatch.setattr(mp, "get_context", lambda *_: type("C", (), {"Pool": Pool}))
    info = TP.prepare(TP.parser().parse_args(["--samples", str(f), "--out", str(tmp_path / "o"), "--cards", "0"]), 1, str(tmp_path))
    assert info["rows_used"] == 2 and info["left_out"] == {"class base is not trained": 1, "advantage 0": 1} and set(info["adv_by_class"]) == {"door", "pick"}


# ---------------------------------------------------------------- the served policy
def test_the_servers_adapter_is_the_same_map():
    a, b, x = torch.randn(4, 16), torch.randn(20, 4), torch.randn(16)
    out = SA.convert({"m.in_proj_qkv.lora_A.weight": a, "m.in_proj_qkv.lora_B.weight": b, "m.out_proj.lora_A.weight": a}, (5, 5, 10))
    y = torch.cat([out[f"m.in_proj_{s}.lora_B.weight"] @ (out[f"m.in_proj_{s}.lora_A.weight"] @ x) for s in "qkv"])
    assert torch.allclose(y, b @ (a @ x), atol=1e-5) and "m.out_proj.lora_A.weight" in out and len(out) == 7


def test_the_check_tells_the_trained_policy_from_the_one_before():
    r = np.random.default_rng(0)
    old = r.normal(-1, 0.5, 400)
    new = old + r.normal(0, 0.1, 400)
    probe = {"seqs": [{"old": old.tolist(), "new": new.tolist()}]}
    noise = r.normal(0, 0.02, 400)
    more = r.normal(0, 0.02, 400)
    good = SV.compare([(new + noise).tolist()], probe, [(old + more).tolist()])
    assert good["ok"] and good["tells"] and SV.compare([(new + noise).tolist()], probe)["ok"]
    assert not SV.compare([(old + noise).tolist()], probe, [(old + more).tolist()])["ok"]             # still the old weights
    assert not SV.compare([(new + r.normal(0, 0.3, 400)).tolist()], probe)["ok"]
    small = {"seqs": [{"old": old.tolist(), "new": (old + 0.001).tolist()}]}                          # an update below the noise: it says so
    assert SV.compare([(old + noise).tolist()], small)["ok"] and not SV.compare([(old + noise).tolist()], small)["tells"]


class _Server:
    """What serving.py asks of SGLang."""

    def __init__(self, names):
        self.names, self.log, self.root = list(names), [], {}

    def __call__(self, url, path, body=None, timeout=0):
        if path == "/v1/models":
            return {"data": [{"id": "Qwen3.5-9B"}] + [{"id": n, "parent": "Qwen3.5-9B", "root": self.root.get(n, f"/elsewhere/{n}/adapter_srv")} for n in self.names]}
        self.log.append((path.split("_")[0][1:], body["lora_name"]))
        self.names.remove(body["lora_name"]) if path.startswith("/unload") else self.names.append(body["lora_name"])
        self.root[body["lora_name"]] = body.get("lora_path")
        return {"success": True}


def _update(root, name):
    (root / name / "adapter_srv").mkdir(parents=True)
    (root / name / "adapter_srv" / "adapter_model.safetensors").write_text("x")
    return root / name


def test_loading_keeps_the_last_two_and_going_back_takes_the_newer_ones_away(tmp_path, monkeypatch):
    srv = _Server(["it_0000"])
    monkeypatch.setattr(SV, "call", srv)
    for n in ("it_0001", "it_0002", "it_0010"):
        SV.load("u", _update(tmp_path, n))
    assert SV.adapters("u") == ["it_0002", "it_0010"]                        # by number, not by letter
    SV.load("u", tmp_path / "it_0001")                                      # back to an older one: nothing newer may stay the policy
    assert SV.adapters("u") == ["it_0001"]
    with pytest.raises(RuntimeError, match="not a finished update"):
        SV.load("u", tmp_path / "it_0003")


# ---------------------------------------------------------------- the client
def _client(tmp_path, monkeypatch, answers, adapters=("it_0003",), **kw):
    from rua.rl_lab import policy as P
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    box = {"adapters": list(adapters), "bodies": []}

    def models(self):
        return [{"id": "Qwen3.5-9B", "max_model_len": 262144}] + [{"id": n, "parent": "Qwen3.5-9B"} for n in box["adapters"]]
    monkeypatch.setattr(P.RLPolicy, "_models", models)

    def post(url, body, timeout):
        box["bodies"].append(body)
        a = answers[min(len(box["bodies"]), len(answers)) - 1]
        if isinstance(a, Exception):
            raise a
        return a if isinstance(a, tuple) else (200, json.dumps(a))
    return P.RLPolicy(tmp_path / "out", post=post, **kw), box


def _answer(text="```python\nx()\n```", ids=(1, 2, 3), finish="stop", versions=("v1",)):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish, "response_token_ids": list(ids),
                         "logprobs": {"content": [{"token": "t", "logprob": -0.5 * i} for i in range(len(ids))]},
                         "meta_info": {"weight_versions": [{"version": v} for v in versions]}}], "usage": {"prompt_tokens": 11, "completion_tokens": len(ids)}}


def _ask(p):
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
    return p.generate(["look", {"png": png}], system="you see")


def test_a_call_leaves_one_row_with_its_tokens_and_the_policy_that_sampled_it(tmp_path, monkeypatch):
    p, box = _client(tmp_path, monkeypatch, [_answer(), _answer(finish="length")])
    p.context(round=7, ep="ep_1", key="3|Open the door")
    p.tag(verb_class="door", turn=1)
    _ask(p)
    box["adapters"] = ["it_0003", "it_0010"]                                # swapped between two calls
    p.tag(verb_class="door", turn=2)
    _ask(p)
    r = [json.loads(x) for x in (tmp_path / "out" / "samples_r0007.jsonl").read_text().splitlines()]
    assert [b["lora_path"] for b in box["bodies"]] == ["it_0003", "it_0010"] == [x["meta"]["policy"] for x in r]
    assert r[0]["reply_ids"] == [1, 2, 3] and r[0]["reply_lp"] == [0.0, -0.5, -1.0]
    assert [x["meta"]["cut"] for x in r] == [False, True] and r[1]["meta"]["turn"] == 2 and r[0]["meta"]["key"] == "3|Open the door"
    assert r[0]["meta"]["sampling"]["temperature"] and Path(r[0]["messages"][-1]["content"][1]["path"]).is_file()


def test_a_swap_or_a_restart_costs_time_but_no_row_and_no_verb(tmp_path, monkeypatch):
    p, box = _client(tmp_path, monkeypatch, [_answer(finish="abort"), _answer(versions=("v1", "v2")), (503, "loading"), _answer(text="ok")])
    out = _ask(p)
    rows = [json.loads(x) for x in (tmp_path / "out" / "samples.jsonl").read_text().splitlines()]
    assert len(box["bodies"]) >= 4 and len(rows) == 1 and rows[0]["reply"] == "ok" and p.resampled >= 2 and out.text == "ok"


# ---------------------------------------------------------------- the loop: figures and limits
def _p(rnd, state="running", verbs=0, alive=True):
    return ({"round": rnd, "state": state, "verbs_in_round": verbs}, alive)


def test_a_round_ends_without_the_dead_and_the_last_few():
    over = lambda P, now=100.0, since=None: LP.round_over(P, 5, 4, None, 0.0, now, 0.8, 60.0, 1000.0, since)[:3]
    assert over({i: _p(5, "waiting", 4) for i in range(4)})[0]
    assert not over({i: _p(4, "waiting", 4) for i in range(4)})[0]           # they have not seen the new round yet
    P = {i: _p(5, "waiting", 4) for i in range(8)}
    assert over({**P, 8: _p(5, "running", 1, alive=False), 9: _p(3, "opening")})[0]     # one died, one opens its scene again
    late = {**P, 8: _p(5, "running", 1), 9: _p(5, "running", 2)}
    ok, _, since = over(late)
    assert not ok and since == 100.0 and not over(late, 159.0, since)[0] and over(late, 161.0, since)[0]
    few = {**{i: _p(5, "waiting", 4) for i in range(3)}, **{i: _p(5, "running", 0, alive=False) for i in range(3, 10)}}
    assert not over(few)[0] and over(few, 1001.0)[0]                         # most are gone: only the longest time ends it
    none = {i: _p(5, "running", 0) for i in range(4)}
    assert not over(none, 900.0)[0] and over(none, 1001.0)[0] and over({i: _p(5, alive=False) for i in range(4)}, 1001.0)[0]      # nothing judged, nobody there: not for ever


def _reply_rows(n, tokens, cls="door", code=True, cut=False):
    return [{"reply": "```python\nx()\n```" if code else "words", "meta": {"verb_class": cls, "tokens_out": tokens, "cut": cut}} for _ in range(n)]


def test_the_guard_sees_replies_that_run_away_but_not_another_mix_of_verbs():
    st = lambda no_try=0.1: {"shortcuts": {"hand_verbs_ended_without_a_try": no_try, "one_turn_verbs": 0.2}}
    ref = LP.reply_figures(_reply_rows(50, 200) + _reply_rows(50, 600, "pick"))
    judge = lambda rows, stats=None: LP.judge_round(LP.reply_figures(rows), stats or st(), ref, st())[1]
    assert judge(_reply_rows(10, 210) + _reply_rows(90, 590, "pick")) == []  # more long verbs: no drift
    assert "reply length" in judge(_reply_rows(50, 600) + _reply_rows(50, 1500, "pick"))[0]
    assert judge(_reply_rows(50, 400) + _reply_rows(50, 1000, "pick")) == []   # several calls in one block: longer, not a run-away
    assert "reply length" in judge(_reply_rows(60, 40))[0]
    assert "without code" in judge(_reply_rows(40, 200) + _reply_rows(20, 200, code=False))[0]
    assert "without a try" in judge(_reply_rows(50, 200), st(0.6))[0]
    paid = {"S": 0.3, "shortcuts": {"hand_verbs_ended_without_a_try": 0.25}}
    assert "shortcut is paid" in LP.judge_round(ref, paid, ref, {"S": 0.1, "shortcuts": {"hand_verbs_ended_without_a_try": 0.1}})[1][0]
    up = {"shortcuts": {"return_of_a_first_call": -0.2, "return_of_giving_up_at_once": -0.14}}
    fine = {"shortcuts": {"return_of_a_first_call": 0.05, "return_of_giving_up_at_once": -0.14}}
    assert "giving up at once" in LP.judge_round(ref, up, ref, fine)[1][0] and LP.judge_round(ref, up, ref, up)[1] == [] == LP.judge_round(ref, fine, ref, fine)[1]


def test_the_guard_on_an_update():
    good = {"kl": 0.02, "ref_kl": 0.03, "entropy_first": 0.8, "stopped": "kl"}
    assert LP.judge_update(good, 0.8) == []
    assert LP.judge_update(dict(good, kl=0.3), 0.8) and LP.judge_update(dict(good, entropy_first=1.6), 0.8) and LP.judge_update(dict(good, stopped="not finite"), 0.8)


# ---------------------------------------------------------------- the loop as a whole, with stand-ins for drivers, reward, trainer and server
REWARD = """
import json, os, sys
a = dict(zip(sys.argv[2::2], sys.argv[3::2])); k = int(a["--round"]); out = a["--out"]; os.makedirs(out, exist_ok=True)
long = os.path.exists(os.path.join(a["--run"], "grow")) and k >= 2 or os.path.exists(os.path.join(a["--run"], "grow1")) and k >= 1
row = {"reply": "```python\\n```", "adv": 1.0, "meta": {"verb_class": "door", "tokens_out": 900 if long else 200, "policy": "it_%04d" % k}}
open(os.path.join(out, "samples.jsonl"), "w").write("".join(json.dumps(row) + "\\n" for _ in range(20)))
json.dump({"S": 0.1 * k, "shortcuts": {}}, open(os.path.join(out, "stats.json"), "w"))
"""
TRAIN = """
import json, os, sys, time
a = dict(zip(sys.argv[1::2], sys.argv[2::2])); out = a["--out"]
open(os.path.join(os.path.dirname(out), "trained.txt"), "a").write(os.path.basename(out) + " from " + os.path.basename(a.get("--init", "-")) + " lr " + a["--lr"] + "\\n")
if os.path.exists(os.path.join(os.path.dirname(out), "slow")): time.sleep(60)
os.makedirs(out + "/adapter_srv"); open(out + "/adapter_srv/adapter_model.safetensors", "w").write("x"); open(out + "/optimizer.pt", "w").write("x")
json.dump({"kl": 0.01, "ref_kl": 0.01, "entropy_first": 0.8, "stopped": None}, open(out + "/train_log.json", "w"))
"""


@pytest.fixture
def lab(tmp_path, monkeypatch):
    code, run = tmp_path / "code", tmp_path / "run"
    code.mkdir()
    (code / "reward.py").write_text(REWARD)
    (code / "train_ppo.py").write_text(TRAIN)
    (code / "serving.py").write_text("import os, sys; os.makedirs(sys.argv[2] + '/adapter_srv'); open(sys.argv[2] + '/adapter_srv/adapter_model.safetensors', 'w').write('0')")
    monkeypatch.setattr(LP, "HERE", code)
    monkeypatch.setattr(LP, "PY_SIM", sys.executable)
    monkeypatch.setattr(LP, "PY_TRAIN", sys.executable)
    srv = _Server(["it_0000"])
    monkeypatch.setattr(SV, "call", srv)
    end = threading.Event()

    def drivers():                                                          # three drivers; they do a round's quota as soon as it opens
        while not end.is_set():
            g = LP.read_json(run / "gate" / "gate.json")
            for i in range(3 if g else 0):
                d = run / "drivers" / f"slot{i}"
                d.mkdir(parents=True, exist_ok=True)
                LP.write_json(d / "progress.json", {"round": g["round"], "state": "waiting", "verbs_in_round": g["quota_verbs"], "pid": os.getpid()})
            time.sleep(0.02)
    th = threading.Thread(target=drivers, daemon=True)
    th.start()

    def start(*extra):
        L = LP.Loop(LP.parser().parse_args(["--run", str(run), "--policy", "http://x/v1", "--train-cards", "0", "--ensure", "", "--min-rows", "5", "--poll-s", "0.02", *extra]))
        try:
            return L.go()
        finally:
            L.lock.close()
    yield type("Lab", (), {"run": run, "srv": srv, "start": staticmethod(start), "trained": staticmethod(lambda: (run / "trained.txt").read_text().splitlines())})
    end.set()
    th.join(2)


def test_rounds_updates_and_swaps_in_order_and_a_restart_goes_on(lab):
    assert lab.start("--rounds", "2") == 0
    assert lab.trained() == ["it_0001 from - lr 5e-05"] and SV.adapters("u")[-1] == "it_0001"
    (lab.run / "control.json").write_text(json.dumps({"lr": 1e-05}))
    assert lab.start("--rounds", "4") == 0
    assert lab.trained()[1:] == ["it_0002 from it_0001 lr 1e-05", "it_0003 from it_0002 lr 1e-05"] and SV.adapters("u") == ["it_0002", "it_0003"]
    rows = [json.loads(x) for x in (lab.run / "rounds.jsonl").read_text().splitlines()]
    assert [r["round"] for r in rows] == [0, 1, 2, 3] and rows[0]["update"]["name"] == "it_0001" and rows[2]["S"] == 0.2 and "update" not in rows[3]
    assert lab.start("--rounds", "4") == 0 and len(lab.trained()) == 3       # nothing left to do: nothing is done twice


def test_a_server_that_dies_is_started_again_and_the_swap_waits_for_it(lab, monkeypatch):
    up, started = [True], []

    def call(url, path, body=None, timeout=0):
        if path == "/load_lora_adapter" and body["lora_name"] == "it_0002" and not started:
            up[0] = False                                                   # it dies when the second update is to be loaded
        if not up[0]:
            raise ConnectionRefusedError("refused")
        return lab.srv(url, path, body, timeout)
    monkeypatch.setattr(SV, "call", call)

    def restart(self, url, why):
        started.append(self.s["serving"])                                   # with the policy it served
        lab.srv.names[:] = [self.s["serving"]]
        up[0] = True
    monkeypatch.setattr(LP.Loop, "restart_server", restart)
    tick = LP.Loop.tick
    monkeypatch.setattr(LP.Loop, "tick", lambda self: (setattr(self, "t_server", 0.0 if self.s.get("serving") else 9e12), tick(self)))      # look at the server at every turn (once it serves:
    assert lab.start("--rounds", "4", "--server-dead-s", "0.2", "--retry-s", "0.5") == 0                                                    # while the first policy is being written, 0.2 s are no silence)
    assert started == ["it_0002"] and lab.srv.names[-1] == "it_0003"


def test_a_new_run_begins_with_its_own_policy_whatever_the_server_held(lab):
    """12-22: a run on the server of the run before had its first round played by that run's it_0003."""
    lab.srv.names[:] = ["it_0001", "it_0003"]
    held, open_ = [], LP.Loop.open
    LP.Loop.open = lambda self, k: (held.append(dict(SV.folders("u"))), open_(self, k))
    try:
        assert lab.start("--rounds", "2") == 0
    finally:
        LP.Loop.open = open_
    assert held[0] == {"it_0000": str(lab.run / "it_0000")}                  # and it_0001 of the other run is not taken for ours either
    assert held[-1]["it_0001"] == str(lab.run / "it_0001")


def test_a_runaway_right_after_the_first_update_goes_back_to_the_base_model(lab):
    lab.run.mkdir(exist_ok=True)
    (lab.run / "grow1").write_text("")
    assert lab.start("--rounds", "4") == 4                                   # once it goes back by itself, the second time it stays halted
    h = json.loads((lab.run / "HALTED.json").read_text())
    assert h["good"] == "it_0000" == SV.adapters("u")[-1] and h["kind"] == "policy" and "second time" in h["why"]
    assert " loop: halted, the policy ran away: " in (lab.run / "ALERT").read_text()
    a, b = lab.trained()
    assert a.startswith("it_0001 from -") and b.startswith("it_0003 from -") and float(b.split()[-1]) == pytest.approx(0.5 * float(a.split()[-1]))      # half the learning rate
    (lab.run / "HALTED.json").unlink()
    (lab.run / "grow1").unlink()
    assert lab.start("--rounds", "6") == 0 and not (lab.run / "ALERT").exists()
    assert lab.trained()[2].startswith("it_0005 from -")                    # learned anew from the base model, which has nothing to go on from


def test_old_optimizer_states_go_the_adapters_one_can_go_back_to_stay(lab):
    assert lab.start("--rounds", "8") == 0
    have = lambda what: sorted(d.parent.name for d in lab.run.glob(f"it_*/{what}"))
    assert have("train_log.json") == [f"it_000{i}" for i in range(1, 8)] and have("optimizer.pt") == ["it_0005", "it_0006", "it_0007"]
    assert have("adapter_srv") == ["it_0000", "it_0005", "it_0006", "it_0007"]                 # the base model stays


def test_without_overlap_a_round_opens_only_when_its_policy_is_loaded(lab, monkeypatch):
    seen, open_ = [], LP.Loop.open

    def spy(self, k):
        if str(k) not in self.s["opened"]:
            seen.append((k, SV.adapters("u")[-1]))
        open_(self, k)
    monkeypatch.setattr(LP.Loop, "open", spy)
    assert lab.start("--rounds", "3", "--no-overlap") == 0 and seen == [(0, "it_0000"), (1, "it_0001"), (2, "it_0002")]


def test_a_policy_that_runs_away_is_taken_back(lab):
    (lab.run).mkdir(exist_ok=True)
    (lab.run / "grow").write_text("")                                       # from round 2 on the replies are 4.5 times as long
    assert lab.start("--rounds", "6") == 4
    h = json.loads((lab.run / "HALTED.json").read_text())
    assert "reply length" in h["why"] and h["good"] == "it_0001" and SV.adapters("u") == ["it_0001"]      # round 2 was sampled by it_0002, round 4 by it_0004
    assert [x.split(" from ")[0] for x in lab.trained()] == ["it_0001", "it_0002", "it_0004"] and " from it_0001" in lab.trained()[2]      # nothing learned from the bad round
    assert lab.start("--rounds", "6") == 4 and len(lab.trained()) == 3       # still halted
    (lab.run / "HALTED.json").unlink()
    (lab.run / "grow").unlink()
    assert lab.start("--rounds", "7") == 0
    assert lab.trained()[3].startswith("it_0006 from it_0001")              # on from the good policy


def test_what_the_loop_started_ends_with_it(lab):
    import signal
    import subprocess
    lab.run.mkdir(exist_ok=True)
    (lab.run / "slow").write_text("")
    code = (f"import sys, time; sys.path.insert(0, {str(LAB)!r}); import loop as LP, serving as SV; LP.HERE = LP.Path({str(LP.HERE)!r}); LP.PY_SIM = LP.PY_TRAIN = sys.executable\n"
            "names = []\n"
            "def call(url, path, body=None, timeout=0):\n"
            "    if path != '/v1/models':\n"
            "        names.append({'id': body['lora_name'], 'parent': 'b', 'root': body['lora_path']})\n"
            "    return {'success': True, 'data': names}\n"
            "SV.call = call\n"
            f"sys.exit(LP.main(['--run', {str(lab.run)!r}, '--policy', 'http://x/v1', '--train-cards', '0', '--ensure', '', '--min-rows', '5', '--poll-s', '0.02', '--lam', '0.85']))")
    p = subprocess.Popen([sys.executable, "-B", "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    kids = []
    for _ in range(300):
        time.sleep(0.1)
        kids = [int(x) for x in subprocess.run(["ps", "-o", "pid=", "--ppid", str(p.pid)], capture_output=True, text=True).stdout.split()]
        if kids and (lab.run / "trained.txt").is_file() and all(LP.pid_alive(k) for k in kids):          # (a scorer that has just ended is no child to wait for)
            break
    assert kids and all(LP.pid_alive(k) for k in kids)
    p.send_signal(signal.SIGKILL)                                           # the hardest end: no handler runs
    p.wait()
    for _ in range(100):
        if not any(LP.pid_alive(k) for k in kids):
            break
        time.sleep(0.1)
    assert not any(LP.pid_alive(k) for k in kids)
