"""check_grad.py - is the trainer's gradient right, and in which layers does it mean anything?
    python check_grad.py --rows ROWS.jsonl --card 5 [--adapter DIR/adapter] [--n 6] [--noise-rows 64] [--json OUT]
1. The adapter gradient of one loss (random weights on the reply tokens' log-probs) on the same rows, three ways: `hf` = transformers' own
   forward, a row at a time; `alone` = tree_lm, a row at a time; `tree` = tree_lm, all rows in one prefix tree.  `hf again` is the yardstick
   (the same run twice: the attention's backward kernel is not deterministic).
2. Reproducibility per layer: the policy gradient of --noise-rows rows, computed twice with the input embeddings disturbed by one step of
   bf16 (relative 2^-9, another draw each time).  A layer whose two gradients do not point the same way is training on rounding noise."""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rows", required=True)
ap.add_argument("--card", required=True)
ap.add_argument("--adapter")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--noise-rows", type=int, default=0)
ap.add_argument("--mem-gb", type=float, default=60)
ap.add_argument("--json")
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = a.card
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import rows as R  # noqa: E402
import train_ppo as TP  # noqa: E402
import tree_lm as M  # noqa: E402


def main():
    torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    every = [R.encode(json.loads(x)) for x in open(a.rows) if x.strip()]
    lm = M.TreeLM.load("cuda:0", a.adapter)
    if not a.adapter:                                       # with B = 0 the gradient of A is 0: give B a small value
        for m in lm.lora.values():
            torch.nn.init.normal_(m.lora_B, std=1e-4)
    layer_of = [int(n.split(".layers.")[1].split(".")[0]) for n in lm.trained for _ in (0, 1)]
    res = {}

    def open_pictures(S):
        for s in S:
            s["images"] = [(k, st, n, R.load_picture(f)) for k, st, n, f in s["images"]]
        return S

    def grads(run):
        for p in lm.params:
            p.grad = None
        run()
        return torch.cat([p.grad.flatten() for p in lm.params]).double()

    def lp(hr, tgt):
        return torch.log_softmax(lm.logits(hr), -1).gather(-1, tgt[:, None])[:, 0]

    def by_layer(x, y):
        out, at = {}, 0
        for L, p in zip(layer_of, lm.params):
            u, v = x[at:at + p.numel()], y[at:at + p.numel()]
            o = out.setdefault(L, [0.0, 0.0, 0.0])
            o[0] += float(u @ v)
            o[1] += float(u @ u)
            o[2] += float(v @ v)
            at += p.numel()
        return [round(o[0] / (o[1] * o[2] + 1e-60) ** 0.5, 3) for _, o in sorted(out.items())], [round(o[1] ** 0.5, 4) for _, o in sorted(out.items())]

    if a.n:
        S = open_pictures(sorted(every, key=lambda s: M.sort_key(s["cid"]))[:a.n])
        rng = np.random.default_rng(0)
        w = [torch.from_numpy(rng.normal(size=len(s["reply_ids"])).astype(np.float32) + 0.3).cuda() for s in S]

        def hf():
            lm.core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            lm.core.train()
            for s, ww in zip(S, w):
                ids = torch.from_numpy(s["ids"].astype(np.int64))[None].cuda()
                e = lm.core.embed_tokens(ids)
                e = e.masked_scatter((ids == R.IMAGE_PAD)[..., None], lm.pictures([x[3] for x in s["images"]]))
                h = lm.core(inputs_embeds=e, position_ids=torch.from_numpy(s["pos"].astype(np.int64))[:, None].cuda(), use_cache=False).last_hidden_state[0, s["n_prompt"] - 1:]
                (lp(h, torch.from_numpy(s["reply_ids"].astype(np.int64)).cuda()) * ww).sum().backward()
            lm.core.eval()

        def tree(groups):
            for g in groups:
                G = M.Group([S[i] for i in g]).to("cuda:0")
                (lp(lm.hidden(G), G.t["tgt"]) * torch.cat([w[i] for i in g])).sum().backward()
        g0 = grads(hf)
        G = M.Group(S)
        res["same_rows"] = {"rows": len(S), "tokens_flat": G.n_flat, "tokens_tree": G.T, "nodes": G.n_nodes, "levels": len(G.levels), "grad_norm": round(float(g0.norm()), 3)}
        for name, run in (("hf again", hf), ("alone", lambda: tree([[i] for i in range(len(S))])), ("tree", lambda: tree([list(range(len(S)))]))):
            g = grads(run)
            res["same_rows"][name] = {"rel_err": round(float((g - g0).norm() / g0.norm()), 5), "cos": round(float(g @ g0 / g.norm() / g0.norm()), 6), "worst_layer_cos": min(by_layer(g, g0)[0])}
            print(name, res["same_rows"][name], flush=True)
        print({k: v for k, v in res["same_rows"].items() if not isinstance(v, dict)}, flush=True)
    if a.noise_rows:
        S = open_pictures(every[:a.noise_rows])
        embed0, norm = lm.embed, sum(len(s["reply_ids"]) for s in S)
        groups = TP.make_groups(S, 30.0, 40000)

        def noisy(seed):
            def embed(G, feats=None):
                h = embed0(G, feats)
                torch.manual_seed(seed * 1000 + G.T)
                return (h.float() * (1 + torch.randn(h.shape, device=h.device) * 2 ** -9)).to(h.dtype)
            lm.embed = embed

            def run():
                for g in groups:
                    G = M.Group([S[i] for i in g]).to("cuda:0")
                    adv = torch.cat([torch.full((len(S[i]["reply_ids"]),), float(S[i]["adv"])) for i in g]).cuda()
                    (-(lp(lm.hidden(G), G.t["tgt"]) * adv).sum() / norm).backward()
            return grads(run)
        x, y = noisy(1), noisy(2)
        lm.embed = embed0
        cos, nrm = by_layer(x, y)
        res["reproducible"] = {"rows": len(S), "cos_by_layer": cos, "norm_by_layer": nrm, "cos_all": round(float(x @ y / x.norm() / y.norm()), 4),
                               "cos_from_layer_8": None, "grad_norm": round(float(x.norm()), 4)}
        # parameters are in name order, not layer order: mask by layer
        keep = torch.cat([torch.full((p.numel(),), L >= 8, device=x.device) for L, p in zip(layer_of, lm.params)])
        u, v = x[keep], y[keep]
        res["reproducible"]["cos_from_layer_8"] = round(float(u @ v / u.norm() / v.norm()), 4)
        res["reproducible"]["share_of_norm2_below_8"] = round(1 - float(u @ u) / float(x @ x), 4)
        print(json.dumps(res["reproducible"]), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


main()
