"""check_parity.py - do trainer and server agree?  The log-prob of every sampled reply token, trainer against server.

    python check_parity.py --rows ROWS.jsonl --card 5 [--adapter DIR/adapter] [--hf N] [--json OUT.json]

ROWS: rows of rua/rl_lab/policy.py (they hold the server's token ids and log-probs), all sampled by the policy given with --adapter (none =
the base model).  The trainer's numbers come from tree_lm.py twice: every row alone, and all rows of a group in one prefix tree.
--hf N: the first N rows also through transformers' own forward."""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--rows", required=True)
ap.add_argument("--card", required=True)
ap.add_argument("--adapter")
ap.add_argument("--hf", type=int, default=0)
ap.add_argument("--limit", type=int, default=32)
ap.add_argument("--json")
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = a.card
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import rows as R  # noqa: E402
import tree_lm as M  # noqa: E402


def main():
    samples = [R.encode(json.loads(x)) for x in open(a.rows) if x.strip()][:a.limit]
    for s in samples:
        s["images"] = [(k, st, n, R.load_picture(f)) for k, st, n, f in s["images"]]
    lm = M.TreeLM.load("cuda:0", a.adapter)

    @torch.no_grad()
    def lps(group):
        G = M.Group(group).to("cuda:0")
        lp = torch.log_softmax(lm.logits(lm.hidden(G)), -1).gather(-1, G.t["tgt"][:, None])[:, 0].cpu().numpy()
        return lp, G
    alone = np.concatenate([lps([s])[0] for s in samples])
    tree, G = lps(samples)
    srv = np.concatenate([s["old_lp"] for s in samples])

    def cmp(x, y):
        d = np.abs(x - y)
        conf = np.minimum(np.exp(x), np.exp(y)) > 0.5
        return {"tokens": len(d), "mean_abs": round(float(d.mean()), 5), "p99_abs": round(float(np.percentile(d, 99)), 4), "max_abs": round(float(d.max()), 4),
                "mean_diff": round(float((x - y).mean()), 5), "mean_abs_where_p_over_half": round(float(d[conf].mean()), 6),
                "ratio_outside_0.8_1.2": round(float(((np.exp(x - y) > 1.2) | (np.exp(x - y) < 0.8)).mean()), 5)}
    out = {"rows": len(samples), "tokens_flat": G.n_flat, "tokens_tree": G.T, "nodes": G.n_nodes, "alone_vs_server": cmp(alone, srv), "tree_vs_server": cmp(tree, srv),
           "tree_vs_alone": cmp(tree, alone)}
    if a.hf:
        hf = []
        for s in samples[:a.hf]:
            ids = torch.from_numpy(s["ids"].astype(np.int64))[None].cuda()
            f = lm.pictures([x[3] for x in s["images"]]) if s["images"] else None
            e = lm.core.embed_tokens(ids)
            if f is not None:
                e = e.masked_scatter((ids == R.IMAGE_PAD)[..., None], f)
            with torch.no_grad():
                h = lm.core(inputs_embeds=e, position_ids=torch.from_numpy(s["pos"].astype(np.int64))[:, None].cuda(), use_cache=False).last_hidden_state[0, s["n_prompt"] - 1:]
                hf.append(torch.log_softmax(lm.logits(h), -1).gather(-1, torch.from_numpy(s["reply_ids"].astype(np.int64)).cuda()[:, None])[:, 0].cpu().numpy())
        hf = np.concatenate(hf)
        out["hf_vs_alone"], out["hf_vs_server"] = cmp(hf, alone[:len(hf)]), cmp(hf, srv[:len(hf)])
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


main()
