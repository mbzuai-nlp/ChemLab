"""train_ppo.py - one policy-gradient update of the LoRA adapter on one round's rows, over any number of cards.

    python train_ppo.py --samples ROUND/samples.jsonl --out RUN/it_0008 [--init RUN/it_0007] --cards 4,5,6 [--lr 2e-5] ...

A sample = one model call (prompt with pictures + reply, CONTRACT section 6); walks are not trained, a row of class `base` is left out.  Loss per reply token (veRL's clipped surrogate, see
clipped_loss) with the ratio to the log-prob stored when the token was sampled, so rows of an older policy are weighted correctly:
    L = [ sum_tokens  max(-A r, -A clip(r, 1-e, 1+e))  +  c_ref KL(pi || base)  -  c_ent H ] / (reply tokens per step)
`--agg token-mean` (default) weighs every token the same = the policy gradient of the sampled replies; `seq-mean` weighs every reply the
same (1 / its length), which favours pushing short replies and was what let replies grow in the 12-21 pilot.
`--epochs 2` goes over the rows a second time.  The update stops before a step whose rows show a KL to the sampling policy above
1.5 x --target-kl (tokens it has not trained on yet in the first epoch, so an honest estimate).  `kl_first_same` = the first step's KL on
rows of the very policy the update starts from: it must be bf16 noise (0.001 - 0.003), else trainer and server do not run the same model.

Speed: calls that share a prompt prefix are computed as one tree (tree_lm.py, exact), the bigger the trees the more is
shared, so memory (--mem-gb: 40 is little, 60 comfortable) buys speed; pictures are encoded once per group.  Data parallel: every step's groups are spread over the cards by token
count, the adapter gradients are summed (one all-reduce of 80 M numbers) before the same Adam step on every card.

Writes OUT (made at the end, by rename): adapter/ (PEFT), adapter_srv/ (for the server), optimizer.pt, train_log.json; steps.jsonl grows in
OUT.work/ while it runs.  All its processes die with it.  --eval-only: no update, only the numbers."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pickle
import queue
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_model  # noqa: E402

CLASSES = ("door", "valve", "press", "pick", "place", "pour", "uncap", "recap", "pipette")
NOT_TRAINED = ("base",)              # walks are placed by the driver, never a model call (CONTRACT section 2a); a stray row is left out


LOST = 0.1                           # --lost-weight: a try has lost ground when its progress phi fell this far under its best


def part(x) -> float:
    """A number from 0 to 1: 25 for a quarter is refused, not taken as twenty-five times."""
    x = float(x)
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"{x} is not between 0 and 1")
    return x


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True, help="the round's samples.jsonl; \"NEW,OLDER[,..]\": rows of earlier rounds are trained on once more beside them (loop.py --rows-rounds). They hold the log-probs "
                                                      "of the policy that sampled them, so the ratio stays right; they count in no figure that speaks of unseen rows (kl_new, kl_tail, `learned`)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="folder of the last update (adapter/ + optimizer.pt); none = a fresh adapter")
    ap.add_argument("--cards", required=True, help="e.g. 5 or 4,5,6,7")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=10, help="first optimizer steps of a run with a rising learning rate")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--pg", choices=("clip", "weight"), default="clip", help="clip: PPO's clipped surrogate; weight: the plain policy gradient with the importance ratio as a weight, cut at --weight-cap (weighted_loss "
                                                                             "says why: rows here are one or two updates old when they are first used)")
    ap.add_argument("--weight-cap", type=float, default=3.0, help="--pg weight: no token counts more than so many times")
    ap.add_argument("--agg", choices=("token-mean", "seq-mean"), default="token-mean")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--target-kl", type=float, default=0.05, help="per token, to the policy that sampled the rows; 0 = no stop")
    ap.add_argument("--ref-kl", type=float, default=0.01, help="weight of KL(policy || base model)")
    ap.add_argument("--ref-frac", type=float, default=0.25, help="share of the groups on which it is computed (weighted up)")
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--rows-per-step", type=int, default=64)
    ap.add_argument("--group-tokens", type=int, default=0, help="at most so many different tokens per tree (0 = what --mem-gb has room for)")
    ap.add_argument("--max-rows", type=int, default=0, help="a random draw of at most this many rows (0 = all)")
    ap.add_argument("--keep-share", type=float, default=1.0, help="train on this share of the rows only, the ones with the largest |advantage|: the gradient is a sum of advantage x score, "
                                                                 "so the others cost as much and move nothing (run1: half of the rows held 97 %% of the squared advantage)")
    ap.add_argument("--words-weight", type=float, default=1.0, help="weight of the reply tokens before the code block in the policy gradient (1 = as every token; 0 = only the code teaches). The code decides what "
                                                                    "the robot does; what the sentences before it add is mostly the chance of their wording")
    ap.add_argument("--lost-weight", type=part, default=1.0, help="weight of every token of the answers a try gives after it has lost ground (lost_ground) in the policy gradient, good and bad credits alike "
                                                                  "(1 = as every token). 12-23: they hold a third of the push and carry nothing over to rows not trained on (LOOP_LOST_WEIGHT.md)")
    ap.add_argument("--max-tokens", type=int, default=32000, help="longer prompts are left out of the update (0 = none is); what that took stands in train_log.json: too_long")
    ap.add_argument("--mem-gb", type=float, default=MEM_GB, help="memory this process may take on each card (default: by model, rl_model.py: 9B 60)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--first-layer", type=int, default=rl_model.first_layer(), help="layers below this one are not trained: their gradient is rounding noise (check_grad.py); default: the lowest quarter, 9B 8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prompt-grad", type=int, default=0, help="1: the gradient also goes through the adapter's work on the prompt (tree_lm.py; 3-5 times the work, unseen replies "
                    "move the same way: correlation 0.97 on the 9B, 0.87 on the 27B)")
    ap.add_argument("--fade", type=float, default=0.0, help="after the update the adapter is scaled by 1 - fade: what noise adds in many updates cannot pile up, what the calls keep asking for stays")
    ap.add_argument("--no-share", action="store_true", help="every row alone (checks)")
    ap.add_argument("--plain-layers", type=int, default=0, help="top layers kept in memory instead of recomputed (1 %% faster each, 0.13 MB per token each)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dump-grad", action="store_true", help="checks: write the first step's summed gradient to OUT/grad.pt")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--_rank", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--_port", type=int, default=0, help=argparse.SUPPRESS)
    return ap


# ------------------------------------------------------------------------------------------------ loss
def clipped_loss(old, new, adv, clip):
    """per token.  From veRL, verl/trainer/ppo/core_algos.py compute_policy_loss_vanilla (Apache-2.0), without its dual clip."""
    import torch
    log_ratio = torch.clamp(new - old, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    l1, l2 = -adv * ratio, -adv * torch.clamp(ratio, 1 - clip, 1 + clip)
    return torch.maximum(l1, l2), ratio, log_ratio, (l2 > l1)


def weighted_loss(old, new, adv, cap):
    """per token, --pg weight: the gradient is -A min(r, cap) grad log pi (V-trace's cut of the weight), the value -A r.
    Why not the clip: it takes the tokens out that the updates since the sampling have already moved by more than e the way their row asks (A > 0: r > 1 + e; A < 0: r < 1 - e).
    When A has nothing to do with the token - most of a row's advantage is luck - what is left does not add up to nothing: it pushes those very tokens back.
    Inside the epochs of one update that is the brake the clip is made for; with rows sampled one or two updates ago it undoes a part of the update before."""
    import torch
    log_ratio = torch.clamp(new - old, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    w = ratio.detach().clamp(max=cap)
    value = -adv * ratio.detach()
    return value - adv * w * (new - new.detach()), ratio, log_ratio, ratio > cap


def lost_ground(metas, drop=LOST) -> list:
    """For every row: had its try, BEFORE this answer, once fallen `drop` or more under the best progress it had reached (phi, the reward's reading: something slipped, fell, was let go)?
    Read from the rows of the same try, whatever the answer itself did or earned.  A row without phi: no."""
    tries, out = {}, [False] * len(metas)
    for i, m in enumerate(metas):
        if m.get("turn") and m.get("phi_before") is not None and m.get("phi_after") is not None:
            tries.setdefault((m.get("round"), m.get("driver"), m.get("ep"), m.get("k"), m.get("key")), []).append((int(m["turn"]), i))
    for rows in tries.values():
        best, lost = float("-inf"), False
        for _turn, i in sorted(rows):
            out[i] = lost
            best = max(best, float(metas[i]["phi_before"]), float(metas[i]["phi_after"]))
            lost = lost or float(metas[i]["phi_after"]) <= best - drop
    return out


def too_long(rows, limit) -> dict:
    """What --max-tokens took from an update (209 rows of run6's 45 updates, and nothing said so).  rows: (meta, tokens of the prompt, left out for it?) of every row that
    nothing else keeps out.  A prompt grows with every turn, so it is always the END of a long try that is missing.  all_late: of this step no row at all is left from the first turn on that
    was left out, in no try: the policy learns nothing about how the step ends."""
    steps = {}
    for m, n, out in rows:
        task, k = str(m.get("step_task") or m.get("task") or "?").partition("/")[0], m.get("k")
        steps.setdefault(f"{task} {'?' if k is None else k} {m.get('verb_class') or '?'}", []).append((int(m.get("turn") or 0), int(n), out))
    by = {}
    for name, v in steps.items():
        gone = [(t, n) for t, n, out in v if out]
        if gone:
            first = min(t for t, _ in gone)
            by[name] = {"rows": len(gone), "of": len(v), "turns": [first, max(t for t, _ in gone)], "longest": max(n for _, n in gone), "all_late": not any(t >= first and not out for t, _, out in v)}
    return {"limit": limit, "rows": sum(s["rows"] for s in by.values()), "of": len(rows), "longest": max((n for _, n, _ in rows), default=0),
            "steps": dict(sorted(by.items(), key=lambda x: (-x[1]["rows"], x[0])))}


def pg_weights(rows, words=1.0, lost=1.0) -> np.ndarray:
    """What every reply token of these rows counts in the policy gradient: `words` for those before the code block (row["code_at"]), times `lost` in the answers after lost ground (row["lost"]).
    The KL to the base model is not weighed by it: it goes on holding those answers."""
    import numpy as np
    return np.concatenate([np.where(np.arange(len(s["reply_ids"])) < s.get("code_at", 0), words, 1.0) * (lost if s.get("lost") else 1.0) for s in rows]).astype(np.float32)


def push(old, new, adv, pg, clip, cap):
    """What the loss asks of every token: + = more likely, - = less (minus the derivative of the loss by the token's log-prob)."""
    r = (new - old).clamp(-20, 20).exp()
    if pg == "clip":
        return adv * r * ~(((adv > 0) & (r > 1 + clip)) | ((adv < 0) & (r < 1 - clip)))
    return adv * r.clamp(max=cap)


def pull_back(pull) -> dict:
    """Does the update undo the ones before?  {loss: {"true" | "shuffled" advantages: [correlation, z]}}.  Sum over the tokens of (what the loss asks) x (how far the token has gone
    since it was sampled) is, to first order, the gradient step times what the updates since the sampling have changed.  With advantages dealt out anew among the rows nothing can be
    learned: below 0 there = the loss pulls the policy back whatever the reward says (12-23, run2's clip: gradient against the last update -0.145 with true and -0.144 with shuffled
    advantages, without the clip +0.008 and -0.006).  "clip" stands there also when it is not used: what it would have done.  z: rows as the unit."""
    out = {}
    for (how, q), v in pull.items():
        s, s2, p2, w2 = (float(x) for x in v)
        out.setdefault(how, {})[q] = [round(s / max(1e-30, p2 * w2) ** 0.5, 4), round(s / max(1e-30, s2) ** 0.5, 2)]
    return out


# ------------------------------------------------------------------------------------------------ rows -> groups -> steps (CPU, once)
# What a tree takes on the card, in GB: per different token, per token of the paths, fixed (rl_model.py: trainer_sizes)
GB_TREE, GB_PATH, GB_FIXED, MEM_GB = rl_model.trainer_sizes()


def make_groups(samples, room_gb, max_tokens=0, share=True, max_rows=64):
    """indices of rows, neighbours in the order of their prompts, cut so that every tree fits into room_gb."""
    import tree_lm as M
    order = sorted(range(len(samples)), key=lambda i: M.sort_key(samples[i]["cid"]))
    if not share:
        return [[i] for i in order]
    groups, cur, T, P = [], [], 0, 0
    for i in order:
        c = samples[i]["cid"]
        both = M.lcp(samples[cur[-1]]["cid"], c) if cur else 0
        t, p = T + len(c) - both, P + len(c) + both                     # one more leaf, and at most one more shared piece with its path
        if cur and (GB_TREE * t + GB_PATH * p > room_gb or (max_tokens and t > max_tokens) or len(cur) >= max_rows):
            groups.append(cur)
            cur, t, p = [], len(c), len(c)
        cur.append(i)
        T, P = t, p
    if cur:
        groups.append(cur)
    return groups


def run_safe(idx, G, run, lay_out, flat, backup, say=print):
    """run(G) adds the gradient of G's rows (idx) to `flat` and returns its figures.  When the card is short of memory the rows go in two
    smaller trees: gradient and figures are sums, so the result is the same (up to the rounding of another layout)."""
    import torch
    if backup is not None:
        backup.copy_(flat)
    try:
        return run(G)
    except torch.OutOfMemoryError as exc:
        what = str(exc)[:140]
    # outside of `except`: only here the failed pass has given its memory back
    if backup is not None:
        flat.copy_(backup)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    say(f"short of memory: {len(idx)} rows, {G.T} tokens: {what}")
    if len(idx) < 2:
        raise MemoryError(f"one row of {G.T} tokens does not fit")
    G, h = None, len(idx) // 2
    first = run_safe(idx[:h], lay_out(idx[:h]), run, lay_out, flat, backup, say)
    return first + run_safe(idx[h:], lay_out(idx[h:]), run, lay_out, flat, backup, say)


def ref_groups(n, epochs, frac, rng) -> tuple:
    """(for every group of every epoch: is the KL to the base model computed on it?, the weight that makes up for the others).  At least one group
    an epoch: a share of 0.1 drawn group by group left 16 groups without any, and the guard without its figure."""
    if frac <= 0:
        return [False] * (n * epochs), 0.0
    m = min(n, max(1, round(frac * n)))
    return [i in take for take in (set(rng.sample(range(n), m)) for _ in range(epochs)) for i in range(n)], n / m


def make_steps(costs, rows, rows_per_step, world, seed, tries=300):
    """[[[group, ...] per rank] per step]: random groups per step, spread over the ranks so that their token counts are even; of several
    random orders the one in which the cards wait least for each other."""
    n = len(costs)
    per = max(1, round(rows_per_step / max(1e-9, sum(rows) / n) / world)) * world
    rng, best = random.Random(seed), None
    for _ in range(tries if world > 1 and n > world else 1):
        order = list(range(n))
        rng.shuffle(order)
        chunks = [order[i:i + per] for i in range(0, n, per)]
        if len(chunks) > 1 and len(chunks[-1]) * 2 <= per:
            last = chunks.pop()
            chunks[-1] += last
        steps, wall = [], 0.0
        for ch in chunks:
            bins, load = [[] for _ in range(world)], [0] * world
            for g in sorted(ch, key=lambda g: -costs[g]):
                j = load.index(min(load))
                bins[j].append(g)
                load[j] += costs[g]
            steps.append(bins)
            wall += max(load)
        if best is None or wall < best[0]:
            best = (wall, steps)
    return best[1]


def make_probe(samples, n=4, ctx=1200, reply=160):
    """A few plain token sequences (no pictures) of this round, for the check that the server computes what the trainer computes (serving.py)."""
    import numpy as np

    from rows import IMAGE_PAD
    out = []
    for s in sorted(samples, key=lambda s: -len(s["reply_ids"]))[::max(1, len(samples) // n)][:n]:
        head = s["ids"][:s["n_prompt"]]
        head = head[head != IMAGE_PAD][-ctx:]
        tail = np.asarray(s["reply_ids"][:reply])
        out.append({"ids": [int(x) for x in head] + [int(x) for x in tail], "start": len(head)})
    return out


def helper():
    """A process of prepare()'s pool.  it is a fork of the launcher and has its SIGTERM handler; the pool ends its processes with SIGTERM, and one that ran sys.exit() in there while it waited
    for the pool's lock slept for good, the launcher in join() with it (an update of run3's settings; HANGS).  In the loop that is --train-max-s (90 min) lost.  So: the signal ends it at once."""
    os.nice(5)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def prepare(a, world, work):
    import multiprocessing as mp

    import rows as R
    import tree_lm as M
    t0 = time.time()
    lines, left, n_all = [], {}, 0
    for age, f in enumerate(x for x in a.samples.split(",") if x):          # the new round first; each round is drawn from and cut by its own measure
        got = [x for x in open(f, encoding="utf-8") if x.strip()]
        n_all += len(got)
        if a.max_rows and len(got) > a.max_rows:
            left["not drawn"] = left.get("not drawn", 0) + len(got) - a.max_rows
            got = random.Random(a.seed).sample(got, a.max_rows)
        lines += [(age, x) for x in got]
    ages = [age for age, _ in lines]
    old = signal.signal(signal.SIGTERM, signal.SIG_DFL)                     # the helpers are born with it: one that is ended before its first line ends too
    try:
        pool = mp.get_context("fork").Pool(min(a.workers, max(1, len(lines))), initializer=helper)
    finally:
        signal.signal(signal.SIGTERM, old)
    with pool:
        enc = pool.map(R.encode_line, [x for _, x in lines], chunksize=8)
    out, errors, lengths = [], [], []
    if a.lost_weight != 1.0:                                                # before any row is left out: the ground may have been lost in one that is
        for s, lost in zip(enc, lost_ground([s.get("meta") or {} for s in enc])):
            s["lost"] = lost
    for age, s in zip(ages, enc):
        s["age"], why = age, None
        if "error" in s:
            why = "broken row"
            errors.append(s["error"])
        elif s["cls"] in NOT_TRAINED:
            why = f"class {s['cls']} is not trained"
        elif abs(s["adv"]) < 1e-6 and not a.eval_only:
            why = "advantage 0"
        elif s["old_lp"] is None:
            why = "no log-probs of the sampling policy"
        elif len(s["reply_ids"]) == 0:
            why = "empty reply"
        elif a.max_tokens and s["n_prompt"] > a.max_tokens:
            why = "prompt too long"
        elif s["meta"].get("model") and not rl_model.same(s["meta"]["model"]):
            why = f"sampled by {s['meta']['model']}, not {rl_model.NAME}"
        elif s["meta"].get("tokens_in") and int(s["meta"]["tokens_in"]) != s["n_prompt"]:
            why = "prompt tokens differ from the server's"
        if why:
            left[why] = left.get(why, 0) + 1
        else:
            out.append(s)
        if why in (None, "prompt too long"):
            lengths.append((s.get("meta") or {}, s["n_prompt"], bool(why)))
    if not out:
        raise SystemExit(f"no usable row: {left} {errors[:2]}")
    if a.keep_share < 1.0 and not a.eval_only:
        best = []
        for age in sorted({s["age"] for s in out}):
            mine = [i for i in range(len(out)) if out[i]["age"] == age]
            best += sorted(mine, key=lambda i: -abs(out[i]["adv"]))[:max(1, round(a.keep_share * len(mine)))]
        best, n = sorted(best), len(best)
        total = sum(s["adv"] ** 2 for s in out)
        left["small advantage"] = len(out) - n
        out = [out[i] for i in best]
        left["share of the squared advantage kept"] = round(sum(s["adv"] ** 2 for s in out) / max(1e-12, total), 4)
    groups = make_groups(out, max(4.0, 0.97 * a.mem_gb - GB_FIXED), a.group_tokens, share=not a.no_share)
    costs = [M.Tree([out[i]["cid"] for i in g]).n_tokens for g in groups]
    rows = [len(g) for g in groups]
    epochs = [make_steps(costs, rows, a.rows_per_step, world, a.seed * 1000 + e) for e in range(a.epochs)]
    n_tok = sum(len(s["reply_ids"]) for s in out)
    if a.words_weight != 1.0:
        for s in out:
            s["code_at"] = R.code_start(s["reply_ids"])
    adv = {}
    for s in out:
        adv.setdefault(s["cls"], []).append(s["adv"])
    plan = {"samples": out, "groups": groups, "costs": costs, "epochs": epochs,
            "norm": (n_tok if a.agg == "token-mean" else len(out)) / len(epochs[0]), "probe": make_probe(out),
            "info": {"rows_read": n_all, "rows_used": len(out), "left_out": left, "too_long": too_long(lengths, a.max_tokens), "row_errors": errors[:3], "groups": len(groups), "steps_per_epoch": len(epochs[0]),
                     "rows_per_group": round(len(out) / len(groups), 1), "tokens_flat": sum(len(s["ids"]) for s in out), "tokens_tree": sum(costs), "reply_tokens": n_tok,
                     "reply_len_mean": round(n_tok / len(out), 1), "cut_share": round(sum(s["cut"] for s in out) / len(out), 4),
                     "adv_by_class": {k: {"n": len(v), "mean": round(sum(v) / len(v), 4), "pos": sum(x > 0 for x in v)} for k, v in sorted(adv.items())},
                     **({"rows_older": sum(s["age"] > 0 for s in out)} if any(ages) else {}),
                     **({"rows_after_lost_ground": sum(s["lost"] for s in out)} if a.lost_weight != 1.0 else {}),
                     "policies": {p: sum(1 for s in out if str(s["meta"].get("policy")) == p) for p in sorted({str(s["meta"].get("policy")) for s in out})},
                     "prepare_s": round(time.time() - t0, 1)}}
    tmp = os.path.join(work, "plan.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(plan, f, protocol=5)
    os.rename(tmp, os.path.join(work, "plan.pkl"))
    return plan["info"]


# ------------------------------------------------------------------------------------------------ one card
def worker(a, world):
    import datetime

    import numpy as np
    import torch
    import torch.distributed as dist

    import rows as R
    import tree_lm as M
    rank, work = a._rank, a.out + ".work"
    t_start = time.time()
    torch.set_num_threads(4)
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    total = torch.cuda.get_device_properties(dev).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / total), dev)
    if world > 1:
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{a._port}", rank=rank, world_size=world, timeout=datetime.timedelta(minutes=15), device_id=dev)
    init = a.init and os.path.join(a.init, "adapter")
    lm = M.TreeLM.load(dev, init or None, r=a.rank, alpha=a.alpha, seed=a.seed, first=a.first_layer)
    t_load = time.time() - t_start
    n_par = sum(p.numel() for p in lm.params)
    N_STAT = 17 + 3 * (len(CLASSES) + 1)                     # 16 sums of run_group, cut replies, then rows and advantages per class
    flat = torch.zeros(n_par + N_STAT, dtype=torch.float32, device=dev)
    at = 0
    for p in lm.params:
        p.grad = flat[at:at + p.numel()].view_as(p)
        at += p.numel()
    opt = torch.optim.AdamW(lm.params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=True)
    done = 0
    if a.init and os.path.isfile(os.path.join(a.init, "optimizer.pt")):
        st = torch.load(os.path.join(a.init, "optimizer.pt"), map_location=dev, weights_only=True)
        opt.load_state_dict(st["optimizer"])
        done = int(st["step"])
    plan_f = os.path.join(work, "plan.pkl")
    while not os.path.isfile(plan_f):
        time.sleep(0.2)
    plan = pickle.load(open(plan_f, "rb"))
    t_ready = time.time() - t_start
    S, groups, norm = plan["samples"], plan["groups"], float(plan["norm"])
    me = os.path.basename(os.path.abspath(a.init)) if a.init else None
    for s in S:
        s["same"] = str(s["meta"].get("policy")) == me or (me is None and str(s["meta"].get("policy")) in ("base", "it_0000", "None"))

    # ---- the probe: log-probs of a few plain sequences under the weights as they are now
    def probe_lp():
        out = []
        for s in plan["probe"]:
            ids, L = np.array(s["ids"], np.int64), len(s["ids"]) - 1
            G = M.Group([{"ids": ids[:-1], "cid": ids[:-1], "pos": np.tile(np.arange(L), (3, 1)), "n_prompt": s["start"], "reply_ids": ids[s["start"]:]}]).to(dev)
            with torch.no_grad():
                lp = torch.log_softmax(lm.logits(lm.hidden(G)), -1).gather(-1, G.t["tgt"][:, None])[:, 0]
            out.append([round(float(x), 5) for x in lp])
        return out
    probe0 = probe_lp() if rank == 0 and not a.eval_only else None

    # ---- groups are laid out (pictures decoded, index tensors made) ahead of time by two threads
    todo = [(e, k, g) for e, steps in enumerate(plan["epochs"]) for k, bins in enumerate(steps) for g in bins[rank]]
    ready, slots, stop = {}, threading.Semaphore(4), threading.Event()
    cond, it = threading.Condition(), iter(range(len(todo)))
    pics = {}

    def lay_out(idx):
        rows = []
        for i in idx:
            s = dict(S[i])
            s["images"] = [(key, st0, n, R.load_picture(f)) for key, st0, n, f in s["images"]]
            rows.append(s)
        G = M.Group(rows, min_share=M.MIN_SHARE, prompt_grad=bool(a.prompt_grad))
        G.idx = list(idx)
        r = G.t["row"].numpy()
        w = np.ones(len(rows), np.float32) if a.agg == "token-mean" else np.array([1.0 / len(s["reply_ids"]) for s in rows], np.float32)
        G.t["w"] = torch.from_numpy(w[r])
        if a.words_weight != 1.0 or a.lost_weight != 1.0:
            G.t["wp"] = torch.from_numpy(pg_weights(rows, a.words_weight, a.lost_weight))
        G.t["new"] = torch.from_numpy(np.array([S[i]["age"] == 0 for i in idx], np.float32)[r])
        G.t["adv"] = torch.from_numpy(np.array([s["adv"] for s in rows], np.float32)[r])
        G.t["adv_row"] = torch.from_numpy(np.array([s["adv"] for s in rows], np.float32))
        G.t["old"] = torch.from_numpy(np.concatenate([s["old_lp"] for s in rows]))
        G.t["same"] = torch.from_numpy(np.array([S[i]["same"] for i in idx], np.float32)[r])
        G.t["temp"] = torch.from_numpy(np.array([s["temperature"] for s in rows], np.float32)[r])
        return G

    def feeder():
        while not stop.is_set():
            slots.acquire()
            with cond:
                n = next(it, None)
            if n is None or stop.is_set():
                return
            try:
                G = lay_out(groups[todo[n][2]])
            except Exception as exc:                          # noqa: BLE001  handed to the main thread
                G = exc
            with cond:
                ready[n] = G
                cond.notify_all()
    for _ in range(2):
        threading.Thread(target=feeder, daemon=True).start()

    def take(n):
        with cond:
            while n not in ready:
                cond.wait(1.0)
            G = ready.pop(n)
        slots.release()
        if isinstance(G, Exception):
            raise G
        return G

    # ---- one group: forward, loss, backward into `flat`
    phase = {"pictures": 0.0, "base_model": 0.0, "forward": 0.0, "loss": 0.0, "backward": 0.0}
    lots = np.random.default_rng(a.seed)
    pull = {(how, q): torch.zeros(4, device=dev, dtype=torch.float64) for how in ("clip", "weight") for q in ("true", "shuffled")}      # pull_back()
    seen = []                                                # (row, sum of log-prob now - log-prob when it was sampled), read BEFORE the row is trained on

    def lap(name, since):
        torch.cuda.synchronize()
        now = time.time()
        phase[name] += now - since
        return now

    def run_group(G, use_ref, n_plain):
        t, tm = G.t, time.time()
        feats = lm.pictures(G.pixels) if G.pixels else None
        tm = lap("pictures", tm)
        ref = None
        if use_ref:
            lm.adapter_on = False
            with torch.no_grad():
                ref = lm.hidden(G, feats=feats)
            lm.adapter_on = True
            tm = lap("base_model", tm)
        with torch.set_grad_enabled(not a.eval_only):
            hr = lm.hidden(G, n_plain, feats)
        tm = lap("forward", tm)
        d = hr.detach().requires_grad_(not a.eval_only)
        s = torch.zeros(16, device=dev, dtype=torch.float64)
        moved = torch.zeros(len(G.idx), device=dev, dtype=torch.float64)
        lot = torch.from_numpy(lots.permutation(len(G.idx))).to(dev)                  # whose advantage a row gets in the check of pull_back()
        by_row = {k: torch.zeros(len(G.idx), device=dev, dtype=torch.float64) for k in pull}
        for c in range(0, d.shape[0], 512):
            sl = slice(c, c + 512)
            with torch.set_grad_enabled(not a.eval_only):
                logp = torch.log_softmax(lm.logits(d[sl]) / t["temp"][sl, None], -1)
                new = logp.gather(-1, t["tgt"][sl, None])[:, 0]
                pg, ratio, lr_, cl = clipped_loss(t["old"][sl], new, t["adv"][sl], a.clip) if a.pg == "clip" else weighted_loss(t["old"][sl], new, t["adv"][sl], a.weight_cap)
                loss = (t["w"][sl] * pg).sum() if "wp" not in t else (t["w"][sl] * t["wp"][sl] * pg).sum()
                p = logp.exp()
                H = -(p * logp).sum(-1)
                if a.ent:
                    loss = loss - a.ent * (t["w"][sl] * H).sum()
                if use_ref:
                    with torch.no_grad():
                        rlp = torch.log_softmax(lm.logits(ref[sl]) / t["temp"][sl, None], -1)
                    kr = (p * (logp - rlp)).sum(-1)
                    loss = loss + a.ref_kl * ref_w * (t["w"][sl] * kr).sum()
                    s[7] += kr.detach().sum()
                    s[8] += kr.numel()
                if not a.eval_only:
                    (loss / norm).backward()
            with torch.no_grad():
                s[0] += new.numel()
                s[1] += ratio.detach().sum()
                s[2] += cl.sum()
                k3 = ratio.detach() - 1 - lr_.detach()
                s[3] += k3.sum()
                s[12] += (k3 * t["same"][sl]).sum()
                s[13] += t["same"][sl].sum()
                s[14] += (k3 * t["new"][sl]).sum()
                s[15] += t["new"][sl].sum()
                s[4] += -lr_.detach().sum()
                s[5] += H.detach().sum()
                s[6] += loss.detach()
                s[9] += (t["w"][sl] * -t["adv"][sl] * ratio.detach()).sum()
                s[10] += new.detach().sum()
                for how, q in pull:                              # the check: what the loss asks of a token, times the way it has already gone since it was sampled
                    z = push(t["old"][sl], new.detach(), t["adv"][sl] if q == "true" else t["adv_row"][lot][t["row"][sl]], how, a.clip, a.weight_cap)
                    pull[how, q][2:4] += torch.stack([(z * z).sum(), (lr_.detach() ** 2).sum()]).double()
                    by_row[how, q].index_add_(0, t["row"][sl], (z * lr_.detach()).double())
                moved.index_add_(0, t["row"][sl], lr_.detach().double())
        for k, x in by_row.items():
            pull[k][:2] += torch.stack([x.sum(), (x * x).sum()])
        tm = lap("loss", tm)
        if not a.eval_only:
            hr.backward(d.grad)
            lap("backward", tm)
        seen.extend(zip(G.idx, moved.tolist()))
        return s

    mem = {"peak": 0, "short": 0}

    def short(msg):
        mem["short"] += 1
        print(msg, flush=True)
    rng = random.Random(a.seed * 77 + 13)
    use_ref, ref_w = ref_groups(len(groups), a.epochs, a.ref_frac if a.ref_kl > 0 else 0.0, rng)
    log_f = open(os.path.join(work, "steps.jsonl"), "a") if rank == 0 else None
    row_f = open(os.path.join(work, f"moved{rank}.jsonl"), "w")
    hist, n, stopped, t_train, timing = [], 0, None, time.time(), {"wait": 0.0, "gpu": 0.0, "reduce": 0.0}
    torch.cuda.reset_peak_memory_stats()
    backup = torch.empty_like(flat) if not a.eval_only else None
    for e, steps in enumerate(plan["epochs"]):
        for k, bins in enumerate(steps):
            if a.max_steps and len(hist) >= a.max_steps:
                stopped = "max steps"
                break
            t0 = time.time()
            flat.zero_()
            stat = torch.zeros(16, device=dev, dtype=torch.float64)
            cls = torch.zeros(3 * (len(CLASSES) + 1), device=dev)
            cut = nrow = 0
            for g in bins[rank]:
                tw = time.time()
                G = take(n)
                timing["wait"] += time.time() - tw
                n += 1
                G.to(dev)
                ref = use_ref[e * len(groups) + g]
                stat += run_safe(groups[g], G, lambda G: run_group(G, ref, a.plain_layers), lambda idx: lay_out(idx).to(dev), flat, backup, short)
                mem["peak"] = max(mem["peak"], torch.cuda.max_memory_allocated())
                for i in groups[g]:
                    c = CLASSES.index(S[i]["cls"]) if S[i]["cls"] in CLASSES else len(CLASSES)
                    cls[3 * c] += 1
                    cls[3 * c + 1] += S[i]["adv"]
                    cut += int(S[i]["cut"])
                    nrow += 1
            for i, x in seen:
                m = S[i]["meta"]
                row_f.write(json.dumps({"i": i, "epoch": e, "step": k, "moved": round(x, 4), "adv": round(S[i]["adv"], 4), "cls": S[i]["cls"], "n": len(S[i]["reply_ids"]),
                                        "try": f"{m.get('driver')}|{m.get('ep')}|{m.get('k')}|{m.get('key')}", "turn": m.get("turn"), "same": S[i]["same"], "lp": round(float(np.sum(S[i]["old_lp"])), 3), **({"age": S[i]["age"]} if S[i]["age"] else {})}) + "\n")
            seen.clear()
            row_f.flush()
            stat[11] = nrow
            flat[n_par:n_par + 16] = stat.float()
            flat[n_par + 16] = cut
            flat[n_par + 17:] = cls
            torch.cuda.synchronize()
            t1 = time.time()
            if world > 1:
                dist.all_reduce(flat)
            v = flat[n_par:].double().cpu().numpy()
            tok = max(1.0, v[0])
            kl = v[3] / tok
            row = {"epoch": e, "step": k, "opt_step": done, "rows": int(v[11]), "tokens": int(v[0]), "reply_len": round(tok / max(1, v[11]), 1), "cut": int(v[16]),
                   "ratio": round(v[1] / tok, 4), "clip_share": round(v[2] / tok, 4), "kl": round(kl, 5), "kl_k1": round(v[4] / tok, 5), "kl_same": round(v[12] / v[13], 5) if v[13] else None, "tokens_same": int(v[13]), "kl_new": round(v[14] / v[15], 5) if v[15] else None, "tokens_new": int(v[15]), "kl_reply": round(v[3] / max(1, v[11]), 4),
                   "entropy": round(v[5] / tok, 4), "loss": round(v[6] / norm, 5), "ref_kl": round(v[7] / v[8], 5) if v[8] else None, "lp": round(v[10] / tok, 4)}
            if a.dump_grad and rank == 0:
                torch.save({"grad": flat[:n_par].cpu(), "stat": v.tolist()}, os.path.join(work, "grad.pt"))
            bad = not np.isfinite(v[:17]).all() or not bool(torch.isfinite(flat[:n_par]).all())
            if bad:
                stopped = "not finite"
            elif a.target_kl and kl > max(1.5 * a.target_kl, 1.2 * (hist[0]["kl"] if hist else kl)) and not a.eval_only:      # not for what the update before did (rows of overlapping rounds)
                stopped = "kl"
            if not stopped and not a.eval_only:
                gn = float(flat[:n_par].norm())
                if gn > a.max_grad_norm:
                    flat[:n_par].mul_(a.max_grad_norm / (gn + 1e-6))
                lr = a.lr * min(1.0, (done + 1) / max(1, a.warmup))
                for q in opt.param_groups:
                    q["lr"] = lr
                opt.step()
                done += 1
                row.update(grad_norm=round(gn, 4), lr=lr)
            torch.cuda.synchronize()
            t2 = time.time()
            timing["gpu"] += t1 - t0
            timing["reduce"] += t2 - t1
            row.update(s=round(t2 - t0, 2), wait_reduce_s=round(t2 - t1, 2), peak_gb=round(mem["peak"] / 2 ** 30, 1), stopped=stopped,
                       adv={c: [int(v[17 + 3 * i]), round(v[18 + 3 * i] / v[17 + 3 * i], 3)] for i, c in enumerate(CLASSES + ("other",)) if v[17 + 3 * i]})
            hist.append(row)
            if log_f:
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
            if stopped:
                break
        if stopped:
            break
    stop.set()
    slots.release()
    t_train = time.time() - t_train
    if rank == 0:
        good = [h for h in hist if "grad_norm" in h] or hist
        tot = sum(h["tokens"] for h in good)

        def mean(key):
            return round(sum(h[key] * h["tokens"] for h in good) / max(1, tot), 5)
        refs = [h["ref_kl"] for h in good if h["ref_kl"] is not None]
        late = [h for h in good[-max(1, len(good) // 3):] if h["tokens_new"]]                 # how far the policy stood from the one that sampled a row it had not seen, over the last third of the steps
        n_late = sum(h["tokens_new"] for h in late)
        ret = {**plan["info"], "model": rl_model.NAME, "cards": a.cards, "init": a.init, "lr": a.lr, "fade": a.fade, "first_layer": a.first_layer, "words_weight": a.words_weight, **({"lost_weight": a.lost_weight} if a.lost_weight != 1.0 else {}), "pg": a.pg, **({"weight_cap": a.weight_cap} if a.pg == "weight" else {}), "clip": a.clip, "agg": a.agg, "epochs": a.epochs, "steps_done": sum(1 for h in hist if "grad_norm" in h),
               "opt_steps_total": done, "stopped": stopped, "ratio": mean("ratio"), "clip_share": mean("clip_share"), "kl": mean("kl"), "kl_last": hist[-1]["kl"], "kl_tail": round(sum(h["kl_new"] * h["tokens_new"] for h in late) / n_late, 5) if late else None,
               "tail_own_share": round(sum(h["tokens_same"] for h in late) / n_late, 3) if late else None, "kl_first_same": hist[0]["kl_same"], "entropy_first": hist[0]["entropy"], "pull_back": pull_back(pull),
               "entropy": mean("entropy"), "entropy_last": good[-1]["entropy"], "ref_kl": round(sum(refs) / len(refs), 5) if refs else None,
               "grad_norm": round(sum(h.get("grad_norm", 0) for h in good) / len(good), 4), "loss": mean("loss"), "load_s": round(t_load, 1), "ready_s": round(t_ready, 1),
               "train_s": round(t_train, 1), "samples_per_s": round(sum(h["rows"] for h in hist) / t_train, 3), "wait_data_s": round(timing["wait"], 1),
               "reduce_s": round(timing["reduce"], 1), "phases_s": {c: round(x, 1) for c, x in phase.items()}, "peak_gb": round(mem["peak"] / 2 ** 30, 1), "short_of_memory": mem["short"],
               "trainable_params": n_par, "steps": hist}
        if not a.eval_only and stopped != "not finite":
            import server_adapter
            if a.fade:
                with torch.no_grad():
                    for x in lm.trained:
                        lm.lora[x].lora_B.mul_(1.0 - a.fade)
            with open(os.path.join(work, "probe.json"), "w") as f:
                json.dump({"from": me or "it_0000", "seqs": [dict(s, old=o, new=w) for s, o, w in zip(plan["probe"], probe0, probe_lp())]}, f)
            lm.save_adapter(os.path.join(work, "adapter"))
            server_adapter.export(os.path.join(work, "adapter"), os.path.join(work, "adapter_srv"))
            torch.save({"optimizer": opt.state_dict(), "step": done}, os.path.join(work, "optimizer.pt"))
        ret["wall_s"] = round(time.time() - t_start, 1)
        with open(os.path.join(work, "train_log.json"), "w") as f:
            json.dump(ret, f, indent=1)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def learned(moved, epoch=0) -> dict:
    """Did the policy move toward the replies that were better than expected, on rows it had NOT been trained on yet?  Every row of the first
    epoch is read before its own step: the change of its log-prob since it was sampled comes from the update before and from the other rows of
    this one.  `gain`: nats per reply along the sign of its advantage (> 0: good replies became likelier, bad ones less likely); `z`: the same
    against chance, tries of a verb as units (> 2 = not luck).  Per class, advantages centred (a policy that moves loses log-prob on all rows)."""
    import math
    rows, out = [r for r in moved if r["epoch"] == epoch and not r.get("age")], {}                 # (a row of an earlier round was trained on before)
    for c in ["all"] + sorted({r["cls"] for r in rows}):
        by, tries, num, den = {}, {}, 0.0, 0.0
        for r in rows:
            if c in ("all", r["cls"]):
                by.setdefault(r["cls"], []).append(r)
        for rs in by.values():
            m = sum(r["adv"] for r in rs) / len(rs)
            for r in rs:
                x = (r["adv"] - m) * r["moved"]
                num, den = num + x, den + abs(r["adv"] - m)
                tries[r["try"]] = tries.get(r["try"], 0.0) + x
        sq = math.sqrt(sum(x * x for x in tries.values()))
        n = sum(len(rs) for rs in by.values())
        out[c] = {"rows": n, "gain": round(num / den, 4) if den else None, "z": round(num / sq, 2) if sq else None, "moved": round(sum(r["moved"] for rs in by.values() for r in rs) / max(1, n), 3)}
        try:
            out[c].update(clean([r for rs in by.values() for r in rs]))
        except Exception as e:  # noqa: BLE001  (a report must never cost a finished update: an earlier check)
            print(f"learned: no clean gain for {c}: {type(e).__name__}: {e}", flush=True)
    return out


def clean(rows, least=60) -> dict:
    """`gain` freed of what an update does to a reply whatever its credit: every update costs long, unsure replies more of their log-prob, and those sampled by the policy before
    the newest carry the change of two updates; both have the lower credit, so `gain` is above 0 even when nothing was learned.  Change and credit are taken against a fit inside the update on class, turn,
    tokens, the reply's own log-prob and which policy sampled it; `z_clean`: tries as units.  Run3: .081 -> .024 +- .023 (13 updates), run4: .133 -> .043 +- .025 (7).  Rows of before 12-23 have no "lp": {}."""
    import math

    import numpy as np
    if len(rows) < least or not all(isinstance(r.get(q), (int, float)) and math.isfinite(r[q]) for r in rows for q in ("lp", "moved", "adv", "n")):
        return {}
    col = lambda f: np.array([float(f(r)) for r in rows])      # noqa: E731
    x, a, n, lp, new = np.clip(col(lambda r: r["moved"]), -20.0, 20.0), col(lambda r: r["adv"]), col(lambda r: r["n"]) / 100, col(lambda r: r["lp"]) / 10, col(lambda r: bool(r.get("same")))
    turn = col(lambda r: r.get("turn") or 1)
    F = np.column_stack([np.ones(len(rows)), *(col(lambda r, c=c: r["cls"] == c) for c in sorted({r["cls"] for r in rows})[1:]), turn == 1, turn > 4, n, lp, new, new * n, new * lp]).astype(float)
    left = lambda y: y - F @ np.linalg.lstsq(F, y, rcond=None)[0]      # noqa: E731
    x, a = left(x), left(a)
    t = np.unique([r["try"] for r in rows], return_inverse=True)[1]
    sq, size = math.sqrt(float((np.bincount(t, a * x) ** 2).sum())), float(np.abs(a).sum())
    return {"clean": round(float((a * x).sum()) / size, 4), "z_clean": round(float((a * x).sum()) / sq, 2)} if sq > 1e-9 and size > 1e-9 else {}


# ------------------------------------------------------------------------------------------------ the launcher
def die_with_parent(sig=signal.SIGKILL):
    """for preexec_fn: the kernel sends `sig` to this process when its parent ends, however it ends."""
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(sig), 0, 0, 0)          # PR_SET_PDEATHSIG
    if os.getppid() == 1:
        os._exit(1)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    a.out = os.path.abspath(a.out)
    cards = [c for c in str(a.cards).split(",") if c != ""]
    if a._rank >= 0:
        worker(a, len(cards))
        return 0
    work = a.out + ".work"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
               PYTORCH_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="4")
    if os.path.isdir("/usr/local/cuda-13.1"):              # a model of new shapes: TileLang compiles its kernel once, and the environment's own nvcc does not fit its headers
        env.setdefault("CUDA_HOME", "/usr/local/cuda-13.1")
    port, procs = free_port(), []

    def stop(*_):
        for p in procs:
            if p.poll() is None:
                p.kill()
    signal.signal(signal.SIGTERM, lambda *_: (stop(), sys.exit(143)))
    for r in range(len(cards)):
        out = open(os.path.join(work, f"rank{r}.out"), "w")
        procs.append(subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), *argv, "--out", a.out, "--_rank", str(r), "--_port", str(port)], env=env, stdout=out,
                                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, preexec_fn=die_with_parent))
    try:
        info = prepare(a, len(cards), work)
        print(json.dumps(info), flush=True)
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                break
            time.sleep(0.5)
    finally:
        rc = [p.poll() for p in procs]
        stop()
    if any(x != 0 for x in rc) or not os.path.isfile(os.path.join(work, "train_log.json")):
        bad = next((i for i, x in enumerate(rc) if x not in (0, None)), 0)
        tail = open(os.path.join(work, f"rank{bad}.out"), errors="replace").read()[-1500:]
        print(f"FAILED: exit codes {rc}\n{tail}", flush=True)
        return 1
    os.unlink(os.path.join(work, "plan.pkl"))
    log = json.load(open(os.path.join(work, "train_log.json")))
    moved = []
    for r in range(len(cards)):
        f = os.path.join(work, f"moved{r}.jsonl")
        moved += [json.loads(x) for x in open(f) if x.strip()]
        os.unlink(f)
    with open(os.path.join(work, "moved.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in moved)
    log["learned"] = learned(moved)
    with open(os.path.join(work, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    shutil.rmtree(a.out, ignore_errors=True)
    os.rename(work, a.out)
    print(json.dumps({k: v for k, v in log.items() if k != "steps"}), flush=True)
    return 0 if log["stopped"] != "not finite" else 1


if __name__ == "__main__":
    sys.exit(main())
