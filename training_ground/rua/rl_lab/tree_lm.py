"""tree_lm.py - the language model of a Qwen3.5 (rl_model.py: 9B or 27B) over a PREFIX TREE of samples, with a LoRA adapter.

The calls of one round share most of their prompt (the manual; the verb's facts; the turns before).  A group of samples is laid
out as a tree of token segments; every shared segment is computed once, forwards AND backwards.  The result is exact, not an
approximation: a segment starts from the state its parent ended in, and gradients flow back through those states -
  * linear attention (Gated DeltaNet): the parent's final recurrent state is the segment's initial state (flash-linear-attention
    `chunk_gated_delta_rule(initial_state=, output_final_state=)`, which has the gradient for both), the causal convolution gets the
    last 3 inputs of the path as left context;
  * full attention: one flash-attention varlen call, query = the segment, keys / values = the whole path to its end (its causal mask
    is aligned to the bottom right corner, which is what a prefix needs);
  * everything else works token by token.
The layer formulas are those of transformers 5.18 `models/qwen3_5/modeling_qwen3_5.py` (Apache-2.0), whose modules (weights) are used.

Replies only (Group(.., prompt_grad=False), the default of train_ppo.py since run2): every row's reply part - from the last border of 64 tokens before its
first reply token - is a node of its own; the prompts run once without gradient, layer by layer, and the replies start from what each layer keeps of
them (keys and values, recurrent states, the convolution's last three inputs).  The gradient is the one above without the part that goes through the
adapter's work on the PROMPT.  Measured on run1's rows: it moves replies it has not seen the same way (correlation 0.97; the 27B 0.87), a fifth of the time
(26 rows: 13.2 + 22.9 s -> 6.5 + 0.9 s), peak 32 GB instead of 48.

    lm = TreeLM.load(card, adapter=None | DIR/adapter)      base in bf16, frozen; adapter weights fp32, applied in bf16
    G  = Group(samples, prompt_grad=False).to(device)       samples: dicts of rows.py
    hr = lm.hidden(G, n_plain)                              normed hidden states at every position that predicts a reply token
    lm.adapter_on = False                                   the reference model (the base) through the same code
Adapter files are PEFT's (adapter_config.json, adapter_model.safetensors), so merge_lora.py and server_adapter.py read them."""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import rl_model
from rl_model import MODEL

TARGETS = (r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
           r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")
ALIGN = 64                          # chunk length of the linear attention's kernel: segments begin on its borders, so a shared token is computed
                                    # with the same rounding as in a row alone (measured: gradient equal to 1 %, see check_grad.py)
MIN_SHARE = 64                      # a shared segment shorter than this is not worth a node of its own
CONV = 4                            # kernel of the causal convolution


# ------------------------------------------------------------------------------------------------ the tree (numpy, no torch model)
def lcp(a, b):
    n = min(len(a), len(b))
    d = np.nonzero(a[:n] != b[:n])[0]
    return int(d[0]) if len(d) else n


def sort_key(cid):
    """byte string whose order is the order of the id sequences (rows with a long common prefix become neighbours)."""
    return (cid + (1 << 62)).astype(">i8").tobytes()


class Tree:
    """nodes sorted by depth: seg[k] = (row, start, stop) = where the node's tokens are read from; parent[k]; and for every row the
    node its last token lies in."""

    def __init__(self, cids, min_share=MIN_SHARE, align=ALIGN, cuts=None):
        """cuts: per row the place (a multiple of align) where its reply part begins: from there on the row is a node of its own, no node crosses a
        cut, and these nodes come last (self.n_shared = how many come before them)."""
        order = sorted(range(len(cids)), key=lambda i: sort_key(cids[i]))
        nodes, leaf = [], {}

        def grow(rows, start, parent, depth):
            """rows: sorted, all equal on [0, start)."""
            i = 0
            if cuts is not None:
                for r in rows:
                    if start >= cuts[r]:
                        leaf[r] = len(nodes)
                        nodes.append((r, start, len(cids[r]), parent, 1 << 30))
                rows = [r for r in rows if start < cuts[r]]
            while i < len(rows):
                # the run of rows that share enough with rows[i] beyond `start`
                j, share = i + 1, len(cids[rows[i]]) if cuts is None else cuts[rows[i]]
                while j < len(rows):
                    s = min(share, lcp(cids[rows[i]], cids[rows[j]]), share if cuts is None else cuts[rows[j]]) // align * align
                    if s - start < min_share:
                        break
                    share, j = s, j + 1
                run = rows[i:j]
                if len(run) == 1 and share == start:            # nothing left: the row ends in the parent
                    leaf[run[0]] = parent
                    i = j
                    continue
                k = len(nodes)
                nodes.append((run[0], start, share, parent, depth))
                rest = [r for r in run if len(cids[r]) > share]
                for r in run:
                    if len(cids[r]) == share:
                        leaf[r] = k
                if rest:
                    grow(rest, share, k, depth + 1)
                i = j
        grow(order, 0, -1, 0)
        by_depth = sorted(range(len(nodes)), key=lambda k: nodes[k][4])
        new = {old: k for k, old in enumerate(by_depth)}
        self.seg = [nodes[o][:3] for o in by_depth]
        self.parent = [new.get(nodes[o][3], -1) for o in by_depth]
        self.depth = [nodes[o][4] for o in by_depth]
        self.leaf = [new[leaf[i]] for i in range(len(cids))]
        self.n_tokens = sum(b - a for _, a, b in self.seg)
        self.n_shared = sum(d < 1 << 30 for d in self.depth)


class Group:
    """Everything the model needs to run one tree, as index tensors."""

    def __init__(self, samples, min_share=MIN_SHARE, prompt_grad=True):
        """samples: dicts with ids, cid (int64), pos [3, L], n_prompt, reply_ids [R] and optionally images [(key, start, n, pixels)].
        prompt_grad=False: the prompts are computed without gradient and the replies on top of them (module doc)."""
        cuts = [(s["n_prompt"] - 1) // ALIGN * ALIGN for s in samples]
        prompt_grad = prompt_grad or min(cuts) == 0
        t = Tree([s["cid"] for s in samples], min_share, cuts=None if prompt_grad else cuts)
        self.split = None
        off = np.cumsum([0] + [b - a for _, a, b in t.seg])
        self.T, self.n_nodes, self.n_rows = int(off[-1]), len(t.seg), len(samples)
        path = []
        for k, (r, a, b) in enumerate(t.seg):
            own = np.arange(off[k], off[k + 1], dtype=np.int64)
            path.append(own if t.parent[k] < 0 else np.concatenate([path[t.parent[k]], own]))
        ids = np.concatenate([samples[r]["ids"][a:b] for r, a, b in t.seg])
        pos = np.concatenate([samples[r]["pos"][:, a:b] for r, a, b in t.seg], 1)
        if not prompt_grad:
            self._split(t, off, path)
        # conv: 3 tokens of left context before every segment; index T = a row of zeros (before the first token)
        ci, keep, at = [], [], 0
        for k in range(self.n_nodes):
            before = path[t.parent[k]][-(CONV - 1):] if t.parent[k] >= 0 else np.zeros(0, np.int64)
            ctx = np.concatenate([np.full(CONV - 1 - len(before), self.T, np.int64), before])
            n = off[k + 1] - off[k]
            ci += [ctx, np.arange(off[k], off[k + 1], dtype=np.int64)]
            keep.append(np.arange(at + CONV - 1, at + CONV - 1 + n, dtype=np.int64))
            at += CONV - 1 + n
        # levels of the recurrent state
        self.levels = []
        dep = np.array(t.depth) if prompt_grad else np.zeros(1, np.int64)                      # (split: see _split)
        first = {d: int(np.nonzero(dep == d)[0][0]) for d in range(dep.max() + 1)}
        for d in range(dep.max() + 1):
            ks = np.nonzero(dep == d)[0]
            a, b = int(off[ks[0]]), int(off[ks[-1] + 1])
            par = None if d == 0 else torch.from_numpy(np.array([t.parent[k] - first[d - 1] for k in ks], dtype=np.int64))
            self.levels.append({"a": a, "b": b, "cu": torch.from_numpy(off[ks[0]:ks[-1] + 2] - a).long(), "par": par, "more": bool(d < dep.max())})
        klen = np.array([len(p) for p in path])
        qlen = off[1:] - off[:-1]
        # rows: positions that predict the reply tokens (the last prompt token .. the last but one reply token)
        where, tgt, rowof = [], [], []
        for i, s in enumerate(samples):
            p = path[t.leaf[i]]
            assert len(p) == len(s["ids"]), (len(p), len(s["ids"]))
            where.append(p[s["n_prompt"] - 1:])
            tgt.append(np.asarray(s["reply_ids"], dtype=np.int64))
            assert len(where[-1]) == len(tgt[-1]), (len(where[-1]), len(tgt[-1]))
            rowof.append(np.full(len(tgt[-1]), i, dtype=np.int64))
        # pictures: each different one once
        pix, at_tok, at_feat, seen, nf = [], [], [], {}, 0
        for k, (r, a, b) in enumerate(t.seg):
            for key, st, n, px in samples[r].get("images") or ():
                x, y = max(st, a), min(st + n, b)
                if y <= x:
                    continue
                if key not in seen:
                    seen[key] = nf
                    pix.append(px)
                    nf += n
                at_tok.append(np.arange(off[k] + x - a, off[k] + y - a, dtype=np.int64))
                at_feat.append(np.arange(seen[key] + x - st, seen[key] + y - st, dtype=np.int64))
        T_ = torch.from_numpy
        self.pixels = pix
        self.t = {"ids": T_(ids.astype(np.int64)), "pos": T_(pos.astype(np.int64)), "conv": T_(np.concatenate(ci)), "keep": T_(np.concatenate(keep)),
                  "kv": T_(np.concatenate(path)), "cu_q": T_(off.astype(np.int32)), "cu_k": T_(np.concatenate([[0], np.cumsum(klen)]).astype(np.int32)),
                  "where": T_(np.concatenate(where)), "tgt": T_(np.concatenate(tgt)), "row": T_(np.concatenate(rowof))}
        if at_tok:
            self.t["img_tok"], self.t["img_feat"] = T_(np.concatenate(at_tok)), T_(np.concatenate(at_feat))
        self.max_q, self.max_k = int(qlen.max()), int(klen.max())
        self.n_reply = int(sum(len(x) for x in tgt))
        self.n_flat = int(sum(len(s["ids"]) for s in samples))        # tokens without sharing

    def _split(self, t, off, path):
        """Index tensors for the two parts of a tree with cuts: the prompts (nodes 0 .. n-1, tokens 0 .. T0-1) and the replies (the rest)."""
        n, N, T_ = t.n_shared, self.n_nodes, torch.from_numpy
        T0 = int(off[n])
        i64, i32 = (lambda x: T_(np.asarray(x, dtype=np.int64))), (lambda x: T_(np.asarray(x, dtype=np.int32)))

        def before(k):                                                     # the 3 tokens before node k; T0 = a row of zeros
            p = path[t.parent[k]][-(CONV - 1):] if t.parent[k] >= 0 else np.zeros(0, np.int64)
            return np.concatenate([np.full(CONV - 1 - len(p), T0, np.int64), p])

        def part(ks, kv, conv):
            ql, kl = np.array([off[k + 1] - off[k] for k in ks]), np.array([len(path[k]) for k in ks])
            keep = np.concatenate([np.arange(q, dtype=np.int64) for q in ql]) + np.repeat(np.cumsum(ql + CONV - 1) - ql, ql)
            return {"kv": T_(kv), "cu_q": i32(np.concatenate([[0], np.cumsum(ql)])), "cu_k": i32(np.concatenate([[0], np.cumsum(kl)])), "conv": T_(conv), "keep": T_(keep),
                    "max": (int(ql.max()), int(kl.max()))}
        own = [np.arange(off[k], off[k + 1], dtype=np.int64) for k in range(N)]
        leaves, m = list(range(n, N)), N - n
        a = part(range(n), np.concatenate(path[:n]), np.concatenate([x for k in range(n) for x in (before(k), own[k])]))
        at = 3 * m - T0                                                     # the replies' convolution reads [3 tokens before each of them | their own]
        b = part(leaves, np.concatenate([path[k] for k in leaves]), np.concatenate([x for j, k in enumerate(leaves) for x in (np.arange(3 * j, 3 * j + 3, dtype=np.int64), own[k] + at)]))
        dep, levels = t.depth[:n], []
        for d in range(max(dep) + 1):
            ks = [k for k in range(n) if dep[k] == d]
            levels.append({"a": int(off[ks[0]]), "b": int(off[ks[-1] + 1]), "cu": i64(off[ks[0]:ks[-1] + 2] - off[ks[0]]), "par": None if d == 0 else i64([t.parent[k] - dep.index(d - 1) for k in ks])})
        self.split = {"T0": T0, "a": a, "b": b, "levels": levels, "tail": i64(np.concatenate([before(k) for k in leaves])), "from": i64([max(0, t.parent[k]) for k in leaves]),
                      "none": i64([j for j, k in enumerate(leaves) if t.parent[k] < 0]), "cu": i64(off[n:] - T0)}

    def to(self, dev):
        def there(x):
            return x.to(dev, non_blocking=True) if torch.is_tensor(x) else {k: there(v) for k, v in x.items()} if isinstance(x, dict) else [there(v) for v in x] if isinstance(x, list) else x
        self.split = there(self.split)
        self.t = {k: v.to(dev, non_blocking=True) for k, v in self.t.items()}
        for lv in self.levels:
            lv["cu"] = lv["cu"].to(dev)
            if lv["par"] is not None:
                lv["par"] = lv["par"].to(dev)
        return self


# ------------------------------------------------------------------------------------------------ LoRA
def peft_config(r, alpha):
    return {"peft_type": "LORA", "task_type": None, "base_model_name_or_path": MODEL, "r": r, "lora_alpha": alpha, "lora_dropout": 0.0, "bias": "none",
            "target_modules": TARGETS, "use_rslora": False, "use_dora": False, "fan_in_fan_out": False, "inference_mode": True, "init_lora_weights": True}


class LoRALinear(nn.Module):
    """y = W x + scale * B (A x); W frozen bf16, A and B fp32 parameters used in the activations' dtype."""

    def __init__(self, base, r, alpha, switch):
        super().__init__()
        self.base, self.scale, self.switch = base, alpha / r, switch
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))           # as PEFT

    def forward(self, x):
        if not self.switch["on"]:
            return F.linear(x, self.base.weight)
        # the small part first: when a layer is recomputed for the backward pass, the recomputation ends at the last tensor that pass needs, so the last
        # product (down_proj's, the largest) is not computed again
        d = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return F.linear(x, self.base.weight).add(d, alpha=self.scale)


def _rope(x, cos, sin):                                                 # x [T, H, D]; cos / sin [T, 1, d]
    d = cos.shape[-1]
    r, p = x[..., :d], x[..., d:]
    a, b = r.chunk(2, -1)
    return torch.cat([r * cos + torch.cat([-b, a], -1) * sin, p], -1)


class TreeLM:
    def __init__(self, hf, r=32, alpha=64, seed=0, first=0):
        self.hf, self.r, self.alpha, self.first = hf, r, alpha, first
        self.switch = {"on": True}
        hf.requires_grad_(False)
        hf.eval()
        self.core = hf.model.language_model
        self.dev = hf.lm_head.weight.device
        self.lora = {}
        torch.manual_seed(seed)
        for name, m in list(hf.named_modules()):
            if isinstance(m, nn.Linear) and re.fullmatch(TARGETS, name):
                parent = hf.get_submodule(name.rsplit(".", 1)[0])
                w = LoRALinear(m, r, alpha, self.switch)
                setattr(parent, name.rsplit(".", 1)[1], w)
                self.lora[name] = w
        # layers below `first` keep their adapter as it is (zero in a fresh one): no gradient, no recomputation
        low = [n for n in self.lora if int(n.split(".layers.")[1].split(".")[0]) < first]
        for n in low:
            self.lora[n].requires_grad_(False)
        self.trained = sorted(set(self.lora) - set(low))
        self.params = [p for n in self.trained for p in (self.lora[n].lora_A, self.lora[n].lora_B)]
        from causal_conv1d import causal_conv1d_fn
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from flash_attn import flash_attn_varlen_func
        self._conv, self._delta, self._attn = causal_conv1d_fn, chunk_gated_delta_rule, flash_attn_varlen_func

    # ---- load / save
    @classmethod
    def load(cls, device="cuda:0", adapter=None, model=MODEL, r=32, alpha=64, seed=0, first=0):
        from transformers import AutoModelForImageTextToText
        if adapter:
            cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
            r, alpha = cfg["r"], cfg["lora_alpha"]
        hf = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="flash_attention_2", device_map={"": device})
        self = cls(hf, r, alpha, seed, first)
        if adapter:
            self.load_adapter(adapter)
        return self

    def state(self):
        out = {}
        for n, m in self.lora.items():
            out[f"base_model.model.{n}.lora_A.weight"] = m.lora_A.detach()
            out[f"base_model.model.{n}.lora_B.weight"] = m.lora_B.detach()
        return out

    def load_adapter(self, d):
        from safetensors.torch import load_file
        base = json.load(open(os.path.join(d, "adapter_config.json"))).get("base_model_name_or_path")
        if base and not rl_model.same(base):
            raise SystemExit(f"{d} belongs to {base}, this trainer has {MODEL} (RL_MODEL)")
        t = load_file(os.path.join(d, "adapter_model.safetensors"))
        mine = self.state()
        if set(t) != set(mine):
            raise SystemExit(f"{d}: other matrices than this trainer's ({len(set(t) ^ set(mine))} differ)")
        with torch.no_grad():
            for k, v in mine.items():
                v.copy_(t[k])

    def save_adapter(self, d):
        from safetensors.torch import save_file
        os.makedirs(d, exist_ok=True)
        save_file({k: v.float().cpu().contiguous() for k, v in self.state().items()}, os.path.join(d, "adapter_model.safetensors"), metadata={"format": "pt"})
        json.dump(peft_config(self.r, self.alpha), open(os.path.join(d, "adapter_config.json"), "w"), indent=1)

    @property
    def adapter_on(self):
        return self.switch["on"]

    @adapter_on.setter
    def adapter_on(self, v):
        self.switch["on"] = bool(v)

    # ---- one layer
    def _mix_linear(self, m, x, G):
        T, t = x.shape[0], G.t
        qkv, z, a, b = m.in_proj_qkv(x), m.in_proj_z(x), m.in_proj_a(x), m.in_proj_b(x)
        ext = torch.cat([qkv, qkv.new_zeros(1, qkv.shape[1])]).index_select(0, t["conv"])
        y = self._conv(ext.t().unsqueeze(0), m.conv1d.weight.squeeze(1), m.conv1d.bias, activation="silu")
        y = y[0].t().index_select(0, t["keep"])
        q, k, v = y.split([m.key_dim, m.key_dim, m.value_dim], -1)
        rep = m.num_v_heads // m.num_k_heads
        q = q.reshape(1, T, m.num_k_heads, m.head_k_dim)
        k = k.reshape(1, T, m.num_k_heads, m.head_k_dim)
        v = v.reshape(1, T, m.num_v_heads, m.head_v_dim)
        if rep > 1:
            q, k = q.repeat_interleave(rep, 2), k.repeat_interleave(rep, 2)
        beta = b.sigmoid().unsqueeze(0)
        g = (-m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)).unsqueeze(0)
        outs, state = [], None
        for lv in G.levels:
            s, e = lv["a"], lv["b"]
            init = None if lv["par"] is None else state.index_select(0, lv["par"])
            o, state = self._delta(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e], initial_state=init, output_final_state=lv["more"],
                                   use_qk_l2norm_in_kernel=True, cu_seqlens=lv["cu"])
            outs.append(o)
        o = torch.cat(outs, 1) if len(outs) > 1 else outs[0]
        o = m.norm(o.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(T, -1)
        return m.out_proj(o)

    def _mix_full(self, m, x, cos, sin, G):
        T, t = x.shape[0], G.t
        q, gate = m.q_proj(x).view(T, -1, m.head_dim * 2).chunk(2, -1)
        gate = gate.reshape(T, -1)
        q = _rope(m.q_norm(q), cos, sin)
        k = _rope(m.k_norm(m.k_proj(x).view(T, -1, m.head_dim)), cos, sin)
        v = m.v_proj(x).view(T, -1, m.head_dim)
        o = self._attn(q, k.index_select(0, t["kv"]), v.index_select(0, t["kv"]), t["cu_q"], t["cu_k"], G.max_q, G.max_k, softmax_scale=m.scaling, causal=True)
        return m.o_proj(o.reshape(T, -1) * torch.sigmoid(gate))

    def _layer(self, layer, h, cos, sin, G):
        x = layer.input_layernorm(h)
        x = self._mix_linear(layer.linear_attn, x, G) if layer.block_type == "linear_attention" else self._mix_full(layer.self_attn, x, cos, sin, G)
        h = h + x
        return h + layer.mlp(layer.post_attention_layernorm(h))

    # ---- the same layer for a tree with cuts: first the prompts (no gradient), then the replies on top of what the layer keeps of them
    def _gdn(self, m, x, ext, idx, state, cu, final):
        """Linear attention of one set of segments. ext: the inputs of the convolution (with the 3 tokens before every segment, idx says where)."""
        T, y = x.shape[0], self._conv(ext.index_select(0, idx["conv"]).t().unsqueeze(0), m.conv1d.weight.squeeze(1), m.conv1d.bias, activation="silu")
        q, k, v = y[0].t().index_select(0, idx["keep"]).split([m.key_dim, m.key_dim, m.value_dim], -1)
        rep = m.num_v_heads // m.num_k_heads
        q, k, v = q.reshape(1, T, m.num_k_heads, m.head_k_dim), k.reshape(1, T, m.num_k_heads, m.head_k_dim), v.reshape(1, T, m.num_v_heads, m.head_v_dim)
        if rep > 1:
            q, k = q.repeat_interleave(rep, 2), k.repeat_interleave(rep, 2)
        beta = m.in_proj_b(x).sigmoid().unsqueeze(0)
        g = (-m.A_log.float().exp() * F.softplus(m.in_proj_a(x).float() + m.dt_bias)).unsqueeze(0)
        outs, states = [], []
        for lv in cu:
            s, e = lv["a"], lv["b"]
            init = state if lv.get("par") is None else states[-1].index_select(0, lv["par"])
            o, st = self._delta(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e], initial_state=init, output_final_state=final, use_qk_l2norm_in_kernel=True, cu_seqlens=lv["cu"])
            outs.append(o)
            states.append(st)
        o = torch.cat(outs, 1) if len(outs) > 1 else outs[0]
        o = m.norm(o.reshape(-1, m.head_v_dim), m.in_proj_z(x).reshape(-1, m.head_v_dim)).reshape(T, -1)
        return m.out_proj(o), states

    def _qkv(self, m, x, cos, sin):
        T = x.shape[0]
        q, gate = m.q_proj(x).view(T, -1, m.head_dim * 2).chunk(2, -1)
        return _rope(m.q_norm(q), cos, sin), gate.reshape(T, -1), _rope(m.k_norm(m.k_proj(x).view(T, -1, m.head_dim)), cos, sin), m.v_proj(x).view(T, -1, m.head_dim)

    def _look(self, m, q, gate, k, v, idx):
        o = self._attn(q, k.index_select(0, idx["kv"]), v.index_select(0, idx["kv"]), idx["cu_q"], idx["cu_k"], *idx["max"], softmax_scale=m.scaling, causal=True)
        return m.o_proj(o.reshape(q.shape[0], -1) * torch.sigmoid(gate))

    def _prompts(self, layer, h, cos, sin, S, last):
        """-> (the prompts' states after the layer, what their replies need of them)."""
        x = layer.input_layernorm(h)
        if layer.block_type == "linear_attention":
            m = layer.linear_attn
            qkv = m.in_proj_qkv(x)
            ext = torch.cat([qkv, qkv.new_zeros(1, qkv.shape[1])])
            x, states = self._gdn(m, x, ext, S["a"], None, S["levels"], True)
            state = torch.cat(states).index_select(0, S["from"])
            if len(S["none"]):
                state = state.index_fill(0, S["none"], 0)
            kept = (ext.index_select(0, S["tail"]), state)
        else:
            q, gate, k, v = self._qkv(layer.self_attn, x, cos, sin)
            kept = (k, v)
            x = None if last else self._look(layer.self_attn, q, gate, k, v, S["a"])
        if last:
            return None, kept
        h = h + x
        return h + layer.mlp(layer.post_attention_layernorm(h)), kept

    def _replies(self, layer, h, cos, sin, S, *kept):
        x = layer.input_layernorm(h)
        if layer.block_type == "linear_attention":
            m = layer.linear_attn
            x, _ = self._gdn(m, x, torch.cat([kept[0], m.in_proj_qkv(x)]), S["b"], kept[1], [{"a": 0, "b": x.shape[0], "cu": S["cu"]}], False)
        else:
            q, gate, k, v = self._qkv(layer.self_attn, x, cos, sin)
            x = self._look(layer.self_attn, q, gate, torch.cat([kept[0], k]), torch.cat([kept[1], v]), S["b"])
        h = h + x
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def _hidden_split(self, G, h, cos, sin):
        S, n, train, L = G.split, G.split["T0"], torch.is_grad_enabled(), len(self.core.layers)
        c, h, cc, sc, cr, sr = h[:n], h[n:], cos[:n], sin[:n], cos[n:], sin[n:]
        for i, layer in enumerate(self.core.layers):
            with torch.no_grad():
                c, kept = self._prompts(layer, c, cc, sc, S, i == L - 1)
            if train and i >= self.first:
                h = checkpoint(self._replies, layer, h, cr, sr, S, *kept, use_reentrant=False, preserve_rng_state=False)
            else:
                with torch.no_grad():
                    h = self._replies(layer, h, cr, sr, S, *kept)
        return self.core.norm(h.index_select(0, G.t["where"] - n))

    # ---- inputs
    @torch.no_grad()
    def pictures(self, pixels):
        """list of uint8 [H, W, 3] (or ready patches: float [n, 1536] with .grid) -> features [sum tokens, D]; the arithmetic of transformers'
        Qwen2VLImageProcessor (rescale 1/255, mean 0.5, std 0.5, 16 x 16 patches x 2 equal frames, merge blocks of 2 x 2)."""
        ps, grid = [], []
        for px in pixels:
            x = torch.from_numpy(px).to(self.dev, non_blocking=True).permute(2, 0, 1).float()
            x = (x / 255.0 - 0.5) / 0.5
            c, H, W = x.shape
            gh, gw = H // 16, W // 16
            x = x[None, None].expand(1, 2, c, H, W)
            x = x.reshape(1, 1, 2, c, gh // 2, 2, 16, gw // 2, 2, 16).permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
            ps.append(x.reshape(gh * gw, c * 2 * 16 * 16))
            grid.append([1, gh, gw])
        out = self.hf.model.visual(torch.cat(ps).to(torch.bfloat16), grid_thw=torch.tensor(grid, device=self.dev))
        return out.pooler_output.to(torch.bfloat16)

    @torch.no_grad()
    def embed(self, G, feats=None):
        e = self.core.embed_tokens(G.t["ids"])
        if "img_tok" in G.t:
            feats = self.pictures(G.pixels) if feats is None else feats
            e = e.index_copy(0, G.t["img_tok"], feats.index_select(0, G.t["img_feat"]).to(e.dtype))
        return e

    # ---- forward
    def hidden(self, G, n_plain=0, feats=None):
        """[n_reply, D]: the normed last hidden state at the positions that predict G's reply tokens, in G.t['tgt'] order.
        With gradients on, all layers but the last n_plain are recomputed in the backward pass (checkpointing)."""
        h = self.embed(G, feats)
        cos, sin = self.core.rotary_emb(h, G.t["pos"][:, None])
        cos, sin = cos[0].unsqueeze(1), sin[0].unsqueeze(1)
        if G.split is not None:
            return self._hidden_split(G, h, cos, sin)
        L = len(self.core.layers)
        train = torch.is_grad_enabled()
        for i, layer in enumerate(self.core.layers):
            if i < self.first:
                with torch.no_grad():
                    h = self._layer(layer, h, cos, sin, G)
            elif train and i < L - n_plain:
                h = checkpoint(self._layer, layer, h, cos, sin, G, use_reentrant=False, preserve_rng_state=False)
            else:
                h = self._layer(layer, h, cos, sin, G)
        return self.core.norm(h.index_select(0, G.t["where"]))

    def logits(self, hr):
        return F.linear(hr, self.hf.lm_head.weight).float()
