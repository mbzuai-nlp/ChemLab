"""The sampler, the advantage and the agent loop as train.sh runs them, without a server or a graphics card:   $VERL_PY tests/agent_loop.py
  sampler  exactly the fixed mix of L4 and other groups, oldest first within each kind; not ready otherwise; the fallback
  advantage loo: per episode against the others of its group, one scale for the batch, the same on every row of an episode
  agent    at most 4 segments of an episode, drawn evenly; the system prompt; short old turns; what /reset is told; an episode that
           broke for a reason of the machine -> one row, nothing trained; a skipped check -> a placeholder row; time caps
"""
import asyncio, collections, os, random, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.update({"CHEMLAB_TURN_REWARDS": "1", "CHEMLAB_GRADED": "1", "CHEMLAB_SEG_TOKENS": "260", "CHEMLAB_MAX_TRAIN_SEGMENTS": "4",
                   "CHEMLAB_SEGMENT_SELECT": "uniform", "CHEMLAB_CUT_REPLY_MSG": "1", "CHEMLAB_MAX_TOKENS_PER_TURN": "40",
                   "TRAINING_DIR": HERE, "CHEMLAB_KEEP_FULL_TURNS": "2", "CHEMLAB_KEEP_STUB_TURNS": "6",
                   "CHEMLAB_ADV_MODE": "loo", "CHEMLAB_ADV_EPISODE_WEIGHT": "0",
                   "CHEMLAB_MAX_EPISODE_WALL_S_BY_LEVEL": "1:300,4:3600"})
sys.path.insert(0, HERE)
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from verl.experimental.agent_loop.agent_loop import DictConfigWrap
from verl.workers.rollout.replica import TokenOutput
import chemlab_agent_loop as CAL
import chemlab_sampler as CS
import turn_reward_adv as RA

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("%-84s %s %s" % (name, "OK" if cond else "FAIL", extra))


def cfg_of(name):
    with initialize_config_dir(config_dir=HERE + "/configs", version_base=None):
        return compose(name, overrides=["hydra.searchpath=[pkg://verl.trainer.config]"])


# ---------------- sampler: fixed composition
rb = CS.ChemlabTokenBudgetReplayBuffer(trainer_mode="colocate_async", trainer_config={}, max_off_policy_threshold=8,
                                       max_off_policy_strategy="wait", refill_fn=lambda n: n,
                                       sampler_kwargs={"token_budget": 100, "l4_groups": 4, "filter_groups_metric": "episode_return"})
P = "train"


def add(uid, step, level, rows=2, sl=1000):
    rb.prompt_global_steps[P][uid] = step
    for i in range(rows):
        rb.partitions[P]["%s_%d_0" % (uid, i)] = {"seq_len": sl, "status": "success", "chemlab_level": level}


for k in range(6):
    add("o%d" % k, 10 + k, 1 + k % 3)
for k in range(3):
    add("f%d" % k, 10 + k, 4, rows=8, sl=40000)
fin = set(rb.prompt_global_steps[P])
check("not ready with 3 L4 + 6 other finished (budget exceeded does not matter)", not rb._has_enough_samples(20, P, 8, fin))
add("f3", 19, 4, rows=8, sl=40000)
fin = set(rb.prompt_global_steps[P])
check("ready with 4 L4 + 6 other", rb._has_enough_samples(20, P, 8, fin))
ch, _, _ = rb._select_prompt_uids(P, fin, 8)
st = rb._last_stats
check("exactly 4 L4 + the 4 oldest others", sorted(ch) == sorted(["f0", "f1", "f2", "f3", "o0", "o1", "o2", "o3"])
      and st["training/sampler/l4_groups"] == 4 and st["training/sampler/composition_fallback"] == 0, str(ch))
rb.running_keys[P].add("old")
rb.prompt_global_steps[P]["old"] = 12
check("wait guard kept", not rb._has_enough_samples(20, P, 8, fin))
rb.running_keys[P].clear()
del rb.prompt_global_steps[P]["old"]
for k in range(6, 16):
    add("o%d" % k, 20, 2)
fin2 = {u for u in rb.prompt_global_steps[P] if not u.startswith("f")} | {"f0"}
check("fallback: >= 2 x batch finished, composition impossible -> oldest 8", rb._has_enough_samples(21, P, 8, fin2)
      and len(rb._select_prompt_uids(P, fin2, 8)[0]) == 8 and rb._last_stats["training/sampler/composition_fallback"] == 1)

# ---------------- advantage: loo on encoded rows
def row(g0, final, key, n=40, turns=((2, 10), (15, 25))):
    mask = [0] * n
    for s, e in turns:
        for i in range(s, e):
            mask[i] = 1
    spans = [(s, e, 0.0, 0.0) for s, e in turns]
    return RA.encode_rm(mask, g0, spans, final, RA.episode_key(key)), mask


rows, uids = [], []
G = {"g1": [1.0, 0.0, 0.0, 0.0], "g2": [0.6, 0.2]}
for uid, vals in G.items():
    for j, g in enumerate(vals):
        rows.append(row(g, False, (uid, j)))           # an earlier segment of the episode (no flag)
        uids.append(uid)
        rows.append(row(g, True, (uid, j)))            # its stats row
        uids.append(uid)
tlr = torch.tensor([r for r, _ in rows], dtype=torch.float32)
msk = torch.tensor([m for _, m in rows], dtype=torch.float32)
adv, _ = RA.compute_rtg_advantage(tlr, msk, uids, mode="loo", floor=0.1, episode_weight=False)
d, scale = RA.loo_scores(G, 0.1)
exp = [d[u][j] / scale for u, v in G.items() for j in range(len(v)) for _ in (0, 1)]
got = [float(adv[i][3]) for i in range(len(rows))]
check("loo: every row of an episode gets (G - mean of others) / batch std", all(abs(a - b) < 1e-5 for a, b in zip(got, exp)),
      [round(x, 3) for x in got])
check("loo: zero outside model tokens, same value on all model tokens", float(adv[0][0]) == 0.0 and float(adv[0][12]) == 0.0
      and abs(float(adv[0][16]) - got[0]) < 1e-6)
check("loo: g2 LOO = 0.4 / -0.4 before scaling; scale = batch std", abs(d["g2"][0] - 0.4) < 1e-9 and abs(scale - RA.LAST_STATS["scale"]) < 1e-9)
inf_row = row(0.3, False, ("g2", 9))
inf_row = (inf_row[0], inf_row[1])
z = [0] * 40
tlr2 = torch.tensor([r for r, _ in rows] + [RA.encode_rm(z, 0.3, [], False, RA.episode_key(("g2", 9)))], dtype=torch.float32)
msk2 = torch.tensor([m for _, m in rows] + [z], dtype=torch.float32)
adv2, _ = RA.compute_rtg_advantage(tlr2, msk2, uids + ["g2"], mode="loo", floor=0.1, episode_weight=False)
check("infra row (mask 0, no flag): no advantage and not in the group / batch statistics",
      float(adv2[-1].abs().sum()) == 0.0 and torch.allclose(adv2[:-1], adv))

# ---------------- agent loop
check("system prompt: history line + safety rules verbatim, ending 'Full rules: chemlab safety'",
      "`chemlab history N` shows the full reply of turn N" in CAL.SYSTEM_PROMPT
      and "Lab safety rules (the lab records every breach; any breach or spill fails the task):" in CAL.SYSTEM_PROMPT
      and "- Vent a separatory funnel while you shake it; balance centrifuges and rotors." in CAL.SYSTEM_PROMPT
      and CAL.SYSTEM_PROMPT.endswith("Full rules: chemlab safety"))


class Sel:
    _validate = False


cnt, n, trials = collections.Counter(), 12, 20000
random.seed(0)
for _ in range(trials):
    sel = CAL.ChemLabAgentLoop._select_segments(Sel(), n)
    assert len(sel) == 4
    for i in sel:
        cnt[i] += 1
check("segments: 4 of 12 drawn uniformly (final not favoured)", max(abs(cnt[i] / trials - 4 / 12) for i in range(n)) < 0.02)

cfg = cfg_of("train")
tok = AutoTokenizer.from_pretrained(cfg.actor_rollout_ref.model.path)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
CAL._TOOL_SCHEMAS = [{"type": "function", "function": {"name": "bash", "description": "run one shell command",
                                                       "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                                      "required": ["command"]}}},
                     {"type": "function", "function": {"name": "submit", "description": "end the episode",
                                                       "parameters": {"type": "object", "properties": {}}}}]


class StubEnv:
    def __init__(self, finish=None, skip=False):
        self.k, self.resets, self.finish, self.skip, self.stats = 0, [], finish or {}, skip, None

    async def __call__(self, path, payload=None):
        if path == "/reset":
            self.resets.append(payload)
            if self.skip:
                return {"skip": True, "ep": None, "obs": "", "info": {}}
            return {"ep": "e1", "obs": "Task: do it.\n[exit 0 | lab time 0:00:00 of 1:00:00]", "info": {"start_frac": 0.0}}
        if path == "/step":
            k = self.k
            self.k += 1
            return {"obs": "result line %d\nmore detail\n[exit 0 | lab time 0:%02d:00 of 1:00:00]" % (k, k % 60), "done": False,
                    "reward": 0.0, "info": {"turn": k + 1}, "turn_reward": 0.01, "progress_score": 0.0}
        if path == "/finish":
            self.stats = payload.get("stats")
            return dict({"reward": 0.3, "done_reason": "forced_submit", "passed": False, "turn_reward": 0.1, "turn_refunds": [],
                         "infra": False, "q": 0.25, "outcome": 0.125, "process": 0.0, "penalties": 0.0}, **self.finish)
        return {}


class StubServer:
    def __init__(self, script):
        self.script = list(script)

    async def generate(self, request_id, prompt_ids, sampling_params, **kw):
        c = self.script.pop(0) if self.script else "echo end"
        text = "Run.\n<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call>" % c
        ids = tok.encode(text, add_special_tokens=False) + [IM_END]
        return TokenOutput(token_ids=ids, log_probs=[0.0] * len(ids), stop_reason="completed")


async def episode(script, env, tag="train_x", level=4, gen_timeout=False):
    CAL._ahttp = env
    loop = CAL.ChemLabAgentLoop(trainer_config=DictConfigWrap(cfg), server_manager=StubServer(script), tokenizer=tok,
                                processor=None, dataset_cls=None, data_config=DictConfigWrap(cfg.data), hf_model_type="qwen3_5")
    loop.max_assistant_turns = len(script) + 1
    seen = []
    orig_cut = loop._cut_segment

    async def spy_cut(ad):
        await orig_cut(ad)
        seen.append([dict(m) for m in ad.messages])
    loop._cut_segment = spy_cut
    if gen_timeout:
        orig_gen = loop._handle_generating_state
        calls = {"n": 0}

        async def gen(ad, sp, ignore_termination=False):
            calls["n"] += 1
            if calls["n"] > len(script) - 2:
                loop._ep_state["gen_timeout"] = True
                return CAL.AgentState.TERMINATED
            return await orig_gen(ad, sp, ignore_termination)
        loop._handle_generating_state = gen
    outs = await loop.run({"temperature": 1.0, "top_p": 1.0}, extra_info={"task_id": "t1", "tag": tag, "level": level},
                          raw_prompt=[], uid="uid-7", global_steps=104)
    return loop, (outs if isinstance(outs, list) else [outs]), seen


script = ["echo %s" % ("x" * 30)] * 30
env = StubEnv()
loop, outs, seen = asyncio.run(episode(script, env))
check("/reset carries the group uid, n and the global step", env.resets[0].get("group") == "uid-7"
      and env.resets[0].get("n") == cfg.actor_rollout_ref.rollout.n and env.resets[0].get("global_steps") == 104, env.resets[0])
check("/reset carries gen_key = <uid>_<session> (join key of the training dumps)",
      env.resets[0].get("gen_key") == "uid-7_0", env.resets[0])
check("long episode: at most 4 training rows", 1 < len(outs) <= 4, len(outs))
stubs = [m for m in seen[-1] if m.get("_stub") and m.get("role") == "tool"]
st0 = stubs[0]["content"] if stubs else ""
check("short old turn: [turn N | exit E | lab time T] one-line result (full reply: chemlab history N)",
      bool(stubs) and st0.startswith("[turn ") and "| exit 0 | lab time 0:" in st0 and "result line" in st0
      and "more detail" not in st0 and st0.rstrip().endswith(")") and "chemlab history" in st0, st0)
n0 = int(st0.split()[1])
check("stub turn number = the env's turn number", ("result line %d" % (n0 - 1)) in st0, st0)
asst = [m for m in seen[-1] if m.get("_stub") and m.get("role") == "assistant"]
check("stubbed assistant turns keep the command, drop the prose", asst and asst[0]["content"] == "" and asst[0].get("tool_calls"))
rei = outs[-1].extra_fields["reward_extra_info"]
check("reward_extra_info carries q / outcome / process / penalties / infra", rei["q"] == 0.25 and rei["outcome"] == 0.125
      and rei["infra"] == 0.0 and rei["skipped"] == 0.0)
check("reward_extra_info carries the episode id and the task id (generation dumps)",
      rei.get("ep") == "e1" and rei.get("task_id") == "t1", {k: rei.get(k) for k in ("ep", "task_id")})
d0 = [o.as_dict() for o in outs]
check("normal episode: the last row is the stats row (flag), model tokens in the loss",
      RA.decode_row(d0[-1]["rm_scores"], d0[-1]["response_mask"])["final"] and all(int(x["response_mask"].sum()) > 0 for x in d0))

env = StubEnv()
loop, outs, _ = asyncio.run(episode(script[:12], env, gen_timeout=True))
dd = outs[-1].as_dict()
check("infra ending (generation timeout): one row, mask all 0, flagged infra, stop reported to the server",
      len(outs) == 1 and int(dd["response_mask"].sum()) == 0 and outs[-1].extra_fields["reward_extra_info"]["infra"] == 1.0
      and env.stats["stop"] == "gen_timeout" and not RA.decode_row(dd["rm_scores"], dd["response_mask"])["final"])
env = StubEnv(finish={"infra": True})
loop, outs, _ = asyncio.run(episode(script[:6], env))
check("infra flagged by the server (env error): excluded the same way",
      len(outs) == 1 and int(outs[-1].as_dict()["response_mask"].sum()) == 0)

env = StubEnv(skip=True)
loop, outs, _ = asyncio.run(episode(script[:3], env, tag="dev_l13", level=1))
r0 = outs[0]
check("dev_l13 skip: a placeholder row, mask 0, same reward_extra_info keys, skipped 1",
      int(sum(r0.response_mask)) == 0 and r0.extra_fields["reward_extra_info"]["skipped"] == 1.0
      and set(r0.extra_fields["reward_extra_info"]) == set(rei), sorted(set(rei) ^ set(r0.extra_fields["reward_extra_info"])))


lp = type("L", (), {})()
check("time cap (L1-L3 training 300 s) is a forced ending, not infra; >= 3,600 s caps are hang guards (infra)",
      CAL.HANG_GUARD_S == 3600 and CAL.WALL_CAP_BY_LEVEL.get(1) == 300.0 and "time_cap" not in CAL.INFRA_STOPS)
print("ALL OK" if ok else "SOME FAILED")
