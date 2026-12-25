"""Segments and refunds of the agent loop, without a server or a graphics card (the server is a stand-in):   $VERL_PY tests/segments.py
  the trained segments are drawn evenly; the last kept row carries the episode's flag, progress curve and reward, every row sums to it;
  refunds of earlier turns (turn_refunds of /step and /finish) land on the turn that sent that step;
  a reply cut at the token limit without a tool call gets a plain sentence, and the server still counts it as invalid
"""
import asyncio, collections, os, random, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.update({"CHEMLAB_TURN_REWARDS": "1", "CHEMLAB_GRADED": "0", "CHEMLAB_SEG_TOKENS": "260", "CHEMLAB_MAX_TRAIN_SEGMENTS": "3",
                   "CHEMLAB_SEGMENT_SELECT": "uniform", "CHEMLAB_CUT_REPLY_MSG": "1", "CHEMLAB_MAX_TOKENS_PER_TURN": "40",
                   "TRAINING_DIR": HERE, "CHEMLAB_KEEP_FULL_TURNS": "2", "CHEMLAB_KEEP_STUB_TURNS": "4"})
sys.path.insert(0, HERE)
import torch
from hydra import compose, initialize_config_dir
from transformers import AutoTokenizer
from verl.experimental.agent_loop.agent_loop import DictConfigWrap
from verl.workers.rollout.replica import TokenOutput
import chemlab_agent_loop as CAL
import turn_reward_adv as RA

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("%-78s %s %s" % (name, "OK" if cond else "FAIL", extra))


def cfg_of(name):
    with initialize_config_dir(config_dir=HERE + "/configs", version_base=None):
        return compose(name, overrides=["hydra.searchpath=[pkg://verl.trainer.config]"])


cfg = cfg_of("train")
tok = AutoTokenizer.from_pretrained(cfg.actor_rollout_ref.model.path)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
SCHEMAS = [{"type": "function", "function": {"name": "bash", "description": "run one shell command",
                                              "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                             "required": ["command"]}}},
           {"type": "function", "function": {"name": "submit", "description": "end the episode",
                                              "parameters": {"type": "object", "properties": {}}}}]
CAL._TOOL_SCHEMAS = SCHEMAS


class StubEnv:
    """/reset /step /finish of one episode: turn rewards per env step, refunds of earlier env steps on the last ones."""
    def __init__(self, n_steps, refunds_at_finish=(), refunds_at_step=None):
        self.k, self.actions, self.n = 0, [], n_steps
        self.refunds_at_finish, self.refunds_at_step = list(refunds_at_finish), refunds_at_step or {}

    async def __call__(self, path, payload=None):
        if path == "/reset":
            return {"ep": "e1", "obs": "Task: do it.\n[exit 0 | lab time 0:00:00]", "info": {"start_frac": 0.0}}
        if path == "/step":
            self.actions.append(payload["action"])
            k = self.k
            self.k += 1
            invalid = payload["action"]["name"] not in ("bash", "submit")
            out = {"obs": ("error: unknown tool %r\n[exit 2 | lab time 0:01:00]" % payload["action"]["name"]) if invalid
                   else "output line %d\n[exit 0 | lab time 0:01:00]" % k,
                   "done": False, "reward": 0.0, "info": {}, "turn_reward": -0.01 if invalid else 0.02 * (k % 3),
                   "progress_score": 0.1 * (k // 8)}          # a few progress records (the curve must fit the row)
            if k in self.refunds_at_step:
                out["turn_refunds"] = self.refunds_at_step[k]
            return out
        if path == "/finish":
            return {"reward": 0.3, "done_reason": "forced_submit", "passed": False, "turn_reward": 0.1,
                    "turn_refunds": self.refunds_at_finish}
        return {}


class StubServer:
    """scripted replies: 'CUT' = a reply cut at max_tokens with no tool call, else a bash call."""
    def __init__(self, script):
        self.script = list(script)

    async def generate(self, request_id, prompt_ids, sampling_params, **kw):
        c = self.script.pop(0) if self.script else "echo end"
        if c == "CUT":
            ids = tok.encode("Let me think about this carefully. " * 40, add_special_tokens=False)[: sampling_params["max_tokens"]]
            return TokenOutput(token_ids=ids, log_probs=[0.0] * len(ids), stop_reason="length")
        text = "Run.\n<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call>" % c
        ids = tok.encode(text, add_special_tokens=False) + [IM_END]
        return TokenOutput(token_ids=ids, log_probs=[0.0] * len(ids), stop_reason="completed")


async def episode(script, env, keep=None, max_turns=None):
    CAL._ahttp = env
    loop = CAL.ChemLabAgentLoop(trainer_config=DictConfigWrap(cfg), server_manager=StubServer(script), tokenizer=tok,
                                processor=None, dataset_cls=None, data_config=DictConfigWrap(cfg.data), hf_model_type="qwen3_5")
    loop.max_assistant_turns = max_turns or len(script) + 1
    texts = []
    orig = loop._call_tool

    async def spy(tc, kw, ad):
        res = await orig(tc, kw, ad)
        texts.append((tc.name, res[0].text))
        return res
    loop._call_tool = spy
    if keep is not None:
        loop._select_segments = lambda n: keep(n)
    outs = await loop.run({"temperature": 1.0, "top_p": 1.0}, extra_info={"task_id": "t1", "tag": "train_x", "level": 4},
                          raw_prompt=[])
    return loop, (outs if isinstance(outs, list) else [outs]), texts


# refunds + the cut message: gens 0 (bash, step 0), 1 (CUT -> invalid step 1), 2 (bash, step 2), 3 (bash, step 3) ...
env = StubEnv(6, refunds_at_finish=[[0, 0.004], [1, 0.01]], refunds_at_step={3: [[2, 0.003]]})
loop, outs, texts = asyncio.run(episode(["ls", "CUT", "pwd", "date", "echo a"], env))
gr = list(loop._gen_rewards)
# the stub's turn rewards per gen (step k = gen k here); gen 5 hits the turn cap (no step) and gets the finish's 0.1
base = [0.0, -0.01, 0.04, 0.0, 0.02, 0.1]
want = [base[0] + 0.004, base[1] + 0.01, base[2] + 0.003, base[3], base[4], base[5]]
check("refunds added to the assistant turn of each env step",
      len(gr) == len(want) and all(abs(a - b) < 1e-9 for a, b in zip(gr, want)),
      [round(x, 4) for x in gr])
g0 = sum(want)
sums = [float(o.as_dict()["rm_scores"].double().sum()) for o in outs]
check("rows sum to G0 (including the refunds)", all(abs(s - g0) < 1e-5 for s in sums), (round(g0, 4), [round(s, 4) for s in sums]))
cut_text = [t for name, t in texts if name == CAL.NO_CALL]
check("cut reply -> plain message with the cap, footer kept",
      len(cut_text) == 1 and cut_text[0].startswith("Your reply was cut off at the limit of 40 tokens per turn")
      and "bash or submit tool call" in cut_text[0] and cut_text[0].rstrip().endswith("[exit 2 | lab time 0:01:00]")
      and "unknown tool" not in cut_text[0], cut_text[:1])
check("the env still gets the invalid no-call action", any(a["name"].startswith("no tool call") for a in env.actions))

# a long episode with several segments; force a selection that drops the final segment
script = ["echo %s" % ("x" * 30)] * 40
loop, outs_all, _ = asyncio.run(episode(script, StubEnv(41), keep=lambda n: list(range(n))))
n_seg = len(outs_all)
loop2, outs, _ = asyncio.run(episode(script, StubEnv(41), keep=lambda n: [0, n - 3, n - 2]))
rows = [RA.decode_row(o.as_dict()["rm_scores"], o.as_dict()["response_mask"]) for o in outs]
print("  rows: final", [r["final"] for r in rows], "curve", [r["curve"] is not None for r in rows], "key", [r["key"] for r in rows])
check("long episode has several segments", n_seg >= 5, "segments %d" % n_seg)
check("final dropped: 3 rows, only the last kept row is the stats row with the curve",
      len(outs) == 3 and [r["final"] for r in rows] == [False, False, True] and rows[-1]["curve"] is not None
      and all(r["curve"] is None for r in rows[:-1]))
check("reward_score + reward_extra_info on the last kept row",
      outs[-1].reward_score is not None and outs[-1].extra_fields["reward_extra_info"]["segments"] == float(n_seg)
      and abs(outs[-1].reward_score - outs[-1].extra_fields["reward_extra_info"]["episode_return"]) < 1e-9)
g0s = {round(r["g0"], 5) for r in rows}
check("every kept row sums to the same G0, keys equal", len(g0s) == 1 and len({r["key"] for r in rows}) == 1, g0s)
print("ALL OK" if ok else "SOME FAILED")
