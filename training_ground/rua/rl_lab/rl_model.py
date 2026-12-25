"""rl_model.py - which local model this training ground trains, and what depends on its size.

RL_MODEL = the folder of the model in bf16 (default: Qwen3.5-9B; checked too: Qwen3.8-27B, the same architecture).  Everything that needs it takes it from
here: rows.py (tokenizer, chat template), tree_lm.py (weights), serving.py / server_adapter.py (shapes of an adapter), train_ppo.py (memory, layers).
RL_SERVE_MODEL = the weights the policy servers load when they are not the same files (an FP8 copy of the same model); default RL_MODEL.
A run has ONE model: start_run.sh keeps it in RUN/run.env and refuses another one, an adapter names the model it belongs to, a row the model that sampled it,
and the loop asks every server for its name.   `rl_model.py` prints what is set now, `rl_model.py name` only the name (= the served name)."""
import json
import os
import sys

DEFAULT = "Qwen3.5-9B"                    # only a name: a program that reads weights needs RL_MODEL, the folder
MODEL = os.path.normpath(os.environ.get("RL_MODEL") or DEFAULT)
NAME = os.path.basename(MODEL)


def config(model=MODEL):
    """the language model's part of config.json"""
    if not os.path.isfile(os.path.join(model, "config.json")):
        raise FileNotFoundError(f"no config.json in {model!r}: set RL_MODEL to the folder of the model's weights, e.g. export RL_MODEL=/path/to/Qwen3.5-9B")
    c = json.load(open(os.path.join(model, "config.json")))
    return c.get("text_config") or c


def same(name):
    """is `name` (a folder or a served name) this model?  An adapter keeps the folder of its base, a server its name."""
    return os.path.basename(os.path.normpath(str(name))) == NAME


def first_layer(model=MODEL):
    """Layers below this one are not trained: the lowest quarter (9B: 8 of 32, measured in check_grad.py: their gradient is rounding noise)."""
    return config(model)["num_hidden_layers"] // 4


def trainer_sizes():
    """train_ppo.py: what a tree takes on the card in GB: per different token, per token of the paths (the full attention copies the keys and values of every
    segment's whole path), and fixed: model, gradient, Adam, pictures, logits; then the memory a trainer may take on a card by default.
    9B: fitted on 12 trees of 12-46 k tokens, 2-28 rows, worst miss 1.5."""
    if config()["num_hidden_layers"] <= 32:
        return 0.385e-3, 21.9e-6, 27.0, 60.0
    # 27B, gradient at the reply positions only (train_ppo.py --prompt-grad 0): five trees of 15-151 k tokens, 7-48 rows: 5.0, 9.8, 19.0, 28.9, 47.0 GB over the model.
    # With --prompt-grad 1 it takes 0.91e-3 per token (13.2 - 52.4 GB at 15-60 k): give --group-tokens 40000 then.
    return 0.33e-3, 0.0, 59.0, 95.0


def serve_defaults(weights=None):
    """serve_policy.sh's defaults for this model.  The 9B takes a share of the card (QWEN_MEM).  A larger model gets pools of a said size: on a card that others
    use as well SGLang's share is a share of what happened to be free.  27B: 64 KB per cached token, 142 MB per recurrent state, 5 states per request at a time."""
    c = config()
    gb = sum(os.path.getsize(os.path.join(weights or MODEL, f)) for f in os.listdir(weights or MODEL) if f.endswith(".safetensors")) / 2 ** 30
    full = sum(t == "full_attention" for t in c["layer_types"])
    kv = full * 2 * c["num_key_value_heads"] * c["head_dim"] * 2 / 2 ** 30
    state = (len(c["layer_types"]) - full) * c["linear_num_value_heads"] * c["linear_value_head_dim"] * c["linear_key_head_dim"] * 4 / 2 ** 30
    big = c["num_hidden_layers"] > 32
    # DRAFT = steps of the model's own draft layer per pass (serve_policy.sh, 0 = off); it needs 4 states for every request at a time: 20 requests, 150 states, 220 k tokens = 110 GB of the card
    d = dict(CTX=65536, MEM=0.95, MAXRUN=20, MAMBA=150, TOKENS=220000, DRAFT=3) if big else dict(CTX=262144, MEM=0.45, MAXRUN=256, MAMBA=300, TOKENS="", DRAFT=0)
    return {**{"D_" + k: v for k, v in d.items()}, "D_WEIGHTS_MB": round(gb * 1024), "D_KV_KB": round(kv * 2 ** 20), "D_STATE_MB": round(state * 1024)}


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:                              # for the shell: eval "$(rl_model.py serve)"
        print(" ".join(f"{k}={v}" for k, v in serve_defaults(os.environ.get("RL_SERVE_MODEL")).items()))
        sys.exit(0)
    c = config()
    print(NAME if sys.argv[1:] == ["name"] else json.dumps({"model": MODEL, "serve": os.environ.get("RL_SERVE_MODEL") or MODEL, "name": NAME, "layers": c["num_hidden_layers"], "hidden": c["hidden_size"], "first_layer": first_layer()}))
