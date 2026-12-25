"""server_adapter.py - a PEFT LoRA adapter of the trained model (train_ppo.py) in the form SGLang's own LoRA serving reads.

    python server_adapter.py --adapter DIR/adapter --out DIR/adapter_srv

SGLang serves the adapter beside the base weights (hot load, no merge, nothing rounded into the bf16 weights, requests in flight
stay on the adapter they started with).  Its loader knows every projection of this model under the Hugging Face name except the
linear-attention input: it wants the four slices q, k, v, z of `in_proj_qkvz` as separate matrices (sglang/srt/lora/lora.py,
_normalize_in_proj_qkvz), the checkpoint has `in_proj_qkv` + `in_proj_z`.  One LoRA pair on `in_proj_qkv` is the same map as three
pairs that share A and hold the rows of B, so the conversion is exact.  `target_modules` becomes a list of names (PEFT keeps the
regular expression)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rl_model import MODEL  # noqa: E402

TARGETS_SERVER = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkvz", "out_proj", "gate_proj", "up_proj", "down_proj"]


def slices(config_file=os.path.join(MODEL, "config.json")):
    t = json.load(open(config_file))
    t = t.get("text_config") or t
    k = t["linear_key_head_dim"] * t["linear_num_key_heads"]
    return k, k, t["linear_value_head_dim"] * t["linear_num_value_heads"]


def convert(tensors, qkv):
    out = {}
    for name, w in tensors.items():
        if ".in_proj_qkv." not in name:
            out[name] = w.contiguous()
            continue
        parts = w.split(list(qkv), 0) if ".lora_B." in name else (w, w, w)
        for slot, part in zip("qkv", parts):
            out[name.replace(".in_proj_qkv.", f".in_proj_{slot}.")] = part.clone().contiguous()
    return out


def export(adapter, out, config_file=os.path.join(MODEL, "config.json")):
    from safetensors.torch import load_file, save_file
    t0 = time.time()
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        raise SystemExit("only plain LoRA")
    tmp = f"{out}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    save_file(convert(load_file(os.path.join(adapter, "adapter_model.safetensors")), slices(config_file)),
              os.path.join(tmp, "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg["target_modules"] = TARGETS_SERVER
    json.dump(cfg, open(os.path.join(tmp, "adapter_config.json"), "w"), indent=1)
    shutil.rmtree(out, ignore_errors=True)
    os.rename(tmp, out)
    return round(time.time() - t0, 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(f"server adapter in {export(a.adapter, a.out)} s -> {a.out}")
