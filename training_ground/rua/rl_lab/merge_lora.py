"""Merge a PEFT LoRA adapter into the original Qwen3.5-9B safetensors shards, key by key (W += alpha/r * B @ A, in fp32, back
to bf16).  Every other tensor (vision tower, MTP head, norms) and every config/tokenizer file is copied unchanged, so SGLang loads
the result exactly like the base checkpoint.  Writes MERGED_OK last (serve_policy.sh only reuses a folder that has it).

  python merge_lora.py --adapter DIR/adapter --out MERGED_DIR [--base MODEL_DIR]
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--base", default=os.environ.get("RL_MODEL"), required=not os.environ.get("RL_MODEL"))
ap.add_argument("--out", required=True)
a = ap.parse_args()

t0 = time.time()
cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
assert not cfg.get("use_rslora") and not cfg.get("use_dora"), "only plain LoRA"
scale = cfg["lora_alpha"] / cfg["r"]
ad = load_file(os.path.join(a.adapter, "adapter_model.safetensors"))
pairs = {}
for k, v in ad.items():
    assert k.startswith("base_model.model."), k
    name, part = k[len("base_model.model."):].rsplit(".lora_", 1)
    pairs.setdefault(name + ".weight", {})[part.split(".")[0]] = v
tmp = a.out + ".tmp"
shutil.rmtree(tmp, ignore_errors=True)
os.makedirs(tmp)
idx = json.load(open(os.path.join(a.base, "model.safetensors.index.json")))
done = set()
for shard in sorted(set(idx["weight_map"].values())):
    sd = load_file(os.path.join(a.base, shard))
    for key in list(sd):
        if key in pairs:
            A, B = pairs[key]["A"].float(), pairs[key]["B"].float()
            W = sd[key]
            sd[key] = (W.float() + scale * (B @ A)).to(W.dtype)
            done.add(key)
    save_file(sd, os.path.join(tmp, shard), metadata={"format": "pt"})
    del sd
missing = set(pairs) - done
assert not missing, f"adapter keys not found in the base checkpoint: {sorted(missing)[:5]}"
for f in os.listdir(a.base):
    if not f.endswith(".safetensors") and os.path.isfile(os.path.join(a.base, f)):
        shutil.copy2(os.path.join(a.base, f), tmp)
json.dump({"adapter": os.path.abspath(a.adapter), "scale": scale, "n_merged": len(done), "seconds": time.time() - t0},
          open(os.path.join(tmp, "MERGED_OK"), "w"))
shutil.rmtree(a.out, ignore_errors=True)
os.rename(tmp, a.out)
print(f"merged {len(done)} matrices (scale {scale}) in {time.time() - t0:.1f} s -> {a.out}")
