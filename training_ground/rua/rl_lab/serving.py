"""serving.py - which policy the rollout servers answer with, and the proof that it is the trained one.

    serving.py zero  OUT/it_0000                            an adapter that changes nothing (B = 0): a server starts with it, so that others can be loaded
    serving.py load  URL[,URL] RUN/it_0008 [--keep 2]       hot: the new adapter beside the running ones; older than the newest --keep go
    serving.py check URL[,URL] RUN/it_0008                  does the server compute what the trainer computed?  (RUN/it_0008/probe.json)
    serving.py show  URL[,URL]

SGLang serves the adapters beside the base weights (server started with --enable-lora, see serve_policy.sh).  A request names its adapter
and keeps it to its last token; a new name can be asked for only when its weights are complete on the card, and an old one is taken away
only when its last request has ended - so simulators, drivers and requests in flight never notice a swap (measured: about 1 s).
A policy is not loaded into the server of ANOTHER run whose training runs (not_anothers): it would throw that run's policies out.  On purpose: RL_SERVER_OF=THAT_RUN.
The probe: train_ppo.py leaves the log-probs of a few token sequences under the final weights and under the ones before the update; the
server computes them again.  bf16 noise between the two programs is 0.015 - 0.03 per token."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rl_model import MODEL, NAME  # noqa: E402

IT = re.compile(r"it_(\d+)$")


def host(url):
    return url.rstrip("/").removesuffix("/v1")


def call(url, path, body=None, timeout=300):
    req = urllib.request.Request(host(url) + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{path}: HTTP {exc.code} {exc.read()[:300].decode(errors='replace')}") from exc
    return json.loads(raw) if raw else {}


def folders(url):
    """{name: folder of the update it was loaded from} of the loaded adapters, oldest first."""
    have = {m["id"]: (m.get("root") or "").removesuffix("/adapter_srv") for m in call(url, "/v1/models", timeout=10)["data"] if m.get("parent")}
    return dict(sorted(have.items(), key=lambda x: int(IT.search(x[0]).group(1)) if IT.search(x[0]) else -1))


def adapters(url):
    """names of the loaded adapters, oldest first."""
    return list(folders(url))


def right_model(url):
    """Ends the program when the server serves another model than the one that is trained: waiting would not help."""
    have = [m["id"] for m in call(url, "/v1/models", timeout=10)["data"] if not m.get("parent")]
    if have and have != [NAME]:
        raise SystemExit(f"{host(url)} serves {have}, this run trains {NAME} (RL_MODEL)")


def whose(url):
    """The run folder this machine's server on that port was started for (serve_policy.sh: its RL_CKPT), or None."""
    m = re.fullmatch(r"https?://(?:127\.0\.0\.1|localhost):(\d+)", host(url))
    for d in os.listdir("/proc") if m else ():
        if d.isdigit():
            try:
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    cmd = f.read().split(b"\0")
                if b"sglang.launch_server" in cmd and cmd[cmd.index(b"--port") + 1] == m[1].encode():
                    with open(f"/proc/{d}/environ", "rb") as f:
                        return next((os.path.realpath(x[8:].decode()) for x in f.read().split(b"\0") if x.startswith(b"RL_CKPT=")), None)
            except (OSError, ValueError, IndexError):
                continue
    return None


def trains(run):
    """Does the loop of this run folder live, or the shell that starts it again?"""
    for file, name in (("loop.pid", "loop.py"), ("keep.pid", "keep_loop.sh")):
        try:
            with open(os.path.join(run, file)) as f, open(f"/proc/{int(f.read())}/cmdline", "rb") as c:
                words = c.read().decode(errors="replace").split("\0")
        except (OSError, ValueError):
            continue
        if any(w.endswith(name) for w in words) and any(w.startswith("/") and os.path.realpath(w) == run for w in words):
            return True
    return False


def not_anothers(url, folder):
    """Ends the program before a policy goes into the server of another run that is training.  The run that loads: RL_CKPT, or the run the policy lies in; RL_SERVER_OF names the server's on purpose."""
    run = whose(url)
    mine = {os.path.realpath(x) for x in (os.environ.get("RL_CKPT"), os.environ.get("RL_SERVER_OF"), os.path.dirname(folder)) if x}
    if run and run not in mine and trains(run):
        raise SystemExit(f"{host(url)} is the policy server of {run}, which is training: {folder} is not loaded there, it would throw that run's policies out")


class Stuck(RuntimeError):
    """The server will take no adapter any more, however often it is asked: only a new start helps."""


PATIENCE_S = float(os.environ.get("RL_UNLOAD_S") or 90)


def unload(url, name):
    """Ends when the last request that names the adapter has ended (a reply takes seconds).  SGLang counts a request before it reads its
    pictures and never takes that back when they cannot be read (HTTP 500): the unload then waits for ever and holds the lock every later
    load needs (run2, 12-22 20:27: the training stood still for nine minutes)."""
    try:
        r = call(url, "/unload_lora_adapter", {"lora_name": name}, timeout=PATIENCE_S)
    except TimeoutError as exc:
        raise Stuck(f"{host(url)} does not let go of {name} within {PATIENCE_S:.0f} s (requests that ended with HTTP 500 count as its users for ever)") from exc
    if not r.get("success"):
        raise RuntimeError(f"unload {name}: {r}")


def pin(url, folder):
    """An older policy beside the current one, for the tries that compare (loop.py --frozen-share); nothing is taken away for it.  -> seconds, None when it is there."""
    folder = os.path.abspath(folder)
    not_anothers(url, folder)
    name, have, t0 = os.path.basename(folder), folders(url), time.time()
    if have.get(name) == folder:
        return None
    if name in have:                                        # another run's under the same name
        unload(url, name)
    r = call(url, "/load_lora_adapter", {"lora_name": name, "lora_path": os.path.join(folder, "adapter_srv")}, timeout=PATIENCE_S)
    if not r.get("success"):
        raise RuntimeError(f"load {name}: {r}")
    return round(time.time() - t0, 2)


def load(url, folder, keep=2, pinned=()):
    """folder: RUN/it_0008 (with adapter_srv/); its last part is the adapter's name; pinned: names that stay beside the newest keep.  -> seconds"""
    folder = os.path.abspath(folder)
    name, src = os.path.basename(folder), os.path.join(folder, "adapter_srv")
    if not IT.fullmatch(name) or not os.path.isfile(os.path.join(src, "adapter_model.safetensors")):
        raise RuntimeError(f"{folder}: not a finished update (it_<number>/adapter_srv)")
    not_anothers(url, folder)
    right_model(url)
    t0 = time.time()
    have = adapters(url)
    if name in have:                                        # a repeated update (after a crash) under the same name
        unload(url, name)
        have.remove(name)
    # an adapter newer than this one would stay the policy (going back to the last good one): it goes first
    for n in [n for n in have if int(IT.search(n).group(1)) > int(IT.search(name).group(1))]:
        unload(url, n)
        have.remove(n)
    have = [n for n in have if n not in pinned]
    while len(have) >= max(1, keep):                        # room first: the server's slots are few
        unload(url, have.pop(0))
    try:                                                    # about a second; it hangs only behind an unload that never ends
        r = call(url, "/load_lora_adapter", {"lora_name": name, "lora_path": src}, timeout=PATIENCE_S)
    except TimeoutError as exc:
        raise Stuck(f"{host(url)} did not take {name} within {PATIENCE_S:.0f} s") from exc
    if not r.get("success"):
        raise RuntimeError(f"load {name}: {r}")
    if adapters(url)[-1] != name:
        raise RuntimeError(f"{name} is loaded but not the newest: {adapters(url)}")
    return round(time.time() - t0, 2)


def score(url, name, seqs):
    """log-prob of every token from `start` on, of each sequence, under adapter `name`.  (Temperature 1 like the rollouts: a batch of mixed
    sampling settings takes another path in the server, whose first use compiled kernels for 83 s while everybody waited.)"""
    out = []
    for s in seqs:
        r = call(url, "/generate", {"input_ids": s["ids"], "sampling_params": {"max_new_tokens": 1, "temperature": 1.0}, "return_logprob": True,
                                    "logprob_start_len": s["start"] - 1, "lora_path": name, "stream": False})      # - 1: the first one asked for comes back empty
        lp = [x[0] for x in r["meta_info"]["input_token_logprobs"]][-(len(s["ids"]) - s["start"]):]
        if any(x is None for x in lp):
            raise RuntimeError(f"{host(url)}: no log-prob for {sum(x is None for x in lp)} of {len(lp)} tokens")
        out.append(lp)
    return out


def compare(served, probe, before=None):
    """The server's log-probs under the new adapter (served) and, when it is still loaded, under the one the update started from (before),
    against the trainer's.  `tells`: the update moved the log-probs by more than the noise between two programs, so that this check can
    tell the new weights from the old ones; then the server must have moved WITH the trainer (slope 1 = the same change, 0 = none)."""
    a, b, c = [np.array([x for q in part for x in q], dtype=np.float64) for part in (served, [s["new"] for s in probe["seqs"]], [s["old"] for s in probe["seqs"]])]
    moved = b - c
    # without `before` the trainer's own old values serve as the start: its noise is then in both changes, and no change looks like a slope of 0.5
    here = a - (c if before is None else np.array([x for q in before for x in q], dtype=np.float64))
    r = {"tokens": len(a), "to_trained": round(float(np.abs(a - b).mean()), 4), "to_previous": round(float(np.abs(a - c).mean()), 4), "update_moved": round(float(np.abs(moved).mean()), 4),
         "slope": round(float(here @ moved / max(1e-12, moved @ moved)), 3)}
    r["tells"] = r["update_moved"] >= 0.04
    r["ok"] = r["to_trained"] <= 0.06 and (not r["tells"] or (0.5 <= r["slope"] <= 1.5 and r["to_trained"] < r["to_previous"]))
    return r


def check(url, folder):
    folder = os.path.abspath(folder)
    probe, have = json.load(open(os.path.join(folder, "probe.json"))), adapters(url)
    before = score(url, probe["from"], probe["seqs"]) if probe.get("from") in have else None
    return compare(score(url, os.path.basename(folder), probe["seqs"]), probe, before)


def zero(out, rank=32, alpha=64):
    """An adapter with B = 0 for every matrix the trainer trains, in the server's format."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForImageTextToText

    import server_adapter
    import tree_lm as M
    with torch.device("meta"):
        hf = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(MODEL))
    t = {}
    for name, m in hf.named_modules():
        if isinstance(m, torch.nn.Linear) and re.fullmatch(M.TARGETS, name):
            t[f"base_model.model.{name}.lora_A.weight"] = torch.zeros(rank, m.in_features)
            t[f"base_model.model.{name}.lora_B.weight"] = torch.zeros(m.out_features, rank)
    out, done = f"{out}.{os.getpid()}", out                 # finished or not there at all: two servers may start at the same time
    d = os.path.join(out, "adapter")
    os.makedirs(d, exist_ok=True)
    save_file(t, os.path.join(d, "adapter_model.safetensors"), metadata={"format": "pt"})
    json.dump(M.peft_config(rank, alpha), open(os.path.join(d, "adapter_config.json"), "w"), indent=1)
    server_adapter.export(d, os.path.join(out, "adapter_srv"))
    try:
        os.rename(out, done)
    except OSError:                                         # the other one was first
        shutil.rmtree(out)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("zero", "load", "check", "show"))
    ap.add_argument("what", nargs="+")
    ap.add_argument("--keep", type=int, default=2)
    a = ap.parse_args()
    if a.mode == "zero":
        print(zero(a.what[0]))
        return 0
    bad = 0
    for url in a.what[0].split(","):
        if a.mode == "show":
            print(url, adapters(url))
        elif a.mode == "load":
            print(f"{url}: {os.path.basename(os.path.abspath(a.what[1]))} loaded in {load(url, a.what[1], a.keep)} s, now {adapters(url)}")
        else:
            r = check(url, a.what[1])
            bad += not r["ok"]
            print(url, json.dumps(r))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    sys.exit(main())
