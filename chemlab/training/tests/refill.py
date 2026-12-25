"""The continuous refill of chemlab_sampler.py, without a graphics card:   $VERL_PY tests/refill.py
  plan     start_k = min(T_k - inflight_k, T_k + quota_k - inflight_k - finished_k), never negative
  feed     rows by kind in the order of the data, the other kind waits and goes first the next time, the end of the data
  refill   a step starts with 16 L4 + 8 other groups; each poll replaces finished ones; groups that were taken out are replaced
  select   exactly 8 L4 + 8 other, oldest first; a group that is too old still blocks the step
  cache    no new L4 group while a server's cache is fuller than 0.8; old or missing measurements -> no guard
  patch    patches/verl_kind_refill.patch is in, and its functions do what the sampler expects
"""
import ast, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["TRAINING_DIR"] = HERE
sys.path.insert(0, HERE)
import chemlab_sampler as CS
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataloader import DataLoaderExhausted

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("%-100s %s %s" % (name, "OK" if cond else "FAIL", extra))


P = "train"

# ---------------------------------------------------------------- plan_starts
check("plan: empty -> target", CS.plan_starts(16, 8, 0, 0) == 16)
check("plan: 3 finished of 16 in flight -> 3 new", CS.plan_starts(16, 8, 13, 3) == 3)
check("plan: backlog at quota -> only refill to target", CS.plan_starts(16, 8, 10, 8) == 6)
check("plan: registered cap target + quota", CS.plan_starts(16, 8, 10, 12) == 2 and CS.plan_starts(8, 8, 2, 16) == 0)
check("plan: over target -> 0 (never negative)", CS.plan_starts(16, 8, 20, 0) == 0)


# ---------------------------------------------------------------- feed
def pattern_rows(n, start=0):
    """the order of a data file: 4 L4, 4 other, ..."""
    return [{"i": i, "level": 4 if (i // 4) % 2 == 0 else 1 + i % 3} for i in range(start, start + n)]


class Src:
    def __init__(self, rows):
        self.rows, self.k = rows, 0

    def __call__(self):
        if self.k >= len(self.rows):
            raise DataLoaderExhausted
        self.k += 1
        return self.rows[self.k - 1]


src = Src(pattern_rows(64))
feed = CS.KindFeed(src, lambda r: r["level"])
a = feed.take("l4", 6)
check("feed: 6 L4 in dataset order, the 4 others passed over are stashed",
      [r["i"] for r in a] == [0, 1, 2, 3, 8, 9] and [r["i"] for r in feed.stash["other"]] == [4, 5, 6, 7])
b = feed.take("other", 5)
check("feed: others come from the stash first, then the source (order kept)", [r["i"] for r in b] == [4, 5, 6, 7, 12]
      and [r["i"] for r in feed.stash["l4"]] == [10, 11])
src2 = Src(pattern_rows(6))
f2 = CS.KindFeed(src2, lambda r: r["level"])
c = f2.take("l4", 10)
check("feed: source exhausted -> what exists, no exception", len(c) == 4 and f2.exhausted and len(f2.stash["other"]) == 2)


# ---------------------------------------------------------------- refill with a fake TransferQueue view
def make_rb(**extra):
    sk = {"l4_groups": 8, "fallback_factor": 2.0, "filter_groups_metric": "episode_return", "inflight_l4": 16,
          "inflight_other": 8}
    sk.update(extra)
    rb = CS.ChemlabTokenBudgetReplayBuffer(trainer_mode="colocate_async", trainer_config={}, max_off_policy_threshold=8,
                                           max_off_policy_strategy="wait", refill_fn=lambda n: n, sampler_kwargs=sk)
    rb._sync_metadata_from_transfer_queue = lambda: None      # the test edits the metadata directly
    return rb


class Rollout:
    """submit(rows) registers the rows as pending groups with fresh uids (what _chemlab_submit_rows does)."""

    def __init__(self):
        self.n, self.level, self.calls = 0, {}, []

    def __call__(self, rows):
        uids = []
        for r in rows:
            u = "g%04d" % self.n
            self.n += 1
            self.level[u] = r["level"]
            uids.append(u)
        self.calls.append(len(rows))
        return uids


def finish(rb, uid, level, rows=16, sl=1000):
    rb.pending_keys[P].discard(uid)
    rb.running_keys[P].discard(uid)
    rb.finished_keys[P].add(uid)
    for i in range(rows):
        rb.partitions[P]["%s_%d_0" % (uid, i)] = {"seq_len": sl, "status": "success", "chemlab_level": level}


def kinds(rb, uids, ro):
    return sum(1 for u in uids if ro.level[u] == 4), sum(1 for u in uids if ro.level[u] != 4)


rb = make_rb()
ro = Rollout()
check("refill on: refill_fn replaced by a no-op (topup replaces evicted groups)", rb.kind_refill_enabled
      and rb.refill_fn(3) == 0 and rb._refill_stats["training/sampler/evicted_replaced"] == 3)
rb.attach_feed(Src(pattern_rows(4000)), lambda r: r["level"], ro, 16)
m = rb.topup(P, 101, sync=True)
inflight = rb.pending_keys[P] | rb.running_keys[P]
check("step start: 16 L4 + 8 other in flight", kinds(rb, inflight, ro) == (16, 8) and m["training/sampler/inflight_l4"] == 16
      and m["training/sampler/inflight_other"] == 8, str(m))
check("step start: the 12 others read past while collecting 16 L4 are stashed (8 started, 4 left), not dropped",
      m["training/sampler/stash_other"] == 4 and m["training/sampler/stash_l4"] == 0)
# the step's wait loop: groups finish one by one; every poll (_has_enough_samples) refills the short kind
l4_inflight = sorted(u for u in inflight if ro.level[u] == 4)
oth_inflight = sorted(u for u in inflight if ro.level[u] != 4)
for u in oth_inflight[:5]:
    finish(rb, u, ro.level[u])
for u in l4_inflight[:3]:
    finish(rb, u, 4)
fin = rb.finished_keys[P] | rb.failure_keys[P]
ready = rb._has_enough_samples(101, P, 16, fin)
inflight = rb.pending_keys[P] | rb.running_keys[P]
check("poll: 3 L4 + 5 other finished -> not ready, 3 L4 + 5 other started within the step (16 + 8 in flight)",
      not ready and kinds(rb, inflight, ro) == (16, 8), str(kinds(rb, inflight, ro)))
check("poll: new groups carry the current step for staleness", all(rb.prompt_global_steps[P][u] == 101 for u in inflight))
# fast others pile up: registered others capped at target + quota = 16
for _ in range(4):
    for u in sorted(u for u in rb.pending_keys[P] if ro.level[u] != 4):
        finish(rb, u, ro.level[u])
    rb._has_enough_samples(101, P, 16, rb.finished_keys[P])
fin_o = sum(1 for u in rb.finished_keys[P] if ro.level[u] != 4)
inf_o = sum(1 for u in rb.pending_keys[P] if ro.level[u] != 4)
check("others: finished backlog + in flight <= 8 + 8 (no unbounded run-ahead)", fin_o + inf_o <= 16 and fin_o >= 8,
      "finished %d in flight %d" % (fin_o, inf_o))
# L4: 5 more finish -> 8 L4 finished -> ready; selection exactly 8 + 8
for u in sorted(u for u in rb.pending_keys[P] if ro.level[u] == 4)[:5]:
    finish(rb, u, 4)
fin = rb.finished_keys[P] | rb.failure_keys[P]
check("8 L4 + >= 8 other finished -> ready", rb._has_enough_samples(101, P, 16, fin))
ch, _, _ = rb._select_prompt_uids(P, fin, 16)
check("select: exactly 8 L4 + 8 other", kinds(rb, ch, ro) == (8, 8), str(kinds(rb, ch, ro)))
inflight = rb.pending_keys[P] | rb.running_keys[P]
# the step is ready, its update follows with the engines asleep -> no new group now (it would sit parked)
check("the step is ready -> the finished 8th L4 is NOT replaced now (deferred past the update)",
      sum(1 for u in inflight if ro.level[u] == 4) < 16 and rb._refill_stats["training/sampler/refill_deferred"] >= 1,
      str(sum(1 for u in inflight if ro.level[u] == 4)))
n_pre = ro.n
rb.topup(P, 101, sync=False)
check("at the start of a step with the mix finished: no new group either",
      ro.n == n_pre)
for u in ch:                                                   # the step took its batch; next step's first poll refills
    rb.finished_keys[P].discard(u)
    rb.prompt_global_steps[P].pop(u, None)
rb.topup(P, 102, sync=False)
inflight = rb.pending_keys[P] | rb.running_keys[P]
check("after the update (batch taken) L4 in flight back at 16", sum(1 for u in inflight if ro.level[u] == 4) == 16)
_, mt = (None, dict(rb._refill_stats))
check("metrics: started_l4 / started_other / inflight counted", mt["training/sampler/started_l4"] >= 24
      and mt["training/sampler/started_other"] >= 8, str({k: v for k, v in mt.items() if "started" in k}))

# oldest first within a kind: an old slow L4 group that finishes late is taken before younger fast ones
rb2 = make_rb()
ro2 = Rollout()
rb2.attach_feed(Src(pattern_rows(4000)), lambda r: r["level"], ro2, 16)
rb2.topup(P, 101, sync=True)
old = sorted(u for u in rb2.pending_keys[P] if ro2.level[u] == 4)
slow = old[0]                                              # registered at 101, still running
for u in old[1:9]:
    finish(rb2, u, 4)
for u in sorted(u for u in rb2.pending_keys[P] if ro2.level[u] != 4):
    finish(rb2, u, ro2.level[u])
ch, _, _ = rb2._select_prompt_uids(P, rb2.finished_keys[P], 16)
for u in ch:
    rb2.finished_keys[P].discard(u)
    rb2.prompt_global_steps[P].pop(u, None)
rb2._has_enough_samples(102, P, 16, rb2.finished_keys[P])        # step 102 refills with step-102 groups
young = sorted(u for u in rb2.pending_keys[P] if ro2.level[u] == 4 and rb2.prompt_global_steps[P][u] == 102)
for u in young[:7]:
    finish(rb2, u, 4)
finish(rb2, slow, 4)                                         # the slow step-101 group ends last
for u in sorted(u for u in rb2.pending_keys[P] if ro2.level[u] != 4):
    finish(rb2, u, ro2.level[u])
fin = rb2.finished_keys[P]
ch, _, _ = rb2._select_prompt_uids(P, fin, 16)
check("bias bound: the slow step-101 L4 group finishing after 7 step-102 ones is selected (oldest first)",
      slow in ch and kinds(rb2, ch, ro2) == (8, 8))
# wait@8: an in-flight group 8 versions old blocks the step, the refill still runs meanwhile
rb3 = make_rb()
ro3 = Rollout()
rb3.attach_feed(Src(pattern_rows(4000)), lambda r: r["level"], ro3, 16)
rb3.topup(P, 101, sync=True)
stale = sorted(u for u in rb3.pending_keys[P] if ro3.level[u] == 4)[0]
for u in sorted(u for u in rb3.pending_keys[P] if u != stale):
    finish(rb3, u, ro3.level[u])
n_before = ro3.n
check("wait@8: in-flight group from step 101 blocks step 108 although 15 L4 + 8 other are finished",
      not rb3._has_enough_samples(108, P, 16, rb3.finished_keys[P]))
check("wait@8: GPUs kept busy meanwhile (refill to the per-kind cap)", ro3.n > n_before, "started %d" % (ro3.n - n_before))
check("wait@8: step 107 (span 7) is ready", rb3._has_enough_samples(107, P, 16, rb3.finished_keys[P]))
# eviction: a flat group cleared by the parent -> replaced on the next poll
rb4 = make_rb()
ro4 = Rollout()
rb4.attach_feed(Src(pattern_rows(4000)), lambda r: r["level"], ro4, 16)
rb4.topup(P, 101, sync=True)
victim = sorted(u for u in rb4.pending_keys[P] if ro4.level[u] == 4)[0]
finish(rb4, victim, 4)
rb4._clear_groups = lambda pid, uids: [s[pid].difference_update(uids) for s in
                                       (rb4.pending_keys, rb4.running_keys, rb4.finished_keys, rb4.failure_keys)]
rb4._clear_groups(P, {victim})
rb4.refill_fn(1)
rb4._has_enough_samples(101, P, 16, set())
check("eviction: flat L4 group replaced by an L4 group on the next poll",
      sum(1 for u in rb4.pending_keys[P] if ro4.level[u] == 4) == 16)
# unknown kind (restored from a checkpoint before this buffer saw it) counts as L4
rb4.running_keys[P].add("restored")
rb4.prompt_global_steps[P]["restored"] = 100
c = rb4.kind_counts(P)
check("unknown-kind in-flight group counted as L4 (KV-conservative)", c["l4"][0] == 17
      and rb4._refill_stats["training/sampler/unknown_kind_groups"] == 1)

# ---------------------------------------------------------------- KV guard
tmpd = tempfile.mkdtemp()
try:
    mf = os.path.join(tmpd, "sglang_metrics.jsonl")
    now = time.time()
    pad = {"sglang:x{a=\"%d\"}" % i: 0.0 for i in range(300)}       # long lines like the poller's

    def line(t, port, u):
        m = dict(pad)
        m['sglang:token_usage{engine_type="unified",tp_rank="0"}'] = u
        return json.dumps({"t": t, "port": port, "m": m}) + "\n"
    with open(mf, "w") as f:
        for k in range(60):
            for port, u in ((1, 0.5), (2, 0.6), (3, 0.55), (4, 0.7)):
                f.write(line(now - 600 + 10 * k, port, u))
        f.write(line(now - 2, 1, 0.5) + line(now - 2, 2, 0.86) + line(now - 2, 3, 0.4) + line(now - 2, 4, 0.3))
    kv = CS.SglangKvUsage(mf)
    check("kv: newest token_usage, max over servers", abs((kv.usage() or 0) - 0.86) < 1e-9, str(kv.usage()))
    rb5 = make_rb(kv_guard_usage=0.8, kv_metrics_file=mf)
    ro5 = Rollout()
    rb5.attach_feed(Src(pattern_rows(4000)), lambda r: r["level"], ro5, 16)
    m5 = rb5.topup(P, 101, sync=True)
    check("kv > 0.8: no new L4 group, the 8 others still start", kinds(rb5, rb5.pending_keys[P], ro5) == (0, 8)
          and rb5._refill_stats["training/sampler/kv_guard_blocked"] == 16 and m5["training/sampler/kv_usage_at_refill"] > 0.8)
    with open(mf, "a") as f:
        f.write(line(now - 1, 2, 0.6))
    rb5._kv._t = -1e18
    rb5.topup(P, 101)
    check("kv back to 0.6 -> the 16 L4 start", kinds(rb5, rb5.pending_keys[P], ro5) == (16, 8))
    stale_kv = CS.SglangKvUsage(mf, clock=lambda: now + 3600)
    check("kv: stale metrics (> 60 s) -> None (guard off)", stale_kv.usage() is None)
    check("kv: missing file -> None", CS.SglangKvUsage(os.path.join(tmpd, "none.jsonl")).usage() is None
          and CS.SglangKvUsage("").usage() is None)
finally:
    shutil.rmtree(tmpd)

# ---------------------------------------------------------------- off without targets
rb6 = CS.ChemlabTokenBudgetReplayBuffer(trainer_mode="colocate_async", trainer_config={}, max_off_policy_threshold=8,
                                        max_off_policy_strategy="wait", refill_fn=lambda n: ("generic", n),
                                        sampler_kwargs={"l4_groups": 4, "filter_groups_metric": "episode_return"})
check("no inflight targets: refill off, generic refill_fn kept, topup no-op",
      not rb6.kind_refill_enabled and rb6.refill_fn(2) == ("generic", 2) and rb6.topup(P, 1) == {})

# ---------------------------------------------------------------- trainer patch
PATCH = os.path.join(HERE, "patches", "verl_kind_refill.patch")
import verl
VROOT = os.path.dirname(os.path.dirname(verl.__file__))
applied = subprocess.run(["patch", "-d", VROOT, "-p1", "-R", "--dry-run", "-s", "-f"], stdin=open(PATCH),
                         capture_output=True).returncode == 0
applies = subprocess.run(["patch", "-d", VROOT, "-p1", "--dry-run", "-s", "-f"], stdin=open(PATCH),
                         capture_output=True).returncode == 0
check("patch: verl_kind_refill.patch is in this veRL", applied or applies,
      "applied" if applied else "applies")
apply_sh = open(os.path.join(HERE, "patches", "apply.sh")).read()
check("patch: apply.sh applies it after verl_tq_level_tag.patch",
      apply_sh.index("verl_tq_level_tag.patch:V") < apply_sh.index("verl_kind_refill.patch:V"))
tmpd = tempfile.mkdtemp()
try:
    rel = "verl/trainer/ppo/v1/trainer_base.py"
    os.makedirs(os.path.join(tmpd, os.path.dirname(rel)))
    shutil.copy(os.path.join(VROOT, rel), os.path.join(tmpd, rel))
    if not applied:
        subprocess.run(["patch", "-d", tmpd, "-p1", "-s", "-f"], stdin=open(PATCH), check=True)
    src_txt = open(os.path.join(tmpd, rel)).read()
    tree = ast.parse(src_txt)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PPOTrainer")
    meths = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    check("patch: patched trainer_base parses; prepare_step uses kind_refill_enabled before the step-boundary top-up",
          "_chemlab_row_level" in fns and "_chemlab_submit_rows" in meths
          and src_txt.index("kind_refill_enabled") < src_txt.index("CHEMLAB_TARGET_INFLIGHT_GROUPS"))
    ns = {"tu": tu}
    exec(compile(ast.Module([fns["_chemlab_row_level"], meths["_chemlab_submit_rows"]], []), "patched", "exec"), ns)

    def row(level, uid):
        return tu.get_tensordict({"raw_prompt": np.array([[{"role": "user", "content": "x"}]], dtype=object),
                                  "extra_info": np.array([{"level": level, "tag": "t"}], dtype=object),
                                  "uid": np.array([uid], dtype=object), "dummy": torch.zeros(1, 2)})
    check("patch: _chemlab_row_level reads extra_info.level of a one-row TensorDict",
          ns["_chemlab_row_level"](row(4, "a")) == 4 and ns["_chemlab_row_level"](row(2, "b")) == 2
          and ns["_chemlab_row_level"]({}) == 0)

    class FakeTrainer:
        global_steps = 105

        def __init__(self):
            self.sent = []

        def _submit_batch_to_rollout(self, b):
            self.sent.append(b)
            return len(b)
    ft = FakeTrainer()
    uids = ns["_chemlab_submit_rows"](ft, [row(4, "u1"), row(1, "u2"), row(4, "u3")])
    check("patch: _chemlab_submit_rows concatenates rows, stamps global_steps, returns their uids",
          uids == ["u1", "u2", "u3"] and len(ft.sent) == 1 and len(ft.sent[0]) == 3 and ft.sent[0]["global_steps"] == 105)
finally:
    shutil.rmtree(tmpd)

print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
