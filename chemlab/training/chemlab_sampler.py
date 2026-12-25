"""Which finished episodes a training step takes, and when new ones start (a custom sampler for veRL's colocate_async trainer).

A group is the set of episodes of one task (GRPO compares them with each other).  Groups differ a lot in size and length: an L1
group is short, an L4 group can run for an hour.  Everything of veRL's ReplayBufferAsync is kept (bookkeeping in the
TransferQueue, eviction of groups without spread, waiting for old groups); this class changes two decisions.

Fixed mix (`l4_groups: K` > 0, used by configs/train.yaml): every step takes exactly K groups of L4 tasks and
train_batch_size - K others, the oldest first within each kind.  A row's level comes with it (patches/verl_tq_level_tag.patch).
When `fallback_factor` x train_batch_size groups are finished and the mix still cannot be met, the oldest train_batch_size go in.

Continuous refill (`inflight_l4: T4, inflight_other: To`, both > 0): without it, new groups start only between steps, the number
in flight falls during a step, and the step waits for the slowest few with idle cards.  With it, on every poll of the
waiting loop and at the start of a step, groups of the kind that is short are started:
    start_k = min(T_k - inflight_k, T_k + quota_k - inflight_k - finished_k)      (quota_4 = l4_groups, quota_o = batch - l4)
so T_k groups of kind k are in flight and at most T_k + quota_k are registered.  Rows come in the order of the data file; a row of
the other kind waits in a stash and goes first the next time.  No new L4 group starts while the fullest SGLang server uses
more than `kv_guard_usage` of its cache (read from `kv_metrics_file`, written by sglang_metrics_poll.py).  A slow group is
trained in a later step and never dropped (off-policy `wait`).  Trainer side: patches/verl_kind_refill.patch.
`defer_when_ready` (default on): no new group while the step has all it needs, because the step goes straight to the update, the
servers sleep, and a group started now would only wait and time out.

Token budget (`token_budget` > 0 without `l4_groups`): a step may start once the finished groups hold that many tokens or
train_batch_size groups are finished; it takes whole groups, oldest first, up to the budget and at most `max_groups_factor` x
train_batch_size of them.  The rest is trained a step later.  `token_budget: 0` alone is veRL's own sampler.

Nothing is dropped or cut here, and reward, advantage and loss are not touched.  A custom sampler gets no
filter_groups_metric or poll_interval from the trainer: give both in sampler_kwargs.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict, deque

from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync

try:
    from verl.utils.dataset.dataloader import DataLoaderExhausted
except Exception:  # noqa: BLE001
    class DataLoaderExhausted(Exception):
        pass

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class ChemlabTokenBudgetReplayBuffer(ReplayBufferAsync):
    def __init__(self, *, sampler_kwargs=None, **kwargs):
        sk = dict(sampler_kwargs or {})
        self.token_budget = int(float(sk.get("token_budget", 0) or 0))
        self.max_groups_factor = float(sk.get("max_groups_factor", 2.0) or 2.0)
        self.l4_groups = int(sk.get("l4_groups", 0) or 0)
        self.fallback_factor = float(sk.get("fallback_factor", 2.0) or 2.0)
        kwargs.setdefault("filter_groups_metric", sk.get("filter_groups_metric") or None)
        kwargs.setdefault("poll_interval", float(sk.get("poll_interval", 2.0) or 2.0))
        super().__init__(sampler_kwargs=sampler_kwargs, **kwargs)
        self._last_stats: dict = {}
        # continuous refill (targets per kind); off unless both targets > 0 and l4_groups > 0
        self.inflight_l4 = int(sk.get("inflight_l4", 0) or 0)
        self.inflight_other = int(sk.get("inflight_other", 0) or 0)
        self.kind_refill_enabled = self.l4_groups > 0 and self.inflight_l4 > 0 and self.inflight_other > 0
        self.kv_guard_usage = float(sk.get("kv_guard_usage", 0) or 0)
        self.defer_when_ready = bool(sk.get("defer_when_ready", True))   # see topup
        self._kv = SglangKvUsage(str(sk.get("kv_metrics_file", "") or "")) if self.kv_guard_usage > 0 else None
        self._feed = None
        self._submit = None
        self._uid_kind: dict[str, str] = {}
        self._refill_stats: dict = defaultdict(float)
        if self.kind_refill_enabled:
            self._generic_refill_fn = self.refill_fn
            self.refill_fn = self._refill_noop     # evicted (flat / failed) groups are replaced by topup on the next poll
            logger.info("[ChemlabTokenBudgetReplayBuffer] continuous refill: %d L4 + %d other in flight, KV guard %s (%s)",
                        self.inflight_l4, self.inflight_other, self.kv_guard_usage, sk.get("kv_metrics_file"))
        logger.info("[ChemlabTokenBudgetReplayBuffer] token_budget=%s max_groups_factor=%s filter_groups_metric=%s "
                    "off-policy %s/%s", self.token_budget, self.max_groups_factor, self.filter_groups_metric,
                    self.max_off_policy_threshold, self.max_off_policy_strategy)

    # ---------------------------------------------------------------- helpers
    def _group_tokens(self, partition_id: str, uids) -> tuple[dict, dict]:
        uids = set(uids)
        tokens, rows = defaultdict(int), defaultdict(int)
        for key, tag in self.partitions[partition_id].items():
            uid = key.split("_")[0]
            if uid in uids:
                tokens[uid] += int(tag.get("seq_len", 0) or 0)
                rows[uid] += 1
        return tokens, rows

    def _active(self, partition_id: str) -> bool:
        return (bool(self.token_budget) or self.l4_groups > 0) and partition_id != "val"

    def _levels(self, partition_id: str, uids) -> dict:
        uids, out = set(uids), {}
        for key, tag in self.partitions[partition_id].items():
            uid = key.split("_")[0]
            if uid in uids and uid not in out:
                out[uid] = int(tag.get("chemlab_level", 0) or 0)
        return out

    def _composition(self, partition_id, sampleable_keys, batch_size):
        """(chosen uids or None, fallback) of the fixed mix, oldest first within each kind."""
        pgs = self.prompt_global_steps[partition_id]
        ordered = sorted(sampleable_keys, key=lambda k: (pgs.get(k, 0), k))
        lv = self._levels(partition_id, ordered)
        k4 = min(self.l4_groups, batch_size)
        l4 = [u for u in ordered if lv.get(u) == 4][:k4]
        other = [u for u in ordered if lv.get(u) != 4][: batch_size - k4]
        if len(l4) == k4 and len(other) == batch_size - k4:
            return l4 + other, False
        if len(ordered) >= max(batch_size, int(self.fallback_factor * batch_size)):
            return ordered[:batch_size], True
        return None, False

    # ---------------------------------------------------------------- continuous refill
    def _refill_noop(self, n: int) -> int:
        self._refill_stats["training/sampler/evicted_replaced"] += float(n)
        return 0

    def attach_feed(self, fetch_row, level_of_row, submit, batch_size: int) -> None:
        """Trainer hooks (verl_kind_refill.patch): fetch_row() -> one dataset row (raises DataLoaderExhausted at the end),
        level_of_row(row) -> int, submit(rows) -> list of the registered uids (registers + dispatches them)."""
        self.train_batch_size = int(batch_size)
        if self._feed is None:
            self._feed = KindFeed(fetch_row, level_of_row)
        self._submit = submit

    def _kind_of_uid(self, partition_id: str, uid: str, levels: dict) -> str:
        k = self._uid_kind.get(uid)
        if k is None and uid in levels:
            k = kind_of_level(levels[uid])
            self._uid_kind[uid] = k
        return k or "unknown"

    def kind_counts(self, partition_id: str) -> dict:
        """{kind: (inflight, finished)} for kind in l4 / other; an in-flight group of unknown kind (registered before
        this buffer saw it, no finished row yet) counts as L4, the KV-conservative choice."""
        inflight = self.pending_keys[partition_id] | self.running_keys[partition_id]
        finished = self.finished_keys[partition_id] | self.failure_keys[partition_id]
        levels = self._levels(partition_id, inflight | finished)
        out = {"l4": [0, 0], "other": [0, 0]}
        unknown = 0
        for i, uids in enumerate((inflight, finished)):
            for u in uids:
                k = self._kind_of_uid(partition_id, u, levels)
                if k == "unknown":
                    unknown += 1
                    k = "l4"
                out[k][i] += 1
        self._refill_stats["training/sampler/unknown_kind_groups"] = float(unknown)
        return {k: tuple(v) for k, v in out.items()}

    def _wait_blocked(self, partition_id: str, global_steps: int) -> bool:
        """True while the off-policy `wait` guard holds the step (an in-flight group that many versions old): the step
        does not start its update, so the engines stay awake and the refill keeps running."""
        if self.max_off_policy_threshold is None or self.max_off_policy_strategy != "wait":
            return False
        pgs = self.prompt_global_steps[partition_id]
        return any(global_steps - pgs.get(k, global_steps) + 1 >= self.max_off_policy_threshold
                   for k in self.pending_keys[partition_id] | self.running_keys[partition_id])

    def topup(self, partition_id: str, global_steps: int, sync: bool = False) -> dict:
        """Start the groups each kind is short of (see the module doc).  Returns this call's metrics."""
        if not (self.kind_refill_enabled and partition_id == "train" and self._feed is not None and self._submit):
            return {}
        if sync:
            self._sync_metadata_from_transfer_queue()
        counts = self.kind_counts(partition_id)
        quota = {"l4": self.l4_groups, "other": max(0, int(self.train_batch_size) - self.l4_groups)}
        target = {"l4": self.inflight_l4, "other": self.inflight_other}
        want = {k: plan_starts(target[k], quota[k], *counts[k]) for k in ("l4", "other")}
        if (self.defer_when_ready and any(want.values()) and all(counts[k][1] >= quota[k] for k in ("l4", "other"))
                and not self._wait_blocked(partition_id, global_steps)):
            # this step has all it needs: it goes straight to the update and the engines sleep for it (many minutes); a group
            # started now would only sit parked and time out.  Start them after the update (next prepare_step / poll).
            self._refill_stats["training/sampler/refill_deferred"] += float(sum(want.values()))
            want = {"l4": 0, "other": 0}
        usage = self._kv.usage() if self._kv is not None else None
        if want["l4"] and usage is not None and usage > self.kv_guard_usage:
            self._refill_stats["training/sampler/kv_guard_blocked"] += float(want["l4"])
            want["l4"] = 0
        started = {}
        for kind in ("l4", "other"):
            rows = self._feed.take(kind, want[kind]) if want[kind] else []
            uids = list(self._submit(rows)) if rows else []
            for u in uids:
                u = str(u)
                self._uid_kind[u] = kind
                self.pending_keys[partition_id].add(u)          # counted until the next metadata sync sees it
                self.prompt_global_steps[partition_id][u] = global_steps
            started[kind] = len(uids)
            self._refill_stats["training/sampler/started_%s" % kind] += float(len(uids))
        live = self.pending_keys[partition_id] | self.running_keys[partition_id] | self.finished_keys[partition_id] \
            | self.failure_keys[partition_id]
        for u in [u for u in self._uid_kind if u not in live]:
            del self._uid_kind[u]                                # trained / evicted
        m = {"training/sampler/inflight_l4": float(counts["l4"][0] + started["l4"]),
             "training/sampler/inflight_other": float(counts["other"][0] + started["other"]),
             "training/sampler/stash_l4": float(len(self._feed.stash["l4"])),
             "training/sampler/stash_other": float(len(self._feed.stash["other"]))}
        if usage is not None:
            m["training/sampler/kv_usage_at_refill"] = usage
        self._refill_stats.update(m)
        return m

    # ---------------------------------------------------------------- overrides
    def _has_enough_samples(self, global_steps, partition_id, batch_size, sampleable_keys) -> bool:
        if not self._active(partition_id):
            return super()._has_enough_samples(global_steps, partition_id, batch_size, sampleable_keys)
        if self.kind_refill_enabled:        # every poll of the wait loop: keep the kind targets in flight
            self.topup(partition_id, global_steps)
        if self.l4_groups > 0:              # fixed mix (the parent keeps the `wait` guard)
            if not super()._has_enough_samples(global_steps, partition_id, batch_size, sampleable_keys):
                return False
            return self._composition(partition_id, sampleable_keys, batch_size)[0] is not None
        if super()._has_enough_samples(global_steps, partition_id, batch_size, sampleable_keys):
            return True                     # >= batch_size groups finished (and no in-flight group at the `wait` limit)
        # the parent returned False: either too few groups, or the off-policy `wait` guard; keep the guard
        if self.max_off_policy_threshold is not None and self.max_off_policy_strategy == "wait":
            for key in self.pending_keys[partition_id] | self.running_keys[partition_id]:
                if global_steps - self.prompt_global_steps[partition_id][key] + 1 >= self.max_off_policy_threshold:
                    return False
        if not sampleable_keys:
            return False
        tokens, _ = self._group_tokens(partition_id, sampleable_keys)
        return sum(tokens.values()) >= self.token_budget

    def _select_prompt_uids(self, partition_id, sampleable_keys, batch_size):
        if not self._active(partition_id):
            return super()._select_prompt_uids(partition_id, sampleable_keys, batch_size)
        pgs = dict(self.prompt_global_steps[partition_id])
        partition_snapshot = dict(self.partitions[partition_id])
        ordered = sorted(sampleable_keys, key=lambda k: (pgs.get(k, 0), k))
        tokens, rows = self._group_tokens(partition_id, ordered)
        fallback = False
        if self.l4_groups > 0:
            chosen, fallback = self._composition(partition_id, sampleable_keys, batch_size)
            chosen = chosen or ordered[:batch_size]
            total, skipped = sum(tokens[u] for u in chosen), 0
        else:
            chosen, total, skipped = select_by_budget(ordered, tokens, self.token_budget,
                                                      max(batch_size, int(batch_size * self.max_groups_factor)))
        inflight = len(self.pending_keys[partition_id] | self.running_keys[partition_id])
        self._last_stats = {
            "training/sampler/groups": float(len(chosen)),
            "training/sampler/rows": float(sum(rows[u] for u in chosen)),
            "training/sampler/tokens_M": total / 1e6,
            "training/sampler/budget_M": self.token_budget / 1e6,
            "training/sampler/skipped_groups": float(skipped),
            "training/sampler/backlog_groups": float(len(ordered) - len(chosen)),
            "training/sampler/inflight_groups": float(inflight),
            "training/sampler/max_group_tokens_M": max((tokens[u] for u in chosen), default=0) / 1e6,
        }
        if self.l4_groups > 0:
            lv = self._levels(partition_id, chosen)
            self._last_stats.update({"training/sampler/l4_groups": float(sum(1 for u in chosen if lv.get(u) == 4)),
                                     "training/sampler/composition_fallback": float(fallback)})
        return chosen, partition_snapshot, pgs

    def sample(self, global_steps: int, partition_id: str, batch_size: int):
        self._last_stats = {}
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        if self._active(partition_id):
            metrics = dict(metrics)
            metrics.update(self._last_stats)
            if self.kind_refill_enabled:
                metrics.update(self._refill_stats)
                self._refill_stats = defaultdict(float)
        return batch, metrics


def kind_of_level(level) -> str:
    return "l4" if int(level or 0) == 4 else "other"


def plan_starts(target: int, quota: int, inflight: int, finished: int) -> int:
    """New groups of one kind to start: up to `target` in flight, at most target + quota registered (in flight + finished
    but not yet trained), never negative."""
    return max(0, min(target - inflight, target + quota - inflight - finished))


class KindFeed:
    """Dataset rows by kind, in dataset order within each kind; rows of the other kind wait in a stash."""

    def __init__(self, fetch_row, level_of_row, max_scan: int = 256):
        self.fetch_row, self.level_of_row, self.max_scan = fetch_row, level_of_row, max_scan
        self.stash = {"l4": deque(), "other": deque()}
        self.exhausted = False

    def take(self, kind: str, n: int) -> list:
        out = []
        while self.stash[kind] and len(out) < n:
            out.append(self.stash[kind].popleft())
        scanned = 0
        while len(out) < n and not self.exhausted and scanned < self.max_scan:
            try:
                row = self.fetch_row()
            except DataLoaderExhausted:
                self.exhausted = True
                break
            scanned += 1
            k = kind_of_level(self.level_of_row(row))
            (out if k == kind else self.stash[k]).append(row)
        return out


class SglangKvUsage:
    """Newest SGLang token_usage (max over servers) from sglang_metrics_poll.py's JSONL; None when missing / stale."""

    def __init__(self, path: str, max_age_s: float = 60.0, min_interval_s: float = 5.0, tail_bytes: int = 512 * 1024,
                 clock=time.time):
        self.path, self.max_age_s, self.min_interval_s, self.tail_bytes, self.clock = (
            path, max_age_s, min_interval_s, tail_bytes, clock)
        self._t, self._v = -1e18, None

    def usage(self):
        now = self.clock()
        if now - self._t < self.min_interval_s:
            return self._v
        self._t, self._v = now, None
        if not self.path:
            return None
        try:
            with open(self.path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - self.tail_bytes))
                lines = f.read().split(b"\n")
        except OSError:
            return None
        if len(lines) > 1 and size > self.tail_bytes:
            lines = lines[1:]                                    # the first one is cut
        newest = {}
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            u = [v for k, v in (r.get("m") or {}).items() if k == "sglang:token_usage" or k.startswith("sglang:token_usage{")]
            if u and r.get("t", 0) >= newest.get(r.get("port"), (0, 0))[0]:
                newest[r.get("port")] = (float(r.get("t", 0)), max(u))
        fresh = [u for t, u in newest.values() if now - t <= self.max_age_s]
        self._v = max(fresh) if fresh else None
        return self._v


def select_by_budget(ordered_uids, tokens: dict, budget: int, max_groups: int):
    """Oldest-first whole groups under a token budget.  Returns (chosen uids, their tokens, #skipped for size)."""
    chosen, total, skipped = [], 0, 0
    for uid in ordered_uids:
        if len(chosen) >= max_groups:
            break
        t = int(tokens.get(uid, 0))
        if chosen and total + t > budget:
            skipped += 1
            continue
        chosen.append(uid)
        total += t
    return chosen, total, skipped
