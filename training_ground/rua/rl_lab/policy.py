"""policy.py - the model client of an RL rollout: the local served policy (rua/vlm/local_openai.py), every call kept as one training row.

RLPolicy(out_dir): each complete reply appends one row (CONTRACT section 6) to OUT/samples_r<round>.jsonl (OUT/samples.jsonl while no
round is set), pictures as files under OUT/img/:
    {"messages": the chat exactly as sent, "reply": the model's text, "reply_ids": its tokens (the end-of-turn token included when the
     reply ended by itself), "reply_lp": the log-prob of each under the policy that sampled it,
     "meta": {tag + context fields, "call_id", "policy", "sampling", "finish", "cut", "tokens_in", "tokens_out", "n_images"}}
context(**kw): fields of every following row (round, ep, key, ...); tag(**kw): fields of the next call (the step session's turn).

Which policy answers: the server lists its adapters at /v1/models; the newest one named `it_<number>` is the current policy, none =
the base model.  A call names the adapter it wants, so it is sampled by ONE policy from its first to its last token also when the
loop loads the next adapter meanwhile; `meta.policy` says which.  On a server without adapters (merged weights) the served weight
version is recorded instead, and a reply whose tokens come from two versions is sampled again.
A try the gate has given to an older policy (context frozen="it_0001", rua/host2/labtask/gate.py) asks for that one.
One try, one policy it counts for (it_0001 was off a server for 45 s, two tries went on with the newest and counted as it_0001's): when the
server does not show the frozen policy, or for a trained try only older ones than have answered already, the call waits up to STRAY_S.  Then the try is played on with
what is there, so that the scene goes on, and `strayed` says so: its row in verbs.jsonl is infra (gate.verb): counted nowhere, nothing learned from it.
RUA_ONE_POLICY=1 (default 0): a trained try stays to its end with the policy that gave its first reply, as long as the server still has it (it keeps the two
newest).  Without it a try goes over to the next policy in the middle: its whole talk is read anew (nothing kept for one adapter serves another).  run5, rounds 2 to 8: 278
such replies took 13.1 s, 9,036 tokens read anew, against 3.6 s and 1,772 for a reply under the same policy; the others beside them waited 4.7 s for 3.5.

A weight swap or a restarted server never ends a verb: a call that was refused, broken off or aborted is sampled again, waiting up to
RUA_POLICY_PATIENCE_S (1800) for the server; `waited_s` = the time lost that way.  Nothing is cached (the same prompt must be sampled
afresh in every rollout)."""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from rua.vlm.local_openai import ContextOverflow, LocalOpenAIVLM, VLMError, http_post

ADAPTER = re.compile(r"it_(\d+)$")
PATIENCE_S = float(os.environ.get("RUA_POLICY_PATIENCE_S") or 1800)
ONE_POLICY = os.environ.get("RUA_ONE_POLICY", "0") == "1"
STRAY_S = 90.0                        # so long a call waits for the policy its try counts for (a restarted server takes its adapters back one after the other, 45 s)


class Aborted(VLMError):
    """The server broke the reply off (swap, shutdown); sampled again."""

    def __init__(self, why):
        super().__init__(503, why)


def newest_adapter(names):
    num = [(int(m.group(1)), n) for n in names if (m := ADAPTER.search(n or ""))]
    return max(num)[1] if num else None


def number(name) -> int:
    m = ADAPTER.search(name or "")
    return int(m.group(1)) if m else -1


# 12-22 run2: a model that writes "<image>" in its reply (it did, 1 of 2,600) had that text in the prompt of the verb's next turns; the server takes it for a picture
# ("More 'IMAGE' tokens found than corresponding data"), answers 500 to every further call, and the simulator stood still.  Marks the server or the tokenizer
# reads as something else than text are written with a blank inside; the row for the trainer gets the same text, so both read the same prompt.
MARKS = re.compile(r"<(image|video|audio)>|<\|([A-Za-z0-9_]+)\|>")
SAME_500 = 8                          # a request the server fails on so often while it answers others: this verb is given up (infra), the simulator goes on


def plain(text) -> str:
    return MARKS.sub(lambda m: f"< {m.group(1)}>" if m.group(1) else f"< |{m.group(2)}|>", text)


def plain_chat(chat) -> list:
    return [dict(m, content=plain(m["content"])) if isinstance(m["content"], str) else
            dict(m, content=[dict(it, text=plain(it["text"])) if it.get("type") == "text" else it for it in m["content"]]) for m in chat]


class RLPolicy(LocalOpenAIVLM):
    def __init__(self, out_dir, patience_s=PATIENCE_S, post=None, **kw):
        self.out = Path(out_dir)
        (self.out / "img").mkdir(parents=True, exist_ok=True)
        kw.setdefault("log_path", self.out / "model_calls.jsonl")
        kw.setdefault("counter_path", self.out / ".budget.json")
        self.patience_s, self.waited_s, self.resampled = float(patience_s), 0.0, 0
        self.adapter, self._ctx, self._tag, self._raw = None, {}, {}, None
        self.stray_s, self.strayed, self.newest, self.answers = STRAY_S, None, None, 0      # strayed: {"asked", "by"} of this try; newest: the last that answered a trained try; answers: of this try
        self.stays = None                                                              # RUA_ONE_POLICY: the policy of this try's first reply
        self._transport = post or http_post
        super().__init__(cache=False, record=False, post=self._post, **kw)

    # ---- what a row says about its call
    def tag(self, **kw):
        self._tag = dict(kw)

    def context(self, **kw):
        self._ctx.update(kw)
        if "k" in kw or "key" in kw:                              # another try
            self.strayed, self.answers, self.stays = None, 0, None

    # ---- which policy
    def _models(self):
        with urllib.request.urlopen(self.base_url + "/models", timeout=10) as r:
            return json.loads(r.read()).get("data") or []

    def server_info(self):
        """The served model whatever its name (SGLang renames a server after a merged-weights reload); waits for a server that is
        just starting."""
        t0, missing = time.monotonic(), None
        while True:
            try:
                data = self._models()
            except (OSError, ValueError) as exc:
                if time.monotonic() - t0 > self.patience_s:
                    raise VLMError(503, f"local model server {self.base_url} not reachable: {exc}") from exc
                time.sleep(3)
                continue
            names, frozen = [m.get("id") for m in data if m.get("parent")], self._ctx.get("frozen")
            self.adapter = frozen if frozen in names else self.stays if not frozen and self.stays in names else newest_adapter(names)
            if self.strayed or (self.adapter == frozen if frozen else number(self.adapter) >= number(self.newest)):
                break
            missing = missing or time.monotonic()
            if time.monotonic() - missing >= self.stray_s:
                if frozen or self.answers:                        # (a trained try that has not begun is played whole by what is there: the loop went back to an older policy)
                    self.strayed = {"asked": frozen or self.newest, "by": self.adapter or "base"}
                self.newest = self.newest if frozen else self.adapter
                break
            time.sleep(min(2.0, self.stray_s / 5))
        if missing:
            self.waited_s += time.monotonic() - missing
        base = [m for m in data if not m.get("parent")]
        if len(base) != 1:
            raise VLMError(503, f"server {self.base_url} serves {[m.get('id') for m in data]}, not one policy")
        self.model = base[0]["id"]
        want = os.path.basename(os.path.normpath(os.environ.get("RL_MODEL") or self.model))                      # (a server of merged weights is called by its folder)
        if self.adapter and self.model != want:
            raise VLMError(400, f"server {self.base_url} serves {self.model}, this run trains {want}")          # 400: not tried again
        return base[0]

    def _body(self, chat, max_tokens):
        body = super()._body(chat, max_tokens)
        body.update(logprobs=True, return_token_ids=True, return_meta_info=True)
        if self.adapter:
            body["lora_path"] = self.adapter
        return body

    def _post(self, url, body, timeout):
        self._raw = None
        status, text = self._transport(url, body, timeout)
        if status == 200:
            try:
                self._raw = json.loads(text)
            except ValueError:
                self._raw = None
        return status, text

    def _sampled(self):
        """-> (ids, log-probs, weight version) of the reply just received; Aborted if it is not one complete reply of one policy."""
        c = ((self._raw or {}).get("choices") or [{}])[0]
        info = c.get("meta_info") or {}
        ids, lps = c.get("response_token_ids"), [x["logprob"] for x in ((c.get("logprobs") or {}).get("content") or [])]
        if c.get("finish_reason") not in ("stop", "length"):
            raise Aborted(f"reply ended with {c.get('finish_reason')!r}")
        vers = {v.get("version") for v in info.get("weight_versions") or []}
        if len(vers) > 1:
            raise Aborted(f"weights changed within the reply: {sorted(map(str, vers))}")
        if ids is None or len(ids) != len(lps):
            raise VLMError(502, f"the server returned {len(ids or [])} token ids and {len(lps)} log-probs")
        return ids, lps, (vers.pop() if vers else None)

    # ---- one call = one row
    def _one_call(self, call_id, purpose, key, chat, n_images, budget_s, max_tokens):
        started, wait, failed = time.monotonic(), 0.0, 0
        chat = plain_chat(chat)
        while True:
            t_try = time.monotonic()
            try:
                self.server_info()                               # the current policy (about 1 ms); raises only after the patience
                parsed = super()._one_call(call_id, purpose, key, chat, n_images, budget_s, max_tokens)
                ids, lps, version = self._sampled()
                break
            except ContextOverflow:
                raise
            except VLMError as exc:
                if 400 <= exc.code < 500 and exc.code not in (408, 409, 429) and "lora" not in str(exc).lower():
                    raise                                        # a request the server will never take
                failed = failed + 1 if exc.code == 500 else 0    # (a server that is away or restarts: refused, 503)
                if time.monotonic() - started > self.patience_s or failed >= SAME_500:
                    raise
                self.resampled += 1
                time.sleep(min(10.0, 1.0 + wait))
                wait += 1.0
                self.waited_s += time.monotonic() - t_try
        row = {"messages": self._keep(call_id, chat), "reply": parsed["text"], "reply_ids": ids, "reply_lp": [round(x, 6) for x in lps],
               "meta": {**self._ctx, **self._tag, "call_id": call_id, "model": self.model, "policy": self.adapter or (version if version not in (None, "default") else "base"),
                        "sampling": dict(self.sampling), "finish": parsed["finish"], "cut": parsed["finish"] == "length",
                        "tokens_in": parsed["input_tokens"], "tokens_out": parsed["output_tokens"], "n_images": n_images}}
        self.answers += 1
        if not self._ctx.get("frozen"):
            self.newest = self.adapter
            self.stays = self.adapter if ONE_POLICY else None
        k = self._ctx.get("round")
        with open(self.out / ("samples.jsonl" if k is None else f"samples_r{int(k):04d}.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return parsed

    def _keep(self, call_id, chat):
        msgs, k = [], 0
        for m in chat:
            if isinstance(m["content"], str):
                msgs.append({"role": m["role"], "content": m["content"]})
                continue
            items = []
            for it in m["content"]:
                if it.get("type") == "text":
                    items.append({"type": "text", "text": it["text"]})
                else:
                    head, b64 = it["image_url"]["url"].split(",", 1)
                    p = self.out / "img" / f"{call_id}_{k}.{'png' if 'png' in head else 'jpg'}"
                    p.write_bytes(base64.b64decode(b64))
                    items.append({"type": "image", "path": str(p.resolve())})
                    k += 1
            msgs.append({"role": m["role"], "content": items})
        return msgs
