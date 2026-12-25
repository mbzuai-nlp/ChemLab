"""ask.py - the same recorded questions put to every new policy version: does it BEHAVE differently from the policy the run began with?  (12-23 an earlier check with an earlier check; a report only: nothing is paid,
chosen or learned by it)

    loop.py --ask 1  ("ask": 1 in control.json; N = after every Nth update; off by default)     starts `go` after each swap as a child, never waits for it; its line stands in the log one round later
    ask.py build RUN [--out DIR] [--rounds 1-2]          choose the questions from the run's own records (a second, smaller set is put aside)
    ask.py go RUN --policy URL[,URL] --version it_0007   ask; ends by itself (the loop starts it like this, by hand only through a policy lane)
    ask.py show RUN [--version it_0007]                  every behaviour of a version beside the start policy
    ask.py null RUN [--deals 1000]                       the start policy's own answers dealt out against each other: how often does something "move"?

A question is one recorded turn of a try: the messages with their pictures exactly as a policy got them in training, kept whole in RUN/ask/ (text in questions.jsonl, pictures beside it), so nothing has
to be there but this folder.  200 of them, one a try: 40 first answers at hinged doors, 30 answers that turned a cap, 15 first answers of places, 50 of picks of things 4 to 62 mm wide, 25 after a carry
that was stopped with the thing still in the hand, 40 after another stopped or refused move (all classes); labs and things in turns, no thing more than an eighth of its part (where there are few things, a quarter).  100 more in the same parts are put ASIDE (aside.jsonl): the loop never asks them, nobody tunes
on them; they are for one last look (go --set aside).
Which tries: first those nothing was ever learned from (the frozen policy's, and tries of which no row stands in any it_*/moved.jsonl), then rows that were left out of their update themselves, then the
rest ("learned" in a question: 0, 1, 2): a policy moves at a question it was trained on for that reason alone.  Rounds not trained on yet are left out, they would be learned from later.

Asked as in training: same sampling (temperature 1), same adapter names, one question at a time a server, every version once and read together with the one before it, the start policy four times, once for
the whole run (kept in RUN/ask/answers.jsonl).  A reply is cut at 600 tokens (.6 % of run4's were longer): a cut one holds no whole block and says nothing.  It gives way: it asks only where two places are free
in the server, rests when its answers take over 8 s on average, and ends when the loop serves another version or stops.
Three things that would cost the run a server (run4): a request that ends with HTTP 500 and one whose client leaves while it waits in the queue keep their policy in use for ever, so the next unload hangs and the
server is started again; a question for a policy that was taken away makes SGLang load it again and throw another out.  So pictures are read here before they are sent, after one 500 nobody asks in this run again
(RUN/ask/off), a stop signal is obeyed after the answer, and /v1/models is read before every question.

What is said: the ten behaviours of habits.py, read from the code of the answers, and an eleventh: does it open the hand where a carry was stopped?  Question by question, the mean of the new version's answers minus the mean of the start policy's; the error is that of
these differences over the questions.  `moved`: beyond two errors after Holm's correction for the eleven, and for every version asked so far (counted as ten at least): one false word in about
twenty runs, not in twenty lines.  It holds for these questions, and says nothing about done."""
from __future__ import annotations

import argparse
import base64
import ctypes
import fcntl
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path[:0] = [str(HERE.parents[1])]
from rua.rl_lab import habits as H  # noqa: E402

WANT = {"door": 40, "cap": 30, "held": 25, "place": 15, "pick": 50, "stop": 40}
SAY = {**H.SAY, "opens_there": "opens the hand where the carry was stopped"}      # the ten of habits.py and one more: what a policy does with the thing still in its hand
CARRIES = {"place", "pour", "recap", "swirl"}
HOLDS = re.compile(r"\] (left|right) hand \[[^\n]*?, holding (?!nothing)")
ASIDE = 0.5                                             # the second set's size beside the first
FEW, REPS, START_REPS, POOL = 12, 1, 4, 2                       # one answer a version, the start policy four; the two newest versions are read together: errors of about 5 points at the rare behaviours for 200 calls an update (run4: two
                                                        # questions at a time beside the drivers come to 20 answers a minute, so a round has room for 200 to 240)
MAX_TOKENS, SLOW_S, REST_S, GONE_S, LOOKS = 600, 8.0, 45.0, 180.0, 10
FIRST = 2                                               # so many trained rounds stand on disk before the questions are chosen
IT = re.compile(r"it_(\d+)$")


def num(name) -> int:
    m = IT.search(str(name))
    return int(m[1]) if m else -1


def jsonl(path) -> list:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:                      # a line somebody is writing
                    continue
    except OSError:
        pass
    return out


def write(path, text):
    tmp = Path(f"{path}.part{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------ the questions
def learned_from(run) -> dict:
    """{(driver, ep, k): {turns whose row an update held}}"""
    out = defaultdict(set)
    for f in sorted(Path(run).glob("it_*/moved.jsonl")):
        for r in jsonl(f):
            s, ep, k, _ = str(r.get("try")).split("|", 3)
            out[(s, ep, k)].add(int(r.get("turn") or 0))
    return out


def read(cls, text, reply, item=None) -> dict:
    """habits.habits(), and after a carry that was stopped with the thing still in the hand: does the answer open that hand before it moves it again?"""
    h = {k: v for k, v in H.habits(cls, text, reply, item).items() if k in SAY}
    hand = stopped_with_it(cls, text) if h.get("asks") is not None else None
    if hand:
        c = H.calls_of(H.code_of(reply)) or []
        h["opens_there"] = H.after_kept(hand, [x for x in c if x[0] in H.ACTS], [], False) == "opens it where it is"
    return h


def stopped_with_it(cls, text) -> str | None:
    """The hand whose last carry was stopped or refused and that still holds something."""
    at = [m for m in H.PART.finditer(text) if m[1] == "FEEDBACK"]
    if cls not in CARRIES or not at:
        return None
    told, _, state = text[at[-1].end():].partition("[state after")
    halted, holds = {h for h, *_xyz, how in H.ECHO.findall(told) if how != "reached"}, set(HOLDS.findall("] " + state.split("] ", 1)[-1].split("== ", 1)[0]))
    return next(iter(sorted(halted & holds)), None)


def part_of(cls, turn, text, reply, item, instruction) -> str | None:
    """In which part a recorded answer can stand: by what it had the occasion for."""
    h = H.habits(cls, text, reply, item)
    if "asks" in h:
        return "held" if stopped_with_it(cls, text) else "stop"
    if "regrip" in h:
        return "cap"
    if turn == 1 and "hinge" in h:
        return "door" if str(instruction).rstrip(".").endswith(" rad") else None      # a sash or a drawer has no hinge
    if turn == 1:
        return "pick" if "level" in h else "place" if "lets_go_blind" in h else None
    return None


def candidates(run, rounds) -> dict:
    """{part: [question without its messages]} of the rounds; a round nobody has learned from yet gives only the frozen policy's tries."""
    run, plan = Path(run), json.loads((Path(run) / "fleet.json").read_text())
    of = {f"slot{s}": ((v or {}).get("driver") or {}).get("task") or (plan.get("driver") or {}).get("task") for s, v in (plan.get("slots") or {}).items() if isinstance(v, dict)}
    used, trained, out, ruled = learned_from(run), max((num(p.parent.name) for p in run.glob("it_*/moved.jsonl")), default=0) - 1, defaultdict(list), Counter()
    for d in sorted((run / "drivers").glob("*")):
        said = {(v.get("ep"), v.get("k")): v for v in jsonl(d / "verbs.jsonl") if v.get("kind") != "episode"}
        for f in sorted(d.glob("samples_r*.jsonl")):
            r = int(re.search(r"_r(\d+)", f.name)[1])
            if not rounds[0] <= r <= rounds[1]:
                continue
            at = 0
            with open(f, "rb") as fh:
                for line in fh:
                    here, at = at, at + len(line)
                    try:
                        x = json.loads(line)
                    except ValueError:
                        continue
                    m = x.get("meta") or {}
                    c, v = m.get("verb_class"), said.get((m.get("ep"), m.get("k")))
                    if c in (None, "press", "base") or m.get("cut") or not v or not m.get("policy") or not m.get("tokens_in"):
                        continue
                    if not m.get("frozen") and r > trained:
                        continue
                    part = part_of(c, m.get("turn"), H.words(x), x.get("reply"), m.get("item"), v.get("instruction"))
                    if part is None:
                        continue
                    turns = used.get((d.name, str(m["ep"]), str(m["k"])), set())
                    rule = int(H.ruled(x))
                    ruled[rule] += 1
                    out[part].append({"part": part, "file": str(f), "at": here, "driver": d.name, "ep": m["ep"], "k": m["k"], "turn": m["turn"], "cls": c, "item": m.get("item"),
                                      "thing": H.thing((None, c, str(v.get("instruction")))) if c == "door" else str(m.get("item") or v.get("instrument")), "task": m.get("task") or of.get(d.name), "policy": m["policy"], "round": r,
                                      "learned": 0 if m.get("frozen") or not turns else 1 if m["turn"] not in turns else 2, "tokens_in": m["tokens_in"], "sampling": m.get("sampling"), "rule": rule})
    most = max(ruled, key=ruled.get) if ruled else 0                            # a few simulators under another rule (blocks that end by themselves after a missed move): not asked
    return {p: [q for q in qs if q["rule"] == most] for p, qs in out.items()}


def choose(cands, want, seed=7, taken=None) -> tuple:
    """(questions, tries taken).  Never-learned tries first; labs and things in turns; a try gives one question, a step of a lab two at most, a thing an eighth of its part."""
    rng, taken, out = random.Random(seed), set(taken or ()), []
    for part, n in want.items():
        steps, per, got = Counter(), Counter(), []
        few, more = max(2, n // 8), max(2, n // 4)
        for most, level in ((few, 0), (few, 1), (more, 0), (more, 1), (few, 2), (more, 2), (n, 0), (n, 1), (n, 2)):      # a part that has few things takes more of each before it stays short
            by = defaultdict(lambda: defaultdict(list))
            for q in cands.get(part, []):
                if q["learned"] == level:
                    by[q["task"]][q["thing"]].append(q)
            tasks = sorted(by, key=str)
            rng.shuffle(tasks)
            lots = {t: rng.sample(sorted(by[t]), len(by[t])) for t in tasks}
            for t in tasks:
                for xs in by[t].values():
                    rng.shuffle(xs)
            while len(got) < n:
                before = len(got)
                for t in tasks:                                                 # one question a lab in turns
                    for _ in range(len(lots[t])):
                        thing = lots[t].pop(0)
                        lots[t].append(thing)                                   # its next turn comes after every other thing's
                        q = None
                        while by[t][thing] and q is None and per[thing] < most:
                            c = by[t][thing].pop()
                            q = None if (c["driver"], c["ep"], c["k"]) in taken or steps[(t, c["k"])] >= 2 else c
                        if q:
                            taken.add((q["driver"], q["ep"], q["k"]))
                            steps[(t, q["k"])] += 1
                            per[thing] += 1
                            got.append(q)
                            break
                    if len(got) >= n:
                        break
                if len(got) == before:
                    break
        out += got
    return out, taken


def picture(path) -> bytes:
    """The bytes of a picture that can be read; anything else must never reach the server."""
    from PIL import Image
    raw = Path(path).read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
    return raw


def keep(q, folder) -> dict | None:
    """The question with its messages, its pictures copied into the folder under the hash of their bytes; None: something of it cannot be read any more."""
    with open(q["file"], "rb") as f:
        f.seek(q["at"])
        x = json.loads(f.readline())
    if (x["meta"]["ep"], x["meta"]["k"], x["meta"]["turn"]) != (q["ep"], q["k"], q["turn"]):
        return None
    msgs = []
    for m in x["messages"]:
        if isinstance(m["content"], str):
            msgs.append({"role": m["role"], "content": m["content"]})
            continue
        items = []
        for it in m["content"]:
            if it.get("type") == "text":
                items.append({"type": "text", "text": it["text"]})
                continue
            try:
                raw = picture(it["path"])
            except Exception:                           # noqa: BLE001
                return None
            name = hashlib.sha1(raw).hexdigest()[:20] + Path(it["path"]).suffix
            if not (folder / "img" / name).is_file():
                (folder / "img" / name).write_bytes(raw)
            items.append({"type": "image", "file": name})
        msgs.append({"role": m["role"], "content": items})
    return {**{k: v for k, v in q.items() if k not in ("at", "rule")}, "line_at": q["at"], "recorded": x["reply"], "messages": msgs}


def build(run, out=None, rounds=None, seed=7, want=None, aside=ASIDE) -> dict:
    """RUN/ask/questions.jsonl and aside.jsonl, once: what is there is never changed.  -> {"questions", "aside", "said"}"""
    run = Path(run).resolve()
    out = Path(out).resolve() if out else run / "ask"
    if (out / "questions.jsonl").is_file():
        return {"questions": len(jsonl(out / "questions.jsonl")), "aside": len(jsonl(out / "aside.jsonl")), "said": "were there"}
    want = dict(want or WANT)
    c = candidates(run, rounds or (0, 10 ** 6))
    (out / "img").mkdir(parents=True, exist_ok=True)
    first, taken = choose(c, want, seed)
    second, _ = choose(c, {p: round(n * aside) for p, n in want.items()}, seed + 1, taken)
    said, n = [], {}
    for name, qs in (("aside", second), ("questions", first)):                  # the first set last: once it is there the folder is whole
        got = [x for x in (keep(q, out) for q in qs) if x]
        random.Random(seed).shuffle(got)                                        # asked in this order: a round that ends early leaves a fair part
        got = [dict(x, id=f"{name[0]}{i:03d}") for i, x in enumerate(got)]
        n[name] = len(got)
        write(out / f"{name}.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in got))
        said.append(f"{name} {len(got)}: " + ", ".join(f"{p} {k}" for p, k in Counter(x["part"] for x in got).items()) + "; labs " + ", ".join(f"{str(t)[3:7]} {k}" for t, k in sorted(Counter(x["task"] for x in got).items()))
                    + f"; {len({x['thing'] for x in got})} things; never learned from {sum(x['learned'] == 0 for x in got)}, own answer left out of its update {sum(x['learned'] == 1 for x in got)}, learned from {sum(x['learned'] == 2 for x in got)}")
    return {**n, "said": " | ".join(said)}


# ------------------------------------------------------------------------------------------------ asking
class Off(Exception):
    """Nothing more is asked by this program."""


def get(url, path, timeout=10):
    with urllib.request.urlopen(url.rstrip("/").removesuffix("/v1") + path, timeout=timeout) as r:
        return json.loads(r.read())


def body(q, folder, model, version) -> dict:
    """The request a driver would send (policy.py, local_openai.py), for one named version."""
    msgs = []
    for m in q["messages"]:
        if isinstance(m["content"], str):
            msgs.append(m)
            continue
        msgs.append({"role": m["role"], "content": [it if it["type"] == "text" else {"type": "image_url", "image_url": {
            "url": f"data:image/{'png' if it['file'].endswith('png') else 'jpeg'};base64,{base64.b64encode(picture(Path(folder) / 'img' / it['file'])).decode()}"}} for it in m["content"]]})
    return {"model": model, "messages": msgs, "max_tokens": MAX_TOKENS, "stream": False, "chat_template_kwargs": {"enable_thinking": False}, "separate_reasoning": True,
            **(q.get("sampling") or {"temperature": 1.0, "top_p": 1.0, "top_k": -1}), "logprobs": True, "return_token_ids": True, "return_meta_info": True, "lora_path": version}


def post(url, data, timeout=1800):                      # never the first to give up: SGLang keeps a policy in use for ever when the client of a WAITING question leaves (_handle_abort_req; run4)
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


class Asker:
    def __init__(self, run, folder, urls, version, start, questions, name="questions", reps=REPS, start_reps=START_REPS, lane=False, max_s=1500.0, slow_s=SLOW_S, rest_s=REST_S, gone_s=GONE_S, log=print):
        self.run, self.dir, self.urls, self.version, self.start, self.qs = Path(run), Path(folder), urls, version, start, questions
        self.reps, self.start_reps, self.lane, self.slow_s, self.rest_s, self.gone_s, self.log = reps, start_reps, lane, slow_s, rest_s, gone_s, log
        self.file = self.dir / ("answers.jsonl" if name == "questions" else f"answers_{name}.jsonl")
        self.lock, self.t0, self.until, self.why, self.times, self.rested, self.waited, self.other, self.asked, self.skipped = threading.Lock(), time.time(), time.time() + max_s, None, defaultdict(list), 0.0, 0.0, 0, 0, set()
        self.have = Counter((r["q"], r["v"]) for r in jsonl(self.file))
        self.todo = self.plan()

    def plan(self) -> list:
        """What is still to be asked: every question of the new version, with it the start policy's first two; then the start policy's others, pass by pass."""
        got, out = Counter(self.have), []

        def lack(q, v, n):
            k = n - got[(q["id"], v)]
            if k > 0:
                got[(q["id"], v)] = n
                out.append((q, v, k))

        for q in self.qs:
            if self.version != self.start:
                lack(q, self.version, self.reps)
            lack(q, self.start, min(self.reps, self.start_reps))
        for n in range(self.reps + 2, self.start_reps + 2, 2):
            for q in self.qs:
                lack(q, self.start, min(n, self.start_reps))
        return out

    def over(self) -> str | None:
        """Why nothing more may be asked, or None.  Looked at before every question."""
        if self.why:
            return self.why
        if time.time() > self.until:
            return "time is up"
        if (self.dir / "off").is_file():
            return "off"
        if (self.dir / "stop").is_file():
            return "told to stop"
        if self.lane:
            return None
        try:
            s = json.loads((self.run / "state.json").read_text())
        except (OSError, ValueError):
            return None                                 # (looked at again before the next one)
        if s.get("serving") != self.version:
            return f"{s.get('serving')} serves"
        if (self.run / "HALTED.json").is_file():
            return "the run is halted"
        return None

    def give_way(self, url):
        """Waits while the server has requests in its queue or fewer than two free places, or while the last answers here took too long."""
        t0 = time.time()
        while not self.over():
            if (self.dir / "pause").exists() or os.path.exists(os.environ.get("RUA_ASK_PAUSE") or "/nonexistent"):
                time.sleep(0.5)
                continue
            try:
                load = (get(url, "/v1/loads?include=core").get("loads") or [{}])[0]
                room = load.get("max_running_requests") or 99
                if not (load.get("num_waiting_reqs") or 0) and (load.get("num_running_reqs") or 0) < max(1, room - 1):
                    break                               # two places are free: neither this question nor the next of a driver has to wait
            except (OSError, ValueError, AttributeError, IndexError):
                break                                   # (no such report: the times below stand alone)
            time.sleep(0.5)
        self.waited += time.time() - t0
        last = self.times[url][-6:]
        if len(last) == 6 and sum(last) / 6 > self.slow_s:
            self.times[url].clear()
            t0 = time.time()
            while time.time() - t0 < self.rest_s and not self.over():
                time.sleep(0.5)
            self.rested += time.time() - t0

    def holds(self, url, version):
        """Waits until the server has this policy loaded; False = it did not come, or it is time to end.  A question for one that was taken away makes SGLang load it again and throw another policy out (run4, 12-23 22:09:
        the start policy itself was gone for 75 s), so nothing is ever asked for a policy that is not there."""
        t0 = time.time()
        while version not in {m["id"] for m in get(url, "/v1/models")["data"]}:
            if time.time() - t0 > self.gone_s:
                raise Off(f"{url} does not hold {version} any more")
            if self.over():
                return False
            time.sleep(1)
        self.waited += time.time() - t0
        return True

    def one(self, url, q, version):
        if not self.holds(url, version):
            return False
        t0 = time.time()
        status, raw = post(url, json.dumps(body(q, self.dir, self.model[url], version)).encode())
        s = time.time() - t0
        if status == 500:                               # its adapter may count as in use for ever: once is enough for a whole run
            write(self.dir / "off", f"{time.strftime('%m-%d %H:%M:%S')} {url} {version} {q['id']}: HTTP 500 {raw[:300]!r}\n")
            raise Off(f"HTTP 500 at {q['id']}, nothing more is asked in this run")
        if status == 400 and b"lora" not in raw.lower():
            self.skipped.add(q["id"])                   # this one the server does not take; the others go on
            return False
        if status != 200:
            raise Off(f"HTTP {status} at {q['id']}: {raw[:200]!r}")
        d = json.loads(raw)
        c, u = d["choices"][0], d.get("usage") or {}
        if c.get("finish_reason") not in ("stop", "length"):
            raise Off(f"a reply ended with {c.get('finish_reason')!r}")
        reply = (c.get("message") or {}).get("content") or ""
        h = {k: int(v) if isinstance(v, bool) else v for k, v in read(q["cls"], H.words(q), reply, q.get("item")).items()}
        row = {"q": q["id"], "v": version, "h": h, "tokens_in": u.get("prompt_tokens"), "tokens_out": u.get("completion_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "finish": c["finish_reason"], "s": round(s, 2), "t": round(t0, 1), "url": url[-9:-3], "reply": reply}
        with self.lock:
            with open(self.file, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.asked += 1
            self.have[(q["id"], version)] += 1
            self.other += row["tokens_in"] != q["tokens_in"]
            self.times[url].append(s)
            tell = self.asked % 25 == 0
        if tell:
            self.tell()
        return True

    def work(self, url):
        while True:
            try:
                why = self.over()
                if not why:
                    self.give_way(url)
                    why = self.over()
                with self.lock:
                    if why or not self.todo:
                        self.why = self.why or why
                        return
                    q, v, k = self.todo.pop(0)
                for i in range(k):                      # the same question twice running: the second costs the server only its answer
                    if i and self.over() or not self.one(url, q, v):
                        break
            except Off as exc:
                self.why = str(exc)
                return
            except Exception as exc:                    # noqa: BLE001 - a server that is away: the loop starts it again, this version's questions are over
                self.why = f"{type(exc).__name__}: {str(exc)[:200]}"
                return

    def tell(self, end=False):
        """RUN/ask/line.json: the log line as it stands now (the loop writes it down one round later)."""
        t = table(self.dir, self.version, self.start, self.file, newest(self.dir, self.version, self.start, file=self.file) if self.version != self.start else None)
        took = [r["s"] for r in jsonl(self.file)[-max(1, self.asked):]] if self.asked else []
        line_ = line(t) + f" | {self.asked} answers in {(time.time() - self.t0) / 60:.1f} min, {sum(took) / max(1, len(took)):.1f} s each, gave way {self.waited + self.rested:.0f} s" \
            + (f", {self.other} prompts of another length than recorded" if self.other else "") + (f", {len(self.skipped)} not taken by the server" if self.skipped else "") + (f"; ended early: {self.why}" if self.why else "" if end else "; still asking")
        write(self.dir / "line.json", json.dumps({"version": self.version, "line": line_, "end": end}))
        if end:
            keep_shares(self.dir, t)
        return line_

    def go(self) -> str:
        self.model = {}
        for u in list(self.urls):
            t0 = time.time()
            while True:                                 # the start policy can be away for a minute until the loop puts it back
                data = get(u, "/v1/models")["data"]
                names = [m["id"] for m in data if m.get("parent")]
                if {self.version, self.start} <= set(names) or time.time() - t0 > self.gone_s or self.over():
                    break
                time.sleep(1)
            if self.version not in names or self.start not in names:
                self.log(f"{u} holds {names}: not asked")
                self.urls.remove(u)
                continue
            self.model[u] = next(m["id"] for m in data if not m.get("parent"))
        if not self.urls:
            self.why = "no server holds both policies"
        ts = [threading.Thread(target=self.work, args=(u,), daemon=True) for u in self.urls]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return self.tell(True)


# ------------------------------------------------------------------------------------------------ what they say
def by_question(rows) -> dict:
    """{version: {question: {behaviour: [values]}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        for h, v in r["h"].items():
            if h in SAY:
                out[r["v"]][r["q"]][h].append(v)
    return out


def beside(a, b, what) -> dict | None:
    """b minus a ({question: {behaviour: [values]}}) on the questions both had the occasion at; None: fewer than FEW."""
    both = [(sum(a[q][what]) / len(a[q][what]), sum(b[q][what]) / len(b[q][what]), len(b[q][what])) for q in b if what in b[q] and q in a and what in a[q]]
    n = len(both)
    if n < FEW:
        return None
    d = [y - x for x, y, _ in both]
    mean = sum(d) / n
    err = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
    err = max(err, 1e-9 if what == "actions" else 0.5 / sum(k for *_, k in both))      # where nobody ever differs the error is not nought: half a case
    t, k = mean / err, n - 1
    z = math.copysign((8 * k + 1) / (8 * k + 3) * math.sqrt(k * math.log1p(t * t / k)), t)      # the errors of so few questions make large t's by luck: z of the same chance (Wallace)
    return {"start": sum(x for x, *_ in both) / n, "share": sum(y for _, y, _ in both) / n, "diff": mean, "err": err, "z": z, "n": n}


def table(folder, version, start, file=None, names=None) -> dict:
    """names: more versions beside `version` counted as one (the newest few together)."""
    rows = jsonl(file or Path(folder) / "answers.jsonl")
    got = by_question(rows)
    asked = sorted({v for v in got if v != start}, key=num)
    looks = max(LOOKS, sum(num(v) <= num(version) for v in asked))
    new = got.get(version, {})
    if names:
        new = by_question([dict(r, v=version) for r in rows if r["v"] in names])[version]
    res = {h: r for h in SAY if (r := beside(got.get(start, {}), new, h))}
    moved = H.holm({h: r["z"] for h, r in res.items()}, 0.0455 / looks)
    return {"version": version, "start": start, "names": names or [version], "looks": looks, "answers": [sum(r["v"] == start for r in rows), sum(r["v"] in (names or [version]) for r in rows)],
            "questions": len({r["q"] for r in rows if r["v"] in (names or [version])}), "got": {h: dict(r, moved=h in moved) for h, r in res.items()}, "few": [h for h in SAY if h not in res]}


def keep_shares(folder, t):
    """RUN/ask/shares.jsonl: one line a behaviour and version."""
    f = Path(folder) / "shares.jsonl"
    old = [r for r in jsonl(f) if r["version"] != t["version"]]
    write(f, "".join(json.dumps(r) + "\n" for r in old + [{"version": t["version"], "start_policy": t["start"], "behaviour": h, "looks": t["looks"] * len(SAY), **{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}}
                                                          for h, r in t["got"].items()]))


def newest(folder, version, start, n=POOL, file=None) -> list:
    """The version and the ones asked just before it, n in all: what a policy does changes little from one update to the next, and two together have twice the answers."""
    asked = {r["v"] for r in jsonl(file or Path(folder) / "answers.jsonl")} - {start}
    return sorted((v for v in asked | {version} if num(v) <= num(version)), key=num)[-n:]


def said(h, r) -> str:
    if h == "actions":
        return f"{SAY[h]} {r['start']:.2f} -> {r['share']:.2f} +- {r['err']:.2f}"
    return f"{SAY[h]} {100 * r['start']:.0f} -> {100 * r['share']:.0f} +- {100 * r['err']:.0f}"


def line(t) -> str:
    g = t["got"]
    if not g:
        return f"asked: {t['version']} beside {t['start']}: too few answers yet ({t['answers'][1]} and {t['answers'][0]})"
    on = sorted((h for h in g if g[h]["moved"]), key=lambda h: -abs(g[h]["z"]))
    off = sorted((h for h in g if not g[h]["moved"]), key=lambda h: -abs(g[h]["z"]))
    return (f"asked: {' and '.join(t['names'])} beside the start policy {t['start']} on the same {t['questions']} recorded questions, %: MOVED " + ("; ".join(f"{said(h, g[h])} (z {g[h]['z']:+.1f})" for h in on) or "nothing")
            + " | not shown: " + "; ".join(said(h, g[h]) for h in off) + (f" | too few to say: {', '.join(SAY[h] for h in t['few'])}" if t["few"] else "") + f" | corrected for {t['looks'] * len(SAY)} looks")


def null(folder, start, reps=REPS, deals=1000, versions=20, seed=1, file=None) -> dict:
    """The start policy's own answers: at every question `reps` of them, by lot, play the new version, the rest stay the start's.  How often does something move?"""
    rows = [r for r in jsonl(file or Path(folder) / "answers.jsonl") if r["v"] == start]
    by = defaultdict(list)
    for r in rows:
        by[r["q"]].append(r["h"])
    by = {q: xs for q, xs in by.items() if len(xs) > reps}
    rng, one, run, plain, zs = random.Random(seed), 0, 0, Counter(), defaultdict(list)
    for _ in range(deals):
        a, b = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
        for q, xs in by.items():
            at = set(rng.sample(range(len(xs)), reps))
            for i, h in enumerate(xs):
                for k, v in h.items():
                    if k in SAY:
                        (b if i in at else a)[q][k].append(v)
        z = {h: r["z"] for h in SAY if (r := beside(a, b, h))}
        for h, x in z.items():
            zs[h].append(x)
            plain[h] += abs(x) > 2
        one += bool(H.holm(z, 0.0455))
        run += bool(H.holm(z, 0.0455 / max(LOOKS, versions)))
    return {"questions": len(by), "answers": len(rows), "deals": deals, "moved_ten_looks": one / deals, f"moved_{versions}_versions": run / deals, "over_two_errors": {h: round(plain[h] / deals, 3) for h in zs},
            "spread_of_z": {h: round(math.sqrt(sum(x * x for x in v) / len(v)), 2) for h, v in zs.items()}}


def start_of(run) -> str:
    """The policy the run began with (loop.Loop.frozen)."""
    return "it_0001" if (Path(run) / "it_0001" / "started_from").is_file() else "it_0000"


def ends_between_questions(k):
    """A stop signal, or the end of the loop that began this child (loop.py's die_with_parent would kill it at once), ends the asking when the question at hand is answered: one that is cut off while it waits in the server's
    queue keeps its policy in use for ever, and the server has to be started again when that policy is to go."""
    def told(*_):
        k.why = k.why or "told to stop"
    signal.signal(signal.SIGTERM, told)
    signal.signal(signal.SIGINT, told)
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM), 0, 0, 0)                      # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


def go(a) -> int:
    run = Path(a.run).resolve()
    d = Path(a.dir).resolve() if a.dir else run / "ask"
    d.mkdir(parents=True, exist_ok=True)
    os.nice(10)
    start = a.start or start_of(run)
    lock = open(d / "lock", "w")
    t0 = time.time()
    while True:                                         # the version before may be at its last answer
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.time() - t0 > 180:
                print("another one asks here", flush=True)
                return 1
            time.sleep(1)
    if (d / "off").is_file():
        print("off:", (d / "off").read_text()[:300], flush=True)
        return 1
    if not (d / "questions.jsonl").is_file():
        done = max((num(p.parent.name) for p in run.glob("it_*/moved.jsonl")), default=0) - 1      # the last round an update has learned from
        first = min((int(re.search(r"_r(\d+)", f.name)[1]) for f in (run / "drivers").glob("*/samples_r*.jsonl")), default=0)
        if done - first + 1 < FIRST:
            print(f"no questions yet: {done - first + 1} trained rounds", flush=True)
            return 0
        t = time.time()
        print(build(run, d, (0, done))["said"], f"({time.time() - t:.0f} s)", flush=True)
    qs = jsonl(d / f"{a.set}.jsonl")
    if a.n:
        qs = qs[:a.n]
    k = Asker(run, d, [u for u in a.policy.split(",") if u], a.version, start, qs, a.set, a.reps, a.start_reps, a.lane, a.max_s, log=lambda m: print(m, flush=True))
    ends_between_questions(k)
    print(f"{time.strftime('%m-%d %H:%M:%S')} {k.go()}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("build")
    p.add_argument("run")
    p.add_argument("--out")
    p.add_argument("--rounds", default="0-999999")
    p.add_argument("--seed", type=int, default=7)
    p = sub.add_parser("go")
    p.add_argument("run")
    p.add_argument("--policy", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--start", help="the policy it is held against (default: the one the run began with)")
    p.add_argument("--dir", help="the folder of the questions and answers (default RUN/ask)")
    p.add_argument("--set", default="questions", choices=("questions", "aside"))
    p.add_argument("--n", type=int, help="only the first N questions")
    p.add_argument("--reps", type=int, default=REPS)
    p.add_argument("--start-reps", type=int, default=START_REPS)
    p.add_argument("--max-s", type=float, default=1500.0)
    p.add_argument("--lane", action="store_true", help="by hand: do not end when the loop serves another version")
    for m in ("show", "null"):
        p = sub.add_parser(m)
        p.add_argument("run")
        p.add_argument("--dir")
        p.add_argument("--version")
        p.add_argument("--start")
        p.add_argument("--deals", type=int, default=1000)
    a = ap.parse_args(argv)
    if a.mode == "go":
        return go(a)
    if a.mode == "build":
        lo, _, hi = a.rounds.partition("-")
        print(build(a.run, a.out, (int(lo), int(hi or lo)), a.seed)["said"])
        return 0
    d, start = Path(a.dir) if a.dir else Path(a.run) / "ask", a.start or start_of(a.run)
    if a.mode == "null":
        print(json.dumps(null(d, start, deals=a.deals), indent=1))
        return 0
    for v in [a.version] if a.version else sorted({r["v"] for r in jsonl(d / "answers.jsonl")} - {start}, key=num):
        t = table(d, v, start, names=newest(d, v, start))
        print(f"{' and '.join(t['names'])}: {t['questions']} questions, {t['answers'][1]} answers beside {t['answers'][0]} of {start}")
        for h, r in t["got"].items():
            print(f"   {said(h, r):50s} z {r['z']:+.1f}  questions {r['n']}{'  MOVED' if r['moved'] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
