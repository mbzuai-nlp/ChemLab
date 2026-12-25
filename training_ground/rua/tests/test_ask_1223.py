"""the same recorded questions put to every new policy version (rua/rl_lab/ask.py; loop.py --ask).  Off: the loop's log, state and children are as before."""
import base64
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent)]
from rua.rl_lab import ask as A  # noqa: E402
from test_rl_trainer_1222 import LP, lab  # noqa: E402,F401  (the loop with its stand-in trainer, server and drivers)

T = "l6_lab1_gc_monitored_ester"
FACTS = "== THE STEP ==\nInstruction: X.\n== FACTS ==\n- {item}: 16 mm across, 100 mm tall.\n"
STOP = "\n[robot calls]\n1. move(right -> [0.500, 0.100, 1.000], fingers forward, palm left): stopped (in_the_way); the right hand is at [0.45, 0.1, 1.0], 50 mm from the goal\n[state after turn 1] left hand [0.2, 0.2, 1.1], shape open, opening 177 mm, holding nothing\n[state] right hand [0.45, 0.1, 1.0], fingers forward, palm left (ypr [0, 0, 90]), shape tip, opening 16 mm, holding tube_1\n"
GO, OPEN, SHUT = "move('right', [0.5, 0.1, 1.0], fingers='forward', palm='left', speed_m_s=0.15)", "hand('right', 'open', 1)", "hand('right', 'tip', -1)"


def say(*lines):
    return "I go.\n```python\n" + "\n".join(lines) + "\n```"


def jpg(n):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (16, 16), (n % 256, n // 256, 9)).save(b, "JPEG")
    return b.getvalue()


def a_run(root, n=30, rounds=3):
    """Two simulators; in every round each has n tries: picks, places after a stop, hinged and sliding doors.  Rounds 1 and 2 are trained on (every second try, its first turn), a tenth is the frozen policy's."""
    (root / "it_0001").mkdir(parents=True)
    (root / "it_0001" / "started_from").write_text("x")
    (root / "fleet.json").write_text(json.dumps({"slots": {"1": {"driver": {"task": T}}, "2": {"driver": {"task": "l6_lab2_icp_calibration"}}}, "driver": {}}))
    (root / "state.json").write_text(json.dumps({"serving": "it_0003"}))
    i = 0
    for s in (1, 2):
        d = root / "drivers" / f"slot{s}"
        (d / "img").mkdir(parents=True)
        verbs, held = [], {}
        for r in range(1, rounds + 1):
            rows = []
            for j in range(n):
                i += 1
                cls, instruction, item, text, reply = [("pick", "Pick up tube_1.", f"tube_{j % 7}", "", say(GO, SHUT)), ("place", "Place tube_1 at rack.", "tube_1", "== YOUR TURN 1 ==\n" + say(GO, OPEN) + "\n== FEEDBACK 1 ==" + STOP, say(GO, OPEN)),
                                                       ("door", "Open the door of box to 1.571 rad.", "door", "", say("turn('right', [0, 0, 1], 90, center=[0.9, 0, 1])")), ("door", "Open the lid of box to 0.2 m.", "lid", "", say(GO))][j % 4]
                ep, frozen = f"E{s}{r}", "it_0001" if j % 10 == 0 else None
                (d / "img" / f"{i}.jpg").write_bytes(jpg(i))
                verbs.append({"round": r, "ep": ep, "k": j, "instruction": instruction, "verb_class": cls, "item": item, "turns": 1})
                rows.append({"messages": [{"role": "system", "content": "you see"}, {"role": "user", "content": [{"type": "text", "text": FACTS.format(item=item) + f"no. {i}\n" + text}, {"type": "image", "path": str(d / "img" / f"{i}.jpg")}]}],
                             "reply": reply, "reply_ids": [1], "reply_lp": [0.0],
                             "meta": {"round": r, "ep": ep, "k": j, "turn": 2 if text else 1, "verb_class": cls, "item": item, "policy": frozen or f"it_000{r}", "frozen": frozen, "tokens_in": 100 + i, "cut": False, "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": -1}}})
                if r < rounds and not frozen and j % 2:
                    held.setdefault(r, []).append({"try": f"slot{s}|{ep}|{j}|1|{instruction}", "turn": rows[-1]["meta"]["turn"]})
            (d / f"samples_r{r:04d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        (d / "verbs.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verbs))
        for r, xs in held.items():
            (root / f"it_{r + 1:04d}").mkdir(exist_ok=True)
            with open(root / f"it_{r + 1:04d}" / "moved.jsonl", "a") as f:
                f.write("".join(json.dumps(x) + "\n" for x in xs))
    return root


WANT = {"door": 8, "held": 8, "pick": 14}


class Server:
    """What ask.py asks of SGLang; answer(request) -> text; status(request) -> HTTP code."""

    def __init__(self, answer, names=("it_0001", "it_0002", "it_0003"), status=lambda d: 200, waiting=lambda: 0, delay=0.0, room=lambda: 2):
        me = self
        self.names, self.calls, self.now, self.most, lock = list(names), [], 0, 0, threading.Lock()

        class S(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def out(self, d, code=200):
                b = json.dumps(d).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self.out({"loads": [{"num_waiting_reqs": waiting(), "num_running_reqs": room(), "max_running_requests": 10}]} if "loads" in self.path else {"data": [{"id": "M"}] + [{"id": n, "parent": "M"} for n in me.names]})

            def do_POST(self):
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    me.calls.append(d)
                    me.now += 1
                    me.most = max(me.most, me.now)
                code = status(d)
                time.sleep(delay)
                with lock:
                    me.now -= 1
                n = int(re.search(r"no\. (\d+)", d["messages"][1]["content"][0]["text"])[1])
                self.out({"choices": [{"message": {"content": answer(d)}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100 + n, "completion_tokens": 9}} if code == 200 else {"message": "no"}, code)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), S)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"


def recorded(d):
    t = d["messages"][1]["content"][0]["text"]
    return say(GO, OPEN) if "FEEDBACK" in t else say(GO, SHUT) if "tube_" in t else say("turn('right', [0, 0, 1], 90, center=[0.9, 0, 1])")


def asked(run, srv, version="it_0003", **kw):
    k = A.Asker(run, run / "ask", [srv.url], version, "it_0001", A.jsonl(run / "ask" / "questions.jsonl"), log=lambda m: None, **{"reps": 2, "start_reps": 4, **kw})
    return k, k.go()


# ------------------------------------------------------------------------------------------------ the questions
def test_questions_come_whole_one_a_try_and_first_from_what_nobody_learned_from(tmp_path):
    run = a_run(tmp_path)
    A.build(run, want=WANT)
    q, aside = A.jsonl(run / "ask/questions.jsonl"), A.jsonl(run / "ask/aside.jsonl")
    tries = [(x["driver"], x["ep"], x["k"]) for x in q + aside]
    assert len(tries) == len(set(tries)) and len(q) == 30 and len(aside) == 15
    assert {x["part"] for x in q} == set(WANT) and {x["task"] for x in q} == {T, "l6_lab2_icp_calibration"}
    assert all(x["thing"] == "door of box" for x in q if x["part"] == "door")                                # a lid that lifts has no hinge
    assert all(x["round"] < 3 or x["policy"] == "it_0001" for x in q)                                          # round 3 is still to be learned from
    level = lambda p: [x["learned"] for x in q if x["part"] == p]      # noqa: E731
    assert set(level("pick")) == {0} and set(level("held")) == {2}                                               # an update held a row of every such place: taken all the same, and marked
    raw = [json.loads(x) for f in (run / "drivers").glob("*/samples_r*.jsonl") for x in f.read_text().splitlines()]
    x = q[0]
    r = next(r for r in raw if r["messages"][1]["content"][0]["text"] == x["messages"][1]["content"][0]["text"])
    b = A.body(x, run / "ask", "M", "it_0003")
    url = b["messages"][1]["content"][1]["image_url"]["url"]
    assert b["messages"][1]["content"][0] == r["messages"][1]["content"][0] and base64.b64decode(url.split(",", 1)[1]) == Path(r["messages"][1]["content"][1]["path"]).read_bytes() and url.startswith("data:image/jpeg;")
    assert b["lora_path"] == "it_0003" and (b["temperature"], b["top_p"], b["top_k"]) == (1.0, 1.0, -1) and b["messages"][0] == {"role": "system", "content": "you see"}
    before = (run / "ask/questions.jsonl").read_bytes()
    assert A.build(run, want=WANT)["said"] == "were there" and (run / "ask/questions.jsonl").read_bytes() == before


def test_a_run_whose_blocks_all_end_after_a_missed_move_has_questions_too(tmp_path, monkeypatch):
    run = a_run(tmp_path)
    monkeypatch.setattr(A.H, "ruled", lambda x: True)
    A.build(run, want=WANT)
    assert len(A.jsonl(run / "ask/questions.jsonl")) == 30


def test_a_picture_that_cannot_be_read_never_reaches_a_server(tmp_path):
    run = a_run(tmp_path)
    for f in (run / "drivers/slot1/img").glob("*.jpg"):
        f.write_bytes(b"\xff\xd8 broken")
    A.build(run, want=WANT)
    assert {x["driver"] for x in A.jsonl(run / "ask/questions.jsonl")} == {"slot2"}
    img = run / "ask/img" / A.jsonl(run / "ask/questions.jsonl")[3]["messages"][1]["content"][1]["file"]
    img.write_bytes(b"\xff\xd8 broken")
    srv = Server(recorded)
    k, _ = asked(run, srv)
    assert k.why and "UnidentifiedImageError" in k.why and not any(base64.b64encode(b"\xff\xd8 broken").decode() in json.dumps(c) for c in srv.calls)


def test_the_hand_that_still_holds_its_thing_after_a_stop():
    text = FACTS.format(item="tube_1") + "== YOUR TURN 1 ==\n" + say(GO, OPEN) + "\n== FEEDBACK 1 ==" + STOP
    f = lambda *ls: A.read("place", text, say(*ls)).get("opens_there")      # noqa: E731
    assert f(OPEN) is True and f(GO, OPEN) is False and f("print(state())") is False
    assert "opens_there" not in A.read("place", text.replace("holding tube_1", "holding nothing"), say(OPEN)) and "opens_there" not in A.read("pick", text, say(OPEN))
    assert "opens_there" not in A.read("place", text.replace("stopped (in_the_way)", "reached"), say(OPEN))


# ------------------------------------------------------------------------------------------------ asking
def test_a_new_way_is_seen_and_an_old_one_is_not(tmp_path):
    run = a_run(tmp_path)
    A.build(run, want=WANT)
    rng = random.Random(2)
    srv = Server(lambda d: recorded(d).replace("0.15", "0.05") if d["lora_path"] == "it_0003" and rng.random() < 0.9 else recorded(d))
    k, line = asked(run, srv)
    n = len(k.qs)
    assert k.why is None and srv.most == 1 and k.other == 0
    count = A.Counter((c["lora_path"]) for c in srv.calls)
    assert count == {"it_0003": 2 * n, "it_0001": 4 * n}
    assert "MOVED comes slowly 0 ->" in line and "nothing" not in line and "same goal after a stop" not in line.split("not shown")[0]
    assert f"{6 * n} answers" in line and "corrected for 110 looks" in line
    shares = A.jsonl(run / "ask/shares.jsonl")
    assert {s["behaviour"] for s in shares if s["moved"]} == {"slow"} and all({"start", "share", "diff", "err", "z", "n"} <= set(s) for s in shares)
    before = len(srv.calls)
    asked(run, srv)
    assert len(srv.calls) == before                                                                            # what was answered is never asked again
    (run / "state.json").write_text(json.dumps({"serving": "it_0004"}))
    srv.names.append("it_0004")
    asked(run, srv, "it_0004")
    assert len(srv.calls) == before + 2 * n                                                                    # the start policy's answers are kept
    assert "it_0003 and it_0004 beside the start policy it_0001" in json.loads((run / "ask/line.json").read_text())["line"]


def test_it_ends_when_the_loop_serves_another_version_and_gives_way_to_a_queue(tmp_path):
    run = a_run(tmp_path)
    A.build(run, want=WANT)
    srv = Server(recorded, delay=0.01)
    threading.Timer(0.5, lambda: (run / "state.json").write_text(json.dumps({"serving": "it_0004"}))).start()
    k, line = asked(run, srv, start_reps=400)
    assert k.why == "it_0004 serves" and "ended early: it_0004 serves" in line and 0 < len(srv.calls) < 400
    full = Server(recorded, room=lambda: 9)                                                                     # one place left of ten: it is the drivers'
    (run / "state.json").write_text(json.dumps({"serving": "it_0003"}))
    k, _ = asked(run, full, max_s=1.2)
    assert k.why == "time is up" and not full.calls
    full = Server(recorded, waiting=lambda: 3)                                                                 # requests wait in the server's queue: nothing is asked
    (run / "state.json").write_text(json.dumps({"serving": "it_0003"}))
    k, line = asked(run, full, max_s=1.2)
    assert k.why == "time is up" and not full.calls and k.waited > 1


def test_a_pause_file_holds_it_until_it_is_gone(tmp_path, monkeypatch):
    run = a_run(tmp_path / "run")
    A.build(run, want=WANT)
    srv = Server(recorded)
    for f in (run / "ask/pause", tmp_path / "PAUSE"):
        monkeypatch.setenv("RUA_ASK_PAUSE", str(tmp_path / "PAUSE"))
        f.write_text("")
        n = len(srv.calls)
        k, _ = asked(run, srv, start_reps=400, max_s=1)
        assert len(srv.calls) == n and k.why == "time is up"
        f.unlink()
    k, _ = asked(run, srv)
    assert k.why is None and srv.calls


def test_answers_that_take_long_make_it_rest(tmp_path):
    run = a_run(tmp_path)
    A.build(run, want=WANT)
    srv = Server(recorded, delay=0.05)
    k, _ = asked(run, srv, slow_s=0.04, rest_s=0.3, max_s=1.5)
    assert k.rested >= 0.3 and k.why == "time is up" and len(srv.calls) <= 6 * 5


def test_after_one_error_500_nobody_asks_in_this_run_again(tmp_path):
    run = a_run(tmp_path)
    A.build(run, want=WANT)
    srv = Server(recorded)
    bad = Server(recorded, status=lambda d: 500 if len(srv.calls) == 0 else 200)
    k, line = asked(run, bad)
    assert len(bad.calls) == 1 and "HTTP 500" in k.why and (run / "ask/off").is_file() and "too few answers" in line
    assert A.main(["go", str(run), "--policy", srv.url, "--version", "it_0003"]) == 1 and not srv.calls
    (run / "ask/off").unlink()
    odd = Server(recorded, status=lambda d: 400 if "no. 1\n" in d["messages"][1]["content"][0]["text"] else 503 if len(odd.calls) > 40 else 200)
    k, line = asked(run, odd)
    assert "HTTP 503" in k.why and not (run / "ask/off").exists()


GO_ON = """import sys
sys.path.insert(0, sys.argv.pop(1))
from rua.rl_lab import ask
sys.exit(ask.main(sys.argv[1:]))
"""
PARENT = """import subprocess, sys, time
sys.path.insert(0, sys.argv.pop(1))
from rua.rl_lab.loop import die_with_parent
subprocess.Popen(sys.argv[1:], preexec_fn=die_with_parent)
time.sleep(60)
"""


@pytest.mark.parametrize("how", ["the child is told to stop", "the loop is killed"])
def test_a_question_that_was_put_is_always_waited_for(tmp_path, how):
    """One whose client leaves while it waits in the queue keeps its policy in use for ever."""
    run = a_run(tmp_path / "run")
    A.build(run, want=WANT)
    done = []
    srv = Server(lambda d: done.append(1) or recorded(d), delay=1.0)
    cmd = [sys.executable, "-B", "-c", GO_ON, str(REPO), "go", str(run), "--policy", srv.url, "--version", "it_0003"]
    p = subprocess.Popen([sys.executable, "-B", "-c", PARENT, str(REPO)] + cmd if how == "the loop is killed" else cmd)
    t0 = time.time()
    while len(srv.calls) < 2 and time.time() - t0 < 60:
        time.sleep(0.01)
    time.sleep(0.3)                                                                                            # the second question is under way
    (p.kill if how == "the loop is killed" else p.terminate)()
    p.wait(20)
    while not (run / "ask/line.json").is_file() or not json.loads((run / "ask/line.json").read_text())["end"]:
        assert time.time() - t0 < 80
        time.sleep(0.05)
    n = len(A.jsonl(run / "ask/answers.jsonl"))
    assert n == len(srv.calls) == len(done) < 6 and "told to stop" in json.loads((run / "ask/line.json").read_text())["line"]


def test_a_server_without_both_policies_is_left_alone(tmp_path):
    run = a_run(tmp_path)
    A.build(run, want=WANT)
    srv = Server(recorded, names=("it_0002", "it_0003"))
    k, _ = asked(run, srv, gone_s=1)
    assert not srv.calls and k.why == "no server holds both policies"


def test_a_policy_that_was_taken_away_is_never_asked_for(tmp_path):
    """A question for it would make SGLang load it again and throw another one out."""
    run = a_run(tmp_path)
    A.build(run, want=WANT)
    wrong = []
    srv = Server(recorded, status=lambda d: wrong.append(d["lora_path"]) or 200 if d["lora_path"] not in srv.names else 200, delay=0.01)
    threading.Timer(0.4, lambda: srv.names.remove("it_0001")).start()
    threading.Timer(2.0, lambda: srv.names.append("it_0001")).start()
    k, _ = asked(run, srv)
    assert k.why is None and len(srv.calls) == 6 * len(k.qs) and len(wrong) <= 1 and k.waited > 1                    # it was put back: all were asked
    srv.names.append("it_0004")
    (run / "state.json").write_text(json.dumps({"serving": "it_0004"}))
    threading.Timer(0.3, lambda: srv.names.remove("it_0004")).start()
    k, _ = asked(run, srv, "it_0004", gone_s=1)
    assert "does not hold it_0004 any more" in k.why and len(wrong) <= 1                                         # (one that had left already may still arrive)


# ------------------------------------------------------------------------------------------------ the figures
def made(policy, share, n=40, reps=2, seed=0, spread=0.3):
    """answers of a policy that does a thing with a chance of its own at every question"""
    r, out = random.Random(seed), []
    for q in range(n):
        p = min(1.0, max(0.0, share + random.Random(q).uniform(-spread, spread)))
        out += [{"q": f"q{q}", "v": policy, "h": {b: int(r.random() < p) for b in list(A.SAY)[:10] if b != "actions"}} for _ in range(reps)]
    return out


def test_luck_alone_moves_nothing(tmp_path):
    f = tmp_path / "answers.jsonl"
    hits = plain = 0
    for s in range(120):
        rows = made("it_0001", 0.4, reps=8, seed=s) + made("it_0002", 0.4, seed=1000 + s)
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        t = A.table(tmp_path, "it_0002", "it_0001", f)
        hits += any(r["moved"] for r in t["got"].values())
        plain += sum(abs(r["z"]) > 2 for r in t["got"].values())
    assert hits <= 2 and 20 <= plain <= 85                                                                      # 120 x 9 looks x 4.55 % = 49 by luck without the correction
    f.write_text("".join(json.dumps(r) + "\n" for r in made("it_0001", 0.4, reps=8) + made("it_0002", 0.75, seed=5)))
    t = A.table(tmp_path, "it_0002", "it_0001", f)
    assert all(r["moved"] and 0.02 < r["err"] < 0.09 for r in t["got"].values())
    n = A.null(tmp_path, "it_0001", deals=200, file=f)
    assert n["moved_ten_looks"] <= 0.1 and all(0.7 < x < 1.35 for x in n["spread_of_z"].values())


def test_every_version_asked_makes_the_bar_higher(tmp_path):
    f = tmp_path / "answers.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in made("it_0001", 0.4, reps=8) + [x for v in range(2, 42) for x in made(f"it_{v:04d}", 0.4, seed=v)]))
    assert A.table(tmp_path, "it_0005", "it_0001", f)["looks"] == 10 and A.table(tmp_path, "it_0041", "it_0001", f)["looks"] == 40
    assert A.newest(tmp_path, "it_0005", "it_0001") == ["it_0004", "it_0005"] and A.newest(tmp_path, "it_0002", "it_0001") == ["it_0002"]
    two = A.table(tmp_path, "it_0005", "it_0001", f, ["it_0004", "it_0005"])
    assert two["answers"][1] == 160 and two["looks"] == 10 and "it_0004 and it_0005 beside" in A.line(two)
    one = {str(q): {"slow": [0]} for q in range(30)}
    r = A.beside(one, {q: {"slow": [0, 0]} for q in one}, "slow")
    assert r["err"] == pytest.approx(0.5 / 60) and r["z"] == 0 and A.beside(dict(list(one.items())[:11]), one, "slow") is None


# ------------------------------------------------------------------------------------------------ in the loop
CHILD = "import json, os, sys, time\nrun, v = sys.argv[2], sys.argv[sys.argv.index('--version') + 1]\nopen(run + '/ask/started', 'a').write(v + ' ' + ' '.join(sys.argv[5:]) + ' pid ' + str(os.getpid()) + '\\n')\n"


def scrub(run):
    """What a run left behind, without its times and without the lines and the key of this program."""
    log = [re.sub(r"\[\d\d-\d\d [\d:]+\]|after [\d.]+ s|'(planned|live|calls)': \d+", "", x) for x in (run / "loop.log").read_text().splitlines() if "ask: " not in x and "asked: " not in x and "control: ask" not in x]
    s = json.loads((run / "state.json").read_text())
    s = {k: v for k, v in s.items() if k not in ("ask_said", "pid", "t", "opened", "rows", "until")}
    timed = {"t", "score_s", "train_s", "swap_s", "rollout_s"}
    return log, s, [{k: v for k, v in json.loads(x).items() if k not in timed} for x in (run / "rounds.jsonl").read_text().splitlines()], (run / "trained.txt").read_text()


def test_the_training_is_the_same_with_and_without(lab):
    code = LP.HERE
    (code / "ask.py").write_text(CHILD + "json.dump({'version': v, 'line': 'asked: ' + v}, open(run + '/ask/line.json', 'w'))\n")
    (code / "nocard.sh").write_text('exec "$@"\n')
    assert lab.start("--rounds", "4", "--frozen-share", "0.1") == 0
    assert not (lab.run / "ask").exists() and "ask_said" not in json.loads((lab.run / "state.json").read_text())      # off: no folder, no key, no line
    log = (lab.run / "loop.log").read_text()
    assert "ask: " not in log and "asked: " not in log
    off = scrub(lab.run)
    lab.run.rename(lab.run.with_name("off"))
    lab.srv.names[:], lab.srv.root = ["it_0000"], {}
    assert lab.start("--rounds", "4", "--frozen-share", "0.1", "--ask", "1") == 0
    assert (lab.run / "ask/started").is_file()
    for was, now in zip(off, scrub(lab.run)):
        assert now == was


@pytest.mark.parametrize("child", ["", "sys.exit(3)\n", "raise ValueError('x')\n", "time.sleep(600)\n"])
def test_rounds_go_on_whatever_becomes_of_the_child(lab, child):
    code = LP.HERE
    (code / "ask.py").write_text(CHILD + child + "json.dump({'version': v, 'line': 'asked: ' + v}, open(run + '/ask/line.json', 'w'))\n")
    (code / "nocard.sh").write_text('exec "$@"\n')
    t0 = time.time()
    lab.run.mkdir(exist_ok=True)
    (lab.run / "control.json").write_text(json.dumps({"ask": 1}))
    end = LP.Loop.wait

    def wait(self, k):                                                                                         # give a child that writes at once the time to do it: the real rounds last minutes
        end(self, k)
        self.finish_wait(0.4)
    LP.Loop.wait = wait
    try:
        assert lab.start("--rounds", "4", "--frozen-share", "0.1") == 0
    finally:
        LP.Loop.wait = end
    assert time.time() - t0 < 30 and [x.split(" ")[0] for x in lab.trained()] == ["it_0001", "it_0002", "it_0003"]
    got = (lab.run / "ask/started").read_text().splitlines()
    assert [x.split(" ")[0] for x in got] == ["it_0001", "it_0002", "it_0003"] and all("--start it_0000" in x for x in got)
    if "sleep" in child:                                                                                       # the loop is over and has killed its children: not this one, it may be in the middle of a question
        for x in got:
            os.kill(int(x.split(" pid ")[1]), 0)
            os.kill(int(x.split(" pid ")[1]), 9)
    log = (lab.run / "loop.log").read_text()
    assert ("asked: it_0001" in log and log.count("asked: it_0001") == 1) == (child == "") and "control: ask 0 -> 1" in log


def test_what_cannot_be_started_is_a_line_and_no_more(lab):
    code = LP.HERE
    (code / "ask.py").write_text(CHILD)
    child = LP.Loop.child
    LP.Loop.child = lambda self, cmd, out, env=None: (_ for _ in ()).throw(OSError("no more processes")) if any("ask.py" in str(c) for c in cmd) else child(self, cmd, out, env)
    try:
        assert lab.start("--rounds", "3", "--frozen-share", "0.1", "--ask", "1") == 0
    finally:
        LP.Loop.child = child
    assert len(lab.trained()) == 2 and (lab.run / "loop.log").read_text().count("ask: OSError: no more processes") == 2
    assert lab.start("--rounds", "4", "--ask", "1") == 0 and "only with --frozen-share: not asked" in (lab.run / "loop.log").read_text()
