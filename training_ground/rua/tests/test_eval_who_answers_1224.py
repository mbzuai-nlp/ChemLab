"""12-24 (an earlier check met it with stand-ins): evaluate.py --name was only a folder's name.  it_0002 loaded, then it_0000 (serving.py load takes newer ones off), then both examined: the exam called it_0002 was
answered by it_0000, 167 of 167 replies, exit 0.  Now the servers are asked who answers, before anything is written and at the end, and the drivers' rows of every reply are counted.
Played with the real serving.py and policy.py on a small server; no simulator: "ensure" plays the drivers, whose replies come from whatever policy the server gives at that moment."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rua.rl_lab import evaluate as EV, fleet as FL, policy as PO, serving as SV


class Server:
    """the policy server's part that counts here: which adapters it has, load, unload"""
    def __init__(self):
        have = self.have = {}

        class H(BaseHTTPRequestHandler):
            def say(self, x):
                b = json.dumps(x).encode()
                self.send_response(200), self.send_header("Content-Length", str(len(b))), self.end_headers(), self.wfile.write(b)

            def do_GET(self):
                self.say({"data": [{"id": SV.NAME}, *({"id": n, "parent": SV.NAME, "root": f} for n, f in have.items())]})

            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                have.pop(b["lora_name"], None)
                if self.path.startswith("/load"):
                    have[b["lora_name"]] = b["lora_path"]
                self.say({"success": True})

            def log_message(self, *a):
                pass
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def end(self):
        self.http.shutdown(), self.http.server_close()


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    """.run(name, ..) holds an exam; .plays: what happens at the servers while the drivers play, one step after the other; a reply is written after each"""
    monkeypatch.delenv("RUA_LOCAL_URL", raising=False)
    monkeypatch.delenv("RL_CKPT", raising=False)

    class Lab:
        servers, plays, ensured = [Server(), Server()], [None], 0

        def policy(self, run, name):
            d = tmp_path / run / name
            (d / "adapter_srv").mkdir(parents=True, exist_ok=True)
            (d / "adapter_srv" / "adapter_model.safetensors").touch()
            return d

        def load(self, name, run="RUN", at=(0, 1)):
            for i in at:
                SV.load(self.servers[i].url, self.policy(run, name))

        def run(self, name, *more, urls=None):
            rc = EV.main(["run", "--run", str(tmp_path / "ev"), "--name", name, "--slots", "301-302", "--strict", "0", "--poll-s", "0", "--policy", ",".join(urls or [s.url for s in self.servers]), *more])
            self.said = capsys.readouterr().out
            return rc

        def result(self, name):
            return FL.read(tmp_path / "ev" / name / "result.json")

        def there(self, name):
            return (tmp_path / "ev" / name).exists()
    lab = Lab()

    def ensure(argv):
        lab.ensured += 1
        R = EV.Path(argv[argv.index("--run") + 1])
        for s in FL.read(R / "fleet.json")["slots"]:
            d = R / "drivers" / f"slot{s}"
            d.mkdir(parents=True, exist_ok=True)
            FL.write(d / "progress.json", {"state": "done"})
        for step in lab.plays:
            who = PO.newest_adapter(SV.adapters(lab.servers[0].url)) or "base"
            with open(d / "samples_r0000.jsonl", "a") as f:
                f.write(json.dumps({"messages": [], "meta": {"policy": who}}) + "\n")
            if step:
                step()
    monkeypatch.setattr(FL, "main", ensure)
    monkeypatch.setattr(FL, "health", lambda port: None)
    monkeypatch.setattr(FL, "others", lambda *a: {})
    yield lab
    for s in lab.servers:
        s.end()


def test_one_policy_its_exam_then_the_next(lab, tmp_path):
    for n in ("it_0002", "it_0000"):                        # the older one second: load takes the newer one off
        lab.load(n)
        assert lab.run(n, "--of", str(tmp_path / "RUN")) == 0, lab.said
        assert lab.result(n)["answered_by"] == {"policy": n, "folder": str(tmp_path / "RUN" / n), "replies": {n: 1}}
        assert f"{n}: {n} answers" in lab.said


def test_two_policies_loaded_then_both_examined(lab):
    """the case it was found by"""
    lab.load("it_0002"), lab.load("it_0000")
    assert lab.run("it_0002") == 2 and "it_0000" in lab.said and "load it first" in lab.said
    assert not lab.there("it_0002") and not lab.ensured     # nothing written, nothing started
    assert lab.run("it_0000") == 0
    lab.load("it_0002")
    assert lab.run("it_0002") == 0 and lab.result("it_0002")["answered_by"]["replies"] == {"it_0002": 1}


@pytest.mark.parametrize("back", (False, True))
def test_a_change_in_the_middle_gives_no_result(lab, back):
    lab.load("it_0002")
    lab.plays = [lambda: lab.load("it_0003"), lambda: SV.unload(lab.servers[0].url, "it_0003") or SV.unload(lab.servers[1].url, "it_0003") if back else None]
    assert lab.run("it_0002") == 3 and not lab.result("it_0002")
    assert "refused" in lab.said and "it_0003" in lab.said
    lab.plays = [None]                                      # going on with it does not wash it clean, whoever is loaded now
    lab.load("it_0002")
    assert lab.run("it_0002") == 2 and not lab.result("it_0002") and "1 of it_0003" in lab.said


def test_another_runs_policy_of_the_same_name(lab, tmp_path):
    lab.policy("RUN", "it_0000")
    lab.load("it_0000", run="OTHER")
    assert lab.run("it_0000", "--of", str(tmp_path / "RUN")) == 2 and str(tmp_path / "OTHER" / "it_0000") in lab.said and not lab.there("it_0000")
    assert lab.run("other_it_0000", "--of", str(tmp_path / "RUN")) == 0      # said so: fine
    lab.plays = [lambda: lab.load("it_0000", run="RUN")]
    assert lab.run("again_it_0000") == 3 and not lab.result("again_it_0000")            # the same name, another folder, in the middle


def test_servers_that_differ_or_do_not_answer(lab):
    lab.load("it_0002", at=(0,)), lab.load("it_0001", at=(1,))
    assert lab.run("it_0002") == 2 and "do not serve the same" in lab.said
    assert lab.run("after") == 2                            # a mixture under any name
    assert lab.run("it_0002", urls=[lab.servers[0].url]) == 0
    gone = Server()
    gone.end()
    assert lab.run("b", urls=[gone.url]) == 2 and "does not say which policy" in lab.said and not lab.there("b")


def test_a_server_ended_after_the_last_reply(lab):
    """taken down before the exam looks again: the replies tell who answered"""
    s = Server()
    SV.load(s.url, lab.policy("RUN", "it_0004"))
    lab.servers = [s, *lab.servers]
    lab.plays = [s.end]
    s.end, end = (lambda: end()), s.end
    assert lab.run("it_0004", urls=[s.url]) == 0 and lab.result("it_0004")["answered_by"]["replies"] == {"it_0004": 1}
    s.end = lambda: None


def test_names_that_are_labels(lab):
    lab.load("it_0043")
    for n in ("after", "exit_12", "run4_it_0043", "it_43"):
        assert lab.run(n) == 0 and lab.result(n)["answered_by"]["policy"] == "it_0043" and f"{n}: it_0043 answers" in lab.said
    assert lab.run("run4_it_0061") == 2
    for s in lab.servers:
        SV.unload(s.url, "it_0043")
    assert lab.run("it_0043") == 2 and not lab.there("it_0043") and SV.NAME in lab.said            # no adapter there: the bare model would have answered
    assert lab.run("bare") == 0 and lab.result("bare")["answered_by"]["replies"] == {"base": 1}


def test_an_exam_without_a_policy_asks_no_server(lab):
    lab.plays = []
    for m in ("nothing", "random"):
        assert lab.run(f"it_0001_{m}", "--model", m, urls=["http://127.0.0.1:9/v1"]) == 0 and "answered_by" not in lab.result(f"it_0001_{m}")
