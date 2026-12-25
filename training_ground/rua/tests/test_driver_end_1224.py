"""fleet.driver_down ends a driver between two questions to the policy server, never within one: an asker that leaves while it waits in SGLang's queue keeps its policy in use for ever."""
import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rua.rl_lab import fleet as F

ASK = """import json, sys, time, urllib.request
f = open(sys.argv[2] + "/rows.jsonl", "a")
while True:
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/x", data=b"q" * 100000), timeout=60).read()
    f.write(json.dumps({"r": len(r), "pad": "x" * 100000}) + "\\n"); f.flush()
    time.sleep(.4)
"""


@pytest.fixture
def server():
    cut, open_now = [], []

    class H(BaseHTTPRequestHandler):
        slow = 1.0

        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.connection.settimeout(.02)
            t0 = time.time()
            open_now.append(1)
            while time.time() - t0 < H.slow:
                try:
                    if self.connection.recv(1, socket.MSG_PEEK) == b"":
                        cut.append(time.time() - t0)
                        return
                except OSError:
                    pass
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok" * 1000)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], H, cut, open_now
    srv.shutdown()


def driver(tmp_path, port, s, plan=None):
    (tmp_path / "ask.py").write_text(ASK)
    (tmp_path / "fleet.json").write_text(json.dumps(plan or {"slots": {}, "policy": [f"http://127.0.0.1:{port}/v1"]}))
    d = F.driver_dir(tmp_path, s)
    d.mkdir(parents=True)
    p = subprocess.Popen([sys.executable, "-B", str(tmp_path / "ask.py"), str(port), str(d), "rua.host2.wholetask"])
    (d / "driver.pid").write_text(str(p.pid))
    return p, d


def asked(open_now, n, within=20):
    t0 = time.time()
    while len(open_now) < n and time.time() - t0 < within:
        time.sleep(.01)
    assert len(open_now) >= n


def test_an_open_question_is_answered_first(tmp_path, server):
    port, _h, cut, on = server
    ps = [driver(tmp_path / f"r{s}", port, s) for s in (1, 2, 3)] if [(tmp_path / f"r{s}").mkdir() for s in (1, 2, 3)] else []
    asked(on, 3)
    ends = [threading.Thread(target=F.driver_down, args=(tmp_path / f"r{s}", s)) for s in (1, 2, 3)]
    [(t.start(), time.sleep(.2)) for t in ends]
    [t.join(15) for t in ends]
    assert [p.wait(5) for p, _ in ps] == [-15] * 3 and not cut
    for _, d in ps:
        rows = (d / "rows.jsonl").read_text()
        assert rows.endswith("}\n") and all(json.loads(z)["r"] == 2000 for z in rows.splitlines())


def test_not_longer_than_said(tmp_path, server, monkeypatch, capfd):
    port, H, cut, on = server
    H.slow = 30.0
    monkeypatch.setattr(F, "ASK_S", 1.0)
    p, _ = driver(tmp_path, port, 7)
    asked(on, 1)
    t0 = time.time()
    assert F.driver_down(tmp_path, 7) is True
    assert p.wait(5) == -15 and time.time() - t0 < 4 and "slot 7: its question was still open" in capfd.readouterr().err


@pytest.mark.parametrize("ask_s, plan", [(0.0, None), (60.0, {"slots": {"7": {"card": 0}}})])
def test_off_or_no_policy_server_is_the_old_way(tmp_path, server, monkeypatch, ask_s, plan):
    port, H, cut, on = server
    H.slow = 30.0
    monkeypatch.setattr(F, "ASK_S", ask_s)
    p, _ = driver(tmp_path, port, 7, plan)
    asked(on, 1)
    t0 = time.time()
    assert F.driver_down(tmp_path, 7) is True and p.wait(5) == -15 and time.time() - t0 < 1.5


def test_a_slot_with_a_server_of_its_own(tmp_path, server):
    port, H, cut, on = server
    p, _ = driver(tmp_path, port, 7, {"slots": {"7": {"policy": f"http://127.0.0.1:{port}/v1"}}, "policy": ["http://127.0.0.1:1/v1"]})
    asked(on, 1)
    F.driver_down(tmp_path, 7)
    assert p.wait(5) == -15 and not cut


def test_one_that_does_not_run(tmp_path):
    assert F.driver_down(tmp_path, 3) is False
