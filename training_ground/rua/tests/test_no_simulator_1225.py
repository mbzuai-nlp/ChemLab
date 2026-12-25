"""The driver of a whole job by hand (python -m rua.host2.wholetask labtask) when no simulator stands at the port: it asks once before it begins, says which address
did not answer and which command starts one, and ends with 4.  Anything that answers lets it go on as before; a training's driver (--gate) is not asked.  No simulator."""
import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from rua.host2 import wholetask as W

TASK = "l6_lab3_calcination"


def _closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def host():
    """-> f(status, body): the port of a stand-in that gives this answer to every question; f.asked: what it was asked."""
    up, asked = [], []

    def start(status=200, body=b'{"ok": true}'):
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                asked.append(self.path)
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        up.append(srv)
        return srv.server_address[1]

    start.asked = asked
    yield start
    for srv in up:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def ran(monkeypatch):
    """The job itself is not played: what it was called with, and the record it would give."""
    from rua.host2.labtask import run as LR
    calls = []
    monkeypatch.setenv("RUA_RESULTS", "")                # main() sets it when it is not there: put back afterwards
    monkeypatch.setattr(LR, "run_labtask", lambda c, task, *_a, **_k: calls.append(task) or {"ep": None, "end": calls_end[0]})
    calls_end = ["task_finished"]
    calls_of = type("Calls", (), {"tasks": calls, "end": calls_end})
    return calls_of


def _args(port, out, *more):
    return ["labtask", "--port", str(port), "--task", TASK, "--model", "nothing", "--on-fail", "assist", "--doable", "off", "--out", str(out), *more]


def test_nobody_at_the_port_is_said_in_one_line_and_nothing_is_begun(ran, capsys, tmp_path):
    port = _closed_port()
    assert W.main(_args(port, tmp_path / "out")) == 4
    said = capsys.readouterr()
    assert said.out == "" and said.err.count("\n") == 1
    assert f"No simulator answers at http://127.0.0.1:{port} " in said.err
    assert f"RL_LAB=room:lab3 rua/rl_lab/host_up.sh 1 0 {port}" in said.err            # the room of the job
    assert ran.tasks == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("status, body", [(200, b'{"ok": true}'), (503, b'{"error": "BUSY"}'), (200, b"no json")])
def test_whatever_answers_lets_the_job_begin(host, ran, capsys, tmp_path, status, body):
    assert W.main(_args(host(status, body), tmp_path / "out")) == 0
    assert ran.tasks == [TASK] and host.asked == ["/rua/health"]                         # asked once
    assert capsys.readouterr().err == ""


def test_a_simulator_that_is_lost_later_is_an_infra_error_as_before(host, ran, capsys, tmp_path):
    ran.end[0] = "infra_error"
    assert W.main(_args(host(), tmp_path / "out")) == 0
    assert json.loads(capsys.readouterr().out)["end"] == "infra_error"


def test_a_training_s_driver_is_not_asked(ran, monkeypatch, tmp_path):
    from rua.host2.labtask import gate as GT
    seen = []
    monkeypatch.setattr(GT, "drive", lambda c, task, *_a, **_k: seen.append(task) or {"state": "done"})
    assert W.main(_args(_closed_port(), tmp_path / "out", "--gate", str(tmp_path / "gate"))) == 0
    assert seen == [TASK] and ran.tasks == []


def test_from_the_command_line(tmp_path):
    port, code = _closed_port(), Path(W.__file__).resolve().parents[2]
    p = subprocess.run([sys.executable, "-B", "-m", "rua.host2.wholetask", *_args(port, tmp_path / "out")], cwd=code, capture_output=True, text=True, timeout=120,
                       stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONPATH=str(code)))
    assert p.returncode == 4 and "Traceback" not in p.stderr
    assert [l for l in p.stderr.splitlines() if l.startswith("No simulator answers at")]
