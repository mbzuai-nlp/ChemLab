"""A policy server that will never let go of an adapter (run2) is started again; the training goes on by itself.  Stand-in servers only."""
import argparse, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pytest
REPO = Path(os.environ.get("RUA_REPO") or Path(__file__).resolve().parents[2])
sys.path[:0] = [str(REPO), str(REPO / "rua/rl_lab")]
from rua.rl_lab import loop as L  # noqa: E402
S = L.serving


def server(have, root, stuck=False, port=0):
    st = {"have": list(have), "stuck": stuck, "calls": [], "lock": threading.Lock(), "free": threading.Event()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def out(self, d): b = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): self.out({"data": [{"id": S.NAME}] + [{"id": n, "parent": S.NAME, "root": f"{root}/{n}/adapter_srv"} for n in st["have"]]})
        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); st["calls"].append((self.path, d["lora_name"]))
            with st["lock"]:                                                   # like SGLang: one change at a time, and a stuck unload keeps the lock
                if "unload" in self.path:
                    st["have"].remove(d["lora_name"])
                    if st["stuck"]: st["free"].wait(20)
                else: st["have"].append(d["lora_name"])
            try: self.out({"success": True})
            except OSError: pass
    h = ThreadingHTTPServer(("127.0.0.1", port), H); h.daemon_threads = True; threading.Thread(target=h.serve_forever, args=(0.02,), daemon=True).start()
    st["url"] = f"http://127.0.0.1:{h.server_address[1]}/v1"; st["stop"] = lambda: (st["free"].set(), h.shutdown(), h.server_close()); return st


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "PATIENCE_S", 0.4)
    for n in ("it_0000", "it_0001", "it_0002"): (tmp_path / n / "adapter_srv").mkdir(parents=True); (tmp_path / n / "adapter_srv/adapter_model.safetensors").write_bytes(b"x")
    return tmp_path


def the_loop(run, st, new):
    """The real swap / tick / finish_wait; only the start of a server is a stand-in (`new` begins to answer on the same port)."""
    o = L.Loop.__new__(L.Loop); o.run, o.urls, o.s, o.starting, o.down, o.said, o.starts = run, [st["url"]], {"serving": "it_0001"}, {}, {}, [], []
    o.a = argparse.Namespace(keep=2, retry_s=0.1, server_patience_s=20, server_dead_s=90, ensure="", ensure_s=1e9); o.t_server, o.t_ensure, o.ensuring = 0, time.time(), None
    o.log = o.said.append; o.save = lambda **k: o.s.update(k); (run / f"server_{st['url'].split(':')[2][:-3]}").mkdir()

    class Done:
        returncode = 0
        def poll(self): return 0
    def restart(u, why): o.starts.append(str(why)); st["stop"](); new.append(server([o.s["serving"]], run, port=int(u.split(":")[2][:-3]), stuck=o.again)); st.update(new[-1]); o.starting[u] = Done(); o.t_server = 0
    o.again = False; o.restart_server = restart; return o


def test_a_healthy_server_swaps_without_a_new_start(run):
    st, new = server(["it_0000", "it_0001"], run), []; o = the_loop(run, st, new); o.swap("it_0002")
    assert not o.starts and S.adapters(st["url"]) == ["it_0001", "it_0002"]; st["stop"]()


def test_a_server_that_never_lets_go_is_started_again_at_once(run):
    st, new = server(["it_0000", "it_0001"], run, stuck=True), []; o = the_loop(run, st, new); t0 = time.time(); o.swap("it_0002")
    assert len(o.starts) == 1 and "let go of it_0000" in o.starts[0] and time.time() - t0 < o.a.server_patience_s
    assert S.adapters(st["url"]) == ["it_0002"] and not o.starting and not o.down; st["stop"]()


def test_a_load_behind_a_stuck_unload_is_stuck_too(run):
    st = server(["it_0000", "it_0001"], run, stuck=True)
    with pytest.raises(S.Stuck): S.load(st["url"], run / "it_0002", 2)
    assert S.adapters(st["url"]) == ["it_0001"]                                # what run2 showed: it_0000 is off the list, the lock is held
    with pytest.raises(S.Stuck, match="did not take"): S.load(st["url"], run / "it_0002", 2)
    st["stop"]()


def test_tick_starts_a_stuck_server_again_without_waiting_for_silence(run):
    st, new = server(["it_0000", "it_0001"], run, stuck=True), []; o = the_loop(run, st, new); o.s["serving"] = "it_0002"; o.tick()
    assert len(o.starts) == 1; st["stop"]()


def test_a_slow_but_honest_unload_is_waited_for(run, monkeypatch):
    monkeypatch.setattr(S, "PATIENCE_S", 5); st, new = server(["it_0000", "it_0001"], run, stuck=True), []; o = the_loop(run, st, new); threading.Timer(0.8, st["free"].set).start(); o.swap("it_0002")
    assert not o.starts and S.adapters(st["url"]) == ["it_0001", "it_0002"]; st["stop"]()
