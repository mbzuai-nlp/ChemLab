"""Many simulators, one UE5 renderer.

The render server draws for one client at a time.  This broker takes any number of clients (Ue5Frames with CHEMLAB_UE5_PORT set to the
broker's port), holds ONE connection to the server and passes the requests on one by one, first come first served.  Each client keeps its
own cameras and body list (SETUP); every reply goes back to the request it belongs to.  All clients must show the same scene, and each
request must carry every moving body of it (a body that is left out stays where the last request put it).

    python broker.py [--port 18992] [--upstream 127.0.0.1:18990] [--log FILE.jsonl]        listens on 127.0.0.1 only
"""
from __future__ import annotations

import argparse
import json
import queue
import socket
import threading
import time

import clrb_protocol as P


class Broker:
    def __init__(self, port=18992, upstream=("127.0.0.1", 18990), log_path=None, timeout_s=60.0):
        self.port, self.upstream, self.timeout_s = int(port), tuple(upstream), float(timeout_s)
        self.q = queue.Queue()
        self.up = self.up_rx = None
        self.up_setup = None                     # json of the SETUP the renderer has now
        self.seq = 0
        self.log = open(log_path, "a", buffering=1) if log_path else None
        self.stop = threading.Event()
        self.n_clients = 0
        self.lock = threading.Lock()
        self.ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.ls.bind(("127.0.0.1", self.port))
        self.ls.listen(128)
        self.port = self.ls.getsockname()[1]

    # ------------------------------------------------------------------ upstream (one connection, one worker)
    def _connect(self):
        c = socket.create_connection(self.upstream, timeout=self.timeout_s)
        c.settimeout(self.timeout_s)
        P.tune_socket(c)
        self.up, self.up_rx, self.up_setup = c, P.Receiver(c), None

    def _drop_up(self):
        if self.up is not None:
            try:
                self.up.close()
            except OSError:
                pass
        self.up = self.up_rx = self.up_setup = None

    def _worker(self):
        while not self.stop.is_set():
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            client, m, t_in, done = item
            rec = {"client": client["id"], "type": int(m.type), "step": int(m.step), "wait_ms": round((time.perf_counter() - t_in) * 1e3, 2)}
            for attempt in (0, 1):            # a renderer restarted since the last request: reconnect once and send again
                try:
                    self._forward(client, m, done, rec)
                    break
                except (OSError, ConnectionError, ValueError) as exc:
                    self._drop_up()
                    if attempt == 0 and not isinstance(exc, ValueError) and not rec.get("sent_ok"):
                        rec["retried"] = f"{type(exc).__name__}: {exc}"[:200]
                        continue
                    rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    done.put((P.CTRL, int(m.step), {"cmd": "error", "error": "broker: " + rec["error"]}, b""))
            rec["t"] = round(time.time(), 3)
            rec["q_after"] = self.q.qsize()
            if self.log:
                self.log.write(json.dumps(rec) + "\n")

    def _forward(self, client, m, done, rec):
        if self.up is None:
            self._connect()
            rec["reconnect"] = True
        if m.type == P.POSES:
            key = json.dumps(client["setup"], sort_keys=True)
            if client["setup"] is None:
                raise ValueError("POSES before SETUP")
            if key != self.up_setup:
                P.send_msg(self.up, P.SETUP, 0, client["setup"])
                self.up_setup = key
                rec["setup_sent"] = True
        self.seq += 1
        sid = self.seq
        meta = dict(m.meta)
        if "step" in meta:
            meta["step"] = sid
        t0 = time.perf_counter()
        P.send_msg(self.up, m.type, sid, meta, bytes(m.body))
        r = self.up_rx.recv()
        rec["rtt_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        if r.step != sid:
            raise ConnectionError(f"renderer replied to request {r.step}, expected {sid}")
        rmeta = dict(r.meta)
        if "step" in rmeta:
            rmeta["step"] = int(m.step)
        rec.update({k: r.meta.get(k) for k in ("render_ms", "pose_ms") if k in r.meta})
        rec["bytes"] = len(r.body)
        done.put((r.type, int(m.step), rmeta, bytes(r.body)))

    # ------------------------------------------------------------------ clients (one thread each)
    def _client(self, conn, addr):
        with self.lock:
            self.n_clients += 1
            cid = self.n_clients
        client = {"id": cid, "setup": None}
        conn.settimeout(None)
        P.tune_socket(conn)
        rx = P.Receiver(conn)
        done = queue.Queue()
        try:
            while not self.stop.is_set():
                m = rx.recv()
                if m.type == P.SETUP:
                    client["setup"] = dict(m.meta)
                    continue
                if m.type == P.CTRL and m.meta.get("cmd") in ("bye", "shutdown"):
                    break                                  # a client never shuts the renderer down through the broker
                self.q.put((client, m, time.perf_counter(), done))
                t, step, meta, body = done.get()
                P.send_msg(conn, t, step, meta, body)
        except (OSError, ConnectionError, ValueError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def serve_forever(self):
        threading.Thread(target=self._worker, daemon=True).start()
        self.ls.settimeout(1.0)
        while not self.stop.is_set():
            try:
                c, addr = self.ls.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._client, args=(c, addr), daemon=True).start()

    def close(self):
        self.stop.set()
        try:
            self.ls.close()
        except OSError:
            pass
        if self.up is not None:
            try:
                P.send_msg(self.up, P.CTRL, 0, {"cmd": "bye"})
            except OSError:
                pass
        self._drop_up()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Let many clients share one UE5 render server.")
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--upstream", default="127.0.0.1:18990")
    ap.add_argument("--log", default=None)
    a = ap.parse_args(argv)
    h, p = a.upstream.rsplit(":", 1)
    b = Broker(a.port, (h, int(p)), a.log)
    print(f"broker 127.0.0.1:{b.port} -> {h}:{p}", flush=True)
    try:
        b.serve_forever()
    finally:
        b.close()


if __name__ == "__main__":
    main()
