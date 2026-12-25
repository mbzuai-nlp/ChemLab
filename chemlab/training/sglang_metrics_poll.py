"""Poll the Prometheus /metrics of every SGLang server of this run into a JSONL log.

    python sglang_metrics_poll.py OUT.jsonl [--every 10] [--pid-root PID]

SGLang servers are found as listening TCP ports of processes under --pid-root (default: any process of this user) that
answer /metrics with `sglang:` lines.  Each line of OUT is {"t": unix time, "port": p, "m": {name{labels}: value}} with
the gauges and counters only (histogram buckets are dropped; their _sum and _count are kept).
"""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request


def descendants(root):
    out, todo = set(), [root]
    while todo:
        p = todo.pop()
        out.add(p)
        try:
            kids = open("/proc/%d/task/%d/children" % (p, p)).read().split()
        except OSError:
            kids = []
        todo += [int(k) for k in kids if int(k) not in out]
    return out


def ports(pids):
    res = set()
    txt = subprocess.run(["ss", "-ltnpH"], capture_output=True, text=True).stdout
    for l in txt.splitlines():
        m = re.search(r"\s(\*|\[::\]|\[::1\]|[\d.]+):(\d+)\s.*pid=(\d+)", l)
        if m and ("sglang" in l.lower()) and (pids is None or int(m.group(3)) in pids):
            host = m.group(1)
            host = "127.0.0.1" if host in ("*", "[::]", "[::1]", "0.0.0.0") else host
            res.add((host, int(m.group(2))))
    return res


def scrape(addr):
    host, port = addr
    try:
        with urllib.request.urlopen("http://%s:%d/metrics" % (host, port), timeout=2) as r:
            body = r.read().decode(errors="replace")
    except Exception:
        return None
    if "sglang:" not in body:
        return None
    m = {}
    for l in body.splitlines():
        if not l.startswith("sglang:") or "_bucket{" in l:
            continue
        k, _, v = l.rpartition(" ")
        try:
            m[k] = float(v)
        except ValueError:
            pass
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--every", type=float, default=10.0)
    ap.add_argument("--pid-root", type=int, default=None)
    a = ap.parse_args()
    known, bad, last_scan = set(), {}, 0.0
    with open(a.out, "a") as f:
        while True:
            now = time.time()
            if now - last_scan > 60 or not known:
                pids = descendants(a.pid_root) if a.pid_root else None
                if a.pid_root and not os.path.exists("/proc/%d" % a.pid_root):
                    return
                for p in ports(pids) - known:
                    if bad.get(p, 0) > now - 300:
                        continue
                    if scrape(p) is not None:
                        known.add(p)
                    else:
                        bad[p] = now
                last_scan = now
            for p in sorted(known):
                m = scrape(p)
                if m is None:
                    continue
                f.write(json.dumps({"t": round(now, 1), "port": p[1], "m": m}) + "\n")
            f.flush()
            time.sleep(a.every)


if __name__ == "__main__":
    main()
