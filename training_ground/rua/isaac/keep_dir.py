"""12-16: the default kept-checkpoint directory of a lab-physics host, the same as rua/isaac/pool.py keep_env:
RUA_CACHE/states/keep/<build>/sw<sha1 of EB_PHYS1214 + every EB_PHYS1214_* value, sorted>[:8]/<owner>_s<slot>.
Reads the environment (RUA_OVERLAY, RUA_GUARD_OWNER, RUA_GUARD_SLOT); creates the directory and switches.txt; prints the path."""
import hashlib
import os
import pathlib
import re

e = os.environ
sw = "\n".join(f"{k}={e[k]}" for k in sorted(e) if k == "EB_PHYS1214" or k.startswith("EB_PHYS1214_"))
tag = "sw" + hashlib.sha1(sw.encode()).hexdigest()[:8]
build = re.sub(r"[^A-Za-z0-9_.-]", "_", e.get("RUA_OVERLAY") or "pt1214_c16d_balfront_s1")   # 12-19: launch.sh default
who = re.sub(r"[^A-Za-z0-9_.-]", "_", e.get("RUA_GUARD_OWNER", "?"))
d = pathlib.Path(e.get("RUA_CACHE") or pathlib.Path(e.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache") / "rua") / "states" / "keep" / build / tag / f"{who}_s{e.get('RUA_GUARD_SLOT', '1')}"
try:
    d.mkdir(parents=True, exist_ok=True)
    (d.parent / "switches.txt").write_text((sw or "(EB_PHYS1214 unset: the build's defaults)") + "\n")
except OSError:
    pass
print(d)
