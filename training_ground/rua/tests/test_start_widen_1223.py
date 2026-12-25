"""a simulator can be started on its own cores from a shell that is held on others (rua/host2/start_host2.py widen)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CODE = """
import os, subprocess, sys
sys.path.insert(0, %r)
from rua.host2 import start_host2 as S
want, few = sys.argv[1], set(map(int, sys.argv[2].split(",")))
os.sched_setaffinity(0, few)
ask = lambda: subprocess.run(["numactl", "--physcpubind=" + want, sys.executable, "-c", "import os; print(sorted(os.sched_getaffinity(0)))"], capture_output=True, text=True)
a = ask()
held = S.widen()
b = ask()
print(a.returncode, held, b.returncode, b.stdout.strip(), S.widen())
""" % str(REPO)


@pytest.mark.skipif(shutil.which("numactl") is None or (os.cpu_count() or 1) < 4, reason="needs numactl and four processors")
def test_its_own_cores_from_a_shell_held_on_others():
    n = os.cpu_count()
    r = subprocess.run([sys.executable, "-B", "-c", CODE, str(n - 1), "0,1"], capture_output=True, text=True, timeout=60)
    assert r.stdout.split(None, 2)[:2] == ["1", "True"], r.stdout + r.stderr          # refused before
    assert r.stdout.strip() == f"1 True 0 [{n - 1}] False", r.stdout + r.stderr


def test_it_is_asked_only_for_a_pinned_start_and_after_the_cores_are_chosen():
    s = (REPO / "rua/host2/start_host2.py").read_text()
    assert s.count("        widen()\n") == 1
    assert s.index("CORES.choose(") < s.index("        widen()\n") < s.index('"isaac_guard.sh"') if '"isaac_guard.sh"' in s else s.index("CORES.choose(") < s.index("        widen()\n") < s.index('isaac_guard.sh"), "start"')
