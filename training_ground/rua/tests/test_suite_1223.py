"""the suite itself (rua/rl_lab/suite.sh, suite.py, nocard.sh) on a small tree in a strange place.

It works in the tree it lies in; no test sees a card driver; the tests run in a picture; what passed is run again when, and only when, something it looked at is different:
a module, a data file, a file that was not there, a folder's list, what a child process or a script read; a failure is told apart: broken, by chance, others were writing,
known in the frozen version."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RL = Path(__file__).resolve().parents[1] / "rl_lab"
FILES = ("suite.sh", "suite.py", "suite_worker.py", "suite_rec.c", "suite_nocard.c", "nocard.sh")
A = '''import ctypes, json, os, subprocess
from pathlib import Path
from rua import plan
HERE = Path(__file__).resolve()
def test_tree(): assert str(HERE).startswith(os.environ["LAB_STORE"]) and "elsewhere" not in str(HERE)
def test_no_card():
    for n in ("libcuda.so", "libcuda.so.1"): assert ctypes.CDLL(n).cuInit(0) == 100
    for n in ("libnvidia-ml.so", "libnvidia-ml.so.1"): assert ctypes.CDLL(n).nvmlInit_v2() == 9
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
def test_plan(): assert plan.value() == 3
def test_script(): assert subprocess.run(["bash", str(HERE.parents[1] / "say.sh")], capture_output=True, text=True).stdout.strip() == "7"
def test_hidden(): assert not (HERE.parents[1] / "switch.txt").exists()
def test_list(): assert len([f for f in os.listdir(HERE.parents[1] / "rows")]) == 1
'''


@pytest.fixture()
def lab(tmp_path):
    t = tmp_path / "elsewhere/lab"
    for d in ("rua/rl_lab", "rua/tests", "rua/rows"):
        (t / d).mkdir(parents=True)
    for f in FILES:
        shutil.copy2(RL / f, t / "rua/rl_lab" / f)
    for f in ("where.sh", "where.py"):
        shutil.copy2(RL.parent / f, t / "rua" / f)
    for f, s in {"rua/__init__.py": "", "rua/plan.py": f"import json\nfrom pathlib import Path\nTREE = '{t}'\ndef value(): return json.loads((Path(TREE) / 'rua/plan.json').read_text())['v']\n",
                 "rua/plan.json": '{"v": 3}', "rua/say.sh": "cat $(dirname $0)/seven.txt\n", "rua/seven.txt": "7\n", "rua/rows/a.md": "a", "rua/tests/test_a.py": A,
                 "rua/tests/test_b.py": "def test_b(): assert True\n"}.items():
        (t / f).write_text(s)
    store = tmp_path / "store"
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUITE_")}
    env.update(SUITE_STORE=str(store), LAB_STORE=str(store), RL_SIM_PY=sys.executable, TMPDIR=str(tmp_path))
    n = [0]

    def run(*a, **over):
        r = subprocess.run(["bash", str(t / "rua/rl_lab/suite.sh"), "--jobs", "2", *a], cwd="/", env={**env, **over}, capture_output=True, text=True, timeout=200)
        n[0] += 1
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-1500:]
        assert last.startswith("suite: "), r.stdout + r.stderr
        return r.returncode, last, r.stdout

    def write(f, s):
        """as an editor does: a new file in the place of the old one"""
        (t / f).with_name("new~").write_text(s)
        os.replace((t / f).with_name("new~"), t / f)

    return t, run, write


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler (gcc): without it the suite runs, but remembers nothing")
def test_runs_where_it_lies_and_again_only_what_can_be_different(lab):
    t, run, write = lab
    code, last, out = run()
    assert code == 0 and "7 passed, 0 failed, 2 files" in last, out
    code, last, _ = run()
    assert code == 0 and "7 passed, 0 failed, 2 files (0 run; 2 with 7 tests read nothing" in last, last
    changes = [("rua/plan.json", '{"v": 4}', "test_plan"), ("rua/seven.txt", "8\n", "test_script"), ("rua/plan.py", None, "test_plan"), ("rua/switch.txt", "1", "test_hidden"),
               ("rua/rows/b.md", "b", "test_list")]
    for f, new, test in changes:
        old = (t / f).read_text() if (t / f).exists() else None
        write(f, new if new is not None else old.replace("['v']", "['v'] + 1"))
        code, last, out = run()
        assert code == 1 and "6 passed, 1 failed (1 NEW: " in last and f"test_a.py::{test}" in last and "(1 run; 1 with 1 tests" in last, (f, out)
        said = "rua/rows/ (its list)" if test == "test_list" else f
        assert "this file passed at" in out and said in out.split("changed since: ")[1].splitlines()[0], out
        write(f, old) if old is not None else (t / f).unlink()
        code, last, _ = run()                               # as it was: the pass of before counts again
        assert code == 0 and "(0 run; 2 with 7" in last, last
    write("rua/tests/test_b.py", "def test_b(): assert True\ndef test_c(): assert True\n")
    assert "8 passed, 0 failed, 2 files (1 run" in run()[1]
    code, last, _ = run("--full")
    assert code == 0 and "8 passed, 0 failed, 2 files, " in last, last
    write("rua/other.py", "x = 1\n")                         # nobody names it
    assert "8 passed" in run()[1] and "(0 run" in run()[1]


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler (gcc): without it the suite runs, but remembers nothing")
def test_mine_named_tests_and_the_three_kinds_of_failure(lab, tmp_path):
    t, run, write = lab
    write("rua/tests/test_c.py", "import os\ndef test_known(): assert False\ndef test_chance():\n    p = os.environ['ONCE']\n    if not os.path.exists(p): open(p, 'w').close(); assert 0\n")
    frozen = tmp_path / "frozen/code"
    shutil.copytree(t, frozen)
    (frozen / "rua/plan.py").write_text((t / "rua/plan.py").read_text().replace(str(t), str(frozen)))                       # (as freeze_code.sh does)
    once = str(tmp_path / "once")
    write("rua/plan.json", '{"v": 5}')
    code, last, out = run(SUITE_FROZEN=str(frozen), ONCE=once)
    assert code == 1 and "2 failed (1 NEW: rua/tests/test_a.py::test_plan; 1 known, also on frozen/code: rua/tests/test_c.py::test_known)" in last, out
    write("rua/tests/test_c.py", (t / "rua/tests/test_c.py").read_text().replace("def test_known(): assert False\n", ""))
    write("rua/plan.json", '{"v": 3}')
    os.unlink(once)
    code, last, out = run(ONCE=once)
    assert code == 0 and "8 passed, 0 failed, 1 unsteady, 3 files" in last and "test_c.py: test_chance" in out, out
    code, last, _ = run("--mine", str(t / "rua/plan.json"), "--list", ONCE=once)
    assert "would run 0 of 1 files that can reach your 1 files (of 3); 1 are unchanged" in last, last
    code, last, _ = run("--mine", "rua/say.sh", "--full")
    assert "6 passed, 0 failed, 1 files that can reach" in last, last
    code, last, _ = run("rua/tests/test_a.py::test_plan", str(t / "rua/tests/test_b.py"), ONCE=once)
    assert "2 passed, 0 failed, 2 files (1 run; 1 with 1 tests" in last, last


def test_a_place_that_served_another_tree_has_that_ones_files_no_more(tmp_path):
    """12-24: the links beside rua/ (a cut's HOST_UP_LIVE.txt, PLAN_ENV) went on pointing into the tree that the place had served before."""
    for n, more in (("one", "OLD.txt"), ("two", "NEW.txt")):
        for f, s in {"rua/plan.py": f"NAME = '{n}'\n", "HOST_UP_LIVE.txt": n, more: n}.items():
            (tmp_path / n / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / n / f).write_text(s)
    (tmp_path / "two/rua/results").mkdir()
    (tmp_path / "store/slots").mkdir(parents=True)
    for i in range(100):                               # every place has served some tree: a new one gets the first of them
        (tmp_path / f"store/slots/{i:02d}.of").write_text("/an/older/tree")
    code = """import sys; sys.path.insert(0, sys.argv[1]); import os, suite
for n in ("one", "two", "one"):
    p = suite.Picture(sys.argv[2] + "/" + n); p.take(); c = str(p.code)
    print(n, open(c + "/HOST_UP_LIVE.txt").read(), "NAME = '" + n in open(c + "/rua/plan.py").read(), sorted(x for x in os.listdir(c) if x[:3] in ("OLD", "NEW")), os.path.lexists(c + "/rua/results"), c.split("/slots/")[1][:2]); p.lock.close() if hasattr(p.lock, "close") else None
"""
    r = subprocess.run([sys.executable, "-B", "-c", code, str(RL), str(tmp_path)], capture_output=True, text=True, env=dict(os.environ, SUITE_STORE=str(tmp_path / "store")))
    assert r.stdout.splitlines() == ["one one True ['OLD.txt'] False 00", "two two True ['NEW.txt'] True 00", "one one True ['OLD.txt'] False 00"], r.stdout + r.stderr[-600:]

def test_long_files_are_cut_into_parts_and_no_test_is_lost(lab):
    t, run, write = lab
    write("rua/tests/test_long.py", "import time, pytest\n@pytest.mark.parametrize('i', range(12))\ndef test_i(i): time.sleep(0.2)\n")
    assert "12 passed" in run("rua/tests/test_long.py")[1]
    store = next(p for p in t.parents[1].iterdir() if p.name == "store")
    m = store / "memo/rua_tests_test_long.py.json"
    d = json.loads(m.read_text())
    d["times"] = {k: 3.0 for k in d["times"]}                # as if it took 36 s
    d["base"] = d["setup"] = 0.2
    m.write_text(json.dumps(d))
    write("rua/tests/test_long.py", "import time, pytest\n@pytest.mark.parametrize('i', range(13))\ndef test_i(i): time.sleep(0.1)\n")
    code, last, out = run("rua/tests/test_long.py")
    where = Path(last.rsplit("outputs ", 1)[1])
    assert code == 0 and "13 passed" in last and len(list(where.glob("rua_tests_test_long.py.*of5.txt"))) == 5, out


def test_no_suite_sits_on_the_cores_of_a_trainings_simulators(tmp_path):
    """12-23 21:32: suites had taken cores of two of run4's simulators, which then stepped 1.2 to 1.5 times slower."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("suite_1223", Path(__file__).resolve().parents[1] / "rl_lab" / "suite.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    if (os.cpu_count() or 1) < 60:
        pytest.skip("a small machine: there is nothing to choose")
    was = os.sched_getaffinity(0)
    os.sched_setaffinity(0, range(os.cpu_count()))                             # as where a suite is started; the suite itself holds this test on its 18
    try:
        _a_training_simulator_begins(S, tmp_path)
    finally:
        os.sched_setaffinity(0, was)


def _a_training_simulator_begins(S, tmp_path):
    free = S.cores()
    one = free[0]
    p = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)", "--port", "19101", "--out", str(tmp_path / "hosts" / "slot1")], preexec_fn=lambda: os.sched_setaffinity(0, {one}))
    try:
        assert len(free) == 18 and one not in S.cores() and len(S.cores()) == 18
    finally:
        p.kill(), p.wait()
