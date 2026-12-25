"""The tree works from the place where it lies, with the Pythons the settings name (clean-copy test).

RL_SIM_PY, RL_TRAIN_PY (the two Pythons), RL_MODEL, CHEMLAB_L6_ROOT (the rooms); without them the values of the machine it was made on."""
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ("host_up.sh", "host_down.sh", "eyes_up.sh", "suite.sh")
FAKE = '#!/bin/bash\necho "$PWD | $*" >> "$SAID"\necho "raycast: stand-in"\n'


@pytest.fixture()
def copy(tmp_path):
    """the scripts alone under another path, and a Python that only writes down how it was called"""
    lab = tmp_path / "elsewhere/lab"
    for f in [f"rl_lab/{s}" for s in SCRIPTS] + ["host2/env_host2.sh", "isaac/data/env_1120b.sh", "where.sh", "where.py"]:
        (lab / "rua" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "rua" / f, lab / "rua" / f)
    (lab / "rua/isaac_guard.sh").write_text('echo "guard $PWD $*" >> "$SAID"\n')
    py = tmp_path / "python"
    py.write_text(FAKE)
    py.chmod(0o755)
    said = tmp_path / "said"
    said.write_text("")
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RL_", "RUA_", "HOST2_", "CHEMLAB_"))}
    return lab, said, dict(env, OMNI_KIT_ACCEPT_EULA="YES", SAID=str(said), RL_SIM_PY=str(py), RL_ROOT=str(run), TMPDIR=str(tmp_path))


def sh(env, *cmd, cwd="/"):
    return subprocess.run(["bash", *map(str, cmd)], env=env, cwd=cwd, capture_output=True, text=True, timeout=100)


def test_host_up_starts_its_own_tree(copy):
    lab, said, env = copy
    sh(env, lab / "rua/rl_lab/host_up.sh", 61, 7, 19161)
    line = [x for x in said.read_text().splitlines() if "start_host2 61 7 19161" in x]
    assert len(line) == 1 and line[0].startswith(f"{lab} | ") and f"--env {lab}/rua/host2/env_host2.sh" in line[0]


def test_host_down_asks_its_own_guard(copy):
    lab, said, env = copy
    sh(env, lab / "rua/rl_lab/host_down.sh", 61)
    assert said.read_text().splitlines() == [f"guard {lab} status", f"guard {lab} stop"]


def test_eyes_up_starts_its_own_tree(copy):
    lab, said, env = copy
    r = sh(env, lab / "rua/rl_lab/eyes_up.sh", 7, 18794, "-")
    assert r.returncode == 0 and said.read_text().startswith(f"{lab} | -B -m rua.host2.vision.raycast - 18794"), r.stderr


def test_env_file_names_its_own_host(copy):
    lab, _, env = copy
    r = sh(dict(env, RUA_BODY="unitree_g1d_dex3"), "-c", f"source {lab}/rua/host2/env_host2.sh; echo $HOST_PY")
    assert r.stdout.split()[-1] == f"{lab}/rua/host2/host.py", r.stderr


def ask(code, **over):
    env = {k: v for k, v in os.environ.items() if k not in ("RL_SIM_PY", "RL_TRAIN_PY", "RL_MODEL", "CHEMLAB_L6_ROOT")}
    return subprocess.run([sys.executable, "-B", "-c", code], env=dict(env, PYTHONPATH=f"{ROOT}:{ROOT}/rua/rl_lab", **over), cwd="/", capture_output=True, text=True, timeout=100, check=True).stdout.split()


def test_settings_reach_the_loop_and_the_rooms():
    loop = "import loop; print(loop.PY_SIM, loop.PY_TRAIN)"
    room = "from rua.host2 import room; print(room.L6, *[v for d in room.LABS.values() for v in d.values() if '/' in str(v)])"
    assert ask(loop, RL_SIM_PY="/a/python", RL_TRAIN_PY="/b/python") == ["/a/python", "/b/python"]
    assert all(p.endswith("/bin/python") for p in ask(loop))
    there = ask(room, CHEMLAB_L6_ROOT="/rooms")
    assert there and all(p.startswith("/rooms") for p in there)
    here = ask(room)
    assert [p.replace(here[0], "/rooms", 1) for p in here] == there


def test_the_guard_uses_its_own_tree(copy):
    """a copy whose guard named the live folder started its simulators through the live folder's launcher"""
    lab, _, env = copy
    src = (ROOT / "rua/isaac_guard.sh").read_text()
    root = [x for x in src.splitlines() if x.startswith("ROOT=")]
    assert len(root) == 1
    (lab / "rua/isaac_guard.sh").write_text(root[0] + '\necho "$ROOT"\n')
    assert sh(env, lab / "rua/isaac_guard.sh").stdout.strip() == str(lab)
    # the watcher is a shell of its own and knows only its arguments: the shared nvidia-smi cache is the eighth
    watcher = src[src.index("setsid bash -c '"):src.index("' rua_guard_holder")]
    assert "$ROOT" not in watcher and src[src.index("' rua_guard_holder"):].split("\n")[0].split()[-2] == '"$ROOT/rua/smi_cached.sh"'
    fake = lab / "smi"
    fake.write_text("#!/bin/bash\necho '6, 5 MiB'; echo '7, 1234 MiB'\n")
    fake.chmod(0o755)
    head = watcher[watcher.index("t=0;"):watcher.index("while kill -0")]                 # from the watcher's own first line: its arguments, then free_now
    r = sh(env, "-c", f"{head}\nfree_now", "x", 1, 2, 7, 4, "", 6, 7, fake)
    assert r.stdout.strip() == "1234", r.stderr


@pytest.mark.parametrize("names_itself", [False, True])
def test_freeze_code_in_a_tree_under_another_path(copy, tmp_path, names_itself):
    """a tree that names itself nowhere ended freeze_code.sh without a word, so no training could start on another machine"""
    lab, _, env = copy
    shutil.copy2(ROOT / "rua/rl_lab/freeze_code.sh", lab / "rua/rl_lab/freeze_code.sh")
    (lab / "rua/one.py").write_text(f"HERE = '{lab}/rua'\n" if names_itself else "HERE = None\n")
    for d in ("robot_harness", "third_party"):
        (lab / d).mkdir()
    run = tmp_path / "a_run"
    r = sh(env, lab / "rua/rl_lab/freeze_code.sh", run)
    assert r.returncode == 0, r.stderr
    assert len((run / "code/CODE_ID").read_text().strip()) == 16
    assert (run / "code/rua/one.py").read_text() == (f"HERE = '{run}/code/rua'\n" if names_itself else "HERE = None\n")


def test_the_launcher_takes_the_named_python_and_its_libraries():
    lines = [x for x in (ROOT / "rua/isaac/launch.sh").read_text().splitlines() if x.startswith("PY=") or "nvidia/cu13/lib" in x and "export" in x]
    code = "; ".join(x.strip() for x in lines) + '; echo "$PY $LD_LIBRARY_PATH"'
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    py, lib = sh(dict(env, RL_SIM_PY=sys.executable), "-c", code).stdout.split()
    assert py == sys.executable and lib == sysconfig.get_path("platlib") + "/nvidia/cu13/lib"


def test_without_the_lab_snapshot_the_driver_stops():
    """Python would take the matterix_tasks that is installed, another lab, and the driver went on"""
    code = "import pathlib; from rua.isaac import index as IX; IX.SNAP = pathlib.Path('/not/there'); from rua.host2.labtask import expand as E\n" \
           "try:\n    E.lab_planner(); print('went on')\nexcept FileNotFoundError as e:\n    print('stopped', '/not/there' in str(e))"
    assert ask(code) == ["stopped", "True"]


def test_the_planner_is_the_frozen_labs():
    from rua.isaac import index as IX
    if not IX.SNAP.is_dir():
        pytest.skip("no lab snapshot here")
    code = "import sys; from rua.host2.labtask import expand as E; E.lab_planner(); print(sys.modules['matterix_tasks.chemlab_embodied.instrument_ops'].__file__)"
    assert Path(ask(code)[-1]).resolve().is_relative_to(IX.SNAP.resolve())


def test_no_script_names_a_fixed_tree():
    """a script that says `cd /home/...` or names this very folder runs somebody else's tree from a copy, in silence"""
    bad = []
    for f in [*sorted((ROOT / "rua/rl_lab").glob("*.sh")), ROOT / "rua/isaac_guard.sh", ROOT / "rua/host2/env_host2.sh"]:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if not line.lstrip().startswith("#") and (re.match(r"\s*cd\s+/", line) or f"{ROOT}/" in line):
                bad.append(f"{f.name}:{i}")
    assert not bad
