"""The small programs around the lab say in one sentence what is missing: the contract checker, the renderer's client, the text panels of
the VR guide, the training package's tests.  The pages install only into the Python they made.  Tests of an instrument's 3D files are
skipped only when that instrument has none."""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHINESE = re.compile("[\u4e00-\u9fff]")
CHECKER = ROOT / "skills" / "chemistry-lab-assets" / "scripts" / "asset_tool.py"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-B", *map(str, args)], cwd=cwd, capture_output=True, text=True, timeout=120)


def test_the_contract_checker_speaks_english(tmp_path):
    some = next((ROOT / "assets").glob("*/*/*/asset.contract.json"), None)
    if some is None:
        pytest.skip("the instruments' data are not here")
    whole = json.loads(some.read_text(encoding="utf-8"))
    broken = dict(whole, asset_kind="toaster", schema_version=3)
    broken.pop("components")
    (tmp_path / "asset.contract.json").write_text(json.dumps(broken), encoding="utf-8")
    p = run(CHECKER, "validate", tmp_path / "asset.contract.json")
    said = json.loads(p.stdout)
    assert p.returncode == 1 and len(said["errors"]) >= 3
    assert not CHINESE.search(" ".join(said["errors"]) + said["validation_scope"])
    assert any("components" in e and "missing" in e for e in said["errors"])


def test_every_message_of_the_contract_checker_is_english():
    text = CHECKER.read_text(encoding="utf-8")
    for call in re.findall(r"(?:errors\.append|ContractError|add_parser)\((.*)", text):
        assert not CHINESE.search(call), call


def test_the_rules_of_a_contract_have_an_english_page():
    page = CHECKER.parents[1] / "references"
    fields = [re.match(r"\| ([a-z_]+)", l).group(1) for l in (page / "contract.md").read_text(encoding="utf-8").splitlines() if re.match(r"\| [a-z_]+ \|", l)]
    english = (page / "contract_en.md").read_text(encoding="utf-8")
    assert len(fields) >= 30 and [f for f in fields if f not in english] == []


def test_help_of_the_unreal_script_ends_with_its_own_words():
    p = subprocess.run(["bash", str(ROOT / "render_ue5" / "unreal" / "ue.sh")], capture_output=True, text=True, timeout=60)
    last = (p.stdout + p.stderr).strip().splitlines()[-1]
    assert last.startswith("Scenes, logs and the pid file")


def test_no_renderer_is_said_in_one_sentence(tmp_path):
    pytest.importorskip("PIL")
    eye = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    packet = {"step_id": 1, "t_sim_s": 0.0, "frame": "world", "joints": {}, "bodies": [{"name": "a", "usd_path": "/a", "pose": [0, 0, 0, 0, 0, 0, 1]}],
              "cameras": {"c": {"K": [[50, 0, 16], [0, 50, 16], [0, 0, 1]], "width": 32, "height": 32, "T_world2c": eye}}}
    (tmp_path / "export.json").write_text(json.dumps({"pose_packet": packet}))
    code = ("import os, sys; os.environ['CHEMLAB_UE5_HOST'] = '127.0.0.1'; os.environ['CHEMLAB_UE5_PORT'] = '1'; sys.path.insert(0, %r); "
            "import ue5_client; sys.argv = ['ue5_client.py', %r, '--out', %r]; ue5_client.main()"
            % (str(ROOT / "render_ue5"), str(tmp_path / "export.json"), str(tmp_path / "out")))
    p = run("-c", code)
    assert p.returncode == 1 and "Traceback" not in p.stderr
    assert "no renderer at 127.0.0.1:1" in p.stderr and "ue.sh serve" in p.stderr


def test_the_font_of_the_vr_panels(monkeypatch):
    ImageFont = pytest.importorskip("PIL.ImageFont")
    m = module("make_panels", ROOT / "vr" / "make_panels.py")
    here = []

    def truetype(name, size):
        if name not in here:
            raise OSError("cannot open resource")
        return name
    monkeypatch.setattr(ImageFont, "truetype", truetype)
    with pytest.raises(SystemExit, match="--font"):
        m.find_font()
    with pytest.raises(SystemExit, match="nosuch.ttf not found"):
        m.find_font("nosuch.ttf")
    here.append("arial.ttf")                                    # Windows
    assert m.find_font() == "arial.ttf"
    here.append("DejaVuSans.ttf")                               # Linux: as before
    assert m.find_font() == "DejaVuSans.ttf"


def test_only_an_instrument_without_any_3d_file_excuses_a_missing_one(tmp_path):
    c = module("conftest_of_this_folder", ROOT / "tests" / "conftest.py")
    d = tmp_path / "assets" / "x" / "y"
    d.mkdir(parents=True)
    (d / "asset.contract.json").write_text("{}")
    assert c._bare_folder(d / "model.urdf") == d
    assert c._bare_folder(d / "templates.json") is None        # data are never excused
    (d / "model.glb").write_text("")
    assert c._bare_folder(d / "model.urdf") is None            # one is there: the other one is really missing


def test_the_training_tests_say_how_many_were_left_out():
    script = ROOT / "chemlab" / "training" / "tests" / "run_all.sh"

    def last(*args, **given):
        e = {k: v for k, v in os.environ.items() if k not in ("LAB_PY", "VERL_PY")}
        p = subprocess.run(["bash", str(script), *args], env=dict(e, SETTINGS=os.devnull, **given), capture_output=True, text=True, timeout=300)
        return p.returncode, p.stdout.strip().splitlines()[-1]
    yes, no = shutil.which("true"), shutil.which("false")
    assert last() == (0, "4 passed, 14 left out (LAB_PY, VERL_PY not set)")
    assert last("labs", VERL_PY=yes) == (0, "12 passed, 11 left out (LAB_PY not set)")
    assert last(LAB_PY=yes, VERL_PY=yes) == (0, "all 18 passed")
    assert last(LAB_PY=no, VERL_PY=yes) == (1, "6 failed, 12 passed")


PAGES = ["README.md", "README_zh.md", "chemlab/README.md", "chemlab/training/README.md", "docs/instruments.md", "docs/instruments_zh.md",
         "render_ue5/README.md", "vr/README.md", "training_ground/README.md",
         *sorted("docs/handbook/" + p.name for p in (ROOT / "docs" / "handbook").glob("*.md"))]


@pytest.mark.parametrize("page", [p for p in PAGES if (ROOT / p).is_file()])
def test_a_page_never_installs_into_the_readers_other_python(page, tmp_path):
    """The blocks of the page, pasted where no environment can be built: whatever Python the reader has besides stays as it is."""
    text = (ROOT / page).read_text(encoding="utf-8")
    assert not re.search(r"(?m)^\s*(pip3?|python3?(\.\d+)?\s+-m\s+pip)\s+install", text)
    blocks = [b for b in re.findall(r"(?ms)^```bash\n(.*?)^```", text) if "pip install" in b]
    stubs, called = tmp_path / "bin", tmp_path / "called"
    stubs.mkdir()
    for name in ("python3.12", "python3", "python", "pip", "pip3", "hf", "git", "curl", "uv"):        # nothing works; a pip leaves a trace
        (stubs / name).write_text("#!/bin/bash\n[[ \"$(basename $0) $*\" != *pip*install* ]] || echo x >> '%s'\nexit 1\n" % called)
        (stubs / name).chmod(0o755)
    (tmp_path / "work" / "here").mkdir(parents=True)
    for b in blocks:
        lines = [l for l in b.replace("\\\n", " ").splitlines() if re.search(r"venv|activate|pip install", l)]
        subprocess.run([shutil.which("bash"), "--norc", "--noprofile"], input="\n".join(lines), cwd=tmp_path / "work" / "here",
                       env={"PATH": str(stubs), "HOME": str(tmp_path)}, capture_output=True, text=True, timeout=60)
    assert not called.exists()
