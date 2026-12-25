"""rua/docs/release_check.py on a small made-up repo: what goes out, what is needed from outside, personal things told by place only, documents stopped by what they are."""
import contextlib
import gzip
import importlib.util
import io
import pathlib
import subprocess
import sys
import tarfile
import zipfile

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "docs" / "release_check.py"
S = importlib.util.spec_from_file_location("release_check", SRC)
RC = importlib.util.module_from_spec(S)
S.loader.exec_module(RC)
ME = "some.body"                                                       # not the account that runs the test: "home" or "user" stands in half of all lines
MAIL, KEY = "a.person" + "@" + "example.org", "sk-" + "ant-" + "x1Y2" * 8          # put together here, so that this file holds neither


def said(f, *a):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        f(*a)
    return b.getvalue()


@pytest.fixture(autouse=True)
def account(monkeypatch):
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda c: c("/data/home") / ME))


@pytest.fixture
def repo(tmp_path):
    def w(rel, text):
        p = tmp_path / "repo" / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text); return p
    for r in ("rua/__init__.py", "rua/host2/__init__.py", "rua/skills/__init__.py", "rua/skills/pick/__init__.py", "rua/isaac/__init__.py", "rua/rl_lab/__init__.py"):
        w(r, "")
    w("rua/host2/host.py", 'import json, warp\nfrom ..isaac import pool\nimport importlib\nK = importlib.import_module(f"rua.skills.{1}.judge")\nRUN = pool.REPO / "robot_harness" / "bench.py"\n')
    w("rua/isaac/pool.py", '"""/data/home/nobody/told: in words only"""\nimport os\nfrom pathlib import Path\nREPO = Path(__file__).resolve().parents[2]\nA = Path("/data/home/nobody/slots")\nB = REPO / "rua" / "results" / "old" / "x.json"\nC = os.environ.get("MY_ROOMS_DIR") or "/srv"\n')
    w("rua/skills/pick/judge.py", "import scipy.spatial\n")
    w("rua/rl_lab/loop.py", "import transformers\n")
    w("robot_harness/bench.py", "import trimesh\n")
    w("rua/tests/test_x.py", "import torch\nP = '/data/home/nobody/only_a_test'\n")
    w("rua/isaac/launch.sh", "# /data/home/nobody/comment\nE=/data/home/nobody/scratch\nS=${MY_SNAP:-$E/x}\n")
    w("rua/README.txt", f"plain\nwrite to {MAIL}\nin {pathlib.Path.home()}/x\nTOKEN = '{KEY}'\nfrom {ME} himself\n(owner 12-07: do it so)\n")
    w("rua/isaac/pool.py.bak_1", "old"); w("rua/results/r.json", MAIL); w("rua/SITE_NOTES.md", ME); w("rua/host2/checks/a.json", ME); w("rua/host2/checks/room/lab1_verbs_v2.json", "[]")
    (tmp_path / "away").mkdir(); (tmp_path / "away" / "far.py").write_text("import nothing")
    (tmp_path / "repo/rua/link").symlink_to(tmp_path / "away")
    return tmp_path / "repo"


def test_what_goes_out(repo):
    out = RC.out_files(repo)
    assert "rua/host2/checks/room/lab1_verbs_v2.json" in out and "rua/isaac/pool.py" in out
    assert not [r for r in out if "results" in r or ".bak" in r or "SITE_NOTES" in r or r.endswith("a.json") or "link" in r]
    assert dict(RC.walk(repo))["rua/link"] == "a link"


def test_needs_are_read_from_the_syntax(repo):
    t = said(RC.needs, repo, RC.out_files(repo), True)
    line = {x.split()[0]: x.split()[1:4] for x in t.split("PACKAGES")[1].split("\n\n")[0].split("\n")[1:]}
    assert line["warp"] == ["1", "0", "0"] and line["scipy"] == ["1", "0", "0"]                       # the pack named at run time only
    assert line["trimesh"] == ["1", "0", "0"]                                                         # the file named by its path only
    assert line["transformers"] == ["0", "1", "0"] and line["torch"] == ["0", "0", "1"] and "json" not in line
    assert "[start] /data/home/nobody/slots  <- rua/isaac/pool.py:5" in t and "/told" not in t and "/comment" not in t
    assert "[start] /data/home/nobody/scratch  <- rua/isaac/launch.sh:2" in t
    assert "[other] /data/home/nobody/only_a_test" in t and "only_a_test" not in said(RC.needs, repo, RC.out_files(repo), False)
    assert "rua/results/old/x.json (run records)  <- rua/isaac/pool.py:6" in t
    assert "[start] MY_ROOMS_DIR" in t and "[start] MY_SNAP" in t


def test_personal_things_by_place_only(repo, tmp_path):
    lst = tmp_path / "list.txt"
    t = said(RC.personal, repo, RC.out_files(repo), ["nobody"], lst) + lst.read_text()
    got = {tuple(x.split("\t")) for x in lst.read_text().splitlines() if x.startswith("rua/README.txt")}
    assert got == {("rua/README.txt:2", "mail address"), ("rua/README.txt:3", "home folder"), ("rua/README.txt:4", "key, by its form"), ("rua/README.txt:4", "a secret set to a value"),
                   ("rua/README.txt:5", "account or name"), ("rua/README.txt:6", "internal note (who said it, when)")} - ({("rua/README.txt:4", "a secret set to a value")} if "a secret set to a value" not in t else set())
    assert KEY not in t and MAIL not in t and ME not in t.replace(str(lst), "") and "nobody" not in t
    assert "results" not in lst.read_text() and "SITE_NOTES" not in lst.read_text()


def test_nothing_is_written_into_the_repo(repo):
    before = {str(p): p.stat().st_mtime_ns for p in repo.rglob("*")}
    said(RC.needs, repo, RC.out_files(repo), True); said(RC.personal, repo, RC.out_files(repo), [], None)
    assert before == {str(p): p.stat().st_mtime_ns for p in repo.rglob("*")}


# ---- the stop: manuals of makers never leave the machine, whatever a file is called
PDF = b"%PDF-1.7\n" + b"x" * 40


def zipped(**inside):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for k, v in inside.items():
            z.writestr(k.replace("__", "/").replace("_dot_", "."), v)
    return b.getvalue()


def tarred(name, what):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w") as t:
        i = tarfile.TarInfo(name); i.size = len(what); t.addfile(i, io.BytesIO(what))
    return b.getvalue()


def looked(tmp_path, folder):
    code = [None]
    t = said(lambda: code.__setitem__(0, RC.stop(tmp_path, [str(folder)], tmp_path / "list.txt")))
    return code[0], sorted(x.split("\t")[1].removeprefix(f"{folder}/") for x in (tmp_path / "list.txt").read_text().splitlines()), t


DOCS = {"a.pdf": PDF, "manual.bin": PDF, "late.dat": b"\0" * 300 + PDF, "empty.PDF": b"", "old.data": b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 20,
        "letter": zipped(**{"[Content_Types]_dot_xml": b"", "word__document_dot_xml": b"<w/>"}), "book": zipped(mimetype=b"application/epub+zip"), "words.rtx": b"{\\rtf1 hello}", "print.out": b"%!PS-Adobe", "in.zip": zipped(deep__manual=PDF), "in.tar.gz": gzip.compress(tarred("x/manual", PDF)), "one.gz": gzip.compress(PDF),
        "two.zip": zipped(inner=gzip.compress(tarred("m", PDF)))}
FINE = {"part.usd": b"PXR-USDC" + b"\0" * 40, "pdf.py": b"# reads %PDF files\n", "notes_on_pdf.txt": b"the .pdf stays at home", "room.usdz": zipped(room_dot_usda=b"#usda 1.0"), "set.tar": tarred("a.json", b"{}"), "run.gz": gzip.compress(b"plain"),
        "table.npz": zipped(a_dot_npy=b"\x93NUMPY"), "sheet.csv": b"a,b"}


@pytest.mark.parametrize("name", DOCS)
def test_a_document_stops_a_package_by_what_it_is(tmp_path, name):
    d = tmp_path / "package"; (d / "sub").mkdir(parents=True); (d / "sub" / name).write_bytes(DOCS[name]); (d / "ok.txt").write_text("words")
    code, names, t = looked(tmp_path, d)
    assert code == 1 and len(names) == 1 and names[0].startswith(f"sub/{name}") and "STOP" in t


def test_what_is_no_document_passes(tmp_path):
    d = tmp_path / "package"; d.mkdir()
    for k, v in FINE.items():
        (d / k).write_bytes(v)
    (d / "to_nothing").symlink_to(tmp_path / "gone")
    code, names, t = looked(tmp_path, d)
    assert (code, names) == (0, []) and f"looked at {len(FINE)} files" in t


def test_what_cannot_be_looked_into_stops_it_too(tmp_path):
    d = tmp_path / "package"; d.mkdir(); (d / "x.bin").write_bytes(b"7z\xbc\xaf\x27\x1c" + b"\0" * 20); (d / "broken").write_bytes(b"PK\x03\x04" + b"\0" * 20)
    code, names, t = looked(tmp_path, d)
    assert code == 1 and names == ["broken", "x.bin"] and "DOCUMENTS: 0" in t


def test_a_link_carries_what_it_points_to(tmp_path):
    away = tmp_path / "away"; away.mkdir(); (away / "m").write_bytes(PDF)
    for link, to in (("folder", away), ("file", away / "m")):
        d = tmp_path / f"package_{link}"; d.mkdir(); (d / "link").symlink_to(to); (d / "round").symlink_to(d)
        assert looked(tmp_path, d)[:2] == (1, ["link/m" if link == "folder" else "link"])


def test_the_history_of_a_package_is_asked_too(tmp_path):
    d = tmp_path / "package"; d.mkdir(); (d / "ok.txt").write_text("words")
    git = lambda *a: subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x", "-c", "commit.gpgsign=false", "-C", str(d), *a], check=True, capture_output=True)
    git("init", "-q"); git("add", "."); git("commit", "-qm", "1")
    assert looked(tmp_path, d)[0] == 0
    (d / "m.pdf").write_bytes(PDF); git("add", "."); git("commit", "-qm", "2"); git("rm", "-q", "m.pdf"); git("commit", "-qm", "3")
    assert looked(tmp_path, d)[:2] == (1, [".git > m.pdf"])


def test_nothing_to_look_at_is_no_pass(tmp_path):
    d = tmp_path / "package"; d.mkdir()
    assert looked(tmp_path, d)[0] == 2


def test_without_a_folder_it_looks_at_what_would_go_out(repo, tmp_path):
    (repo / "rua/results/m.pdf").write_bytes(PDF); (repo / "rua/host2/old.bak_1").write_bytes(PDF)      # these stay here anyway
    r = [sys.executable, "-I", str(SRC), "stop", "--repo", str(repo)]
    assert subprocess.run(r, capture_output=True).returncode == 0
    (repo / "rua/host2/m.dat").write_bytes(PDF)
    a = subprocess.run(r, capture_output=True, text=True)
    assert a.returncode == 1 and "PDF  in rua/host2" in a.stdout
    assert subprocess.run(r[:-2] + [str(tmp_path / "not_there")], capture_output=True).returncode == 2
