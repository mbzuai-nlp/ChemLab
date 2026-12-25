"""release_check.py - what a release of this repo would contain, what it would still need from outside, and what personal things stand in it.  Reads only; copies, deletes and sends nothing.

    python3 -I rua/docs/release_check.py files  [--list FILE]     what would go out: number and MB by folder, the largest files, and what is left out for which reason
    python3 -I rua/docs/release_check.py needs  [--all]           what the code asks for from outside (read from its syntax, nothing is run): packages, fixed folders, settings that hold a path, files that would not go out
    python3 -I rua/docs/release_check.py personal [--list FILE]   names, mail addresses, home folders, keys, by pattern: only file, line and kind are told, never what stands there; ends with 1 when there are any
    python3 -I rua/docs/release_check.py history  [--list FILE]   the same over every old version in git (a pushed or published history carries them all)
    python3 -I rua/docs/release_check.py stop [FOLDER ..] [--list FILE]     THE LAST LOOK BEFORE ANYTHING GOES OUT: ends with 1 when a document (PDF, Word, slides, e-book ..) is in the package, by what the file is, not by its name;
                                                                  links are followed, archives are looked into; what could not be looked into stops it too.  No FOLDER = what of this repo would go out.  0 = none, 2 = nothing to look at
    PY -B rua/docs/release_check.py listen MODULE [ARGS ..]       runs a module of this repo and tells which files outside a release it opened (its own process only)

What goes out: rua/, robot_harness/, third_party/ but for the rows of LEFT_OUT.  "start" beside a finding = in code that a simulator, a driver or a picture program reaches by its imports; "train" = the training besides;
"other" = tests, checks, tools.  Links that leave the repo are never followed.  Other names than the account's: --word NAME (as often as needed)."""
import argparse
import ast
import bz2
import collections
import gzip
import io
import lzma
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import zipfile
import zlib

try:
    from compression import zstd                                                                                       # Python 3.14 on
except ImportError:
    zstd = None

REPO = pathlib.Path(__file__).resolve().parents[2]
TOPS = ("rua", "robot_harness", "third_party")
LEFT_OUT = [(r"^rua/SITE_NOTES\.md", "this machine only"), (r"(^|/)results/", "run records"), (r"\.bak|\.orig$|\.old\b|\.before|/backup/|\.go_\d{4}_\d{4}$", "old versions of files"), (r"(^|/)(__pycache__|\.pytest_cache)/|\.pyc$", "made by Python"), (r"\.lock(/|$)", "locks"), (r"(^|/)\.git(/|$)", "the history of somebody else's repo"),
            (r"^rua/host2/checks/(?!room/[^/]*_verbs[^/]*\.json$)", "records of checks"), (r"^rua/_parked/", "parked"), (r"^rua/rl_lab/pilot_1221/", "first pilot"), (r"^rua/(CONTRACT|README)\.md$", "internal records"),
            (r"^rua/bodies/_checks/", "records of checks")]
STARTS = ("rua.host2.start_host2", "rua.host2.host", "rua.host2.wholetask", "rua.host2.vision.raycast", "rua.isaac.pool", "rua.isaac.host", "rua.host2.labtask.standin_run")
TRAINS = ("rua.rl_lab.fleet", "rua.rl_lab.loop", "rua.rl_lab.train_ppo", "rua.rl_lab.evaluate", "rua.rl_lab.lead", "rua.rl_lab.server_adapter", "rua.rl_lab.lists_agree", "rua.rl_lab.gate")
PLACE = re.compile(r"^(~|/(data|home|mnt|opt|usr|etc|tmp|var|root|Users|scratch|nfs)(/|$))|^/data/|/tmp/claude-")
PATHY = re.compile(r"(_DIR|_ROOT|_PATH|_FILE|_HOME|_PY|_SNAP|_STORE|_TREE|_MODEL|_CACHE|_ENV|_TRACES|_LOG|_BIN)$")
WORD = r"(?<![A-Za-z])%s(?![A-Za-z])"
KEYS = {"key, by its form": r"sk-(?:ant-|proj-|or-)?[A-Za-z0-9_\-]{24,}|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{35}|xox[baprs]-[A-Za-z0-9\-]{10,}|eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY",
        "a secret set to a value": r"(?i)(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|passw(?:or)?d)[\"']?\s*[=:]\s*[\"'][^\"'\s${}<>]{12,}[\"']|authorization[\"']?\s*[:=]\s*[\"']bearer [A-Za-z0-9]"}
HINT = {"internal note (who said it, when)": ("owner", "lead"), "a secret set to a value": ("key", "token", "secret", "passw", "authorization"), "mail address": ("@",), "private page": ("://",)}      # without one of these words the slow pattern is not tried


def why_out(rel):
    return next((why for pat, why in LEFT_OUT if re.search(pat, rel)), None)


def walk(repo=REPO):
    """(path from the repo, reason or None) of every file under TOPS; a folder left out as a whole is told once, with its reason, and not entered; links are told, never followed."""
    for top in TOPS:
        for d, ds, fs in os.walk(repo / top):
            rel = os.path.relpath(d, repo)
            for x in sorted(ds):
                r = f"{rel}/{x}/"
                if os.path.islink(os.path.join(d, x)):
                    ds.remove(x); yield r[:-1], "a link"
                elif why_out(r) and not r.startswith("rua/host2/checks/"):
                    ds.remove(x); yield r, why_out(r)
            for x in sorted(fs):
                r = f"{rel}/{x}"
                yield r, "a link" if os.path.islink(os.path.join(d, x)) else why_out(r)


def out_files(repo=REPO):
    return [r for r, why in walk(repo) if why is None]


# ---------------------------------------------------------------- what the code asks for
def module_of(rel):
    p = rel[:-3].split("/")
    return ".".join(p[:-1] if p[-1] == "__init__" else p)


def imports(tree, mod, package, known):
    """The modules of this repo and the packages from outside that a file names; a package made at run time (rua.skills.<name>) counts as all of that package."""
    inside, outside = set(), set()

    def take(m):
        if m.split(".")[0] in TOPS:
            while m and m not in known:
                m = m.rpartition(".")[0]
            inside.add(m) if m else None
        else:
            outside.add(m.split(".")[0])
    base = mod if package else mod.rpartition(".")[0]
    for x in ast.walk(tree):
        if isinstance(x, ast.Import):
            for a in x.names:
                take(a.name)
        elif isinstance(x, ast.ImportFrom):
            m = x.module or ""
            if x.level:
                m = ".".join(p for p in (".".join(base.split(".")[:len(base.split(".")) - x.level + 1]), m) if p)
            for a in x.names:
                take(f"{m}.{a.name}") if m.split(".")[0] in TOPS else take(m)
        elif isinstance(x, (ast.Constant, ast.JoinedStr)):
            s = x.value if isinstance(x, ast.Constant) else "".join(v.value if isinstance(v, ast.Constant) else "*" for v in x.values)
            if isinstance(s, str) and re.fullmatch(r"(rua|robot_harness)(\.[A-Za-z0-9_*]+)+", s):
                pat = re.compile(re.escape(s).replace(r"\*", "[^.]+"))                                                 # a name made at run time stands for one step of the path
                inside |= {k for k in known if pat.fullmatch(k)}
    return inside, outside


def place_of(node, here, names):
    """A path built from __file__ and constants, as a Path; None = not such a one."""
    if isinstance(node, ast.Name):
        return here if node.id == "__file__" else names.get(node.id)
    if isinstance(node, ast.Call):
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in ("resolve", "absolute") or isinstance(f, ast.Attribute) and f.attr == "as_posix":
            return place_of(f.value, here, names)
        if ast.unparse(f).rpartition(".")[2] in ("Path", "str", "realpath", "abspath", "PurePath") and node.args:
            return place_of(node.args[0], here, names)
        if ast.unparse(f).endswith("dirname") and node.args:
            p = place_of(node.args[0], here, names); return p.parent if p else None
        if ast.unparse(f).endswith("path.join") and node.args:
            p = place_of(node.args[0], here, names)
            for a in node.args[1:]:
                p = p / a.value if p and isinstance(a, ast.Constant) and isinstance(a.value, str) else None
            return p
        if isinstance(f, ast.Attribute) and f.attr == "with_name" and node.args and isinstance(node.args[0], ast.Constant):
            p = place_of(f.value, here, names); return p.with_name(node.args[0].value) if p else None
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        p = place_of(node.value, here, names); return p.parent if p else None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "parents" and isinstance(node.slice, ast.Constant):
        p = place_of(node.value.value, here, names); return p.parents[node.slice.value] if p and node.slice.value < len(p.parents) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        p = place_of(node.left, here, names)
        return p / node.right.value if p and isinstance(node.right, ast.Constant) and isinstance(node.right.value, str) else None
    return None


def reads(tree, path, repo):
    """(kind, what, line) of one file: fixed places, places of this repo that would not go out, settings that hold a path."""
    docs = {id(x.value) for x in ast.walk(tree) if isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant)}
    part = {id(v) for x in ast.walk(tree) if isinstance(x, ast.JoinedStr) for v in x.values[1:]}                      # only the beginning of an f-string can be a place
    names, out = {}, []
    for x in tree.body:
        if isinstance(x, ast.Assign) and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name):
            p = place_of(x.value, path, names)
            if p:
                names[x.targets[0].id] = p
    for x in ast.walk(tree):
        if isinstance(x, ast.Constant) and isinstance(x.value, str) and id(x) not in docs and id(x) not in part and PLACE.search(x.value) and "\n" not in x.value:
            out.append(("place", x.value, x.lineno))
        elif isinstance(x, (ast.BinOp, ast.Call)):
            p = place_of(x, path, names)
            if p and p.is_relative_to(repo) and p != path:
                r = str(p.relative_to(repo)); why = why_out(r) or (why_out(r + "/") if (repo / r).is_dir() else None) or (None if (repo / r).exists() else "not there")
                if why and "." in r.rsplit("/", 1)[-1] + "." and r.split("/")[0] in TOPS + ("results", "outputs", "runs", "configs"):
                    out.append(("ours", f"{r} ({why})", x.lineno))
            if isinstance(x, ast.Call) and re.search(r"(environ\.get|getenv|environ\.setdefault)$", ast.unparse(x.func)) and x.args and isinstance(x.args[0], ast.Constant):
                k, d = x.args[0].value, ast.unparse(x.args[1]) if len(x.args) > 1 else ""
                if isinstance(k, str) and (PATHY.search(k) or "/" in d):
                    out.append(("setting", k, x.lineno))
    return out


def run_by_path(tree, path, repo):
    """Python files of this repo that a file names by their path (it may run them so): built from __file__, or as the words of the path one behind the other."""
    names, out = {}, set()
    for x in ast.walk(tree):
        if isinstance(x, ast.Assign) and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name) and (p := place_of(x.value, path, names)):
            names[x.targets[0].id] = p
    for x in ast.walk(tree):
        if isinstance(x, (ast.BinOp, ast.Call)):
            p = place_of(x, path, names); words = [c.value for c in ast.walk(x) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
            if p and p.suffix == ".py" and p.is_relative_to(repo):
                out.add(str(p.relative_to(repo)))
            if words and any(w.endswith(".py") for w in words):
                out |= {"/".join(q) for q in (words, words[::-1]) if q[-1].endswith(".py") and q[0].split("/")[0] in TOPS}
    return out


def shell_reads(text):
    out = []
    for i, l in enumerate(text.split("\n"), 1):
        l = re.sub(r"(^|\s)#.*", "", l)
        out += [("place", m[0], i) for m in re.finditer(r"(?:/data|/home|/opt|/usr/local|/mnt|/Users|~)/[^\s\"':;)}|]*", l)]
        out += [("setting", m[1], i) for m in re.finditer(r"\$\{([A-Z][A-Z0-9_]*)[:}\-+]", l) if PATHY.search(m[1])]
        out += [("ours", m[0], i) for m in re.finditer(r"rua/results/[^\s\"':;)}]*", l)]
    return out


def code_map(repo, files):
    known = {module_of(r): r for r in files if r.endswith(".py")}
    trees, inside, outside, by_file = {}, {}, {}, {r: m for m, r in known.items()}
    for m, r in known.items():
        try:
            trees[m] = ast.parse((repo / r).read_text(errors="replace"))
        except SyntaxError:
            continue
        inside[m], outside[m] = imports(trees[m], m, r.endswith("/__init__.py"), known)
        inside[m] |= {by_file[q] for q in run_by_path(trees[m], repo / r, repo) if q in by_file}

    def reach(first):
        seen, todo = set(), [m for m in first if m in inside]
        while todo:
            m = todo.pop()
            if m not in seen:
                seen.add(m); up = m.split(".")
                todo += [x for x in list(inside.get(m, ())) + [".".join(up[:i]) for i in range(1, len(up))] if x in inside and x not in seen]
        return seen
    a = reach(STARTS); b = reach(TRAINS) - a
    return known, trees, outside, {m: "start" if m in a else "train" if m in b else "other" for m in known}


START_SH = ("rua/rl_lab/host_up.sh", "rua/rl_lab/host_down.sh", "rua/rl_lab/eyes_up.sh", "rua/isaac_guard.sh", "rua/isaac/launch.sh", "rua/host2/env_host2.sh", "rua/isaac/data/env_1120b.sh", "rua/smi_cached.sh", "rua/gpu_policy.sh", "rua/rl_lab/nocard.sh")


def needs(repo, files, every):
    known, trees, outside, reach = code_map(repo, files)
    print(f"{len(known)} Python files: {dict(collections.Counter(reach.values()))}")
    pack = collections.defaultdict(lambda: collections.defaultdict(set))
    for m, s in outside.items():
        for p in s - set(sys.stdlib_module_names) - {""}:
            pack[p][reach[m]].add(known[m])
    print("\nPACKAGES from outside: name, files that name it (start / train / other), one of them")
    for p, w in sorted(pack.items(), key=lambda q: (-len(q[1]["start"]), -len(q[1]["train"]), q[0])):
        if every or w["start"] or w["train"]:
            print(f"  {p:28s} {len(w['start']):3d} {len(w['train']):3d} {len(w['other']):3d}  {min(w['start'] or w['train'] or w['other'])}")
    found = collections.defaultdict(list)
    for m, t in trees.items():
        for kind, what, line in reads(t, repo / known[m], repo):
            found[kind, what].append((reach[m], known[m], line))
    for r in files:
        if r.endswith(".sh"):
            for kind, what, line in shell_reads((repo / r).read_text(errors="replace")):
                found[kind, what].append(("start" if r in START_SH else "train" if r.startswith("rua/rl_lab/") else "other", r, line))
    for kind, title in (("place", "FIXED PLACES in the code"), ("ours", "FILES OF THIS REPO THAT WOULD NOT GO OUT, or that are not there"), ("setting", "SETTINGS that hold a path")):
        rows = [(k[1], v) for k, v in found.items() if k[0] == kind]; used = [(w, v) for w, v in rows if any(x[0] != "other" for x in v)]
        print(f"\n{title}: {len(rows)}, of them {len(used)} in code of a simulator, a driver or a training")
        for w, v in sorted(rows if every else used, key=lambda q: (min({"start": 0, "train": 1, "other": 2}[x[0]] for x in q[1]), q[0])):
            v = sorted(set(v), key=lambda x: ({"start": 0, "train": 1, "other": 2}[x[0]], x[1:]))
            print(f"  [{v[0][0]}] {w}  <- " + ", ".join(f"{f}:{n}" for _, f, n in v[:3]) + (f" and {len(v) - 3} more" if len(v) > 3 else ""))


# ---------------------------------------------------------------- personal things
def patterns(words):
    me = pathlib.Path.home().name
    parts = {p for p in re.split(r"[._\-]", me) if len(p) > 2} | set(words)
    host = os.uname().nodename.split(".")[0]
    P = {"internal note (who said it, when)": r"(?i)\b(?:owner|the lead|lead)\b[^.;]{0,30}\b\d\d-\d\d\b|\b\d\d-\d\d\b[^.;]{0,30}\((?:the )?(?:owner|lead)|(?<![\w\])])\((?:the )?(?:owner|lead)(?:'s\b|:|,? \d\d|[ ,]+(?:order|rule|yes|word|decision|find)\b)[^)]{0,40}\)|owner's (?:rule|word|order)",
         "home folder": r"/(?:data/)?home/[A-Za-z0-9._\-]+|/Users/[A-Za-z0-9._\-]+|[A-Z]:\\{1,2}Users\\", "account or name": "(?i)" + "|".join([re.escape(me)] + [re.escape(p) if len(p) > 4 else WORD % re.escape(p) for p in sorted(parts)]),
         "mail address": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.(?:com|org|net|edu|ai|ac|io|de|cn|uk|ae|gov|dev)\b", "this machine's name": WORD % re.escape(host),
         "address in a network": r"(?<![\d.])(?!127\.|0\.0\.|255\.)(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?![\d.])", "private page": r"https?://(?:claude\.ai|docs\.google\.com|drive\.google\.com|discord\.\w+)/[^\s)]*", **KEYS}
    return {k: re.compile(p) for k, p in P.items()}


KNOWN = [  # looked at by hand: nobody's folder, nobody's address
    (r"^third_party/x-as-policies/tests/|^rua/vlm/test_local_openai\.py$", "address in a network", "a made-up address in a test"),
    (r"^rua/bodies/_vendor/unitree_ros/README\.md$", "home folder", "an example in the maker's own text"),
    (r"^rua/tests/test_(release_check_1224|other_place_1223)\.py$", "home folder", "a made-up folder in a test"),
    (r"^rua/tests/test_release_check_1224\.py$", "internal note (who said it, when)", "a made-up note in a test"),
]


def known(f, k):
    return next((why for p, kind, why in KNOWN if kind == k and re.search(p, f)), None)


def kinds_in(line, P):
    k = [n for n, p in P.items() if p.search(line)]
    if len(k) > 1 and "home folder" in k and "account or name" in k and not P["account or name"].search(P["home folder"].sub("", line)):
        k.remove("account or name")                                                                                    # the name only inside the folder: told once
    return k


def tell(rows, listing, what):
    by = collections.defaultdict(lambda: collections.defaultdict(int))
    for f, _, k in rows:
        by[k][f] += 1
    for k in sorted(by, key=lambda k: -sum(by[k].values())):
        print(f"{k}: {sum(by[k].values())} lines in {len(by[k])} files")
        for f, n in sorted(by[k].items(), key=lambda q: -q[1])[:12 if not k.startswith(("key", "a secret", "mail")) else 40]:
            print(f"    {n:6d}  {f}")
    print(f"{len(rows)} findings in {len({r[0] for r in rows})} {what}")
    if listing:
        pathlib.Path(listing).write_text("".join(f"{f}:{n}\t{k}\n" for f, n, k in rows)); print("every one, file:line and kind:", listing)


def personal(repo, files, words, listing):
    P, rows = patterns(words), []
    for r in files:
        b = (repo / r).read_bytes()
        if b"\0" in b[:4096]:                                                                                          # no text: where in it does not matter, "-"
            rows += [(r, "-", f"{k} (in a binary file)") for k in ("home folder",) if P[k].search(b.decode("latin-1"))]
        else:
            t = b.decode("utf-8", "replace"); low = t.lower()
            here = {k: p for k, p in P.items() if any(w in low for w in HINT.get(k, ("",))) and p.search(t)}            # first the whole file, then its lines
            rows += [(r, i, k) for i, l in enumerate(t.split("\n") if here else (), 1) for k in kinds_in(l, here)]
    fine = collections.Counter(known(f, k) for f, _, k in rows); rows = [r for r in rows if not known(r[0], r[2])]
    tell(rows, listing, "files")
    fine.pop(None, None); print("not counted: " + ("; ".join(f"{n} lines, {w}" for w, n in fine.items()) or "none"))
    return 1 if rows else 0


def history(repo, words, listing):
    P, rows, commit, f, n = {k: p for k, p in patterns(words).items() if not k.startswith("internal")}, [], "", "", 0
    p = subprocess.Popen(["git", "--no-optional-locks", "-C", str(repo), "log", "--all", "-p", "-U0", "--no-color", "--no-renames", "--format=commit %h"], stdout=subprocess.PIPE)
    for b in p.stdout:
        l = b.decode("utf-8", "replace").rstrip("\n")
        if l.startswith("commit "):
            commit = l[7:]
        elif l.startswith("+++ "):
            f = l[6:]
        elif l.startswith("@@"):
            m = re.search(r"\+(\d+)", l); n = int(m[1]) if m else 0
        elif l.startswith("+"):
            rows += [(f"{commit}:{f}", n, k) for k in kinds_in(l[1:], P)]; n += 1
    tell(rows, listing, "old versions of files")


# ---------------------------------------------------------------- documents: manuals of makers never leave the machine
DOC_END = re.compile(r"(?i)\.(pdf|ps|djvu?|epub|mobi|azw3?|chm|hlp|docx?|docm|rtf|odt|pptx?|pptm|odp|xps|oxps)$")
DOC_IN = ((b"%!PS", "PostScript"), (b"AT&TFORM", "DjVu"), (b"{\\rtf", "RTF"), (b"ITSF", "help file"), (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "old Office file"))
PACKED = {b"\x1f\x8b\x08": gzip.open, b"BZh": bz2.open, b"\xfd7zXZ": lzma.open, **({b"\x28\xb5\x2f\xfd": zstd.open} if zstd else {})}
SHUT = ((b"7z\xbc\xaf\x27\x1c", "7z"), (b"Rar!", "rar")) + (() if zstd else ((b"\x28\xb5\x2f\xfd", "zst (a Python from 3.14 on opens it)"),))      # what cannot be opened here


def document(name, head):
    """What document this is, by its first bytes (a PDF may begin a little later) or, failing that, by its ending; None = none."""
    kind = next((k for b, k in DOC_IN if head.startswith(b)), None) or ("PDF" if b"%PDF-" in head[:1024] else None)
    return kind or (f"ending {DOC_END.search(name)[0].lower()}" if DOC_END.search(name) else None)


def opener(head):
    return next((o for b, o in PACKED.items() if head.startswith(b)), None)


def look_into(name, f, depth=0):
    """(name, kind) of every document in one open file, archives with what they hold; ValueError = this could not be looked into."""
    head = f.read(1024); kind = document(name, head)
    if shut := next((k for b, k in SHUT if head.startswith(b)), None):
        raise ValueError(f"{shut} archive")
    if kind:
        yield name, kind; return
    f.seek(0)
    if head[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(f) as z:
            inside = z.infolist(); first = {i.filename.split("/")[0] for i in inside}
            if "[Content_Types].xml" in first and first & {"word", "ppt"} or "mimetype" in first and re.search(rb"epub|opendocument\.(text|presentation)", z.read("mimetype")):
                yield name, "Office file or e-book"; return
            for i in inside:
                if not i.is_dir():
                    with z.open(i) as g:
                        yield from member(f"{name} > {i.filename}", g, depth)
    elif opener(head) or head[257:262] == b"ustar":
        with (opener(head) or (lambda x: x))(f) as g:
            if g.read(1024)[257:262] == b"ustar":
                g.seek(0)
                with tarfile.open(fileobj=g, mode="r|") as t:
                    for i in t:
                        if i.isfile():
                            yield from member(f"{name} > {i.name}", t.extractfile(i), depth)
            else:
                g.seek(0); yield from member(f"{name} > what is packed in it", g, depth)


def member(name, g, depth):
    head = g.read(1024); kind = document(name, head)
    if kind:
        yield name, kind
    elif head[:4] == b"PK\x03\x04" or opener(head) or head[257:262] == b"ustar" or any(head.startswith(b) for b, _ in SHUT):
        rest = head + g.read(400_000_000)
        if depth > 3 or len(rest) > 400_000_000:
            raise ValueError(f"an archive in an archive, too deep or too large: {name}")
        yield from look_into(name, io.BytesIO(rest), depth + 1)


def package(folder):
    """(shown name, path) of every file a package made of this folder could carry, links followed; a folder already seen is not entered twice; the inside of .git is asked of git."""
    seen, todo = set(), [(pathlib.Path(folder), "")]
    while todo:
        d, shown = todo.pop(); real = os.path.realpath(d)
        if real in seen:
            continue
        seen.add(real)
        for x in sorted(os.scandir(d), key=lambda e: e.name):
            if x.name == ".git":
                yield shown + ".git", None
            elif x.is_dir():
                todo.append((pathlib.Path(x.path), f"{shown}{x.name}/"))
            else:
                yield shown + x.name, pathlib.Path(x.path)


def stop(repo, folders, listing):
    found, blind, n = [], [], 0
    for top in folders or [None]:
        for name, p in package(top) if top else ((r, repo / r) for r in out_files(repo)):
            shown = f"{top}/{name}" if top else name
            if p is None:                                                                                              # old versions go out with a pushed history: by their names only
                r = subprocess.run(["git", "--no-optional-locks", "-C", str(pathlib.Path(top) / name).removesuffix("/.git"), "rev-list", "--objects", "--all"], capture_output=True, text=True, errors="replace")
                found += [(f"{shown} > {x.partition(' ')[2]}", "in the history, by its ending") for x in r.stdout.splitlines() if DOC_END.search(x)]
                blind += [(shown, "git does not read it")] if r.returncode else []
                continue
            if p.is_symlink() and not p.exists():
                continue                                                                                               # a link to nothing carries nothing
            if not p.is_file():
                continue                                                                                               # a socket, a pipe
            n += 1
            try:
                with open(p, "rb") as f:
                    found += [(shown if q == name else f"{shown}{q[len(name):]}", k) for q, k in look_into(name, f)]
            except (OSError, ValueError, EOFError, RuntimeError, NotImplementedError, zipfile.BadZipFile, tarfile.TarError, lzma.LZMAError, zlib.error, *([zstd.ZstdError] if zstd else [])) as e:
                blind.append((shown, f"{type(e).__name__}: {str(e)[:80]}"))
    print(f"looked at {n} files")
    for title, rows in (("DOCUMENTS", found), ("COULD NOT BE LOOKED INTO", blind)):
        by = collections.Counter((q.split(" > ")[0].rpartition("/")[0], k) for q, k in rows)
        print(f"{title}: {len(rows)}")
        for (d, k), c in by.most_common(25):
            print(f"  {c:5d}  {k}  in {d or '.'}")
    if listing:
        pathlib.Path(listing).write_text("".join(f"{k}\t{q}\n" for q, k in found + blind)); print("every one:", listing)
    print("STOP: this must not go out" if found or blind else "no document found" if n else "nothing to look at")
    print("(not seen by this: text or pictures taken out of a manual, saved web pages; look for those by hand)")
    return 1 if found or blind else 0 if n else 2


# ---------------------------------------------------------------- what a program opens
def listen(repo, argv):
    seen, inside = collections.Counter(), {str(repo / r) for r in out_files(repo)}
    packs = tuple({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix)}) + ("/proc", "/sys", "/dev", "/etc", "/usr", "/lib")

    def hook(event, a):
        if event == "open" and isinstance(a[0], (str, bytes, os.PathLike)) and not (a[2] or 0) & (os.O_WRONLY | os.O_RDWR):
            seen[os.path.abspath(os.fsdecode(a[0]))] += 1
    sys.argv = argv; sys.path.insert(0, str(repo)); sys.addaudithook(hook)
    import runpy
    try:
        runpy.run_module(argv[0], run_name="__main__", alter_sys=True)
    except SystemExit as e:
        print("ended with", e.code)
    by = collections.defaultdict(list)
    for f in list(seen):
        mine = f.startswith(str(repo) + "/") and f.endswith(".pyc")                                                     # made from a file of the repo itself
        if f not in inside and not mine and not f.startswith(packs) and os.path.isfile(f):
            real = os.path.realpath(f); by["/".join(real.split("/")[:7])].append((f, os.path.getsize(f)))
    print("\nOPENED outside a release and outside the packages:")
    for k, v in sorted(by.items(), key=lambda q: -sum(s for _, s in q[1])):
        print(f"  {len(v):5d} files {sum(s for _, s in v) / 1e6:8.1f} MB  {k}   e.g. {v[0][0]}")


def main():
    if sys.argv[1:2] == ["listen"] and len(sys.argv) > 2:
        return listen(REPO, sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["files", "needs", "personal", "history", "stop", "listen"]); ap.add_argument("folder", nargs="*"); ap.add_argument("--list"); ap.add_argument("--all", action="store_true"); ap.add_argument("--word", action="append", default=[]); ap.add_argument("--repo", type=pathlib.Path, default=REPO)
    a = ap.parse_args(); repo = a.repo.resolve()
    if a.folder and a.what != "stop" or any(not os.path.isdir(x) for x in a.folder):
        ap.error("a FOLDER that is there, and only with stop")
    if a.what == "stop":
        return stop(repo, a.folder, a.list)
    if a.what == "history":
        return history(repo, a.word, a.list)
    rows = list(walk(repo)); files = [r for r, why in rows if why is None]
    if a.what == "needs":
        return needs(repo, files, a.all)
    if a.what == "personal":
        return personal(repo, files, a.word, a.list)
    size = {r: (repo / r).stat().st_size for r in files}; by = collections.Counter(); num = collections.Counter()
    for r in files:
        k = "/".join(r.split("/")[:-1][:2]); by[k] += size[r]; num[k] += 1
    print(f"would go out: {len(files)} files, {sum(size.values()) / 1e6:.0f} MB")
    for k, n in by.most_common(30):
        print(f"  {n / 1e6:7.1f} MB {num[k]:5d} files  {k}")
    print("largest: " + ", ".join(f"{r} {size[r] / 1e6:.0f} MB" for r in sorted(files, key=size.get)[-12:][::-1]))
    print("left out, entries (a folder left out as a whole is one): " + ", ".join(f"{w} {n}" for w, n in collections.Counter(w for _, w in rows if w).most_common()))
    if a.list:
        pathlib.Path(a.list).write_text("".join(f"{size[r]}\t{r}\n" for r in files))


if __name__ == "__main__":
    sys.exit(main())
