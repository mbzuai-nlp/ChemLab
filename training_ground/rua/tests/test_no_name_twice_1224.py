"""12-24 (an earlier check found it by playing): a function defined twice in one file is replaced by the later one without a word.  rua/skills/pour/more.py had leaned_words twice in
the trial copy next_h_try2: every test passed and every pour was broken.  No function or class twice at the top of a file or in one class, in the code and in the tests (there the first of two tests
of one name never runs)."""
import ast
import os
from pathlib import Path

ROOT = Path(os.environ.get("SUITE_ROOT") or Path(__file__).resolve().parents[2]).resolve()


def twice(body, where=""):
    """[(name, first line, second line)] of a file's or class's own definitions; a property's setter and typing's overload are meant to stand twice, and so is a name defined in two branches."""
    seen, out = {}, []
    for n in body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            meant = any(isinstance(d, ast.Attribute) and d.attr in ("setter", "getter", "deleter", "register", "overload") or getattr(d, "id", "") == "overload" for d in n.decorator_list)
            if n.name in seen and not meant and n.name != "_":
                out.append((where + n.name, seen[n.name], n.lineno))
            seen[n.name] = n.lineno
            if isinstance(n, ast.ClassDef):
                out += twice(n.body, where + n.name + ".")
    return out


def files():
    for top in ("rua", "robot_harness"):
        for f in sorted((ROOT / top).rglob("*.py")):
            if not {"results", "__pycache__", "overlay"} & set(f.relative_to(ROOT).parts):
                yield f


def test_it_finds_what_broke_the_pours():
    src = "def leaned_words(d):\n    return 1\n\n\ndef x():\n    pass\n\n\ndef leaned_words(s, a):\n    return 2\n\n\nclass A:\n    @property\n    def p(self):\n        return 1\n\n    @p.setter\n    def p(self, v):\n        pass\n\n    def q(self):\n        pass\n\n    def q(self):\n        pass\n"
    assert twice(ast.parse(src).body) == [("leaned_words", 1, 9), ("A.q", 22, 25)]


def test_no_function_or_class_is_defined_twice_in_one_file():
    bad = [f"{f.relative_to(ROOT)}: {n} in line {a} and again in line {b}" for f in files() for n, a, b in twice(ast.parse(f.read_text(errors="replace")).body)]
    assert not bad, "the later one replaces the earlier without a word:\n" + "\n".join(bad)
