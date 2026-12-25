"""no function or class is defined twice in one module or class: the second would silently take the first one's place for every caller (skills/_now.py, 20:24: _t_in, two minutes in the live repo)."""
import ast
import collections
from pathlib import Path

import pytest

RUA = Path(__file__).resolve().parents[1]
FILES = [f for d in ("skills", "skills/*", "host2", "host2/labtask", "host2/vision", "rl_lab", "bodies/*") for f in sorted(RUA.glob(d + "/*.py"))]


def twice(text) -> list:
    out, tree = [], ast.parse(text)
    for scope in [tree] + [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        lines = collections.defaultdict(list)
        for n in scope.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.decorator_list:        # (a property's setter carries a decorator)
                lines[n.name].append(n.lineno)
        out += [(k, v) for k, v in lines.items() if len(v) > 1]
    return out


def test_each_name_is_defined_once():
    assert len(FILES) > 100 and not {str(f.relative_to(RUA)): t for f in FILES if (t := twice(f.read_text()))}


@pytest.mark.parametrize("text, n", [("def a(): pass\ndef a(x): pass\n", 1), ("class A:\n    def b(self): pass\n    def b(self, x): pass\n", 1), ("def a(): pass\nclass B:\n    def a(self): pass\n", 0)])
def test_it_sees_one(text, n):
    assert len(twice(text)) == n
