"""a name defined twice at the same level of one file: the later one silently wins.  At 20:24 a second `_t_in` in rua/skills/_now.py took the [target] line from every pick: the driver swallows
that error, so nothing but the missing line showed it (2,879 of 13,334 recorded readings).  Many hands write in the same files."""
import ast
from pathlib import Path

from rua.host2 import step_session as SS

RUA = Path(SS.__file__).resolve().parents[1]


def twice(body, where="") -> list:
    seen, out = {}, []
    for x in body:
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if any(w in ast.unparse(d) for d in x.decorator_list for w in (".setter", ".deleter", "overload")):
                continue
            if x.name in seen:
                out.append(f"{where}{x.name} at {seen[x.name]} and {x.lineno}")
            seen[x.name] = x.lineno
            if isinstance(x, ast.ClassDef):
                out += twice(x.body, x.name + ".")
    return out


def test_no_live_file_defines_a_name_twice():
    bad, n = {}, 0
    for p in RUA.rglob("*.py"):
        if any(k in p.parts for k in ("results", "_parked", "_vendor")):
            continue
        n += 1
        if t := twice(ast.parse(p.read_text()).body):
            bad[str(p.relative_to(RUA))] = t
    assert n > 300 and not bad, bad


def test_it_finds_one():
    assert twice(ast.parse("def a(): pass\nclass B:\n    def c(self): pass\n    def c(self, x): pass\ndef a(x): pass").body) == ["B.c at 3 and 4", "a at 1 and 5"]


def test_a_target_line_that_cannot_be_worded_is_in_the_log_once(capsys, monkeypatch):
    from rua.skills import _now as N
    monkeypatch.setattr(SS, "_NOT_WORDED", set())
    monkeypatch.setattr(N, "text", lambda d: {}["at"])
    assert SS.target_line({"kind": "pick"}) == "" and SS.target_line({"kind": "pick"}) == ""
    assert capsys.readouterr().out.splitlines() == ["[rua] target line not worded (pick): KeyError('at')"]
