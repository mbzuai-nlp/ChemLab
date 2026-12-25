"""12-07: the persistent Python session of exec mode "session": model-written code runs here.  12-19: brought back live from
the parking folder (_parked/, README.txt there), rua/evolve/sandbox.py for the two-handed step session (rua/host2/step_session.py); unchanged but this line
(it never named a body).

Safety model (the code comes from our own model, but it is never trusted):
  1. AST check BEFORE anything runs (`check`): no import beyond math / numpy (+ numpy.linalg), no class, async, yield, with,
     global / nonlocal, bare `except:`; no name starting with '__', no attribute starting with '_' (so no dunder, no private
     harness state), no file / process / frame attributes (BANNED_ATTRS: numpy's load / save / fromfile / memmap / lib /
     ctypes ..., generator / frame / code / traceback attributes), no str.format with attribute or index fields, no huge
     constant exponent, code length cap.  A refused snippet runs nothing.
  2. The namespace holds only the session's functions (plain closures returning plain dicts / lists / numbers), math, np,
     ActionError and SAFE_BUILTINS (no open / eval / exec / getattr / type / __import__ beyond the whitelist importer).
     `print` writes to the snippet's own output buffer (no file=).
  3. Run-time cap: a trace function on the snippet's own frames (filename "<snippet>") raises CapExceeded once the block's
     wall time passes wall_s (checked on every line, loop back-edges included); a running tool (a primitive in physics)
     is never interrupted - the next call is refused by the caller's gate.  C-level work in one call (e.g. a huge
     sum(range(...))) is not interruptible: known limit.
  4. Caps / stop / infrastructure faults are BaseException subclasses the snippet cannot catch (a bare except is read as
     'except Exception', BaseException is not in the namespace); an infrastructure fault is re-raised to the harness after the snippet.
Memory bombs (e.g. [0] * 10**10 written with names) are not prevented: known limit (the process would see MemoryError).
"""
from __future__ import annotations

import ast
import builtins as _bi
import contextlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass

import numpy as np

MAX_CODE_CHARS = 6000
OUT_CHARS = 3000
VALUE_CHARS = 1500
ERROR_CHARS = 800
MAX_EXPONENT = 100
OWN_S = 20.0                                # a block's own Python, the robot's time left out: an endless loop held a simulator for wall_s = half an hour

ALLOWED_IMPORTS = {"math": math, "numpy": np, "numpy.linalg": np.linalg}
SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "chr", "dict", "divmod", "enumerate", "filter", "float", "frozenset", "int", "isinstance",
    "iter", "len", "list", "map", "max", "min", "next", "ord", "print", "range", "repr", "reversed", "round", "set", "slice",
    "sorted", "str", "sum", "tuple", "zip",
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "RuntimeError", "AssertionError",
    "StopIteration", "ArithmeticError", "LookupError",
)
BANNED_NAMES = {"eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr",
                "breakpoint", "help", "exit", "quit", "memoryview", "type", "object", "super", "classmethod",
                "staticmethod", "property", "dir", "hasattr", "BaseException", "SystemExit", "KeyboardInterrupt",
                "GeneratorExit", "bytearray", "issubclass"}
BANNED_ATTRS = {
    # numpy file / memory / foreign access
    "load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile", "dump",
    "dumps", "memmap", "open_memmap", "fromregex", "DataSource", "lib", "ctypeslib", "ctypes", "core", "f2py", "distutils",
    "testing", "show_config", "show_runtime", "info", "source", "who", "get_include", "char", "rec",
    # modules / processes reachable from anything
    "os", "sys", "subprocess", "builtins", "importlib", "system", "popen", "spawn", "fork", "exec", "eval", "open",
    "format_map", "mro",
}
BANNED_ATTR_PREFIXES = ("_", "gi_", "cr_", "ag_", "f_", "tb_", "co_", "func_")
BANNED_NODES = {
    ast.ClassDef: "classes", ast.AsyncFunctionDef: "async", ast.AsyncFor: "async", ast.AsyncWith: "async",
    ast.Await: "await", ast.Yield: "yield", ast.YieldFrom: "yield", ast.With: "with", ast.Global: "global",
    ast.Nonlocal: "nonlocal",
}
_FMT_FIELD = re.compile(r"\{[^{}:!]*[.\[]")   # a field NAME with attribute / index access (format spec after : is fine)


class Refused(ValueError):
    """The snippet was refused before running (AST check)."""


class ActionError(Exception):
    """A primitive the contract refused (unknown / missing field, out of bounds, episode over).  Catchable by the snippet."""


class CapExceeded(BaseException):
    """A cap of the block or the episode was reached (not catchable by the snippet)."""


class Stop(BaseException):
    """done() was called or the episode ended: the rest of the block does not run (not an error)."""


class _InfraAbort(BaseException):
    pass


def check(code, protected=()):
    """Refused(msg) when the snippet uses anything outside the session's rules; else the parsed module.
    protected: names the snippet may not rebind (the session's functions: a shadowed function would stay broken for the
    rest of the episode - seen on a Qwen train run, 12-07)."""
    if len(code) > MAX_CODE_CHARS:
        raise Refused(f"the block has {len(code)} characters; at most {MAX_CODE_CHARS}")
    try:
        tree = ast.parse(code, "<snippet>", "exec")
    except SyntaxError as exc:
        raise Refused(f"SyntaxError: {exc.msg} (line {exc.lineno})") from None
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        for t, what in BANNED_NODES.items():
            if isinstance(node, t):
                raise Refused(f"line {line}: {what} not allowed in the session")
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    raise Refused(f"line {line}: import {a.name} not allowed (only math, numpy, numpy.linalg)")
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_IMPORTS:
                raise Refused(f"line {line}: from {node.module} import not allowed (only math, numpy, numpy.linalg)")
            for a in node.names:
                if a.name == "*" or a.name.startswith("_") or a.name in BANNED_ATTRS:
                    raise Refused(f"line {line}: from {node.module} import {a.name} not allowed")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in BANNED_NAMES:
                raise Refused(f"line {line}: name {node.id!r} not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith(BANNED_ATTR_PREFIXES) or node.attr in BANNED_ATTRS:
                raise Refused(f"line {line}: attribute .{node.attr} not allowed")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:                      # 12-22: a bare 'except:' is taken as 'except Exception:' (caps, stop and faults still pass)
                node.type = ast.copy_location(ast.Name("Exception", ast.Load()), node)
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            args = node.args
            for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
                if a is not None and a.arg.startswith("__"):
                    raise Refused(f"line {line}: argument name {a.arg!r} not allowed")
            if isinstance(node, ast.FunctionDef) and node.name.startswith("__"):
                raise Refused(f"line {line}: function name {node.name!r} not allowed")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            r = node.right
            if isinstance(r, ast.Constant) and isinstance(r.value, (int, float)) and abs(r.value) > MAX_EXPONENT:
                raise Refused(f"line {line}: exponent {r.value} too large")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            recv = node.func.value
            if not (isinstance(recv, ast.Constant) and isinstance(recv.value, str)):
                raise Refused(f"line {line}: .format only on a string literal (or use an f-string)")
            if _FMT_FIELD.search(recv.value):
                raise Refused(f"line {line}: format fields with '.' or '[' not allowed (use an f-string)")
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):                        # .format reached other than as a call (e.g. f = "".format)
        if isinstance(node, ast.Attribute) and node.attr == "format":
            if id(node) not in called:
                raise Refused(f"line {getattr(node, 'lineno', '?')}: .format only as a direct call on a string literal")
    if protected:
        for node in ast.walk(tree):
            bound = []
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.append(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
                if isinstance(node, ast.FunctionDef):
                    bound.append(node.name)
                a = node.args
                bound += [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x is not None]
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                bound += [(x.asname or x.name).split(".")[0] for x in node.names]
            elif isinstance(node, ast.ExceptHandler) and node.name:
                bound.append(node.name)
            for b in bound:
                if b in protected:
                    raise Refused(f"line {getattr(node, 'lineno', '?')}: '{b}' is a session function; it cannot be "
                                  "reassigned - store results under another name")
    return tree


TAGGED = re.compile(r"<parameter=(?:code|python|script)>(.*?)</parameter>", re.S)
FENCE_OPEN = re.compile(r"^```\s*(python|py|python3)?\s*$", re.I)


def extract_code(text):
    """The ```python block of a reply (fences must start a line; a bare ``` block counts when no tagged block exists).  Of several blocks the
    last one that is not empty (12-22: a model that writes a draft first means its last one).  ValueError when there is none, or when the
    reply ends inside a block (it was cut off)."""
    tagged = [c for c in TAGGED.findall(text or "") if c.strip()]
    if tagged:                                         # the 27B writes the code as a tool call now and then (3 of one verb's 12 turns): the same code
        return re.sub(r"^\s*```\w*\s*\n|\n\s*```\s*$", "", tagged[-1].strip("\n"))
    blocks, cur, tag = [], None, None
    for line in (text or "").splitlines():
        s = line.strip()
        if cur is None:
            m = FENCE_OPEN.match(s)
            if m:
                cur, tag = [], (m.group(1) or "").lower()
            elif s.startswith("```"):
                cur, tag = [], "other"
        elif s.startswith("```"):
            blocks.append((tag, "\n".join(cur)))
            cur = None
        else:
            cur.append(line)
    if cur is not None and cur:                        # an unclosed last block (reply cut off): not run
        raise ValueError("the ```python block is not closed (no closing ```); nothing ran")
    py = [b for t, b in blocks if t in ("python", "py", "python3")]
    if not py:
        py = [b for t, b in blocks if t == ""]
    if not py:
        loose = re.search(r"<tool_call>(.*)", text or "", re.S)      # the code stands after a bare tag, without a fence (10 of the 27B's 1580 turns)
        code = "\n".join(x for x in loose[1].splitlines() if not re.match(r"\s*(</?\w[^>]*>?|python)\s*$", x)) if loose else ""
        try:
            if code.strip() and ast.parse(code).body:
                return code.strip("\n")
        except SyntaxError:
            pass
        raise ValueError("no ```python block in the reply; nothing ran")
    full = [b for b in py if b.strip()]
    if not full:
        raise ValueError("the ```python block is empty; nothing ran")
    return re.sub(r"^\s*<(code|block|python)>[ \t]*\n|\n[ \t]*</(code|block|python)>\s*$", "", full[-1])         # <code> .. </code> inside the fence (the 27B's first turn, 3 tries of 12): the same code


def freeze(v):
    """A plain copy (JSON types) of a value handed to the snippet, so the snippet never holds harness objects."""
    return json.loads(json.dumps(v, default=str))


def _importer(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002 - __import__ signature
    if level or name not in ALLOWED_IMPORTS:
        raise ImportError(f"import {name} not allowed (only math, numpy, numpy.linalg)")
    if fromlist:
        return ALLOWED_IMPORTS[name]
    return ALLOWED_IMPORTS[name.split(".")[0]]


@dataclass
class Result:
    stdout: str = ""
    value: str | None = None
    error: str | None = None
    rejected: bool = False
    stopped: bool = False
    infra: BaseException | None = None
    wall_s: float = 0.0


class Sandbox:
    """One persistent namespace.  table: name -> (callable, signature, meaning) or name -> callable."""

    def __init__(self, table, *, wall_s=240.0, infra_types=None):
        if infra_types is None:
            try:
                from x_harness.core.errors import InfrastructureError
                infra_types = (InfrastructureError,)
            except ImportError:
                infra_types = ()
        self.infra_types = tuple(infra_types)
        self.table = {k: (v if isinstance(v, tuple) else (v, k + "(...)", "")) for k, v in table.items()}
        self.wall_s = float(wall_s)
        self._t0, self._out, self._out_n, self._tool_depth, self._infra, self._tool_s = None, [], 0, 0, None, 0.0
        b = {n: getattr(_bi, n) for n in SAFE_BUILTIN_NAMES}
        b["print"] = self._print
        b["__import__"] = _importer
        self.ns = {"__builtins__": b, "__name__": "session", "math": math, "np": np, "ActionError": ActionError}
        self._own = {name: self._guard(fn) for name, (fn, _, _) in self.table.items()}
        self.ns.update(self._own)
        self.protected = frozenset(self.table) | {"ActionError"}

    # functions --------------------------------------------------------------------------
    def _guard(self, fn):
        infra = self.infra_types

        def call(*a, **k):
            try:
                return fn(*a, **k)
            except infra as exc:
                self._infra = exc
                raise _InfraAbort() from None
        call.__name__ = getattr(fn, "__name__", "fn")
        return call

    def _print(self, *args, sep=" ", end="\n", flush=False):
        s = str(sep).join(str(a) for a in args) + str(end)
        if self._out_n < 4 * OUT_CHARS:
            self._out.append(s)
        self._out_n += len(s)

    @contextlib.contextmanager
    def in_tool(self):
        t0 = time.monotonic()
        self._tool_depth += 1
        try:
            yield
        finally:
            self._tool_depth -= 1
            if self._tool_depth == 0:
                self._tool_s += time.monotonic() - t0

    def elapsed(self):
        return 0.0 if self._t0 is None else time.monotonic() - self._t0

    # tracing (run-time cap on the snippet's own frames) --------------------------------------
    def _local(self, frame, event, arg):
        if event == "line" and self._tool_depth == 0:
            t = self.elapsed()
            if t > self.wall_s:
                raise CapExceeded(f"run-time cap of this block ({self.wall_s:.0f} s) reached")
            if t - self._tool_s > OWN_S:
                raise CapExceeded(f"the block's own code ran for {OWN_S:.0f} s outside the session's functions (an endless loop?); it was ended")
        return self._local

    def _global(self, frame, event, arg):
        if frame.f_code.co_filename == "<snippet>":
            return self._local
        return None

    # run --------------------------------------------------------------------------------
    def run(self, code):
        res = Result()
        t0 = time.monotonic()
        try:
            tree = check(code, protected=("ActionError",))
            self.ns.update(self._own)                 # 12-22: a function's name used for a variable (state = state()) is the function again in the next block
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            body = compile(tree, "<snippet>", "exec")
            tail = compile(last, "<snippet>", "eval") if last is not None else None
        except Refused as exc:
            res.rejected, res.error = True, str(exc)[:ERROR_CHARS]
            return res
        except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError) as exc:
            # 12-22: what parses but does not compile (return outside a function, an argument given twice) is a refused block like any other.
            # It left the session as an exception = a simulator failure: the verb's result was deleted and the room opened anew (6 of 11 in run1)
            line = getattr(exc, "lineno", None)
            res.rejected, res.error = True, (f"{'SyntaxError' if isinstance(exc, SyntaxError) else type(exc).__name__}: {getattr(exc, 'msg', None) or exc}"
                                             + (f" (line {line})" if line else ""))[:ERROR_CHARS]
            return res
        self._out, self._out_n, self._infra, self._t0, self._tool_s = [], 0, None, t0, 0.0
        prev = sys.gettrace()
        sys.settrace(self._global)
        try:
            exec(body, self.ns)  # noqa: S102 - checked by check(); restricted namespace
            if tail is not None:
                v = eval(tail, self.ns)  # noqa: S307
                if v is not None:
                    res.value = _cut(_safe_repr(v), VALUE_CHARS)
        except _InfraAbort:
            res.infra = self._infra
            res.error = f"infrastructure fault: {self._infra}"[:ERROR_CHARS]
        except Stop as exc:
            res.stopped, res.error = True, str(exc)[:ERROR_CHARS]
        except CapExceeded as exc:
            res.error = f"CapExceeded: {exc}"[:ERROR_CHARS]
        except Exception as exc:  # noqa: BLE001 - every error of the snippet is its feedback
            res.error = f"{type(exc).__name__}: {exc}"[:ERROR_CHARS] + _where(exc)
        finally:
            sys.settrace(prev)
            self._t0 = None
        out = "".join(self._out)
        if self._out_n > len(out) or len(out) > OUT_CHARS:
            out = _cut(out, OUT_CHARS) + f"\n[output cut: {self._out_n} characters printed]"
        res.stdout = out.rstrip("\n")
        res.wall_s = time.monotonic() - t0
        return res

    def close(self):
        self.ns.clear()


def _cut(s, n):
    if len(s) <= n:
        return s
    h = int(n * 0.7)
    return s[:h] + " ... " + s[-(n - h - 5):]


def _safe_repr(v):
    try:
        with np.printoptions(precision=4, suppress=True, threshold=60):
            return repr(v)
    except Exception as exc:  # noqa: BLE001
        return f"<unrepresentable {type(v).__name__}: {exc}>"


def _where(exc):
    tb = exc.__traceback__
    line = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == "<snippet>":
            line = tb.tb_lineno
        tb = tb.tb_next
    return f" (line {line})" if line else ""
