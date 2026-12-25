"""Building blocks of the L4 graders (quality/qfam/<l4 module>.py: QFNS = {'<start of the task's name, e.g. l4_distill_fractionate>': fn}
with fn(task, c) -> dict(q=float in [0,1], kind=str, parts=dict)).  c is a compile.tasks.common.Check on the lab as it stands
(task['check'](c) has already run, so c.items holds the checks).

  purification : q_pur = log((1-x0)/(1-x)) / log((1-x0)/(1-xt)) clipped [0,1]  x  min(1, recovery/required_recovery)
  measurement  : 1 within tol, linear to 0 at 3*tol
  a reported value the instrument did not give -> q * 0.5
  identification: q = correct (0/1)
A required check about whether the reported or measured outcome is valid (right channel or record, measured as the method asks,
the product's prescribed process condition) is part of q: a reported value without the right measurement behind it ->
consistency() (q * 0.5); a process condition of the product -> that product's term * 0.5.  Housekeeping (caps, things put back,
doors closed, lab time) stays out of q; the pass covers it.  A reported final result that is calculated (a half-life, a residence
time, a remaining percentage) and whose check fails -> consistency() too, one halving per grader.  Intermediate numbers the task
also reports (a stock's content, a method setting) stay out of q.
"""
import inspect
import math


def clip(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(0.0, min(1.0, v))


def q_pur(x, x0, xt):
    """log-impurity progress of mass fraction x from x0 to target xt (0 at/below x0, 1 at/above xt)."""
    if x is None:
        return 0.0
    x = float(x)
    if x <= x0:
        return 0.0
    if x >= xt:
        return 1.0
    return clip(math.log((1.0 - x0) / (1.0 - x)) / math.log((1.0 - x0) / (1.0 - xt)))


def rec_factor(got, required):
    if got is None or not required or required <= 0:
        return 0.0
    return clip(float(got) / float(required))


def q_meas(err, tol, k=3.0):
    """|err| <= tol -> 1; linear to 0 at k*tol.  err=None -> 0."""
    if err is None or tol is None:
        return 0.0
    try:
        e = abs(float(err))
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(e):
        return 0.0
    tol = abs(float(tol))
    if tol == 0:
        return 1.0 if e == 0 else 0.0
    if e <= tol:
        return 1.0
    return clip(1.0 - (e - tol) / ((k - 1.0) * tol))


def q_meas_rel(got, truth, rel_tol, abs_floor=0.0, k=3.0):
    """measurement with a relative tolerance (rel_tol * |truth|, at least abs_floor)."""
    if got is None or truth is None:
        return 0.0
    tol = max(abs(float(truth)) * rel_tol, abs_floor)
    return q_meas(float(got) - float(truth), tol, k)


def consistency(q, consistent):
    """reported value inconsistent with the instrument -> q * 0.5 (consistent None = not applicable)."""
    return q if consistent in (None, True) else 0.5 * q


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def checks(c):
    """{check name: ok} of the checker items already in c."""
    return {it['check']: it['ok'] for it in c.items}


def check_like(c, *words):
    """ok of the first check whose name contains all words (case-insensitive); None if none."""
    for it in c.items:
        n = it['check'].lower()
        if all(w.lower() in n for w in words):
            return it['ok']
    return None


def closure(fn, name, _seen=None):
    """A free variable `name` of fn, searching nested closures (score -> numbers -> ...).  KeyError if absent."""
    _seen = _seen if _seen is not None else set()
    if fn is None or id(fn) in _seen:
        raise KeyError(name)
    _seen.add(id(fn))
    f = getattr(fn, '__func__', fn)
    code = getattr(f, '__code__', None)
    cells = getattr(f, '__closure__', None) or ()
    if code is not None:
        for n, cell in zip(code.co_freevars, cells):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if n == name:
                return v
        for n, cell in zip(code.co_freevars, cells):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if callable(v) and inspect.isfunction(v):
                try:
                    return closure(v, name, _seen)
                except KeyError:
                    pass
        g = getattr(f, '__globals__', {})
        if name in g and not name.startswith('__'):
            return g[name]
    raise KeyError(name)


def tclosure(task, name):
    """closure var of any of the task's callables (score, check, milestones)."""
    for k in ('score', 'check', 'milestones'):
        fn = task.get(k)
        if fn is None:
            continue
        try:
            return closure(fn, name)
        except KeyError:
            continue
    raise KeyError(name)


def final(q, passed, veto):
    return 0.0 if veto else 0.5 * clip(q) + 0.5 * (1.0 if passed else 0.0)
