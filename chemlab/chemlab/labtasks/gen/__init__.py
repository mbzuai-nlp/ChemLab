"""Randomized generators of the level-2 (single-instrument SOP) and level-3 (recovery) world tasks, one generator per class
acceptance task (chemlab/compile/tasks/<class>_tasks.py; wrapped unchanged as L2/L3 in labtasks/l2_l3_existing.py).

A generator draws, from a seeded random.Random, the parameters of its source task that can vary within the contract's ranges
and the manual - set points, volumes, durations, methods, sample masses and ids, report files and units, which instrument of
the class (when several share the procedure), starting states - and for level 3 the fault or odd state that is injected
(contract-declared faults, door open, standby, power off, wrong method, missing sample ...).  It returns the task's world
(trusted host set-up), the instruction, a gold solution (bash, `chemlab ...`) and a checker that reads only the truth
(evaluator view, request log, report files), built from the source task's own world helpers and checks.

    from chemlab.labtasks.gen import make, variants
    t = make('b01_tare_beaker', 42)            # one variant: id l2g_b01_tare_beaker_s42, t['variant'] = the drawn parameters
    train = variants(2000, seed=1, level=2)    # over the level's generators, a fresh seed per task

Every task carries tags for the splits: instruments, class, manufacturer (the config's brand of each instrument) and model.
Score (the reward): 0 when the main check fails (the first check a generator adds; NoAct always fails it), else the fraction of
checks that pass - the convention of l2_l3_existing.  Source tasks that are not randomized are in NOT_RANDOMIZED with the reason.

Module layout: gen/g_<class>.py hold the generators (decorated with @gen); l2_gen.py / l3_gen.py are the level front ends
(fixed TASKS, variants, a CLI with show / run / validate).
"""
import importlib
import json
import math
import pkgutil
import random
from pathlib import Path

from ...hosts import say_skipped

HERE = Path(__file__).resolve().parent
REG = {}                 # source id -> {'fn': fn(R) -> dict, 'axes': str}
NOT_RANDOMIZED = {}      # source id -> reason
_cache = {}


def gen(src, axes):
    """Register fn(R) -> {'params': {...}, 'instruction', 'gold', 'check', 'world'?, 'instruments'?, 'config'?, 'main'?,
    'time_budget_s'?} as the generator of source task ``src``; ``axes`` says in words what varies."""
    def deco(fn):
        REG[src] = {'fn': fn, 'axes': axes}
        return fn
    return deco


def fixed(src, reason):
    NOT_RANDOMIZED[src] = reason


# ------------------------------------------------------------------ small helpers for the generators
def pick(R, seq):
    seq = list(seq)
    return seq[R.randrange(len(seq))]


def grid(R, lo, hi, step):
    """A value on the grid lo, lo+step, ... <= hi."""
    n = int(math.floor((hi - lo) / step + 1e-9))
    return round(lo + step * R.randint(0, n), 10)


def fmt(x, nd=6):
    """A number for an instruction or a command: no trailing zeros."""
    if isinstance(x, int) or float(x).is_integer():
        return str(int(x))
    return ('%.*f' % (nd, x)).rstrip('0').rstrip('.')


def report_name(R, stem, ext='.txt'):
    """A report file name: a variation of the source's stem (never the stem itself, so the source's gold does not fit)."""
    return pick(R, [stem + '_result', 'result_' + stem, stem + '_report', stem + '_out', 'my_' + stem]) + ext


def world_call(lab, iid, cap, args, evaluator=True):
    from ...compile.tasks.checks_common import world_call as wc
    return wc(lab, iid, cap, args, evaluator=evaluator)


def chain(*fns):
    """One world function running several in order (None entries skipped)."""
    fns = [f for f in fns if f]

    def world(lab):
        for f in fns:
            f(lab)
    return world


def settle(lab, s=30.0):
    lab.backend.advance(s)


# ------------------------------------------------------------------ sources, tags
def sources():
    """{source id: (class, task)} over every class suite (the 276 acceptance tasks)."""
    if 'sources' not in _cache:
        from ...tasks import suites
        _cache['sources'] = {t['id']: (cls, t) for cls, ts in suites().items() for t in ts}
    return _cache['sources']


def brands():
    if 'brands' not in _cache:
        from ...labbackend import load_config
        _cache['brands'] = {i['id']: (i.get('brand'), i.get('model')) for i in load_config()['instruments']}
    return _cache['brands']


def source_lab_s():
    if 'lab_s' not in _cache:
        try:
            _cache['lab_s'] = json.loads((HERE / 'source_lab_s.json').read_text())
        except (OSError, ValueError):
            _cache['lab_s'] = {}
    return _cache['lab_s']


def load():
    """Import every generator module gen/g_*.py (a broken module is reported, never hides the rest)."""
    if _cache.get('loaded'):
        return
    for m in sorted(pkgutil.iter_modules([str(HERE)]), key=lambda m: m.name):
        if m.name.startswith('g_'):
            try:
                importlib.import_module('%s.%s' % (__name__, m.name))
            except Exception as exc:                                          # noqa: BLE001
                say_skipped('labtasks.gen: skipped %s (%s: %s)' % (m.name, type(exc).__name__, exc))
    _cache['loaded'] = True


def level_of_source(src):
    from ..l2_l3_existing import level_of
    return level_of(sources()[src][1])[0]


def generators(level=None):
    """Source ids with a generator (of one level), sorted."""
    load()
    return sorted(s for s in REG if s in sources() and (level is None or level_of_source(s) == level))


def coverage(level=None):
    """{source id: 'generator' | reason} over the source tasks of a level."""
    load()
    out = {}
    for s in sorted(sources()):
        if level is not None and level_of_source(s) != level:
            continue
        out[s] = 'generator' if s in REG else NOT_RANDOMIZED.get(s, 'no generator yet')
    return out


def make_score(main):
    def score(c):
        items = c.items
        if not items:
            return 0.0
        m = items[0] if main is None else next((x for x in items if x['check'].startswith(main)), None)
        if m is None or not m['ok']:
            return 0.0
        return sum(1 for x in items if x['ok']) / len(items)
    return score


def make(src, seed, task_id=None):
    """Variant ``seed`` of source task ``src``: a world task dict (format of labtasks/common.py)."""
    load()
    cls, base = sources()[src]
    level = level_of_source(src)
    R = random.Random('gen23:%s:%s' % (src, seed))
    v = dict(REG[src]['fn'](R))
    params = v.pop('params', {})
    main = v.pop('main', None)
    t = {k: x for k, x in base.items() if k not in ('score',)}
    t.update(v)
    insts = list(t['instruments'])
    b = brands()
    lab_s = source_lab_s().get(src, 600.0)
    t.update({'id': task_id or 'l%dg_%s_s%s' % (level, src, seed), 'level': level, 'class': cls, 'source': src,
              'source_file': 'chemlab/compile/tasks/%s_tasks.py' % cls, 'variant': dict(params, seed=seed),
              'manufacturer': sorted({b.get(i, (None, None))[0] or '?' for i in insts}),
              'models': {i: b.get(i, (None, None))[1] for i in insts},
              'score': make_score(main), 'kind': v.get('kind', base.get('kind', '')),
              'time_budget_s': v.get('time_budget_s') or max(1800.0, 3.0 * lab_s)})
    t['instruments'] = insts
    return t


def variants(n, seed=0, level=None, sources_=None):
    """n tasks drawn round robin over the generators (of one level), each with its own seed: a training set."""
    names = list(sources_ or generators(level))
    R = random.Random('gen23-variants:%s:%s' % (level, seed))
    out = []
    order = names[:]
    for i in range(n):
        if i % len(names) == 0:
            R.shuffle(order)
        out.append(make(order[i % len(names)], R.randint(1000, 10 ** 9)))
    return out


def signature(t):
    """What makes a variant distinct: the source and its drawn parameters (without the seed)."""
    p = {k: v for k, v in t['variant'].items() if k != 'seed'}
    return t['source'] + ':' + json.dumps(p, sort_keys=True, default=str)


# ------------------------------------------------------------------ running and validation
def run(t, mode='gold', sandbox=False, out=None, timeout=1800):
    """Run a variant: mode 'gold' (its gold), 'noact' (nothing), 'source' (the source task's gold on the variant world)."""
    import contextlib
    import io
    import shutil
    import tempfile
    import time
    from ...compile.tasks.common import CHEMLAB_ROOT, run_task
    sol = {'gold': t['gold'], 'noact': '', 'source': sources()[t['source']][1]['gold']}[mode]
    d = Path(out) if out else Path(tempfile.mkdtemp(prefix='%s_%s_' % (t['id'][:60], mode), dir=str(_tmp_root(CHEMLAB_ROOT))))
    t0 = time.time()
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            r = run_task(t, d, solution=sol, sandbox=sandbox, timeout=timeout)
        res = {'passed': r['passed'], 'score': r.get('score'), 'requests': r['requests'], 'refused': r['refused'],
               'sim_s': r['sim_time_s'], 'wall_s': round(time.time() - t0, 2),
               'failed': [x['check'] + ': ' + x['detail'][:120] for x in r['checks'] if not x['ok']][:4]}
    except Exception as exc:                                                    # noqa: BLE001
        res = {'passed': None, 'score': None, 'error': '%s: %s' % (type(exc).__name__, str(exc)[:300]), 'wall_s': round(time.time() - t0, 2)}
    if not out:
        shutil.rmtree(d, ignore_errors=True)
    return res


def _tmp_root(root):
    p = Path(root) / 'build' / 'labtasks' / 'gen_runs'
    p.mkdir(parents=True, exist_ok=True)
    return p


def _validate_one(args):
    src, seed, sandbox, modes = args
    t = make(src, seed)
    out = {'id': t['id'], 'source': src, 'class': t['class'], 'level': t['level'], 'variant': t['variant'],
           'instruments': t['instruments'], 'manufacturer': t['manufacturer'], 'time_budget_s': t['time_budget_s']}
    for m in modes:
        out[m] = run(t, m, sandbox=sandbox)
    return out


def good(r):
    g, n = r.get('gold') or {}, r.get('noact') or {}
    return bool(g.get('passed')) and g.get('score') == 1.0 and n.get('passed') is False and n.get('score') == 0.0


def validate(level, n, seed=0, sandbox=False, workers=16, modes=('gold', 'noact', 'source'), sources_=None, out=None, log=print):
    """Run n variants of a level (drawn as variants(n, seed)): gold, NoAct and the source gold on each.  Writes a JSON report."""
    import time
    from multiprocessing import Pool
    load()
    ts = variants(n, seed, level, sources_)
    jobs = [(t['source'], t['variant']['seed'], sandbox, modes) for t in ts]
    t0 = time.time()
    rows = []
    with Pool(min(workers, len(jobs)), maxtasksperchild=20) as pool:
        for r in pool.imap_unordered(_validate_one, jobs):
            rows.append(r)
            if not good(r):
                log('BAD %s %s' % (r['id'], json.dumps({m: r.get(m) for m in modes}, default=str)[:600]))
    summary = summarize(rows, modes)
    summary.update({'level': level, 'n': n, 'seed': seed, 'sandbox': sandbox, 'wall_s': round(time.time() - t0, 1)})
    if out:
        Path(out).write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1, default=str))
    return summary, rows


def summarize(rows, modes=('gold', 'noact', 'source')):
    per = {}
    for r in rows:
        k = r['class']
        d = per.setdefault(k, {'n': 0, 'good': 0, 'gold_fail': 0, 'noact_nonzero': 0, 'source_gold_fails': 0, 'source_gold_lower': 0})
        d['n'] += 1
        d['good'] += good(r)
        g, na, s = r.get('gold') or {}, r.get('noact') or {}, r.get('source') or {}
        d['gold_fail'] += not (g.get('passed') and g.get('score') == 1.0)
        d['noact_nonzero'] += not (na.get('passed') is False and na.get('score') == 0.0)
        if 'source' in modes:
            d['source_gold_fails'] += not s.get('passed')
            d['source_gold_lower'] += (s.get('score') or 0.0) < 1.0
    tot = {k: sum(d[k] for d in per.values()) for k in ('n', 'good', 'gold_fail', 'noact_nonzero', 'source_gold_fails', 'source_gold_lower')}
    return {'total': tot, 'per_class': per}
