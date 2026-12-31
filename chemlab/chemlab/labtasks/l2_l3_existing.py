"""Levels 2, 3 (and 4): the 276 class acceptance tasks of the compile layer (chemlab/compile/tasks/<class>_tasks.py) as world tasks.

They are single-instrument SOPs (level 2) and recovery tasks (level 3); three use two instruments (level 4, see L4).  Nothing is
copied: each world task is a shallow copy of the suite's own dict (the same world, instruction, gold and check functions, the
same id) with a level tag and a score added, so `python -m chemlab.tasks` and the class suites are unchanged.  Run them here
with `python -m chemlab.labtasks run ID --gold` (same harness and sandbox).

Levels (common.LEVELS):
* L3 - the task kind says recovery (130 tasks: a fault or an odd state the agent meets as an error and must fix, e.g. "recovery:
  unstable reading (doors open)"), plus ws05_autoclave_abort (a wrong cycle is running: an odd state to stop first, then finish);
* L4 - the three two-instrument tasks (L4 below; they fit L4 loosely: results or a utility of one instrument serve the other, no
  matter moves between them - `level_note` says so);
* L2 - the rest (single-instrument SOPs: one to many steps, long actions with jobs, reports).

Score (the reward, 0-1): the fraction of the task's checks that pass, and 0 when its main check fails.  The main check is the first
check the task's checker adds - the suites check the asked outcome (or the evidence that the instrument was used) first - except
in the 15 tasks of MAIN, where doing nothing already passes the first check (e.g. "blade coating finished" on an idle coater, "cell
at 20 °C" in the default lab): there the main check is the first check that doing nothing fails (found by running NoAct; the
position and the name are frozen below).  So NoAct scores 0 on every task, the gold scores 1, and an agent that reaches the main
goal but misses side conditions (a door left open, a report missing) gets partial credit.  A checker crash scores 0.
"""
import sys

from ..hosts import say_skipped

# two-instrument tasks -> why they are level 4 (and the level they would have otherwise)
L4 = {
    'b08_compare_two': ('two balances weighed, their results compared in one report (no matter moves between them)', 2),
    'qa10_two_instruments': ('ICP-OES and flame AAS measured, their copper results compared in one report (no matter moves)', 2),
    'ev02_rotavap_vacuum_pump': ('the rotary evaporator works with the external vacuum controller (a utility shared between two '
                                 'instruments); also a recovery: the rotavap has no vacuum verb, the error says to use the pump', 3),
}
L3_EXTRA = {'ws05_autoclave_abort': 'a wrong autoclave cycle is running: an odd state to stop before the right one'}

# tasks whose first check already passes when nothing is done: (position, name) of the main check = the first check NoAct fails
MAIN = {
    'c09_gc7890_recover_no_program': (1, 'initial time 1 min'),
    'co03_dip_recover_clamp': (1, 'clamp closed on the 1 mm slide'),
    'co04_blade_coat': (1, 'gap 75 µm left'),
    'co06_slotdie_recover_prime': (1, 'bed set to 70 °C'),
    'en04_hood_night': (1, 'night setback on'),
    'ev04_lyo_recover_start': (1, 'cycle running'),
    'ev09_spray_preheat': (1, 'feed 4 mL/min'),
    'ex02_sfe_stop_vent': (1, 'pressure released (below 10 mbar gauge)'),
    'pm01_density': (1, 'a density measurement is stored'),
    'pm09_moisture': (1, 'drying time 5 min'),
    'rx02_electrolysis': (2, 'electrolysis finished'),
    'sp02_mill_recover_finished': (1, 'ground 30 s in the new cycle'),
    'sp10_tcspc_lifetime': (1, 'a decay (not an IRF) at 525 nm'),   # 525 nm (was 519 nm, the help example)
    'ws01_wash_glassware': (2, 'a programme ran to its end (cycle counter)'),
    'ws02_washer_restart': (3, 'the first run was cancelled and a new one started (cycle counter 2)'),
}


def level_of(task):
    """(level, reason) of a class acceptance task."""
    tid, kind = task['id'], task.get('kind', '')
    if tid in L4:
        return 4, L4[tid][0]
    if 'recovery' in kind.lower():
        return 3, 'recovery task (kind: %s)' % kind
    if tid in L3_EXTRA:
        return 3, L3_EXTRA[tid]
    return 2, 'single-instrument SOP (kind: %s)' % kind


def main_check(tid, items):
    """The main check of a finished run (an item of Check.items), or None when the checker did not add it."""
    pos, name = MAIN.get(tid, (0, None))
    if name is None:
        return items[0] if items else None
    if len(items) > pos and items[pos]['check'].startswith(name[:30]):
        return items[pos]
    return next((x for x in items if x['check'].startswith(name[:30])), None)


def make_score(tid):
    def score(c):
        items = c.items
        m = main_check(tid, items)
        if m is None or not m['ok']:
            return 0.0
        return sum(1 for x in items if x['ok']) / len(items)
    return score


def wrap(cls, task):
    level, why = level_of(task)
    w = dict(task)                     # shallow: the suite's own world / gold / check functions, unchanged
    w.update({'level': level, 'level_note': why, 'class': cls, 'score': make_score(task['id']),
              'source': 'chemlab/compile/tasks/%s_tasks.py' % cls})
    if task['id'] in L4:
        w['level_otherwise'] = L4[task['id']][1]
    return w


def _tasks():
    from ..tasks import suites
    return [wrap(cls, t) for cls, ts in suites().items() for t in ts]


try:
    TASKS = _tasks()
except Exception as exc:                                                    # noqa: BLE001 - never break the world-task listing
    say_skipped('labtasks.l2_l3_existing: class suites not loaded (%s: %s)' % (type(exc).__name__, exc))
    TASKS = []


# ------------------------------------------------------------------ validation: python -m chemlab.labtasks.l2_l3_existing [--no-sandbox] [--workers N]
def _run_one(args):
    import contextlib
    import io
    import shutil
    import time
    from ..compile.tasks.common import CHEMLAB_ROOT, run_task
    tid, sandbox = args
    t = next(x for x in TASKS if x['id'] == tid)
    out = {'level': t['level'], 'class': t['class']}
    for mode in ('gold', 'noact'):
        d = CHEMLAB_ROOT / 'build' / 'labtasks' / 'l23_runs' / mode / tid
        t0 = time.time()
        try:
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                r = run_task(t, d, solution=None if mode == 'gold' else '', sandbox=sandbox, timeout=1800)
            out[mode] = {'passed': r['passed'], 'score': r.get('score'), 'requests': r['requests'], 'refused': r['refused'],
                         'sim_s': r['sim_time_s'], 'wall_s': round(time.time() - t0, 2),
                         'failed': [x['check'] for x in r['checks'] if not x['ok']][:3]}
        except Exception as exc:                                             # noqa: BLE001
            out[mode] = {'passed': None, 'score': None, 'error': '%s: %s' % (type(exc).__name__, exc)}
        shutil.rmtree(d, ignore_errors=True)
    return tid, out


def main(argv=None):
    import json
    import time
    from multiprocessing import Pool
    from ..compile.tasks.common import CHEMLAB_ROOT
    a = list(sys.argv[1:] if argv is None else argv)
    sandbox = '--no-sandbox' not in a
    workers = int(a[a.index('--workers') + 1]) if '--workers' in a else 16
    ids = [t['id'] for t in TASKS]
    t0 = time.time()
    res = {}
    with Pool(min(workers, len(ids))) as pool:
        for tid, r in pool.imap_unordered(_run_one, [(i, sandbox) for i in ids]):
            res[tid] = r
            ok = r['gold'].get('passed') and r['gold'].get('score') == 1.0 and r['noact'].get('passed') is False and r['noact'].get('score') == 0.0
            if not ok:
                print('BAD', tid, json.dumps(r)[:500], flush=True)
    out = CHEMLAB_ROOT / 'build' / 'labtasks' / ('l23_validate%s.json' % ('' if sandbox else '_nosandbox'))
    out.write_text(json.dumps({'sandbox': sandbox, 'wall_s': round(time.time() - t0, 1), 'tasks': res}, indent=1))
    good = sum(1 for r in res.values() if r['gold'].get('passed') and r['gold'].get('score') == 1.0
               and r['noact'].get('passed') is False and r['noact'].get('score') == 0.0)
    print('%d/%d good (gold passes with score 1, NoAct fails with score 0); %.0f s wall -> %s' % (good, len(res), time.time() - t0, out))
    return 0 if good == len(res) else 1


if __name__ == '__main__':
    sys.exit(main())
