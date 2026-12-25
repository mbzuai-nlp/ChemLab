"""Run summaries and the acceptance table (level x backend x agent x profile)."""
import json
from pathlib import Path


def _mean(xs):
    xs = [float(x) for x in xs if isinstance(x, (int, float))]
    return round(sum(xs) / len(xs), 4) if xs else None


def _sum(xs):
    return round(sum(float(x) for x in xs if isinstance(x, (int, float))), 1)


def rows(eps):
    """One row per (level, executor, agent, profile)."""
    groups = {}
    for e in eps:
        k = (e.get('level'), e.get('executor'), e.get('agent'), e.get('profile'))
        groups.setdefault(k, []).append(e)
    out = []
    for (lv, ex, ag, pr), g in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        codes = {}
        for e in g:
            for c, n in (e.get('failure_codes') or {}).items():
                codes[c] = codes.get(c, 0) + n
        out.append({'level': lv, 'executor': ex, 'agent': ag, 'profile': pr, 'n': len(g),
                    'passed': sum(1 for e in g if e.get('passed')), 'score': _mean([e.get('score') for e in g]),
                    'reward': _mean([e.get('reward') for e in g]), 'commands': _mean([e.get('commands') for e in g]),
                    'lab_time_s': _mean([e.get('lab_time_s') for e in g]), 'wall_s': _mean([e.get('wall_s') for e in g]),
                    'sim_s': _sum([e.get('sim_s') for e in g]),
                    'ended': sorted({str(e.get('ended')) for e in g}), 'failure_codes': codes,
                    'tasks': [e.get('task') for e in g]})
    return out


def table_md(rs):
    head = '| level | backend | agent | profile | n | passed | score | reward | commands | lab time s | wall s | ended | failure codes seen |'
    lines = [head, '|' + '---|' * 13]
    for r in rs:
        codes = ', '.join('%s x%d' % kv for kv in sorted(r['failure_codes'].items())) or '-'
        lines.append('| L%s | %s | %s | %s | %d | %d/%d | %s | %s | %s | %s | %s | %s | %s |' % (
            r['level'], r['executor'], r['agent'], r['profile'], r['n'], r['passed'], r['n'], r['score'], r['reward'],
            r['commands'], r['lab_time_s'], r['wall_s'], ', '.join(r['ended']), codes))
    return '\n'.join(lines)


def episodes_md(eps):
    lines = ['| task | backend | agent | profile | passed | score | ended | commands | refused | lab s | wall s | codes |',
             '|' + '---|' * 12]
    for e in eps:
        codes = ', '.join('%s x%d' % kv for kv in sorted((e.get('failure_codes') or {}).items())) or '-'
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            e.get('task'), e.get('executor'), e.get('agent'), e.get('profile'), e.get('passed'), _f(e.get('score')),
            e.get('ended'), e.get('commands'), e.get('refused'), _f(e.get('lab_time_s')), _f(e.get('wall_s')), codes))
    return '\n'.join(lines)


def _f(x):
    return ('%.3f' % x) if isinstance(x, float) else x


def write_summary(out, eps):
    out = Path(out)
    rs = rows(eps)
    (out / 'summary.json').write_text(json.dumps({'rows': rs, 'episodes': [
        {k: e.get(k) for k in ('task', 'level', 'executor', 'agent', 'profile', 'passed', 'score', 'reward', 'ended', 'commands',
                               'refused', 'lab_time_s', 'wall_s', 'failure_codes', 'tokens_in', 'tokens_out')} for e in eps]},
        indent=1, default=str))
    (out / 'summary.md').write_text('# %s\n\n%s\n\n## Episodes\n\n%s\n' % (out.name, table_md(rs), episodes_md(eps)))
    return rs


def collect(dirs):
    """Every episode.json under the given run directories."""
    eps = []
    for d in dirs:
        for p in sorted(Path(d).glob('**/episode.json')):
            if '_refs' in p.parts:
                continue
            try:
                eps.append(json.loads(p.read_text()))
            except json.JSONDecodeError:
                pass
    return eps
