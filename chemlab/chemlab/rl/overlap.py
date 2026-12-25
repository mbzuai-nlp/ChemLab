"""Does a drawn training task equal a fixed test task?  (off by default: nothing in the environment or the sampler calls this)

    python -m chemlab.rl.overlap l4_mp_standard_check_s1234 l2g_b10_prepare_px_s180441569     # these tasks
    python -m chemlab.rl.overlap --draw 40 --levels 2,3,4                                    # so many draws of every trainable template

    from chemlab.rl.overlap import equals_test
    equals_test(task)      # {'whole': id of the fixed task or None, 'nearly': id or None, 'words': id or None}

The ids of training variants (seeds from 1000 on) never equal those of the fixed tasks, but a template with few possible values can
draw the same content again.  ``whole``: the same words, the same lab, the same values the checker looks for and the same recorded
solution.  ``nearly``: the same but for the names of files and the numbers in names of samples.  ``words``: the same instruction, though hidden values (what is in the bottle, which fault is set) may differ.  A
difference that cannot be read from outside a function counts as a difference, and so does a hidden starting amount that
does not touch the right answer: ``whole`` and ``nearly`` are lower bounds."""
import argparse
import collections
import json
import random
import re

SKIP = ('id', 'seed', 'variant', 'source', 'kind', 'template')


def _plain(x, depth=0):
    """A task's content as plain data; functions by their name and the values they hold."""
    if depth > 7:
        return '..'
    if isinstance(x, (int, float, str, bool, type(None))):
        return x
    if isinstance(x, dict):
        return {str(k): _plain(v, depth + 1) for k, v in sorted(x.items(), key=lambda kv: str(kv[0])) if k not in SKIP}
    if isinstance(x, (list, tuple)):
        return [_plain(v, depth + 1) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(map(str, x))
    if callable(x):
        out = ['function', getattr(x, '__qualname__', str(type(x)))]
        out += [_plain(v, depth + 1) for v in (getattr(x, '__defaults__', None) or ())]
        out.append(_plain(getattr(x, '__kwdefaults__', None) or {}, depth + 1))
        for cell in (getattr(x, '__closure__', None) or ()):
            try:
                out.append(_plain(cell.cell_contents, depth + 1))
            except ValueError:
                out.append('empty')
        if hasattr(x, 'func'):
            out += [_plain(x.func, depth + 1), _plain(x.args, depth + 1), _plain(x.keywords, depth + 1)]
        return out
    if hasattr(x, '__dict__'):
        return _plain(vars(x), depth + 1)
    return str(type(x))


def whole(task):
    return json.dumps(_plain(task), sort_keys=True, default=str).replace(task['id'], 'ID')


def nearly(task):
    s = re.sub(r'[\w-]+\.(txt|json|csv|png)\b', r'FILE.\1', whole(task))
    return re.sub(r'(?<=[A-Za-z])([_-])\d+\b', r'\1N', s)


def words(task):
    return re.sub(r'\s+', ' ', str(task.get('instruction')).replace(task['id'], 'ID')).strip()


_index = None


def index():
    """{level: ({words: id}, {whole: id}, {nearly: id})} of every fixed task that is not a training or dev task."""
    global _index
    if _index is None:
        from ..labtasks import all_tasks
        from .registry import split_of
        _index = collections.defaultdict(lambda: ({}, {}, {}))
        for t in all_tasks():
            if split_of(t['id']) not in ('train', 'dev'):
                _index[t['level']][0].setdefault(words(t), t['id'])
                _index[t['level']][1].setdefault(whole(t), t['id'])
                _index[t['level']][2].setdefault(nearly(t), t['id'])
    return _index


def equals_test(task):
    w, a, n = index()[task['level']]
    return {'whole': a.get(whole(task)), 'nearly': n.get(nearly(task)), 'words': w.get(words(task))}


def count(draws, levels=(2, 3, 4), seed=0):
    """{level: {'drawn', 'whole', 'nearly', 'words', 'templates_whole': {template: n}}} over ``draws`` seeds of every trainable template."""
    from . import registry as R
    rng, out = random.Random(seed), {}
    for lv in levels:
        o = out[lv] = {'drawn': 0, 'whole': 0, 'nearly': 0, 'words': 0, 'templates': 0, 'templates_whole': collections.Counter()}
        for name, tpl in R.trainable_templates(lv):
            o['templates'] += 1
            for _ in range(draws):
                e = equals_test(R._gen_make(name)(tpl, rng.randint(R.TRAIN_SEED_MIN, 10 ** 9)))
                o['drawn'] += 1
                o['words'] += bool(e['words'])
                o['nearly'] += bool(e['nearly'])
                if e['whole']:
                    o['whole'] += 1
                    o['templates_whole'][tpl] += 1
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m chemlab.rl.overlap', description=__doc__.split('\n')[0])
    p.add_argument('task', nargs='*')
    p.add_argument('--draw', type=int, default=0, help='draws of every trainable template')
    p.add_argument('--levels', default='2,3,4')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    if a.task:
        from .tasks import resolve
        for i in a.task:
            try:
                e = equals_test(resolve(i))
            except KeyError as exc:
                print('%s: %s' % (i, exc.args[0]))
                continue
            print('%s: %s' % (i, 'equals %s' % e['whole'] if e['whole'] else 'equals %s but for names' % e['nearly'] if e['nearly'] else 'the words of %s, other hidden values' % e['words'] if e['words'] else 'no fixed test task'))
    if a.draw:
        for lv, o in count(a.draw, tuple(int(x) for x in a.levels.split(',')), a.seed).items():
            print('L%d: %d draws of %d trainable templates: %d equal a fixed test task (%d templates: %s); %d equal one but for names of files and samples; %d have its words' % (
                lv, o['drawn'], o['templates'], o['whole'], len(o['templates_whole']),
                ', '.join('%s %d' % x for x in o['templates_whole'].most_common(6)) or 'none', o['nearly'], o['words']))


if __name__ == '__main__':
    main()
