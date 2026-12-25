"""Task selection with the frozen splits respected.

``purpose='eval'`` may use any split (held-out test splits are what evaluation is for); ``purpose='train'`` refuses every test
split (test_*: L4 test_iid / test_ood..., L5 test_l5, L6 test_l6) exactly as text_rl/env_server.py does - L5/L6 never train.
Task lists: a YAML/py list of ids, a file (one id per line, '#' comments), or ``sample:<split>:<levels>:<n>:<seed>``
(registry.Sampler, L1-L4 only).
"""
import random

TRAIN_SPLITS = ('train', 'dev')


class SplitError(ValueError):
    pass


def check_purpose(task_id, split, purpose):
    if purpose == 'train' and split not in TRAIN_SPLITS:
        raise SplitError('task %s is in split %s: only %s may be used for training' % (task_id, split, TRAIN_SPLITS))


def parse_list(spec):
    if isinstance(spec, (list, tuple)):
        return [str(x) for x in spec]
    spec = str(spec)
    if spec.startswith('sample:'):
        _, split, levels, n, seed = spec.split(':')
        from chemlab.rl import registry
        s = registry.Sampler(split, levels=tuple(int(x) for x in levels.split(',')))
        rng = random.Random(int(seed))
        out = []
        for _ in range(50 * int(n)):
            t = s(rng)
            if t not in out:
                out.append(t)
            if len(out) >= int(n):
                break
        return out
    if ',' in spec and not spec.endswith(('.txt', '.list')):
        return [x.strip() for x in spec.split(',') if x.strip()]
    import os
    from .paths import REPO
    if not os.path.isabs(spec) and os.path.exists(os.path.join(REPO, spec)):
        spec = os.path.join(REPO, spec)
    try:
        with open(spec) as f:
            return [ln.split('#')[0].strip() for ln in f if ln.split('#')[0].strip()]
    except FileNotFoundError:
        return [spec]


def select(spec, purpose='eval'):
    from ..envs.text.env import split_of
    ids = parse_list(spec)
    out = []
    for t in ids:
        sp = split_of(t)
        check_purpose(t, sp, purpose)
        out.append({'task_id': t, 'split': sp, 'level': 6 if t.startswith('l6_') else int(t[1]) if t[:1] == 'l' and t[1:2].isdigit() else None})
    return out
