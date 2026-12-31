"""Make the task files of a training (prepare.sh runs both parts).

    $LAB_PY  make_data.py draw  DIR [--set full|small] [--families 30] [--per-family 13] [--seed 1]
    $VERL_PY make_data.py write DIR [--set full|small]

draw (needs the lab) chooses the tasks and writes DIR/<file>.rows.json; write (needs pandas) turns them into the parquet files veRL
reads.  A row holds only the task's name, its level, its kind (tag) and its turn cap; the agent loop builds the real prompt.

full: train.sh and evaluate.sh
    train   per family (one kind of L4 experiment) --per-family variants; L1 to L3: 16, 69 and 101 tasks.  Rows alternate four L4 and
            four others; every third L4 row (tag train_l4_scratch) starts from scratch, the others where the curriculum says (env_server.py).
            train.pool.json: {task: level}, what the curriculum draws from.
    val     one variant each of 26 L4 families, from scratch (dev_l4) and from the expert's half-way point (dev_l4_half), and
            10, 8 and 8 tasks of L1 to L3 (dev_l13)
small: small.sh: 64 tasks to train on, 32 to judge

Which variants train and which judge is decided by their numbers (chemlab/rl/registry.py: 1000 and up train, 100 to 999
judge); a task of a test set cannot be drawn.  The families are drawn, those that are judged first, so the judged experiments
are new variants of kinds that were practised.
"""
import argparse
import json
import os
import random
import re

TURNS = {1: 100, 2: 150, 3: 150, 4: 300}         # turn caps of the rows; from scratch and judged L4: LONG
LONG = 500
L13_TRAIN = {1: 16, 2: 69, 3: 101}
L13_SHARE = {1: 59, 2: 236, 3: 345}               # how often each level comes up among the others
L13_VAL = {1: 10, 2: 8, 3: 8}
SMALL = {'train': {1: 20, 2: 16, 3: 16, 4: 12}, 'dev': {1: 10, 2: 8, 3: 8, 4: 6}}
SMALL_TURNS = {1: 20, 2: 48, 3: 48, 4: 48}
N_VAL_FAMILIES = 26
N_ROWS = 1280


def family(tid):
    return re.sub(r'_s\d+$', '', str(tid))


def row(tid, level, tag, turns):
    return {'task_id': tid, 'level': level, 'tag': tag, 'max_turns': turns}


def ok(R, tid, split):
    """The task belongs to `split` (train or dev) and to no test set."""
    if R.split_of(tid) not in ('train', 'dev'):
        return False
    m = re.search(r'_s(\d+)$', tid)
    if m and not tid.startswith('l1_'):
        n = int(m.group(1))
        return n >= R.TRAIN_SEED_MIN if split == 'train' else R.DEV_SEEDS[0] <= n <= R.DEV_SEEDS[1]
    return R.split_of(tid) == split


def draw_level(R, rng, split, level, n):
    s, out = R.Sampler(split, levels=(level,)), []
    for _ in range(200 * n):
        if len(out) == n:
            return out
        t = s(rng)
        if t not in out and ok(R, t, split):
            out.append(t)
    raise SystemExit('only %d of %d %s tasks of level %d could be drawn' % (len(out), n, split, level))


def draw_families(R, rng, n_families, per_family):
    """{family: (training variants, one variant to judge or None)}"""
    from chemlab.rl.tasks import resolve
    gens = {}
    for name, tpl in R.trainable_templates(4):
        make = R._gen_make(name)
        gens.setdefault(family(make(tpl, R.TRAIN_SEED_MIN)['id']), (make, tpl))
    names = sorted(gens)
    rng.shuffle(names)
    own = {family(R._gen_make(name)(tpl, R.TRAIN_SEED_MIN)['id']) for name, tpl in R.trainable_templates(4) if tpl in R.own_templates()}
    names.sort(key=lambda f: f not in own)                          # your own kinds (CHEMLAB_ADDITIONS) come first
    if n_families > len(names):
        raise SystemExit('--families %d: there are only %d kinds of L4 experiments for training' % (n_families, len(names)))

    def some(f, split, n, lo, hi):
        make, tpl = gens[f]
        got = []
        for _ in range(400):
            if len(got) == n:
                break
            t = make(tpl, rng.randint(lo, hi))
            tid = t['id']
            try:
                if tid in got or family(tid) != f or not R.trainable_task(t) or not ok(R, tid, split) or not resolve(tid).get('gold'):
                    continue
            except KeyError:
                continue
            got.append(tid)
        return got
    out, judged = {}, 0
    for f in names:
        if len(out) == n_families:
            break
        train = some(f, 'train', per_family, R.TRAIN_SEED_MIN, 10 ** 9)
        if len(train) < per_family:
            print('%s: only %d variants, left out' % (f, len(train)))
            continue
        val = some(f, 'dev', 1, *R.DEV_SEEDS) if judged < N_VAL_FAMILIES else []
        judged += len(val)
        out[f] = (train, val[0] if val else None)
        print('%-40s %d to train%s' % (f, len(train), ', 1 to judge' if val else ''), flush=True)
    return out


def full(R, seed, n_families, per_family):
    rng = random.Random(seed)
    fam = draw_families(R, rng, n_families, per_family)
    l4 = [fam[f][0][i] for i in range(per_family) for f in sorted(fam)]
    l13 = {lv: draw_level(R, rng, 'train', lv, n) for lv, n in L13_TRAIN.items()}
    train, i4, count = [], 0, {lv: 0 for lv in l13}
    for i in range(N_ROWS):
        if i % 8 < 4:
            scratch = i4 % 3 == 0
            train.append(row(l4[i4 % len(l4)], 4, 'train_l4_scratch' if scratch else 'train', LONG if scratch else TURNS[4]))
            i4 += 1
        else:
            lv = rng.choices(list(L13_SHARE), weights=list(L13_SHARE.values()))[0]
            train.append(row(l13[lv][count[lv] % len(l13[lv])], lv, 'train', TURNS[lv]))
            count[lv] += 1
    judge = [v for _, v in (fam[f] for f in sorted(fam)) if v]
    val = [row(t, 4, tag, LONG) for tag in ('dev_l4', 'dev_l4_half') for t in judge]
    val += [row(t, lv, 'dev_l13', TURNS[lv]) for lv, n in L13_VAL.items() for t in draw_level(R, rng, 'dev', lv, n)]
    pool = {t: lv for lv, ts in l13.items() for t in ts}
    pool.update({t: 4 for t in l4})
    return {'train': train, 'val': val}, pool


def small(R, seed):
    rng = random.Random(seed)
    return {'small_train' if s == 'train' else 'small_val':
            [row(t, lv, s, SMALL_TURNS[lv]) for lv, n in SMALL[s].items() for t in draw_level(R, rng, s, lv, n)] for s in SMALL}


def draw(a):
    import lab_path
    lab_path.use()
    from chemlab.rl import registry as R
    pool = None
    if a.set == 'full':
        files, pool = full(R, a.seed, a.families, a.per_family)
        json.dump(pool, open(os.path.join(a.dir, 'train.pool.json'), 'w'), indent=0)
    else:
        files = small(R, a.seed)
    for name, rows in files.items():
        json.dump(rows, open(os.path.join(a.dir, name + '.rows.json'), 'w'), indent=0)
        json.dump(sorted({r['task_id'] for r in rows}), open(os.path.join(a.dir, name + '.ids.json'), 'w'), indent=0)
        print('%s: %d rows, %d tasks' % (name, len(rows), len({r['task_id'] for r in rows})))


def write(a):
    import pandas as pd
    for name in (('train', 'val') if a.set == 'full' else ('small_train', 'small_val')):
        rows = json.load(open(os.path.join(a.dir, name + '.rows.json')))
        pd.DataFrame([{'data_source': 'chemlab_L%d' % r['level'], 'agent_name': 'chemlab_agent',
                       'prompt': [{'role': 'user', 'content': 'chemlab task ' + r['task_id']}],
                       'reward_model': {'style': 'env', 'ground_truth': ''}, 'extra_info': dict(r, index=i)}
                      for i, r in enumerate(rows)]).to_parquet(os.path.join(a.dir, name + '.parquet'))
        print('%s: %d rows' % (os.path.join(a.dir, name + '.parquet'), len(rows)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=('draw', 'write'))
    ap.add_argument('dir')
    ap.add_argument('--set', default='full', choices=('full', 'small'))
    ap.add_argument('--families', type=int, default=30)
    ap.add_argument('--per-family', type=int, default=13)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    (draw if a.part == 'draw' else write)(a)


if __name__ == '__main__':
    main()
