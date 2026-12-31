"""Task registry and the training-ground splits, written as data (rl/data/).

    python -m chemlab.rl.registry build                 # data/task_registry.jsonl + data/splits.json (+ splits.md summary)
    python -m chemlab.rl.registry show [--split S] [--level N]
    python -m chemlab.rl.registry build --resplit --force   # draw the class / maker split again: NOT for normal use (see below)

Registry: one line per concrete task - every registered task (L1 test items, L2/L3, the fixed L4 seeds, L5) and every L1 pool
item - with level, kind, source module, the lab's instruments, the instruments the gold uses (ids named in the gold script), their
instrument classes (primary class of the compile layer + secondary roles), their manufacturers, and the split.  Template
generators (modules with TEMPLATES + make(template, seed): L4) are listed once each with their templates, seed ranges and which
templates may be trained on.

Splits (seed 20261026).  FROZEN: the class and maker choices were drawn once and are kept in splits.json; every
later build reuses them and only labels the tasks.  They are never drawn again in normal use: today the
material world bridges most instruments, so the drawing rule below no longer fits (the classes it forces into training are more
than 20), and a new draw would reshuffle every split.  ``build --resplit`` therefore refuses unless ``--force`` is given too.
Consequence: an instrument bridged after 2026-10-26 whose class is held out (or whose maker is) stays held out, and every task
whose gold uses it - L4 templates included - is test-only (test_heldout_class / test_heldout_maker), never training data.
How the frozen choice was made:
* classes - 30 instrument classes (+ 'thin', the 5 instruments without a class adapter, kept with training).  The classes of the
  instruments the material world bridged on 2026-10-26 (world/bridges*.py), of four that followed soon after (RV 10,
  Selekt, H-Cube, Monowave 400) and of every instrument an L4/L5 gold used then were forced into training (so that L4 and L5
  measure composition on known instrument kinds, not transfer to an unknown kind).  The 10 held-out classes were drawn at random
  from the other classes; the rest fill the 20 training classes.
* manufacturers - within the training classes, every instrument of a held-out maker is test only (drawn with the classes and
  frozen with them).  OHAUS is held out by design:
  its two balances (Pioneer PX224/E, Scout SPX2201) sit in the balance class next to the METTLER TOLEDO XPR204E, so the test asks
  whether an agent that learnt one maker's balance (XPR command set, touch panel) can use another maker's (Pioneer/Scout menus,
  different verbs and states) from its contract alone; no L4 template gold uses an OHAUS balance (they are distractors there).
  Further makers were drawn at random among the eligible ones (all instruments in training classes, each class keeps an
  instrument of a training maker, none used by an L4 template gold or bridged then) with at least two instruments, until the
  held-out makers held >= 10 % of the training-class instruments.
* levels - L6 never in training (test_l6: the whole-lab tasks of labtasks/level6.py; they are listed only with a lab inventory
  switched on, and a build refuses to write while CHEMLAB_INVENTORY is set, so the training registry is built with the switch off
  and can never hold them).  L5 never in training (test_l5).  L1: the l1_split (test 200 / held-out template mates / training pool), dev = 5 % of
  the training templates.  L2/L3: the registered class-suite tasks are fixed test instances (test_iid); training comes from the
  generators (labtasks/gen).  L4: the fixed seeds are test_iid; training = template variants with seeds >= 1000, dev =
  seeds 100-999.  Every labtasks module l<N>_*.py is picked up by a build (new L4 modules of later rounds too: their TASKS are
  fixed test instances, their TEMPLATES + make(template, seed) generators); a template whose gold uses a held-out instrument is
  not trainable; two modules that give their variants the same id are reported (duplicate_variant_ids) - resolve() would
  take the first.
* per task, in this order: L6 -> test_l6; L5 -> test_l5; a used instrument in a held-out class -> test_heldout_class; a used instrument of a
  held-out maker -> test_heldout_maker; else by level as above.  A held-out instrument standing unused in a training task's lab
  (a distractor) is allowed and flagged (heldout_distractors).
* panel split 70/36 (the sensory ladder): read from labtasks/panel_ladder_data/split.json and copied here.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

from .. import additions
from ..labtasks.lab_filter import drop_instruments

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
CHEMLAB_ROOT = HERE.parents[1]
REGISTRY_FILE = DATA / 'task_registry.jsonl'
SPLITS_FILE = DATA / 'splits.json'
SPLITS_MD = DATA / 'splits.md'
GOLD_TIMES_FILE = DATA / 'gold_lab_times.json'
TEMPLATE_TIMES_FILE = DATA / 'template_lab_times.json'
SEED = 20261026
N_HELDOUT_CLASSES = 10
MAKER_TARGET = 0.10
FORCED_HELDOUT_MAKERS = ('OHAUS',)
ROUND4_BRIDGED = ('ika_rv10_digital_v', 'biotage_selekt', 'thalesnano_hcube', 'antonpaar_monowave400')   # round-4 briefs
TRAIN_SEED_MIN, DEV_SEEDS = 1000, (100, 999)
TEST_NOTE = ('Test tasks: please do not train on these.  They are published with their solutions so that anybody can check them; every task '
             'whose split begins with test_ is one.  The files of the L4 to L6 tasks and this list carry the canary string, so that they can be kept out of training texts.')
CANARY = 'chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2'
MAKER_ALIAS = {'Agilent BioTek': 'Agilent', 'Biolin Scientific KSV NIMA': 'Biolin Scientific', 'Cytiva / Precision NanoSystems': 'Cytiva'}
SPLIT_NAMES = ('train', 'dev', 'test_iid', 'test_heldout_class', 'test_heldout_maker', 'test_l5', 'test_l6', 'excluded')
_cache = {}


# ---------------------------------------------------------------------------------------------- instruments
def instruments():
    """{iid: {name, brand, model, maker, class, classes}} for the 203 instruments (l1_templates.json + adapter roles)."""
    if 'inst' in _cache:
        return _cache['inst']
    meta = json.loads((CHEMLAB_ROOT / 'chemlab' / 'labtasks' / 'l1_templates.json').read_text())['instruments']
    sec = {}
    for f in sorted((CHEMLAB_ROOT / 'configs' / 'adapters').glob('*.json')):
        d = json.loads(f.read_text())
        for iid, m in (d.get('members') or {}).items():
            if isinstance(m, dict) and m.get('role') == 'secondary':
                sec.setdefault(iid, []).append(d.get('class') or f.stem)
    out = {}
    for iid, e in meta.items():
        brand = e.get('brand') or '?'
        out[iid] = {'name': e.get('name'), 'brand': brand, 'model': e.get('model'), 'maker': MAKER_ALIAS.get(brand, brand),
                    'class': e.get('class'), 'classes': [e.get('class')] + sorted(set(sec.get(iid, [])) - {e.get('class')})}
    _cache['inst'] = out
    return out


def used_instruments(task):
    """Instruments the gold uses: the lab's instrument ids named in the gold script (all of them when it names none)."""
    gold = task.get('gold') or ''
    used = [i for i in task['instruments'] if re.search(r'(?<![\w])%s(?![\w])' % re.escape(i), gold)]
    return used or list(task['instruments'])


def bridged_instruments():
    from ..world import bridges as B
    B.load_plugins()
    return sorted(set(B.BRIDGES) | set(ROUND4_BRIDGED))


# ---------------------------------------------------------------------------------------------- the frozen choices
def world_classes():
    """Classes that must be training classes: bridged instruments + instruments used by L4/L5 golds (fixed tasks and templates)."""
    from .tasks import registered
    meta = instruments()
    ids = set(bridged_instruments())
    for t in registered().values():
        if t['level'] >= 4 and not t.get('source'):                          # world tasks (the class-suite L4 tasks are not)
            ids |= set(used_instruments(t))
    for g in generator_sources():
        if g['level'] >= 4:
            for n in g['templates']:
                try:
                    ids |= set(used_instruments(g['make'](n, TRAIN_SEED_MIN)))
                except Exception:                                           # noqa: BLE001
                    pass
    return sorted({c for i in ids if i in meta for c in meta[i]['classes']} - {'thin'})


def generator_sources():
    """[{'name', 'level', 'prefix', 'templates', 'make', 'fixed'}]: the seeded generators - labtasks modules with TEMPLATES and
    make(template, seed) (L4), and the L2/L3 generators of labtasks/gen (make(source task, seed) -> l<N>g_<src>_s<seed>)."""
    if 'gens' in _cache:
        return _cache['gens']
    from .tasks import labtask_modules, template_modules
    out = []
    for mod, pre, names in template_modules():
        out.append({'name': mod.__name__.rsplit('.', 1)[1], 'level': int(pre[1:]), 'prefix': pre, 'templates': list(names),
                    'make': mod.make, 'fixed': sorted(t['id'] for t in getattr(mod, 'TASKS', []))})
    try:
        from ..labtasks import gen as G
        fixed = {}
        for mod in labtask_modules():
            if mod.__name__.rsplit('.', 1)[1] in ('l2_gen', 'l3_gen'):
                fixed[int(mod.__name__.rsplit('.', 1)[1][1])] = sorted(t['id'] for t in getattr(mod, 'TASKS', []))
        for lv in (2, 3):
            names = G.generators(lv)
            if names:
                out.append({'name': 'gen (L%d)' % lv, 'level': lv, 'prefix': 'l%dg' % lv, 'templates': list(names), 'make': G.make,
                            'fixed': fixed.get(lv, [])})
    except Exception:                                                       # noqa: BLE001 - no L2/L3 generators (yet)
        pass
    _cache['gens'] = out
    return out


def template_used(seeds=(1000, 1001, 1002), levels=(4,), names=None):
    """{(generator, template): instruments its gold uses over a few training seeds} (default: the L4 templates)."""
    out = {}
    for g in generator_sources():
        if g['level'] not in levels or names is not None and g['name'] not in names:
            continue
        for n in g['templates']:
            used = set()
            for s in seeds:
                try:
                    used |= set(used_instruments(g['make'](n, s)))
                except Exception:                                           # noqa: BLE001 - a broken template trains nothing
                    used.add('?')
            out[(g['name'], n)] = sorted(used)
    return out


def trainable_task(task):
    """True when a concrete task may be trained on: not L5, no used instrument in a held-out class or of a held-out maker."""
    _, splits = load()
    meta = instruments()
    held_c, held_i = set(splits['class_split']['heldout']), set(splits['maker_split']['instruments'])
    if task['level'] >= 5:                       # L5 and L6 (test_l5 / test_l6) are never trained on
        return False
    used = used_instruments(task)
    return not any(i in held_i or set(meta.get(i, {}).get('classes', [])) & held_c for i in used)


def make_class_split(seed=SEED):
    meta = instruments()
    classes = sorted({c for e in meta.values() for c in e['classes']} - {'thin'})
    forced = world_classes()
    rest = [c for c in classes if c not in forced]
    n_train = len(classes) - N_HELDOUT_CLASSES
    if len(forced) > n_train:
        raise ValueError('%d world classes do not fit into %d training classes' % (len(forced), n_train))
    held = sorted(random.Random('classes:%s' % seed).sample(rest, N_HELDOUT_CLASSES))
    train = sorted(c for c in classes if c not in held)
    count = {c: sum(1 for e in meta.values() if e['class'] == c) for c in classes + ['thin']}
    return {'seed': seed, 'n_classes': len(classes), 'train': train, 'heldout': held, 'forced_train': forced,
            'thin': 'the 5 thin-only instruments (no class adapter) go with training',
            'instruments_per_class': count,
            'rule': 'forced_train = classes of bridged instruments (world/bridges*.py + round-4 RV 10, Selekt, H-Cube, Monowave 400) '
                    'and of instruments used by L4/L5 golds; heldout = %d drawn with random.Random("classes:%s").sample from the '
                    'other classes (sorted); train = the rest' % (N_HELDOUT_CLASSES, seed)}


def make_maker_split(class_split, seed=SEED):
    meta = instruments()
    train_cls = set(class_split['train']) | {'thin'}
    in_train = {i for i, e in meta.items() if set(e['classes']) <= train_cls}
    world_used = set(bridged_instruments())
    for used in template_used().values():
        world_used |= set(used)
    by_maker = {}
    for i in sorted(meta):
        by_maker.setdefault(meta[i]['maker'], []).append(i)

    def eligible(m, held):
        insts = by_maker[m]
        if not all(i in in_train for i in insts):
            return False
        if m not in FORCED_HELDOUT_MAKERS and any(i in world_used for i in insts):
            return False
        for i in insts:                                                     # the class keeps an instrument of a training maker
            c = meta[i]['class']
            if not any(meta[j]['class'] == c and meta[j]['maker'] not in held | {m} for j in in_train):
                return False
        return True

    held = set()
    for m in FORCED_HELDOUT_MAKERS:
        if m in by_maker and eligible(m, held):
            held.add(m)
    cands = sorted(m for m in by_maker if m not in held and len([i for i in by_maker[m] if i in in_train]) >= 2)
    random.Random('makers:%s' % seed).shuffle(cands)
    target = MAKER_TARGET * len(in_train)
    for m in cands:
        if sum(len(by_maker[x]) for x in held) >= target:
            break
        if eligible(m, held):
            held.add(m)
    insts = sorted(i for m in held for i in by_maker[m])
    return {'seed': seed, 'heldout_makers': sorted(held), 'instruments': insts, 'n_train_class_instruments': len(in_train),
            'fraction': round(len(insts) / max(1, len(in_train)), 3),
            'per_maker': {m: {'instruments': by_maker[m], 'classes': sorted({meta[i]['class'] for i in by_maker[m]})} for m in sorted(held)},
            'rule': 'OHAUS forced (balance class: METTLER TOLEDO XPR204E trains, OHAUS PX224E/SPX2201 test); others: makers with >= 2 '
                    'training-class instruments, all in training classes, none bridged or used by an L4 template gold, each class '
                    'keeping a training-maker instrument; shuffled with random.Random("makers:%s"), added until >= %d %% of the '
                    'training-class instruments' % (seed, int(MAKER_TARGET * 100))}


def panel_split():
    p = CHEMLAB_ROOT / 'chemlab' / 'labtasks' / 'panel_ladder_data' / 'split.json'
    if not p.exists():
        return {'source': None, 'note': 'labtasks/panel_ladder_data/split.json not found (agent ladder builds it)'}
    d = json.loads(p.read_text())
    return {'source': 'chemlab/labtasks/panel_ladder_data/split.json', 'seed': d.get('seed'), 'n_instruments': d.get('n_instruments'),
            'train': sorted(d.get('train') or []), 'test': sorted(d.get('test') or []),
            'note': 'the sensory-ladder panel tasks keep their own instrument split (stratified by class); it is orthogonal to the '
                    'class/maker split of the world tasks'}


# ---------------------------------------------------------------------------------------------- per task
def _l1_dev_templates(train_items, seed=SEED, frac=0.05):
    tpls = sorted({t['template'] for t in train_items})
    k = max(1, int(round(frac * len(tpls))))
    return set(random.Random('l1dev:%s' % seed).sample(tpls, k))


def classify(task, cls_split, mk_split, l1_info=None):
    """(split, reason, extra) of one concrete task."""
    meta = instruments()
    held_cls, held_inst = set(cls_split['heldout']), set(mk_split['instruments'])
    used = used_instruments(task)
    classes = sorted({c for i in used if i in meta for c in meta[i]['classes']})
    held_d = sorted(i for i in task['instruments'] if i not in used and (i in held_inst or set(meta.get(i, {}).get('classes', [])) & held_cls))
    extra = {'instruments_used': used, 'classes': classes, 'makers': sorted({meta[i]['maker'] for i in used if i in meta}),
             'heldout_distractors': held_d}
    if task['level'] == 6:
        return 'test_l6', 'L6 whole-lab tasks are held-out evaluation, never trained on', extra
    if task['level'] == 5:
        return 'test_l5', 'L5 syntheses are never trained on', extra
    hc = sorted(set(classes) & held_cls)
    if hc:
        return 'test_heldout_class', 'uses held-out class %s' % ', '.join(hc), extra
    hm = sorted(i for i in used if i in held_inst)
    if hm:
        return 'test_heldout_maker', 'uses %s (held-out maker %s)' % (', '.join(hm), ', '.join(sorted({meta[i]['maker'] for i in hm}))), extra
    if task['level'] == 1:
        s = (l1_info or {}).get(task['id'])
        if s == 'test':
            return 'test_iid', 'L1 test split (l1_split.json)', extra
        if s == 'held_out':
            return 'excluded', 'L1 template mate of a test item (l1_split.json held_out)', extra
        if s == 'dev':
            return 'dev', 'L1 dev template (5 % of training templates)', extra
        return 'train', 'L1 training pool', extra
    if task['level'] in (2, 3):
        return 'test_iid', 'registered L%d instance (training: the L2/L3 generators)' % task['level'], extra
    return 'test_iid', 'fixed L4 instance (training: template variants, seeds >= %d)' % TRAIN_SEED_MIN, extra


class FrozenSplitError(RuntimeError):
    pass


class L6SwitchError(RuntimeError):
    pass


FROZEN_NOTE = ('The class / maker split was drawn once (2026-10-26) and is frozen: builds reuse it and only label the tasks.  '
               'Instruments bridged later keep their split; a task whose gold uses a held-out instrument is test-only.  '
               '`build --resplit` refuses unless --force (a new draw reshuffles every split; the 10-26 rule no longer fits).')


def template_entry(make, name, used, meta, held_c, held_i, level):
    """Trainability of one generator template: {'instruments_used', 'classes', 'trainable', 'heldout_distractors',
    'heldout_dropped', 'why_not', 'variant_prefix'}.  used: the instruments its gold uses over a few training seeds."""
    used = [i for i in used if i in meta]
    cls = sorted({c for i in used for c in meta[i]['classes']})
    bad_c = sorted(set(cls) & held_c)
    bad_m = sorted(i for i in used if i in held_i)
    ok_any = not bad_c and not bad_m
    held_all = {i for i in meta if i in held_i or set(meta[i].get('classes', [])) & held_c}
    dropped, drop_error, prefix, error = [], None, None, None
    try:
        t0 = make(name, TRAIN_SEED_MIN)
        prefix = str(t0.get('id', '')).rsplit('_s', 1)[0] or None
        try:                                                                # what a training variant's lab is (rl/tasks.resolve)
            t1 = drop_instruments(t0, held_all)
            dropped = list(t1.get('dropped_instruments') or [])
        except ValueError as exc:                                           # a held-out instrument the task itself names
            t1, drop_error = t0, str(exc)
        lab = sorted(set(t1['instruments']) - set(used))
    except Exception as exc:                                                # noqa: BLE001 - a broken template trains nothing
        lab, ok_any, error = [], False, '%s: %s' % (type(exc).__name__, exc)
    dis = sorted(i for i in lab if i in held_all)                           # left after the drop: must be none
    if dis:
        ok_any = False
    if not ok_any and level in (2, 3) and not bad_c and not error:
        ok_any = any(i not in held_i for i in used)                         # a generator that picks one of several makers: some seeds train
    why = (('held-out class %s' % bad_c if bad_c else '') + (' held-out maker instrument %s' % bad_m if bad_m else '')
           + (' held-out instrument %s stays in the lab (%s)' % (dis, drop_error or 'not dropped') if dis else '')
           + (' make(%r, %d) failed: %s' % (name, TRAIN_SEED_MIN, error) if error else '')).strip()
    return {'instruments_used': used, 'classes': cls, 'trainable': ok_any, 'heldout_distractors': dis, 'heldout_dropped': dropped,
            'why_not': why, 'variant_prefix': prefix}


def build(resplit=False, write=True, force=False):
    from .tasks import registered
    from ..labtasks import l1_single
    import os
    if write and os.environ.get('CHEMLAB_INVENTORY'):
        raise L6SwitchError('registry build with CHEMLAB_INVENTORY set (%s): the training registry is built with the lab-inventory '
                            'switch off, so no L6 task and no lab version enters it (test_l6 guard).  Unset it and build again.'
                            % os.environ['CHEMLAB_INVENTORY'])
    if write:
        additions.no_write('registry build')
    if resplit and not force:
        raise FrozenSplitError('the class / maker split is frozen (rl/data/splits.json, drawn 2026-10-26; see the module doc): '
                               '--resplit would reshuffle every split.  Add --force only if that is really wanted.')
    if not SPLITS_FILE.exists() and not resplit:
        raise FrozenSplitError('the frozen split %s is missing: restore it (it is data, not a cache); drawing a new one needs '
                               '--resplit --force' % SPLITS_FILE)
    old = json.loads(SPLITS_FILE.read_text()) if SPLITS_FILE.exists() and not resplit else {}
    cls_split = old.get('class_split') or make_class_split()
    mk_split = old.get('maker_split') or make_maker_split(cls_split)
    frozen = dict(old.get('frozen') or {'drawn': '2026-10-26 (first build; splits.json of %s)' % old.get('built', '?')}) if old else \
        {'drawn': __import__('time').strftime('%Y-%m-%d %H:%M:%S')}
    frozen['note'] = FROZEN_NOTE
    l1s = l1_single.split()
    l1_info = {i: 'test' for i in l1s.get('test') or []}
    l1_info.update({i: 'held_out' for i in l1s.get('held_out') or []})
    train_items = l1_single.train()
    dev_tpls = set(old.get('l1_dev_templates') or []) or _l1_dev_templates(train_items)
    for t in train_items:
        if t['template'] in dev_tpls:
            l1_info[t['id']] = 'dev'
    rows = []
    seen = set()
    tasks = list(registered().values()) + [t for t in l1_single.pool() if t['id'] not in registered()]
    for t in tasks:
        if t['id'] in seen:
            continue
        seen.add(t['id'])
        split, why, extra = classify(t, cls_split, mk_split, l1_info)
        rows.append(dict({'id': t['id'], 'level': t['level'], 'kind': t.get('kind'), 'source': _source(t), 'task_class': t.get('class'),
                          'template': t.get('template'), 'instruments': list(t['instruments']),
                          'time_budget_s': t.get('time_budget_s'), 'world': bool(t.get('lab_config')), 'split': split, 'why': why}, **extra))
    rows.sort(key=lambda r: (r['level'], r['id']))
    gens = []
    tu = template_used(levels=(2, 3, 4))
    meta = instruments()
    held_c, held_i = set(cls_split['heldout']), set(mk_split['instruments'])
    prefixes = {}
    for g in generator_sources():
        tpls = {}
        for n in g['templates']:
            tpls[n] = template_entry(g['make'], n, tu[(g['name'], n)], meta, held_c, held_i, g['level'])
            if tpls[n]['variant_prefix'] and g['level'] >= 4:
                prefixes.setdefault(tpls[n]['variant_prefix'], []).append('%s:%s' % (g['name'], n))
        gens.append({'module': g['name'], 'level': g['level'], 'id_pattern': '%s_<template>_s<seed>' % g['prefix'], 'templates': tpls,
                     'train_seeds': '>= %d (random.randint(%d, 10**9)); every drawn variant is checked (trainable_task)' % (
                         TRAIN_SEED_MIN, TRAIN_SEED_MIN), 'dev_seeds': '%d-%d' % DEV_SEEDS, 'test_fixed': g['fixed']})
    sets = {s: {} for s in SPLIT_NAMES}
    for r in rows:
        sets[r['split']].setdefault('L%d' % r['level'], []).append(r['id'])
    counts = {s: {lv: len(v) for lv, v in sorted(d.items())} for s, d in sets.items()}
    for g in gens:
        counts.setdefault('train_generators', {})['%s: L%d templates trainable' % (g['module'], g['level'])] = '%d of %d' % (
            sum(1 for v in g['templates'].values() if v['trainable']), len(g['templates']))
    dup = {k: v for k, v in sorted(prefixes.items()) if len(v) > 1}
    if dup:
        import sys
        print('registry: WARNING two generator templates give their variants the same id (resolve takes the first): %s' % dup, file=sys.stderr)
    try:
        bridged = bridged_instruments()
    except Exception as exc:                                                # noqa: BLE001 - informational only
        bridged, frozen['bridged_error'] = [], '%s: %s' % (type(exc).__name__, exc)
    frozen['bridged_instruments'] = len(bridged)
    frozen['bridged_heldout'] = sorted(i for i in bridged if i in held_i or set(meta.get(i, {}).get('classes', [])) & held_c)
    for r in rows:
        if r['split'].startswith('test'):
            r['canary'] = CANARY
    splits = {'please': TEST_NOTE, 'canary': CANARY, 'seed': SEED, 'built': __import__('time').strftime('%Y-%m-%d %H:%M:%S'), 'frozen': frozen, 'duplicate_variant_ids': dup,
              'class_split': cls_split, 'maker_split': mk_split,
              'panel_split': panel_split(), 'l1_dev_templates': sorted(dev_tpls), 'generators': gens, 'counts': counts,
              'sets': {s: d for s, d in sets.items()},
              'rules': __doc__.split('Splits', 1)[1].strip()}
    if write:
        DATA.mkdir(parents=True, exist_ok=True)
        with open(REGISTRY_FILE, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        SPLITS_FILE.write_text(json.dumps(splits, ensure_ascii=False, indent=1))
        SPLITS_MD.write_text(summary_md(splits, rows))
    return rows, splits


def _source(t):
    if t.get('source'):
        return t['source']
    tid = t['id']
    if tid.startswith('l1_'):
        return 'labtasks/l1_single.py'
    for mod in __import__('chemlab.rl.tasks', fromlist=['x']).labtask_modules():
        if any(x.get('id') == tid for x in getattr(mod, 'TASKS', [])):
            return 'labtasks/%s.py' % mod.__name__.rsplit('.', 1)[1]
    return None


def summary_md(splits, rows):
    cs, ms = splits['class_split'], splits['maker_split']
    fz = splits.get('frozen') or {}
    lines = ['# Training-ground splits (generated by `python -m chemlab.rl.registry build`; do not edit)', '',
             '**%s**  Canary: `%s`.' % (TEST_NOTE, CANARY), '',
             'Seed %s, built %s.' % (splits['seed'], splits['built']), '',
             '**Frozen**: %s Drawn %s.' % (fz.get('note', FROZEN_NOTE), fz.get('drawn', '?')), '',
             'Bridged instruments now: %s; of them held out (their tasks are test-only): %s.' % (
                 fz.get('bridged_instruments', '?'), ', '.join(fz.get('bridged_heldout') or []) or 'none'), '',
             '**Training classes (%d)**: %s' % (len(cs['train']), ', '.join(cs['train'])), '',
             '- of which forced (world / L4-L5 instruments): %s' % ', '.join(cs['forced_train']), '',
             '**Held-out classes (%d)**: %s' % (len(cs['heldout']), ', '.join('%s (%d)' % (c, cs['instruments_per_class'].get(c, 0)) for c in cs['heldout'])), '',
             '**Held-out makers**: %s - %d instruments (%.0f %% of %d training-class instruments): %s' % (
                 ', '.join(ms['heldout_makers']), len(ms['instruments']), 100 * ms['fraction'], ms['n_train_class_instruments'],
                 ', '.join(ms['instruments'])), '',
             '| split | L1 | L2 | L3 | L4 | L5 |', '|---|---|---|---|---|---|']
    for s in SPLIT_NAMES:
        c = splits['counts'].get(s, {})
        lines.append('| %s | %s |' % (s, ' | '.join(str(c.get('L%d' % lv, 0)) for lv in range(1, 6))))
    lines += ['', 'Template generators (training variants, seeds >= %d; dev seeds %d-%d):' % (TRAIN_SEED_MIN, DEV_SEEDS[0], DEV_SEEDS[1])]
    for g in splits['generators']:
        tr = [n for n, v in g['templates'].items() if v['trainable']]
        nt = ['%s (%s)' % (n, v['why_not']) for n, v in g['templates'].items() if not v['trainable']]
        lines.append('- %s (L%d): %d trainable templates: %s%s' % (g['module'], g['level'], len(tr), ', '.join(tr),
                                                                 ('; not trainable: ' + ', '.join(nt)) if nt else ''))
    ps = splits['panel_split']
    lines += ['', 'Panel split (sensory ladder): %s' % (('%d train / %d test instruments, from %s' % (len(ps['train']), len(ps['test']), ps['source']))
                                                     if ps.get('source') else ps.get('note')), '']
    nd = sum(1 for r in rows if r['split'] in ('train', 'dev') and r['heldout_distractors'])
    lines.append('Training/dev tasks with a held-out instrument standing unused in the lab (distractor): %d registered; '
                 'trainable templates with one: %s.' % (nd, ', '.join('%s (%s)' % (n, ', '.join(v['heldout_distractors']))
                                                                     for g in splits['generators'] for n, v in g['templates'].items()
                                                                     if v['trainable'] and v['heldout_distractors']) or 'none'))
    lines.append('Held-out instruments taken out of the labs of training/dev variants (rl/tasks.resolve -> labtasks/lab_filter.'
                 'drop_instruments): %s.' % (', '.join('%s (%s)' % (n, ', '.join(v.get('heldout_dropped') or []))
                                                      for g in splits['generators'] for n, v in g['templates'].items()
                                                      if v['trainable'] and v.get('heldout_dropped')) or 'none'))
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------------------------- use
def heldout_instruments():
    """Instruments a training task must not show: those in a held-out class and those of a held-out maker (splits.json).  Training
    and dev variants leave them out of their labs (rl/tasks.resolve -> labtasks/lab_filter.drop_instruments)."""
    _, splits = load()
    meta = instruments()
    held_c, held_i = set(splits['class_split']['heldout']), set(splits['maker_split']['instruments'])
    return sorted(i for i, m in meta.items() if i in held_i or set(m.get('classes', [])) & held_c)


def load():
    if 'reg' not in _cache:
        if not REGISTRY_FILE.exists() or not SPLITS_FILE.exists():
            build()
        rows = [json.loads(x) for x in REGISTRY_FILE.read_text(encoding='utf-8').splitlines() if x.strip()]
        _cache['reg'] = ({r['id']: r for r in rows}, json.loads(SPLITS_FILE.read_text()))
        if additions.task_modules():
            _with_own(*_cache['reg'])
    return _cache['reg']


def _with_own(reg, splits):
    """The tasks of your additions beside the shipped ones, by the same rules, in memory only: a fixed task (TASKS) is a test instance, or a
    training item at L1; variants of a template train from seed 1000 on."""
    import importlib
    names = sorted(additions.task_modules())
    mods = [importlib.import_module('chemlab.labtasks.' + n) for n in names]
    cs, ms = splits['class_split'], splits['maker_split']
    for mod, name in zip(mods, names):
        for t in getattr(mod, 'TASKS', []):
            split, why, extra = classify(t, cs, ms)
            reg[t['id']] = dict({'id': t['id'], 'level': t['level'], 'kind': t.get('kind'), 'source': 'tasks/%s.py' % name, 'task_class': t.get('class'),
                                 'template': t.get('template'), 'instruments': list(t['instruments']), 'time_budget_s': t.get('time_budget_s'),
                                 'world': bool(t.get('lab_config')), 'split': split, 'why': why}, **extra)
            splits['sets'].setdefault(split, {}).setdefault('L%d' % t['level'], []).append(t['id'])
    own = {g['name']: g for g in generator_sources() if g['name'] in names}
    used = template_used(levels=(2, 3, 4), names=set(own))
    held_c, held_i = set(cs['heldout']), set(ms['instruments'])
    for name, g in sorted(own.items()):
        splits['generators'].append({'module': name, 'level': g['level'], 'id_pattern': '%s_<template>_s<seed>' % g['prefix'], 'test_fixed': g['fixed'],
                                     'templates': {n: template_entry(g['make'], n, used.get((name, n), []), instruments(), held_c, held_i, g['level'])
                                                   for n in g['templates']}})


def own_templates():
    """Names of the templates in the task files of your additions."""
    names = additions.task_modules()
    return sorted({n for g in load()[1]['generators'] if g['module'] in names for n in g['templates']})


def split_of(task_id, source=None):
    """The split of any task id: the registry's row; a generator variant drawn for training/dev (source names it); else the task
    classified with the frozen class/maker split (a task added after the last build)."""
    reg, splits = load()
    r = reg.get(task_id)
    if r:
        return r['split']
    src = source or ''
    if '_dev_' in src:
        return 'dev'
    if '_train_' in src:
        return 'train'
    from .tasks import resolve
    try:
        t = resolve(task_id)
    except KeyError:
        return None
    if t.get('variant') is not None and t['level'] in (2, 3, 4) and task_id not in {x for g in splits['generators'] for x in g['test_fixed']}:
        return 'train' if trainable_task(t) else classify(t, splits['class_split'], splits['maker_split'])[0]
    return classify(t, splits['class_split'], splits['maker_split'])[0]


def gold_lab_times():
    """{task id: the gold's lab time (s)} from the expert recordings (data/gold_lab_times.json)."""
    if 'gold_times' not in _cache:
        try:
            _cache['gold_times'] = json.loads(GOLD_TIMES_FILE.read_text())
        except (OSError, ValueError):
            _cache['gold_times'] = {}
    return _cache['gold_times']


def variant_key(task_id):
    """The template part of a seeded variant id (``l4_concentrate_s123`` -> ``l4_concentrate``), else None."""
    m = re.match(r'^(.*)_s\d+$', str(task_id))
    return m.group(1) if m else None


def template_lab_times():
    """{variant key: {'max_s', 'median_s', 'n', ...}} from data/template_lab_times.json (``python -m chemlab.rl.registry
    template-times``): what the gold of a template took on a few training seeds."""
    if 'template_times' not in _cache:
        try:
            _cache['template_times'] = json.loads(TEMPLATE_TIMES_FILE.read_text())
        except (OSError, ValueError):
            _cache['template_times'] = {}
    return _cache['template_times']


def ref_lab_time(task_id):
    """The lab time an episode of task_id is measured against (s): the gold's own (gold_lab_times), else for a fresh seed of a
    template the most its gold took on the seeds measured (template_lab_times; a fast seed is judged leniently rather than a slow
    one harshly), else None."""
    g = gold_lab_times().get(task_id)
    if isinstance(g, (int, float)):
        return float(g)
    k = variant_key(task_id)
    row = template_lab_times().get(k) if k else None
    return float(row['max_s']) if row and isinstance(row.get('max_s'), (int, float)) else None


def _time_job(args):
    tid, run_root = args
    import os
    import shutil
    from .experts import record_shell
    from .tasks import resolve
    d = Path(run_root) / ('%d-%s' % (os.getpid(), tid[:60]))
    try:
        _, _, res, _ = record_shell(resolve(tid), d)
        return tid, bool(res.get('passed')), float(res.get('lab_time_s') or 0.0), None
    except Exception as exc:                                                # noqa: BLE001
        return tid, False, None, '%s: %s' % (type(exc).__name__, exc)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def measure_template_times(n_seeds=3, levels=(2, 3, 4), workers=16, log=print, missing_only=False):
    """Run the gold (shell form) of n_seeds training variants per trainable template; merge into data/template_lab_times.json
    (missing_only: only the templates not in it yet)."""
    additions.no_write('registry template-times')
    import concurrent.futures as cf
    import multiprocessing as mp
    import statistics
    import tempfile
    have = dict(template_lab_times())
    jobs = []
    for lv in levels:
        jobs += train_variant_ids('l%d' % lv, n_seeds, seed='template-times')
    if missing_only:
        jobs = [j for j in jobs if variant_key(j) not in have]
    run_root = tempfile.mkdtemp(prefix='tpl_times_', dir=str(CHEMLAB_ROOT / 'build'))
    rows, bad = {}, []
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('forkserver')) as ex:
        for n, (tid, ok, t, err) in enumerate(ex.map(_time_job, [(j, run_root) for j in jobs]), 1):
            if ok:
                rows.setdefault(variant_key(tid), []).append((tid, t))
            else:
                bad.append((tid, err or 'gold failed'))
            if n % 100 == 0:
                log('[%d/%d]' % (n, len(jobs)))
    have.update({k: {'max_s': max(t for _, t in v), 'median_s': statistics.median(t for _, t in v), 'n': len(v),
                     'ids': [i for i, _ in v]} for k, v in rows.items()})
    out = dict(sorted(have.items()))
    TEMPLATE_TIMES_FILE.write_text(json.dumps(out, indent=0))
    _cache.pop('template_times', None)
    import shutil
    shutil.rmtree(run_root, ignore_errors=True)
    return out, bad


def trainable_templates(level=None):
    """[(generator name, template)] that may be trained on (of one level)."""
    _, splits = load()
    out = []
    for g in splits['generators']:
        if level and g['level'] != level:
            continue
        out += [(g['module'], n) for n, v in sorted(g['templates'].items()) if v['trainable']]
    return out


def _gen_make(name):
    for g in generator_sources():
        if g['name'] == name:
            return g['make']
    raise KeyError(name)


def draw_variant(rng, level, dev=False, tries=50, templates=None):
    """A trainable (or dev) variant id of a level's generators: a trainable template, a fresh seed, the concrete variant checked
    with trainable_task (a generator may pick an instrument of a held-out maker for some seeds).  ``templates``: only these."""
    pool = [x for x in trainable_templates(level) if templates is None or x[1] in templates]
    if not pool:
        raise ValueError('no trainable generator templates at level %d%s' % (level, '' if templates is None else ' named %s' % ', '.join(templates)))
    for _ in range(tries):
        name, tpl = rng.choice(pool)
        seed = rng.randint(*DEV_SEEDS) if dev else rng.randint(TRAIN_SEED_MIN, 10 ** 9)
        t = _gen_make(name)(tpl, seed)
        if trainable_task(t):
            return t['id']
    raise ValueError('no trainable variant after %d draws at level %d' % (tries, level))


def train_variant_ids(level_prefix, n_per_template, seed=0, dev=False):
    """Ids of seeded training (or dev) variants: n per trainable template of the level (level_prefix 'l4', 'l2' ...)."""
    lv = int(level_prefix[1:2])
    R = random.Random('variants:%s:%s:%s' % (level_prefix, seed, dev))
    out = []
    for name, tpl in trainable_templates(lv):
        mk = _gen_make(name)
        for _ in range(n_per_template):
            for _try in range(20):
                s = R.randint(*DEV_SEEDS) if dev else R.randint(TRAIN_SEED_MIN, 10 ** 9)
                t = mk(tpl, s)
                if trainable_task(t):
                    out.append(t['id'])
                    break
    return out


class Sampler:
    """Draws task ids for training: sampler(rng) -> id.  split 'train' (default) or 'dev' (L1 items of the split; L2/L3/L4 fresh
    variants of the trainable generator templates, seeds >= 1000 for train, 100-999 for dev), or any test split (its fixed ids).
    level_weights: {level: weight} (default 1 each).  templates: draw variants of these templates only, for example your own
    (own_templates())."""

    def __init__(self, split='train', levels=(1, 2, 3, 4), level_weights=None, templates=None):
        if split not in SPLIT_NAMES:
            raise ValueError(split)
        reg, splits = load()
        self.split, self.templates = split, templates
        self.pools = {}
        for lv in levels:
            if split in ('train', 'dev') and lv in (2, 3, 4):
                if any(templates is None or n in templates for _, n in trainable_templates(lv)):
                    self.pools[lv] = ('gen', None)
                continue
            if templates is not None:
                continue
            ids = sorted(splits['sets'].get(split, {}).get('L%d' % lv, []))
            if ids:
                self.pools[lv] = ('ids', ids)
        self.levels = sorted(self.pools)
        self.weights = [float((level_weights or {}).get(lv, 1.0)) for lv in self.levels]
        if not self.levels:
            raise ValueError('no tasks for split %r at levels %s' % (split, levels))

    def __call__(self, rng):
        lv = rng.choices(self.levels, weights=self.weights)[0]
        kind, pool = self.pools[lv]
        if kind == 'ids':
            return rng.choice(pool)
        return draw_variant(rng, lv, dev=self.split == 'dev', templates=self.templates)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m chemlab.rl.registry')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('build')
    p.add_argument('--resplit', action='store_true', help='draw the class / maker split again: refused unless --force (the split is frozen)')
    p.add_argument('--force', action='store_true', help='with --resplit: really draw again (reshuffles every split)')
    p = sub.add_parser('show')
    p.add_argument('--split')
    p.add_argument('--level', type=int)
    p = sub.add_parser('template-times', help='the gold lab time of each trainable template on a few training seeds (the time '
                       'penalty of fresh seeds)')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--levels', default='2,3,4')
    p.add_argument('--missing-only', action='store_true', help='only templates not measured yet')
    a = ap.parse_args(argv)
    if a.cmd != 'show' and additions.folders():
        print('registry: the files of the package are written from the library alone: unset %s first' % additions.ENV, file=sys.stderr)
        return 2
    if a.cmd == 'template-times':
        out, bad = measure_template_times(a.seeds, tuple(int(x) for x in a.levels.split(',')), a.workers, missing_only=a.missing_only)
        for tid, err in bad:
            print('not measured: %s (%s)' % (tid, err), file=sys.stderr)
        print('%d templates -> %s (%d gold runs failed)' % (len(out), TEMPLATE_TIMES_FILE, len(bad)))
        return 0
    if a.cmd == 'build':
        try:
            rows, splits = build(resplit=a.resplit, force=a.force)
        except FrozenSplitError as exc:
            print('registry: %s' % exc, file=sys.stderr)
            return 2
        print(SPLITS_MD.read_text())
        print('%d tasks -> %s; splits -> %s' % (len(rows), REGISTRY_FILE, SPLITS_FILE))
        return 0
    reg, splits = load()
    for r in reg.values():
        if (a.split and r['split'] != a.split) or (a.level and r['level'] != a.level):
            continue
        print('%-60s L%d %-20s %s' % (r['id'][:60], r['level'], r['split'], ', '.join(r['instruments_used'])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
