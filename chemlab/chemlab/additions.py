"""Your own tasks, substances, reactions and instruments, kept in a folder of yours: nothing in the package is changed.

    export CHEMLAB_ADDITIONS=/path/to/my_lab              # several folders: separated by ":"
    python -m chemlab.labtasks list --level 4             # your tasks stand among the others; show, run and session know them too
    python -m chemlab.additions                           # what was found, or what is wrong

Every command of the package reads the variable: labtasks, gserve, rl.play, the registry and the training server.  Not set: everything
is as before.  A folder may hold any of these:

    tasks/l<level>_<name>.py          tasks, written like the files in chemlab/labtasks/ (imported as chemlab.labtasks.l<level>_<name>)
    data/substances.json              {"substances": {id: record}}, records as in assets/reactions/substances.json
    data/material_properties.json     {"substances": {id: record}}, records as in assets/reactions/material_properties.json
    data/reactions.json               {"reactions": {id: template}}, templates as in assets/reactions/reaction_templates.json
    <instrument>/asset.contract.json  one folder for each instrument: its contract, its programs, and
    <instrument>/instrument.json      how the lab builds it:
        {"name": "Dip thermometer", "brand": "...", "model": "...", "domain": "...",
         "recipe":  {"module": "<instrument>.runtime", "cls": "DipThermometerRuntime", "advance": "step_dt", ...},
         "adapter": "<instrument>.commands:DipThermometerCommands",       (optional: verbs of its own for chemlab run)
         "bridge":  "<instrument>.bridge:DipThermometerBridge",           (optional: its places in the material world)
         "station": "bench"}                                              (optional: where it stands; else a room of its own)

The instrument's id is the folder's name.  The folder itself is on Python's path, so "<instrument>.runtime" is <instrument>/runtime.py.
A name that the library already has is an error: an addition never changes silently what the library says.  In the training registry your
tasks get their split by the same rules as the others (a template's variants from seed 1000 on train); this happens in memory, the shipped
registry files stay as they are.
"""
import difflib
import importlib.util
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

ENV = 'CHEMLAB_ADDITIONS'
TASK_FILE = re.compile(r'^l\d_\w+$')
INSTRUMENT_ID = re.compile(r'^[a-z][a-z0-9_]*$')
DATA_FILES = {'substances': ('substances.json', 'substances'), 'properties': ('material_properties.json', 'substances'),
              'reactions': ('reactions.json', 'reactions')}


class AdditionsError(ValueError):
    pass


def folders():
    """The folders of CHEMLAB_ADDITIONS as absolute paths ([] = none).  The variable itself is made absolute too: programs started from
    here may work in another folder."""
    raw = [p for p in (os.environ.get(ENV) or '').split(os.pathsep) if p.strip()]
    out = list(dict.fromkeys(os.path.abspath(os.path.expanduser(p.strip())) for p in raw))
    if out and raw != out:
        os.environ[ENV] = os.pathsep.join(out)
    return [Path(p) for p in out]


def task_folders():
    """The tasks/ folders, for the search path of the package chemlab.labtasks."""
    return [str(f / 'tasks') for f in folders() if (f / 'tasks').is_dir()]


def _json(path, field=None):
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise AdditionsError('%s cannot be read: %s' % (path, exc)) from None
    d = d.get(field) if field and isinstance(d, dict) else d
    if not isinstance(d, dict):
        raise AdditionsError('%s: %s expected' % (path, 'an object with the field "%s"' % field if field else 'one JSON object'))
    return d


def _instrument(d):
    iid = d.name
    if not INSTRUMENT_ID.match(iid):
        raise AdditionsError('%s: the folder name is the instrument\'s id: small letters, digits and _ only' % d)
    if not (d / 'instrument.json').is_file():
        raise AdditionsError('%s is missing: it says how the lab builds %s (see chemlab/additions.py)' % (d / 'instrument.json', iid))
    e = _json(d / 'instrument.json')
    if not isinstance(e.get('recipe'), dict) or not e['recipe'].get('module') or not e['recipe'].get('cls'):
        raise AdditionsError('%s: "recipe" needs "module" and "cls"' % (d / 'instrument.json'))
    atid = _json(d / 'asset.contract.json').get('asset_type_id')
    if not atid:
        raise AdditionsError('%s names no asset_type_id' % (d / 'asset.contract.json'))
    entry = {k: v for k, v in e.items() if k not in ('bridge', 'station')}
    entry.update(id=iid, asset_type_id=atid)
    spec = importlib.util.find_spec(iid)
    where = [os.path.abspath(p) for p in (spec.submodule_search_locations or [])] if spec else []
    if str(d) not in where:
        raise AdditionsError('%s: Python already knows a module "%s" elsewhere: give the folder another name' % (d, iid))
    return {'entry': entry, 'contract': d / 'asset.contract.json', 'bridge': e.get('bridge'), 'station': e.get('station')}


@lru_cache(maxsize=4)
def _read(key):                                                             # key: the variable's text, so a change is seen
    got = {'substances': {}, 'properties': {}, 'reactions': {}, 'instruments': {}, 'tasks': {}}

    def put(kind, name, value, where):
        if name in got[kind] and got[kind][name][0] != value:
            raise AdditionsError('%s %s stands in two of your folders: %s and %s' % (kind, name, got[kind][name][1], where))
        got[kind][name] = (value, where)
    library = Path(__file__).resolve().parent / 'labtasks'
    for f in folders():
        if not f.is_dir():
            raise AdditionsError('%s names %s, which is not a folder' % (ENV, f))
        if str(f) not in sys.path:
            sys.path.append(str(f))
        n = 0
        for kind, (name, field) in DATA_FILES.items():
            p = f / 'data' / name
            if p.is_file():
                n += 1
                for k, v in _json(p, field).items():
                    put(kind, k, v, str(p))
        files = sorted((f / 'tasks').glob('*.py')) if (f / 'tasks').is_dir() else []
        mine = [p for p in files if TASK_FILE.match(p.stem)]
        if files and not mine:
            raise AdditionsError('%s holds no file named l<level>_<name>.py, for example l4_two_bottles.py' % (f / 'tasks'))
        for p in mine:
            if (library / p.name).is_file():
                raise AdditionsError('%s: the library has tasks in a file of this name: give yours another one' % p)
            put('tasks', p.stem, str(p), str(p))
        dirs = sorted(d.parent for d in f.glob('*/asset.contract.json'))
        for d in dirs:
            put('instruments', d.name, _instrument(d), str(d))
        if not (n or mine or dirs):
            raise AdditionsError('%s holds nothing for the lab: no tasks/l<level>_<name>.py, no data/*.json, no <instrument>/asset.contract.json' % f)
    return got


def _own(kind):
    if not (os.environ.get(ENV) or '').strip():
        return {}
    folders()                                                               # (the variable made absolute first)
    return _read(os.environ[ENV])[kind]


def merged(base, kind, what, change=None):
    """The library's table with your records in it; ``base`` itself when there are none."""
    own = _own(kind)
    if not own:
        return base
    out = dict(base)
    for k, (v, where) in own.items():
        v = change(k, v) if change else v
        if k in base and base[k] != v:
            raise AdditionsError('%s: the library already has the %s %s, with other values: give yours another name' % (where, what, k))
        out[k] = v
    return out


def instruments():
    """{instrument id: {'entry' (for a lab configuration), 'contract' (path), 'bridge', 'station'}} of your instruments."""
    return {k: v for k, (v, _) in _own('instruments').items()}


def contracts(index):
    """The library's {asset_type_id: contract path} with your contracts."""
    own = {x['entry']['asset_type_id']: x['contract'] for x in instruments().values()}
    for atid in own:
        if atid in index:
            raise AdditionsError('%s: the library already has an instrument %s: give yours another asset_type_id' % (own[atid], atid))
    return dict(index, **own) if own else index


def add_instruments(cfg):
    """Your instruments at the end of a lab configuration (in place)."""
    have = {e.get('id') or e['asset_type_id'].split('.', 1)[1] for e in cfg['instruments']}
    for iid, x in instruments().items():
        if iid in have:
            raise AdditionsError('%s: the library already has an instrument %s: give the folder another name' % (x['contract'].parent, iid))
        cfg['instruments'].append(json.loads(json.dumps(x['entry'])))


def task_modules():
    """{module name: file} of your task files."""
    return {k: v for k, (v, _) in _own('tasks').items()}


def _check_names(known):
    """Every substance that your reactions and properties name is in the lab's table: a slip of the pen would only show in the middle of a
    task, or never."""
    for rid, (t, where) in _own('reactions').items():
        if not isinstance(t, dict) or not isinstance(t.get('reactants'), dict) or not isinstance(t.get('products'), dict):
            raise AdditionsError('%s: the reaction %s needs "reactants" and "products", each {substance: number}' % (where, rid))
        cond, rate = t.get('conditions') or {}, t.get('rate') or {}
        for sid in [*t['reactants'], *t['products'], cond.get('catalyst'), cond.get('electrolyte'), rate.get('absorber')]:
            if sid and sid not in known:
                raise AdditionsError('%s: the reaction %s names the substance %s, which the lab does not know%s' % (where, rid, sid, _near(sid, known)))
    for sid, (_, where) in _own('properties').items():
        if sid not in known:
            raise AdditionsError('%s: properties of %s, a substance that the lab does not know%s' % (where, sid, _near(sid, known)))


def _near(name, known):
    near = difflib.get_close_matches(name, known, 1, 0.75)
    return ' (did you mean %s?)' % near[0] if near else ''


def problem():
    """None, or one plain sentence what is wrong with the additions (checked before a command starts)."""
    if not folders():
        return None
    from . import hosts
    if hosts.data_problem():
        return None                                                         # said by the command itself: nothing can be compared
    try:
        _read(os.environ[ENV])
        from .labbackend import load_config
        from .world import layout
        from .world import substances as S
        for table in (S.table, S.supplement, S.templates, hosts.contract_index, load_config):
            table()
        _check_names(S.table())
        for iid, x in instruments().items():
            if x['station'] and x['station'] not in layout.STATIONS:
                raise AdditionsError('%s: no station "%s"; there are: %s' % (x['contract'].with_name('instrument.json'), x['station'],
                                                                          ', '.join(layout.STATIONS)))
    except AdditionsError as exc:
        return '%s (set in %s)' % (exc, ENV)
    return None


def no_write(what):
    """The shipped files are written from the library alone: raises while additions are on."""
    if folders():
        raise AdditionsError('%s would write your additions into a file of the package: unset %s first' % (what, ENV))


def main():
    if not folders():
        print('%s is not set: no additions.  How a folder looks: chemlab/additions.py' % ENV)
        return 0
    why = problem()
    if why:
        print('error: %s' % why, file=sys.stderr)
        return 2
    for f in folders():
        print(f)
    for kind, head in (('tasks', 'task files'), ('substances', 'substances'), ('properties', 'properties of'), ('reactions', 'reactions'),
                       ('instruments', 'instruments')):
        if _own(kind):
            print('  %-14s %s' % (head, ', '.join(sorted(_own(kind)))))
    from . import hosts
    bad = 0
    for name, path in sorted(task_modules().items()) if not hosts.data_problem() else ():       # a file that does not load brings no task
        try:
            importlib.import_module('chemlab.labtasks.' + name)
        except Exception as exc:                                            # noqa: BLE001 - whatever is wrong in your file
            print('error: %s does not load: %s: %s' % (path, type(exc).__name__, exc), file=sys.stderr)
            bad = 2
    return bad


if __name__ == '__main__':
    from chemlab.additions import main as _main                             # (one module, not two: its errors are the ones the tables raise)
    sys.exit(_main())
