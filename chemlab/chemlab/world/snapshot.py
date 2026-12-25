"""World snapshot and restore : the whole state of a task lab, so that a lab restored into goes on exactly as
the one the snapshot was taken of.

    snap = world_snapshot(lab)            # lab: a started GenericLab (the task world loaded), between two commands
    lab2 = make_lab(task, run_dir2)       # a fresh lab of the same task (the same lab config, the same instruments)
    world_restore(lab2, snap)             # lab2 now is lab as it was at the snapshot (the snapshot stays reusable)

    point = backend_state(lab.backend)    # the lab state only (no request log, no work dir): the rollback point of a plugin verb
    backend_restore(lab.backend, point)   #   (world/executor.py), also usable on its own

    s = episode_snapshot(ep)              # an rl Episode: the lab + the agent's work dir, its shell (variables, functions,
    episode_restore(ep2, s)               #   options, directory) and the episode's counters - resume an episode mid-way

What is in it.  The material world (every container and its ledger, places, baths, events, bridges and their states, the gas
network, the robot with its actions and physical log), every instrument's runtime host (the runtime object and its sessions,
the host's local clock and queued clock steps, scene updates, clock errors) and host-side scene, the lab clock, the global
random states (random, numpy) and - in world_snapshot - the core's request log and counters (the checkers read the log), the
class-layer jobs and adapters, the lab's transcript and the agent's work directory files.

How.  One deep copy with one memo, so that every reference between those objects stays consistent.  The lab's structure is
not copied: the backend, the world, the robot, each instrument entry and its runtime host, the core and the lab are anchors -
the copy refers to them by name, restore maps the names to the objects of the lab restored into and puts the copied state into
those same objects (their identity stays, so nothing that holds them goes stale).  Two things deepcopy does not do are added
while it copies: locks are made new (a snapshot is taken between commands, no lock is held), and nested functions (closures
and lambdas a runtime keeps, e.g. its clock ``lambda: host.local_s`` or the scene adapter) are rebuilt with their cells and
defaults copied through the memo, so a restored runtime reads the restored host's clock, not the old one's.

``LabWorld.executor`` (a live physical executor) is not part of the state: restore keeps the target's.
"""
import copy
import random
import sys
import threading
import types
from pathlib import Path

VERSION = 1
_LOCK = threading.RLock()
WORLD_SKIP = ('executor',)                         # live wiring of the world, not its state
BACKEND_SKIP = ('config', 'run_dir', 'capture_root', 'step_s', '_lock', 'instruments', 'global_view', 'world')   # its structure
CORE_SKIP = ('backend', 'raw_backend', 'work_dir', 'log', '_mutex', 'handle', 'max_wait_s')
LAB_SKIP = ('run_dir', 'work', 'backend', 'core', 'tokens', 'server', 'sandbox', '_bindir', 'transcript')   # the lab's own wiring;
                                                   # other attributes are what a task world keeps on the lab (e.g. lab.strict45)
MAX_WORK_BYTES = 64 * 1024 * 1024


class SnapshotError(RuntimeError):
    pass


class Anchor:
    """Stands in a snapshot for an object of the lab's structure; restore maps it to that object of the lab restored into."""
    __slots__ = ('name',)

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return 'Anchor(%r)' % self.name

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (Anchor, (self.name,))


# ------------------------------------------------------------------------------------------------ the deep copy
def _copy_lock(x, memo):
    return threading.RLock() if isinstance(x, _RLOCK) else threading.Lock()


def _copy_function(f, memo):
    """A nested function (closure, lambda) is rebuilt with its cells and defaults copied through the memo; a module-level
    function stays itself."""
    if '<locals>' not in getattr(f, '__qualname__', '') or not (f.__closure__ or f.__defaults__ or f.__kwdefaults__):
        return f
    cells = tuple(types.CellType() for _ in f.__closure__) if f.__closure__ else None
    g = types.FunctionType(f.__code__, f.__globals__, f.__name__, None, cells)
    memo[id(f)] = g
    g.__qualname__, g.__module__, g.__doc__ = f.__qualname__, f.__module__, f.__doc__
    g.__defaults__ = copy.deepcopy(f.__defaults__, memo)
    g.__kwdefaults__ = copy.deepcopy(f.__kwdefaults__, memo)
    if f.__dict__:
        g.__dict__.update(copy.deepcopy(f.__dict__, memo))
    for old, new in zip(f.__closure__ or (), cells or ()):
        try:
            v = old.cell_contents
        except ValueError:                  # an empty cell (a name not bound yet)
            continue
        new.cell_contents = copy.deepcopy(v, memo)
    return g


def _atomic(x, memo):
    return x


_RLOCK = type(threading.RLock())
_LOCKS = (type(threading.Lock()), _RLOCK)
_PATCH = {type(threading.Lock()): _copy_lock, _RLOCK: _copy_lock, types.FunctionType: _copy_function, types.ModuleType: _atomic}


def _deepcopy(obj, memo):
    """copy.deepcopy with the additions above (the copy module's type table is patched only while this copies)."""
    patch, eos = dict(_PATCH), getattr(sys.modules.get('CoolProp.CoolProp'), 'AbstractState', None)
    if eos is not None:                     # the SFT-110's equation of state cannot be copied; its runtime only computes with it
        patch[eos] = _atomic                # (update, then read), so a copy shares it (as compile/base.py _copy_host does)
    with _LOCK:
        table = copy._deepcopy_dispatch
        saved = {t: table.get(t) for t in patch}
        table.update(patch)
        try:
            return copy.deepcopy(obj, memo)
        finally:
            for t, v in saved.items():
                if v is None:
                    table.pop(t, None)
                else:
                    table[t] = v


# ------------------------------------------------------------------------------------------------ anchors
def _anchors(backend, lab=None):
    a = {'backend': backend}
    w = getattr(backend, 'world', None)
    if w is not None:
        a['world'] = w
        a['robot'] = w.robot
        if getattr(w, '_catalog', None) is not None:
            a['catalog'] = w._catalog                           # the labware catalog: static, shared
        if w.__dict__.get('executor') is not None:
            a['executor'] = w.__dict__['executor']               # a live physical executor: never copied
    a['config'] = backend.config
    for iid, inst in backend.instruments.items():
        a['inst:%s' % iid] = inst
        a['host:%s' % iid] = inst.host
        a['contract:%s' % iid] = inst.contract
        a['view:%s' % iid] = inst.view
    if lab is not None:
        a['lab'] = lab
        a['core'] = lab.core
        a['agent_backend'] = lab.core.backend
        if getattr(lab, 'server', None) is not None:
            a['server'] = lab.server
    return a


def _rng_state():
    out = {'random': random.getstate()}
    np = sys.modules.get('numpy')
    if np is not None:
        out['numpy'] = np.random.get_state()
    return out


def _set_rng(st):
    if st.get('random') is not None:
        random.setstate(st['random'])
    np = sys.modules.get('numpy')
    if np is not None and st.get('numpy') is not None:
        np.random.set_state(st['numpy'])


def _roots(backend, lab=None):
    w = backend.world
    roots = {'backend': {k: v for k, v in vars(backend).items() if k not in BACKEND_SKIP},
             'world': None if w is None else {k: v for k, v in vars(w).items() if k not in WORLD_SKIP},
             'robot': None if w is None else dict(vars(w.robot)),
             'hosts': {iid: dict(vars(inst.host)) for iid, inst in backend.instruments.items()},
             'insts': {iid: {k: getattr(inst, k) for k in ('scene', 'setup_report', 'clock_hook') if hasattr(inst, k)}
                       for iid, inst in backend.instruments.items()}}
    if lab is not None:
        core = lab.core
        roots['core'] = {k: v for k, v in vars(core).items() if k not in CORE_SKIP}
        roots['log'] = list(core.log.entries)
        roots['transcript'] = list(getattr(lab, 'transcript', []) or [])
        roots['lab'] = {k: v for k, v in vars(lab).items() if k not in LAB_SKIP}
    return roots


def _take(backend, lab=None, pairs=False):
    """The snapshot.  pairs=True also keeps (original, copy) of every copied object: a restore into the same lab then puts the
    state back into the original objects (in place), so whatever holds them from outside the lab (a task's recorder, a physical
    executor) still holds the live ones."""
    anchors = _anchors(backend, lab)
    objs = {name: Anchor(name) for name in anchors}
    memo = {id(obj): objs[name] for name, obj in anchors.items()}
    with backend._lock:
        data = _deepcopy(_roots(backend, lab), memo)
        rng = _rng_state()
    snap = {'version': VERSION, 'anchors': objs, 'data': data, 'rng': rng, 'time_s': backend.time_s,
            'instruments': sorted(backend.instruments), 'world': backend.world is not None}
    if pairs:
        keep = memo.get(id(memo)) or []
        snap['pairs'] = [(x, memo[id(x)]) for x in keep if id(x) in memo and memo[id(x)] is not x]
        snap['source'] = backend
    return snap


def _check(backend, snap):
    if snap.get('version') != VERSION:
        raise SnapshotError('snapshot version %r, this code reads %r' % (snap.get('version'), VERSION))
    if sorted(backend.instruments) != snap['instruments'] or (backend.world is not None) != snap['world']:
        raise SnapshotError('the lab restored into is not of the same task (instruments %s, the snapshot has %s)' % (
            ', '.join(sorted(backend.instruments)), ', '.join(snap['instruments'])))


def _set_dict(obj, d, keep=()):
    kept = {k: obj.__dict__[k] for k in keep if k in obj.__dict__}
    obj.__dict__.clear()
    obj.__dict__.update(d)
    obj.__dict__.update(kept)


def _apply(backend, data, targets, lab=None):
    """Put copied root data (references already mapped to the target's objects) into the target lab's objects."""
    for k, v in data['backend'].items():
        setattr(backend, k, v)
    w = backend.world
    if data['world'] is not None:
        _set_dict(w, data['world'], WORLD_SKIP)
        _set_dict(targets['robot'], data['robot'])
        w.robot = targets['robot']
    for iid, hd in data['hosts'].items():
        _set_dict(backend.instruments[iid].host, hd)
    for iid, d in data['insts'].items():
        for k, v in d.items():
            setattr(backend.instruments[iid], k, v)
    if lab is not None and 'lab' in data:
        for k, v in data['lab'].items():
            setattr(lab, k, v)


def _put(backend, snap, lab=None):
    """Restore: in place when the snapshot keeps its pairs and is restored into the lab it was taken of, else through the
    anchors into the target's objects."""
    _check(backend, snap)
    if snap.get('pairs') is not None and snap.get('source') is backend:
        return _put_in_place(backend, snap, lab)
    targets = _anchors(backend, lab)
    if 'catalog' in snap['anchors'] and 'catalog' not in targets and backend.world is not None:
        targets['catalog'] = backend.world.catalog()
    missing = [n for n in snap['anchors'] if n not in targets and n not in ('lab', 'core', 'agent_backend', 'server', 'catalog',
                                                                          'executor')]
    if missing:
        raise SnapshotError('the lab restored into has no %s' % ', '.join(missing))
    memo = {id(a): targets.get(name, a) for name, a in snap['anchors'].items()}
    if 'executor' in snap['anchors']:
        memo[id(snap['anchors']['executor'])] = targets.get('executor')
    with backend._lock:
        data = _deepcopy(snap['data'], memo)
        _apply(backend, data, targets, lab)
        _set_rng(snap['rng'])
    return data


def _fill(o, c, back):
    """Put the state of copy c into original o (same type); False when o's type cannot be filled in place."""
    if isinstance(o, _LOCKS):
        return True                                     # the live lock stays (none is held between commands)
    done = False
    if isinstance(o, dict):
        items = [(back(k), back(v)) for k, v in c.items()]
        o.clear()
        o.update(items)
        done = True
    elif isinstance(o, list):
        o[:] = [back(x) for x in c]
        done = True
    elif isinstance(o, (set,)):
        items = [back(x) for x in c]
        o.clear()
        o.update(items)
        done = True
    elif isinstance(o, bytearray):
        o[:] = c
        done = True
    elif isinstance(o, random.Random):
        o.setstate(c.getstate())
        done = True
    elif isinstance(o, types.FunctionType):
        for a, b in zip(o.__closure__ or (), c.__closure__ or ()):
            try:
                a.cell_contents = back(b.cell_contents)
            except ValueError:
                pass
        o.__defaults__ = back(c.__defaults__)
        o.__kwdefaults__ = back(c.__kwdefaults__)
        return True
    else:
        import collections
        if isinstance(o, collections.deque):
            items = [back(x) for x in c]
            o.clear()
            o.extend(items)
            done = True
        np = sys.modules.get('numpy')
        if np is not None and isinstance(o, np.ndarray):
            if o.shape == c.shape and o.dtype == c.dtype and o.flags.writeable:
                o[...] = c
                return True
            return False
    if hasattr(o, '__dict__') and not isinstance(o, type):
        try:
            d = {k: back(v) for k, v in vars(c).items()}
            o.__dict__.clear()
            o.__dict__.update(d)
            done = True
        except (TypeError, AttributeError):
            pass
    for k in getattr(type(o), '__slots__', ()) or ():
        if isinstance(k, str) and k not in ('__dict__', '__weakref__') and hasattr(c, k):
            try:
                setattr(o, k, back(getattr(c, k)))
                done = True
            except (AttributeError, TypeError):
                pass
    return done


def _immutable(x):
    return isinstance(x, (tuple, frozenset, str, bytes, int, float, complex, bool, type(None)))


def _put_in_place(backend, snap, lab=None):
    pairs = snap['pairs']
    rev = {id(c): o for o, c in pairs}
    targets = _anchors(backend, lab)
    for name, a in snap['anchors'].items():
        rev[id(a)] = targets.get(name, a)

    def back(v):
        return rev.get(id(v), v)
    with backend._lock:
        todo = [(o, c) for o, c in pairs if not _immutable(o) and not isinstance(o, _LOCKS)]
        fill = [(o, c) for o, c in todo if _fill_probe(o, c)]
        ids = {id(o) for o, _ in fill}
        for o, c in todo:                                # what cannot be filled in place gets a fresh copy (mapped back)
            if id(o) not in ids:
                rev[id(c)] = _deepcopy(c, dict(rev))
        for o, c in fill:
            _fill(o, c, back)
        data = back(snap['data'])
        _apply(backend, data, targets, lab)
        _set_rng(snap['rng'])
    return data


def _fill_probe(o, c):
    """Can o be filled in place from c by _fill (a container, a plain object, a function, a random generator, an ndarray of the
    same shape)?"""
    if type(o) is not type(c):
        return False
    if isinstance(o, (dict, list, set, bytearray, random.Random, types.FunctionType)):
        return True
    np = sys.modules.get('numpy')
    if np is not None and isinstance(o, np.ndarray):
        return o.shape == c.shape and o.dtype == c.dtype and bool(o.flags.writeable)
    import collections
    if isinstance(o, collections.deque):
        return True
    return (hasattr(o, '__dict__') and not isinstance(o, type)) or bool(getattr(type(o), '__slots__', None))


def backend_state(backend):
    """The lab's state (world, instrument runtimes, clock, random states): a rollback point for backend_restore (restored in
    place into the same lab; into a fresh lab of the same task through the anchors)."""
    return _take(backend, pairs=True)


def backend_restore(backend, snap):
    """Put a backend_state (or a world_snapshot) into ``backend``: the same backend, or the backend of a fresh lab of the same
    task.  The snapshot is not used up."""
    _put(backend, snap)


# ------------------------------------------------------------------------------------------------ the whole lab
def _work_files(work):
    out, total = {}, 0
    work = Path(work)
    if not work.is_dir():
        return out
    for p in sorted(work.rglob('*')):
        if p.is_file() and not p.is_symlink():
            b = p.read_bytes()
            total += len(b)
            if total > MAX_WORK_BYTES:
                raise SnapshotError('the work directory holds more than %d MB' % (MAX_WORK_BYTES >> 20))
            out[str(p.relative_to(work))] = b
    return out


def world_snapshot(lab, work=True):
    """The whole state of a started task lab (GenericLab) between two commands: backend_state + the core's request log and
    counters, the class-layer jobs and adapters, what the task world keeps on the lab (e.g. lab.strict45, the recorder the
    checkers read), the lab's transcript and (work=True) the agent's work directory files.  It holds no reference to the lab:
    restore it into any fresh lab of the same task (in this process: runtimes keep closures, so it is not picklable)."""
    snap = _take(lab.backend, lab)
    snap['work'] = _work_files(lab.work) if work else None
    snap['work_dir'] = str(lab.work)
    return snap


def world_restore(lab, snap, work=True):
    """Restore a world_snapshot into ``lab`` (a fresh lab of the same task, or the same lab): it goes on exactly as the lab the
    snapshot was taken of.  The request log file (core_log.jsonl) is rewritten with the restored entries."""
    import json
    data = _put(lab.backend, snap, lab)
    core = lab.core
    if 'core' in data:
        for k, v in data['core'].items():
            setattr(core, k, v)
        core.log.entries[:] = data['log']
        if core.log.path:
            with core.log._lock, open(core.log.path, 'w', encoding='utf-8') as f:
                for e in core.log.entries:
                    f.write(json.dumps(e, ensure_ascii=False) + '\n')
        lab.transcript[:] = data['transcript']
    if work and snap.get('work') is not None:
        root = Path(lab.work)
        for p in sorted(root.rglob('*'), reverse=True):
            if p.is_file() or p.is_symlink():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
        for rel, b in snap['work'].items():
            q = root / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(b)
    return lab


def describe(snap):
    """A short summary of a snapshot (lab time, containers, events, instruments, request-log entries)."""
    d = snap['data']
    w = d.get('world') or {}
    return {'time_s': snap['time_s'], 'instruments': snap['instruments'], 'containers': len(w.get('containers') or {}),
            'events': len(w.get('events') or []), 'log_entries': len(d.get('log') or []),
            'work_files': len(snap.get('work') or {}), 'lab_extras': sorted((d.get('lab') or {}))}


# ------------------------------------------------------------------------------------------------ an rl Episode (shell form)
SHELL_SKIP = {'BASH', 'BASHOPTS', 'BASHPID', 'BASH_ALIASES', 'BASH_ARGC', 'BASH_ARGV', 'BASH_ARGV0', 'BASH_CMDS', 'BASH_COMMAND',
              'BASH_EXECUTION_STRING', 'BASH_LINENO', 'BASH_LOADABLES_PATH', 'BASH_REMATCH', 'BASH_SOURCE', 'BASH_SUBSHELL',
              'BASH_VERSINFO', 'BASH_VERSION', 'COLUMNS', 'COMP_WORDBREAKS', 'DIRSTACK', 'EPOCHREALTIME', 'EPOCHSECONDS', 'EUID',
              'FUNCNAME', 'GROUPS', 'HISTCMD', 'HOSTNAME', 'HOSTTYPE', 'IFS', 'LINENO', 'LINES', 'MACHTYPE', 'OLDPWD', 'OPTERR',
              'OPTIND', 'OSTYPE', 'PIPESTATUS', 'PPID', 'PS4', 'PWD', 'RANDOM', 'SECONDS', 'SHELL', 'SHELLOPTS', 'SHLVL', 'SRANDOM',
              'UID', '_', 'PS1', 'PS2', 'HISTFILE', 'HISTFILESIZE', 'HISTSIZE', 'MAILCHECK'}
# the dump: \x01NAME\x02 then `declare -p NAME` for every variable; \x01()NAME\x02 then `declare -f NAME` for every function; the
# options; the directory and the last exit code.  Typed into the episode's own shell, it changes nothing there.
SHELL_DUMP = (r'''__chemlab_s=$?; for __chemlab_n in $(builtin compgen -v); do case $__chemlab_n in __chemlab_*) continue;; esac; '''
              r'''builtin printf '\001%s\002' "$__chemlab_n"; builtin declare -p "$__chemlab_n" 2>/dev/null; done; '''
              r'''for __chemlab_n in $(builtin compgen -A function); do case $__chemlab_n in __chemlab_*) continue;; esac; '''
              r'''builtin printf '\001()%s\002' "$__chemlab_n"; builtin declare -f "$__chemlab_n"; done; '''
              r'''builtin printf '\001(set)\002'; builtin set +o; builtin printf '\001(shopt)\002'; builtin shopt -p; '''
              r'''builtin printf '\001(pwd)\002%s' "$PWD"; builtin printf '\001(rc)\002%s' "$__chemlab_s"; '''
              r'''builtin unset __chemlab_n; (builtin exit $__chemlab_s)''')


def shell_state(shell, env_names=()):
    """The agent shell's state (rl/shell.PersistentShell): {'vars': {name: declare text}, 'funcs': {name: text}, 'set': text,
    'shopt': text, 'pwd': str, 'rc': int}.  Variables the shell had from its environment (env_names) and bash's own are left
    out.  None when no shell was started yet."""
    if shell is None or not shell.alive():
        return None
    rec = shell.record
    shell.record = False
    try:
        r = shell.run(SHELL_DUMP, timeout=60)
    finally:
        shell.record = rec
    skip = SHELL_SKIP | set(env_names)
    out = {'vars': {}, 'funcs': {}, 'set': '', 'shopt': '', 'pwd': None, 'rc': 0}
    for part in r.out.split('\x01')[1:]:
        name, _, body = part.partition('\x02')
        if name == '(set)':
            out['set'] = body
        elif name == '(shopt)':
            out['shopt'] = body
        elif name == '(pwd)':
            out['pwd'] = body
        elif name == '(rc)':
            out['rc'] = int(body.strip() or 0)
        elif name.startswith('()'):
            out['funcs'][name[2:]] = body
        elif name not in skip:
            out['vars'][name] = body
    return out


def restore_shell(shell, state, work_from=None, work_to=None):
    """Type a shell_state into a (fresh) shell: variables, functions, options, the directory, and the last exit code ($? of the
    next command).  Paths under work_from (the old work dir) are moved to work_to."""
    if state is None:
        return None

    def mv(t):
        return t.replace(str(work_from), str(work_to)) if work_from and work_to and str(work_from) != str(work_to) else t
    lines = [mv(v).rstrip('\n') for v in state['vars'].values()]
    lines += [mv(f).rstrip('\n') for f in state['funcs'].values()]
    lines += [ln for ln in state['set'].splitlines() if ln.strip() and 'monitor' not in ln and 'history' not in ln]
    lines += [ln for ln in state['shopt'].splitlines() if ln.strip() and not ln.rstrip().endswith((' login_shell', ' restricted_shell'))]
    if state.get('pwd'):
        lines.append("builtin cd -- %s 2>/dev/null || true" % _q(mv(state['pwd'])))
    lines.append('(builtin exit %d)' % int(state.get('rc') or 0))
    rec = shell.record
    shell.record = False
    try:
        return shell.run('\n'.join(lines), timeout=60)
    finally:
        shell.record = rec


def _q(s):
    return "'" + str(s).replace("'", "'\\''") + "'"


EPISODE_STATE = ('turns', 't0_lab', 'n_log0', 'invalid_actions', 'budget_refusals', 'poll_refusals', '_poll', 'n_events0',
                 'progress_start', 'score_start', 'prefix_turns', 'submitted', 'intro')


def episode_snapshot(ep):
    """An rl Episode mid-way: world_snapshot of its lab, its counters and its shell's state."""
    env_names = list(ep.lab.env().keys()) if ep.lab is not None else []
    shell = shell_state(ep.shell, env_names) if ep.shell is not None else None
    return {'lab': world_snapshot(ep.lab), 'episode': copy.deepcopy({k: getattr(ep, k) for k in EPISODE_STATE if hasattr(ep, k)}),
            'shell': shell, 'task': ep.task['id']}


def episode_restore(ep, snap):
    """Restore an episode_snapshot into a started Episode of the same task (ep.start() done): the lab, the counters, the shell."""
    if ep.task['id'] != snap['task']:
        raise SnapshotError('the episode is of task %s, the snapshot of %s' % (ep.task['id'], snap['task']))
    world_restore(ep.lab, snap['lab'])
    for k, v in copy.deepcopy(snap['episode']).items():
        setattr(ep, k, v)
    if snap['shell'] is not None:
        if ep.shell is None:
            from ..rl.shell import PersistentShell
            ep.shell = PersistentShell(ep.lab)
        restore_shell(ep.shell, snap['shell'], snap['lab'].get('work_dir'), str(ep.lab.work))
    return ep
