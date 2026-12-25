"""L6 storage doors in the lab-mode golds (11-25 doors round; doors start shut).

With a lab inventory switched on and a station table that marks storage doors (world/lab_stations.py, world/part_moves_world.py),
every cabinet, fridge and freezer door of the room starts shut and a shut door refuses what reaches behind it (DOOR_SHUT).  The L4 /
L5 template golds and the lab versions were written for open shelves, so in lab mode a gold opens the door it needs and closes it
again, as a lab does:

* reaching behind a shut door with the hand free (pick, uncap, pipette, a drawer, a cylinder valve): ``open-door UNIT`` right before;
* putting something into, or pouring into, a unit with a shut door while the gripper holds the item: the door is opened before the
  item is picked up (``goto ZONE; open-door UNIT; goto back`` in front of that pick - one gripper, a door takes the free hand), as
  part_moves_world.freeze_gold does for the freezer drawer;
* the door is shut again at the first moment the hand is free after the last reach (a walk back to the unit when the robot is
  elsewhere), unless the next robot step works at the same unit again; a door with a freezer drawer out stays open until the drawer
  is pushed in.

This is a rewrite of the gold text only (the reference solution), done once per run from the task world's start state (where each
container stands - what ``chemlab robot look`` tells anyone) by compile/tasks/common.run_task.  Nothing is added to what an agent
sends.  Lines the rewrite cannot follow (inside a shell function or loop, a container named by a shell variable) are left as they
are and listed in ``notes``; a gold that then meets a shut door fails with DOOR_SHUT, visibly.  Off (no lab inventory, or no
doors in its table): never called, the gold is the text as written.

    python -m chemlab.labtasks.doors TASK_ID        # the lab-mode gold of a task (CHEMLAB_INVENTORY set), with notes
"""
import re
import shlex

_CMD = re.compile(r'^(?P<ind>\s*)(?P<fn>rq|r|chemlab)\s+robot\s+(?P<rest>.*)$')
_UNSAFE = re.compile(r'[|&`<>]|\$\(')
NO_REACH = ('goto', 'status', 'stations', 'look', 'parts', 'lines', 'open-door', 'close-door', 'person-load', 'person-unload')


class _Sim:
    def __init__(self, world):
        from ..world import layout as L
        self.world, self.L = world, L
        self.T = world.lab_stations
        self.where = {cid: dict(c.location) for cid, c in world.containers.items()}
        self.cyl = self._cylinders()
        self.held = None
        self.pick_at = None             # index in out of the line that picked up `held`, and the zone there
        self.pick_zone = None
        self.zone = world.robot.station
        self.open = []                  # units whose doors the gold has opened (in order)
        self.pending = []               # units to shut at the next free-hand moment
        self.drawers = {}               # unit -> drawers out
        self.notes = []
        self.inserted = 0

    def _cylinders(self):
        net = self.world.__dict__.get('gas')
        if net is not None and getattr(net, 'cylinders', None):
            return {k: dict(c.location or {}) for k, c in net.cylinders.items()}
        try:
            from .. import inventory as INV
            inv = INV.resolve(self.world.backend.config) or {}
        except Exception:                                                 # noqa: BLE001 - no inventory: no cylinders
            inv = {}
        return {r['id']: dict(r.get('location') or {}) for r in inv.get('containers') or [] if r.get('storage_class') == 'compressed_gas'}

    # -------------------------------------------------------------------------------- where things are
    def unit_of(self, loc, depth=0):
        if not loc:
            return None
        if loc.get('on'):
            return self.unit_of(self.where.get(loc['on']), depth + 1) if depth < 20 else None
        return self.T.door_of_place.get(loc.get('place'))

    def zone_of_unit(self, u):
        places = [p for p in self.T.stations[u].get('places') or [] if p in self.world.places]
        return self.world.station_of({'place': places[0]}) if places else 'storage'

    def zone_of_goto(self, target):
        if target in self.L.STATIONS:
            return target
        from ..world import lab_stations as LS
        z, _ = LS.resolve_goto(self.world, target)
        return z

    def loc_of_target(self, text):
        head, _, rest = str(text).partition(':')
        if head in self.world.places:
            return {'place': head, 'position': rest or None}
        if head in self.where:
            return {'on': head, 'position': rest or None}
        return {'instrument': head, 'slot': rest or None}

    def units(self, verb, pos, opts):
        """The door units a robot command reaches into (as the world stands in the simulation)."""
        if verb in NO_REACH:
            return []
        out = []
        if verb == 'place':
            tgt = opts.get('at') or (pos[0] if pos else None)
            u = self.unit_of(self.loc_of_target(tgt)) if tgt else None
            return [u] if u else []
        if verb in ('open-drawer', 'close-drawer') and pos:
            u = self.T.door_of_place.get(str(pos[0]).partition(':')[0])
            return [u] if u else []
        if verb in ('valve', 'regulator') and pos:
            u = self.unit_of(self.cyl.get(pos[0]))
            return [u] if u else []
        for t in list(pos) + [v for v in opts.values() if isinstance(v, str)]:
            head = str(t).partition(':')[0]
            if head in self.where and head != self.held:
                u = self.unit_of(self.where[head])
            elif head in self.world.places:
                u = self.T.door_of_place.get(head)
            else:
                u = None
            if u and u not in out:
                out.append(u)
        return out

    def apply(self, verb, pos, opts):
        if verb == 'goto' and pos:
            z = self.zone_of_goto(pos[0])
            if z:
                self.zone = z
        elif verb == 'pick' and pos:
            self.held = pos[0]
            self.where[pos[0]] = {'robot': 'gripper'}
        elif verb == 'place' and self.held:
            tgt = opts.get('at') or (pos[0] if pos else None)
            if tgt:
                self.where[self.held] = self.loc_of_target(tgt)
            self.held = None
        elif verb == 'open-drawer' and pos:
            u = self.T.door_of_place.get(str(pos[0]).partition(':')[0])
            if u:
                self.drawers.setdefault(u, set()).add(pos[0])
        elif verb == 'close-drawer' and pos:
            u = self.T.door_of_place.get(str(pos[0]).partition(':')[0])
            if u:
                self.drawers.setdefault(u, set()).discard(pos[0])


def _parse(rest):
    """(verb, positional args, options) of a robot command's argument text, or None when it uses the shell (variables, pipes)."""
    if '$' in rest or _UNSAFE.search(rest):
        return None
    try:
        a = shlex.split(rest, comments=True)
    except ValueError:
        return None
    if not a:
        return None
    verb, pos, opts, i = a[0], [], {}, 1
    while i < len(a):
        t = a[i]
        if t.startswith('--'):
            k = t[2:]
            if k == 'all':
                opts['all'] = True
            elif '=' in k:
                opts[k.split('=', 1)[0]] = k.split('=', 1)[1]
            else:
                i += 1
                opts[k] = a[i] if i < len(a) else ''
        else:
            pos.append(t)
        i += 1
    return verb, pos, opts


def _segments(line):
    """A line of simple robot commands separated by ';' -> [(indent, fn, rest)], else None."""
    parts = [p for p in line.split(';')]
    out = []
    ind = re.match(r'^\s*', line).group(0)
    for p in parts:
        if not p.strip():
            continue
        m = _CMD.match(p)
        if not m:
            return None
        out.append((ind, m.group('fn'), m.group('rest').strip()))
    return out or None


_ASSIGN = re.compile(r'^(?:\w+=[^\s;$`()]*\s*;?\s*)+$')
_FOR1 = re.compile(r'^(?P<ind>\s*)for (?P<var>\w+) in (?P<items>[^;]+);\s*do (?P<body>.*?);?\s*done\s*$')


def _tube_rack(m):
    """$(_tube_rack "ID" PAD): the tube_rack helper's answer (labtasks/tube_rack.py), evaluated as the helper does."""
    from . import tube_rack as TR
    pad, _, pos = m.group(2).partition(':')
    r = TR.rack_of(pad, pos) if m.group(1) in TR.TUBE_IDS else None
    return '%s:%s' % r if r else m.group(2)


def _subst(text, vars_):
    for k in sorted(vars_, key=len, reverse=True):
        text = text.replace('${%s}' % k, vars_[k])
        text = re.sub(r'\$%s\b' % re.escape(k), lambda m, v=vars_[k]: v, text)
    return re.sub(r'\$\(_tube_rack "([^"$]+)" ([\w:]+)\)', _tube_rack, text)


def _expand(line, vars_):
    """The robot commands of one line, shell variables of the gold substituted: a line of simple robot commands, or a one-line for
    loop over a literal list whose body is robot commands (unrolled).  None for anything else."""
    m = _FOR1.match(line)
    if m:
        try:
            items = shlex.split(_subst(m.group('items'), vars_))
        except ValueError:
            return None
        body = _segments(m.group('ind') + m.group('body'))
        if body is None or any('$' in x for x in items):
            return None
        return [(ind, fn, _subst(rest, dict(vars_, **{m.group('var'): it}))) for it in items for ind, fn, rest in body]
    seg = _segments(line)
    return [(ind, fn, _subst(rest, vars_)) for ind, fn, rest in seg] if seg else None


_FDEF = re.compile(r'^(?P<name>[A-Za-z_]\w*)\(\)\s*\{(?P<rest>.*)$')


def _code(line):
    s = line.strip()
    return '' if s.startswith('#') else re.sub(r'\s+#.*$', '', s)


def _masked(lines):
    """Each line's shell code with comments and quoted text (also quotes spanning lines: jq programs) blanked out."""
    out, q = [], None
    for line in lines:
        buf, i = [], 0
        while i < len(line):
            ch = line[i]
            if q:
                if ch == q and (q == "'" or line[i - 1] != '\\'):
                    q = None
                i += 1
                continue
            if ch in ('"', "'"):
                q = ch
            elif ch == '#' and (i == 0 or line[i - 1].isspace()):
                break
            elif ch == '\\':
                i += 1
            else:
                buf.append(ch)
            i += 1
        out.append(''.join(buf).strip())
    return out


def _delta(code):
    """Shell blocks a line opens minus those it closes ({ do then / } done fi; elif closes a branch and opens one), quotes dropped."""
    c = re.sub(r"'[^']*'|\"[^\"]*\"", '', code)
    d = 0
    for t in re.findall(r'\$\{|[A-Za-z_]+|\{|\}', c):
        if t == '${':
            d += 1                                             # ${NAME}: balanced by its own }
        elif t in ('do', 'then', '{'):
            d += 1
        elif t in ('done', 'fi', '}', 'elif'):
            d -= 1
    return d


def _block_end(lines, i, mask=None):
    """Index of the line that closes the block opened on line i (`name() {`, `... do`, `... then`)."""
    mask = mask if mask is not None else _masked(lines)
    depth = _delta(mask[i])
    for j in range(i + 1, len(lines)):
        depth += _delta(mask[j])
        if depth <= 0:
            return j
    return None


def _functions(lines):
    """{name: body lines} of the gold's top-level shell functions (`name() {` ... `}`, or one line `name() { a; b; }`)."""
    out, k = {}, 0
    mask = _masked(lines)
    while k < len(lines):
        m = _FDEF.match(lines[k].strip())
        if not m:
            k += 1
            continue
        rest = _code(m.group('rest'))
        if _delta(mask[k]) <= 0:
            out[m.group('name')] = [x for x in rest.rstrip('}').split(';') if x.strip()] if rest.endswith('}') else []
            k += 1
            continue
        j = _block_end(lines, k, mask)
        if j is None:
            break
        out[m.group('name')] = lines[k + 1:j]
        k = j + 1
    return out


def _with_args(line, args):
    line = line.replace('"$@"', ' '.join(args)).replace('$@', ' '.join(args))
    for i in range(9, 0, -1):
        v = args[i - 1] if i <= len(args) else ''
        line = line.replace('${%d}' % i, v)
        line = re.sub(r'\$%d(?!\d)' % i, lambda m, v=v: v, line)
    return line


class _Ctx:
    def __init__(self, funcs):
        self.funcs, self.vars, self.notes, self.inserted, self.fn = funcs, {}, [], 0, 'r'


def _fork(S, zone, held):
    import copy
    c = copy.copy(S)
    c.where = dict(S.where)
    c.drawers = {k: set(v) for k, v in S.drawers.items()}
    c.zone, c.held, c.pick_at, c.pick_zone = zone, held, None, None
    c.open, c.pending = list(S.open), []
    c.own = []
    return c


def _rewrite(lines, S, X, top=False):
    """One block of the gold (the whole gold, a function body, a loop / if body): its lines with the door steps it needs.  Doors this
    block opens are shut again inside it."""
    out = []
    lines = list(lines)
    S.own = getattr(S, 'own', [])

    def walk_cmds(ind, zone_now, unit, verb):
        z = S.zone_of_unit(unit)
        seq = ['goto %s' % z] if zone_now is not None and z != zone_now else []
        seq.append('%s %s' % (verb, unit))
        if zone_now is not None and z != zone_now:
            seq.append('goto %s' % zone_now)
        X.inserted += len(seq)
        return ['%s%s robot %s' % (ind, X.fn, x) for x in seq]

    def call_of(code):
        w = code.split(None, 1)
        if not w or w[0] not in X.funcs or _UNSAFE.search(code):
            return None
        body = X.funcs[w[0]]
        if any(re.search(r'\b(local|return|shift)\b|\$#', b) for b in body):
            return None
        try:
            args = shlex.split(_subst(w[1], X.vars)) if len(w) > 1 else []
        except ValueError:
            return None
        return w[0], args, [_with_args(b, args) for b in body]

    def body_units(body, d=0):
        us = []
        for b in body:
            c = call_of(_code(b)) if d < 3 else None
            if c is not None:
                us += body_units(c[2], d + 1)
                continue
            for _, _, rest in (_expand(b, X.vars) or []):
                p = _parse(rest)
                if p is not None:
                    us += S.units(*p)
        return us

    def body_apply(body, d=0):
        for b in body:
            c = call_of(_code(b)) if d < 3 else None
            if c is not None:
                body_apply(c[2], d + 1)
                continue
            for _, _, rest in (_expand(b, X.vars) or []):
                p = _parse(rest)
                if p is not None:
                    S.apply(*p)

    def lookahead(k):
        """Units the next robot step reaches (goto lines, comments, echoes skipped); for a pick, also the place that follows it (the
        item fetched to be put into the unit).  [] when a step of another kind comes first."""
        got, picked = [], False
        for j in range(k, len(lines)):
            s = lines[j].strip()
            if not s or s.startswith('#') or s.startswith('echo '):
                continue
            seg = _expand(lines[j], X.vars)
            if not seg:
                return got
            for _, _, rest in seg:
                p = _parse(rest)
                if p is None:
                    return got
                if p[0] == 'goto':
                    continue
                if picked:
                    return got + (S.units(*p) if p[0] == 'place' else [])
                got = S.units(*p)
                if p[0] != 'pick' or got:
                    return got
                picked = True
        return got

    def shut(ind, u):
        out.extend(walk_cmds(ind, S.zone, u, 'close-door'))
        S.open.remove(u)
        if u in S.pending:
            S.pending.remove(u)
        if u in S.own:
            S.own.remove(u)

    def close_pending(ind, k):
        if S.held is not None:
            return
        nxt = lookahead(k)
        for u in list(S.pending):
            if u in nxt or S.drawers.get(u):
                continue
            shut(ind, u)

    k = -1
    mask = _masked(lines)
    while k + 1 < len(lines):
        k += 1
        line = lines[k]
        s, code = line.strip(), _code(line)
        blk = mask[k]
        if code and _ASSIGN.match(code):                    # NAME=value: the gold's own names for its containers
            for a in re.findall(r'(\w+)=([^\s;]*)', code):
                X.vars[a[0]] = a[1].strip('"\'')
        m = _FDEF.match(s)
        if m and _delta(blk) > 0:                             # a function definition stays as written: a call that reaches a door gets
            j = _block_end(lines, k, mask)                   # the function's steps at the call, with the state of the world there
            if j is None:
                out.extend(lines[k:])
                break
            out.extend(lines[k:j + 1])
            k = j
            continue
        if _delta(blk) > 0 and not _FDEF.match(s):             # a loop / if body: rewritten as a block of its own
            j = _block_end(lines, k, mask)
            if j is None:
                out.extend(lines[k:])
                break
            sub = _fork(S, S.zone, S.held)
            out.append(line)
            out.extend(_rewrite(lines[k + 1:j], sub, X))
            out.append(lines[j])
            S.where, S.drawers, S.zone, S.held = sub.where, sub.drawers, sub.zone, sub.held
            S.open = [u for u in sub.open]
            S.pick_at = None
            k = j
            continue
        c = call_of(code) if code else None
        if c is not None:
            if body_units(c[2]):                             # it reaches a storage door: its body here, with the door steps
                ind = re.match(r'^\s*', line).group(0)
                lines[k:k + 1] = ['%s# %s %s: the function\'s steps here (storage doors)' % (ind, c[0], ' '.join(c[1]))] + \
                                 ['%s%s' % (ind, b.strip()) for b in c[2]]
                mask = _masked(lines)
                k -= 1
                continue
            body_apply(c[2])
            out.append(line)
            continue
        is_robot = bool(re.search(r'\b(rq|r|chemlab)\s+robot\b', line))
        seg = _expand(line, X.vars) if is_robot else None
        if seg is None:
            if is_robot:
                X.notes.append('not a plain robot command, not followed: %s' % s[:100])
            out.append(line)
            continue
        n0, ins0, pick0 = len(out), X.inserted, S.pick_at
        for ind, fn, rest in seg:
            X.fn = fn
            p = _parse(rest)
            text = '%s%s robot %s' % (ind, fn, rest) if (len(seg) > 1 or _FOR1.match(line) or '$' in line) else line
            if p is None:
                if re.search(r'\b(pick|place|uncap|recap|pour|pipette|scrape|valve|regulator)\b', rest):
                    X.notes.append('names a shell variable, not followed: %s' % rest[:100])
                w0 = rest.split()[0] if rest.split() else ''
                if w0 == 'pick':                             # the hand still fills / empties, whatever it was
                    S.held, S.pick_at, S.pick_zone = '?', len(out), S.zone
                elif w0 == 'place':
                    S.held = None
                out.append(text)
                if w0 == 'place':
                    close_pending(ind, k + 1)
                continue
            verb, pos, opts = p
            if verb in ('open-door', 'close-door'):          # a gold that already handles its doors
                out.append(text)
                u = S.T.door_of_place.get(pos[0], pos[0]) if pos else None
                if verb == 'open-door' and u and u not in S.open:
                    S.open.append(u)
                if verb == 'close-door' and u in S.open:
                    S.open.remove(u)
                    if u in S.pending:
                        S.pending.remove(u)
                continue
            need = S.units(verb, pos, opts)
            for u in need:
                if u in S.open:
                    continue
                if S.held is None:
                    if S.zone is not None and S.zone != S.zone_of_unit(u):
                        X.notes.append('%s reaches %s from the %s zone' % (verb, u, S.zone))
                    out.append('%s%s robot open-door %s' % (ind, fn, u))
                    X.inserted += 1
                elif S.pick_at is not None:
                    ins = walk_cmds(ind, S.pick_zone, u, 'open-door')
                    out[S.pick_at:S.pick_at] = ins
                    S.pick_at += len(ins)
                else:
                    X.notes.append('%s needs %s open while the gripper holds %s (picked outside this block)' % (verb, u, S.held))
                    continue
                S.open.append(u)
                S.own.append(u)
            for u in need:
                if u in S.open and u not in S.pending:
                    S.pending.append(u)
            out.append(text)
            S.apply(verb, pos, opts)
            if verb == 'pick':
                S.pick_at, S.pick_zone = len(out) - 1, S.zone
            close_pending(ind, k + 1)
        if X.inserted == ins0 and out[n0:] != [line]:        # nothing added: the line stays as written (variables, loop)
            if S.pick_at is not None and S.pick_at >= n0 and S.pick_at != pick0:
                S.pick_at = n0
            out[n0:] = [line]
    for u in [u for u in S.own if u in S.open]:              # this block shuts what it opened
        if S.held is not None:
            X.notes.append('%s still open at the end of a block, the gripper holds %s' % (u, S.held))
            continue
        ind = re.match(r'^\s*', lines[-1]).group(0) if lines and not top else ''
        shut(ind, u)
    return out


def lab_gold(gold, world, notes=None):
    """The gold with the door steps it needs in this lab world (module doc).  ``notes``: a list that gets what could not be followed."""
    T = getattr(world, 'lab_stations', None)
    if not gold or T is None or not getattr(T, 'doors', None):
        return gold
    lines = gold.split('\n')
    X = _Ctx({f: b for f, b in _functions(lines).items() if f not in ('r', 'rq', 'chemlab')})
    S = _Sim(world)
    S.own = []
    out = _rewrite(lines, S, X, top=True)
    if notes is not None:
        notes.extend(X.notes)
        notes.append('door commands added: %d' % X.inserted)
    return '\n'.join(out)


def main(argv=None):
    import os
    import sys
    import tempfile
    from . import find
    from ..compile.tasks.common import make_lab
    a = sys.argv[1:] if argv is None else list(argv)
    if len(a) != 1 or not os.environ.get('CHEMLAB_INVENTORY'):
        print('usage: CHEMLAB_INVENTORY=<lab inventory> python -m chemlab.labtasks.doors TASK_ID', file=sys.stderr)
        return 2
    t = find(a[0])
    with tempfile.TemporaryDirectory() as d:
        lab = make_lab(t, d)
        try:
            notes = []
            print(lab_gold(t['gold'], lab.backend.world, notes))
            print('\n# ' + '\n# '.join(notes), file=sys.stderr)
        finally:
            lab.stop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
