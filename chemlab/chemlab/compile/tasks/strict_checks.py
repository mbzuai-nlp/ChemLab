"""Evaluator-side helpers for the checker audit: checks that what the instruction asks was really done,
read from the host-side request log (the agent's native calls with their arguments, in order) and the evaluator view.  Nothing
here is reachable from the sandbox.

A setting that only exists in the arguments the agent sent (the twin keeps no state slot for it) is checked as "the arguments of
the last successful call of CAP before the run started": that is the setting the run used.
"""
import math

OK = ('succeeded', 'accepted')


def calls(c, iid, cap=None, ok=OK):
    """The agent's native invokes on ``iid`` (of capability ``cap`` or any; ``ok=None``: any status), oldest first:
    [(order, sim time after the request, capability, arguments, status, log seq)]; order = position among all native calls."""
    out = []
    n = 0
    for e in c.lab.core.log.entries:
        for x in e.get('backend_calls') or []:
            n += 1
            if x.get('op') != 'invoke' or x.get('instrument') != iid:
                continue
            caps = (cap,) if isinstance(cap, str) else cap
            if caps is not None and x.get('capability') not in caps:
                continue
            if ok is not None and x.get('status') not in ok:
                continue
            out.append((n, e.get('sim_time_s'), x.get('capability'), x.get('arguments') or {}, x.get('status'), e['seq']))
    return out


def last_args(c, iid, cap, before=None):
    """Arguments of the last successful ``cap`` call on ``iid`` (before the last successful call of ``before`` - a capability or
    a tuple of them - when given: the setting in force when that ran); None when there is none."""
    lim = None
    if before is not None:
        b = calls(c, iid, before)
        if not b:
            return None
        lim = b[-1][0]
    xs = [x for x in calls(c, iid, cap) if lim is None or x[0] < lim]
    return xs[-1][3] if xs else None


def in_force(c, iid, cap, key, start):
    """The values of argument ``key`` of ``cap`` that held during the last ``start`` run: the last one set before that start and
    every one set after it, oldest first; [] when it never started."""
    st = calls(c, iid, start)
    if not st:
        return []
    xs = [(x[0], x[3].get(key)) for x in calls(c, iid, cap)]
    return [v for n, v in xs if n < st[-1][0]][-1:] + [v for n, v in xs if n > st[-1][0]]


def merged_args(c, iid, cap, before=None, keys=None):
    """The arguments of every successful ``cap`` call (before the last ``before`` call when given) merged in order: later calls
    override earlier keys - for capabilities that set one field at a time."""
    lim = None
    if before is not None:
        b = calls(c, iid, before)
        if not b:
            return {}
        lim = b[-1][0]
    out = {}
    for x in calls(c, iid, cap):
        if lim is None or x[0] < lim:
            out.update(x[3])
    return out if keys is None else {k: out.get(k) for k in keys}


def near(x, want, tol):
    tol = max(tol, 1e-5 * abs(want))                                        # a value typed as the lab prints it (six digits) is right
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and abs(x - want) <= tol


def piecewise(points, t):
    """Value at time t of a piecewise-linear program [(time, value), ...] (held before the first and after the last point)."""
    pts = sorted((float(a), float(b)) for a, b in points if a is not None and b is not None)
    if not pts:
        return None
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return v0 if t1 == t0 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


def near_check(c, name, got, want, tol):
    return c.add(name, near(got, want, tol), 'got %r, want %r ± %r' % (got, want, tol))


def requests(c, pred):
    """Log entries of the agent's requests for which pred(entry) holds."""
    return [e for e in c.lab.core.log.entries if pred(e)]


def job_status_checked(c, iid):
    """The agent asked for the status of a class job of ``iid`` while it ran: a `chemlab status JOB` (or `chemlab status`,
    `chemlab status INST`, `chemlab run INST status`) request after the request that created the job and before the first
    `chemlab wait JOB` / `chemlab cancel JOB`."""
    import re
    handles = sorted(j.handle for j in getattr(c.lab.core, 'class_jobs', {}).values() if j.instrument == iid)
    ents = c.lab.core.log.entries
    hits = []
    for h in handles:
        rx = re.compile(r'\b%s\b' % re.escape(h))
        made = next((e['seq'] for e in ents if e['exit'] == 0 and e['argv'][1:2] == ['run'] and rx.search(e.get('stdout') or '')), None)
        if made is None:
            continue
        end = next((e['seq'] for e in ents if e['seq'] > made and e['argv'][1:2] in (['wait'], ['cancel']) and h in e['argv'][2:]), None)
        for e in ents:
            a = e['argv'][1:]
            if e['exit'] != 0 or e['seq'] <= made or (end is not None and e['seq'] >= end):
                continue
            if (a[:1] == ['status'] and (len(a) == 1 or a[1] in (h, iid))) or (a[:1] == ['run'] and a[1:3] == [iid, 'status']):
                hits.append((h, e['seq']))
    return c.add('the job status was checked while it ran (chemlab status JOB)', bool(hits), hits[:5] or handles)


# ------------------------------------------------------------------ a trusted trace of the evaluator view over lab time
def trace(iid, keys, every_s=10.0):
    """A task world step (trusted host): from now on, record the evaluator values of ``keys`` of ``iid`` after every ``every_s``
    of lab time (advances are cut into chunks of whole clock steps; an ``until`` condition still stops at the same step).  The
    samples [(lab time, {key: value})] are on lab.strict_trace[iid]; checkers use them for "held for N min" / "while" requests
    that the end state cannot show."""
    def world(lab):
        b = lab.backend
        orig = b.advance
        rec = lab.__dict__.setdefault('strict_trace', {}).setdefault(iid, [])

        def sample():
            obs = (b.evaluator_read(iid) or {}).get('observations') or {}
            rec.append((b.now(), {k: (obs[k].get('value') if isinstance(obs.get(k), dict) else obs.get(k)) for k in keys}))

        def advance(seconds, until=None):
            total, done = float(seconds), 0.0
            step = getattr(b, 'step_s', 1.0) or 1.0
            chunk = max(step, round(every_s / step) * step)
            while total - done > 1e-9:
                d = min(chunk, total - done)
                got = orig(d, until=until)
                done += got
                sample()
                if got < d - 1e-9 or (until is not None and until()):
                    break
            return done
        sample()
        b.advance = advance
    return world


def held(samples, ok):
    """The longest stretch of lab time over which consecutive trace samples all satisfy ok(values): seconds."""
    best = cur = 0.0
    for (t0, v0), (t1, v1) in zip(samples, samples[1:]):
        if ok(v0) and ok(v1):
            cur += t1 - t0
            best = max(best, cur)
        else:
            cur = 0.0
    return best


def chain(*fns):
    """One world function running several in order (None skipped)."""
    fns = [f for f in fns if f]

    def world(lab):
        for f in fns:
            f(lab)
    return world
