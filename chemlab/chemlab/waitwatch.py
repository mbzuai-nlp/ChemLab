"""A blocking wait ends at the first new safety or spill event.

Before, `chemlab wait job-2` on a run that went wrong at once (an extraction with no collection vial at the outlet) came back
only at the end of the run, after a thousand spill events.  A person in the lab sees the first drops.  Now the wait gives the
control back at the first new event; nothing else changes: the job is not stopped, the event is recorded as before, the clock
stands at the step in which the event occurred.

Which waits (all of them move the clock through ``LabBackend.advance``, which looks at the armed watch after every step):

* ``chemlab wait job-N`` / ``chemlab run INST wait``      compile/jobs.py ``Job.wait_reply``: the reply says so (exit 0)
* ``chemlab wait SECONDS`` / ``chemlab wait op-N``        the generic command, through ``glab.LabCore._wait`` -> ``generic_wait``
* a class verb that waits inside itself - for a condition (``--wait``, a temperature, a door, a stable reading:
  ``Ctx.advance(until=...)``, compile/ctx.py) or on its own job (``start --wait``: ``Job.wait_reply`` from the verb) - cannot
  go on with its later steps: it ends with ``refused/WAIT_ENDED_EARLY`` (exit 3), the same facts and the steps it did
Not waits, never cut: the time an action itself takes (a robot move, a pipetting stroke, a panel key held:
``advance`` with no watch armed), and a timed wait while nothing in the lab is active and the clock moves in one piece
(``LabBackend._advance``, the last branch: its events carry the end time anyway).  The agent's waits only: requests the
trusted host makes in-process (``GenericLab.chemlab``: task set-up, tests, scripts that drive a lab through a spill on
purpose) run to their end as before (``host``).

Which events: kind ``safety`` or ``spill`` (world/safety.py ``counted``), the rules in ``backend.wait_expected_events`` (the
task's ``expected_events``, set by rl/episode.py) left out, that occur in a clock step of this wait.  One condition is reported
once: an event with the same wording (rule, container, instrument, place, reason; numbers left out) as one an earlier wait
ended at does not end a wait again while it is still going on, i.e. when it occurred within the last clock step before the wait
starts - the next wait then runs as it always did.  A different event, or the same condition after it had stopped, ends a wait
again.  A wait is looked at only after the clock moved, so two returns never share a lab time.

The reply states what happened and nothing else: the lab time, the event in the lab's wording (the words of the training
ground's 'lab notice' line, text_rl/v4_rules.safety_notice, without its 'lab notice:' head and 'see chemlab safety' tail),
and that the job is still running.

``CHEMLAB_WAIT_EVENTS=0`` (environment) switches it off: every wait runs to its end as before.
"""
import contextlib
import os

from .world import safety as SAFETY

ENV = 'CHEMLAB_WAIT_EVENTS'
CODE = 'WAIT_ENDED_EARLY'


def on():
    return os.environ.get(ENV, '') != '0'


# ---------------------------------------------------------------- wording
def _num_text(x, digits=3):
    try:
        return ('%%.%dg' % digits) % float(x)
    except (TypeError, ValueError):
        return None


def _reason(e):
    for k in ('reason', 'cause', 'why', 'detail'):
        v = e.get(k)
        if isinstance(v, str) and v.strip() and len(v) < 160:
            return v.strip()
    return None


def _numbers(e):
    """The numbers an event carries, as the lab notice words them: a load against its limit, an overpressure, a volume."""
    facts = []
    load, cap = _num_text(e.get('load_ml_h')), _num_text(e.get('capacity_ml_h'))
    if load and cap:
        p = e.get('pressure_pa')
        facts.append('load %.0f mL/h exceeds the limit %.0f mL/h%s' % (float(e['load_ml_h']), float(e['capacity_ml_h']),
                                                                     ' at %.0f mbar' % (float(p) / 100.0) if isinstance(p, (int, float)) else ''))
    for k, lim in (('load_N', 'max_N'), ('load_kg', 'max_kg'), ('pressure_pa', 'limit_pa'), ('p_pa', 'rating_pa')):
        if k == 'pressure_pa' and load:
            continue
        a, b = _num_text(e.get(k)), _num_text(e.get(lim))
        if a and b:
            facts.append('%s %s exceeds the limit %s' % (k, a, b))
    if e.get('overpressure_pa') is not None and _num_text(e.get('overpressure_pa')) and not any('overpressure' in f for f in facts):
        facts.append('overpressure %s kPa' % _num_text(float(e['overpressure_pa']) / 1000.0))
    if _num_text(e.get('volume_ml')):
        facts.append('about %s mL' % _num_text(e['volume_ml'], 2))
    return facts


def describe(e, numbers=True):
    """One event in the lab's words: '<what> (<container, instrument> at <place> - <note>): <reason; numbers>'.
    ``numbers=False``: without the numbers (what makes two events the same condition)."""
    rule = e.get('rule')
    if e.get('kind') == 'spill':
        desc = 'a spill'
    else:
        desc = SAFETY.MINOR.get(rule) or SAFETY.SEVERE.get(rule) or ('a breach of the lab rule %s' % rule)
    who = [str(e[k]) for k in ('container', 'instrument') if e.get(k)]
    who = ', '.join(dict.fromkeys(who))
    place = e.get('where') if isinstance(e.get('where'), str) and e.get('where') != 'nowhere' else None
    if place:
        who = ('%s at %s' % (who, place)) if who else 'at %s' % place
    if isinstance(e.get('where_note'), str) and e['where_note']:
        who = ('%s - %s' % (who, e['where_note'])) if who else e['where_note']
    facts = [f for f in [_reason(e)] if f] + (_numbers(e) if numbers else [])
    return '%s%s%s' % (desc, (' (%s)' % who) if who else '', (': %s' % '; '.join(facts)) if facts else '')


# ---------------------------------------------------------------- the watch
def _raw(core_or_backend):
    b = getattr(core_or_backend, 'raw_backend', None)
    if b is None:
        b = getattr(core_or_backend, 'backend', core_or_backend)
    return getattr(b, '_backend', b)                    # generic.AgentReplies -> the lab itself


class Watch:
    """Armed for one wait: ``check()`` (LabBackend._advance, after a clock step) is true at the first new event."""
    CODE = CODE

    def __init__(self, backend):
        self.backend = backend
        self.world = backend.world
        self.n = len(self.world.events)
        self.t0 = backend.now()
        self.expected = tuple(getattr(backend, 'wait_expected_events', None) or ())
        self.known = self._going_on()
        self.hit = []                       # the events the wait ended at (those of one clock step)
        self.t = None

    def _going_on(self):
        """Conditions an earlier wait ended at that occurred within the last clock step: still going on, not reported again."""
        seen = self.backend.__dict__.get('wait_reported')
        if not seen:
            return frozenset()
        since = self.t0 - float(getattr(self.backend, 'step_s', 1.0)) - 1e-9
        tail = []
        for e in reversed(self.world.events):
            if e.get('t', since) < since:
                break
            tail.append(e)
        return frozenset(k for k in (describe(e, numbers=False) for e, _ in SAFETY.counted(tail, self.expected)) if k in seen)

    def check(self):
        ev = self.world.events
        if len(ev) == self.n:
            return False
        new, self.n = ev[self.n:], len(ev)
        hit = [e for e, _ in SAFETY.counted(new, self.expected) if describe(e, numbers=False) not in self.known]
        if not hit:
            return False
        self.hit, self.t = hit, self.backend.now()
        seen = self.backend.__dict__.setdefault('wait_reported', {})
        for e in hit:
            seen[describe(e, numbers=False)] = self.t
        return True

    # ------------------------------------------------------------ the reply
    def lines(self):
        """The events in the lab's words, each wording once."""
        return list(dict.fromkeys(describe(e) for e in self.hit))

    def text(self):
        ls = self.lines()
        if len(ls) == 1:
            return 'the wait ended early at a lab event: %s' % ls[0]
        return 'the wait ended early at %d lab events:%s' % (len(ls), ''.join('\n  %s' % x for x in ls))

    def json(self):
        return {'ended_early': True,
                'events': [{'t_s': e.get('t'), 'kind': e.get('kind'), 'rule': e.get('rule'), 'severity': SAFETY.severity(e),
                            'text': describe(e)} for e in self.hit]}


def arm(core_or_backend):
    """Arm a watch for the next ``advance`` of this lab (one wait); None when switched off, when the lab has no material world,
    or while the trusted host is the one asking (``host``)."""
    b = _raw(core_or_backend)
    if not on() or getattr(b, 'world', None) is None or b.__dict__.get('wait_host'):
        return None
    w = Watch(b)
    b.__dict__['wait_watch'] = w
    return w


def disarm(core_or_backend):
    _raw(core_or_backend).__dict__.pop('wait_watch', None)


@contextlib.contextmanager
def host(backend):
    """The trusted host's own in-process requests (GenericLab.chemlab: task set-up, tests, scripts that drive a lab through an
    event on purpose): no watch is armed inside, their waits run to their end."""
    d = _raw(backend).__dict__
    d['wait_host'] = d.get('wait_host', 0) + 1
    try:
        yield
    finally:
        d['wait_host'] -= 1


# ---------------------------------------------------------------- the generic `chemlab wait SECONDS | OP`
def _g(x):
    return ('%.1f' % x).rstrip('0').rstrip('.') if abs(x - round(x, 1)) < 1e-9 else '%g' % x


def generic_wait(core, req, inner):
    """``inner(req)`` is GenericCore._wait; with a watch armed around it.  When the wait ended at an event its first line and
    JSON say so; otherwise the reply is inner's, unchanged."""
    w = arm(core)
    try:
        result, inst = inner(req)
    finally:
        disarm(core)
    if w is None or not w.hit:
        return result, inst
    js = dict(result.get('json') or {})
    now = core.backend.now()
    if 'operation' in js:                                                   # chemlab wait op-N
        if js.get('done'):
            return result, inst
        rest = (result.get('text') or '').split('\n', 1)[1:]
        head = '%s %s after %.1f s of waiting (t = %.1f s); still running, %s\n' % (js['operation'], js.get('status'),
                                                                                  js.get('waited_s') or 0.0, now, w.text())
        js.update(w.json())
        return dict(result, text=head + ''.join(rest), json=js), inst
    t0 = js.get('from_s', w.t0)                                             # chemlab wait SECONDS
    asked, waited = js.get('waited_s'), now - t0
    js.update(waited_s=waited, requested_s=asked, **w.json())
    if req.calls and req.calls[-1].get('op') == 'advance':
        req.calls[-1]['seconds'] = waited                                  # the log records the time that passed
    text = 't = %.1f s -> %.1f s (waited %s s of %s s); %s\n' % (t0, now, _g(waited), _g(float(asked)), w.text())
    return dict(result, text=text, json=js), inst
