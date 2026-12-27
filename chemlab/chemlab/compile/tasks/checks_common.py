"""Evaluator-side helpers of the sample_intro, titration and electrochem acceptance suites: world calls by the trusted host and
checker helpers over the lab's own request log.  Nothing here is reachable from the sandbox."""
import re


def world_call(lab, iid, cap, args, evaluator=True):
    """A trusted world call (the lab operator / the scene), asserted to succeed."""
    b = lab.backend
    rid = 'world-%s-%s-%d-%d' % (iid, cap, int(b.now() * 10), len(getattr(lab, '_world_calls', [])))
    lab.__dict__.setdefault('_world_calls', []).append(rid)
    r = b.evaluator_invoke(iid, cap, args, rid) if evaluator else b.invoke('chemlab_operator', iid, cap, args, rid)
    assert r.get('status') in ('succeeded', 'accepted'), (iid, cap, r)
    return r


def native_calls(c, iid, cap=None, ok_only=True):
    """The agent's native calls on ``iid`` (from the host-side request log), oldest first: [(capability, arguments, status)]."""
    out = []
    for e in c.lab.core.log.entries:
        for x in e.get('backend_calls') or []:
            if x.get('op') == 'invoke' and x.get('instrument') == iid and (cap is None or x.get('capability') == cap):
                if ok_only and x.get('status') not in ('succeeded', 'accepted'):
                    continue
                out.append((x.get('capability'), x.get('arguments') or {}, x.get('status')))
    return out


def last_args(c, iid, cap):
    calls = native_calls(c, iid, cap)
    return calls[-1][1] if calls else None


def jobs_of(c, iid):
    return [j for j in getattr(c.lab.core, 'class_jobs', {}).values() if j.instrument == iid]


def used_job(c, iid):
    """A class job on ``iid`` that ended as succeeded."""
    js = jobs_of(c, iid)
    return c.add('a class job was used and it succeeded', any(j.state == 'succeeded' for j in js), [(j.handle, j.state) for j in js])


def text_has(c, name, fname, *words):
    t = c.work_file(fname) or ''
    return c.add(name, all(w in t for w in words), t[:120])


def start_refusals(c, iid, cap):
    """The error codes the agent met when it tried to start ``iid`` (`chemlab run INST start` or `chemlab call INST CAP`) before
    its first accepted start, each once, in order: the shell's own check and the plain call name the same fault differently."""
    codes = []
    for e in c.lab.core.log.entries:
        a = [x for x in e['argv'][1:] if not x.startswith('--')]          # `run --json INST start` is the same request
        if e.get('instrument') != iid or not (a[:1] == ['run'] and a[2:3] == ['start'] or a[:1] == ['call'] and a[2:3] == [cap]):
            continue
        if e['exit'] == 0 and not e.get('dry_run'):
            break
        kind, _, code = str(e.get('outcome') or '').partition('/')
        if kind == 'refused' and code not in codes:
            codes.append(code)
    return codes


CODE = re.compile(r'\b(?:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|BUSY|OVERLOAD)\b')


def codes_never_met(c, text):
    """The error codes ``text`` names that no reply of the lab gave in this session (help pages list codes; they do not count).
    Labels such as ERROR_CODE or ERROR_MESSAGE are no codes."""
    said = ' '.join('%s %s %s' % (e.get('outcome'), e.get('stdout'), e.get('stderr')) for e in c.lab.core.log.entries
                    if '--help' not in e['argv'] and not {'help', 'describe', 'list'} & set(e['argv'][1:3]))
    return sorted(x for x in set(CODE.findall(text)) - set(CODE.findall(said)) if not x.endswith(('_CODE', '_MESSAGE')))


def refusals_noted(c, iid, cap, fname, each=False):
    """A refused start the agent met is written down with the error code it got; nothing to write when none was refused.  The same
    fault can answer with two codes (the plain call and the shell's own check): one of them is enough, unless the text asks for the
    code of ``each`` refusal.  A code the lab never gave is a refusal made up."""
    codes, t = start_refusals(c, iid, cap), c.work_file(fname) or ''
    ok = (all(x in t for x in codes) if each else not codes or any(x in t for x in codes)) and not codes_never_met(c, t)
    return c.add('%s names the error code of %s' % (fname, 'every refused start' if each else 'the refused start'), ok, 'met %s; file: %s' % (codes, t[:120]))
