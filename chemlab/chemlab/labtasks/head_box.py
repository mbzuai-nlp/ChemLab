"""EB_HEAD_BOX=1, world/layout.py HEAD_BOX: the Quantos QH016 dosing heads start in their own plastic containers
(world place head_containers, H1-H6 on the bench right of the Quantos) instead of standing on bench pads, where a head cannot stand, and the golds
put a head back into its own container.  A head a task world puts on bench_pad:Pk starts in head_containers:Hk; the lab's CaCO3 check head, taken
out of the Quantos, goes into its container H4.  Applied once to a gold's text (idempotent); a gold without such lines stays as it is."""
import re

from ..world import layout as L

ON = bool(getattr(L, 'HEAD_BOX', False))
HEAD_TYPE = 'labware.mt_quantos_qh016_bnmw'
CACO3 = 'qh_caco3_1'
CACO3_POS = 'H4'
_PAD = re.compile(r'^bench_pad:P([1-6])$')
_PICK = re.compile(r'^\s*r robot pick (\S+)\s*$')
_PLACE = re.compile(r'^(\s*r robot place )bench_pad:P([1-6])\b')
_DOSE = re.compile(r'\bdose (qh_\w+) bench_pad:P([1-6])\b')


def pos(k):
    """(place, position) of a task's head position k (1-6): its container Hk, or the bench pad Pk with the flag off."""
    return ('head_containers', 'H%d' % k) if ON else ('bench_pad', 'P%d' % k)


def where(k):
    return '%s:%s' % pos(k)


def start_place(type_id, where_):
    """Where a task world's container starts: a head put on bench_pad:Pk stands in its container Hk."""
    if ON and type_id == HEAD_TYPE and isinstance(where_, str):
        m = _PAD.match(where_)
        if m:
            return 'head_containers:H%s' % m.group(1)
    return where_


def rewrite(gold):
    """A head the gold sets down on bench_pad:Pk goes into head_containers:Hk (the CaCO3 check head: H4); 'dose HEAD bench_pad:Pk' likewise."""
    if not ON or not gold or 'qh_' not in gold:
        return gold
    out, held = [], None
    for line in gold.split('\n'):
        m = _PICK.match(line)
        if m:
            held = m.group(1)
        m = _PLACE.match(line)
        if m and held and held.startswith('qh_'):
            line = _PLACE.sub(lambda x: x.group(1) + 'head_containers:' + (CACO3_POS if held == CACO3 else 'H' + x.group(2)), line)
        line = _DOSE.sub(lambda x: 'dose %s head_containers:H%s' % (x.group(1), x.group(2)), line)
        out.append(line)
    return '\n'.join(out)


def rewrite_task(t):
    if ON and isinstance(t, dict) and t.get('gold'):
        t['gold'] = rewrite(t['gold'])
    return t
