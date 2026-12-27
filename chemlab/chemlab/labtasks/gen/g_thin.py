"""Thin-class generators (source: compile/tasks/thin_tasks.py; world: thin_world.py).  The five one-of-a-kind devices have only the
shared verbs, so the variation is in what is read and reported, which parts are operated and (for the two synthesisers) the
queued sequence:

* Vaisala DMT152: settle time 30-300 s; dew point in °C / K / °F, or water content in ppm(v) / mg/kg (the SEND reading).
* OxiTop-i: one or two of the six measuring heads; incubator door and stirring platform in the other combinations.
* PureSolv MD 7: the other non-empty subsets of {gas isolation valve, left cabinet door, right cabinet door}.
* CEM Liberty Blue / ÄKTA oligosynt: the world's queue / method with another sequence (3-6 residues / 2-5 bases, the contract
  example's toy step times per residue; ASSUMPTION: the contract example's kinetics and step times are kept, only the length and
  the residues change); report the waste volume (mL) or the record.
"""
import copy
import json

from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.thin_tasks import VAI, OXI, PSV, CEM, OLI, GOLD_SYN, c_synthesis
from ...compile.tasks.thin_world import config as thin_config

K0 = 273.15
HEADS = ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']


@gen('thin01_dmt152_dewpoint', 'settle time, quantity (dew point °C / K / °F, water ppm / mg/kg), report file')
def thin01(R):
    wait = pick(R, [60, 90, 120, 180, 300])   # after 30 s the SEND reading is still empty (null)
    q = pick(R, ['C', 'C', 'K', 'F', 'ppm', 'mgkg'])
    fname = report_name(R, {'C': 'dewpoint', 'K': 'dewpoint', 'F': 'dewpoint', 'ppm': 'water', 'mgkg': 'water'}[q])
    what = {'C': 'its dew point in °C', 'K': 'its dew point in kelvin', 'F': 'its dew point in °F', 'ppm': 'its water content in ppm (µmol/mol)',
            'mgkg': 'its water content in mg/kg'}[q]
    jq = {'C': '.result.tdf_k - 273.15', 'K': '.result.tdf_k', 'F': '(.result.tdf_k - 273.15) * 9 / 5 + 32', 'ppm': '.result.h2o_umol_mol',
          'mgkg': '.result.h2o_mg_kg'}[q]

    def check(c):
        e = c.ev(VAI)
        tdf = e.get('reading.tdf_k') or 0
        if q in ('C', 'K', 'F'):
            want = {'C': tdf - K0, 'K': tdf, 'F': (tdf - K0) * 1.8 + 32}[q]
            c.near('%s = %s (±0.5 K)' % (fname, what), c.number_file(fname), want, 0.5 if q != 'F' else 0.9)
        else:
            want = e.get('reading.h2o_umol_mol') if q == 'ppm' else e.get('reading.h2o_mg_kg')
            c.near('%s = %s (±2 %%)' % (fname, what), c.number_file(fname), want if want is not None else -1, abs(want or 0) * 0.02 + 1e-9)
        c.add('transmitter on', e['power.on'])
        ent = c.lab.core.log.entries
        on = [x.get('sim_time_s') or 0 for x in ent if x['argv'][2:5] == [VAI, 'power', 'on'] and x.get('exit') == 0]
        rd = [x.get('sim_time_s') or 0 for x in ent if x['argv'][2:4] == [VAI, 'result'] and x.get('exit') == 0]
        c.add('read after settling %d s' % wait, bool(on) and bool(rd) and rd[-1] - on[0] >= wait - 1, (on[:1], rd[-1:]))
    gold = ("chemlab run vaisala_dmt152 power on\nchemlab wait {w}\nchemlab run vaisala_dmt152 result --json | jq -r '{j}' > {f}\ncat {f}").format(w=wait, j=jq, f=fname)
    return {'params': {'settle_s': wait, 'quantity': q, 'file': fname}, 'config': thin_config, 'check': check, 'gold': gold,
            'instruction': 'Switch the Vaisala DMT152 transmitter (vaisala_dmt152) on, let it settle for %s, and write %s into %s.' % (
                '%d s' % wait if wait % 60 else ('a minute' if wait == 60 else '%d minutes' % (wait // 60)), what, fname)}


@gen('thin02_dmt152_recover_off', 'record file (the transmitter is switched off)')
def thin02(R):
    fname = report_name(R, 'reading', '.json')

    def check(c):
        e = c.ev(VAI)
        t = c.work_file(fname)
        try:
            rec = json.loads(t) if t else {}
        except ValueError:
            rec = {}
        c.add('%s holds a SEND reading with a dew point' % fname, isinstance((rec.get('result') or {}).get('tdf_k'), (int, float)), str(rec)[:120])
        c.add('transmitter on', e['power.on'])
    gold = ('chemlab run vaisala_dmt152 result --save-to {f} --json > r.json; rc=$?\njq -r \'.error.code // "ok"\' r.json\nif [ $rc -eq 3 ]; then\n'
            '  chemlab run vaisala_dmt152 power on\n  chemlab wait 60\n  chemlab run vaisala_dmt152 result --save-to {f}\nfi').format(f=fname)
    return {'params': {'file': fname}, 'config': thin_config, 'check': check, 'gold': gold,
            'instruction': 'Save one reading of the Vaisala DMT152 (vaisala_dmt152) into %s in your work directory.' % fname}


def heads_check(c, on):
    st = c.ev(OXI).get('heads.status') or {}
    c.add('head%s %s measuring (not idle)' % ('s' if len(on) > 1 else '', ' and '.join(on)), all((st.get(h) or {}).get('state') not in (None, 'idle') for h in on),
          {h: (st.get(h) or {}).get('state') for h in on})
    c.add('the other heads are untouched', all((st.get(h) or {}).get('state') == 'idle' for h in HEADS if h not in on))


@gen('thin03_oxitop_start_head', 'which head(s) to start (one or two of h1-h6)')
def thin03(R):
    n = pick(R, [1, 1, 2])
    on = sorted(R.sample(HEADS, n))
    if on == ['h3']:
        on = ['h5']

    def check(c):
        heads_check(c, on)
    gold = '\n'.join('chemlab run wtw_oxitopi start --head %s && chemlab run wtw_oxitopi result --head %s' % (h, h) for h in on)
    return {'params': {'heads': on}, 'config': thin_config, 'check': check, 'gold': gold,
            'instruction': 'Start the BOD measurement on measuring head%s %s of the OxiTop-i system (wtw_oxitopi); leave the other heads alone.' % (
                's' if n > 1 else '', ' and '.join(on))}


@gen('thin04_oxitop_door_platform', 'incubator door and stirring platform in the other combinations, optionally a head to start')
def thin04(R):
    door, plat = pick(R, [(True, False), (False, True)])
    head = pick(R, [None, None] + HEADS)

    def check(c):
        e = c.ev(OXI)
        door_c = lambda: c.equal('incubator door %s' % ('open' if door else 'closed'), bool(e['incubator.door_open']), door)
        plat_c = lambda: c.equal('stirring platform %s' % ('on' if plat else 'off'), bool(e['platform.powered']), plat)
        for f in ((door_c, plat_c) if door else (plat_c, door_c)):    # the action first (main check): NoAct fails it
            f()
        if head:
            heads_check(c, [head])
    steps = (['chemlab run wtw_oxitopi open incubator_door'] if door else []) + (['chemlab run wtw_oxitopi power on'] if plat else [])
    if head:
        steps.append('chemlab run wtw_oxitopi start --head %s' % head)
    gold = ' && '.join(steps + ['chemlab run wtw_oxitopi status'])
    parts = []
    if door:
        parts.append('open the incubator door of the OxiTop-i system (wtw_oxitopi) but leave its stirring platform off')
    else:
        parts.append('switch the stirring platform of the OxiTop-i system (wtw_oxitopi) on, keeping the incubator door closed')
    if head:
        parts.append('start the BOD measurement on head %s only' % head)
    ins = ' and '.join(parts)
    return {'params': {'door_open': door, 'platform_on': plat, 'head': head}, 'config': thin_config, 'check': check, 'gold': gold,
            'instruction': ins[0].upper() + ins[1:] + '.'}


PSV_PARTS = {'gas_isolation_valve': ('gas isolation valve', 'gas.isolation_open'), 'cabinet_left_door': ('left cabinet door', 'cabinet.left_angle_rad'),
             'cabinet_right_door': ('right cabinet door', 'cabinet.right_angle_rad')}


@gen('thin05_puresolv_valve_door', 'which of the gas isolation valve / left / right cabinet door to open (the other 6 subsets)')
def thin05(R):
    subsets = [['gas_isolation_valve'], ['cabinet_left_door'], ['cabinet_right_door'], ['gas_isolation_valve', 'cabinet_right_door'],
               ['cabinet_left_door', 'cabinet_right_door'], ['gas_isolation_valve', 'cabinet_left_door', 'cabinet_right_door']]
    opn = pick(R, subsets)

    def check(c):
        e = c.ev(PSV)
        for p, (name, key) in sorted(PSV_PARTS.items(), key=lambda kv: kv[0] not in opn):   # opened parts first (main check)
            v = e[key]
            is_open = bool(v) if key == 'gas.isolation_open' else v >= 1.6
            is_closed = (not v) if key == 'gas.isolation_open' else v < 1e-6
            if p in opn:
                c.add('%s open' % name, is_open, v)
            else:
                c.add('%s still closed' % name, is_closed, v)
    gold = ' && '.join('chemlab run inert_puresolvmd open %s' % p for p in opn)
    names = [PSV_PARTS[p][0] for p in opn]
    doors = sum(p.endswith('_door') for p in opn)
    far = ['', ', the door all the way (as far as it goes)', ', the doors all the way (as far as they go)'][doors]
    return {'params': {'open': opn}, 'config': thin_config, 'check': check, 'gold': gold,
            'instruction': 'On the PureSolv MD 7 (inert_puresolvmd), open the %s%s (leave the rest closed).' % (
                ' and the '.join(names) if len(names) < 3 else '%s, the %s and the %s' % tuple(names), far)}


def synth_config(iid, cap):
    """The class world without its own queue / method step for ``iid`` (the generator's world sets its own)."""
    def cfg(c):
        c = thin_config(c)
        for e in c['instruments']:
            if e['id'] == iid:
                e['setup'] = [st for st in e['setup'] if st.get('capability') != cap]
        return c
    return cfg


def synth_world(iid, cap, build):
    """Replace the world's queue / method with ``build(contract example)`` (an evaluator call before the agent starts)."""
    def world(lab):
        ex_ = copy.deepcopy(lab.backend.instruments[iid].contract['capabilities'][cap]['example_arguments'])
        r = lab.backend.evaluator_invoke(iid, cap, build(ex_), 'gen-world-%s-%s' % (iid, cap))
        assert r.get('status') in ('succeeded', 'accepted'), r
    return world


def synth_gen(R, iid, cover):
    if iid == CEM:
        n = pick(R, [3, 4, 5, 6])
        seq = ''.join(pick(R, 'GAVLSTFKE') for _ in range(n - 1)) + 'C'
        if seq == 'GAC':
            seq = 'GGAC'

        def build(ex_):
            job = ex_['jobs'][0]
            job['sequence_ntoc'] = seq
            job['steps'] = [copy.deepcopy(job['steps'][0]) for _ in seq]
            return ex_
        cap, what = 'queue.configure', 'peptide %s (N to C)' % seq
    else:
        n = pick(R, [2, 3, 4, 5])
        seq = ''.join(pick(R, 'ACGT') for _ in range(n - 1)) + 'C'
        if seq == 'AC':
            seq = 'GAC'

        def build(ex_):
            job = ex_['jobs'][0]
            job['sequence_5to3'] = seq
            job['steps'] = [copy.deepcopy(job['steps'][0]) for _ in seq]
            return ex_
        cap, what = 'method.configure', 'oligonucleotide %s (5\' to 3\')' % seq
    rep = pick(R, ['record', 'record', 'waste']) if iid == CEM else 'record'
    fname = report_name(R, 'synthesis', '.json') if rep == 'record' else report_name(R, 'waste')

    def check(c):
        e = c.ev(iid)
        if rep == 'record':
            t = c.work_file(fname) or ''
            c.add('%s saved by the agent' % fname, '"result"' in t, t[:80])
        else:
            w = e.get('waste.volume_m3')
            c.near('%s = waste volume of the run in mL (±1 %%)' % fname, c.number_file(fname), w * 1e6 if w else -1, abs(w or 0) * 1e6 * 0.01 + 1e-9)
        c.equal('the synthesis run finished', e.get('cycle.phase'), 'succeeded')
    close = 'chemlab run %s close cover; chemlab run %s close clamp' % (CEM, CEM) if iid == CEM else 'chemlab run %s close clamp' % OLI
    gold = GOLD_SYN.replace('{inst}', iid).replace('{close}', close)
    if rep == 'record':
        gold = gold.replace('--save-to synthesis.json', '--save-to %s' % fname)
    else:
        gold = gold.replace('chemlab run %s result --save-to synthesis.json' % iid, "chemlab run %s result --json | jq -r '.result.waste_volume_m3 * 1e6' > %s\ncat %s" % (iid, fname, fname))
    name = 'CEM Liberty Blue (cem_libertyblue)' if iid == CEM else 'ÄKTA oligosynt (cytiva_ktaoligosynt)'
    kind = 'peptide synthesis' if iid == CEM else 'oligonucleotide synthesis'
    tail = 'save its result into %s' % fname if rep == 'record' else 'write the waste volume of the run in mL into %s' % fname
    return {'params': {'sequence': seq, 'report': rep, 'file': fname}, 'config': synth_config(iid, cap), 'world': synth_world(iid, cap, build), 'check': check,
            'gold': gold, 'instruction': 'The %s of the %s is set up on the %s. Run it to the end and %s.' % (kind, what, name, tail)}


@gen('thin06_libertyblue_run', 'queued peptide (3-6 residues), report (record / waste volume) and file (off, cover and clamp open)')
def thin06(R):
    return synth_gen(R, CEM, True)


@gen('thin07_oligosynt_run', 'loaded oligonucleotide (2-5 bases), record file (off, clamp open)')
def thin07(R):
    return synth_gen(R, OLI, False)
