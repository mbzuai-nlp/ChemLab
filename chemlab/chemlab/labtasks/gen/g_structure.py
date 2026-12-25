"""Structure generators (source: compile/tasks/structure_tasks.py; world: structure_world.py).

Values (contract ranges, narrowed to what the samples and the runtimes support):
* MiniFlex 600: the two prepared holders (quartz: strongest line (101) at 26.64 deg 2theta, calcite: (104) at 29.4 deg, RRUFF / COD
  templates of the world); scan windows of 3-15 deg around the line, steps 0.01-0.1 deg, 0.2-2 s per step (at most ~1 h of scan);
  tube 20-40 kV / 10-15 mA (contract 20-40 kV, 2-15 mA; MiniFlex 600 = 600 W).
* XtaLAB Synergy-R: crystals of the runtime's substance list (sample.provide), pre-experiment frames of 0.5-5 s.
* SAXSpace: lysozyme solutions 2-10 mg/mL (the SASBDB SASDRM8 template the contract example uses, other concentrations),
  1-4 frames of 30-300 s.
* AXIS Supra+: holders H1-H3, survey plus 2-3 of the C 1s / O 1s / Si 2p regions, quantification over the measured core levels.
* alpha-SE: PMMA films of 60-250 nm on Si with 1.8 nm native oxide (contract example layer stack, other PMMA thickness),
  standard / long mode; thickness reported in nm or Angstrom.
"""
import copy
import itertools
import json
import math

from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, near as s_near
from ...compile.tasks.structure_tasks import (with_steps, op, ev_record, pattern_peak, MF, XT, SX, XPS, SE, DEG, MF_QUARTZ_IN, SX_PUMPED,
                                              world_config)

LINES = {'quartz_holder': 26.64, 'calcite_holder': 29.4}
TUBE = [(40, 15), (40, 10), (30, 15), (30, 10), (35, 12)]
CRYSTALS = ['aspirin', 'paracetamol', 'benzoic_acid', 'glycine', 'urea', 'sucrose', 'naphthalene', 'salicylic_acid', 'succinic_acid',
            'l_alanine', 'acetanilide', 'ibuprofen']


def ev(cap, args):
    return {'capability': cap, 'arguments': args, 'evaluator': True}


def crystal(sub):
    return {'sample_id': sub + '_01', 'substance_id': sub, 'size_m': [0.00015, 0.0001, 8e-05], 'mosaicity_rad': 0.008, 'seed': 11}


def edit(slug, fn):
    def cfg(c):
        c = world_config(c)
        for e in c['instruments']:
            if e['asset_type_id'].split('.', 1)[1] == slug:
                e['setup'] = fn(list(e.get('setup') or []))
        return c
    return cfg


def window(R, line):
    """A scan window around a line: start 2-8 deg below, stop 1.5-6 deg above (whole steps)."""
    step = pick(R, [0.01, 0.02, 0.02, 0.05, 0.1])
    lo = round(line - pick(R, [2, 3, 4, 5, 6, 8]))
    hi = round(line + pick(R, [2, 3, 4, 5, 6]))
    n = int(round((hi - lo) / step)) + 1
    t = pick(R, [0.2, 0.5, 1, 2])
    while n * t > 3000 and t > 0.2:
        t = {2: 1, 1: 0.5, 0.5: 0.2}[t]
    return lo, hi, step, n, t


@gen('st01_pxrd_quartz', 'holder (quartz / calcite), scan window, step, time per step, tube kV / mA, record file')
def st01(R):
    holder = pick(R, ['quartz_holder', 'quartz_holder', 'calcite_holder'])
    line = LINES[holder]
    lo, hi, step, n, t = window(R, line)
    if (holder, lo, hi, step) == ('quartz_holder', 20, 30, 0.05):
        step = 0.02
        n = int(round((hi - lo) / step)) + 1
    kv, ma = pick(R, TUBE)
    fname = report_name(R, 'xrd', '.json')

    def check(c):
        e = c.ev(MF)
        tx = c.work_file(fname)
        try:
            rec = json.loads(tx) if tx else {}
        except ValueError:
            rec = {}
        pts = ((rec.get('result') or {}).get('samples')) or []
        c.equal('%s holds the %d measured points' % (fname, n), len(pts), n)
        c.equal('%s in the sample slot' % holder, e.get('slot.sample.connection_id'), holder)
        c.equal('scan completed', e.get('scan.status'), 'completed')
        c.near('scan from %s deg' % fmt(lo), e.get('scan.start_rad'), lo * DEG, 1e-6)
        c.near('scan to %s deg' % fmt(hi), e.get('scan.stop_rad'), hi * DEG, 1e-6)
        c.near('%s deg steps' % fmt(step), e.get('scan.step_rad'), step * DEG, 1e-9)
        c.near('%s s per step' % fmt(t), e.get('scan.integration_time_s'), float(t), 1e-9)
        c.equal('tube %d kV / %d mA' % (kv, ma), (round((e.get('xray.voltage_v') or 0) / 1000), round((e.get('xray.current_a') or 0) * 1000)), (kv, ma))
        c.add('%s deg steps, %s s per step' % (fmt(step), fmt(t)), s_near(e.get('scan.step_rad'), step * DEG, 1e-9) and s_near(e.get('scan.integration_time_s'), float(t), 1e-9),
              (e.get('scan.step_rad'), e.get('scan.integration_time_s')))
        peak = pattern_peak(pts)
        c.add('the strongest line near %s deg' % fmt(line), peak is not None and abs(peak - line) < 0.3, peak)
    gold = ('M=rigaku_miniflex600_external_cooling\nchemlab run $M load {h}\nchemlab run $M source on --kv {kv}kV --ma {ma}mA\n'
            'chemlab run $M scan from={a}deg to={b}deg step={s}deg time={t}s --wait --max 2h\nchemlab run $M result --save-to {f}').format(
                h=holder, kv=kv, ma=ma, a=fmt(lo), b=fmt(hi), s=fmt(step), t=fmt(t), f=fname)
    return {'params': {'holder': holder, 'from_deg': lo, 'to_deg': hi, 'step_deg': step, 'time_s': t, 'kV': kv, 'mA': ma, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'Record a powder pattern of the %s sample holder (%s) on the MiniFlex (rigaku_miniflex600_external_cooling) from %s to %s deg '
                           '2theta in %s deg steps, %s s per step, at %d kV / %d mA, and save the pattern as %s.' % (
                               holder.split('_')[0], holder, fmt(lo), fmt(hi), fmt(step), fmt(t), kv, ma, fname)}


@gen('st02_pxrd_recover', 'which holder is in the slot and which one to scan, window, step, time, tube (slot occupied, tube not set)')
def st02(R):
    want = pick(R, ['calcite_holder', 'calcite_holder', 'quartz_holder'])
    other = 'quartz_holder' if want == 'calcite_holder' else 'calcite_holder'
    line = LINES[want]
    lo = round(line - pick(R, [1, 1.5, 2, 3]), 1)
    hi = round(line + pick(R, [0.6, 1, 1.5, 2]), 1)
    step = pick(R, [0.01, 0.02, 0.05])
    while abs((hi - lo) / step - round((hi - lo) / step)) > 1e-6:
        hi = round(hi + 0.1, 1)
    t = pick(R, [0.5, 1, 2])
    kv, ma = pick(R, TUBE)
    if (want, lo, hi, step, t, kv, ma) == ('calcite_holder', 28, 30, 0.02, 1, 40, 15):
        t = 2
    elif (want, lo, hi, step, t, kv, ma) == ('calcite_holder', 28.4, 30.9, 0.05, 1, 30, 10):     # the source task's
        t = 2
    steps = [op('access.set_door_angle', {'angle_rad': 1.5}), op('slot.set_sample', {'connection_id': other}), op('access.set_door_angle', {'angle_rad': 0.0})]

    def check(c):
        e = c.ev(MF)
        peak = pattern_peak(e.get('measurement.pattern'))
        c.add('the %s line near %s deg was measured' % (want.split('_')[0], fmt(line)), peak is not None and abs(peak - line) < 0.3, peak)
        c.add('%s deg steps, %s s per step' % (fmt(step), fmt(t)), s_near(e.get('scan.step_rad'), step * DEG, 1e-9) and s_near(e.get('scan.integration_time_s'), float(t), 1e-9),
              (e.get('scan.step_rad'), e.get('scan.integration_time_s')))
        c.equal('%s in the sample slot' % want, e.get('slot.sample.connection_id'), want)
        c.equal('scan completed', e.get('scan.status'), 'completed')
        c.near('scan from %s deg' % fmt(lo), e.get('scan.start_rad'), lo * DEG, 1e-6)
        c.near('scan to %s deg' % fmt(hi), e.get('scan.stop_rad'), hi * DEG, 1e-6)
        c.near('%s deg steps' % fmt(step), e.get('scan.step_rad'), step * DEG, 1e-9)
        c.near('%s s per step' % fmt(t), e.get('scan.integration_time_s'), float(t), 1e-9)
        c.equal('tube %d kV / %d mA' % (kv, ma), (round((e.get('xray.voltage_v') or 0) / 1000), round((e.get('xray.current_a') or 0) * 1000)), (kv, ma))
    sc = 'scan from={a}deg to={b}deg step={s}deg time={t}s --wait --max 1h'.format(a=fmt(lo), b=fmt(hi), s=fmt(step), t=fmt(t))
    gold = ('M=rigaku_miniflex600_external_cooling\nchemlab run $M load {w} --json > l.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "OCCUPIED"\' l.json >/dev/null; then\n  jq -r .error.fix l.json\n  chemlab run $M unload\n'
            '  chemlab run $M load {w}\nfi\nchemlab run $M {sc} --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "SOURCE_NOT_SET"\' s.json >/dev/null; then\n  jq -r .error.fix s.json\n'
            '  chemlab run $M source on --kv {kv}kV --ma {ma}mA\n  chemlab run $M {sc}\nfi').format(w=want, sc=sc, kv=kv, ma=ma)
    return {'params': {'scan': want, 'in_slot': other, 'from_deg': lo, 'to_deg': hi, 'step_deg': step, 'time_s': t, 'kV': kv, 'mA': ma},
            'config': with_steps(MF, steps), 'check': check, 'gold': gold,
            'instruction': 'Scan the %s sample holder (%s) on the MiniFlex (rigaku_miniflex600_external_cooling) from %s to %s deg 2theta in %s deg steps, '
                           '%s s per step, at %d kV / %d mA.' % (want.split('_')[0], want, fmt(lo), fmt(hi), fmt(step), fmt(t), kv, ma)}


_EV_SEQ = itertools.count(1)      # one sequence per process: a provisional check (peek) must not reuse a final check's ids


def ev_rec(c, iid, cap, args):
    """An evaluator call with its own request id (ev_record reuses one id per capability: a second call replays the first reply)."""
    r = c.lab.backend.evaluator_invoke(iid, cap, args, 'check-gen-%s-%s-%d' % (iid, cap, next(_EV_SEQ)))
    return r.get('result') if r.get('status') == 'succeeded' else None


def xt_rec(c, rid):
    """(record, analysis result) of an XtaLAB record, read by the evaluator."""
    r = ev_rec(c, XT, 'measurement.result', {'record_id': rid, 'max_values': 16}) if rid else None
    return (r or {}).get('record') or {}, ((r or {}).get('data') or {}).get('result') or {}


@gen('st03_scxrd_index', 'crystal (12 substances), pre-experiment exposure, report (record id / crystal system / cell volume)')
def st03(R):
    sub = pick(R, CRYSTALS)
    sid = sub + '_01'
    expo = pick(R, [0.5, 1, 2, 5])
    rep = pick(R, ['id', 'id', 'system', 'volume'])
    if (sub, expo, rep) == ('aspirin', 1, 'id'):
        expo = 2
    fname = report_name(R, {'id': 'index', 'system': 'system', 'volume': 'cell_volume'}[rep])

    def world(lab):
        if sub != 'aspirin':
            r = lab.backend.evaluator_invoke(XT, 'sample.provide', crystal(sub), 'gen-xt-provide')
            assert r.get('status') == 'succeeded', r

    def check(c):
        e = c.ev(XT)
        ids = (ev_rec(c, XT, 'records.list', {}) or {}).get('records') or []
        idx = sorted(i for i in ids if isinstance(i, str) and i.startswith('idx'))
        rec, res = xt_rec(c, idx[-1]) if idx else ({}, {})
        if rep == 'id':
            rid = (c.work_file(fname) or '').strip()
            r2, _ = xt_rec(c, rid)
            c.add('%s names a completed indexing record' % fname, rid.startswith('idx') and r2.get('kind') == 'indexing' and r2.get('status') == 'completed', rid)
        elif rep == 'system':
            got = (c.work_file(fname) or '').strip().lower()
            c.equal('%s = crystal system of the indexing' % fname, got, (res.get('crystal_system') or '?').lower())
        else:
            v = (res.get('cell') or {}).get('volume_m3')
            c.near('%s = cell volume of the indexing (Å^3, ±0.5 %%)' % fname, c.number_file(fname), v * 1e30 if v else -1, (v or 0) * 1e30 * 0.005 + 1e-9)
        c.add('an indexing run of %s completed' % sid, rec.get('status') == 'completed' and res.get('indexed') is True, rec.get('status'))
        pres = sorted(i for i in ids if isinstance(i, str) and i.startswith('pre'))
        pre, _ = xt_rec(c, pres[-1]) if pres else ({}, {})
        c.near('pre-experiment frames of %s s' % fmt(expo), (pre.get('meta') or {}).get('exposure_s'), float(expo), 1e-9)
        c.equal('crystal %s mounted' % sid, e.get('crystal.mounted_sample_id'), sid)
        c.equal('the X-rays are on', e.get('xray.state'), 'on')
    jq = {'id': '.result.record_id', 'system': '.result.crystal_system', 'volume': '.result.cell.volume_m3 * 1e30'}[rep]
    gold = ('X=rigaku_xtalabsynergy\nchemlab run $X load {s}\nchemlab run $X align --wait\nchemlab run $X source on --wait\n'
            'chemlab run $X scan exposure={e}s --wait --max 2h\nchemlab run $X analyze what=index --json | jq -r \'{q}\' > {f}; cat {f}').format(
                s=sid, e=fmt(expo), q=jq, f=fname)
    what = {'id': 'the record id of the indexing result', 'system': 'the crystal system it finds (e.g. monoclinic)',
            'volume': 'the unit-cell volume it finds in Å^3'}[rep]
    return {'params': {'crystal': sid, 'exposure_s': expo, 'report': rep, 'file': fname}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Mount the %s crystal (%s) on the XtaLAB Synergy (rigaku_xtalabsynergy), centre it, switch the X-rays on, run a pre-experiment '
                           'with %s s frames and index it. Write %s into %s.' % (sub.replace('_', ' '), sid, fmt(expo), what, fname)}


def lyso(conc):
    return {'sample_id': 'lysozyme_%s' % fmt(conc), 'form': 'solution', 'solvent': 'water', 'volume_m3': 2e-07, 'thickness_m': None,
            'components': [{'template_id': 'sasbdb_sasdrm8_lysozyme_c', 'concentration_kg_m3': float(conc), 'model_parameters': None}]}


def sx_with(conc, extra=()):
    def fn(setup):
        if conc != 5:
            setup = setup + [ev('sample.provide', lyso(conc))]
        return setup + list(extra)
    return edit(SX, fn)


@gen('st04_saxs_reduce', 'lysozyme concentration (2-10 mg/mL), exposure (30-300 s), frames (1-4)')
def st04(R):
    conc = pick(R, [2, 3, 5, 8, 10])
    sid = 'lysozyme_%s' % fmt(conc)
    expo = pick(R, [30, 60, 120, 180, 300])
    frames = pick(R, [1, 2, 3, 4])
    if (conc, expo, frames) == (5, 60, 2):
        frames = 3

    def check(c):
        e = c.ev(SX)
        lst = ev_record(c, SX, 'records.list', {}) or {}
        recs = lst.get('records') or []
        rec = ev_record(c, SX, 'acquisition.result', {'record_id': recs[-1]}) if recs else None
        c.add('an exposure of %s was recorded' % sid, bool(rec) and rec.get('sample_label') == sid, recs)
        c.equal('%s in the capillary' % sid, e.get('holder.sample_id'), sid)
        c.equal('%d frames' % frames, (rec or {}).get('frames'), frames)
        c.near('%d x %d s exposed' % (frames, expo), (rec or {}).get('exposure_s'), float(frames * expo), 1e-6)
        c.add('a reduced curve exists', bool(lst.get('reduced')), lst.get('reduced'))
        c.equal('in the 1 mm capillary', (rec or {}).get('holder'), 'capillary_1mm')
        red_ = s_calls(c, SX, 'data.reduce')
        c.near('reduced with 1 mm sample thickness', red_[-1][3].get('thickness_m') if red_ else None, 0.001, 1e-9)
    gold = ('S=antonpaar_saxspace\nchemlab run $S load {s} --holder capillary_1mm\nchemlab run $S vacuum on --wait\nchemlab run $S source on --wait\n'
            'chemlab run $S align --wait\nchemlab run $S scan exposure={e}s frames={n} --wait --max 2h\nchemlab run $S analyze thickness=1mm').format(
                s=sid, e=expo, n=frames)
    return {'params': {'sample': sid, 'exposure_s': expo, 'frames': frames}, 'config': sx_with(conc), 'check': check, 'gold': gold,
            'instruction': 'Measure the lysozyme solution %s (%s mg/mL) on the SAXSpace (antonpaar_saxspace) in a 1 mm capillary: evacuate, X-rays on, '
                           'auto-align, expose %d frame%s of %d s, then reduce the data with 1 mm sample thickness.' % (
                               sid, fmt(conc), frames, '' if frames == 1 else 's', expo)}


@gen('st05_saxs_recover_vacuum', 'lysozyme concentration, how long the chamber has been pumped (the chamber is under vacuum)')
def st05(R):
    conc = pick(R, [2, 3, 8, 10])   # not 5 mg/mL: the source's sample (its gold would fit)
    sid = 'lysozyme_%s' % fmt(conc)
    pumped = pick(R, [120, 300, 900, 1800])
    steps = [{'advance_s': 10.0}, op('vacuum.set_pump', {'on': True}), {'advance_s': float(pumped)}]

    def check(c):
        e = c.ev(SX)
        c.equal('%s in a capillary' % sid, e.get('holder.sample_id'), sid)
        c.equal('capillary holder', e.get('holder.type'), 'capillary_1mm')
        c.add('flight path evacuated again', bool(e.get('vacuum.ready')), e.get('vacuum.pressure_indicated_pa'))
    gold = ('S=antonpaar_saxspace\nchemlab run $S load {s} --json > l.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_VENTED"\' l.json >/dev/null; then\n  jq -r .error.fix l.json\n  chemlab run $S vacuum off --wait\n'
            '  chemlab run $S load {s}\nfi\nchemlab run $S vacuum on --wait').format(s=sid)
    return {'params': {'sample': sid, 'pumped_s': pumped}, 'config': sx_with(conc, steps), 'check': check, 'gold': gold,
            'instruction': 'Load %s in a 1 mm capillary into the SAXSpace (antonpaar_saxspace) and leave the flight path evacuated.' % sid}


@gen('st06_xps_quantify', 'holder (H1-H3), measured core levels (2-3 of C 1s / O 1s / Si 2p), quantified levels, report files')
def st06(R):
    holder = pick(R, ['H1', 'H2', 'H3'])
    lv = pick(R, [['C1s', 'Si2p'], ['O1s', 'Si2p'], ['C1s', 'O1s', 'Si2p'], ['C1s', 'O1s']])
    if holder == 'H1' and lv == ['C1s', 'Si2p']:
        holder = 'H2'
    q = lv if len(lv) == 2 or R.random() < 0.5 else lv[1:]
    elements = sorted({r[:-2] for r in q})
    f1, f2 = report_name(R, 'xps'), report_name(R, 'quant', '.json')

    def check(c):
        e = c.ev(XPS)
        rid = c.work_file(f1)
        rec = ev_record(c, XPS, 'acquisition.result', {'record_id': rid}) if rid else None
        names = [s.get('name') for s in (rec or {}).get('spectra') or []]
        c.add('%s names a completed spectrum record' % f1, bool(rec) and rec.get('status') == 'completed', rid)
        c.equal('holder %s on the analysis stage' % holder, e.get('stage.holder_id'), holder)
        c.add('survey, %s regions measured' % ', '.join(lv), {'survey'} | set(lv) <= set(names), names)
        qq = c.work_file(f2)
        try:
            rows = (json.loads(qq).get('result') or {}).get('results') if qq else None
        except ValueError:
            rows = None
        c.equal('%s holds a %s quantification' % (f2, ' / '.join(elements)), sorted({r.get('element') for r in rows or []}), elements)
    gold = ('K=kratos_axissupra\nchemlab run $K load sio2_on_si --holder {h} --wait --max 1h\nchemlab run $K source on --wait\nchemlab run $K align --wait\n'
            'chemlab run $K scan region=survey,{r} --wait --max 1h\nchemlab run $K result --json | jq -r .record_id > {f1}\n'
            'chemlab run $K analyze regions={q} --save-to {f2}').format(h=holder, r=','.join(lv), q=','.join(q), f1=f1, f2=f2)
    nice = {'C1s': 'C 1s', 'O1s': 'O 1s', 'Si2p': 'Si 2p'}
    return {'params': {'holder': holder, 'regions': lv, 'quantify': q, 'files': [f1, f2]}, 'check': check, 'gold': gold,
            'instruction': 'Load the SiO2-on-Si film (sio2_on_si) on holder %s into the AXIS Supra+ (kratos_axissupra), switch the X-ray source on, set the '
                           'height, acquire a survey plus %s regions, write the spectrum record id into %s, and save a quantification of %s as %s.' % (
                               holder, ' and '.join(nice[x] for x in lv), f1, ' and '.join(nice[x] for x in q), f2)}


def se_sample(d_nm):
    return {'sample_id': 'pmma_on_si', 'kind': 'film_stack', 'shape': 'disc', 'size_m': [0.0508, 0.0508], 'substrate_thickness_m': 0.000275,
            'substrate': {'library': 'si'}, 'layers': [{'material': {'library': 'pmma'}, 'thickness_m': d_nm * 1e-9, 'nonuniformity': 0.002},
                                                    {'material': {'library': 'sio2'}, 'thickness_m': 1.8e-09}], 'roughness_m': 0.0, 'backside': 'rough'}


@gen('st07_se_thickness', 'PMMA thickness of the wafer (60-250 nm), measurement mode, report unit (nm / Å) and file')
def st07(R):
    d = pick(R, [60, 80, 100, 120, 150, 180, 200, 250])
    mode = pick(R, ['standard', 'standard', 'long'])
    unit = pick(R, ['nm', 'nm', 'A'])
    fname = report_name(R, 'film')

    def fn(setup):
        out = []
        for st in setup:
            if st.get('capability') == 'sample.provide':
                st = dict(st, arguments=se_sample(d))
            out.append(st)
        return out

    def check(c):
        e = c.ev(SE)
        t = e.get('result.last_thickness_m')
        k = 1e9 if unit == 'nm' else 1e10
        got = c.number_file(fname)
        c.near('%s reports the fitted thickness in %s' % (fname, 'nm' if unit == 'nm' else 'Å'), got, (t or 0) * k, 0.5 * k / 1e9)
        c.add('a fit was done', isinstance(t, float), t)
        c.near('the film is about %s nm (PMMA %d nm + native oxide)' % (fmt(d + 1.8), d), (t or 0) * 1e9, d + 1.8, 4.0)
        ms_, fit_ = s_calls(c, SE, 'measure'), s_calls(c, SE, 'analysis.fit')     # (strict: the old check fell back to the asked mode itself)
        c.equal('measured in %s mode' % mode, ms_[-1][3].get('mode') if ms_ else None, mode)
        c.equal('Cauchy-on-Si model', fit_[-1][3].get('model_id') if fit_ else None, 'cauchy_on_si')
    gold = ("E=ja_alphase\nchemlab run $E load pmma_on_si\nchemlab run $E scan mode={m} --wait\nchemlab run $E analyze model=cauchy_on_si\n"
            "chemlab read $E result.last_thickness_m --json | jq -r '.observations[\"result.last_thickness_m\"].value * {k} * 100 | round / 100' > {f}; cat {f}").format(
                m=mode, k='1e9' if unit == 'nm' else '1e10', f=fname)
    return {'params': {'pmma_nm': d, 'mode': mode, 'unit': unit, 'file': fname}, 'config': edit(SE, fn), 'check': check, 'gold': gold,
            'instruction': 'Measure the PMMA-on-Si wafer (pmma_on_si) on the alpha-SE ellipsometer (ja_alphase) in %s mode, fit the Cauchy-on-Si model and '
                           'write the film thickness in %s into %s.' % (mode, 'nm' if unit == 'nm' else 'Ångström (Å)', fname)}


@gen('st08_scxrd_recover_source', 'mounted crystal, pre-experiment exposure (the X-rays are off)')
def st08(R):
    sub = pick(R, CRYSTALS)
    sid = sub + '_01'
    expo = pick(R, [0.5, 2, 3, 5])   # not 1 s: the source's exposure (its gold would fit whatever crystal is mounted)
    mounted = [op('door.open', {'door': 'left', 'angle_rad': 1.5}), op('motion_enable.hold', {'held': True}), op('goniometer.mount_position', {}),
               {'advance_s': 20.0}, op('crystal.mount', {'sample_id': sid}), {'advance_s': 10.0}, op('crystal.center', {}), {'advance_s': 100.0}]

    def fn(setup):
        return setup + ([] if sub == 'aspirin' else [ev('sample.provide', crystal(sub))]) + mounted

    def check(c):
        e = c.ev(XT)
        rid = e.get('result.last_record_id') or ''
        pre, _ = xt_rec(c, rid) if rid.startswith('pre') else ({}, {})
        c.add('a pre-experiment was recorded', rid.startswith('pre') and pre.get('status') == 'completed', rid)
        c.near('frames of %s s' % fmt(expo), (pre.get('meta') or {}).get('exposure_s'), float(expo), 1e-9)
        c.equal('crystal %s mounted' % sid, e.get('crystal.mounted_sample_id'), sid)
        c.equal('the X-rays are on', e.get('xray.state'), 'on')
    sc = 'scan exposure=%ss --wait --max 2h' % fmt(expo)
    gold = ('X=rigaku_xtalabsynergy\nchemlab run $X {sc} --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "SOURCE_NOT_READY"\' s.json >/dev/null; then\n  jq -r .error.fix s.json\n'
            '  chemlab run $X source on --wait\n  chemlab run $X {sc}\nfi').format(sc=sc)
    return {'params': {'crystal': sid, 'exposure_s': expo}, 'config': edit(XT, fn), 'check': check, 'gold': gold,
            'instruction': 'The %s crystal (%s) is mounted and centred on the XtaLAB Synergy (rigaku_xtalabsynergy). Run a pre-experiment with %s s frames.' % (
                sub.replace('_', ' '), sid, fmt(expo))}
