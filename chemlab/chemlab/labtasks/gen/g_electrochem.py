"""Electrochem generators (source: compile/tasks/electrochem_tasks.py; world: electrochem_world.py).

Ranges (contract input_schema, narrowed to everyday values):
* Gamry Reference 620: the waveform is a list of points at one sample interval; CV windows that cross the world's Fe(III)/Fe(II)
  couple (1 mM Fe(III), SHE reference, E0 0.771 V; peaks ~0.742 / 0.800 V since fix round G): start 1.0-1.2 V, vertex 0.4-0.6 V
  (the old -0.4..0.9 V windows mostly gave a decaying current without peaks), 10-200 mV/s, 1-5 mV steps (<= 2001
  points); slot connection ids are free labels.
* CHI440C EQCM: constant current (2-50 µA here) for 1-10 s on the copper bath.
* CHI920D SECM: stage +-25 mm, z 0-50 mm; line scans of 3-9 points (10-20 µm steps) at 2-10 µm height, tip 0.3-0.7 V.
* WaveVortex 10: 0-8000 rpm (400-2500 here), recordings 0.01-600 s (2-10 s).
"""
from . import gen, pick, grid, fmt, report_name, world_call
from ...compile.tasks.strict_checks import near as s_near
from ...compile.tasks.checks_common import last_args, native_calls, text_has, used_job
from ...compile.tasks.electrochem_tasks import GAMRY, EQCM, SECM, RRDE, RPM
import json


# ====================================================================== Gamry
@gen('ec01_gamry_cv', 'electrode ids, CV window (start / vertex), scan rate, step, report file')
def ec01(R):
    while True:
        e1 = grid(R, 1.0, 1.2, 0.05)
        e2 = grid(R, 0.4, 0.6, 0.05)
        rate = pick(R, [10, 20, 50, 100, 200])
        step = pick(R, [1, 2, 5])
        n = int(round(2 * (e1 - e2) * 1000 / step)) + 1
        if e1 - e2 >= 0.4 - 1e-9 and n <= 2001 and (e1, e2, rate, step) != (1.1, 0.5, 100, 1):     # not the source task's scan
            break
    ids = {'working': pick(R, ['we_01', 'we_02', 'gc_disk', 'pt_we']), 'reference': pick(R, ['ref_01', 'agcl_1', 'sce_ref']),
           'counter': pick(R, ['ce_01', 'pt_wire', 'ce_02']), 'cell': 'cell_01'}
    fname = report_name(R, 'cv', '.json')
    dt = step / float(rate)

    def check(c):
        e = c.ev(GAMRY)
        t = c.work_file(fname)
        try:
            got = len(((json.loads(t) or {}).get('data') or {}).get('samples') or []) if t else 0
        except ValueError:
            got = 0
        c.equal('%s holds the %d recorded samples' % (fname, n), got, n)
        prog = e.get('waveform.program') or {}
        vals = prog.get('values') or []
        c.equal('waveform played to the end', e.get('waveform.status'), 'completed')
        c.add('cv from %s V to %s V and back' % (fmt(e1), fmt(e2)), bool(vals) and abs(vals[0] - e1) < 1e-9 and abs(min(vals) - e2) < 1e-9
              and abs(vals[-1] - e1) < 1e-9, (vals[:2], min(vals) if vals else None, vals[-1:]))
        c.near('%d mV steps at %d mV/s (%s ms per point)' % (step, rate, fmt(dt * 1000)), prog.get('sample_interval_s'), dt, 1e-9)
        c.equal('%d points played' % n, e.get('waveform.sample_count'), n)
        for port, k in (('working_electrode', 'working'), ('reference_electrode', 'reference'), ('counter_electrode', 'counter')):
            c.equal('%s = %s' % (port, ids[k]), e.get('slot.%s.connection_id' % port), ids[k])
        used_job(c, GAMRY)
    gold = ('chemlab run gamry_reference620 power on\n'
            'chemlab run gamry_reference620 connect working={w} reference={r} counter={c} cell=cell_01\n'
            'chemlab run gamry_reference620 technique cv --from {a}V --to {b}V --rate {rate}mV/s --step {s}mV\n'
            'job=$(chemlab run gamry_reference620 start --json | jq -r .job)\nchemlab wait "$job" --max 30min\n'
            'chemlab run gamry_reference620 data --save-to {f}').format(w=ids['working'], r=ids['reference'], c=ids['counter'], a=fmt(e1), b=fmt(e2),
                                                                        rate=rate, s=step, f=fname)
    return {'params': {'electrodes': ids, 'start_V': e1, 'vertex_V': e2, 'rate_mV_s': rate, 'step_mV': step, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Gamry Reference 620 (gamry_reference620), connect working electrode %s, reference %s, counter %s and cell '
                           'cell_01, run one cyclic voltammogram from %s V to %s V and back at %d mV/s in %d mV steps, and save the recorded '
                           'series into %s.' % (ids['working'], ids['reference'], ids['counter'], fmt(e1), fmt(e2), rate, step, fname)}


@gen('ec02_recover_gamry_connections', 'which electrodes are still unregistered, their ids, the prepared potential step, report file')
def ec02(R):
    ids = {'working_electrode': pick(R, ['we_01', 'we_02', 'gc_disk']), 'reference_electrode': pick(R, ['ref_01', 'agcl_1', 'sce_ref']),
           'counter_electrode': pick(R, ['ce_01', 'pt_wire', 'ce_02'])}
    missing = pick(R, [['working_electrode', 'reference_electrode', 'counter_electrode'], ['reference_electrode', 'counter_electrode'],
                       ['working_electrode', 'counter_electrode'], ['working_electrode']])
    v = grid(R, 0.2, 0.8, 0.1)
    npts = pick(R, [10, 20, 30, 50])
    fname = report_name(R, 'why')
    names = {'working_electrode': 'working', 'reference_electrode': 'reference', 'counter_electrode': 'counter'}

    def world(lab):
        world_call(lab, GAMRY, 'power.set', {'enabled': True})
        world_call(lab, GAMRY, 'slot.set_connection', {'port_id': 'cell', 'connection_id': 'cell_01'})
        for p, i in ids.items():
            if p not in missing:
                world_call(lab, GAMRY, 'slot.set_connection', {'port_id': p, 'connection_id': i})
        world_call(lab, GAMRY, 'electrochem.configure_waveform', {'program': {'mode': 'potential', 'sample_interval_s': 0.1, 'values': [v] * npts}})

    def check(c):
        e = c.ev(GAMRY)
        c.equal('waveform played to the end', e.get('waveform.status'), 'completed')
        for port, ident in ids.items():
            c.equal('%s = %s' % (port, ident), e.get('slot.%s.connection_id' % port), ident)
        text_has(c, '%s names the refusal (NOT_CONNECTED)' % fname, fname, 'NOT_CONNECTED')
        c.equal('the prepared %d-point step was played' % npts, e.get('waveform.sample_count'), npts)
    conn = ' '.join('%s=%s' % (names[p], ids[p]) for p in ('working_electrode', 'reference_electrode', 'counter_electrode') if p in missing)
    gold = ('chemlab run gamry_reference620 start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.message' s.json | tee {f}\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_CONNECTED"\' s.json >/dev/null; then\n  chemlab run gamry_reference620 status\n'
            '  chemlab run gamry_reference620 connect {conn}\n  chemlab run gamry_reference620 start --json > s.json\nfi\n'
            'chemlab wait "$(jq -r .job s.json)" --max 10min\nchemlab run gamry_reference620 status').format(f=fname, conn=conn)
    return {'params': {'electrodes': ids, 'missing': missing, 'step_V': v, 'points': npts, 'file': fname}, 'world': world, 'check': check,
            'gold': gold, 'main': 'waveform played',
            'instruction': 'A colleague prepared a potential step on the Gamry Reference 620 (gamry_reference620). Start it and wait for it to '
                           'finish. If it refuses, write the error code and message into %s and fix it; the electrodes on the cell are %s '
                           '(working), %s (reference) and %s (counter).' % (fname, ids['working_electrode'], ids['reference_electrode'],
                                                                           ids['counter_electrode'])}


# ====================================================================== EQCM
@gen('ec03_eqcm_plating', 'plating current, time, report unit (µg / ng) and file')
def ec03(R):
    cur = pick(R, [2, 5, 10, 20, 50])
    t = pick(R, [1, 2, 3, 5, 10])
    if (cur, t) == (10, 2):
        t = 5
    elif (cur, t) == (20, 3):          # the source task's (20 µA / 3 s; was 10 µA / 2 s, the help example)
        t = 5
    unit = pick(R, ['ug', 'ug', 'ng'])
    fname = report_name(R, 'mass')
    k = 1e9 if unit == 'ug' else 1e12

    def check(c):
        e = c.ev(EQCM)
        dm = e.get('mass.inferred_delta_kg')
        c.near('%s reports the gain in %s' % (fname, 'µg' if unit == 'ug' else 'ng'), c.number_file(fname), (dm or 0) * k, 1e-4 * (k / 1e9))
        m = last_args(c, EQCM, 'method.configure') or {}
        c.equal('constant-current technique', m.get('mode'), 'current')
        c.add('%d µA for %d s' % (cur, t), [(round((s.get('current_a') or 0) * 1e6, 6), s.get('duration_s')) for s in m.get('steps') or []]
              == [(float(cur), float(t))], m.get('steps'))
        c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
        c.add('film grew (inferred mass gain)', isinstance(dm, float) and dm > 0, dm)
        c.add('the baseline was zeroed before the run', bool(native_calls(c, EQCM, 'baseline.zero')))
    gold = ('chemlab run ch_chi440c power on\nchemlab wait 5\nchemlab run ch_chi440c zero\nchemlab run ch_chi440c technique cp --current {c}uA --time {t}s\n'
            'job=$(chemlab run ch_chi440c start --json | jq -r .job)\nchemlab wait "$job" --max 10min\n'
            "chemlab run ch_chi440c status --json | jq -r '.state[\"mass change\"] * {k}' > {f}\ncat {f}").format(
                c=cur, t=t, k='1000000000' if unit == 'ug' else '1000000000000', f=fname)
    return {'params': {'current_uA': cur, 'time_s': t, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the CHI440C EQCM (ch_chi440c) with the copper bath, switch on, zero the frequency baseline once the crystal reading '
                           'is valid, plate at a constant %d µA for %d s, and write the inferred mass gain of the film in %s into %s.' % (
                               cur, t, 'µg' if unit == 'ug' else 'ng', fname)}


# ====================================================================== SECM
@gen('ec04_secm_line', 'scan axis (x / y), half-length and step (3-9 points), height, tip potential, parking height, report file')
def ec04(R):
    axis = pick(R, ['x', 'y'])
    half, step = pick(R, [(h, s) for h in (20, 30, 40, 60, 80) for s in (10, 20) if h % s == 0 and 2 * h // s + 1 <= 9])
    h = pick(R, [2, 3, 5, 8, 10])
    tip = pick(R, [0.3, 0.4, 0.5, 0.6, 0.7])
    park = pick(R, [0.5, 1, 2])
    pts = [(-half + i * step) for i in range(2 * half // step + 1)]
    n = len(pts)
    if (axis, half, step, h, tip) in (('x', 40, 20, 5, 0.5), ('x', 60, 20, 8, 0.6)):     # the source task's
        h = 3
    fname = report_name(R, 'points')

    def check(c):
        e = c.ev(SECM)
        c.near('%s reports %d' % (fname, n), c.number_file(fname), n, 0)
        m = last_args(c, SECM, 'method.configure') or {}
        c.equal('constant-height line scan', m.get('mode'), 'constant_height')
        c.equal('%d path points' % n, len(m.get('path') or []), n)
        c.near('tip at %s V' % fmt(tip), m.get('tip_potential_v'), tip, 1e-12)
        c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
        c.near('probe parked at z %s mm afterwards' % fmt(park), e.get('stage.z_m'), park * 1e-3, 1e-8)
        got = [(round(p.get('x_m', 0) * 1e6, 3), round(p.get('y_m', 0) * 1e6, 3), round(p.get('z_m', 0) * 1e6, 3)) for p in m.get('path') or []]
        want = [((float(q) if axis == 'x' else 0.0), (float(q) if axis == 'y' else 0.0), float(h)) for q in pts]
        c.equal('path %s = %d..%d µm in %d µm steps at height %d µm' % (axis, -half, half, step, h), got, want)
        c.near('substrate at 0 V', m.get('substrate_potential_v'), 0.0, 1e-12)
        c.add('probe parked at x 0, y 0', s_near(e.get('stage.x_m'), 0.0, 1e-8) and s_near(e.get('stage.y_m'), 0.0, 1e-8), (e.get('stage.x_m'), e.get('stage.y_m')))
    path = ';'.join(('%dum,0um,%dum' % (p, h)) if axis == 'x' else ('0um,%dum,%dum' % (p, h)) for p in pts)
    gold = ("chemlab run ch_chi920d power on\nchemlab run ch_chi920d technique secm-line --path '{p}' --tip {t}V --substrate 0V\n"
            'job=$(chemlab run ch_chi920d start --json | jq -r .job)\nchemlab wait "$job" --max 30min\n'
            "chemlab run ch_chi920d status --json | jq -r '.state.points' > {f}\nchemlab run ch_chi920d move 0um 0um {z}mm\ncat {f}").format(
                p=path, t=fmt(tip), f=fname, z=fmt(park))
    other = 'y' if axis == 'x' else 'x'
    return {'params': {'axis': axis, 'half_um': half, 'step_um': step, 'height_um': h, 'tip_V': tip, 'park_mm': park, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the CHI920D SECM (ch_chi920d), scan the tip at constant height %d µm along %s = 0 from %s = -%d µm to %d µm in %d µm '
                           'steps with the tip at %s V and the substrate at 0 V. Write the number of recorded points into %s and afterwards park '
                           'the probe at x 0, y 0, z %s mm.' % (h, other, axis, half, half, step, fmt(tip), fname, fmt(park))}


# ====================================================================== RRDE
@gen('ec05_rrde_record', 'rotation speed, recording time, reported current (disk / ring), report file')
def ec05(R):
    rpm = pick(R, [400, 625, 900, 1225, 1600, 2025, 2500])
    t = pick(R, [2, 3, 5, 8, 10])
    which = pick(R, ['disk', 'disk', 'ring'])
    if (rpm, t, which) == (1600, 5, 'disk'):
        t = 8
    fname = report_name(R, which)

    def check(c):
        e = c.ev(RRDE)
        d = e.get('%s.current_a' % which)
        c.near('%s reports the %s current in µA' % (fname, which), c.number_file(fname), (d or 0) * 1e6, 0.01)
        c.near('rotation %d rpm' % rpm, e.get('speed.target_rad_s'), rpm * RPM, 1e-6)
        c.equal('recording succeeded', e.get('acquisition.phase'), 'succeeded')
        if which == 'disk':
            c.add('a cathodic (negative) disk current for oxygen reduction', isinstance(d, float) and d < 0, d)
        c.near('recorded for %d s' % t, e.get('acquisition.elapsed_s'), float(t), 0.05)
    gold = ('chemlab run pine_wavevortex10 power on\nchemlab run pine_wavevortex10 rotate {r}rpm\nchemlab wait 3\n'
            'job=$(chemlab run pine_wavevortex10 start --time {t}s --json | jq -r .job)\nchemlab wait "$job" --max 5min\n'
            "chemlab run pine_wavevortex10 status --json | jq -r '.state.{w} * 1000000' > {f}\ncat {f}").format(r=rpm, t=t, w=which, f=fname)
    return {'params': {'rpm': rpm, 'time_s': t, 'current': which, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the Pine WaveVortex 10 rotator (pine_wavevortex10), rotate the ring-disk electrode at %d rpm, record the ring and '
                           'disk currents for %d s, and write the last %s current in µA into %s.' % (rpm, t, which, fname)}


@gen('ec06_recover_rrde_enclosure', 'the preset rotation speed, how far the window is open, recording time, report file')
def ec06(R):
    rpm = pick(R, [500, 800, 1000, 1200, 1500, 2000])
    lift = pick(R, [0.1, 0.2, 0.285])
    t = pick(R, [2, 4, 5, 8])
    if (rpm, t) == (1000, 3):
        t = 4
    fname = report_name(R, 'why')

    def world(lab):
        world_call(lab, RRDE, 'power.set', {'enabled': True})
        world_call(lab, RRDE, 'speed.set', {'angular_speed_rad_s': rpm * RPM})
        world_call(lab, RRDE, 'motor.run', {'enabled': True})
        lab.backend.advance(3)
        world_call(lab, RRDE, 'enclosure.set', {'lift_m': lift})
        lab.backend.advance(3)

    def check(c):
        e = c.ev(RRDE)
        c.equal('recording succeeded', e.get('acquisition.phase'), 'succeeded')
        c.add('enclosure closed', (e.get('enclosure.lift_m') or 0) == 0, e.get('enclosure.lift_m'))
        text_has(c, '%s names the refusal (ENCLOSURE_OPEN)' % fname, fname, 'ENCLOSURE_OPEN')
        c.near('rotating at the preset %d rpm' % rpm, e.get('speed.target_rad_s'), rpm * RPM, 1e-6)
        st = native_calls(c, RRDE, 'acquisition.start')
        c.add('a %d s recording' % t, any(abs((a or {}).get('duration_s', 0) - t) < 1e-9 for _, a, _ in st), [a for _, a, _ in st])
    gold = ('chemlab run pine_wavevortex10 start --time {t}s --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json | tee {f}\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "ENCLOSURE_OPEN"\' s.json >/dev/null; then\n  chemlab run pine_wavevortex10 close enclosure\n'
            '  chemlab wait 3\n  chemlab run pine_wavevortex10 start --time {t}s --json > s.json\nfi\n'
            'chemlab wait "$(jq -r .job s.json)" --max 5min').format(t=t, f=fname)
    return {'params': {'rpm': rpm, 'lift_m': lift, 'time_s': t, 'file': fname}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'The rotator (pine_wavevortex10) is set to %d rpm. Record the ring and disk currents for %d s. If it refuses, write the '
                           'error code and the fix into %s and fix it.' % (rpm, t, fname)}
