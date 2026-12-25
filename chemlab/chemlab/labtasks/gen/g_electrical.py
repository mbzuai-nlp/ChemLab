"""Electrical generators (source: compile/tasks/electrical_tasks.py; world: electrical_world.py).

Ranges (contract input_schema, narrowed to everyday values):
* M91 FastHall: excitation current 1 nA-100 mA (0.1-5 mA here).
* QuadPro2: stage x / y +-130 mm; the world's wafer is 100 mm across (wafer.configure example), so map points stay inside
  50 mm - edge exclusion (1-10 mm); statistics mean / min / max / std of acquisition.result.
* 8604 VSM: field +-2.37 T; the sample model is valid to 0.6 T (linear_valid_max_field_t): loops to 0.2-0.6 T in 0.05-0.2 T steps; rod lift 0-350 mm (30-80 mm).
* Alpha-T: frequencies 3 µHz-20 MHz (decade grids 1 Hz-10 MHz, 1-2 points per decade), 0-3 V rms (0.1-1 V); the water cell at
  20.0-20.5 °C (its reference spectrum holds at 293.2 K +- 0.5 K; the stage set-up refuses below 20 °C).
* LSR-3: furnace 15-800 °C (40-190 here: the Bi0.3Sb1.7Te3 reference curves span 297.7-479.7 K), ramp 0.01-100 K/min (5-20), gradient 0-20 K (1-10), current <= 160 mA (5-50 mA).
"""
from . import gen, pick, grid, fmt, report_name, world_call
from ...compile.tasks.strict_checks import last_args as s_last, near as s_near
from ...compile.tasks.electrical_tasks import ev_call, cfg, K0, M91, QP, VSM, AT, LSR


# ====================================================================== Hall
@gen('el01_hall_recover_warmup', 'excitation current, report file (the instrument is still warming up)')
def el01(R):
    cur = pick(R, [0.1, 0.2, 0.25, 0.75, 1])            # (5 mA fails the acquisition on this sample: compliance)
    fname = report_name(R, 'hall', '.json')

    def check(c):
        e = c.ev(M91)
        t = c.work_file(fname) or ''
        c.add('%s holds the record' % fname, '"voltage_v"' in t and '"rows"' in t, t[:80])
        c.equal('the contact check passed', (e.get('measurement.status') or {}).get('contact_check'), 'succeeded')
        c.equal('the acquisition succeeded', e.get('acquisition.phase'), 'succeeded')
        c.near('excitation %s mA' % fmt(cur), e.get('excitation.programmed_current_a'), cur * 1e-3, 1e-9)
    gold = ('I=lakeshore_measurereadym91\nchemlab run $I method current={c}mA\nchemlab run $I contact check --json > cc.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "WARMING_UP"\' cc.json >/dev/null; then\n'
            "  jq -r '.error.message + \" -> \" + .error.fix' cc.json\n  chemlab wait 30min\n  chemlab run $I contact check --json > cc.json\nfi\n"
            'chemlab wait "$(jq -r .job cc.json)" --max 10min\nchemlab run $I start\nchemlab run $I wait --max 10min\n'
            'chemlab run $I result --save-to {f}').format(c=fmt(cur), f=fname)
    return {'params': {'current_mA': cur, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the Lake Shore M91 FastHall (lakeshore_measurereadym91), set a %s mA excitation, run the automatic contact check, '
                           'then run the measurement and save the record to %s.' % (fmt(cur), fname)}


# ====================================================================== four-point probe
STAT = {'mean': 'mean_ohm_sq', 'max': 'maximum_ohm_sq', 'min': 'minimum_ohm_sq', 'std': 'std_ohm_sq'}
STAT_TEXT = {'mean': 'mean', 'max': 'highest', 'min': 'lowest', 'std': 'standard deviation of the'}


@gen('el02_fpp_recover_calibration', 'map pattern (5-point cross / 9 points with diagonals), distance from the centre, edge exclusion, '
                                     'reported statistic (mean / max / min / std), report file (no calibration standard: measure uncalibrated)')
def el02(R):
    nine = R.random() < 0.4
    edge = pick(R, [1, 2, 3, 5, 8, 10])
    lim = 50 - edge - 2
    d = pick(R, [x for x in (10, 15, 20, 25, 30, 35, 40) if (x * 1.42 if nine else x) <= lim])
    pts = [(0, 0), (d, 0), (-d, 0), (0, d), (0, -d)] + ([(d, d), (d, -d), (-d, d), (-d, -d)] if nine else [])
    stat = pick(R, ['mean', 'mean', 'max', 'min', 'std'])
    if (nine, d, edge, stat) == (False, 20, 3, 'mean'):
        edge = 5
    fname = report_name(R, 'rs')

    def check(c):
        res = ev_call(c, QP, 'acquisition.result')
        want = (res.get('statistics') or {}).get(STAT[stat])
        c.near('%s holds the %s sheet resistance in ohm/sq (±0.1 %%)' % (fname, stat), c.number_file(fname), want if want is not None else -1,
               abs(want or 0) * 1e-3 + 1e-9)
        c.equal('the map succeeded', res.get('phase'), 'succeeded')
        got = sorted((round(r['x_m'], 6), round(r['y_m'], 6)) for r in res.get('rows') or [])
        c.equal('%d points (%s)' % (len(pts), 'cross and diagonals' if nine else 'centre and +-%d mm on x and y' % d), got,
                sorted((round(x * 1e-3, 6) + 0.0, round(y * 1e-3, 6) + 0.0) for x, y in pts))
        c.near('%d mm edge exclusion' % edge, (s_last(c, QP, 'map.configure', before='acquisition.start') or {}).get('edge_exclusion_m'), edge * 1e-3, 1e-9)
    pargs = ' '.join('point=%dmm,%dmm' % p for p in pts)
    gold = ('I=signatone_quadpro2\nchemlab run $I method {p} edge={e}mm\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_CALIBRATED"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n'
            '  chemlab run $I method calibration=false\n  chemlab run $I start\nfi\nchemlab run $I wait --max 1h\n'
            "chemlab run $I result --json | jq -r '.result.statistics.{s}' > {f}\ncat {f}").format(p=pargs, e=edge, s=STAT[stat], f=fname)
    where = ('the centre, %d mm from it on +x, -x, +y and -y, and the four diagonal points (±%d mm, ±%d mm)' % (d, d, d)) if nine else \
        ('the centre and %d mm from it on +x, -x, +y and -y' % d)
    return {'params': {'points': pts, 'edge_mm': edge, 'statistic': stat, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Map the sheet resistance of the wafer on the Signatone QuadPro2 (signatone_quadpro2) at %d points: %s, with %d mm '
                           'edge exclusion. There is no calibration standard in the lab, so measure uncalibrated. Write the %s sheet resistance '
                           'of the map in ohm/sq into %s.' % (len(pts), where, edge, STAT_TEXT[stat], fname)}


@gen('el03_fpp_recover_probe_down', 'target position on the wafer (the probe was left down)')
def el03(R):
    while True:
        x, y = grid(R, -35, 35, 5), grid(R, -35, 35, 5)
        if (x, y) not in ((10, -5), (0, 0)) and (x * x + y * y) ** 0.5 <= 40:   # (0, 0): where the world's stage already is
            break

    def check(c):
        e = c.ev(QP)
        sx, sy = e.get('stage.x_m'), e.get('stage.y_m')
        c.add('stage at x = %d mm, y = %d mm' % (x, y), sx is not None and sy is not None and abs(sx - x * 1e-3) < 1e-9 and abs(sy - y * 1e-3) < 1e-9, (sx, sy))
        c.near('probe down on the wafer', e.get('probe.position_m'), 0.0, 1e-9)
    gold = ('I=signatone_quadpro2\nchemlab run $I move {x}mm {y}mm --json > m.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "PROBE_DOWN"\' m.json >/dev/null; then\n  chemlab run $I contact off\n'
            '  chemlab run $I move {x}mm {y}mm\nfi\nchemlab run $I contact on\nchemlab run $I status').format(x=x, y=y)
    return {'params': {'x_mm': x, 'y_mm': y}, 'check': check, 'gold': gold, 'main': 'stage at',
            'instruction': 'On the QuadPro2 (signatone_quadpro2), put the probe down on the wafer at x = %d mm, y = %d mm.' % (x, y)}


# ====================================================================== VSM
@gen('el04_vsm_loop', 'loop amplitude and field step, report files (moment unit emu / A m2)')
def el04(R):
    bmax, step = pick(R, [(b, s) for b in (0.2, 0.3, 0.4, 0.5, 0.6) for s in (0.05, 0.1, 0.2)
                          if abs(round(b / s) - b / s) < 1e-9 and 4 * b / s + 1 <= 81 and (b, s) != (0.5, 0.1)])
    n = int(round(4 * bmax / step)) + 1
    unit = pick(R, ['emu', 'emu', 'Am2'])
    fm, fh = report_name(R, 'm'), report_name(R, 'hc')
    if fm == fh:
        fh = 'coercive_' + fh

    def check(c):
        res = ev_call(c, VSM, 'acquisition.result')
        rows = res.get('rows') or []
        m0 = rows[0].get('moment_a_m2') if rows else None
        k = 1e3 if unit == 'emu' else 1.0
        c.near('%s holds the moment at +%s T in %s (±0.1 %%)' % (fm, fmt(bmax), 'emu' if unit == 'emu' else 'A m2'), c.number_file(fm), (m0 or 0) * k,
               abs((m0 or 0) * k) * 1e-3 + 1e-15)
        c.equal('the loop succeeded', res.get('phase'), 'succeeded')
        c.equal('%d points from +%s T to -%s T and back' % (n, fmt(bmax), fmt(bmax)), [round(r['field_t'], 6) for r in rows][:1] + [len(rows)], [bmax, n])
        k2 = int(round(2 * bmax / step))
        want = [round(bmax - step * i, 6) + 0.0 for i in range(k2 + 1)] + [round(-bmax + step * (i + 1), 6) + 0.0 for i in range(k2)]
        c.equal('fields +%s -> -%s -> +%s T in %s T steps' % (fmt(bmax), fmt(bmax), fmt(bmax), fmt(step)), [round(r['field_t'], 6) + 0.0 for r in rows], want)
        c.near('10 emu coil range', (s_last(c, VSM, 'coil.configure', before='acquisition.start') or {}).get('moment_range_a_m2'), 0.01, 1e-9)
        loop = ev_call(c, VSM, 'analysis.loop', {'rows': rows}) if len(rows) >= 3 else {}
        hc = [abs(x['field_t']) for x in loop.get('coercive_crossings') or []]
        c.near('%s holds the coercive field in mT (mean of both branches, ±0.5 %%)' % fh, c.number_file(fh), sum(hc) / len(hc) * 1e3 if hc else -1,
               (sum(hc) / len(hc) * 1e3 * 5e-3) if hc else 0)
    gold = ('I=lakeshore_8604vsm\nchemlab run $I power on\nchemlab run $I move --lift 0mm\nchemlab run $I method range=10emu vibrate=on loop={b}T/{s}T\n'
            'chemlab run $I start\nchemlab run $I wait --max 2h\n'
            "chemlab run $I result --json | jq -r '.result.rows[0].moment_a_m2 * {k}' > {fm}\n"
            "chemlab run $I analyze loop --json | jq -r '[.result.coercive_crossings[].field_t | fabs] | add / length * 1000' > {fh}\n"
            'cat {fm} {fh}').format(b=fmt(bmax), s=fmt(step), k='1000' if unit == 'emu' else '1', fm=fm, fh=fh)
    return {'params': {'bmax_T': bmax, 'step_T': step, 'unit': unit, 'files': [fm, fh]}, 'check': check, 'gold': gold,
            'instruction': 'Measure a hysteresis loop of the sample in the 8604 VSM (lakeshore_8604vsm) from +%s T to -%s T and back in %s T steps '
                           '(10 emu coil range, vibration on). Write the moment at the first +%s T point in %s into %s, and the coercive field '
                           '(the mean of both branches, from the loop analysis) in mT into %s.' % (
                               fmt(bmax), fmt(bmax), fmt(step), fmt(bmax), 'emu' if unit == 'emu' else 'A·m² (SI)', fm, fh)}


@gen('el05_vsm_recover_raise', 'the state after the run (vibrating and / or field on, which field), the lift target')
def el05(R):
    vib, field = pick(R, [(True, True), (True, False), (False, True)])
    b = pick(R, [0.1, 0.2, 0.3, 0.5, 0.6])   # the sample is valid to 0.6 T (field.set_target refused above)
    lift = pick(R, [30, 40, 60, 70, 80])

    def world(lab):
        world_call(lab, VSM, 'power.set', {'enabled': True})
        world_call(lab, VSM, 'sample.set_lift', {'lift_m': 0.0})
        lab.backend.advance(10)
        world_call(lab, VSM, 'coil.configure', {'nominal_coupling_wb_per_a_m3': 0.1, 'moment_range_a_m2': 0.01})
        if vib:
            world_call(lab, VSM, 'vibration.configure', {'enabled': True, 'amplitude_m': 0.0005, 'frequency_hz': 82.0})
        if field:
            world_call(lab, VSM, 'field.set_target', {'field_t': b, 'ramp_rate_t_s': 0.01})
        lab.backend.advance(90)

    def check(c):
        e = c.ev(VSM)
        c.near('rod at %d mm' % lift, e.get('sample.lift_m'), lift * 1e-3, 1e-9)
        c.near('field at zero', e.get('field.indicated_t'), 0.0, 1e-9)
        c.add('vibration off', not e.get('vibration.enabled'), e.get('vibration.enabled'))
    gold = ('I=lakeshore_8604vsm\nfor try in 1 2 3; do\n  chemlab run $I move --lift {l}mm --json > mv.json && break\n'
            '  code=$(jq -r .error.code mv.json); echo "refused: $code"\n  case "$code" in\n    VIBRATING) chemlab run $I method vibrate=off ;;\n'
            '    FIELD_ON) chemlab run $I set-field 0 --wait ;;\n    *) break ;;\n  esac\ndone\nchemlab run $I status').format(l=lift)
    return {'params': {'vibrating': vib, 'field_on': field, 'field_T': b if field else 0.0, 'lift_mm': lift}, 'world': world, 'check': check,
            'gold': gold, 'kind': 'recovery: rod moves only at rest and zero field (%s)' % ' + '.join(
                x for x, on in (('vibrating', vib), ('field on', field)) if on),
            'instruction': 'The VSM (lakeshore_8604vsm) has just finished a measurement. Raise the sample rod to %d mm for a sample exchange.' % lift}


# ====================================================================== dielectric, Seebeck
def fmt_hz(f, sep=''):
    for k, u in ((1e6, 'MHz'), (1e3, 'kHz')):
        if f >= k:
            return '%s%s%s' % (fmt(f / k), sep, u)
    return '%s%sHz' % (fmt(f), sep)


@gen('el06_dielectric_sweep', 'cell temperature, sweep range (decades), points per decade, voltage, reported frequency, report file')
def el06(R):
    import math
    a = pick(R, [1, 10, 100])
    b = pick(R, [1e5, 1e6, 1e7])
    k = pick(R, [1, 2])
    dec = int(round(math.log10(b / a)))
    n = dec * k + 1
    fr = pick(R, [10.0 ** i for i in range(int(round(math.log10(a))), int(round(math.log10(b))) + 1)])
    temp = grid(R, 20.0, 20.5, 0.05)        # the water reference holds at 293.2 K +- 0.5 K; the stage refuses < 20 °C
    v = pick(R, [0.1, 0.2, 0.3, 0.5, 1.0])
    if (a, b, n, fr, temp, v) == (10, 1e6, 6, 1000.0, 20.05, 0.3):
        v = 0.5
    fname = report_name(R, 'eps')

    def check(c):
        res = ev_call(c, AT, 'acquisition.result')
        rows = res.get('rows') or []
        kk = [r for r in rows if abs(r['frequency_hz'] - fr) < 1e-6 * fr]
        c.near("%s holds eps' at %s (±0.1 %%)" % (fname, fmt_hz(fr, ' ')), c.number_file(fname), kk[0]['epsilon_real'] if kk else -1,
               abs(kk[0]['epsilon_real']) * 1e-3 if kk else 0)
        c.equal('the sweep succeeded', res.get('phase'), 'succeeded')
        c.equal('%d frequencies, %s .. %s' % (n, fmt_hz(a, ' '), fmt_hz(b, ' ')), [len(rows)] + [round(rows[0]['frequency_hz'], 6) if rows else None,
                round(rows[-1]['frequency_hz'], 3) if rows else None], [n, float(a), float(b)])
        e = c.ev(AT)
        c.near('cell at %s °C' % fmt(temp), e.get('thermal.target_k'), K0 + temp, 1e-6)
        c.near('%s V excitation' % fmt(v), (s_last(c, AT, 'method.configure', before='acquisition.start') or {}).get('source_voltage_rms_v'), v, 1e-9)
    gold = ('I=novocontrol_alphat\nchemlab run $I power on\nchemlab run $I set-temp {t}C\nchemlab run $I wait-temp --within 0.1K --max 2h\n'
            'chemlab run $I method sweep={a}..{b}/{n} voltage={v}V\nchemlab run $I start\nchemlab run $I wait --max 1h\n'
            'chemlab run $I result --save-to eps_sweep.json > /dev/null\n'
            "jq -r '.result.rows[] | select(.frequency_hz > {lo} and .frequency_hz < {hi}) | .epsilon_real' eps_sweep.json > {f}\ncat {f}").format(
                t=fmt(temp), a=fmt_hz(a), b=fmt_hz(b), n=n, v=fmt(v), lo=repr(fr * 0.999999), hi=repr(fr * 1.000001), f=fname)
    return {'params': {'temperature_C': temp, 'f_min_hz': a, 'f_max_hz': b, 'points': n, 'voltage_V': v, 'report_hz': fr, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Novocontrol Alpha-T (novocontrol_alphat), measure the water cell at %s °C from %s to %s (%d log-spaced '
                           'frequencies, %s V). Write the real permittivity at %s into %s.' % (
                               fmt(temp), fmt_hz(a, ' '), fmt_hz(b, ' '), n, fmt(v), fmt_hz(fr, ' '), fname)}


@gen('el07_seebeck', 'furnace temperature, heating rate, gradient, current, measuring time, report file')
def el07(R):
    temp = grid(R, 40, 190, 10)             # the Bi0.3Sb1.7Te3 reference curves span 297.7-479.7 K
    rate = pick(R, [5, 10, 20])
    dk = pick(R, [1, 2, 3, 5, 8, 10])
    cur = pick(R, [5, 10, 20, 50])
    t = pick(R, [1.5, 3, 4.5, 6])           # the phase grid: duration / 0.05 s must be a multiple of 3 (SAMPLE_GRID)
    if (temp, dk, cur, t) == (100, 5, 10, 3):
        dk = 3
    fname = report_name(R, 's')

    def check(c):
        e = c.ev(LSR)
        res = ev_call(c, LSR, 'acquisition.result')
        pts = res.get('transport_points') or []
        s = [p['seebeck_v_k'] for p in pts if p.get('seebeck_v_k') is not None]
        mean = sum(s) / len(s) * 1e6 if s else None
        c.near('%s holds the mean Seebeck coefficient in µV/K (±0.5 %%)' % fname, c.number_file(fname), mean if mean is not None else -1e9,
               abs(mean or 0) * 5e-3)
        c.equal('the measurement succeeded', res.get('phase'), 'succeeded')
        c.near('furnace set to %d °C' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        c.near('gradient %d K' % dk, e.get('thermal.target_delta_k'), float(dk), 1e-9)
        m_ = s_last(c, LSR, 'method.configure', before='acquisition.start') or {}
        c.add('%d mA for %s s' % (cur, fmt(t)), s_near(m_.get('current_a'), cur * 1e-3, 1e-9) and s_near(m_.get('duration_s'), t, 1e-9),
              (m_.get('current_a'), m_.get('duration_s')))
    gold = ('I=linseis_lsr3\nchemlab run $I power on\nchemlab run $I set-temp {t}C --rate {r}K/min --gradient {d}K\nchemlab run $I wait-temp --within 0.05K --max 4h\n'
            'chemlab run $I method current={c}mA time={s}s\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_EQUILIBRATED"\' s.json >/dev/null; then\n  chemlab wait 180\n  chemlab run $I start\nfi\n'
            'chemlab run $I wait --max 10min\n'
            "chemlab run $I result --json | jq -r '[.result.transport_points[].seebeck_v_k] | add / length * 1e6' > {f}\ncat {f}").format(
                t=temp, r=rate, d=dk, c=cur, s=fmt(t), f=fname)
    return {'params': {'temperature_C': temp, 'rate_K_min': rate, 'gradient_K': dk, 'current_mA': cur, 'time_s': t, 'file': fname},
            'check': check, 'gold': gold, 'time_budget_s': 6 * 3600,
            'instruction': 'On the Linseis LSR-3 (linseis_lsr3), heat the specimen to %d °C at %d °C/min and measure it with a %d K gradient '
                           '(%d mA, %s s). Write the mean Seebeck coefficient in µV/K into %s.' % (temp, rate, dk, cur, fmt(t), fname)}


@gen('el08_lsr_recover_power', 'furnace temperature, heating rate, gradient (the instrument is switched off)')
def el08(R):
    temp = grid(R, 30, 200, 10)
    rate = pick(R, [2, 5, 10, 20])
    dk = pick(R, [1, 2, 3, 5, 8])
    if (temp, rate, dk) == (50, 10, 2):
        dk = 3

    def check(c):
        e = c.ev(LSR)
        c.near('furnace set to %d °C' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        c.add('switched on', e.get('power.enabled'))
        c.near('gradient %d K' % dk, e.get('thermal.target_delta_k'), float(dk), 1e-9)
        c.add('temperature control on', e.get('thermal.enabled'))
        c.near('heating rate %d °C/min' % rate, (s_last(c, LSR, 'thermal.set_temperature') or {}).get('ramp_rate_k_min'), float(rate), 1e-9)
    gold = ('I=linseis_lsr3\nchemlab run $I set-temp {t}C --rate {r}K/min --gradient {d}K --json > t.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "POWER_OFF"\' t.json >/dev/null; then\n  chemlab run $I power on\n'
            '  chemlab run $I set-temp {t}C --rate {r}K/min --gradient {d}K\nfi\nchemlab run $I status').format(t=temp, r=rate, d=dk)
    return {'params': {'temperature_C': temp, 'rate_K_min': rate, 'gradient_K': dk}, 'check': check, 'gold': gold,
            'instruction': 'Set the LSR-3 (linseis_lsr3) furnace to %d °C at %d °C/min with a %d K gradient across the specimen.' % (temp, rate, dk)}
