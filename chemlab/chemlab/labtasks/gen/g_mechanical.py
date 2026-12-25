"""Mechanical generators (source: compile/tasks/mechanical_tasks.py; world: mechanical_world.py).

Values (contract ranges, narrowed to the world's specimens):
* Shimadzu AGS-10kNXD: crosshead 0.5-5 mm/min, travel 3-5 mm (the world's steel specimen breaks inside 3 mm), modulus priors
  (cross-section 2-10 mm², gauge 25-80 mm) passed to the instrument's own analysis; force reported in N or kN.
* Anton Paar HIT 300: 2-5 mN indents (the specimen's reference load domain; 6 mN is refused, 1 mN gives too few points to fit), 2-3 positions 1-3 mm apart between 15 and 26 mm.
* RST 300: progressive scratches 0.5-2 N -> 30-50 N over 2-5 mm from x = 5-15 mm (the coating's critical load lies inside).
* TRB3: 1-10 N, 50-300 rpm, 30-120 s, track radius 4-12 mm.
* HIT5P: friction torque reported in N m or N mm; the Charpy energy in J or as impact strength (kJ/m²) for the stated notched
  cross-section (ISO 179-1: 10 mm x 8 mm remaining width; other bars of the same family 10 x 6 / 10 x 4 mm).
* Mflow: PBT at 250 °C / 2.16 kg (the world's charge; ISO 1133 condition for PBT); measuring windows inside 40 -> 10 mm.
* MCR 503: rotation at 10-1000 1/s for 2-10 s at 25 °C (the water reference temperature) on the 1 mm water gap; mPa s or Pa s.
* FT4: 1-7 measurement cycles; the flow energy of measurement traverse k.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from ...compile.tasks import mechanical_world as W
from ...compile.tasks.mechanical_tasks import ev_call, world, TRB_LID_CLOSED, TRB, RST, HIT, AGS, H5, MF, MCR, FT4


# ====================================================================== tensile
def tensile_rows(c):
    res = ev_call(c, AGS, 'acquisition.result') or {}
    return res, res.get('rows') or []


@gen('me01_tensile_peak', 'crosshead speed, travel limit, report unit (N / kN) and file')
def me01(R):
    sp = pick(R, [0.5, 1, 2, 3, 5])
    travel = pick(R, [3, 4, 5])
    tmax = int(travel / sp * 60) + 60
    unit = pick(R, ['N', 'N', 'kN'])
    if (sp, travel, unit) == (1, 3, 'N'):
        travel = 4
        tmax = int(travel / sp * 60) + 60
    fname = report_name(R, 'peak')
    k = 1.0 if unit == 'N' else 1e-3

    def check(c):
        res, rows = tensile_rows(c)
        peak = max((r['force_n'] for r in rows if r.get('force_n') is not None), default=None)
        c.near('%s = peak force in %s (±0.5 N)' % (fname, unit), c.number_file(fname), peak * k if peak is not None else -1, 0.5 * k)
        c.equal('test finished', res.get('phase'), 'succeeded')
        c.add('the specimen broke (run to fracture)', c.ev(AGS).get('sample.broken'), res.get('terminal_reason'))
        moving = [r for r in rows if r.get('kind') == 'sample' and r.get('crosshead_m', 0) > 1e-5]
        if len(moving) >= 2:
            a, b = moving[0], moving[-1]
            c.near('crosshead speed %s mm/min' % fmt(sp), (b['crosshead_m'] - a['crosshead_m']) / (b['time_s'] - a['time_s']) * 60e3, sp, 0.02 * sp)
        else:
            c.add('crosshead moved', False, len(moving))
        c.add('force zeroed before the test (zero offset taken)', abs(c.ev(AGS).get('calibration.force_zero_n') or 0) > 0, c.ev(AGS).get('calibration.force_zero_n'))
    jqf = '.summary["peak force"]' + ('' if unit == 'N' else ' / 1000')
    gold = ('chemlab run shimadzu_ags10knxd zero\nchemlab run shimadzu_ags10knxd method speed={s}mm/min target={t}mm time={m}s\n'
            'job=$(chemlab run shimadzu_ags10knxd start --json | jq -r .job)\nchemlab wait "$job" --max 20min\n'
            "chemlab run shimadzu_ags10knxd result --json | jq -r '{j}' > {f}\ncat {f}").format(s=fmt(sp), t=travel, m=tmax, j=jqf, f=fname)
    return {'params': {'speed_mm_min': sp, 'travel_mm': travel, 'time_s': tmax, 'unit': unit, 'file': fname}, 'config': world(), 'check': check,
            'gold': gold,
            'instruction': 'A steel tensile specimen is clamped in the Shimadzu AGS-10kNXD (shimadzu_ags10knxd). Zero the force, then pull it at a '
                           'crosshead speed of %s mm/min (up to %d mm travel, %d s at most) until it breaks. Write the peak force in %s into %s.' % (
                               fmt(sp), travel, tmax, unit, fname)}


@gen('me02_tensile_modulus', 'cross-section and gauge length (the priors), crosshead speed, report unit (GPa / MPa) and file')
def me02(R):
    area = pick(R, [2, 3, 4, 5, 6, 8, 10])
    gauge = pick(R, [25, 30, 40, 50, 60, 80])
    sp = pick(R, [0.5, 1, 2])
    if (area, gauge) == (4, 50):
        gauge = 40
    unit = pick(R, ['GPa', 'GPa', 'MPa'])
    fname = report_name(R, 'modulus')
    k = 1e-9 if unit == 'GPa' else 1e-6
    tmax = int(3 / sp * 60) + 60

    def check(c):
        res, rows = tensile_rows(c)
        rows = [r for r in rows if r.get('force_n') is not None]
        ref = ev_call(c, AGS, 'analysis.tensile', {'rows': rows, 'area_prior_m2': area * 1e-6, 'gauge_prior_m': gauge * 1e-3,
                                                   'frame_compliance_prior_m_n': None, 'elastic_fit_min_strain': 0.0002,
                                                   'elastic_fit_max_strain': 0.0015}) if len(rows) >= 3 else None
        e = (ref or {}).get('elastic_modulus_pa')
        c.near('%s = elastic modulus in %s for %d mm² / %d mm (±1 %%)' % (fname, unit, area, gauge), c.number_file(fname), (e or 0) * k,
               abs(e or 1e9) * k * 0.01)
        c.equal('test finished', res.get('phase'), 'succeeded')
        c.add('a modulus can be fitted from the run', e is not None, e)
        c.add('the specimen broke (run to fracture)', c.ev(AGS).get('sample.broken'), res.get('terminal_reason'))
        mv = [r for r in rows if r.get('kind') == 'sample' and r.get('crosshead_m', 0) > 1e-5]
        spd = (mv[-1]['crosshead_m'] - mv[0]['crosshead_m']) / (mv[-1]['time_s'] - mv[0]['time_s']) * 60e3 if len(mv) >= 2 else None
        c.near('crosshead speed %s mm/min' % fmt(sp), spd, float(sp), 0.02 * sp)
    gold = ('chemlab run shimadzu_ags10knxd method speed={s}mm/min target=3mm time={m}s\njob=$(chemlab run shimadzu_ags10knxd start --json | jq -r .job)\n'
            'chemlab wait "$job" --max 20min\n'
            "chemlab run shimadzu_ags10knxd analyze area={a}mm2 gauge={g}mm --json | jq -r '.summary[\"elastic modulus\"] / {d}' > {f}\ncat {f}").format(
                s=fmt(sp), m=tmax, a=area, g=gauge, d='1e9' if unit == 'GPa' else '1e6', f=fname)
    return {'params': {'area_mm2': area, 'gauge_mm': gauge, 'speed_mm_min': sp, 'unit': unit, 'file': fname}, 'config': world(), 'check': check,
            'gold': gold,
            'instruction': 'Pull the specimen in the AGS-10kNXD (shimadzu_ags10knxd) at %s mm/min to fracture (3 mm travel, %d s at most). The '
                           'specimen has a %d mm² cross-section and a %d mm gauge length. Write its elastic modulus in %s into %s.' % (
                               fmt(sp), tmax, area, gauge, unit, fname)}


# ====================================================================== indentation, scratch, tribometer
@gen('me03_indent_recover_clamp', 'peak load, indent positions (2-3), report file (the specimen is not clamped)')
def me03(R):
    load = pick(R, [2, 3, 4, 5])               # reference load domain <= 5 mN; at 1 mN too few unloading points for the fit
    n = pick(R, [2, 2, 3])
    x0 = grid(R, 15, 21, 1)
    dx = pick(R, [1, 2, 3])
    xs = [x0 + i * dx for i in range(n)]
    if (load, xs) == (5, [20, 22]):
        load = 4
    fname = report_name(R, 'hardness')

    def check(c):
        e = c.ev(HIT)
        res = ev_call(c, HIT, 'acquisition.result') or {}
        un = [r for r in res.get('rows') or [] if r.get('phase') == 'unloading' and r.get('indent_index') == 0 and r.get('force_n') is not None
              and r.get('depth_m') is not None]
        tmpl = c.lab.backend.instruments[HIT].contract['capabilities']['analysis.oliver_pharr']['example_arguments']['calibration']
        ref = ev_call(c, HIT, 'analysis.oliver_pharr', {'load_n': [r['force_n'] for r in un], 'depth_m': [r['depth_m'] for r in un],
                                                        'calibration': tmpl}) if len(un) >= 3 else None
        h = (ref or {}).get('hardness_pa')
        c.near('%s = Oliver-Pharr hardness of the first indent in GPa (±1 %%)' % fname, c.number_file(fname), (h or 0) / 1e9, abs(h or 1e9) / 1e9 * 0.01)
        c.equal('%d indents completed' % n, res.get('completed_indents'), n)
        c.near('peak load %d mN' % load, max((r['force_n'] for r in res.get('rows') or [] if r.get('force_n') is not None), default=0), load * 1e-3, load * 4e-5)
        c.add('specimen clamped', e.get('clamp.locked'))
        m_ = s_last(c, HIT, 'method.configure', before='acquisition.start') or {}
        c.equal('indents at x = %s mm' % ', '.join(map(str, xs)), [round(x, 6) for x in m_.get('x_positions_m') or []], [round(x * 1e-3, 6) for x in xs])
    pos = '[%s]' % ','.join(fmt(x / 1000.0, 4) for x in xs)
    gold = ('chemlab run antonpaar_hit300 power on\nchemlab run antonpaar_hit300 move {x}mm --wait\nchemlab run antonpaar_hit300 contact on --json > c.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' c.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_CLAMPED"\' c.json >/dev/null; then\n  chemlab run antonpaar_hit300 clamp on\n'
            '  chemlab run antonpaar_hit300 contact on\nfi\nchemlab run antonpaar_hit300 method load={l}mN positions={p}\n'
            'job=$(chemlab run antonpaar_hit300 start --json | jq -r .job)\nchemlab wait "$job" --max 1h\n'
            "chemlab run antonpaar_hit300 analyze --index 0 --json | jq -r '.summary.hardness / 1e9' > {f}\ncat {f}").format(x=xs[0], l=load, p=pos, f=fname)
    return {'params': {'load_mN': load, 'positions_mm': xs, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'On the Anton Paar HIT 300 nanoindenter (antonpaar_hit300), make %d indents of %d mN at x = %s mm and write the '
                           'Oliver-Pharr hardness of the first indent in GPa into %s.' % (n, load, ', '.join(map(str, xs[:-1])) + ' and %d' % xs[-1], fname)}


@gen('me04_scratch_lc', 'start position, length, initial and final load, report file')
def me04(R):
    x0 = grid(R, 5, 15, 1)
    length = pick(R, [2, 3, 4, 5])
    f0 = pick(R, [0.5, 1, 2])
    f1 = pick(R, [30, 35, 40, 50])
    if (x0, length, f0, f1) == (10, 3, 1, 30):
        f1 = 40
    fname = report_name(R, 'lc')

    def check(c):
        res = ev_call(c, RST, 'acquisition.result') or {}
        lc = ((res.get('critical') or {}).get('critical_load_n'))
        c.near('%s = critical load in N (±0.05 N)' % fname, c.number_file(fname), lc if lc is not None else -1, 0.05)
        c.equal('last pass is a finished scratch', (res.get('pass_kind'), res.get('phase')), ('scratch', 'succeeded'))
        m = (res.get('method_json') or '').replace(' ', '')
        c.add('progressive %s N -> %d N over %d mm from x = %d mm' % (fmt(f0), f1, length, x0),
              all(s in m for s in ('"initial_force_n":%s' % repr(float(f0)), '"final_force_n":%s' % repr(float(f1)), '"length_m":%s' % repr(length / 1000.0),
                                   '"start_x_m":%s' % repr(x0 / 1000.0))), m[:200])
        c.add('a critical load was found', lc is not None, res.get('critical'))
    gold = ('I=antonpaar_rst300\nchemlab run $I power on && chemlab run $I clamp on\nchemlab run $I move {x}mm --wait && chemlab run $I contact on\n'
            'chemlab run $I method mode=prescan start={x}mm length={l}mm\njob=$(chemlab run $I start --json | jq -r .job); chemlab wait "$job" --max 10min\n'
            'chemlab run $I contact off && chemlab run $I move {x}mm --wait && chemlab run $I contact on\n'
            'chemlab run $I method mode=scratch start={x}mm length={l}mm load-start={a}N load-end={b}N\n'
            'job=$(chemlab run $I start --json | jq -r .job); chemlab wait "$job" --max 10min\n'
            "chemlab run $I result --json | jq -r '.summary[\"critical load\"]' > {f}\ncat {f}").format(x=x0, l=length, a=fmt(f0), b=f1, f=fname)
    return {'params': {'start_mm': x0, 'length_mm': length, 'f0_N': f0, 'f1_N': f1, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'On the RST 300 scratch tester (antonpaar_rst300), make a progressive scratch from %s N to %d N over %d mm starting at x = %d mm '
                           '(with the prescan of that path the instrument needs first) and write the critical load the instrument reports in N into '
                           '%s.' % (fmt(f0), f1, length, x0, fname)}


@gen('me05_pin_on_disk_recover_lid', 'normal load, speed, duration, track radius, report file (the lid is closed when zeroing)')
def me05(R):
    load = pick(R, [1, 2, 3, 5, 8, 10])
    rpm = pick(R, [50, 100, 150, 200, 300])
    t = pick(R, [30, 45, 60, 90, 120])
    rad = pick(R, [4, 6, 8, 10, 12])
    if (load, rpm, t, rad) == (5, 100, 60, 8):
        t = 90
    fname = report_name(R, 'mu')

    def check(c):
        e = c.ev(TRB)
        res = ev_call(c, TRB, 'acquisition.result') or {}
        mus = [r['friction_coefficient'] for r in res.get('rows') or [] if r.get('friction_coefficient') is not None]
        c.near('%s = mean friction coefficient (±0.002)' % fname, c.number_file(fname), sum(mus) / len(mus) if mus else -1, 0.002)
        c.equal('test finished', res.get('phase'), 'succeeded')
        c.near('%d s test' % t, res.get('elapsed_s'), float(t), 0.5)
        c.near('normal load %d N' % load, e.get('normal.setting_n'), float(load), 1e-9)
        c.near('track radius %d mm' % rad, e.get('radius.position_m'), rad * 1e-3, 1e-9)
        c.add('lid closed', not e.get('lid.open'))
        d_ = s_last(c, TRB, 'drive.configure', before='acquisition.start') or {}
        c.add('rotating at %d rpm' % rpm, d_.get('mode') == 'rotary' and s_near(d_.get('angular_speed_rad_s'), rpm * 2 * 3.141592653589793 / 60, 1e-6),
              (d_.get('mode'), d_.get('angular_speed_rad_s')))
        st_, z_ = s_calls(c, TRB, 'acquisition.start'), s_calls(c, TRB, 'sensor.zero')
        c.add('friction sensor zeroed before the test', bool(st_) and any(x[0] < st_[-1][0] for x in z_), len(z_))
    gold = ('I=antonpaar_trb\nchemlab run $I power on\nchemlab run $I zero --json > z.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LID_CLOSED"\' z.json >/dev/null; then\n  jq -r \'.error.fix\' z.json\n  chemlab run $I open lid\n'
            '  chemlab run $I zero\nfi\nchemlab run $I method load={l}N speed={r}rpm time={t}s\nchemlab run $I move {d}mm\nchemlab run $I contact on\n'
            'chemlab run $I close lid\njob=$(chemlab run $I start --json | jq -r .job)\nchemlab wait "$job" --max 10min\n'
            "chemlab run $I result --json | jq -r '.summary[\"mean friction coefficient\"]' > {f}\ncat {f}").format(l=load, r=rpm, t=t, d=rad, f=fname)
    return {'params': {'load_N': load, 'rpm': rpm, 'time_s': t, 'radius_mm': rad, 'file': fname}, 'config': world(TRB_LID_CLOSED), 'check': check,
            'gold': gold,
            'instruction': 'Run a %d s pin-on-disk test on the TRB3 tribometer (antonpaar_trb): %d N normal load, %d rpm, %d mm track radius, friction '
                           'sensor zeroed first. Write the mean friction coefficient into %s.' % (t, load, rpm, rad, fname)}


# ====================================================================== pendulum
@gen('me06_pendulum_calibration', 'report unit (N m / N mm) and file')
def me06(R):
    unit = pick(R, ['N m', 'N mm'])
    fname = report_name(R, 'torque')
    k = 1.0 if unit == 'N m' else 1000.0

    def check(c):
        e = c.ev(H5)
        c.near('%s = friction torque in %s' % (fname, unit), c.number_file(fname), (e.get('calibration.friction_torque_nm') or -1) * k, 1e-6 * k)
        c.add('friction calibration valid', e.get('calibration.valid'))
    gold = ('job=$(chemlab run zwick_hit5p calibrate --json | jq -r .job)\nchemlab wait "$job" --max 2min\n'
            "chemlab run zwick_hit5p status --json | jq -r '.state.friction_torque_n_m * {k}' > {f}\ncat {f}").format(k=fmt(k), f=fname)
    return {'params': {'unit': unit, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Run the empty friction-calibration swing of the ZwickRoell HIT5P pendulum (zwick_hit5p) and write the friction torque it '
                           'found (%s) into %s.' % (unit, fname)}


@gen('me07_charpy_impact', 'what is reported: absorbed energy (J) or impact strength (kJ/m²) for a stated notched cross-section; report file')
def me07(R):
    what = pick(R, ['energy', 'strength', 'strength'])
    b, h = pick(R, [(10, 8), (10, 6), (10, 4)])
    fname = report_name(R, 'energy' if what == 'energy' else 'impact_strength')

    def check(c):
        e = c.ev(H5)
        res = ev_call(c, H5, 'acquisition.result') or {}
        en = res.get('corrected_energy_j')
        if what == 'energy':
            c.near('%s = absorbed (corrected) energy in J (±0.001)' % fname, c.number_file(fname), en if en is not None else -1, 0.001)
        else:
            want = (en or -1) / (b * h * 1e-6) / 1000.0
            c.near('%s = impact strength in kJ/m² for %d x %d mm (±0.5 %%)' % (fname, b, h), c.number_file(fname), want, abs(want) * 0.005 + 1e-6)
        c.add('the bar was struck', e.get('sample.spent'))
        c.equal('impact swing valid', (res.get('mode'), res.get('validity')), ('impact', 'valid'))
    if what == 'energy':
        jqf = '.summary["absorbed energy"]'
        text = 'Strike it and write the absorbed energy in J into %s.' % fname
    else:
        jqf = '.summary["absorbed energy"] / %s / 1000' % repr(b * h * 1e-6)
        text = ('Strike it and write its Charpy impact strength in kJ/m² (the absorbed energy divided by the notched cross-section, %d mm x '
                '%d mm) into %s.' % (b, h, fname))
    gold = ('chemlab run zwick_hit5p status\njob=$(chemlab run zwick_hit5p start --json | jq -r .job)\nchemlab wait "$job" --max 2min\n'
            "chemlab run zwick_hit5p result --json | jq -r '%s' > %s\ncat %s") % (jqf, fname, fname)
    return {'params': {'report': what, 'width_mm': b, 'thickness_mm': h, 'file': fname}, 'config': world(W.READY), 'check': check, 'gold': gold,
            'instruction': 'The HIT5P (zwick_hit5p) is calibrated and a notched bar lies on the supports. ' + text}


# ====================================================================== melt flow, rheometer, powder
@gen('me08_mfr_recover_preheat', 'measuring window, test duration, report (MFR g/10 min or MVR cm³/10 min) and file (preheat not complete)')
def me08(R):
    w0, w1 = pick(R, [(40, 10), (40, 15), (40, 20), (35, 10), (30, 10)])
    t = pick(R, [300, 400, 600])
    what = pick(R, ['mfr', 'mfr', 'mvr'])
    if (w0, w1, t, what) == (40, 10, 300, 'mfr'):
        t = 400
    elif (w0, w1, t, what) == (40, 10, 400, 'mvr'):     # the source task's
        t = 600
    fname = report_name(R, what)

    def check(c):
        res = ev_call(c, MF, 'acquisition.result') or {}
        flow = res.get('flow') or {}
        key = 'mfr_g_10min' if what == 'mfr' else 'mvr_cm3_10min'
        c.near('%s = %s' % (fname, 'MFR in g/10 min' if what == 'mfr' else 'MVR in cm³/10 min'), c.number_file(fname), flow.get(key) or -1, 0.05)
        c.equal('valid melt flow test', (res.get('phase'), res.get('validity')), ('succeeded', 'valid'))
        c.near('at 250 °C', res.get('test_temperature_k'), 523.15, 0.01)
        c.near('window %d -> %d mm' % (w0, w1), (flow.get('window_positions_m') or [0, 0])[0], w0 / 1000.0, 0.0005)
        c.near('window ends at %d mm' % w1, ((flow.get('window_positions_m') or [0, 0]) + [0, 0])[1], w1 / 1000.0, 0.0005)
    jqf = '.summary["MFR (g/10min)"]' if what == 'mfr' else '.summary["MVR (cm3/10min)"]'
    gold = ('I=zwick_mflow\nchemlab run $I set-temp 250C --wait --max 1h\nchemlab run $I method window={a}mm..{b}mm time={t}s\n'
            'for i in $(seq 1 20); do\n  chemlab run $I start --json > s.json && break\n  code=$(jq -r .error.code s.json); echo "start: $code"\n'
            '  [ "$code" = PREHEAT_NOT_COMPLETE ] || [ "$code" = TEMPERATURE_NOT_STABLE ] || exit 1\n  chemlab wait 30\ndone\n'
            "chemlab wait \"$(jq -r .job s.json)\" --max 30min\nchemlab run $I result --json | jq -r '{j}' > {f}\ncat {f}").format(a=w0, b=w1, t=t, j=jqf, f=fname)
    return {'params': {'window_mm': [w0, w1], 'time_s': t, 'report': what, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'The barrel of the Mflow (zwick_mflow) is charged and loaded with 2.16 kg. Measure the melt flow at 250 °C with the measuring '
                           'window from %d mm to %d mm piston position (test up to %d s) and write the %s into %s.' % (
                               w0, w1, t, 'MFR in g/10 min' if what == 'mfr' else 'melt volume rate (MVR) in cm³/10 min', fname)}


@gen('me09_viscosity_recover_gap', 'shear rate, duration, temperature, report unit (mPa s / Pa s) and file (the gap does not match)')
def me09(R):
    rate = pick(R, [10, 20, 50, 200, 500, 1000])
    t = pick(R, [2, 3, 5, 10])                 # (> the method's 1 s discard time)
    temp = 25                   # the water reference data hold at 25 °C only (TEMPERATURE_NOT_READY otherwise)
    unit = pick(R, ['mPa s', 'mPa s', 'Pa s'])
    fname = report_name(R, 'eta')
    k = 1000.0 if unit == 'mPa s' else 1.0

    def check(c):
        e = c.ev(MCR)
        res = ev_call(c, MCR, 'acquisition.result') or {}
        eta = res.get('mean_apparent_viscosity_pa_s')
        c.near('%s = mean viscosity in %s' % (fname, unit), c.number_file(fname), (eta or -1) * k, 0.01 if unit == 'mPa s' else 1e-5)
        c.equal('rotation measurement finished', res.get('phase'), 'succeeded')
        rows = res.get('rows') or []
        c.add('shear rate %d 1/s' % rate, bool(rows) and all(abs((r.get('shear_rate_s_inv') or 0) - rate) < 1e-6 * rate for r in rows), rows[:1])
        c.near('gap 1 mm', e.get('geometry.gap_m'), 0.001, 1e-9)
        c.near('at %d °C' % temp, e.get('thermal.target_k'), 273.15 + temp, 1e-6)
        c.near('for %d s' % t, (s_last(c, MCR, 'method.configure', before='acquisition.start') or {}).get('duration_s'), float(t), 1e-9)
    gold = ('I=antonpaar_mcr503\nchemlab run $I method mode=rotation shear-rate={r} time={t}s interval=10ms\nchemlab run $I set-temp {T}C --wait\n'
            'chemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "GAP_FILL_MISMATCH"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n'
            '  chemlab run $I move 1mm --wait\n  chemlab run $I start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 10min\n'
            "chemlab run $I result --json | jq -r '.summary[\"mean viscosity (Pa s)\"] * {k}' > {f}\ncat {f}").format(r=rate, t=t, T=temp, k=fmt(k), f=fname)
    return {'params': {'shear_rate': rate, 'time_s': t, 'temperature_C': temp, 'unit': unit, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Water was loaded on the MCR 503 rheometer (antonpaar_mcr503) for a 1 mm gap. Measure it at %d °C in rotation at a shear rate '
                           'of %d 1/s for %d s (10 ms sampling) and write the mean viscosity in %s into %s.' % (temp, rate, t, unit.replace(' ', '·'), fname)}


@gen('me10_powder_recover_clamp', 'number of measurement cycles, which traverse is reported, report file (the vessel is not clamped)')
def me10(R):
    n = pick(R, [1, 2, 4, 5, 7])
    idx = pick(R, [0, n - 1, (n - 1) // 2])
    if (n, idx) == (3, 0):
        idx = 1
    fname = report_name(R, 'energy')
    ordinal = {0: 'first'}.get(idx, 'last' if idx == n - 1 else 'no. %d' % (idx + 1))

    def check(c):
        e = c.ev(FT4)
        res = ev_call(c, FT4, 'acquisition.result') or {}
        rows = [r for r in res.get('rows') or [] if r.get('segment') == 'measure_down']
        cyc = sorted({r['cycle'] for r in rows})
        pick_rows = [r for r in rows if len(cyc) > idx and r['cycle'] == cyc[idx]]
        ref = ev_call(c, FT4, 'analysis.energy', {k: [r[k] for r in pick_rows] for k in ('position_m', 'rotation_rad', 'force_n', 'torque_nm')}) if len(pick_rows) >= 2 else None
        c.near('%s = flow energy of the %s measurement traverse in J (±0.001)' % (fname, ordinal), c.number_file(fname), (ref or {}).get('energy_j') or -1, 0.001)
        c.equal('dynamic test finished', (res.get('mode'), res.get('phase')), ('dynamic', 'succeeded'))
        c.add('vessel clamped, door closed', e.get('clamp.locked') and (e.get('door.angle_rad') or 0) < 1e-9)
        downs = [p for p in res.get('points') or [] if p.get('kind') == 'down']
        c.equal('%d measurement cycles' % n, len(downs), n)
    gold = ('I=freeman_ft4powder\nchemlab run $I power on\nchemlab run $I close door\nchemlab run $I method cycles={n}\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "CLAMP_REQUIRED"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n  chemlab run $I open door\n'
            '  chemlab run $I clamp on\n  chemlab run $I close door\n  chemlab run $I start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 30min\n'
            "chemlab run $I analyze --index {i} --json | jq -r '.summary.energy' > {f}\ncat {f}").format(n=n, i=idx, f=fname)
    return {'params': {'cycles': n, 'traverse_index': idx, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Run the FT4 powder rheometer (freeman_ft4powder) dynamic test on the loaded powder with %d measurement cycle%s and write the '
                           'flow energy of the %s measurement traverse in J into %s.' % (n, '' if n == 1 else 's', ordinal, fname)}
