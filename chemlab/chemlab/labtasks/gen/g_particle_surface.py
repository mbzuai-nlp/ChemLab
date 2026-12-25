"""Particle / surface generators (source: compile/tasks/particle_surface_tasks.py; world: particle_surface_world.py).

Values (contract ranges, narrowed to the worlds' samples):
* Litesizer DLS: measuring temperature (the sample's reference range), Z-average reported in nm or µm.
* TURBISCAN LAB: 30-50 °C (thermal 5-60 °C), duration / scan interval with 4-10 profiles.
* Autosorb 6100: station 1-3, sample mass 50-200 mg (calibration values of the source task: the contract example).
* Ultrapyc 5000: the cup's aluminium-powder mass (sample.load true_mass_kg, 20-80 g) - the agent must enter the stated mass.
* Sigma 700: surface tension reported in mN/m or N/m.
* DVS Resolution: 25 °C (the sample's reference temperature), 2-4 RH steps between 5 % and 90 %, 10-30 s per step.
* OX-TRAN 2/22: 15-40 °C, 0-90 % RH, 2-4 exams of 15-45 min, 0-0.5 h conditioning (the source's 3 x 30 min test takes 16 h of lab
  time with the zeroing; the class wait is capped at 24 h, so the gold waits in a loop).
* POROLUX Revo: mean flow pore size reported in µm or nm.
* Theta Flex: 0.2-2 µL drops (the 0.2 mL syringe), contact angle in degrees or radians.
* KSV NIMA Medium trough: spread 40-60 µL, compress to 100-200 cm² (barrier area 25-273 cm²; >= 2.8 cm² per µL, the film's
  equation-of-state range) in 30-180 s.
"""
import math

from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from ...compile.tasks import particle_surface_world as W
from ...compile.tasks.particle_surface_tasks import world, ev_result, phase, K0


@gen('ps01_dls_warmup', 'measuring temperature, report unit (nm / µm) and file (the laser is still warming up)')
def ps01(R):
    temp = pick(R, [20, 22, 25, 30, 37])
    unit = pick(R, ['nm', 'nm', 'um'])
    if (temp, unit) == (25, 'nm'):
        temp = 30
    fname = report_name(R, 'zavg')
    k = 1e9 if unit == 'nm' else 1e6

    def check(c):
        e = c.ev(W.DLS)
        z = (ev_result(c, W.DLS, 'process.measure').get('dls') or {}).get('z_average_m')
        c.near('%s = the Z-average in %s' % (fname, unit), c.number_file(fname), (z or 0) * k if z else -1, 0.5 if unit == 'nm' else 5e-4)
        phase(c, W.DLS)
        c.near('method temperature %d °C' % temp, e.get('temperature.target_k'), K0 + temp, 1e-6)
        c.add('a DLS result exists', z is not None, z)
    gold = ('chemlab run antonpaar_litesizerdls power on\nchemlab run antonpaar_litesizerdls method temp={t}C\n'
            'chemlab run antonpaar_litesizerdls start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "WARMING_UP"\' s.json >/dev/null; then\n  chemlab wait 360\n'
            '  chemlab run antonpaar_litesizerdls start --json > s.json\nfi\njob=$(jq -r .job s.json)\nchemlab wait "$job" --max 30min\n'
            "chemlab run antonpaar_litesizerdls result --json | jq -r '.figures[\"dls.z_average_m\"] * {k}' > {f}\ncat {f}").format(
                t=temp, k='1e9' if unit == 'nm' else '1e6', f=fname)
    return {'params': {'temperature_C': temp, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'The cuvette with the nanoparticle dispersion is in the Litesizer DLS (antonpaar_litesizerdls), which is switched off. '
                           'Measure the particle size at %d °C and write the Z-average diameter in %s into %s.' % (temp, 'nm' if unit == 'nm' else 'µm', fname)}


@gen('ps02_turbiscan_tsi', 'temperature, duration and scan interval (4-10 profiles), report file')
def ps02(R):
    temp = pick(R, [25, 35, 40, 45, 50])
    interval = pick(R, [10, 15, 20, 30])        # (a scan takes ~8 s: shorter intervals run back to back)
    n = R.randint(4, 10)
    dur = interval * n
    if (temp, interval, dur) == (30, 10, 60):
        temp = 35
    fname = report_name(R, 'tsi')

    def check(c):
        e = c.ev(W.TURB)
        res = ev_result(c, W.TURB, 'acquisition.result')
        c.near('%s = the TSI of the result (±0.001)' % fname, c.number_file(fname), res.get('tsi') if res.get('tsi') is not None else -1, 1e-3)
        phase(c, W.TURB)
        c.near('set point %d °C' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        prof = res.get('profiles') or []
        gaps = [round(b['start_time_s'] - a['start_time_s'], 3) for a, b in zip(prof, prof[1:])]
        c.add('scans every %d s for %d s (%d profiles %d s apart)' % (interval, dur, n, interval),
              len(prof) == n and all(abs(g - interval) < 0.2 for g in gaps), (len(prof), gaps))
    gold = ('chemlab run microtrac_turbiscanlab power on\nchemlab run microtrac_turbiscanlab load\nchemlab run microtrac_turbiscanlab set-temp {t}C --wait --max 1h\n'
            'chemlab run microtrac_turbiscanlab method time={d}s interval={i}s\n'
            'for i in $(seq 1 30); do\n  chemlab run microtrac_turbiscanlab start --json > s.json && break\n'
            '  jq -e \'.error.code == "TEMP_NOT_READY"\' s.json >/dev/null || break\n  chemlab wait 60\ndone\njob=$(jq -r .job s.json)\n'
            "chemlab wait \"$job\" --max 30min\nchemlab run microtrac_turbiscanlab result --json | jq -r '.figures.tsi' > {f}\ncat {f}").format(t=temp, d=dur, i=interval, f=fname)
    return {'params': {'temperature_C': temp, 'interval_s': interval, 'duration_s': dur, 'file': fname}, 'world': world(W.turbiscan), 'check': check,
            'gold': gold,
            'instruction': 'The lab operator put a vial of the emulsion into the raised holder of the TURBISCAN LAB (microtrac_turbiscanlab) and left the '
                           'lid open. Measure its stability at %d °C for %d s with a scan every %d s, and write the TSI into %s.' % (temp, dur, interval, fname)}


@gen('ps03_autosorb_bet', 'station (1-6), sample mass, report unit (m²/g / m²/kg) and file')
def ps03(R):
    st = R.randint(0, 2)                # (stations 1-3 have the sample-tube capability sampleN.set)
    mass = pick(R, [50, 75, 100, 150, 200])
    unit = pick(R, ['m2/g', 'm2/g', 'm2/kg'])
    if (st, mass) == (0, 100):
        mass = 150
    fname = report_name(R, 'bet')
    k = 1e-3 if unit == 'm2/g' else 1.0

    def check(c):
        e = c.ev(W.ASORB)
        bet = e.get('station%d.bet_m2_kg' % st)
        c.near('%s = BET in %s (±1 %%)' % (fname, unit), c.number_file(fname), (bet or 0) * k if bet else -1, abs(bet or 0) * k * 0.01 + 1e-9)
        c.equal('station %d measured' % (st + 1), e.get('station%d.phase' % st), 'succeeded')
        c.add('a BET area exists', isinstance(bet, (int, float)), bet)
        pc = s_last(c, W.ASORB, 'pressure.calibrate', before='acquisition.start') or {}
        c.add('station %d pressure calibration: 0 and 1000 mbar read as 0 and 1000 mbar' % (st + 1), pc.get('station') == st
              and [round(x) for x in pc.get('reference_pa') or []] == [0, 100000] and [round(x) for x in pc.get('measured_pa') or []] == [0, 100000], pc)
        vc = s_last(c, W.ASORB, 'volume.calibrate', before='acquisition.start') or {}
        wantv = {'warm_temperature_k': 308.15, 'warm_dosed_mol': 0.00039030457583950266, 'warm_pressure_pa': 50000.0,
                 'cold_dosed_mol': 0.0009761416063934054, 'cold_pressure_pa': 50000.0}
        c.add('station %d free-space calibration as given' % (st + 1), vc.get('station') == st and all(s_near(vc.get(k_), v_, 1e-6 * abs(v_)) for k_, v_ in wantv.items()), vc)
        c.near('sample mass %d mg entered' % mass, (s_last(c, W.ASORB, 'method.configure', before='acquisition.start') or {}).get('entered_mass_kg'), mass * 1e-6, 1e-10)
    gold = ('I=antonpaar_autosorb6100\nchemlab run $I load\nchemlab run $I calibrate pressure --cell {s} reference=0,1000mbar measured=0,1000mbar\n'
            'chemlab run $I calibrate volume --cell {s} warm_temperature_k=308.15 warm_dosed_mol=0.00039030457583950266 warm_pressure_pa=50000 '
            'cold_dosed_mol=0.0009761416063934054 cold_pressure_pa=50000\nchemlab run $I method --cell {s} mass={m}mg\n'
            'job=$(chemlab run $I start --cell {s} --json | jq -r .job)\nchemlab wait "$job" --max 3h\n'
            "chemlab run $I result --json | jq -r '.figures[\"stations[0].bet.area_m2_kg\"] * {k}' > {f}\ncat {f}").format(
                s=st + 1, m=mass, k='0.001' if unit == 'm2/g' else '1', f=fname)
    return {'params': {'station': st + 1, 'mass_mg': mass, 'unit': unit, 'file': fname}, 'world': world(W.autosorb, stations=(st,)), 'check': check,
            'gold': gold,
            'instruction': 'A degassed sample (%d mg) is mounted on station %d of the Autosorb 6100 (antonpaar_autosorb6100) and the dewar is filled. '
                           'Enter the station calibrations - pressure transducer: reference 0 and 1000 mbar read as 0 and 1000 mbar; free space: '
                           'warm_temperature_k=308.15, warm_dosed_mol=0.00039030457583950266, warm_pressure_pa=50000, '
                           'cold_dosed_mol=0.0009761416063934054, cold_pressure_pa=50000 - then measure the nitrogen isotherm and write the BET '
                           'surface area in %s into %s.' % (mass, st + 1, unit.replace('m2', 'm²'), fname)}


@gen('ps04_ultrapyc_mass', 'the powder mass in the cup (20-80 g), report unit (g/cm³ / kg/m³) and file (the mass is not entered)')
def ps04(R):
    mass = pick(R, [20.0, 25.0, 30.0, 40.0, 45.5, 60.0, 75.0, 80.0])
    unit = pick(R, ['g/cm3', 'g/cm3', 'kg/m3'])
    fname = report_name(R, 'density')
    k = 1e-3 if unit == 'g/cm3' else 1.0

    def wf(b):
        iid = W.UPYC
        W.ev(b, iid, 'method.configure', W.ex(b, iid, 'method.configure'))
        for cap, a in [('seal.set', {'angle_rad': 0.0}), ('lock.set', {'angle_rad': 0.0}), ('lid.set', {'lift_m': 0.13}), ('cup.set', {'lift_m': 0.12})]:
            W.ev(b, iid, cap, a)
        s = W.ex(b, iid, 'sample.load')
        s['true_mass_kg'] = mass / 1000.0
        W.ev(b, iid, 'sample.load', s)

    def check(c):
        e = c.ev(W.UPYC)
        rho = ev_result(c, W.UPYC, 'process.measure').get('mean_density_kg_m3')
        c.near('%s = mean density in %s' % (fname, unit), c.number_file(fname), (rho or 0) * k if rho else -1, 1e-3 if unit == 'g/cm3' else 1.0)
        phase(c, W.UPYC)
        c.near('sample mass entered: %s g' % fmt(mass), e.get('sample.entered_mass_kg'), mass / 1000.0, 1e-9)
        c.add('a density result exists', rho is not None, rho)
        vc = s_last(c, W.UPYC, 'volume.calibrate', before='acquisition.start') or {}
        c.add('cell volume calibration as given (1 / 0.8 / 1e-5 m³)', s_near(vc.get('blank_ratio'), 1.0, 1e-9) and s_near(vc.get('sphere_ratio'), 0.8, 1e-9)
              and s_near(vc.get('sphere_volume_m3'), 1e-5, 1e-12), vc)
    gold = ('I=antonpaar_ultrapyc5000\nchemlab run $I load\nchemlab run $I calibrate volume blank_ratio=1 sphere_ratio=0.8 sphere_volume_m3=1e-5\n'
            'chemlab run $I start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NO_MASS"\' s.json >/dev/null; then\n  chemlab run $I method mass={m}g\n'
            '  chemlab run $I start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 1h\n'
            "chemlab run $I result --json | jq -r '.figures.mean_density_kg_m3 * {k}' > {f}\ncat {f}").format(m=fmt(mass), k='0.001' if unit == 'g/cm3' else '1', f=fname)
    return {'params': {'mass_g': mass, 'unit': unit, 'file': fname}, 'world': lambda lab: wf(lab.backend), 'check': check, 'gold': gold,
            'instruction': 'The cup with %s g of aluminium powder is in the open cell of the Ultrapyc 5000 (antonpaar_ultrapyc5000). The cell volume '
                           'calibration is: blank_ratio=1, sphere_ratio=0.8, sphere_volume_m3=1e-5. Measure the skeletal density and write it in %s '
                           'into %s.' % (fmt(mass, 1), 'g/cm³' if unit == 'g/cm3' else 'kg/m³', fname)}


@gen('ps05_sigma_tare', 'report unit (mN/m / N/m) and file (the balance is not tared)')
def ps05(R):
    unit = pick(R, ['mN/m', 'N/m'])
    fname = report_name(R, 'tension')
    k = 1e3 if unit == 'mN/m' else 1.0

    def check(c):
        e = c.ev(W.SIGMA)
        t = ev_result(c, W.SIGMA, 'acquisition.result').get('tension_n_m')
        c.near('%s in %s' % (fname, unit), c.number_file(fname), (t or 0) * k if t else -1, 0.05 if unit == 'mN/m' else 5e-5)
        phase(c, W.SIGMA)
        c.add('balance tared', e.get('balance.tared'))
        truth = e.get('truth.surface_tension_n_m')
        c.near("measured tension close to the liquid's true tension (±1 mN/m)", t, truth if truth is not None else 0.02245, 1e-3)
    gold = ('I=biolin_sigma700\nchemlab run $I power on\nchemlab run $I load\nchemlab run $I start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_TARED"\' s.json >/dev/null; then\n  chemlab run $I prepare\n  chemlab run $I start --json > s.json\nfi\n'
            "chemlab wait \"$(jq -r .job s.json)\" --max 10min\nchemlab run $I result --json | jq -r '.figures.tension_n_m * {k}' > {f}\ncat {f}").format(
                k='1000' if unit == 'mN/m' else '1', f=fname)
    return {'params': {'unit': unit, 'file': fname}, 'world': world(W.sigma), 'check': check, 'gold': gold,
            'instruction': 'The vessel with the liquid stands in the Sigma 700 force tensiometer (biolin_sigma700), door open, instrument off. Measure '
                           'the surface tension with the Wilhelmy plate and write it in %s into %s.' % (unit, fname)}


@gen('ps06_dvs_sorption', 'temperature, RH steps (2-4), time per step, report unit (mg / µg) and file')
def ps06(R):
    temp = 25                           # the sample's sorption reference holds at 25 °C (method.configure REFERENCE_TEMPERATURE otherwise)
    n = R.randint(2, 4)
    steps = sorted(R.sample([5, 10, 20, 30, 40, 50, 60, 70, 80, 90], n))
    dwell = pick(R, [10, 15, 20, 30])
    if steps == [10, 40]:
        steps = [10, 50]
    unit = pick(R, ['mg', 'mg', 'ug'])
    fname = report_name(R, 'mass')
    k = 1e6 if unit == 'mg' else 1e9

    def check(c):
        e = c.ev(W.DVS)
        res = ev_result(c, W.DVS, 'acquisition.result')
        pts = res.get('points') or []
        c.near('%s = mass at the last step in %s' % (fname, unit), c.number_file(fname), (pts[-1]['mass_kg'] * k) if pts else -1, 1e-3 * k / 1e6)
        phase(c, W.DVS)
        c.near('method / chamber at %d °C' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        c.add('%d RH steps measured (%s)' % (n, ', '.join('%d %%' % s for s in steps)),
              [round(p.get('target_relative_humidity', -1), 3) for p in pts] == [s / 100.0 for s in steps], [p.get('target_relative_humidity') for p in pts])
        md = (s_last(c, W.DVS, 'method.configure', before='acquisition.start') or {}).get('maximum_dwell_s')
        c.add('at most %d s per step' % dwell, isinstance(md, (int, float)) and md <= dwell + 1e-9, md)
    gold = ('I=surface_dvsresolution\nchemlab run $I power on\nchemlab run $I load\nchemlab run $I set-temp {t}C\n'
            'chemlab run $I method temp={t}C steps={s} time={d}s\nchemlab run $I atmosphere rh={r0}% gas=on\njob=$(chemlab run $I start --json | jq -r .job)\n'
            "chemlab wait \"$job\" --max 2h\nchemlab run $I result --json | jq -r '.figures[\"points[-1].mass_kg\"] * {k}' > {f}\ncat {f}").format(
                t=temp, s=','.join('%d%%' % x for x in steps), d=dwell, r0=steps[0], k='1e6' if unit == 'mg' else '1e9', f=fname)
    return {'params': {'temperature_C': temp, 'rh_steps': steps, 'dwell_s': dwell, 'unit': unit, 'file': fname},
            'world': world(W.dvs, tared=True), 'check': check, 'gold': gold,
            'instruction': 'The sample pan is loaded in the DVS Resolution (surface_dvsresolution); the balance was tared with the empty pan. Run a water '
                           'sorption measurement at %d °C with the RH steps %s (at most %d s per step) and write the sample mass at the last step in %s '
                           'into %s.' % (temp, ', '.join('%d %%' % x for x in steps), dwell, 'mg' if unit == 'mg' else 'µg', fname)}


@gen('ps07_oxtran_otr', 'temperature, RH, number of exams, exam length, conditioning, report file')
def ps07(R):
    temp = pick(R, [15, 20, 23, 25, 30, 35, 38])
    rh = pick(R, [0, 0, 50, 65, 85, 90])
    runs = pick(R, [2, 3, 4])
    exam = pick(R, [15, 20, 30, 45])
    cond = pick(R, [0, 0, 0.5])
    if (temp, rh, runs, exam, cond) == (23, 0, 3, 30, 0):
        runs = 2
    fname = report_name(R, 'otr')

    def check(c):
        e = c.ev(W.OXTR)
        res = ev_result(c, W.OXTR, 'test.result', {'cell': 'A'})
        c.near('%s = OTR in cm³/(m²·day) (±0.05)' % fname, c.number_file(fname), res.get('final_otr_cc_m2_day') if res.get('final_otr_cc_m2_day') is not None else -1, 0.05)
        c.equal('cell A test finished', e.get('cell_a.phase'), 'succeeded')
        c.equal('%d exams' % runs, res.get('exam_count'), runs)
        c.add('%d °C and %d %% RH' % (temp, rh), s_near(e.get('thermal.target_k'), K0 + temp, 1e-6) and s_near(e.get('humidity.target_fraction'), rh / 100.0, 1e-9),
              (e.get('thermal.target_k'), e.get('humidity.target_fraction')))
        m_ = s_last(c, W.OXTR, 'test.configure', before='test.start') or {}
        c.add('standard mode, %d min exams, %s h conditioning' % (exam, fmt(cond)), m_.get('test_mode') == 'standard' and s_near(m_.get('exam_minutes'), float(exam), 1e-9)
              and s_near(m_.get('conditioning_hours'), float(cond), 1e-9), (m_.get('test_mode'), m_.get('exam_minutes'), m_.get('conditioning_hours')))
    gold = ('I=ametek_oxtran\nchemlab run $I load --cell A\nchemlab run $I set-temp {t}C\nchemlab run $I atmosphere rh={rh}%\n'
            'chemlab run $I method --cell A mode=standard runs={n} time={x}min conditioning={c}h\njob=$(chemlab run $I start --cell A --json | jq -r .job)\n'
            "chemlab status \"$job\"\nfor i in 1 2 3; do\n  chemlab wait \"$job\" --max 24h\n  [ \"$(chemlab status \"$job\" --json | jq -r .status)\" = running ] || break\ndone\nchemlab run $I result --cell A --json | jq -r '.figures.final_otr_cc_m2_day' > {f}\ncat {f}").format(
                t=temp, rh=rh, n=runs, x=exam, c=fmt(cond), f=fname)
    return {'params': {'temperature_C': temp, 'rh_pct': rh, 'exams': runs, 'exam_min': exam, 'conditioning_h': cond, 'file': fname},
            'world': world(W.oxtran), 'check': check, 'gold': gold, 'time_budget_s': 70 * 3600,
            'instruction': 'A PET film is mounted in the drawer of cell A of the OX-TRAN 2/22 (ametek_oxtran). Measure its oxygen transmission rate at '
                           '%d °C and %d %% RH in standard mode with %d exams of %d min and %s conditioning, and write the OTR in cm³/(m²·day) into '
                           '%s.' % (temp, rh, runs, exam, 'no' if not cond else '%s h' % fmt(cond), fname)}


@gen('ps08_porolux_recover', 'report (mean flow pore size in µm / nm, or the bubble point pore size), report file '
                             '(holder closed before wetting, gas closed)')
def ps08(R):
    what = pick(R, ['mfp_um', 'mfp_nm', 'bp_um'])
    fname = report_name(R, 'mfp' if what.startswith('mfp') else 'bubble_point')
    key = 'mean_flow_diameter_m' if what.startswith('mfp') else 'bubble_diameter_m'
    k = 1e9 if what == 'mfp_nm' else 1e6

    def check(c):
        res = ev_result(c, W.PLUX, 'acquisition.result')
        d = (res.get('analysis') or {}).get(key)
        c.near('%s = %s in %s' % (fname, 'mean flow pore size' if what.startswith('mfp') else 'bubble point pore size', 'nm' if what == 'mfp_nm' else 'µm'),
               c.number_file(fname), (d or 0) * k if d else -1, 0.01 * k / 1e6)
        phase(c, W.PLUX)
        c.add('a wet scan was measured (the sample was wetted)', len(res.get('wet_points') or []) > 0, len(res.get('wet_points') or []))
        c.add('the pore size exists', d is not None, d)
    gold = ('I=porometer_poroluxrevo\nchemlab run $I power on\nchemlab run $I load\nchemlab run $I prepare --json > p.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' p.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "HOLDER_CLOSED"\' p.json >/dev/null; then\n'
            '  chemlab run $I unload && chemlab run $I prepare && chemlab run $I load\nfi\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "GAS_CLOSED"\' s.json >/dev/null; then\n  chemlab run $I atmosphere gas=on\n'
            '  chemlab run $I start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 1h\n'
            "chemlab run $I result --json | jq -r '.figures[\"analysis.{key}\"] * {k}' > {f}\ncat {f}").format(key=key, k='1e9' if what == 'mfp_nm' else '1e6', f=fname)
    return {'params': {'report': what, 'file': fname}, 'world': world(W.porolux), 'check': check, 'gold': gold,
            'instruction': 'The membrane disc, the wetting liquid and the nitrogen are in place at the POROLUX Revo (porometer_poroluxrevo), switched off. '
                           'Close the holder, wet the sample and measure the wet/dry curves with the default method; write the %s in %s into %s.' % (
                               'mean flow pore size' if what.startswith('mfp') else 'bubble point (largest) pore size', 'nm' if what == 'mfp_nm' else 'µm', fname)}


@gen('ps09_theta_drop', 'drop volume, report unit (degrees / radians) and file')
def ps09(R):
    vol = pick(R, [0.2, 0.5, 1, 1.5, 2])
    unit = pick(R, ['deg', 'deg', 'rad'])
    if (vol, unit) == (0.2, 'deg'):
        vol = 0.5
    fname = report_name(R, 'angle')

    def check(c):
        e = c.ev(W.THETA)
        rows = ev_result(c, W.THETA, 'acquisition.result').get('rows') or []
        a = rows[-1]['mean_rad'] if rows else None
        want = (a * 180 / math.pi if unit == 'deg' else a) if a is not None else -1
        c.near('%s = mean contact angle in %s' % (fname, 'degrees' if unit == 'deg' else 'radians'), c.number_file(fname), want, 0.1 if unit == 'deg' else 0.002)
        phase(c, W.THETA)
        c.add('camera calibrated', e.get('camera.calibrated'))
        c.add('a contact angle was measured', a is not None, a)
        tr = s_last(c, W.THETA, 'liquid.transfer', before='acquisition.start') or {}     # (strict: the drop the instrument got, any route)
        c.near('a %s µL drop was placed' % fmt(vol), tr.get('volume_m3'), vol * 1e-9, 1e-14)
        cal = s_last(c, W.THETA, 'camera.calibrate', before='acquisition.start') or {}
        c.add('camera scale 1 mm = 566.86 px', s_near(cal.get('known_length_m'), 0.001, 1e-9) and s_near(cal.get('observed_pixels'), 566.86, 1e-6), cal)
    jqf = '.figures["rows[-1].mean_rad"]' + (' * 180 / 3.141592653589793' if unit == 'deg' else '')
    gold = ('I=biolin_thetaflex\nchemlab run $I power on\nchemlab run $I calibrate camera reference=1mm measured=566.86\nchemlab run $I load --volume {v}uL\n'
            "job=$(chemlab run $I start --json | jq -r .job)\nchemlab wait \"$job\" --max 5min\nchemlab run $I result --json | jq -r '{j}' > {f}\ncat {f}").format(
                v=fmt(vol), j=jqf, f=fname)
    return {'params': {'volume_uL': vol, 'unit': unit, 'file': fname}, 'world': world(W.theta), 'check': check, 'gold': gold,
            'instruction': 'The substrate and the probe-liquid syringe are in the Theta Flex (biolin_thetaflex), switched off. The camera scale is 1 mm = '
                           '566.86 pixels. Place a %s µL drop, measure the static contact angle and write the mean angle in %s into %s.' % (
                               fmt(vol), 'degrees' if unit == 'deg' else 'radians', fname)}


@gen('ps10_trough_isotherm', 'spread volume, target area, compression time, report files')
def ps10(R):
    # the film's equation-of-state data cover ~2.5-7 cm² per µL of spreading solution: >= 40 µL at the open 273 cm², and the target
    # area at least 2.8 cm² per µL (probed: 50 µL -> 100 cm² and 80 µL -> 180 cm² are refused, EOS_AREA_RANGE)
    vol, area = pick(R, [(v, a) for v in (40, 45, 50, 55, 60) for a in range(100, 201, 10) if a / float(v) >= 2.8])
    t = pick(R, [30, 60, 90, 120, 180])
    if (vol, area, t) == (50, 140, 60):
        t = 90
    fp, fi = report_name(R, 'pressure'), report_name(R, 'iso', '.json')

    def check(c):
        e = c.ev(W.MEDL)
        rows = ev_result(c, W.MEDL, 'acquisition.result').get('rows') or []
        c.near('%s = final surface pressure in mN/m (±0.05)' % fp, c.number_file(fp), rows[-1]['surface_pressure_n_m'] * 1e3 if rows else -1, 0.05)
        phase(c, W.MEDL)
        c.near('compressed to %d cm²' % area, e.get('area.indicated_m2'), area * 1e-4, 1e-6)
        c.add('a film was spread (surface pressure above 1 mN/m at the end)', bool(rows) and (rows[-1].get('surface_pressure_n_m') or 0) > 0.001,
              rows[-1].get('surface_pressure_n_m') if rows else None)
        iso = c.work_file(fi) or ''
        c.add('%s holds the isotherm evaluation' % fi, '"model": "isotherm"' in iso or '"isotherm"' in iso, iso[:80])
        sp_, ta_ = s_calls(c, W.MEDL, 'film.spread'), s_calls(c, W.MEDL, 'balance.tare')
        c.add('tared on the clean subphase, then %d µL spread' % vol, bool(sp_) and s_near(sp_[-1][3].get('volume_m3'), vol * 1e-9, 1e-13)
              and any(x[0] < sp_[0][0] for x in ta_), ([x[3] for x in sp_], len(ta_)))
        c.near('compressed in %d s' % t, (s_last(c, W.MEDL, 'method.configure', before='acquisition.start') or {}).get('duration_s'), float(t), 1e-6)
    gold = ('I=biolin_mediuml\nchemlab run $I prepare\nchemlab run $I load --volume {v}uL\nchemlab wait 30\n'
            'chemlab run $I method mode=compression area={a}cm2 time={t}s\njob=$(chemlab run $I start --json | jq -r .job)\nchemlab wait "$job" --max 1h\n'
            "chemlab run $I result --json | jq -r '.figures[\"rows[-1].surface_pressure_n_m\"] * 1000' > {fp}\nchemlab run $I analyze isotherm --save-to {fi}\n"
            'cat {fp}').format(v=vol, a=area, t=t, fp=fp, fi=fi)
    return {'params': {'volume_uL': vol, 'area_cm2': area, 'time_s': t, 'files': [fp, fi]}, 'world': world(W.mediuml), 'check': check, 'gold': gold,
            'instruction': 'The trough (biolin_mediuml) is filled with PBS and the lipid spreading solution is ready. Tare the balance on the clean '
                           'subphase, spread %d µL, let the solvent evaporate, compress to %d cm² in %d s, write the final surface pressure in mN/m into '
                           '%s and save the isotherm evaluation into %s.' % (vol, area, t, fp, fi)}
