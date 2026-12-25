"""Chromatography generators (source: compile/tasks/chromatography_tasks.py; world: chromatography_world.py).

Ranges (contract input_schema, narrowed to everyday values; the source task's own values always inside):
* 1260 LC: flow 0.001-10 mL/min (0.3-1.5 here), run <= 24 h (2-10 min), gradient 2-20 % B -> 60-100 % B.
* 8890 GC: oven 29-450 °C initial, holds <= 999.99 min; ramps 5-30 °C/min to 180-280 °C (total run <= 30 min), inlet 200-280 °C,
  split 10-100.
* 1260 SFC: flow <= 5 mL/min (1-3 here), column 4-85 °C (30-50), modifier program, UV 210-280 nm.
* Integrion: eluent 0.1-100 mM; with the default suppressor current the runtime refuses > 30 mM (INSUFFICIENT_SUPPRESSION_CURRENT);
  the runtime's two fixture peaks (24 s, 35 s) do not move with the eluent, so the windows select one or both peaks.
* FlavourSpec: injector 5-200 °C (60-110 here), run time (program end) <= 3600 s (120-400 s).
* Eclipse AF4: detector flow 0.05-5 mL/min (0.5-1.5), injection volume (10-100 µL).
* PA 800 Plus: UV 190-600 nm (214 / 220 / 254: at 200 nm the runtime gives no benzoic acid peak), separation voltage 15-30 kV, 5-15 min, pressure injection 3-10 s at 0.5 psi.
* Mini-PROTEAN: PowerPac 10-300 V, time <= 999 min; V x t kept between 3000 and 7000 V min (the source: 200 V x 35 min) so the dye
  front stays on the gel; lanes 1-10 of gel_a.
* 7890B: oven program as for the 8890 (total <= 15 min).
* CPC 250: the current method; how long it runs before it is cancelled.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near, piecewise, job_status_checked
from ...compile.tasks.chromatography_tasks import _same_steps
from ...compile.tasks.chromatography_tasks import (query, jobs_of, cfg, K0, ML_MIN, HPLC, GC, GC7, SFC, IC, IMS, AF4, CE, GEL, CPC)
import json


def minutes(x):
    return '%smin' % fmt(x, 2)


# ====================================================================== LC
@gen('c01_hplc_run', 'flow, run time, gradient (start / end % B, gradient time), report file')
def c01(R):
    flow = grid(R, 0.3, 1.5, 0.1)
    run = pick(R, [2, 3, 4, 5, 8, 10])
    b0, b1 = pick(R, [2, 5, 10, 20]), pick(R, [60, 80, 90, 95, 100])
    tg = grid(R, 0.5, run - 0.5, 0.5)
    if (flow, run, b0, b1, tg) == (0.5, 2, 5, 95, 1.0):
        tg = 1.5
    fname = report_name(R, 'hplc')

    def check(c):
        e = c.ev(HPLC)
        peaks = (e.get('measurement.chromatogram') or {})
        t, y = peaks.get('time_s') or [], peaks.get('signal') or []
        want = t[max(range(len(y)), key=lambda i: y[i])] if y else None
        c.near('%s = retention time of the largest peak (s)' % fname, c.number_file(fname), want if want is not None else -1, 1.0)
        c.near('flow %s mL/min' % fmt(flow), e.get('method.flow_m3_s'), flow * ML_MIN, 1e-12)
        c.near('run time %d min' % run, e.get('method.run_duration_s'), run * 60.0, 1e-9)
        c.equal('gradient %d %% -> %d %% B in %s min' % (b0, b1, fmt(tg)), [(round(g['time_s'], 6), round(g['fraction_b'], 6)) for g in e.get('method.gradient') or []],
                [(0.0, b0 / 100.0), (round(tg * 60, 6), b1 / 100.0)])
        c.equal('sample mix1 injected', e.get('sample.id'), 'mix1')
        c.equal('run finished', e.get('run.status'), 'succeeded')
    gold = ('I=agilent_hplc1260\nchemlab run $I power on\nchemlab run $I method flow={f}mL/min run={r}min gradient=0:{b0}%,{tg}:{b1}%\n'
            'chemlab run $I load mix1\nchemlab run $I flow on\njob=$(chemlab run $I run --json | jq -r .job)\nchemlab wait "$job" --max 30min\n'
            "chemlab run $I chromatogram --json | jq -r '.chromatogram.peaks | max_by(.height) | .rt_s' > {fn}\ncat {fn}").format(
                f=fmt(flow), r=run, b0=b0, b1=b1, tg=minutes(tg), fn=fname)
    return {'params': {'flow_mL_min': flow, 'run_min': run, 'b_start': b0, 'b_end': b1, 'gradient_min': tg, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Agilent 1260 LC (agilent_hplc1260): switch it on, set a method with %s mL/min flow, a %d min run and a '
                           'gradient from %d %% to %d %% B in %s min, load sample mix1, start the run with the mobile phase on, wait for it, '
                           'and write the retention time in seconds of the largest peak into %s.' % (fmt(flow), run, b0, b1, fmt(tg), fname)}


# ====================================================================== GC
def oven_prog(R, lo, hi, tmax):
    while True:
        t0 = grid(R, lo, hi, 5)
        h0 = pick(R, [0.5, 1, 2, 3])
        rate = pick(R, [5, 10, 15, 20, 25, 30, 40])
        t1 = grid(R, 150, 280, 10)
        h1 = pick(R, [0.5, 1, 2, 3, 5])
        total = h0 + (t1 - t0) / rate + h1
        if t1 - t0 >= 60 and total <= tmax:
            return t0, h0, rate, t1, h1, total


@gen('c02_gc_oven_program', 'oven program (initial, hold, rate, final, final hold), inlet temperature, split ratio, report file')
def c02(R):
    t0, h0, rate, t1, h1, total = oven_prog(R, 40, 80, 30)
    inlet = pick(R, [200, 220, 250, 280])
    split = pick(R, [10, 20, 25, 50, 100])
    fname = report_name(R, 'gc_peaks')

    def check(c):
        e = c.ev(GC)
        m = e.get('gc.method') or {}
        oven, inl = m.get('oven') or {}, m.get('inlet') or {}
        last = e.get('gc.last_run') or {}
        c.equal('the run of mix1 finished (not aborted)', (last.get('sample_id'), last.get('aborted')), ('mix1', False))
        c.near('oven start %d °C' % t0, oven.get('initial_K'), K0 + t0, 1e-6)
        c.near('initial hold %s min' % fmt(h0), oven.get('initial_time_s'), h0 * 60.0, 1e-6)
        c.near('ramp %d °C/min' % rate, oven.get('ramp_1_rate_K_s'), rate / 60, 1e-9)
        c.near('ramp to %d °C' % t1, oven.get('ramp_1_final_K'), K0 + t1, 1e-6)
        c.near('final hold %s min' % fmt(h1), oven.get('ramp_1_final_time_s'), h1 * 60.0, 1e-6)
        c.near('program ends after ramp 1', oven.get('ramp_2_rate_K_s'), 0.0, 1e-12)
        c.near('inlet %d °C' % inlet, inl.get('temperature_K'), K0 + inlet, 1e-6)
        c.near('split %d:1' % split, inl.get('split_ratio'), float(split), 1e-9)
        c.near('run length = program (%s min)' % fmt(total, 2), last.get('elapsed_s'), total * 60.0, 1.0)
        c.near('%s = number of peaks' % fname, c.number_file(fname), len(last.get('peaks') or []), 0)
    gold = ('I=agilent_gc8890b\nchemlab run $I method oven={t0}C:{h0}..{t1}C@{r}C/min:{h1} inlet={inl}C split={s}\n'
            'chemlab run $I load mix1\njob=$(chemlab run $I run --wait-ready 30min --json | jq -r .job)\nchemlab wait "$job" --max 2h\n'
            "chemlab run $I chromatogram --json | jq -r '.chromatogram.peaks | length' > {fn}\ncat {fn}").format(
                t0=t0, h0=minutes(h0), t1=t1, r=rate, h1=minutes(h1), inl=inlet, s=split, fn=fname)
    return {'params': {'oven_initial_C': t0, 'hold_min': h0, 'rate_C_min': rate, 'final_C': t1, 'final_hold_min': h1, 'inlet_C': inlet,
                       'split': split, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Agilent 8890 GC (agilent_gc8890b) run sample mix1 with the oven at %d °C for %s min, then %d °C/min to '
                           '%d °C held for %s min, inlet at %d °C and split %d:1. Start when the GC is ready, wait for the end of the run, '
                           'and write the number of peaks into %s.' % (t0, fmt(h0), rate, t1, fmt(h1), inlet, split, fname)}


@gen('c09_gc7890_recover_no_program', 'oven program of the manual injection (initial, hold, rate, final, final hold)')
def c09(R):
    t0, h0, rate, t1, h1, total = oven_prog(R, 50, 100, 15)

    def check(c):
        e = c.ev(GC7)
        om = e.get('oven.method') or {}
        ramps = om.get('ramps') or []
        c.near('a whole run (%s min) was made' % fmt(total, 2), e.get('run.last_s'), total * 60.0, 2.0)
        c.near('oven %d °C' % t0, om.get('temp_k'), K0 + t0, 1e-6)
        c.near('initial time %s min' % fmt(h0), om.get('initial_time_s'), h0 * 60.0, 1e-6)
        c.add('ramp 1: %d °C/min to %d °C, hold %s min' % (rate, t1, fmt(h1)), bool(ramps) and s_near(ramps[0]['rate'], rate / 60.0, 1e-9)
              and abs(ramps[0]['final'] - (K0 + t1)) < 1e-6 and abs(ramps[0]['final_time'] - h1 * 60.0) < 1e-6, ramps[:2])
        c.add('the run is over', e.get('run.state') in ('idle', 'post'), e.get('run.state'))
    gold = ('I=agilent_7890b_ssl_fid\nchemlab run $I run --json > r.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' r.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NO_PROGRAM"\' r.json >/dev/null; then\n'
            '  chemlab run $I method oven={t0}C:{h0}..{t1}C@{r}C/min:{h1}\n  chemlab run $I run --wait-ready 30min --json > r.json\nfi\n'
            'chemlab wait "$(jq -r .job r.json)" --max 1h\nchemlab run $I status').format(t0=t0, h0=minutes(h0), t1=t1, r=rate, h1=minutes(h1))
    return {'params': {'oven_initial_C': t0, 'hold_min': h0, 'rate_C_min': rate, 'final_C': t1, 'final_hold_min': h1},
            'check': check, 'gold': gold,
            'instruction': 'On the Agilent 7890B (agilent_7890b_ssl_fid) make one manual injection with the oven at %d °C for %s min, then '
                           '%d °C/min to %d °C held for %s min, and wait until the run is over.' % (t0, fmt(h0), rate, t1, fmt(h1))}


# ====================================================================== SFC
@gen('c03_sfc_recover_not_ready', 'flow, column temperature, modifier program (start %, hold, end %, ramp end), run time, UV wavelength, '
                                  'report file (the SFC is not ready when the run is started)')
def c03(R):
    flow = pick(R, [1.0, 1.5, 2.0, 2.5, 3.0])
    col = grid(R, 30, 50, 5)
    m0, th = pick(R, [2, 5, 10]), pick(R, [0.5, 1])
    m1, t2 = pick(R, [30, 40, 45, 50]), pick(R, [4, 5, 6])
    t3, run = t2 + 1, t2 + 2
    wl = pick(R, [210, 220, 254, 280])
    if (flow, col, m0, m1, t2, wl) == (1.5, 40, 2, 45, 5, 254):
        wl = 220
    fname = report_name(R, 'sfc')

    def check(c):
        e = c.ev(SFC)
        peaks = query(c, SFC, 'chromatogram.read', {}).get('peaks') or []
        want = max((p['area_au_s'] for p in peaks), default=None)
        c.near('%s = area of the largest peak' % fname, c.number_file(fname), want if want is not None else -1, 1e-9 + 1e-6 * abs(want or 0))
        c.near('flow %s mL/min' % fmt(flow), e.get('pump.flow_target_m3_s'), flow * ML_MIN, 1e-12)
        c.near('column %d °C' % col, e.get('column.target_k'), K0 + col, 1e-6)
        c.add('one injection ran to the end', e.get('run.count', 0) >= 1 and e.get('run.phase') == 'succeeded', (e.get('run.count'), e.get('run.phase')))
        mc = c.native(SFC, 'method.configure')
        a = (mc[-1][1].get('arguments') or {}) if mc else {}
        c.near('detection %d nm' % wl, a.get('wavelength_m'), wl * 1e-9, 1e-12)
        prog = [(x.get('time_s'), x.get('modifier_fraction')) for x in a.get('program') or []]
        want = [(0.0, m0), (th * 60.0, m0), (t2 * 60.0, m1), (t3 * 60.0, m1)]
        probe = sorted({0.0, th * 30.0, th * 60.0, (th * 60.0 + t2 * 60.0) / 2, t2 * 60.0, (t2 * 60.0 + t3 * 60.0) / 2, t3 * 60.0})
        c.add('modifier %d %% to %s min, up to %d %% at %d min, held to %d min' % (m0, fmt(th), m1, t2, t3),
              bool(prog) and all(s_near(piecewise(prog, x), piecewise([(p, f / 100.0) for p, f in want], x), 1e-6) for x in probe), prog)
        c.near('a %d min run' % run, e.get('run.elapsed_s'), run * 60.0, 1.0)
        st = s_calls(c, SFC, 'run.start')
        c.equal('the vial in drawer 1, position 1 was injected', (st[-1][3].get('drawer'), st[-1][3].get('position')) if st else None, (1, 1))
    gold = ('I=agilent_1260infinity\nchemlab run $I method flow={f}mL/min column-temp={col}C gradient=0:{m0}%,{th}:{m0}%,{t2}min:{m1}%,{t3}min:{m1}% '
            'run={run}min wl={wl}nm\nchemlab run $I flow on\nchemlab run $I run --pos 1:1 --json > r.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' r.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_READY"\' r.json >/dev/null; then\n'
            '  chemlab run $I run --pos 1:1 --wait-ready 15min --json > r.json\nfi\n'
            'chemlab wait "$(jq -r .job r.json)" --max 30min\n'
            "chemlab run $I chromatogram --json | jq -r '.chromatogram.peaks | max_by(.area) | .area' > {fn}\ncat {fn}").format(
                f=fmt(flow), col=col, m0=m0, th=minutes(th), t2=t2, m1=m1, t3=t3, run=run, wl=wl, fn=fname)
    return {'params': {'flow_mL_min': flow, 'column_C': col, 'mod_start': m0, 'hold_min': th, 'mod_end': m1, 'ramp_end_min': t2,
                       'run_min': run, 'wl_nm': wl, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Agilent 1260 SFC (agilent_1260infinity) set flow %s mL/min, column %d °C, modifier %d %% for %s min then up '
                           'to %d %% at %d min held to %d min, a %d min run and detection at %d nm. Start the pump and inject the vial in '
                           'drawer 1, position 1; if the instrument refuses, follow its fix. Write the area of the largest peak into %s.' % (
                               fmt(flow), col, m0, fmt(th), m1, t2, t3, run, wl, fname)}


# ====================================================================== IC
@gen('c04_ic_recover_flow_off', 'eluent concentration, integration window (one or both peaks), two standards (response), report file '
                                '(the pump is off)')
def c04(R):
    el = pick(R, [5, 10, 15, 25, 30])
    w0, w1 = pick(R, [(20, 40), (18, 30), (30, 42), (15, 45), (20, 30), (28, 40)])
    k = pick(R, [0.01, 0.015, 0.02, 0.025, 0.03, 0.04])            # area per mM (the source: 0.02)
    c1, c2 = sorted(R.sample([0.05, 0.1, 0.2, 0.5, 1.0], 2))
    a1, a2 = round(k * c1, 6), round(k * c2, 6)
    fname = report_name(R, 'ic')

    def check(c):
        want = query(c, IC, 'quantification.integrate', {'start_s': float(w0), 'stop_s': float(w1), 'calibration_s_m_s_per_mol_m3': k}).get('concentration_mol_m3')
        c.near('%s = concentration in mmol/L (window %d-%d s, response %s)' % (fname, w0, w1, fmt(k)), c.number_file(fname),
               want if want is not None else -1, 1e-6 + 1e-6 * abs(want or 0))
        e = c.ev(IC)
        c.near('eluent %d mM' % el, e.get('eluent.target_mol_m3'), float(el), 1e-9)
        c.equal('run finished', e.get('acquisition.phase'), 'succeeded')
    gold = ('I=thermo_dionexintegrion\nchemlab run $I method eluent={el}mM\nchemlab run $I run --json > r.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' r.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "FLOW_OFF"\' r.json >/dev/null; then\n  chemlab run $I flow on\n'
            '  chemlab run $I run --json > r.json\nfi\nchemlab wait "$(jq -r .job r.json)" --max 10min\n'
            'chemlab run $I quantify --standards {c1}mM={a1},{c2}mM={a2} --window {w0}s..{w1}s --json | jq -r .concentration_mol_m3 > {fn}\n'
            'cat {fn}').format(el=el, c1=fmt(c1), a1=fmt(a1), c2=fmt(c2), a2=fmt(a2), w0=w0, w1=w1, fn=fname)
    return {'params': {'eluent_mM': el, 'window_s': [w0, w1], 'response_per_mM': k, 'standards_mM': [c1, c2], 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Dionex Integrion (thermo_dionexintegrion) set the eluent to %d mM, run the loaded sample, and quantify the '
                           'peak area between %d s and %d s against two standards: %s mM gives area %s and %s mM gives area %s. Write the '
                           'concentration in mmol/L into %s.' % (el, w0, w1, fmt(c1), fmt(a1), fmt(c2), fmt(a2), fname)}


# ====================================================================== GC-IMS
@gen('c05_gcims_recover_gas_on', 'run time, injector temperature, report file (the method changes only with the gas off)')
def c05(R):
    run = pick(R, [120, 150, 180, 250, 300, 400])
    inj = pick(R, [60, 70, 80, 100, 110])
    fname = report_name(R, 'gcims', '.json')

    def check(c):
        e = c.ev(IMS)
        try:
            rec = json.loads(c.work_file(fname) or '{}')
        except ValueError:
            rec = {}
        tr = ((rec.get('chromatogram') or {}).get('trace') or {})
        c.add('%s holds the complete %d s trace' % (fname, run), bool((rec.get('chromatogram') or {}).get('complete')) and len(tr.get('x') or []) >= 0.95 * run,
              len(tr.get('x') or []))
        c.near('injector %d °C' % inj, e.get('injector.target_k'), K0 + inj, 1e-6)
        c.equal('run finished', e.get('acquisition.phase'), 'succeeded')
        c.near('run time %d s' % run, e.get('acquisition.elapsed_s'), float(run), 1.0)
    gold = ('I=gas_flavourspec25gc\nchemlab run $I method run={r}s inlet={i}C --json > m.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' m.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "GAS_ON"\' m.json >/dev/null; then\n  chemlab run $I flow off\n'
            '  chemlab run $I method run={r}s inlet={i}C\n  chemlab run $I flow on\nfi\n'
            'job=$(chemlab run $I run --wait-ready 30min --json | jq -r .job)\nchemlab wait "$job" --max 30min\n'
            'chemlab run $I chromatogram --save-to {fn}').format(r=run, i=inj, fn=fname)
    return {'params': {'run_s': run, 'injector_C': inj, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the FlavourSpec GC-IMS (gas_flavourspec25gc) set the run time to %d s and the injector to %d °C, then measure the '
                           'loaded headspace sample and save the chromatogram to %s.' % (run, inj, fname)}


# ====================================================================== AF4
@gen('c06_af4_job', 'detector flow, injection volume, report file')
def c06(R):
    flow = pick(R, [0.5, 0.8, 1.2, 1.5])
    vol = pick(R, [10, 20, 30, 50, 100])
    fname = report_name(R, 'af4', '.json')

    def check(c):
        e = c.ev(AF4)
        c.equal('the separation completed', e.get('run.state'), 'completed')
        c.near('detector flow %s mL/min' % fmt(flow), (e.get('method.summary') or {}).get('detector_flow_m3_s'), flow * ML_MIN, 1e-12)
        js = jobs_of(c, AF4)
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in js), [(j.handle, j.state) for j in js])
        try:
            rec = json.loads(c.work_file(fname) or '{}')
        except ValueError:
            rec = {}
        tr = ((rec.get('chromatogram') or {}).get('trace') or {})
        c.add('%s holds the fractogram' % fname, len(tr.get('x') or []) > 1000, len(tr.get('x') or []))
        sl = e.get('sample.loaded') or {}                    # (strict: the injected sample from the state, not a capability guess)
        c.add('%d µL injected' % vol, sl.get('sample_id') == 'unknown_1' and s_near(sl.get('volume_m3'), vol * 1e-9, 1e-12), sl)
        job_status_checked(c, AF4)
    gold = ('I=wyatt_eclipseaf4\nchemlab run $I method flow={f}mL/min\nchemlab run $I load unknown_1 --volume {v}uL\n'
            'job=$(chemlab run $I run --json | jq -r .job)\nchemlab status "$job"\nchemlab wait "$job" --max 2h\n'
            'chemlab run $I chromatogram --save-to {fn}').format(f=fmt(flow), v=vol, fn=fname)
    return {'params': {'detector_flow_mL_min': flow, 'volume_uL': vol, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the Eclipse AF4 (wyatt_eclipseaf4) use the default elution programme with a detector flow of %s mL/min, inject '
                           '%d µL of the provided sample unknown_1, start the separation as a job, check its status once, wait for it and save '
                           'the fractogram to %s.' % (fmt(flow), vol, fname)}


# ====================================================================== CE
def ce_steps(rinse_s, inj_s, kv, sep_s):
    return json.dumps([
        {'type': 'rinse', 'inlet': 'BI:A1', 'outlet': 'BO:A1', 'pressure_pa': 137895.14586336, 'duration_s': float(rinse_s)},
        {'type': 'inject', 'injection_mode': 'pressure', 'inlet': 'SI:A1', 'outlet': 'BO:B1', 'pressure_pa': 3447.378646584, 'duration_s': float(inj_s)},
        {'type': 'separate', 'inlet': 'BI:B1', 'outlet': 'BO:B1', 'control': 'voltage', 'voltage_v': kv * 1000.0, 'current_limit_a': 0.0003,
         'ramp_s': 10.0, 'duration_s': float(sep_s)}], separators=(',', ':'))


@gen('c07_ce_recover_lamp', 'rinse time, injection time, separation voltage and time, UV wavelength, report file (the lamp is off)')
def c07(R):
    rinse = pick(R, [60, 120, 180])
    inj = pick(R, [3, 5, 8, 10])
    kv = pick(R, [20, 25, 30])
    sep = pick(R, [8, 10, 12, 15])
    wl = pick(R, [214, 220, 254])          # (at 200 nm the runtime finds no benzoic acid peak)
    if (rinse, inj, kv, sep, wl) == (120, 5, 25, 10, 214):
        wl = 220
    fname = report_name(R, 'ce')

    def check(c):
        e = c.ev(CE)
        peaks = query(c, CE, 'electropherogram.read', {}).get('peaks') or []
        want = max(peaks, key=lambda p: p['height_au'])['migration_time_s'] if peaks else None
        c.near('%s = migration time of the main peak (s)' % fname, c.number_file(fname), want if want is not None else -1, 0.01)
        c.equal('the CE run finished', e.get('cycle.phase'), 'succeeded')
        c.near('detection %d nm' % wl, e.get('detector.wavelength_m'), wl * 1e-9, 1e-15)
        mc = c.native(CE, 'method.configure')
        st = ((mc[-1][1].get('arguments') or {}).get('steps') or []) if mc else []
        sep_ = [s for s in st if s.get('type') == 'separate']
        c.add('separation %d kV for %d min' % (kv, sep), bool(sep_) and abs(sep_[0].get('voltage_v', 0) - kv * 1000) < 1e-6
              and abs(sep_[0].get('duration_s', 0) - sep * 60) < 1e-6, sep_)
        got = (s_last(c, CE, 'method.configure', before='run.start') or {}).get('steps') or []
        c.add('the method is the asked rinse / injection / separation', _same_steps(got, json.loads(ce_steps(rinse, inj, kv, sep * 60))), got)
    steps = ce_steps(rinse, inj, kv, sep * 60)
    gold = ("I=sciex_pa800\nchemlab run $I method steps='%s' wl=%dnm\nchemlab run $I run --json > r.json; rc=$?\n"
            "jq -r '.error.code + \": \" + .error.fix' r.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_READY"\' r.json >/dev/null; then\n  chemlab run $I method lamp=on\n'
            '  chemlab run $I run --wait-ready 10min --json > r.json\nfi\nchemlab wait "$(jq -r .job r.json)" --max 1h\n'
            "chemlab run $I chromatogram --json | jq -r '.chromatogram.peaks | max_by(.height) | .rt_s' > %s\ncat %s") % (steps, wl, fname, fname)
    return {'params': {'rinse_s': rinse, 'inject_s': inj, 'kV': kv, 'separation_min': sep, 'wl_nm': wl, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the PA 800 Plus (sciex_pa800) run this CE method: rinse %d s at 20 psi from BI:A1 to BO:A1, pressure injection '
                           '%d s at 0.5 psi from SI:A1 (outlet BO:B1), separation at %d kV for %d min from BI:B1 to BO:B1 (10 s ramp, 300 µA '
                           'limit), UV detection at %d nm. Write the migration time in seconds of the main peak into %s.' % (
                               rinse, inj, kv, sep, wl, fname)}


# ====================================================================== gel
@gen('c08_gel_run', 'lane, sample volume, constant voltage and run time (V x t 3000-7000 V min), report file')
def c08(R):
    lane = R.randint(1, 10)
    vol = pick(R, [5, 10, 15, 20])
    v, t = pick(R, [(v, t) for v in (100, 120, 150, 180, 200, 250) for t in (20, 25, 30, 35, 40, 45, 50, 60) if 3000 <= v * t <= 7000])
    if (lane, v, t) == (2, 200, 35):
        lane = 3
    fname = report_name(R, 'gel')

    def check(c):
        e = c.ev(GEL)
        front = query(c, GEL, 'gel.observe', {'position': 1}).get('dye_front_m')
        c.near('%s = dye front in mm' % fname, c.number_file(fname), front * 1000 if front is not None else -1, 0.05)
        rec = query(c, GEL, 'measurement.result', {'record_id': e.get('result.last_record_id') or 'none'})
        st = rec.get('settings') or {}
        c.equal('the run completed', rec.get('status'), 'completed')
        c.equal('constant %d V for %d min' % (v, t), (st.get('constant'), st.get('voltage_v'), st.get('time_s')), ('voltage', float(v), t * 60.0))
        lanes = {ln['lane']: sorted({b.get('species') for b in ln.get('bands') or []}) for ln in
                 (query(c, GEL, 'gel.inspect', {'gel_id': 'gel_a'}).get('lanes') or [])}
        c.equal('the lysate proteins are in lane %d only' % lane, {k: x for k, x in lanes.items() if x}, {lane: ['bsa', 'lysozyme_hen', 'ovalbumin']})
        ld = [x[3] for x in s_calls(c, GEL, 'sample.load') if x[3].get('sample_id') == 'lysate_1']
        c.add('%d µL of lysate_1 loaded' % vol, bool(ld) and s_near(ld[-1].get('volume_m3'), vol * 1e-9, 1e-12), ld[-1:])
    gold = ('I=biorad_miniprotean\nchemlab run $I method voltage={v}V run={t}min constant=voltage\n'
            'chemlab run $I load lysate_1 --pos 1 --lane {l} --volume {vol}uL\njob=$(chemlab run $I run --json | jq -r .job)\n'
            'chemlab wait "$job" --max 2h\n'
            "chemlab run $I chromatogram --json | jq -r '.chromatogram.extra.dye_front_m * 1000' > {fn}\ncat {fn}").format(
                v=v, t=t, l=lane, vol=vol, fn=fname)
    return {'params': {'lane': lane, 'volume_uL': vol, 'voltage_V': v, 'time_min': t, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the Mini-PROTEAN Tetra (biorad_miniprotean) load %d µL of sample lysate_1 into lane %d of the gel at position 1, '
                           'run at constant %d V for %d min, wait for the end and write how far the dye front moved, in mm, into %s.' % (
                               vol, lane, v, t, fname)}


# ====================================================================== CPC
@gen('c10_cpc_cancel_job', 'how long the separation runs before it is cancelled (it is checked, then cancelled after N minutes)')
def c10(R):
    wait_min = pick(R, [1, 2, 3, 5, 8, 10])

    def check(c):
        e = c.ev(CPC)
        c.equal('the CPC run is cancelled', e.get('cycle.phase'), 'cancelled')
        js = jobs_of(c, CPC)
        c.add('the class job was cancelled', any(j.state == 'cancelled' for j in js), [(j.handle, j.state) for j in js])
        starts = [e_['sim_time_s'] for e_ in c.lab.core.log.entries if e_['argv'][1:4] == ['run', CPC, 'run'] and e_['exit'] == 0]
        cancels = [e_['sim_time_s'] for e_ in c.lab.core.log.entries if e_['argv'][1:2] == ['cancel'] and e_['exit'] == 0]
        ran = (cancels[-1] - starts[0]) if starts and cancels else None
        c.add('it ran %d min (± 1 min) before the cancel' % wait_min, ran is not None and wait_min * 60 - 5 <= ran <= wait_min * 60 + 60, ran)
        job_status_checked(c, CPC)
    gold = ('I=gilson_cpc250\njob=$(chemlab run $I run --json | jq -r .job)\nchemlab status "$job"\nchemlab wait %d\n'
            'chemlab status "$job"\nchemlab cancel "$job"\nchemlab run $I status') % (wait_min * 60)
    return {'params': {'wait_min': wait_min}, 'check': check, 'gold': gold,
            'instruction': 'Start the CPC 250 (gilson_cpc250) separation with its current method as a job and check that it is running. Let '
                           'it run for %d minute%s while you check the solvent bottles, then cancel it: the wrong solvent system was loaded.' % (
                               wait_min, '' if wait_min == 1 else 's')}
