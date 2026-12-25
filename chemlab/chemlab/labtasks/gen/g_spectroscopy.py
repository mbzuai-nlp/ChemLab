"""Spectroscopy generators (source: compile/tasks/spectroscopy_tasks.py; world: spectroscopy_world.py).

Values (contract ranges, narrowed to the worlds' samples; reported peaks are checked against the instruments' own spectra):
* Hach DR6000: scans 350-480 nm to 560-750 nm (around the sample's 520 nm band), 1 / 2 / 5 nm steps.
* J-1500: blank ranges 220-238 nm down to 180-200 nm (the twin's CD data span 175-240 nm), 0.5-2 nm steps; nitrogen purge 3-10 L/min.
* J-1500 structure estimate: helix or beta-sheet fraction (the fit of the instrument's own analysis).
* FT/IR-4700: 400-600 cm-1 to 3500-4000 cm-1, 1-16 cm-1 resolution (ethanol's strongest band, C-O stretch near 1050 cm-1, inside).
* Spinsolve 80: 1H with 1-32 scans.
* ESR5000: g reported to 4 decimals or as the field-independent value rounded to 3.
* NRS-5500: 150-300 cm-1 to 900-1250 cm-1 around the quartz band at 464 cm-1 (the sample's reference data end near 100 / 1300 cm-1).
* minispec mq20: the VT unit left at 25-45 °C; T1 (inversion recovery) or T2 (CPMG) in ms or s.
* FP-8350: emission maximum in nm or as wavenumber (cm-1).
* FLS1000: emission 510-530 nm, a start lifetime of 2-6 ns, the lifetime in ns or ps.
"""
import json

from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from ...compile.tasks import spectroscopy_world as W
from ...compile.tasks.spectroscopy_tasks import (ex, ev_call, cfg, w_j1500_ready, w_fp_ready, w_esr_ready, w_fls_irf_file, DR, J15, FP, IR, NRS,
                                                 FLS, NMR, ESR, MQ, nmr_window_checks)


@gen('sp01_uvvis_scan', 'scan start / end / step, report unit (nm / µm) and file')
def sp01(R):
    a, b = grid(R, 350, 480, 10), grid(R, 560, 750, 10)
    step = pick(R, [1, 2, 5])
    if (a, b, step) in ((400, 700, 2), (420, 600, 2)):     # the source task's 
        step = 5
    while (b - a) % step:
        b += 1
    fname = report_name(R, 'lambda_max')

    def check(c):
        e = c.ev(DR)
        scan = e.get('dr.scan') or {}
        wl, ab = scan.get('wavelength_m') or [], scan.get('absorbance') or []
        want = wl[max(range(len(ab)), key=lambda i: ab[i])] * 1e9 if ab else None
        c.near('%s = wavelength of maximum absorbance (nm, ±%d)' % (fname, step), c.number_file(fname), want if want else -1, max(step, 1) + 0.01)
        c.add('a scan was read against a zero', bool(wl) and e.get('dr.zero') is not None, len(wl))
        c.near('scan starts at %d nm' % a, wl[0] if wl else None, a * 1e-9, 1e-12)
        c.near('scan ends at %d nm' % b, wl[-1] if wl else None, b * 1e-9, 1e-12)
        c.near('%d nm steps' % step, (wl[1] - wl[0]) if len(wl) > 1 else None, step * 1e-9, 1e-13)
        c.equal('the sample cuvette is in (it was read after the zero)', e.get('sample.id'), 'sample_01')
        z_ = s_calls(c, DR, 'reading.zero')
        ld_ = [x for x in s_calls(c, DR, ('sample.load', 'sample.unload')) if z_ and x[0] < z_[-1][0]]
        c.equal('the zero was taken on blank_01', (ld_[-1][2], ld_[-1][3].get('sample_id')) if ld_ else None, ('sample.load', 'blank_01'))
    gold = ('I=hach_dr6000\nchemlab run $I method from={a}nm to={b}nm step={s}nm\nchemlab run $I open lid && chemlab run $I load blank_01 && chemlab run $I close lid\n'
            'chemlab run $I blank\nchemlab run $I open lid && chemlab run $I unload && chemlab run $I load sample_01 && chemlab run $I close lid\n'
            "chemlab run $I measure\nchemlab run $I spectrum --json | jq -r '.max.at' > {f}\ncat {f}").format(a=a, b=b, s=step, f=fname)
    return {'params': {'from_nm': a, 'to_nm': b, 'step_nm': step, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'On the Hach DR6000 (hach_dr6000), record the absorbance spectrum of the cuvette sample_01 from %d to %d nm in %d nm steps '
                           'against the blank cuvette blank_01, and write the wavelength of maximum absorbance (nm) into %s.' % (a, b, step, fname)}


@gen('sp02_cd_blank_purge', 'blank range and step, purge flow (the nitrogen purge is not ready; below ~186 nm (3 L/min) or ~182 nm (5-10 L/min) the purge is too low: INSUFFICIENT_PURGE, raise to 15 L/min)')
def sp02(R):
    a = pick(R, [220, 226, 230, 234, 238])   # the twin's CD data: 175..240 nm, the method must stay inside ~177..238 nm
    b = pick(R, [180, 184, 186, 190, 196, 200])   # even differences: whole numbers of 0.5 / 1 / 2 nm steps
    step = pick(R, [0.5, 1, 2])
    if (a, b, step) == (235, 190, 1):
        step = 2
    elif (a, b, step) == (226, 200, 2):     # the source task's
        step = 1
    n = int(round((a - b) / step)) + 1
    flow = pick(R, [3, 5, 8, 10])

    def check(c):
        e = c.ev(J15)
        c.equal('a blank scan completed', (e['scan.kind'], e['scan.phase']), ('blank', 'succeeded'))
        c.add('purge running and the air flushed', e['purge.ready'] and e['purge.flow_std_m3_s'] > 0, e['purge.flow_std_m3_s'])
        c.add('lamp on', e['lamp.enabled'])
        c.equal('%d points (%d..%d nm, %s nm)' % (n, a, b, fmt(step)), e['scan.completed_points'], n)
        c.add('the blank is valid for the current method', e['blank.ready'])
        c.add('purge at least %d L/min' % flow, e['purge.flow_std_m3_s'] >= flow / 60000.0 - 1e-9, e['purge.flow_std_m3_s'])
        m_ = s_last(c, J15, 'method.configure', before='acquisition.start') or {}     # (as the source task)
        c.add('method %d to %d nm in %s nm steps' % (a, b, fmt(step)), s_near(m_.get('start_m'), a * 1e-9, 1e-12) and s_near(m_.get('stop_m'), b * 1e-9, 1e-12)
              and s_near(m_.get('interval_m'), step * 1e-9, 1e-13), (m_.get('start_m'), m_.get('stop_m'), m_.get('interval_m')))
    gold = ('I=jasco_j1500\nchemlab run $I power on\nchemlab run $I source on --wait --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "PURGE_NOT_READY"\' s.json >/dev/null; then\n  chemlab run $I purge {q}L/min --wait\n'
            '  chemlab run $I source on --wait\nfi\nchemlab run $I close lid\nchemlab run $I method from={a}nm to={b}nm step={s}nm\n'
            'chemlab run $I blank --wait --json > b.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "INSUFFICIENT_PURGE"\' b.json >/dev/null; then\n  jq -r .error.fix b.json\n'
            '  chemlab run $I purge 15L/min --wait\n  chemlab run $I blank --wait\nfi\nchemlab run $I status').format(q=flow, a=a, b=b, s=fmt(step))
    return {'params': {'from_nm': a, 'to_nm': b, 'step_nm': step, 'purge_L_min': flow}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'The JASCO J-1500 CD spectrometer (jasco_j1500) is off; the solvent blank cell is already in the holder. Get it ready (purge the '
                           'optics with nitrogen at %d L/min if it needs a purge) and record the blank from %d to %d nm in %s nm steps.' % (flow, a, b, fmt(step))}


@gen('sp03_cd_structure', 'reported structure fraction (helix / beta-sheet / turn), report file')
def sp03(R):
    what = pick(R, ['Helix', 'Helix', 'Sheet', 'Turn'])
    fname = report_name(R, what.lower())

    def check(c):
        e = c.ev(J15)
        fit = ev_call(c.lab, J15, 'structure.fit', {'residue_concentration_mol_m3': 0.2, 'path_length_m': 0.001}, 'fit')
        fr = (fit or {}).get('fractions', {})
        key = next((k for k in fr if k.lower().startswith(what.lower()[:4])), what)
        want = fr.get(key)
        c.near('%s = %s fraction of the fit (±0.01)' % (fname, what.lower()), c.number_file(fname), want if want is not None else -1, 0.01)
        c.equal('the sample scan completed', (e['scan.kind'], e['scan.phase']), ('sample', 'succeeded'))
        c.add('the evaluator can fit the measured spectrum', want is not None, fit)
    gold = ('I=jasco_j1500\nchemlab run $I status\nchemlab run $I measure --wait --max 30min\nchemlab run $I spectrum\n'
            "chemlab run $I analyze structure conc=0.2mM path=1mm --json | jq -r '.result.fractions | to_entries[] | select(.key | ascii_downcase | startswith(\"{k}\")) | .value' > {f}\n"
            'cat {f}').format(k=what.lower()[:4], f=fname)
    return {'params': {'fraction': what, 'file': fname}, 'config': cfg, 'world': w_j1500_ready, 'check': check, 'gold': gold,
            'instruction': 'On the JASCO J-1500 (jasco_j1500) the operator has recorded the blank with the standard method and put the protein sample in '
                           '(0.2 mM residue concentration, 1 mm cell). Measure its CD spectrum with that method and write the %s fraction (0..1) of the '
                           'secondary-structure estimate into %s.' % ({'Helix': 'helix', 'Sheet': 'beta-sheet', 'Turn': 'turn'}[what], fname)}


@gen('sp04_ftir_atr', 'range, resolution, report file (no sampling accessory installed)')
def sp04(R):
    a = pick(R, [400, 450, 500, 600])
    b = pick(R, [3500, 3800, 4000])
    res = pick(R, [1, 2, 8, 16])
    if (a, b, res) == (600, 3800, 8):     # the source task's (was 400 / 4000 / 4, the help example)
        res = 16
    fname = report_name(R, 'band')

    def check(c):
        e = c.ev(IR)
        c.near('%s = strongest band about 1050 cm-1 (±15)' % fname, c.number_file(fname), 1050.0, 15.0)
        c.equal('ATR accessory installed', e['accessory.mode'], 'atr')
        c.add('a background with the current method', e['background.ready'])
        c.equal('ethanol_01 measured', (e['sample.id'], e['measurement.count'] >= 1), ('ethanol_01', True))
        c.near('resolution %d cm-1' % res, e['method.resolution_m_inv'], res * 100.0, 1e-9)
        c.near('range starts at %d cm-1' % a, e['method.start_wavenumber_m_inv'], a * 100.0, 1e-6)
        c.near('range ends at %d cm-1' % b, e.get('method.stop_wavenumber_m_inv'), b * 100.0, 1e-6)
    gold = ('I=jasco_ftir4700\nchemlab run $I power on\nchemlab run $I method from={a}cm-1 to={b}cm-1 resolution={r}cm-1\nchemlab run $I open lid\n'
            'chemlab run $I load ethanol_01 --json > l.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NO_ACCESSORY"\' l.json >/dev/null; then\n  jq -r .error.fix l.json\n'
            '  chemlab call $I accessory.install --mode atr\nfi\nchemlab run $I close lid\nchemlab run $I blank\n'
            "chemlab run $I open lid && chemlab run $I load ethanol_01 && chemlab run $I close lid\nchemlab run $I measure\n"
            "chemlab run $I spectrum --json | jq -r '.max.at' > {f}\ncat {f}").format(a=a, b=b, r=res, f=fname)
    return {'params': {'from_cm': a, 'to_cm': b, 'resolution_cm': res, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Record the FT-IR spectrum of the sample ethanol_01 on the JASCO FT/IR-4700 (jasco_ftir4700) from %d to %d cm-1 at %d cm-1 '
                           'resolution, with a background first. Use the ATR accessory. Write the wavenumber (cm-1) of the strongest band into %s.' % (a, b, res, fname)}


@gen('sp05_nmr_window', 'number of scans, report file (the default spectral window folds the signals: widen it)')
def sp05(R):
    # the Spinsolve twin acquires lines outside the window and they fold back (runtime 1.1.3; before it refused the
    # start); the checker asks for a window holding every 1H line of the sample (spectroscopy_tasks.nmr_window_checks)
    scans = pick(R, [1, 2, 4, 16, 32])
    fname = report_name(R, 'nmr', '.json')

    def check(c):
        nmr_window_checks(c, fname, scans)
    gold = ('I=magritek_spinsolve80\nchemlab run $I power on\nchemlab run $I load ethanol_01\nchemlab run $I method nucleus=1H scans={n}\n'
            'chemlab wait "$(chemlab run $I measure --json | jq -r .job)" --max 30min\n'
            'chemlab run $I spectrum --json --full > s.json\n'
            'if jq -e \'(.x2 | min) > 0 or (.x2 | max) < 12\' s.json >/dev/null; then\n'
            '  chemlab run $I method points=512 time=0.5s\n  chemlab wait "$(chemlab run $I measure --json | jq -r .job)" --max 30min\nfi\n'
            'chemlab run $I spectrum --save-to {f}').format(n=scans, f=fname)
    return {'params': {'scans': scans, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Insert the tube ethanol_01 into the Spinsolve 80 (magritek_spinsolve80), record a 1H spectrum with %d scan%s in which every '
                           'signal of the sample appears at its true chemical shift (none folded back into the spectral window), and save the spectrum '
                           'record as %s.' % (scans, '' if scans == 1 else 's', fname)}


@gen('sp06_epr_g', 'decimals of the reported g value (3 / 4), report file (the microwave bridge is off)')
def sp06(R):
    dec = pick(R, [3, 4, 4])
    fname = report_name(R, 'g')

    def check(c):
        e = c.ev(ESR)
        sp = ev_call(c.lab, ESR, 'spectrum.read', {}, 'sp') or {}
        c.near('%s = 2.0055 (±%s)' % (fname, '0.0005' if dec == 4 else '0.001'), c.number_file(fname), 2.0055, 0.0005 if dec == 4 else 0.001)
        c.equal('the sample scan completed', (sp.get('kind'), e['scan.phase']), ('sample', 'succeeded'))
    gold = ('I=bruker_magnettechesr5000\nchemlab run $I measure --wait --json > m.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "SOURCE_OFF"\' m.json >/dev/null; then\n  chemlab run $I source on\n  chemlab run $I measure --wait\nfi\n'
            "chemlab run $I spectrum\nchemlab run $I analyze g-factor --json | jq -r '.result.g_apparent * {p} | round / {p}' > {f}\ncat {f}").format(
                p=10 ** dec, f=fname)
    return {'params': {'decimals': dec, 'file': fname}, 'config': cfg, 'world': w_esr_ready, 'check': check, 'gold': gold,
            'instruction': 'On the Bruker ESR5000 (bruker_magnettechesr5000) the operator has recorded the blank and put the radical sample in with the lid '
                           'closed. Measure its EPR spectrum with the current method and write its g value (%d decimals) into %s.' % (dec, fname)}


@gen('sp07_raman_job', 'spectral range, report file')
def sp07(R):
    a = pick(R, [150, 175, 200, 250, 300])   # the sample's reference data cover ~150..1250 cm-1 (100 or 1300 refused: SOURCE_COVERAGE)
    b = pick(R, [900, 1000, 1100, 1200, 1250])
    if (a, b) == (200, 1100):
        b = 1200
    elif (a, b) == (175, 1000):     # the source task's
        b = 900
    fname = report_name(R, 'peak')

    def check(c):
        e = c.ev(NRS)
        c.near('%s = quartz band at 464 cm-1 (±3)' % fname, c.number_file(fname), 464.0, 3.0)
        c.equal('a spectrum completed', e['scan.phase'], 'succeeded')
        c.add('door closed, laser on', (not e['door.opened']) and e['laser.enabled'])
        jobs = [j for j in getattr(c.lab.core, 'class_jobs', {}).values() if j.instrument == NRS]
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in jobs), [(j.handle, j.state) for j in jobs])
        asked = [x['argv'][1:3] for x in c.lab.core.log.entries if x['argv'][1:2] == ['status'] and len(x['argv']) > 2]
        c.add('the job status was checked', any(q[1].startswith('job-') for q in asked), asked)
        m_ = s_last(c, NRS, 'method.configure', before='acquisition.start') or {}
        c.add('range %d to %d cm-1' % (a, b), s_near(m_.get('start_m_inv'), a * 100.0, 1e-6) and s_near(m_.get('stop_m_inv'), b * 100.0, 1e-6),
              (m_.get('start_m_inv'), m_.get('stop_m_inv')))
    gold = ('I=jasco_nrs5500\nchemlab run $I power on\nchemlab run $I close door\nchemlab run $I source on\nchemlab run $I method from={a}cm-1 to={b}cm-1\n'
            'job=$(chemlab run $I measure --json | jq -r .job)\nchemlab status "$job"\nchemlab wait "$job" --max 20min\n'
            "chemlab run $I spectrum --json | jq -r '.max.at' > {f}\ncat {f}").format(a=a, b=b, f=fname)
    return {'params': {'from_cm': a, 'to_cm': b, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Record the Raman spectrum of the mineral on the stage of the JASCO NRS-5500 (jasco_nrs5500) from %d to %d cm-1. Start the '
                           'measurement as a job, check its status, then wait for it. Write the Raman shift (cm-1) of the strongest peak into %s.' % (a, b, fname)}


@gen('sp08_td_nmr_t1', 'where the VT unit was left (25-45 °C), relaxation measured (T1 / T2), report unit (ms / s) and file')
def sp08(R):
    left = pick(R, [25, 28, 30, 33, 40, 45])
    seq = pick(R, ['inversion_recovery', 'inversion_recovery', 'cpmg'])
    unit = pick(R, ['ms', 'ms', 's'])
    qty = 'T1' if seq == 'inversion_recovery' else 'T2'
    fname = report_name(R, qty.lower())

    def world(lab):
        # since fix round E the minispec refuses set points while switched off: the previous user had it on, set the VT unit, and
        # switched it off again (the source world w_mq_warm sets the temperature while off and now fails PRECONDITION_FAILED)
        w = W.World(lab.backend, MQ, 'mq')
        w.op('power.set', {'enabled': True})
        w.op('thermal.set_temperature', {'temperature_k': 273.15 + left})
        w.wait(120)
        w.op('power.set', {'enabled': False})

    def check(c):
        e = c.ev(MQ)
        fit = ev_call(c.lab, MQ, 'relaxation.fit', {}, 'fit')
        want = (fit or {}).get('time_s')
        k = 1000.0 if unit == 'ms' else 1.0
        c.near('%s = %s of the fit in %s' % (fname, qty, unit), c.number_file(fname), want * k if want else -1, 1.0 if unit == 'ms' else 0.001)
        c.near('VT back at 37 °C', e['thermal.target_k'], 310.15, 1e-6)
        c.equal('the run completed', e['scan.phase'], 'succeeded')
        c.equal('it was a %s run' % qty, (fit or {}).get('quantity'), qty)
    gold = ('I=bruker_minispecmq20\nchemlab run $I power on\nchemlab run $I close lid\nchemlab run $I method sequence={s}\n'
            'chemlab run $I measure --wait --json > m.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "TEMPERATURE"\' m.json >/dev/null; then\n  chemlab run $I set-temp 37C --wait\n'
            "  chemlab run $I measure --wait --max 10min\nfi\nchemlab run $I analyze relaxation --json | jq -r '.result.time_s * {k}' > {f}\ncat {f}").format(
                s=seq, k='1000' if unit == 'ms' else '1', f=fname)
    return {'params': {'vt_left_C': left, 'sequence': seq, 'unit': unit, 'file': fname}, 'config': cfg, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'The Gd-chelate tube is in the minispec mq20 (bruker_minispecmq20); its reference temperature is 37 °C. Measure %s by %s (standard '
                           'settings) and write %s in %s into %s.' % (qty, 'inversion recovery' if qty == 'T1' else 'a CPMG echo train', qty, unit, fname)}


@gen('sp09_fluorescence_max', 'report unit (nm / cm-1) and file')
def sp09(R):
    unit = pick(R, ['nm', 'cm-1'])
    fname = report_name(R, 'em')

    def check(c):
        e = c.ev(FP)
        sp = ev_call(c.lab, FP, 'spectrum.read', {}, 'sp') or {}
        pts = sp.get('points') or []
        best = max(pts, key=lambda p: p.get('intensity') or -1e9) if pts else {}
        nm = (best.get('emission_m') or 0) * 1e9
        want = nm if unit == 'nm' else (1e7 / nm if nm else -1)
        c.near('%s = emission maximum of the measured spectrum (%s)' % (fname, unit), c.number_file(fname), want, 0.6 if unit == 'nm' else 0.6e7 / max(nm, 1) ** 2)
        c.equal('the sample scan completed', (sp.get('kind'), e['scan.phase']), ('sample', 'succeeded'))
        c.near('the method was not changed (530..600 nm)', pts[0].get('emission_m') if pts else None, 5.3e-07, 1e-12)
    jqf = '.max.at' if unit == 'nm' else '10000000 / .max.at'
    gold = ("I=jasco_fp8350\nchemlab run $I status\nchemlab run $I measure --wait\nchemlab run $I spectrum --json | jq -r '%s' > %s\ncat %s") % (jqf, fname, fname)
    return {'params': {'unit': unit, 'file': fname}, 'config': cfg, 'world': w_fp_ready, 'check': check, 'gold': gold,
            'instruction': 'On the JASCO FP-8350 (jasco_fp8350) the blank has been recorded and the dye sample is in. Measure its emission spectrum with the '
                           'method used for the blank (do not change it) and write the emission maximum %s into %s.' % (
                               '(nm)' if unit == 'nm' else 'as a wavenumber (cm-1)', fname)}


@gen('sp10_tcspc_lifetime', 'emission wavelength, start lifetime of the fit, report unit (ns / ps) and file')
def sp10(R):
    em = pick(R, [510, 515, 525, 530])
    tau0 = pick(R, [2, 3, 5, 6])
    unit = pick(R, ['ns', 'ns', 'ps'])
    if (em, tau0) == (525, 3):     # the source task's (was 519 nm / 4 ns, the help examples)
        tau0 = 2
    fname = report_name(R, 'tau')

    def check(c):
        e = c.ev(FLS)
        rec = ev_call(c.lab, FLS, 'result.read', {}, 'res') or {}
        h = (rec.get('histograms') or [{}])[-1]
        irf = json.loads(c.work_file('irf.json') or '{}').get('record', {}).get('histograms', [{}])[-1]
        fit = ev_call(c.lab, FLS, 'lifetime.fit', {'histogram': h, 'irf_histogram': irf, 'initial_lifetimes_s': [tau0 * 1e-9]}, 'fit') or {}
        want = (fit.get('lifetimes_s') or [None])[0]
        k = 1e9 if unit == 'ns' else 1e12
        c.near('%s = lifetime of the reconvolution fit in %s' % (fname, unit), c.number_file(fname), want * k if want else -1, 0.05 * k / 1e9)
        c.equal('a decay (not an IRF) at %d nm' % em, (h.get('response_kind'), round((h.get('emission_wavelength_m') or 0) * 1e9, 3)), ('decay', float(em)))
        c.equal('a decay completed', e['scan.phase'], 'succeeded')
        c.add('the evaluator can fit the decay', want is not None, fit.get('warning'))
        std = ex(c.lab, FLS, 'method.configure')
        m_ = s_last(c, FLS, 'method.configure', before='acquisition.start') or {}
        diff = {k_: (m_.get(k_), v_) for k_, v_ in std.items() if k_ != 'emission_wavelength_m' and not (
            s_near(m_.get(k_), v_, 1e-9 * abs(v_) + 1e-15) if isinstance(v_, (int, float)) and not isinstance(v_, bool) else m_.get(k_) == v_)}
        c.add('the decay used the standard method (only the emission changed)', bool(m_) and not diff, diff or m_.get('emission_wavelength_m'))
        fa = s_last(c, FLS, 'lifetime.fit') or {}     # (as the source task)
        c.add('the fit started from %d ns' % tau0, s_near((fa.get('initial_lifetimes_s') or [None])[0], tau0 * 1e-9, 1e-12), fa.get('initial_lifetimes_s'))
    gold = ('I=edinburgh_fls1000tcspc\nchemlab run $I status\nchemlab run $I method em={em}nm\nchemlab run $I measure --wait\nchemlab run $I spectrum --save-to decay.json\n'
            "chemlab run $I analyze lifetime irf=irf.json tau={t}ns --json | jq -r '.result.lifetimes_s[0] * {k}' > {f}\ncat {f}").format(
                em=em, t=tau0, k='1e9' if unit == 'ns' else '1e12', f=fname)
    return {'params': {'em_nm': em, 'tau0_ns': tau0, 'unit': unit, 'file': fname}, 'config': cfg, 'world': w_fls_irf_file, 'check': check, 'gold': gold,
            'main': 'a decay (not an IRF)',
            'instruction': 'The IRF of the Edinburgh FLS1000 (edinburgh_fls1000tcspc), measured with the standard method, is in irf.json. The fluorescent '
                           'reference is now in the holder. Record its decay with the standard method at %d nm emission, fit a single-exponential lifetime '
                           'with that IRF (start value %d ns) and write the lifetime in %s into %s.' % (em, tau0, unit, fname)}
