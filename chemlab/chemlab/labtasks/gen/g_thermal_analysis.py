"""Thermal-analysis generators (source: compile/tasks/thermal_analysis_tasks.py; world: thermal_analysis_world.py).

Values (contract ranges, narrowed to the world's specimens and to what the runtimes accept; see the notes per generator):
* DSC 2500, indium pan (2.000 mg, NIST SRM 2232a 28.51 J/g, melting 156.6 °C): start 120-145 °C, end 175-200 °C, 5-20 K/min,
  1-2 min hold, 20-100 mL/min N2; integration 148-152 to 166-172 °C; J/g or mJ.
* TGA 5500, the world's ABS pan (FSRI N2 10 K/min reference, condition transfer accepted by the world), a 10 mol N2 cylinder: to 450-700 °C at
  10-30 K/min, sample purge 25-60 mL/min, balance purge 10-20 mL/min; residue in % or mg.
* DMA 850 film: the block at the specimen's reference point (25 °C, 1 Hz: other points are refused OUT_OF_DATA), 0.005-0.05 %
  strain, 0.005-0.02 N preload; E' in MPa or GPa.
* TMA 450 (PTFE reference): 30-40 °C (no cooler) to 60-150 °C (reference data) at 2-10 K/min, 1-2 min hold, 0.02-0.2 N, 100-200 mL/min
  (>= 100 mL/min to heat); length change in µm or nm.
* LFA 467 SiC specimen: one shot at 25-100 °C, gases 20-100 mL/min.
* Hot Disk TPS 2500 S: 0.1-2 W for 1-1.5 s (contract >= 1 s) (2 s and more refused TIME_TOO_LONG for the specimen size); W/(m K) or mW/(m K).
* TAM IV: 15-50 °C, 30-600 s, 0.5-10 s sampling (after wait-temp the start can still be refused NOT_EQUILIBRATED: retried every 15 min).
* MMC 315 heat-wait-search: 40-80 °C to 180-250 °C; maximum temperature in °C or K.
* C 6000: measurement name, MJ/kg or J/g.
"""
import json

from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from ...compile.tasks.thermal_analysis_tasks import _segments
from ...compile.tasks.thermal_analysis_tasks import (ev_call, world_call, w_dsc_hot, used, cfg, K0, DSC, TGA, DMA, TMA, LFA, TPS, TAM, MMC, C6)
from ...compile.tasks.thermal_analysis_world import config as ta_config, step


def tga_cfg(c):
    """The class world plus a 10 mol N2 cylinder on the TGA (the default set-up's 0.1 mol contract-example supply runs out at
    >= 60 mL/min or on long runs: GAS_EXHAUSTED), as the class world already does for the DSC."""
    c = ta_config(c)
    for e in c['instruments']:
        if e['asset_type_id'].split('.', 1)[1] == 'ta_tga5500':
            e['setup'] = list(e.get('setup') or []) + [step('gas.unload', {'gas': 'N2'}), step('gas.load', {'gas': 'N2', 'amount_mol': 10.0, 'reference_temperature_k': 298.15,
                                                                                               'reference_pressure_pa': 101325.0, 'accept_reference_conditions': True})]
    return c


def _strain(args):
    """The strain (%) of a DMA method.configure call (blocks[0].strain or a top-level strain), -1 if absent."""
    b = (args.get('blocks') or [{}])[0]
    for k, f in (('strain_percent', 1.0), ('strain', 100.0), ('strain_amplitude', 100.0)):
        for d in (b, args):
            if isinstance(d.get(k), (int, float)):
                return d[k] * f
    return -1.0


def rows_of(c, iid):
    return (ev_call(c, iid, 'acquisition.result').get('rows')) or []


@gen('ta01_dsc_scan', 'start / end temperature, heating rate, hold, purge flow, integration window, report unit (J/g / mJ) and files')
def ta01(R):
    t0 = pick(R, [120, 130, 140, 145])
    t1 = pick(R, [175, 180, 190, 200])
    rate = pick(R, [5, 10, 10, 20])
    hold = pick(R, [1, 2])
    flow = pick(R, [20, 25, 50, 75, 100])
    a, b = pick(R, [148, 150, 152]), pick(R, [166, 168, 170, 172])
    if rate == 20:
        b = max(b, 170)
    unit = pick(R, ['J/g', 'J/g', 'mJ'])
    if (t0, t1, rate, hold, flow) == (140, 180, 10, 1, 50):
        flow = 25
    f1, f2 = report_name(R, 'dsc', '.json'), report_name(R, 'dh')
    want = 28.51 if unit == 'J/g' else 28.51 * 2.0

    def check(c):
        e = c.ev(DSC)
        rows = rows_of(c, DSC)
        c.equal('the DSC run succeeded', e.get('acquisition.phase'), 'succeeded')
        c.add('the run covered %d -> %d °C' % (t0, t1), bool(rows) and abs(rows[0]['sample_k'] - (K0 + t0)) < 1.0 and abs(max(r['sample_k'] for r in rows) - (K0 + t1)) < 1.0,
              rows[:1] and (rows[0]['sample_k'], max(r['sample_k'] for r in rows)))
        c.near('purge %d mL/min' % flow, e.get('gas.flow_m3_s'), flow * 1e-6 / 60, 1e-9)
        c.equal('%d -> %d °C at %d °C/min, %d min hold' % (t0, t1, rate, hold), _segments(c, DSC, 'target_k', 'rate_k_s'), [(float(t1), float(rate), hold * 60.0)])
        t = c.work_file(f1) or ''
        c.add('%s holds the result record' % f1, '"heatflow_w"' in t and '"rows"' in t, t[:80])
        c.near('%s holds the indium fusion enthalpy in %s (NIST SRM 2232a: 28.51 J/g x 2.000 mg, ±%s)' % (f2, unit, '1' if unit == 'J/g' else '2'),
               c.number_file(f2), want, 1.0 if unit == 'J/g' else 2.0)
    jq = '.result.specific_enthalpy_j_kg / 1000' if unit == 'J/g' else '.result.specific_enthalpy_j_kg * 2e-6 * 1000'
    gold = ('I=ta_dsc2500\nchemlab run $I load 1\nchemlab run $I close lid\nchemlab run $I gas {q}mL/min\n'
            'chemlab run $I method start={a0}C ramp={a1}C@{r}K/min hold={h}min\nchemlab run $I set-temp {a0}C --rate 20K/min\n'
            'chemlab run $I wait-temp --within 0.3K --max 1h\njob=$(chemlab run $I start --json | jq -r .job)\nchemlab wait "$job" --max 3h\n'
            "chemlab run $I result --save-to {f1}\nchemlab run $I analyze integrate mass=2mg from={x}C to={y}C --json | jq -r '{j}' > {f2}\ncat {f2}").format(
                q=flow, a0=t0, a1=t1, r=rate, h=hold, f1=f1, x=a, y=b, j=jq, f2=f2)
    return {'params': {'start_C': t0, 'end_C': t1, 'rate_K_min': rate, 'hold_min': hold, 'purge_mL_min': flow, 'window_C': [a, b], 'unit': unit,
                       'files': [f1, f2]}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'On the DSC 2500 (ta_dsc2500), measure the indium pan on tray position 1: equilibrate at %d °C, heat to %d °C at %d °C/min with '
                           'a %d min hold, under %d mL/min nitrogen purge. Save the result record to %s, and write the fusion %s of the 2.000 mg indium '
                           'specimen in %s (peak between %d and %d °C, linear baseline) into %s.' % (
                               t0, t1, rate, hold, flow, f1, 'enthalpy' if unit == 'J/g' else 'heat', unit, a, b, f2)}


@gen('ta02_tga_recover_furnace', 'end temperature, heating rate, purge flows, report unit (% / mg) and file (furnace open at start)')
def ta02(R):
    t1 = pick(R, [450, 500, 550, 600, 650, 700])
    rate = pick(R, [10, 15, 20, 30])
    sp, bp = pick(R, [25, 40, 50, 60]), pick(R, [10, 15, 20])
    unit = pick(R, ['%', '%', 'mg'])
    if (t1, rate, sp, bp) == (600, 20, 25, 10):
        rate = 10
    fname = report_name(R, 'residue')

    def check(c):
        e = c.ev(TGA)
        rows = rows_of(c, TGA)
        if rows:
            want = 100.0 * rows[-1]['mass_kg'] / rows[0]['mass_kg'] if unit == '%' else rows[-1]['mass_kg'] * 1e6
            c.near('%s holds the residual mass in %s (±%s)' % (fname, unit, '0.5' if unit == '%' else '0.05'), c.number_file(fname), want, 0.5 if unit == '%' else 0.05)
        else:
            c.add('%s holds the residual mass' % fname, False, 'no rows')
        c.equal('the TGA run succeeded', e.get('acquisition.phase'), 'succeeded')
        c.add('heated to %d °C under nitrogen' % t1, bool(rows) and abs(max(r['sample_k'] for r in rows) - (K0 + t1)) < 5 and all(r.get('sample_gas_target') == 'N2' for r in rows),
              rows and max(r['sample_k'] for r in rows))
        c.near('sample purge %d mL/min' % sp, e.get('gas.sample_flow_m3_s', e.get('gas.flow_m3_s')), sp * 1e-6 / 60, 1e-9)
        m_ = s_last(c, TGA, 'method.configure', before='acquisition.start') or {}
        c.add('from 40 °C to %d °C at %d °C/min' % (t1, rate), s_near(m_.get('start_temperature_k'), K0 + 40, 1e-6) and
              [(a_, b_) for a_, b_, _ in _segments(c, TGA, 'target_k', 'rate_k_s')] == [(float(t1), float(rate))], (m_.get('start_temperature_k'), m_.get('segments')))
        g_ = s_last(c, TGA, 'gas.set_flow', before='acquisition.start') or {}
        c.near('balance purge %d mL/min' % bp, g_.get('balance_flow_m3_s'), bp * 1e-6 / 60, 1e-12)
        ta_, ld_ = s_calls(c, TGA, 'balance.tare'), s_calls(c, TGA, 'autosampler.load')
        c.add('the empty balance was tared before the pan was loaded', bool(ta_) and bool(ld_) and ta_[0][0] < ld_[0][0], (len(ta_), len(ld_)))
    jq = '.result.rows | (.[-1].mass_kg / .[0].mass_kg * 100)' if unit == '%' else '.result.rows | (.[-1].mass_kg * 1e6)'
    gold = ('I=ta_tga5500\nchemlab run $I zero\nchemlab run $I load 1\nchemlab run $I gas N2 {sp}mL/min --balance {bp}mL/min\n'
            'chemlab run $I method start=40C ramp={t}C@{r}K/min gas=N2\nchemlab run $I start --json > s.json; rc=$?\njq -r \'.error.code + ": " + .error.fix\' s.json\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "FURNACE_OPEN"\' s.json >/dev/null; then\n  chemlab run $I close furnace\nfi\n'
            'chemlab run $I set-temp 40C --rate 20K/min\nchemlab run $I wait-temp --max 30min\njob=$(chemlab run $I start --json | jq -r .job)\n'
            "chemlab wait \"$job\" --max 4h\nchemlab run $I result --save-to tga.json > /dev/null\njq -r '{j}' tga.json > {f}\ncat {f}").format(
                sp=sp, bp=bp, t=t1, r=rate, j=jq, f=fname)
    return {'params': {'end_C': t1, 'rate_K_min': rate, 'sample_purge': sp, 'balance_purge': bp, 'unit': unit, 'file': fname}, 'config': tga_cfg,
            'check': check, 'gold': gold,
            'instruction': 'On the TGA 5500 (ta_tga5500), tare the empty balance, load the pan on tray position 1 and heat it from 40 °C to %d °C at %d °C/min '
                           'under nitrogen (%d mL/min sample purge, %d mL/min balance purge). Write the residual mass %s into %s.' % (
                               t1, rate, sp, bp, 'in percent of the initial mass' if unit == '%' else 'in mg', fname)}


@gen('ta03_dma_recover_air', 'strain, preload, report unit (MPa / GPa) and file (no air bearing); the block stays at 25 °C / 1 Hz: the '
                              'specimen is described only at its reference point (OUT_OF_DATA elsewhere)')
def ta03(R):
    t, hz = 25, 1
    strain = pick(R, [0.005, 0.01, 0.02, 0.05])
    pre = pick(R, [0.005, 0.01, 0.02])
    unit = pick(R, ['MPa', 'MPa', 'GPa'])
    if (strain, pre, unit) == (0.01, 0.01, 'MPa'):
        pre = 0.02
    fname = report_name(R, 'modulus')

    def check(c):
        e = c.ev(DMA)
        res = ev_call(c, DMA, 'acquisition.result')
        blocks = res.get('blocks') or []
        sm = ((blocks[0].get('analysis') or {}).get('storage_modulus_pa') if blocks else None)
        k = 1e6 if unit == 'MPa' else 1e9
        got = c.number_file(fname)
        c.add("%s holds E' in %s (±1 %%)" % (fname, unit), got is not None and bool(sm) and abs(got - sm / k) <= 0.01 * abs(sm / k), (got, sm))
        c.equal('the DMA run succeeded', e.get('acquisition.phase'), 'succeeded')
        c.add('one %d °C / %s Hz block measured' % (t, fmt(hz)), len(blocks) == 1 and abs(blocks[0].get('frequency_hz', 0) - hz) < 1e-9
              and abs((blocks[0].get('mean_temperature_k') or 0) - (K0 + t)) < 1.0, blocks[:1])
        m_ = c.native(DMA, 'method.configure')
        c.add('strain %s %% asked of the instrument' % fmt(strain), bool(m_) and abs(_strain(m_[-1][1].get('arguments') or {}) - strain) < 1e-9,
              m_ and m_[-1][1].get('arguments'))
        pl_ = s_calls(c, DMA, 'drive.preload')
        c.near('clamped with a %s N preload' % fmt(pre), pl_[-1][3].get('force_n') if pl_ else None, pre, 1e-9)
    gold = ('I=ta_dma850\nchemlab run $I load --preload {p}N --json > l.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NO_AIR"\' l.json >/dev/null; then\n  jq -r \'.error.fix\' l.json\n  chemlab run $I gas on\n'
            '  chemlab run $I load --preload {p}N\nfi\nchemlab run $I close furnace\nchemlab run $I method step={t}C freq={f}Hz strain={s}%\nchemlab run $I start\n'
            "chemlab run $I wait --max 2h\nchemlab run $I result --save-to dma.json > /dev/null\njq -r '.result.blocks[0].analysis.storage_modulus_pa / {k}' dma.json > {fn}\n"
            'cat {fn}').format(p=fmt(pre), t=t, f=fmt(hz), s=fmt(strain), k='1e6' if unit == 'MPa' else '1e9', fn=fname)
    return {'params': {'temp_C': t, 'freq_Hz': hz, 'strain_pct': strain, 'preload_N': pre, 'unit': unit, 'file': fname}, 'config': cfg, 'check': check,
            'gold': gold,
            'instruction': 'The film specimen is mounted in the DMA 850 (ta_dma850). Clamp it with a %s N preload, measure one %d °C block at %s Hz and %s %% '
                           'strain, and write the storage modulus E\' in %s into %s.' % (fmt(pre), t, fmt(hz), fmt(strain), unit, fname)}


@gen('ta04_tma_expansion', 'start / end temperature, rate, hold, probe force, purge, report unit (µm / nm) and file')
def ta04(R):
    t0 = pick(R, [30, 35, 40])                      # >= 30 °C: no cooler (COOLER_TEMPERATURE_RANGE below)
    t1 = pick(R, [60, 70, 80, 90, 100, 120, 150])   # <= 150 °C: the PTFE reference data (OUT_OF_DATA above)
    rate = pick(R, [2, 5, 10])
    hold = pick(R, [1, 2])
    force = pick(R, [0.02, 0.05, 0.1, 0.2])
    gas = pick(R, [100, 150, 200])                  # >= 100 mL/min to heat (NO_PURGE), contract <= 200
    unit = pick(R, ['µm', 'µm', 'nm'])
    if (t0, t1, rate, hold, force) == (30, 80, 5, 1, 0.05):
        t1 = 90
    fname = report_name(R, 'dl')

    def check(c):
        e = c.ev(TMA)
        rows = rows_of(c, TMA)
        k = 1e6 if unit == 'µm' else 1e9
        if rows:
            c.near('%s holds the expansion in %s (±0.05 µm)' % (fname, unit), c.number_file(fname), (rows[-1]['displacement_m'] - rows[0]['displacement_m']) * k, 0.05e-6 * k)
        else:
            c.add('%s holds the expansion' % fname, False, 'no rows')
        c.equal('the TMA run succeeded', e.get('acquisition.phase'), 'succeeded')
        fo = [r['force_n'] for r in rows]
        c.add('heated to %d °C with a %s N probe force' % (t1, fmt(force)), bool(rows) and abs(max(r['temperature_k'] for r in rows) - (K0 + t1)) < 1.0
              and abs(fo[-1] - force) < 1e-3 and sum(abs(f - force) < 1e-3 for f in fo) >= 0.9 * len(fo), rows and (max(r['temperature_k'] for r in rows), fo[0], fo[-1]))
        c.add('the furnace was opened and the probe lifted at the end', e.get('furnace.opened') and not e.get('probe.engaged'), (e.get('furnace.opened'), e.get('probe.engaged')))
        c.equal('%d -> %d °C at %d °C/min, %d min hold' % (t0, t1, rate, hold), _segments(c, TMA, 'target_temperature_k', 'temperature_rate_k_s'),
                [(float(t1), float(rate), hold * 60.0)])
        c.near('%d mL/min purge' % gas, (s_last(c, TMA, 'gas.set_flow', before='acquisition.start') or {}).get('flow_m3_s'), gas * 1e-6 / 60, 1e-12)
    gold = ('I=ta_tma450\nchemlab run $I load\nchemlab run $I zero\nchemlab run $I close furnace\nchemlab run $I gas {g}mL/min\n'
            'chemlab run $I method start={a}C ramp={b}C@{r}K/min hold={h}min force={f}N\nchemlab run $I set-temp {a}C --rate 10K/min\n'
            'chemlab run $I wait-temp --max 30min\nchemlab run $I start\nchemlab run $I wait --max 3h\nchemlab run $I result --save-to tma.json > /dev/null\n'
            "jq -r '.result.rows | ((.[-1].displacement_m - .[0].displacement_m) * {k})' tma.json > {fn}\nchemlab run $I set-temp off\n"
            'chemlab run $I unload --json > u.json || true\nchemlab run $I wait-temp --to 35C --within 3K --max 2h\nchemlab run $I open furnace\n'
            'chemlab run $I unload\ncat {fn}').format(g=gas, a=t0, b=t1, r=rate, h=hold, f=fmt(force), k='1e6' if unit == 'µm' else '1e9', fn=fname)
    return {'params': {'start_C': t0, 'end_C': t1, 'rate_K_min': rate, 'hold_min': hold, 'force_N': force, 'purge': gas, 'unit': unit, 'file': fname},
            'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'On the TMA 450 (ta_tma450), measure the expansion of the specimen from %d °C to %d °C at %d °C/min (%d min hold) with a %s N '
                           'expansion-probe force and a %d mL/min purge. Write the length change in %s into %s; at the end leave the furnace open and the '
                           'probe lifted.' % (t0, t1, rate, hold, fmt(force), gas, unit, fname)}


@gen('ta05_lfa_recover_detector', 'shot temperature, gas flows, record file (detector off)')
def ta05(R):
    t = pick(R, [25, 30, 40, 50, 75, 100])
    gp, g1 = pick(R, [20, 50, 100]), pick(R, [20, 50, 100])
    if (t, gp, g1) == (25, 50, 50):
        g1 = 100
    fname = report_name(R, 'flash', '.json')

    def check(c):
        e = c.ev(LFA)
        res = ev_call(c, LFA, 'acquisition.result')
        c.equal('the flash shot succeeded', e.get('acquisition.phase'), 'succeeded')
        c.add('a pulse was fired and recorded', res.get('pulse_time_s') is not None and len(res.get('rows') or []) > 100, res.get('pulse_time_s'))
        tx = c.work_file(fname) or ''
        c.add('%s holds the record' % fname, '"pulse_time_s"' in tx, tx[:80])
        mt = json.loads(res.get('method_json') or '{}').get('temperature_k')
        c.add('shot at %d °C (method and furnace)' % t, mt is not None and abs(mt - (K0 + t)) < 1e-6 and abs((e.get('furnace.indicated_k') or 0) - (K0 + t)) < 2.0,
              (mt, e.get('furnace.indicated_k')))
        fl_ = {}
        for x in s_calls(c, LFA, 'gas.set_flow'):
            fl_[x[3].get('channel')] = x[3].get('flow_m3_s')
        c.add('protective gas %d mL/min, purge line 1 %d mL/min' % (gp, g1), s_near(fl_.get('protective'), gp * 1e-6 / 60, 1e-12)
              and s_near(fl_.get('purge1'), g1 * 1e-6 / 60, 1e-12), fl_)
        c.equal('changer position 1', (s_last(c, LFA, 'sampler.select', before='acquisition.start') or {}).get('position'), 1)
    gold = ('I=netzsch_lfa467\nchemlab run $I load 1\nchemlab run $I close furnace\nchemlab run $I gas {gp}mL/min --channel protective\n'
            'chemlab run $I gas {g1}mL/min --channel purge1\nchemlab run $I method temp={t}C\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "DETECTOR_OFF"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n'
            '  chemlab call $I detector.set_enabled --enabled true\n  chemlab wait 60\n  chemlab run $I start\nfi\nchemlab run $I wait --max 2h\n'
            'chemlab run $I result --save-to {f}').format(gp=gp, g1=g1, t=t, f=fname)
    return {'params': {'temp_C': t, 'protective': gp, 'purge1': g1, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Fire one laser-flash shot at %d °C on the specimen in changer position 1 of the LFA 467 (netzsch_lfa467), with the protective gas '
                           'at %d mL/min and purge line 1 at %d mL/min, and save the record to %s.' % (t, gp, g1, fname)}


@gen('ta06_tps_conductivity', 'heating power, measuring time, report unit (W/(m K) / mW/(m K)) and file (switched off)')
def ta06(R):
    p = pick(R, [0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0])
    s = pick(R, [1, 1.25, 1.5])   # contract >= 1 s; <= 1.5 s: longer probing reaches the specimen boundary (TIME_TOO_LONG)
    unit = pick(R, ['W', 'W', 'mW'])
    if (p, s) == (0.5, 1.5):
        s = 1.25
    fname = report_name(R, 'k')

    def check(c):
        res = ev_call(c, TPS, 'acquisition.result')
        k = (res.get('fit') or {}).get('conductivity_w_m_k')
        m = 1.0 if unit == 'W' else 1000.0
        c.equal('the TPS measurement succeeded', res.get('phase'), 'succeeded')
        c.near('%s holds the conductivity in %s/(m K) (±1 %%)' % (fname, unit), c.number_file(fname), k * m if k else -1, abs(k * m) * 0.01 if k else 0)
        m_ = c.native(TPS, 'method.configure')
        a_ = (m_[-1][1].get('arguments') or {}) if m_ else {}
        c.equal('%s W for %s s' % (fmt(p), fmt(s)), (a_.get('power_w'), a_.get('duration_s')), (p, float(s)))
    gold = ('I=hot_tps2500\nchemlab run $I start --json > s.json || chemlab run $I power on\nchemlab run $I method power={p}W time={s}s\nchemlab run $I start\n'
            "chemlab run $I wait --max 10min\nchemlab run $I result --json | jq -r '.result.fit.conductivity_w_m_k{m}' > {f}\ncat {f}").format(
                p=fmt(p), s=fmt(s), m='' if unit == 'W' else ' * 1000', f=fname)
    return {'params': {'power_W': p, 'time_s': s, 'unit': unit, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Measure the thermal conductivity of the mounted specimen with the Hot Disk TPS 2500 S (hot_tps2500): %s W heating power for %s s. '
                           'Write the conductivity in %s/(m K) into %s.' % (fmt(p), fmt(s), unit, fname)}


@gen('ta07_tam_isothermal', 'thermostat temperature, recording time, sampling interval')
def ta07(R):
    t = pick(R, [15, 20, 25, 30, 37, 40, 50])
    dur = pick(R, [30, 60, 120, 300, 600])
    iv = pick(R, [0.5, 1, 2, 5, 10])
    if (t, dur, iv) == (25, 60, 0.5):
        dur = 120
    n = int(round(dur / iv)) + 1

    def check(c):
        e = c.ev(TAM)
        res = ev_call(c, TAM, 'acquisition.result')
        c.equal('the TAM recording succeeded', e.get('acquisition.phase'), 'succeeded')
        c.near('thermostat at %d °C' % t, e.get('bath.target_k'), K0 + t, 1e-6)
        c.add('%d s recorded every %s s' % (dur, fmt(iv)), abs((res.get('elapsed_s') or 0) - dur) < 1e-6 and len(res.get('rows') or []) == n,
              (res.get('elapsed_s'), len(res.get('rows') or [])))
    gold = ('I=ta_tamiv\nchemlab run $I power on\nchemlab run $I set-temp {t}C\nchemlab run $I wait-temp --max 6h\nchemlab run $I method time={d}s interval={i}s\n'
            'for i in $(seq 1 24); do\n  chemlab run $I start --json > s.json && break\n  jq -e \'.error.code == "NOT_EQUILIBRATED"\' s.json >/dev/null || break\n'
            '  chemlab wait 15min\ndone\nchemlab run $I wait --max 30min\nchemlab run $I result').format(t=t, d=dur, i=fmt(iv))
    return {'params': {'temp_C': t, 'time_s': dur, 'interval_s': iv}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Record the heat flow of the TAM IV (ta_tamiv) at %d °C for %d s with a %s s sampling interval.' % (t, dur, fmt(iv))}


@gen('ta08_arc_hws_job', 'start / end temperature of the heat-wait-search, report unit (°C / K) and file')
def ta08(R):
    t0 = pick(R, [40, 50, 60, 80])
    t1 = pick(R, [180, 200, 220, 250])
    unit = pick(R, ['C', 'C', 'K'])
    if (t0, t1) == (50, 220):
        t1 = 200
    fname = report_name(R, 'arc')

    def check(c):
        res = ev_call(c, MMC, 'test.result')
        mt = res.get('max_temperature_k')
        off = K0 if unit == 'C' else 0.0
        c.near('%s holds the maximum temperature in %s (±0.5)' % (fname, '°C' if unit == 'C' else 'K'), c.number_file(fname), (mt - off) if mt else -999, 0.5)
        c.equal('the heat-wait-search test completed', res.get('phase'), 'succeeded')
        jobs = [j for j in getattr(c.lab.core, 'class_jobs', {}).values() if j.instrument == MMC]
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in jobs), [(j.handle, j.state) for j in jobs])
        conf = c.native(MMC, 'method.configure')
        a_ = (conf[-1][1].get('arguments') or {}) if conf else {}
        c.equal('heat-wait-search %d -> %d °C' % (t0, t1), (round((a_.get('start_temperature_k') or 0) - K0, 3), round((a_.get('end_temperature_k') or 0) - K0, 3)), (float(t0), float(t1)))
    gold = ('I=netzsch_mmc315\nchemlab run $I power on\nchemlab run $I method mode=hws start={a}C end={b}C\njob=$(chemlab run $I start --json | jq -r .job)\n'
            "chemlab status \"$job\"\nchemlab wait \"$job\" --max 30h\nchemlab run $I result --json | jq -r '.result.max_temperature_k{o}' > {f}\ncat {f}").format(
                a=t0, b=t1, o=' - 273.15' if unit == 'C' else '', f=fname)
    return {'params': {'start_C': t0, 'end_C': t1, 'unit': unit, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Run a heat-wait-search test on the MMC 315 (netzsch_mmc315) from %d °C to %d °C. Follow it as a job, and when it has finished write '
                           'the maximum sample temperature in %s into %s.' % (t0, t1, '°C' if unit == 'C' else 'kelvin', fname)}


@gen('ta09_c6000_recover_mode', 'measurement name, report unit (MJ/kg / J/g) and file (working mode vs cooling water)')
def ta09(R):
    name = pick(R, ['BA_2', 'BA_3', 'BENZ_1', 'STD_01', 'CAL_CHECK', 'BA_1'])
    unit = pick(R, ['MJ/kg', 'MJ/kg', 'J/g'])
    fname = report_name(R, 'ho')

    def check(c):
        rows = c.ev(C6).get('measurements.list') or []
        done = [r for r in rows if r.get('name') == name and r.get('status') == 'completed']
        ho = done[0].get('gross_calorific_value_j_kg') if done else None
        k = 1e6 if unit == 'MJ/kg' else 1e3
        c.near('%s holds the gross calorific value in %s (±0.01 MJ/kg)' % (fname, unit), c.number_file(fname), ho / k if ho else -1, 0.01e6 / k)
        c.add('measurement %s completed' % name, bool(done), [(r.get('name'), r.get('status')) for r in rows])
        c.equal('working mode isoperibol 25 °C', c.ev(C6).get('mode.working'), 'isoperibol_25')
    gold = ('I=ika_c6000\nchemlab run $I method name={n} mass=1g\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "MODE_MISMATCH"\' s.json >/dev/null; then\n  jq -r \'.error.message\' s.json\n'
            '  mode=$(chemlab read $I mode.available --json | jq -r \'.observations["mode.available"].value | map(select(startswith("isoperibol"))) | .[0]\')\n'
            '  chemlab run $I method mode=$mode\n  chemlab wait 7min\n  chemlab run $I start\nfi\nchemlab run $I load C6012-0001\nchemlab run $I wait --max 1h\n'
            "chemlab run $I result --json | jq -r '.result.gross_calorific_value_j_kg / {k}' > {f}\ncat {f}").format(
                n=name, k='1e6' if unit == 'MJ/kg' else '1e3', f=fname)
    return {'params': {'name': name, 'unit': unit, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'On the IKA C 6000 (ika_c6000), measure the 1 g benzoic acid sample prepared in bomb C6012-0001 as measurement "%s" (isoperibolic) '
                           'and write its gross calorific value in %s into %s.' % (name, unit, fname)}


@gen('ta10_dsc_recover_hot_cell', 'temperature the cell was left at (120-300 °C), purge flow to leave set (hot cell, then not at ambient)')
def ta10(R):
    hot = pick(R, [120, 150, 200, 250, 300])
    flow = pick(R, [20, 25, 75, 100])

    def world(lab):
        world_call(lab, DSC, 'autosampler.load', {'position': 1})
        lab.backend.advance(60)
        world_call(lab, DSC, 'lid.set', {'opened': False})
        lab.backend.advance(60)
        world_call(lab, DSC, 'gas.set_flow', {'flow_m3_s': 50e-6 / 60})
        world_call(lab, DSC, 'gas.set_open', {'opened': True})
        world_call(lab, DSC, 'thermal.set_temperature', {'temperature_k': K0 + hot, 'rate_k_s': 20 / 60})
        lab.backend.advance(900)

    def check(c):
        e = c.ev(DSC)
        c.add('the pan is back on tray position 1', not e.get('sample.present') and (e.get('autosampler.tray_occupied') or [False])[0],
              (e.get('sample.present'), (e.get('autosampler.tray_occupied') or [None])[0]))
        un_, zs_ = s_calls(c, DSC, 'autosampler.unload'), s_calls(c, DSC, 'sensor.zero')          # (strict: the native zero, any route)
        c.add('the empty cell was zeroed', bool(zs_) and bool(un_) and zs_[-1][0] > un_[0][0], (len(un_), len(zs_)))
        c.add('temperature control off', not e.get('thermal.enabled'), e.get('thermal.enabled'))
        c.near('purge left at %d mL/min' % flow, e.get('gas.flow_m3_s'), flow * 1e-6 / 60, 1e-9)
    gold = ('I=ta_dsc2500\nchemlab run $I open lid --json > o.json; rc=$?\njq -r \'.error.code + ": " + .error.fix\' o.json\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "HOT_CELL"\' o.json >/dev/null; then\n  chemlab run $I set-temp off\n'
            '  chemlab run $I wait-temp --to 36C --within 2K --max 3h\n  chemlab run $I open lid\nfi\nchemlab run $I unload\nchemlab run $I zero --json > z.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_AMBIENT"\' z.json >/dev/null; then\n  jq -r \'.error.fix\' z.json\n'
            '  chemlab run $I wait-temp --to 25C --within 0.001K --max 2h\n  chemlab run $I zero\nfi\nchemlab run $I gas {q}mL/min\nchemlab run $I status').format(q=flow)
    return {'params': {'left_at_C': hot, 'purge_mL_min': flow}, 'config': cfg, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'The DSC 2500 (ta_dsc2500) has just been used at %d °C. Put the pan in the cell back on its tray position, then zero the empty cell, '
                           'and leave the nitrogen purge set to %d mL/min for the next user.' % (hot, flow)}
