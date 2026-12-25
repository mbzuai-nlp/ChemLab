"""Extraction generators (source: compile/tasks/extraction_tasks.py; world: extraction_world.py).

Ranges (contract input_schema, narrowed to everyday values):
* SFT-110: extraction pressure 75-689 bar gauge (100-280 here: from 300 bar the sample's solubility data end, OUTSIDE_SOLUBILITY_DATA); runs stopped early after 2-10 min.
* Extrahera: positive pressure 0-5 bar (0.5-3); SPE steps 0.25-1 mL (the deck's 1 mL cartridges) at 2-10 mL/min, drain 1-5 mL/min, 1-3 repetitions; solvent
  inlets S1-S3 filled by the world (S4 / S5 empty), library solvents Methanol (sol-001), Water (sol-002), Acetonitrile (sol-003),
  Dichloromethane (sol-006).
* Asia FLLEX: back pressure 1-9 bar (1.5-5: 6 bar is refused, GAS_PRESSURE_MARGIN), cross-membrane 0-500 mbar in 50 mbar steps
  (100 / 150: at 50 mbar the organic phase breaks through, at 200 mbar the membrane wets).
* PCCell ED 64002: current <= 10 A (10-100 mA), voltage <= 100 V (5-20: above ~22 V the runtime refuses, HOST_ENVELOPE), loop flow (0.3-1.5 L/min), endpoint 0.02-0.2 mS/cm.
* SpeedExtractor E-916: 30-200 °C (60-150), 50-150 bar, 1-10 cycles (1-5), hold <= 60 min (1-10), four solvent channels.
* Vivaflow 200: concentration runs stopped after 2-10 min.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import last_args as s_last
from ...compile.tasks.extraction_tasks import cfg, saved, K0, MLMIN, SFE, SPE, FLLEX, TFF, ED, PLE

SOLVENTS = {'methanol': 'sol-001', 'water': 'sol-002', 'acetonitrile': 'sol-003', 'dichloromethane': 'sol-006'}


@gen('ex01_sfe_run', 'extraction pressure, report file')
def ex01(R):
    p = pick(R, [b for b in range(100, 281, 20) if b != 220])     # the sample's CO2 solubility data end below 300 bar (OUTSIDE_SOLUBILITY_DATA)
    fname = report_name(R, 'sfe', '.json')

    def check(c):
        e = c.ev(SFE)
        rec = saved(c, fname) or {}
        c.equal('%s holds the finished run record' % fname, (rec.get('result') or {}).get('phase'), 'succeeded')
        c.near('extraction pressure %d bar (gauge)' % p, e['pressure.target_abs_pa'], p * 1e5 + 101325.0, 1.0)
        c.equal('run finished', e['cycle.phase'], 'succeeded')
        c.add('extract collected', (e.get('truth.collected_solute_kg') or 0) > 0, e.get('truth.collected_solute_kg'))
    gold = ('chemlab run sft_sft110 pressure {p}bar\njob=$(chemlab run sft_sft110 start --json | jq -r .job)\nchemlab wait "$job" --max 2h\n'
            'chemlab run sft_sft110 result --save-to {f}').format(p=p, f=fname)
    return {'params': {'pressure_bar': p, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Run the supercritical CO2 extraction of the loaded sample on the SFT-110 (sft_sft110) at %d bar, keeping the oven at '
                           'its method temperature, to the end of the run, and save the run record to %s.' % (p, fname)}


@gen('ex02_sfe_stop_vent', 'how long it runs before the early stop (2-10 min)')
def ex02(R):
    mins = pick(R, [2, 3, 4, 6, 8, 10])

    def check(c):
        e = c.ev(SFE)
        c.add('pressure released (below 10 mbar gauge)', (e.get('pressure.indicated_gauge_pa') or 0) <= 1000.0 and e['cycle.phase'] != 'idle',
              (e.get('pressure.indicated_gauge_pa'), e['cycle.phase']))
        c.add('not extracting any more', e['cycle.phase'] != 'running', e['cycle.phase'])
        c.add('it ran about %d minutes first' % mins, mins * 60 - 50 <= (e.get('cycle.elapsed_s') or 0) <= mins * 60 + 120, e.get('cycle.elapsed_s'))
    gold = ('job=$(chemlab run sft_sft110 start --json | jq -r .job)\nchemlab wait "$job" --max {m}min\n'
            'chemlab run sft_sft110 vent --json > v.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "RUNNING"\' v.json >/dev/null; then\n  jq -r .error.fix v.json\n'
            '  chemlab run sft_sft110 stop\n  chemlab run sft_sft110 vent --json > v.json\nfi\n'
            'chemlab wait "$(jq -r .job v.json)" --max 30min\nchemlab run sft_sft110 status').format(m=mins)
    return {'params': {'run_min': mins}, 'check': check, 'gold': gold,
            'instruction': 'Start the extraction on the SFT-110 (sft_sft110), let it run for about %d minutes of lab time, then end it early and '
                           'release the pressure so the vessel can be opened.' % mins}


@gen('ex03_spe_run', 'step volumes, flow, drain rate, repetitions, positive pressure (the manifold is up)')
def ex03(R):
    vl, vw, ve = pick(R, [0.25, 0.5, 0.75, 1]), pick(R, [0.25, 0.5, 0.75, 1]), pick(R, [0.25, 0.5, 0.75, 1])   # <= 1 mL (the 1 mL cartridges)
    flow = pick(R, [2, 4, 6, 8, 10])
    drain = pick(R, [1, 2, 3, 5])
    reps = pick(R, [1, 2, 3])
    pbar = pick(R, [0.5, 1, 1.5, 2, 3])
    if (vl, vw, ve, flow, drain, reps, pbar) == (1, 1, 1, 6, 3, 2, 1):
        pbar = 2

    def check(c):
        e = c.ev(SPE)
        c.equal('%d strokes (3 steps x %d repetitions)' % (3 * reps, reps), e['method.completed_strokes'], 3 * reps)
        c.equal('method run completed', e['method.status'], 'completed')
        c.near('positive pressure %s bar' % fmt(pbar), e['pressure.target_pa'], pbar * 1e5, 1e-6)
        m_ = s_last(c, SPE, 'method.configure', before='method.start') or {}
        got = [(x.get('phase'), round((x.get('volume_m3') or 0) * 1e6, 6), round((x.get('flow_m3_s') or 0) * 6e7, 6), round((x.get('drain_flow_m3_s') or 0) * 6e7, 6),
                x.get('repetitions')) for x in m_.get('steps') or []]
        c.equal('load %s / wash %s / elute %s mL at %d mL/min, drain %d mL/min, %d repetitions' % (fmt(vl), fmt(vw), fmt(ve), flow, drain, reps), got,
                [(ph, float(vv), float(flow), float(drain), reps) for ph, vv in (('load', vl), ('wash', vw), ('elute', ve))])
    gold = ('chemlab run biotage_extrahera_classic method load={a}mL wash={b}mL elute={c}mL flow={f}mL/min drain={d}mL/min reps={r}\n'
            'chemlab run biotage_extrahera_classic pressure {p}bar --json > p.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "MANIFOLD_UP"\' p.json >/dev/null; then\n  jq -r .error.fix p.json\n'
            '  chemlab call biotage_extrahera_classic manifold.set_position --z_m 0\n  chemlab run biotage_extrahera_classic pressure {p}bar\nfi\n'
            'job=$(chemlab run biotage_extrahera_classic start --json | jq -r .job)\nchemlab wait "$job" --max 2h\n'
            'chemlab run biotage_extrahera_classic result').format(a=fmt(vl), b=fmt(vw), c=fmt(ve), f=flow, d=drain, r=reps, p=fmt(pbar))
    return {'params': {'load_mL': vl, 'wash_mL': vw, 'elute_mL': ve, 'flow_mL_min': flow, 'drain_mL_min': drain, 'reps': reps, 'pressure_bar': pbar},
            'check': check, 'gold': gold,
            'instruction': 'On the Biotage Extrahera (biotage_extrahera_classic) run an SPE method: load %s mL, wash %s mL and elute %s mL at %d mL/min, '
                           'drain at %d mL/min, %d repetition%s per step, with %s bar positive pressure. Run it to the end.' % (
                               fmt(vl), fmt(vw), fmt(ve), flow, drain, reps, '' if reps == 1 else 's', fmt(pbar))}


@gen('ex04_spe_prime', 'inlet (S1-S3), solvent (methanol / water / acetonitrile / dichloromethane), number of primes (no solvent assigned)')
def ex04(R):
    inlet = pick(R, ['S1', 'S2', 'S3'])
    solv = pick(R, sorted(SOLVENTS))
    n = pick(R, [2, 2, 3])
    if (inlet, solv) == ('S2', 'methanol'):
        inlet = 'S3'

    def check(c):
        e = c.ev(SPE)
        s = (e.get('inlets.state') or {}).get(inlet) or {}
        c.equal('the %s line holds %s' % (inlet, solv), s.get('line'), SOLVENTS[solv])
        c.equal('inlet %s assigned %s (%s)' % (inlet, solv, SOLVENTS[solv]), s.get('assigned'), SOLVENTS[solv])
        primes = [x for x in c.native(SPE, 'run.prime') if (x[1].get('arguments') or {}).get('inlet') == inlet]
        c.add('primed %d times (15 mL each)' % n, len(primes) >= n, len(primes))
    gold = ('chemlab run biotage_extrahera_classic prime --inlet {i} --json > p.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NO_SOLVENT"\' p.json >/dev/null; then\n  jq -r .error.fix p.json\n'
            '  chemlab run biotage_extrahera_classic prime --inlet {i} --solvent {s}\nfi\n').format(i=inlet, s=solv) + \
        '\n'.join(['chemlab run biotage_extrahera_classic prime --inlet %s' % inlet] * (n - 1))
    return {'params': {'inlet': inlet, 'solvent': solv, 'primes': n}, 'check': check, 'gold': gold,
            'instruction': 'Prime solvent inlet %s of the Extrahera (biotage_extrahera_classic) with %s until the line holds %s (%d primes of '
                           '15 mL).' % (inlet, solv, solv, n)}


@gen('ex05_fllex_release', 'back pressure, cross-membrane pressure')
def ex05(R):
    bpr = pick(R, [1.5, 2, 2.5, 3.5, 4, 4.5, 5])      # (6 bar: GAS_PRESSURE_MARGIN of the gas supply)
    cmp = pick(R, [100, 150]) if bpr != 3 else 150     # 50 mbar steps; 50 mbar -> organic breakthrough, 200 mbar -> membrane wetting

    def check(c):
        e = c.ev(FLLEX)
        c.equal('run finished', e['cycle.phase'], 'succeeded')
        c.equal('no breakthrough or fault', e['cycle.fault'], '')
        c.add('residual pressure released', (e.get('pressure.bpr_gauge_pa') or 0) < 1000.0, e.get('pressure.bpr_gauge_pa'))
        c.equal('depressurized', e['cycle.stage'], 'depressurized')
        sp = c.native(FLLEX, 'pressure.setpoint')
        got = {(x[1].get('arguments') or {}).get('setpoint'): (x[1].get('arguments') or {}).get('value_pa') for x in sp}
        c.add('back pressure %s bar, cross-membrane %d mbar' % (fmt(bpr), cmp), abs((got.get('main') or 0) - bpr * 1e5) < 1e-3
              and abs((got.get('cmp') or 0) - cmp * 100.0) < 1e-3, got)
    gold = ('chemlab run syrris_asiafllex pressure {b}bar\nchemlab run syrris_asiafllex pressure {c}mbar --channel cmp\n'
            'job=$(chemlab run syrris_asiafllex start --json | jq -r .job)\nchemlab wait "$job" --max 2h\n'
            'job=$(chemlab run syrris_asiafllex vent --json | jq -r .job)\nchemlab wait "$job" --max 10min\nchemlab run syrris_asiafllex status').format(b=fmt(bpr), c=cmp)
    return {'params': {'bpr_bar': bpr, 'cmp_mbar': cmp}, 'check': check, 'gold': gold,
            'instruction': 'Run the liquid-liquid extraction on the Syrris Asia FLLEX (syrris_asiafllex) with the back pressure at %s bar and the '
                           'cross-membrane pressure at %d mbar, let it finish, then release the residual pressure.' % (fmt(bpr), cmp)}


@gen('ex06_ed_method', 'current, voltage limit, loop flow, time, timeout, end-point conductivity')
def ex06(R):
    cur = pick(R, [10, 15, 25, 30, 40, 50, 75, 100])
    v = pick(R, [5, 8, 10, 12, 15, 18, 20])            # (> ~22 V is refused: HOST_ENVELOPE)
    flow = pick(R, [0.3, 0.4, 0.5, 0.8, 1.0, 1.2, 1.5])
    t = pick(R, [10, 15, 20, 45, 60])
    ep = pick(R, [0.02, 0.05, 0.1, 0.2])

    def check(c):
        e = c.ev(ED)
        c.add('method configured', e['method.configured'] is True)
        c.near('current %d mA' % cur, e['electrical.current_target_a'], cur * 1e-3, 1e-9)
        c.near('voltage limit %d V' % v, e['electrical.voltage_target_v'], float(v), 1e-9)
        c.near('loop flow %s L/min' % fmt(flow), e['flow.target_m3_s'], flow * 1e-3 / 60, 1e-12)
        m = c.native(ED, 'method.configure')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        c.add('%d min (timeout %d), end at %s mS/cm' % (t, t + 10, fmt(ep)), abs(a.get('duration_s', 0) - t * 60) < 1e-6
              and abs(a.get('timeout_s', 0) - (t + 10) * 60) < 1e-6 and abs(a.get('endpoint_conductivity_s_m', -1) - ep * 0.1) < 1e-12, a)
    return {'params': {'current_mA': cur, 'voltage_V': v, 'flow_L_min': flow, 'time_min': t, 'endpoint_mS_cm': ep}, 'check': check,
            'instruction': 'Program the electrodialysis stack (pccell_ed64002) for a constant-current run before the lab fills it: %d mA with a %d V '
                           'limit, loop flow %s L/min, %d min (timeout %d min), ending at a diluate conductivity of %s mS/cm.' % (
                               cur, v, fmt(flow), t, t + 10, fmt(ep)),
            'gold': 'chemlab run pccell_ed64002 method mode=constant_current current=%dmA voltage=%dV flow=%sL/min time=%dmin timeout=%dmin endpoint=%smS/cm' % (
                cur, v, fmt(flow), t, t + 10, fmt(ep))}


@gen('ex07_ed_run', 'loop flow, report file (the stack is switched off)')
def ex07(R):
    flow = pick(R, [0.4, 0.5, 0.6, 0.8, 1.2, 1.5])
    fname = report_name(R, 'ed', '.json')

    def check(c):
        e = c.ev(ED)
        rec = saved(c, fname) or {}
        c.equal('%s holds the finished run record' % fname, (rec.get('result') or {}).get('phase'), 'succeeded')
        c.near('loop flow %s L/min' % fmt(flow), e['flow.target_m3_s'], flow * 1000 * MLMIN, 1e-12)
        c.equal('run finished', e['cycle.phase'], 'succeeded')
    gold = ('chemlab run pccell_ed64002 flow {f}L/min\nchemlab run pccell_ed64002 start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "POWER_OFF"\' s.json >/dev/null; then\n  chemlab run pccell_ed64002 power on\n'
            '  chemlab run pccell_ed64002 flow {f}L/min\n  chemlab run pccell_ed64002 start --json > s.json\nfi\n'
            'chemlab wait "$(jq -r .job s.json)" --max 2h\nchemlab run pccell_ed64002 result --save-to {fn}').format(f=fmt(flow), fn=fname)
    return {'params': {'flow_L_min': flow, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Run the electrodialysis on pccell_ed64002 with the loop flow at %s L/min to the end, and save the run record to %s.' % (fmt(flow), fname)}


@gen('ex08_ple_prepare', 'temperature, pressure, cycles, hold, solvent mixture (channels 1-4)')
def ex08(R):
    temp = grid(R, 60, 150, 10)
    p = pick(R, [50, 80, 100, 120, 150])
    cyc = pick(R, [1, 2, 3, 4, 5])
    hold = pick(R, [1, 2, 3, 5, 10])
    mix = pick(R, [(1, 0, 0, 0), (0, 1, 0, 0), (0.5, 0.5, 0, 0), (0.7, 0.3, 0, 0), (0, 0, 1, 0), (0.8, 0, 0.2, 0)])
    if (temp, p, cyc, hold, mix) == (120, 100, 2, 5, (1, 0, 0, 0)):
        hold = 3
    mixtext = ' and '.join('%d %% solvent %d' % (round(f * 100), i + 1) for i, f in enumerate(mix) if f) if sum(1 for f in mix if f) > 1 else \
        'solvent %d only' % (next(i for i, f in enumerate(mix) if f) + 1)

    def check(c):
        e = c.ev(PLE)
        m = e.get('method.current') or {}
        c.add('preheating on', e.get('thermal.preheat_enabled') is True)   # main check (the default method may already match)
        c.near('method %d °C' % temp, m.get('temperature_k'), K0 + temp, 1e-6)
        c.near('method %d bar' % p, m.get('pressure_gauge_pa'), p * 1e5, 1e-3)
        c.equal('%d cycles' % cyc, m.get('cycles'), cyc)
        c.near('hold %d min' % hold, m.get('hold_s'), hold * 60.0, 1e-6)
        c.add(mixtext, [round(x, 6) for x in (m.get('solvent_fractions') or [])] == [float(x) for x in mix], m.get('solvent_fractions'))
        c.near('preheat to %d °C' % temp, e.get('thermal.preheat_target_k'), K0 + temp, 1e-6)
    gold = ('chemlab run buchi_speedextractore method temp={t}C pressure={p}bar cycles={c} hold={h}min solvents={s}\n'
            'chemlab run buchi_speedextractore set-temp {t}C\nchemlab run buchi_speedextractore status').format(
                t=temp, p=p, c=cyc, h=hold, s=','.join(fmt(x) for x in mix))
    return {'params': {'temperature_C': temp, 'pressure_bar': p, 'cycles': cyc, 'hold_min': hold, 'solvents': mix}, 'check': check, 'gold': gold,
            'instruction': 'Prepare the BUCHI SpeedExtractor E-916 (buchi_speedextractore) method: %d °C, %d bar, %d cycle%s, %d min hold, %s; and '
                           'start preheating the heating block to %d °C.' % (temp, p, cyc, '' if cyc == 1 else 's', hold, mixtext, temp)}


@gen('ex09_ple_shield', 'how far the shield is open, report file')
def ex09(R):
    lift = pick(R, [0.05, 0.1, 0.15, 0.18])
    fname = report_name(R, 'cycles')

    def check(c):
        e = c.ev(PLE)
        c.near('%s = completed cycles' % fname, c.number_file(fname), e['cycle.index'], 1e-9)
        c.equal('run finished', e['cycle.phase'], 'succeeded')
        c.add('shield closed', (e.get('shield.lift_m') or 0) <= 1e-9, e.get('shield.lift_m'))
    gold = ('chemlab run buchi_speedextractore start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "SHIELD_OPEN"\' s.json >/dev/null; then\n  jq -r .error.fix s.json\n'
            '  chemlab run buchi_speedextractore close shield\n  chemlab run buchi_speedextractore start --json > s.json\nfi\n'
            'chemlab wait "$(jq -r .job s.json)" --max 3h\nchemlab run buchi_speedextractore result --json | jq -r .result.cycle > {f}\ncat {f}').format(f=fname)
    return {'params': {'shield_lift_m': lift, 'file': fname},
            'config': cfg(extra={PLE: [{'capability': 'shield.set_lift', 'arguments': {'lift_m': lift}}]}), 'check': check, 'gold': gold,
            'instruction': 'Run the pressurized solvent extraction of the loaded cells on the SpeedExtractor (buchi_speedextractore) to the end and '
                           'write the number of completed extraction cycles into %s.' % fname}


@gen('ex10_tff_concentrate', 'run time before the stop, report unit (mL / L) and file')
def ex10(R):
    mins = pick(R, [2, 3, 4, 6, 8, 10])
    unit = pick(R, ['mL', 'mL', 'L'])
    fname = report_name(R, 'permeate')
    k = 1e6 if unit == 'mL' else 1e3

    def check(c):
        e = c.ev(TFF)
        c.near('%s = permeate collected (%s)' % (fname, unit), c.number_file(fname), (e.get('volume.permeate_m3') or 0) * k, 0.5 if unit == 'mL' else 5e-4)
        c.equal('stopped', e['cycle.phase'], 'cancelled')
        c.add('ran about %d minutes' % mins, mins * 60 - 10 <= (e.get('cycle.elapsed_s') or 0) <= mins * 60 + 90, e.get('cycle.elapsed_s'))
    gold = ('job=$(chemlab run sartorius_vivaflow200 start --json | jq -r .job)\nchemlab wait "$job" --max {m}min\nchemlab run sartorius_vivaflow200 stop\n'
            "chemlab run sartorius_vivaflow200 result --json | jq -r '.result.permeate_m3 * {k}' > {f}\ncat {f}").format(
                m=mins, k='1e6' if unit == 'mL' else '1000', f=fname)
    return {'params': {'run_min': mins, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Concentrate the sample on the Sartorius Vivaflow 200 (sartorius_vivaflow200) for %d minutes of lab time, then stop and '
                           'write the permeate volume collected, in %s, into %s.' % (mins, 'mL' if unit == 'mL' else 'litres', fname)}
