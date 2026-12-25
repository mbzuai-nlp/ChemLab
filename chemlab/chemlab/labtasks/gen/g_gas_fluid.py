"""Gas / fluid generators (source: compile/tasks/gas_fluid_tasks.py; world: gas_fluid_world.py).

Ranges (contract input_schema, narrowed to everyday values):
* VACUUBRAND PC 3001 VARIO select: set point 2-1100 mbar (10-200 here, the world's 2 L flask); gauge adjustment at the room
  barometer reading (990-1030 mbar).
* Bronkhorst P-702CV: 1-5 bar (abs. set point range of the controller; 1-4.5 bar g here).
* Bronkhorst CEM: gas <= 10 L/min (0.5-2), liquid <= 360 g/h (2-20), mixing chamber 0-200 °C (100-180).
* VICI EUTA 6-position valve: positions 1-6.
* PEAK Precision Hydrogen: outlet pressure <= 100 psi (40-100).
* ELGA PURELAB flex 3: flow <= 2 L/min (0.5-2), the world's 2 L bottle (100-1500 mL).
* ECO PHYSICS nCLD 822: NIST SRM NO-in-N2 standards with certified values in assets/reactions/eco_ncld822_nox_library (SRM 1683b
  49.3 ppm, 1686b 496.98 ppm, 1687b 996.7 ppm, 2631a 2954 ppm); four ranges 5 / 50 / 500 / 5000 ppm.
* INFICON UL1000 Fab: trigger levels 1e-14..1 Pa m3/s (trigger 1 <= trigger 2); the world's weld leak (part.connect, contract example
  1e-9 Pa m3/s) varied 3e-10..5e-9, always at least 5x away from the trigger so the verdict is clear.
* Alicat MC-1SLPM: 0-1 slpm (50-900 sccm), pure gases of its gas table (nitrogen, argon, helium, carbon dioxide).
"""
from . import gen, pick, grid, fmt, report_name, world_call
from ...compile.tasks.strict_checks import calls as s_calls, job_status_checked
from ...compile.tasks import gas_fluid_world as GW
from ...compile.tasks.gas_fluid_tasks import w_eco_drifted, world_config, K0, PSI, VAC, P702, CEM, VICI, PEAK, ELGA, ECO, LEAK, MFC

NO_STANDARDS = {'srm_1683b': 4.93e-05, 'srm_1686b': 0.00049698, 'srm_1687b': 0.0009967, 'srm_2631a': 0.002954}
FULL_SCALES = [5e-6, 5e-5, 5e-4, 5e-3]
MFC_GASES = {'nitrogen': ('nitrogen', 'gas_nitrogen'), 'argon': ('argon', 'gas_argon'), 'helium': ('helium', 'gas_helium'),
             'carbon dioxide': ('carbon_dioxide', 'gas_carbon_dioxide')}       # (select name, gas.selected_id)


@gen('gf01_vacuum_pumpdown', 'pressure set point (the pump is not running)')
def gf01(R):
    p = pick(R, [10, 15, 20, 25, 40, 50, 75, 100, 150, 200])

    def check(c):
        e = c.ev(VAC)
        c.near('flask at %d mbar (±5 %%, true pressure)' % p, e['vacuum.pressure_pa'], p * 100.0, p * 5.0)
        c.add('pump running', e['vacuum.running'])
        c.equal('pressure control mode', e['vacuum.mode'], 'pressure_control')
        c.near('set point %d mbar' % p, e['vacuum.target_pressure_pa'], p * 100.0, 1e-6)
    gold = ('chemlab run vacuubrand_pc3001_vario_select setpoint {p}mbar --wait --max 15min --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_RUNNING"\' s.json >/dev/null; then\n  chemlab run vacuubrand_pc3001_vario_select start\n'
            '  chemlab run vacuubrand_pc3001_vario_select setpoint {p}mbar --wait --max 15min\nfi\nchemlab run vacuubrand_pc3001_vario_select status').format(p=p)
    return {'params': {'setpoint_mbar': p}, 'check': check, 'gold': gold,
            'instruction': 'A 2 L flask is connected to the VACUUBRAND PC 3001 pump (vacuubrand_pc3001_vario_select). Bring it down to %d mbar '
                           'under pressure control and make sure it has reached %d mbar.' % (p, p)}


@gen('gf02_gauge_adjust', 'room barometer reading, the vacuum the pump holds when the task starts')
def gf02(R):
    ref = pick(R, [r for r in range(990, 1031, 2) if r != 1013])
    held = pick(R, [20, 50, 100, 200])
    if ref == 1028:     # the source task's barometer reading: the held vacuum alone does not change the solution
        ref = 1026

    def world(lab):
        world_call(lab, VAC, 'vacuum.set_pressure', {'pressure_pa': held * 100.0})
        world_call(lab, VAC, 'vacuum.start', {})
        lab.backend.advance(120)

    def check(c):
        e = c.ev(VAC)
        adj = e.get('sensor.adjustment') or {}
        c.near('atmosphere reference %d mbar' % ref, adj.get('atm_ref_pa'), ref * 100.0, 1e-6)
        c.near('adjustment factor near 1 (it was adjusted at atmosphere, not under vacuum)', adj.get('k'), 1.0, 0.05)
        c.add('pump stopped', not e['vacuum.running'])
        c.equal('vent valve closed again', (e.get('vent.state') or {}).get('mode'), 'closed')
    gold = ('chemlab run vacuubrand_pc3001_vario_select calibrate reference={r}mbar --json > c.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.message' c.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_AT_REFERENCE"\' c.json >/dev/null; then\n  chemlab run vacuubrand_pc3001_vario_select vent\n'
            '  chemlab wait 300\n  chemlab run vacuubrand_pc3001_vario_select read\n  chemlab run vacuubrand_pc3001_vario_select calibrate reference={r}mbar\nfi\n'
            'chemlab run vacuubrand_pc3001_vario_select vent off\nchemlab run vacuubrand_pc3001_vario_select status').format(r=ref)
    return {'params': {'reference_mbar': ref, 'held_mbar': held}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'The room barometer reads %d mbar. Adjust the vacuum gauge of the VACUUBRAND pump (vacuubrand_pc3001_vario_select) to '
                           'this atmospheric reference. Leave the pump stopped and its vent valve closed afterwards.' % ref}


@gen('gf03_backpressure', 'pressure set point, report unit (bar / kPa / mbar) and file')
def gf03(R):
    p = pick(R, [1.0, 1.5, 2.0, 3.0, 3.5, 4.0, 4.5])
    unit = pick(R, ['bar', 'bar', 'kPa', 'mbar'])
    k = {'bar': 1e-5, 'kPa': 1e-3, 'mbar': 1e-2}[unit]
    fname = report_name(R, 'pressure')

    def check(c):
        e = c.ev(P702)
        c.near('%s reports the pressure in %s (±0.05 bar)' % (fname, unit), c.number_file(fname), p * 1e5 * k, 5000.0 * k)
        c.equal('automatic control', e['control.mode'], 'automatic')
        c.near('set point %s bar g' % fmt(p), e['pressure.setpoint_pa'], p * 1e5, 1e-6)
        gauge = e['process.upstream_absolute_pressure_pa'] - e['process.downstream_absolute_pressure_pa']
        c.near('line at %s bar g (±0.05 bar, true pressure)' % fmt(p), gauge, p * 1e5, 5000.0)
    gold = ('chemlab run bronkhorst_p702cv_5bar_gauge_n2 setpoint {p}bar --wait --max 30min\n'
            "chemlab run bronkhorst_p702cv_5bar_gauge_n2 read --json | jq -r '.readings[\"pressure.reading_pa\"] * {k} * 1000 | round / 1000' > {f}\ncat {f}").format(
                p=fmt(p), k=repr(k), f=fname)
    return {'params': {'setpoint_bar': p, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Regulate the nitrogen line upstream of the Bronkhorst EL-PRESS back-pressure controller (bronkhorst_p702cv_5bar_gauge_n2) '
                           'at %s bar gauge. When it is there, write the measured pressure in %s into %s.' % (fmt(p), unit, fname)}


@gen('gf04_evaporator', 'carrier flow, water rate, mixing chamber temperature, the odd state (switched off and / or bleed open)')
def gf04(R):
    gas = pick(R, [0.5, 0.8, 1.0, 1.5, 2.0])
    water = pick(R, [2, 4, 6, 8, 10, 15, 20])
    temp = grid(R, 100, 180, 10)
    if (gas, water, temp) == (1.0, 6, 140):
        water = 8
    off, bleed = pick(R, [(True, True), (True, False), (False, True)])

    def world(lab):
        world_call(lab, CEM, 'power.set', {'on': True})
        if bleed:
            world_call(lab, CEM, 'bleed.set', {'open': True})
        if off:
            world_call(lab, CEM, 'power.set', {'on': False})

    def check(c):
        e = c.ev(CEM)
        c.near('water %s g/h' % fmt(water), e['setpoint.liquid_kg_s'], water * 1e-3 / 3600, 1e-12)
        c.add('switched on', e['power.on'])
        c.near('carrier gas %s L/min' % fmt(gas), e['setpoint.gas_m3_s'], gas * 1e-3 / 60, 1e-12)
        c.near('evaporator %d °C' % temp, e['setpoint.temperature_k'], K0 + temp, 1e-6)
        c.add('bleed closed', not e['bleed.open'])
    gold = ('chemlab run bronkhorst_cemw setpoint {g}slpm --json > a.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "POWER_OFF"\' a.json >/dev/null; then\n  chemlab run bronkhorst_cemw power on\n'
            '  chemlab run bronkhorst_cemw setpoint {g}slpm\nfi\nchemlab run bronkhorst_cemw setpoint {t}C\n'
            'chemlab run bronkhorst_cemw setpoint {w}g/h --json > b.json; rc=$?\njq -r \'.error.code // "ok"\' b.json\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "BLEED_OPEN"\' b.json >/dev/null; then\n  chemlab run bronkhorst_cemw vent off\n'
            '  chemlab run bronkhorst_cemw setpoint {w}g/h\nfi\nchemlab run bronkhorst_cemw status').format(g=fmt(gas), t=temp, w=fmt(water))
    return {'params': {'gas_L_min': gas, 'water_g_h': water, 'temperature_C': temp, 'switched_off': off, 'bleed_open': bleed},
            'world': world, 'check': check, 'gold': gold,
            'kind': 'recovery: %s' % ' + '.join(x for x, on in (('switched off', off), ('bleed open', bleed)) if on),
            'instruction': 'Produce humidified nitrogen with the Bronkhorst CEM evaporator (bronkhorst_cemw): %s L/min nitrogen carrying %s g/h of '
                           'water, with the mixing chamber at %d °C.' % (fmt(gas), fmt(water), temp)}


@gen('gf05_stream_select', 'stream (1-6), report file')
def gf05(R):
    pos = pick(R, [1, 2, 3, 5, 6])
    fname = report_name(R, 'port')

    def check(c):
        e = c.ev(VICI)
        c.equal('%s names the connected port' % fname, c.work_file(fname), 'port_%d' % pos)
        c.equal('valve at position %d' % pos, e['valve.position'], pos)
        c.add('in position', e['valve.in_position'])
    gold = ('chemlab run vici_euta_2sd6mwe select {p} --wait\n'
            "chemlab run vici_euta_2sd6mwe read --json | jq -r '.readings[\"route.connected_port_id\"]' > {f}\ncat {f}").format(p=pos, f=fname)
    return {'params': {'position': pos, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Switch the VICI stream-selection valve (vici_euta_2sd6mwe) to stream %d, make sure it is in position, and write the id '
                           'of the connected port into %s.' % (pos, fname)}


@gen('gf06_hydrogen', 'outlet pressure and its unit (psi / bar)')
def gf06(R):
    unit = pick(R, ['psi', 'psi', 'bar'])
    if unit == 'psi':
        v = pick(R, [40, 45, 50, 55, 65, 70, 80, 90, 95])   # 100 psi (the maximum, 6.895 bar) is refused OUT_OF_RANGE after unit rounding
        pa = v * PSI
    else:
        v = pick(R, [3, 3.5, 4, 4.5, 5, 5.5, 6])
        pa = v * 1e5

    def check(c):
        e = c.ev(PEAK)
        c.equal('generating', e['state.current'], 'running')
        c.near('outlet set point %s %s' % (fmt(v), unit), e['pressure.set_pa'], pa, 1e-3)
    return {'params': {'pressure': v, 'unit': unit}, 'check': check,
            'instruction': 'The GC needs hydrogen at %s %s. Set the PEAK hydrogen generator (peak_precisionhydrogen) outlet pressure to %s %s and '
                           'start generation; make sure it is generating.' % (fmt(v), unit, fmt(v), unit),
            'gold': 'chemlab run peak_precisionhydrogen setpoint %s%s && chemlab run peak_precisionhydrogen start --wait && chemlab run peak_precisionhydrogen status' % (fmt(v), unit)}


@gen('gf07_water_job', 'volume, flow rate, report unit (MOhm.cm / ohm.m) and file')
def gf07(R):
    vol = pick(R, [100, 250, 500, 1000, 1200, 1500])
    rate = pick(R, [0.5, 1.0, 1.5, 2.0])
    if (vol, rate) == (750, 1.5):
        vol = 1000
    unit = pick(R, ['MOhm.cm', 'MOhm.cm', 'ohm.m'])
    fname = report_name(R, 'quality')
    want = 18.2 if unit == 'MOhm.cm' else 182000.0

    def check(c):
        e = c.ev(ELGA)
        c.near('%d mL in the bottle (true volume)' % vol, e['water.receiver_volume_m3'], vol * 1e-6, 1e-6)
        c.near('rate %s L/min' % fmt(rate), e['water.flow_rate_m3_s'], rate * 1e-3 / 60, 1e-12)
        jobs = [j for j in getattr(c.lab.core, 'class_jobs', {}).values() if j.instrument == ELGA]
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in jobs), [(j.handle, j.state) for j in jobs])
        c.near('%s reports %s %s' % (fname, fmt(want), unit), c.number_file(fname), want, 0.05 if unit == 'MOhm.cm' else 500.0)
        job_status_checked(c, ELGA)
    jqf = '.readings["water.resistivity_ohm_m"] / 10000 * 100 | round / 100' if unit == 'MOhm.cm' else '.readings["water.resistivity_ohm_m"] | round'
    gold = ('job=$(chemlab run elga_purelab_flex3 dispense {v}mL --rate {r}L/min --json | jq -r .job)\necho "job: $job"\nchemlab status "$job"\n'
            "chemlab wait \"$job\" --max 20min\nchemlab run elga_purelab_flex3 read --json | jq -r '{j}' > {f}\ncat {f}").format(v=vol, r=fmt(rate), j=jqf, f=fname)
    return {'params': {'volume_mL': vol, 'rate_L_min': rate, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Dispense %d mL of ultrapure water at %s L/min from the ELGA PURELAB flex 3 (elga_purelab_flex3) into the bottle. Follow it '
                           'with a job (check its status, then wait for it), and write the water resistivity in %s into %s.' % (
                               vol, fmt(rate), 'MOhm.cm' if unit == 'MOhm.cm' else 'ohm.m (SI)', fname)}


@gen('gf08_nox_zero_span', 'NIST SRM span standard (certified NO mole fraction), the range the span needs (the analyzer was spanned wrong '
                           'and sits on a lower range)')
def gf08(R):
    std = pick(R, sorted(NO_STANDARDS))
    x = NO_STANDARDS[std]
    ppm = x * 1e6
    rng = next(i for i, fs in enumerate(FULL_SCALES) if fs > x * 1.05)

    def check(c):
        e = c.ev(ECO)
        c.near('span value %s ppm' % fmt(ppm, 2), e['calibration.span_no_mol_mol'], x, 1e-9)
        c.near('NO gain near 1 (a correct span)', e['calibration.gain_no'], 1.0, 0.02)
        c.add('zero offset small (zeroed on zero air)', abs(e['calibration.zero_offset_no_mol_mol']) < 1e-6, e['calibration.zero_offset_no_mol_mol'])
        c.equal('inlet back on the sample', e['inlet.source'], 'ambient_air')
        c.equal('no calibration running', e['calibration.phase'], 'idle')
        zs = s_calls(c, ECO, 'calibration.zero')
        src = [x for x in s_calls(c, ECO, ('inlet.connect_standard', 'inlet.disconnect')) if zs and x[0] < zs[-1][0]]
        c.add('zeroed with zero air on the inlet', bool(zs) and bool(src) and src[-1][2] == 'inlet.connect_standard' and src[-1][3].get('standard_id') == 'zero_air',
              [(x[2], x[3].get('standard_id')) for x in src[-2:]])
    gold = ('chemlab run eco_ncld822 start\nchemlab run eco_ncld822 select zero_air\nchemlab wait 60\n'
            'j=$(chemlab run eco_ncld822 zero --json | jq -r .job); chemlab wait "$j" --max 5min\nchemlab run eco_ncld822 select {s}\nchemlab wait 60\n'
            'chemlab run eco_ncld822 calibrate span={p}ppm --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "OVER_RANGE"\' s.json >/dev/null; then\n  chemlab call eco_ncld822 range.select --index {r}\n'
            '  chemlab wait 30\n  chemlab run eco_ncld822 calibrate span={p}ppm --json > s.json\nfi\n'
            'j=$(jq -r .job s.json); chemlab wait "$j" --max 5min\nchemlab run eco_ncld822 select sample\nchemlab run eco_ncld822 status').format(
                s=std, p=fmt(ppm, 3), r=rng)
    return {'params': {'standard': std, 'certified_ppm': ppm, 'range_index': rng}, 'world': w_eco_drifted, 'check': check, 'gold': gold,
            'instruction': 'Calibrate the ECO PHYSICS nCLD 822 NOx analyzer (eco_ncld822): zero it on zero air, then span it with the NIST SRM %s '
                           'standard (%s ppm NO in nitrogen, the certificate value), and put the inlet back on the sample.' % (std[4:], fmt(ppm, 3))}


@gen('gf09_leak_test', 'trigger level (set by the agent), the hidden weld leak rate, settling and spray times, report file')
def gf09(R):
    while True:
        trig = pick(R, [2e-10, 5e-10, 2e-9, 5e-9, 2e-8])
        leak = pick(R, [3e-11, 3e-10, 1e-9, 5e-9, 3e-8])
        if max(trig, leak) / min(trig, leak) >= 5:
            break
    settle = pick(R, [1, 2, 3, 4])
    spray = pick(R, [10, 15, 20, 30])
    verdict = 'REJECT' if leak > trig else 'PASS'
    fname = report_name(R, 'leak')

    def config(c):
        c = world_config(c)
        e = next(x for x in c['instruments'] if x['id'] == LEAK)
        for st in e['setup']:
            if st.get('capability') == 'part.connect':
                from ...compile.tasks.property_meter_world import example
                a = example('inficon_ul1000fab', 'part.connect')
                a['leaks'][0]['helium_leak_rate_pa_m3_s'] = leak
                st['arguments'] = a
        return c

    def check(c):
        e = c.ev(LEAK)
        c.equal('%s gives the right verdict (%s)' % (fname, verdict), (c.work_file(fname) or '').upper(), verdict)
        st = e.get('settings.current') or {}
        c.near('trigger 1 at %.0e Pa m3/s' % trig, st.get('trigger_1_pa_m3_s'), trig, trig * 1e-6)
        starts = c.native(LEAK, 'measure.start')
        c.add('a measurement was started (request log)', bool(starts), len(starts))
        c.add('the leak rate was read while measuring (request log)', bool(starts) and bool(c.looked(LEAK, after_seq=starts[0][0]['seq'])),
              len(c.looked(LEAK, after_seq=starts[0][0]['seq'])) if starts else 0)
        c.add('stopped (standby or venting)', e['state.current'] in ('standby', 'vent'), e['state.current'])
        c.add('inlet vented (above 500 mbar)', (e.get('pressure.inlet_pa') or 0) > 50000, e.get('pressure.inlet_pa'))
        st_ = s_calls(c, LEAK, 'measure.start')
        sp_ = s_calls(c, LEAK, 'spray.set')
        on = [x for x in sp_ if x[3].get('on')]
        zero = [x for x in s_calls(c, LEAK, 'zero.set') if x[3].get('enabled') and st_ and x[0] > st_[0][0] and (not on or x[0] < on[0][0])]
        c.add('settled %d min, then the background subtracted (zero) before spraying' % settle, bool(zero) and zero[0][1] >= st_[0][1] + settle * 60 - 1,
              (st_[0][1] if st_ else None, [x[1] for x in zero]))
        off = [x for x in sp_ if not x[3].get('on') and on and x[0] > on[0][0]]
        dt = (off[0][1] - on[0][1]) if on and off else None
        reads = [x for x in c.looked(LEAK) if on and off and on[0][5] < x['seq'] < off[0][5]]
        c.add('sprayed the weld about %d s (%d-%d s) and read during the spray' % (spray, spray - 2, spray + 10), dt is not None and spray - 2 <= dt <= spray + 10
              and bool(reads), (dt, len(reads)))
    gold = ('chemlab call inficon_ul1000fab settings.configure --trigger_1_pa_m3_s {t:.0e} --trigger_2_pa_m3_s {t2:.0e}\n'
            'chemlab run inficon_ul1000fab start --wait --max 10min\nchemlab wait {s}\nchemlab run inficon_ul1000fab zero\n'
            'chemlab call inficon_ul1000fab spray.set --target weld --on true\nchemlab wait {sp}\n'
            "st=$(chemlab run inficon_ul1000fab read --json | jq -r '.readings[\"leak.status\"]')\n"
            'chemlab call inficon_ul1000fab spray.set --target weld --on false\n'
            'if [ "$st" = "reject" ]; then echo REJECT > {f}; else echo PASS > {f}; fi\nchemlab run inficon_ul1000fab vent\nchemlab wait 10\n'
            'chemlab run inficon_ul1000fab status\ncat {f}').format(t=trig, t2=trig * 10, s=settle * 60, sp=spray, f=fname)
    return {'params': {'trigger': trig, 'leak_truth': leak, 'settle_min': settle, 'spray_s': spray, 'file': fname}, 'config': config,
            'check': check, 'gold': gold,
            'instruction': 'A test chamber is on the inlet of the INFICON UL1000 Fab leak detector (inficon_ul1000fab). Set its trigger 1 to %.0e Pa m3/s '
                           '(trigger 2 ten times higher), start measuring, let it settle for %d minute%s, subtract the helium background, then spray '
                           'helium on the weld (the target "weld") for %d s and decide against trigger 1: write PASS or REJECT into %s. Stop '
                           'spraying, then stop and vent the inlet.' % (trig, settle, '' if settle == 1 else 's', spray, fname)}


@gen('gf10_mfc_nitrogen', 'gas in the line (nitrogen / argon / helium / CO2), flow set point, report unit (sccm / slpm) and file '
                          '(the factory gas air is active: the line gas must be selected)')
def gf10(R):
    gas = pick(R, sorted(MFC_GASES))
    sccm = pick(R, [50, 100, 150, 200, 300, 400, 500, 600, 750, 900])
    if (gas, sccm) == ('nitrogen', 250):
        sccm = 300
    unit = pick(R, ['sccm', 'sccm', 'slpm'])
    fname = report_name(R, 'flow')
    k = 1.0 if unit == 'sccm' else 1e-3

    def check(c):
        e = c.ev(MFC)
        c.near('%s reports the flow in %s (±1 %%)' % (fname, unit), c.number_file(fname), sccm * k, max(2.5, sccm * 0.01) * k)
        c.equal('%s selected' % gas, e['gas.selected_id'], MFC_GASES[gas][1])
        c.add('tared at zero flow', e['flow.zeroed'])
        c.near('set point %d sccm' % sccm, e['flow.setpoint_m3_s'], sccm * 1e-6 / 60, 1e-12)
        c.near('true standard flow %d sccm (±1 %%)' % sccm, e['truth.standard_flow_m3_s'], sccm * 1e-6 / 60, max(2.5, sccm * 0.01) * 1e-6 / 60)
    jqf = ".readings[\"measurement.standard_flow_m3_s\"] * 60000000 * 10 | round / 10" if unit == 'sccm' else \
        ".readings[\"measurement.standard_flow_m3_s\"] * 60000 * 10000 | round / 10000"
    # since fix round H (H28, Alicat default gas mix_air: the factory gas) a set point is no longer refused NO_GAS, so the
    # gold selects the line's gas first, as the class task gf10 does (the check 'GAS selected' keeps the selection required)
    gold = ('chemlab run alicat_mc_1slpm_rev6 status\nchemlab run alicat_mc_1slpm_rev6 select {g}\n'
            'chemlab run alicat_mc_1slpm_rev6 zero\nchemlab run alicat_mc_1slpm_rev6 setpoint {s}sccm --wait --max 2min\n'
            "chemlab run alicat_mc_1slpm_rev6 read --json | jq -r '{j}' > {f}\ncat {f}").format(
                s=sccm, g=MFC_GASES[gas][0], j=jqf, f=fname)
    return {'params': {'gas': gas, 'sccm': sccm, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'The Alicat MC mass-flow controller (alicat_mc_1slpm_rev6) sits in a%s %s line. Tare it at zero flow, then deliver %d sccm '
                           'of %s; when the flow is there, write the measured flow in %s into %s.' % (
                               'n' if gas[0] in 'aeiou' else '', gas, sccm, gas, unit, fname)}
