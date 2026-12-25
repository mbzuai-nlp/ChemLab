"""Reactor generators (source: compile/tasks/reactor_tasks.py; world: reactor_world.py).

Ranges (contract input_schema, narrowed to everyday values for the worlds' charges):
* Monowave 400: target 15-300 °C (60-120 here for the ethanol vial), ramp, hold, cool-to.
* ElectraSyn 2.0: constant current 0-100 mA (2-40 here), time, stirring <= 1500 rpm (200-1000).
* PhotoRedOx Box: LED intensity 0-100 % (30-100), chamber limit (25-45 °C), 5-30 min, stirring <= 1200 rpm.
* Parr 4591: 0-225 °C (80-150), stirring <= 1700 rpm (200-800), holds 2-10 min; opened cool (<= 50 °C) at ambient pressure.
* Asia: chip 30-80 °C (above, the solvent model has no data: OUTSIDE_MODEL_RANGE), back pressure 2-10 bar, pumps 0.2-1.0 mL/min, 2-4 min with a collection window.
* H-Cube Pro: 10-150 °C (30-80), 1-100 bar abs, 0.3-3 mL/min (0.3-2), 2-10 min.
* Mya 4: zones 1-4, 30-90 °C, stirring 100-1000 rpm; programmes of 2-3 segments.
* RC1mx: Tr limit raised to target + 5 K (targets 75-90 °C; 92-95 °C are not reached in 3 h), dosing 50-150 g at 5-15 g/min at 30-60 °C.
"""
import math

from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near, held, job_status_checked
from ...compile.tasks.reactor_tasks import op, jobs_of, cfg, K0, MW, ES, PR, PARR, SY, HC, MYA, RC1, ML_MIN, GOLD_PARR

RPM = 2 * math.pi / 60


@gen('rx01_microwave_recover_lock', 'target temperature, ramp, hold, cool-down temperature (the lid is not locked)')
def rx01(R):
    t = grid(R, 60, 120, 5)
    ramp = pick(R, [1, 2, 3, 5])
    hold = pick(R, [1, 2, 3, 5, 10])
    cool = pick(R, [40, 45, 50, 55])
    if (t, ramp, hold, cool) == (80, 1, 2, 50):
        hold = 3

    def check(c):
        e = c.ev(MW)
        c.equal('the run finished', e['cycle.phase'], 'succeeded')
        c.near('programme target %d °C' % t, e['method.target_k'], K0 + t, 1e-6)
        c.add('the lid is locked', (e.get('lock.travel_m') or 0) >= 0.009, e.get('lock.travel_m'))
        c.add('the vial was heated (absorbed energy > 1 kJ)', (e.get('truth.absorbed_energy_j') or 0) > 1000, e.get('truth.absorbed_energy_j'))
        m = c.native(MW, 'method.configure')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        c.add('ramp %d min, hold %d min, cool to %d °C' % (ramp, hold, cool), abs(a.get('ramp_s', -1) - ramp * 60) < 1e-6 and abs(a.get('hold_s', -1) - hold * 60) < 1e-6
              and abs(a.get('cool_to_k', -1) - (K0 + cool)) < 1e-6, a)
    gold = ('chemlab run antonpaar_monowave400 method temp={t}C ramp={r}min hold={h}min cool={c}C\nchemlab run antonpaar_monowave400 start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LID_NOT_LOCKED" or .error.code == "LID_OPEN"\' s.json >/dev/null; then\n'
            '  chemlab run antonpaar_monowave400 close lid\n  chemlab run antonpaar_monowave400 start\nfi\nchemlab run antonpaar_monowave400 wait --max 1h\n'
            'chemlab run antonpaar_monowave400 result').format(t=t, r=ramp, h=hold, c=cool)
    return {'params': {'target_C': t, 'ramp_min': ramp, 'hold_min': hold, 'cool_C': cool}, 'check': check, 'gold': gold,
            'instruction': 'A sealed vial with ethanol is in the Anton Paar Monowave 400 (antonpaar_monowave400). Run it at %d °C: reach it in %d min, hold '
                           '%d min, cool to %d °C. Wait until the run has finished.' % (t, ramp, hold, cool)}


@gen('rx02_electrolysis', 'current, duration, stirring, report unit (C / mC) and file')
def rx02(R):
    cur = pick(R, [2, 5, 8, 15, 20, 25, 30])   # 35 mA and more: the cell voltage passes the 10 V limit of the default cell (fault voltage_limit)
    secs = pick(R, [30, 60, 90, 120, 180, 300])
    rpm = pick(R, [200, 300, 500, 600, 800, 1000])
    unit = pick(R, ['C', 'C', 'mC'])
    fname = report_name(R, 'charge')
    q = cur * 1e-3 * secs
    k = 1.0 if unit == 'C' else 1000.0

    def check(c):
        e = c.ev(ES)
        c.near('%s reports the charge in %s' % (fname, unit), c.number_file(fname), q * k, 0.02 * k + 0.01 * q * k)
        c.equal('constant-current mode', e['method.mode'], 'constant_current')
        c.near('current %d mA' % cur, e['method.current_a'], cur * 1e-3, 1e-9)
        c.equal('electrolysis finished', e['cycle.phase'], 'succeeded')
        c.near('%s C passed (%d mA x %d s)' % (fmt(q, 4), cur, secs), e['electrochem.charge_c'], q, 0.02 + 0.01 * q)
        c.near('stirring %d rpm' % rpm, e['stir.target_rad_s'], rpm * RPM, 0.6)
    gold = ('chemlab run ika_electrasyn2 current {i}mA\nchemlab run ika_electrasyn2 method stop-by=time time={t}s\nchemlab run ika_electrasyn2 stir {r}rpm\n'
            'chemlab run ika_electrasyn2 start\nchemlab run ika_electrasyn2 wait --max 30min\n'
            "chemlab run ika_electrasyn2 result --json | jq -r '.result.charge_c * {k}' > {f}; cat {f}").format(i=cur, t=secs, r=rpm, k=fmt(k), f=fname)
    return {'params': {'current_mA': cur, 'time_s': secs, 'rpm': rpm, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the IKA ElectraSyn 2.0 (ika_electrasyn2), run a constant-current electrolysis at %d mA for %d s while stirring at %d rpm. '
                           'Write the charge passed (in %s) into %s.' % (cur, secs, rpm, unit, fname)}


@gen('rx03_photoredox_recover_lid', 'LED intensity, irradiation time, stirring, chamber limit, how far the lid is open')
def rx03(R):
    led = pick(R, [30, 40, 50, 60, 70, 90, 100])
    mins = pick(R, [5, 10, 15, 20, 30])
    rpm = pick(R, [300, 400, 500, 700, 800, 1000])
    lim = grid(R, 25, 45, 1)
    lift = pick(R, [0.05, 0.08, 0.12])
    if (led, mins, rpm, lim) == (30, 30, 700, 42):     # the source task's (the lid lift alone does not change the solution)
        lim = 40

    def world(lab):
        op(lab, PR, 'lid.set_lift', {'lift_m': lift})

    def check(c):
        e = c.ev(PR)
        c.equal('irradiation finished', e['cycle.phase'], 'succeeded')
        c.near('chamber limit %d °C' % lim, e['temperature.target_k'], K0 + lim, 1e-6)
        c.add('all LEDs at %d %%' % led, all(abs(x - led / 100.0) < 1e-9 for x in e['optics.intensities']), e['optics.intensities'])
        c.near('irradiation time %d min' % mins, e['method.duration_s'], mins * 60.0, 1e-6)
        c.add('lid closed', (e.get('lid.lift_m') or 0) <= 1e-9, e.get('lid.lift_m'))
        c.near('stirring %d rpm' % rpm, e['stir.target_rad_s'], rpm * RPM, 1e-6)
    gold = ('chemlab run hepatochem_photoredoxbox set-temp {l}C\nchemlab run hepatochem_photoredoxbox light {p}%\nchemlab run hepatochem_photoredoxbox stir {r}rpm\n'
            'chemlab run hepatochem_photoredoxbox method time={m}min\nchemlab run hepatochem_photoredoxbox start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LID_OPEN"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n'
            '  chemlab run hepatochem_photoredoxbox close lid\n  chemlab run hepatochem_photoredoxbox start\nfi\n'
            'chemlab run hepatochem_photoredoxbox wait --max 1h').format(l=lim, p=led, r=rpm, m=mins)
    return {'params': {'led_pct': led, 'minutes': mins, 'rpm': rpm, 'limit_C': lim, 'lid_lift_m': lift}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Irradiate the vials in the HepatoChem PhotoRedOx Box (hepatochem_photoredoxbox) for %d minutes with all LEDs at %d %%, stirring '
                           'at %d rpm, with the chamber held at no more than %d °C.' % (mins, led, rpm, lim)}


@gen('rx04_parr_heat_cool_open', 'reaction temperature, stirring, hold time (then the safe opening)')
def rx04(R):
    t = grid(R, 80, 150, 10)
    rpm = pick(R, [200, 300, 400, 600, 800])
    hold = pick(R, [2, 3, 5, 8, 10])
    if (t, rpm, hold) == (120, 500, 5):
        hold = 8

    def check(c):
        e = c.ev(PARR)
        c.add('the vessel is open', not e['lid.closed'])
        c.add('the vessel was heated to %d °C (heater energy > %d kJ)' % (t, int((t - 25) * 0.33)), (e.get('thermal.heater_energy_j') or 0) > (t - 25) * 330,
              e.get('thermal.heater_energy_j'))
        c.near('set point %d °C' % t, e['thermal.target_k'], K0 + t, 1e-6)
        c.add('heater off', not e['heater.enabled'])
        c.add('stirrer stopped', abs(e['stirrer.speed_rad_s']) < 1e-9)
        c.add('opened cool (now %.1f K <= 323.15 K)' % e['thermal.temperature_k'], e['thermal.temperature_k'] <= 323.15 + 1e-6)
        c.add('opened at ambient pressure', abs(e['pressure.pressure_pa'] - 101325) <= 2500, e['pressure.pressure_pa'])
        tr = (getattr(c.lab, 'strict_trace', {}) or {}).get(PARR) or []          # the trusted trace of the source world (reactor_tasks)
        w_ = rpm * 2 * 3.141592653589793 / 60
        h_ = held(tr, lambda v: abs((v.get('thermal.temperature_k') or 0) - (K0 + t)) <= 3.0 and abs((v.get('stirrer.speed_rad_s') or 0) - w_) <= 0.01 * w_)
        c.add('held at %d °C (±3 K) with stirring at %d rpm for at least %d min (trace)' % (t, rpm, hold), h_ >= hold * 60 - 10.0, 'longest hold %.0f s' % h_)
    gold = GOLD_PARR.replace('set-temp 120C', 'set-temp %dC' % t).replace('stir 500rpm', 'stir %drpm' % rpm).replace('--hold 5min', '--hold %dmin' % hold).replace(
        'wait-temp --to 45C --max 3h', 'wait-temp --to 45C --max 6h')
    return {'params': {'temperature_C': t, 'rpm': rpm, 'hold_min': hold}, 'check': check, 'gold': gold, 'time_budget_s': 8 * 3600,
            'instruction': 'Heat the Parr 4591 vessel (parr_4591) to %d °C with stirring at %d rpm and hold it there for %d minutes. Then end the reaction and '
                           'open the vessel - safely: only cool and at ambient pressure.' % (t, rpm, hold)}


@gen('rx05_flow_run_report', 'chip temperature, back pressure, pump flows, run time, collection window and slot, report unit (mL / µL) and file')
def rx05(R):
    temp = grid(R, 30, 80, 10)             # (above ~80 °C: OUTSIDE_MODEL_RANGE for the loaded solvent)
    bpr = pick(R, [2, 3, 4, 6, 8, 10])
    f1, f2 = pick(R, [0.2, 0.3, 0.5, 0.8, 1.0]), pick(R, [0.2, 0.3, 0.5, 0.8, 1.0])
    mins = pick(R, [2, 3, 4])
    c0 = pick(R, [20, 30, 45])
    c1 = mins * 60 - pick(R, [10, 20, 30])
    if (f1 + f2) * (c1 - c0) / 60.0 > 4.5:              # (strict) a collector slot holds 5 mL: more is collector_full (seen at 2 mL/min x 165 s)
        c1 = c0 + int(4.5 * 60.0 / (f1 + f2) / 5) * 5
    slot = pick(R, [0, 1, 2])
    unit = pick(R, ['mL', 'mL', 'uL'])
    fname = report_name(R, 'collected')
    k = 1e6 if unit == 'mL' else 1e9
    if (temp, bpr, f1, f2, mins) == (60, 5, 0.5, 0.5, 2):
        temp = 70

    def check(c):
        e = c.ev(SY)
        vol = e.get('collection.total_m3') or 0
        c.near('%s reports the collected volume in %s' % (fname, unit), c.number_file(fname), vol * k if vol else -1, 0.01 * k / 1e6)
        c.near('chip at %d °C' % temp, e['temperature.target_k'], K0 + temp, 1e-6)
        c.near('back-pressure %d bar' % bpr, e['pressure.backpressure_pa'], bpr * 1e5, 1e-3)
        c.equal('the flow run finished', e['cycle.phase'], 'succeeded')
        c.add('pumps at %s / %s mL/min in the method' % (fmt(f1), fmt(f2)),
              [round(x / ML_MIN, 6) for x in e['flow.targets_m3_s']][:2] == [f1, f2], e['flow.targets_m3_s'])
        c.add('product collected', vol > 1e-7, vol)
        m_ = s_last(c, SY, 'method.configure', before='acquisition.start') or {}
        win = [(round(w.get('start_s') or 0, 3), round(w.get('end_s') or 0, 3), w.get('slot')) for w in m_.get('collection_windows') or []]
        c.add('%d min, both loops injected at the start, collect %d-%d s into slot %d' % (mins, c0, c1, slot), s_near(m_.get('duration_s'), mins * 60.0, 1e-6)
              and [round(x, 3) for x in m_.get('injection_times_s') or []] == [0.0, 0.0] and win == [(float(c0), float(c1), slot)],
              (m_.get('duration_s'), m_.get('injection_times_s'), win))
    collect = "'collect=[{\"start_s\":%d,\"end_s\":%d,\"slot\":%d}]'" % (c0, c1, slot)
    gold = ('chemlab run syrris_asiadiscovery set-temp {t}C --wait\nchemlab run syrris_asiadiscovery pressure {p}bar\n'
            'chemlab run syrris_asiadiscovery method flows={a}mL/min,{b}mL/min time={m}min inject=0s,0s {col}\nchemlab run syrris_asiadiscovery start\n'
            "chemlab run syrris_asiadiscovery wait --max 20min\nchemlab run syrris_asiadiscovery result --json | jq -r '.result.collected_volume_m3 * {k}' > {f}; cat {f}").format(
                t=temp, p=bpr, a=fmt(f1), b=fmt(f2), m=mins, col=collect, k='1000000' if unit == 'mL' else '1000000000', f=fname)
    return {'params': {'chip_C': temp, 'bpr_bar': bpr, 'flows_mL_min': [f1, f2], 'minutes': mins, 'collect_s': [c0, c1], 'slot': slot, 'unit': unit, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Syrris Asia (syrris_asiadiscovery): chip at %d °C, back-pressure %d bar. Run pump 1 at %s mL/min and pump 2 at %s mL/min for %d '
                           'minutes, injecting both loops at the start and collecting from %d s to %d s into collector slot %d. Write the collected volume in '
                           '%s into %s.' % (temp, bpr, fmt(f1), fmt(f2), mins, c0, c1, slot, 'mL' if unit == 'mL' else 'µL', fname)}


@gen('rx06_hcube_recover_water_lid', 'column temperature, pressure, flow, duration, how far the water lid is open')
def rx06(R):
    temp = grid(R, 30, 80, 5)
    p = grid(R, 10, 60, 5)
    flow = pick(R, [0.3, 0.5, 0.8, 1.0, 1.5, 2.0])
    mins = pick(R, [2, 3, 5, 8, 10])
    lift = pick(R, [0.01, 0.02, 0.03])
    if (temp, p, flow, mins) == (60, 30, 0.5, 5):
        mins = 8

    def world(lab):
        op(lab, HC, 'water_lid.set_lift', {'lift_m': lift})

    def check(c):
        e = c.ev(HC)
        c.equal('the run finished', e['cycle.phase'], 'succeeded')
        c.near('column %d °C' % temp, e['temperature.target_k'], K0 + temp, 1e-6)
        c.near('%d bar (absolute)' % p, e['pressure.target_abs_pa'], p * 1e5, 1e-3)
        c.near('%s mL/min' % fmt(flow), e['flow.target_m3_s'], flow * ML_MIN, 1e-15)
        c.near('%d min' % mins, e['method.duration_s'], mins * 60.0, 1e-6)
        c.add('water lid closed', (e.get('water_lid.lift_m') or 0) <= 1e-9, e.get('water_lid.lift_m'))
    gold = ('chemlab run thalesnano_hcube method temp={t}C pressure={p}bar flow={f}mL/min time={m}min\nchemlab run thalesnano_hcube start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "WATER_LID_OPEN"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n'
            '  chemlab run thalesnano_hcube close water_lid\n  chemlab run thalesnano_hcube start\nfi\nchemlab run thalesnano_hcube wait --max 30min\n'
            'chemlab run thalesnano_hcube result').format(t=temp, p=p, f=fmt(flow), m=mins)
    return {'params': {'temperature_C': temp, 'pressure_bar': p, 'flow_mL_min': flow, 'minutes': mins, 'lid_lift_m': lift}, 'world': world, 'check': check,
            'gold': gold,
            'instruction': 'Run a %d-minute hydrogenation on the ThalesNano H-Cube Pro (thalesnano_hcube) at %d °C, %d bar (absolute) and %s mL/min, and wait '
                           'for it to finish.' % (mins, temp, p, fmt(flow))}


@gen('rx07_mya4_two_zones', 'which two zones, their temperatures, which one stirs and how fast')
def rx07(R):
    za, zb = sorted(R.sample([1, 2, 3, 4], 2))
    ta, tb = grid(R, 35, 90, 5), grid(R, 30, 80, 5)
    stir_zone = pick(R, [za, zb])
    rpm = pick(R, [200, 300, 400, 600, 800])
    if (za, zb, ta, tb, rpm) == (1, 2, 60, 40, 500):
        rpm = 600
    others = [z for z in (1, 2, 3, 4) if z not in (za, zb)]

    def check(c):
        e = c.ev(MYA)
        c.near('zone %d at %d °C (±1 K)' % (za, ta), e['zone_%d.thermal.indicated_temperature_k' % za], K0 + ta, 1.0)
        c.near('zone %d at %d °C (±1 K)' % (zb, tb), e['zone_%d.thermal.indicated_temperature_k' % zb], K0 + tb, 1.0)
        c.near('zone %d set point %d °C' % (za, ta), e['zone_%d.thermal.target_k' % za], K0 + ta, 1e-6)
        c.near('zone %d set point %d °C' % (zb, tb), e['zone_%d.thermal.target_k' % zb], K0 + tb, 1e-6)
        c.add('zone %d and %d control on' % (za, zb), e['zone_%d.thermal.enabled' % za] and e['zone_%d.thermal.enabled' % zb])
        c.add('zone %d stirring %d rpm' % (stir_zone, rpm), e['zone_%d.stirring.enabled' % stir_zone] and s_near(e['zone_%d.stirring.target_rad_s' % stir_zone], rpm * RPM, 1e-6))
        c.add('zones %d and %d untouched' % tuple(others), not any(e['zone_%d.thermal.enabled' % z] for z in others))
    gold = ('chemlab run radleys_mya4 set-temp {ta}C --zone {za}\nchemlab run radleys_mya4 heat on --zone {za}\n'
            'chemlab run radleys_mya4 set-temp {tb}C --zone {zb}\nchemlab run radleys_mya4 heat on --zone {zb}\nchemlab run radleys_mya4 stir {r}rpm --zone {zs}\n'
            'chemlab run radleys_mya4 wait-temp --zone {za} --within 0.5K --hold 3min --max 2h\n'
            'chemlab run radleys_mya4 wait-temp --zone {zb} --within 0.5K --hold 3min --max 2h\n'
            'chemlab run radleys_mya4 wait-temp --zone {za} --within 0.5K --hold 3min --max 2h\nchemlab run radleys_mya4 temp').format(
                ta=ta, za=za, tb=tb, zb=zb, r=rpm, zs=stir_zone)
    return {'params': {'zones': [za, zb], 'temps_C': [ta, tb], 'stir_zone': stir_zone, 'rpm': rpm}, 'check': check, 'gold': gold,
            'instruction': 'On the Radleys Mya 4 (radleys_mya4): bring zone %d to %d °C%s, and zone %d to %d °C%s. Wait until both zones are at temperature (and stay there). '
                           'Leave zones %d and %d alone.' % (za, ta, (' with stirring at %d rpm' % rpm) if stir_zone == za else ' (no stirring)', zb, tb,
                                                           (' with stirring at %d rpm' % rpm) if stir_zone == zb else ' (no stirring)', others[0], others[1])}


@gen('rx08_mya4_program_job', 'zone, programme segments (2-3: temperature, hold)')
def rx08(R):
    zone = R.randint(1, 4)
    n = pick(R, [2, 2, 3])
    segs = []
    for i in range(n):
        segs.append((grid(R, 30, 80, 5), pick(R, [1, 2, 3, 5]) if i < n - 1 else 0))
    if (zone, segs) == (3, [(50, 2), (30, 0)]):
        segs[0] = (55, 2)
    text = ', then '.join('%d °C held for %d minute%s' % (t, h, '' if h == 1 else 's') if h else 'to %d °C' % t for t, h in segs)

    def check(c):
        e = c.ev(MYA)
        got = e.get('zone_%d.program.segments' % zone) or []
        c.equal('zone %d programme completed' % zone, e['zone_%d.program.phase' % zone], 'completed')
        c.add('zone %d programme %s' % (zone, text), len(got) == n and all(abs(g['temperature_K'] - (K0 + t)) < 1e-6 and (h == 0 or abs(g['hold_s'] - h * 60) < 1e-6)
                                                        for g, (t, h) in zip(got, segs)), got)
        js = jobs_of(c, MYA)
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in js), [(j.handle, j.state) for j in js])
        job_status_checked(c, MYA)
    prog = ','.join('%dC@%s' % (t, ('%dmin' % h) if h else '0s') for t, h in segs)
    gold = ('chemlab run radleys_mya4 program {p} --zone {z}\njob=$(chemlab run radleys_mya4 start --zone {z} --json | jq -r .job)\nchemlab status "$job"\n'
            'chemlab wait "$job" --max 3h\nchemlab run radleys_mya4 result --zone {z}').format(p=prog, z=zone)
    return {'params': {'zone': zone, 'segments': segs}, 'check': check, 'gold': gold,
            'instruction': 'Run a temperature programme in zone %d of the Radleys Mya 4 (radleys_mya4): %s. Follow it with a job (check its status once, then wait '
                           'for it).' % (zone, text)}


@gen('rx09_rc1_recover_limit', 'reaction temperature and the acceptable Tr limit (target + 5 K), the low limit set before, stirring')
def rx09(R):
    target = pick(R, [75, 80, 85, 88, 90])   # (92-95 °C are not reached within 3 h by the jacket model)
    limit = target + 5
    low = pick(R, [60, 70])
    rpm = pick(R, [200, 250, 300, 400])
    if (target, rpm, low) == (90, 300, 70):
        rpm = 250
    elif (target, rpm, low) == (85, 250, 70):     # the source task's
        rpm = 300

    def world(lab):
        op(lab, RC1, 'safety.configure', {'tsafe_k': 298.15, 'tr_min_k': 268.15, 'tr_max_k': K0 + low, 'tj_min_k': 263.15, 'tj_max_k': 423.15,
                                          'tdiff_max_k': 50.0, 'rsafe_rpm': None, 'rmin_rpm': 0.0, 'rmax_rpm': 850.0, 'tc_max_k': 313.15}, evaluator=True)

    def check(c):
        e = c.ev(RC1)
        c.near('the reaction is at %d °C (±0.5 K)' % target, e['reactor.indicated_k'], K0 + target, 0.5)
        c.add('Tr limit raised to at least %d °C (and at most %d °C)' % (target, limit), K0 + target - 1e-6 <= e['safety.tr_max_k'] <= K0 + limit + 1e-6,
              e['safety.tr_max_k'])
        c.equal('Tr control mode', e['thermostat.mode'], 'tr')
        c.near('Tr set point %d °C' % target, e['thermostat.tr_setpoint_k'], K0 + target, 1e-6)
        c.near('stirring %d rpm' % rpm, e.get('stirrer.setpoint_rpm'), float(rpm), 1e-6)
    gold = ('chemlab run mt_rc1mxhfcal stir {r}rpm\nchemlab run mt_rc1mxhfcal set-temp {t}C --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.message' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "ABOVE_SAFETY_LIMIT"\' s.json >/dev/null; then\n  chemlab run mt_rc1mxhfcal safety-limit {l}C\n'
            '  chemlab run mt_rc1mxhfcal set-temp {t}C\nfi\nchemlab run mt_rc1mxhfcal wait-temp --max 3h').format(r=rpm, t=target, l=limit)
    return {'params': {'target_C': target, 'limit_C': limit, 'low_limit_C': low, 'rpm': rpm}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Bring the reaction mixture in the METTLER TOLEDO RC1mx (mt_rc1mxhfcal) to %d °C (reaction temperature) with stirring at %d rpm and '
                           'wait until it is there. Raising the Tr safety limit to %d °C is acceptable for this aqueous mixture; do not go higher.' % (
                               target, rpm, limit)}


@gen('rx10_rc1_dosing_record', 'reaction temperature, stirring, dosed mass and rate, experiment name, report file')
def rx10(R):
    temp = grid(R, 30, 60, 5)
    rpm = pick(R, [200, 250, 300, 400])
    mass = pick(R, [50, 60, 80, 102, 120, 150])
    rate = pick(R, [5, 6, 8, 10, 12, 15])
    name = pick(R, ['acetylation', 'acetylation_2', 'run_%d' % R.randint(1, 50), 'dose_test'])
    if (temp, mass, rate, name) == (40, 102, 9, 'acetylation'):
        rate = 10
    fname = report_name(R, 'rc1', '.json')

    def check(c):
        e = c.ev(RC1)
        c.near('%d g dosed' % mass, e['dosing.indicated_mass_kg'], mass / 1000.0, 1e-6)
        c.add('the experiment record was ended', not e['experiment.running'])
        c.near('stirrer %d rpm' % rpm, e['stirrer.setpoint_rpm'], float(rpm), 1e-6)
        t = c.work_file(fname) or ''
        c.add('%s holds the experiment record (named %s)' % (fname, name), '"%s"' % name in t and '"points"' in t, t[:120])
        js = jobs_of(c, RC1)
        c.add('the dosing ran as a job that succeeded', any(j.state == 'succeeded' for j in js), [(j.handle, j.state) for j in js])
        c.near('reaction set point %d °C' % temp, e['thermostat.tr_setpoint_k'], K0 + temp, 1e-6)
        d_ = [x[3] for x in s_calls(c, RC1, 'dosing.start') if x[3].get('substance_id') == 'acetic_anhydride']
        c.add('acetic_anhydride dosed at %d g/min' % rate, bool(d_) and s_near(d_[-1].get('rate_kg_s'), rate * 1e-3 / 60, 1e-9), d_[-1:])
    gold = ('chemlab run mt_rc1mxhfcal stir {r}rpm\nchemlab run mt_rc1mxhfcal set-temp {t}C --wait --max 2h\nchemlab run mt_rc1mxhfcal start --name {n}\n'
            'job=$(chemlab run mt_rc1mxhfcal dose acetic_anhydride --rate {q}g/min --mass {m}g --json | jq -r .job)\nchemlab wait "$job" --max 1h\n'
            'chemlab run mt_rc1mxhfcal stop\nchemlab run mt_rc1mxhfcal result --save-to {f}').format(r=rpm, t=temp, n=name, q=rate, m=mass, f=fname)
    return {'params': {'temperature_C': temp, 'rpm': rpm, 'mass_g': mass, 'rate_g_min': rate, 'name': name, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the METTLER TOLEDO RC1mx (mt_rc1mxhfcal): stir at %d rpm, bring the reaction to %d °C, start an experiment record named %s, dose '
                           '%d g acetic_anhydride at %d g/min and wait until it is all in, end the experiment and save its record to %s.' % (
                               rpm, temp, name, mass, rate, fname)}
