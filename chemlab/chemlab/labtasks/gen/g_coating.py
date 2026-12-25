"""Coating generators (source: compile/tasks/coating_tasks.py; world: coating_world.py).

Ranges (contract input_schema, narrowed to everyday values):
* Ossila spin coater: program.set_step 0-6000 rpm, 0-1000 s per step (1-3 steps; 500-5000 rpm, 3-60 s: at exactly 6000 rpm the
  adapter's rpm -> rad/s conversion lands a hair above the contract maximum and is refused).
* Ossila dip coater: coating length <= 170 mm, speeds 0.05-125 mm/s, dwell <= 100 h; the clamp closes on the slide thickness
  (substrate.configure 0.1-8 mm: the world's 1 mm slide replaced by 1.0 / 1.1 / 2 / 3 mm slides).
* Ossila doctor blade: gap 0-10 mm in whole µm, travel 1-290 mm (the world's substrate is in place over the source's 200 mm, so
  40-200 mm), speed 0.05-250 mm/s.
* Ossila slot-die: gap 0-13 mm, travel 1-150 mm (40-120), speed <= 75 mm/s, flow 0.03-37.5 mL/min, bed 5-140 °C (30-80).
* Quorum Q150T ES: sputter current 1-150 mA, time 0.02-3600 s (20-180).
* LABOAO CVD tube furnace: purge mode; which of furnace lid / flange is open.
* GEMStar XT: 2-40 cycles; the reactor temperature must equal the loaded chemistry template's (alumina_tma_water, 250 °C).
* Dimatix DMP-2850: drop spacing 1-338 µm, voltage 1-40 V (16-32), platen 15-60 °C (30-60), pattern position on the
  platen (x <= 208 mm, y <= 308 mm; the world's substrate is 100 x 100 mm: 10-90 mm), a 3 x 3 or 4 x 4 pattern with >= 5 drops.
"""
from . import gen, pick, grid, fmt, world_call
from ...compile.tasks.coating_tasks import cfg, _led, K0, RPM, SPIN, DIP, BLADE, SLOT, SPUT, CVD, ALD, JET


def patched(fn):
    def config(c):
        c = cfg(c)
        fn(c)
        return c
    return config


def steps_of(e):
    return [(round(s.get('speed_rad_s') / RPM), s.get('duration_s')) for s in ((e.get('programs.state') or {}).get('steps') or [])]


# ====================================================================== spin coater
@gen('co01_spin_two_step', 'programme of 1-3 steps (speed, time)')
def co01(R):
    n = pick(R, [1, 2, 2, 3])
    prog = []
    for i in range(n):
        lo = 500 if i == 0 else prog[-1][0]
        prog.append((grid(R, lo, 5000, 250) if i else grid(R, 500, 3000, 250), pick(R, [3, 5, 10, 20, 30, 45, 60])))
    if prog == [(500, 5), (3000, 30)]:
        prog[1] = (3500, 30)
    text = ', then '.join('%d rpm for %d s' % p for p in prog)

    def check(c):
        e = c.ev(SPIN)
        c.equal('spin programme finished', e.get('cycle.phase'), 'succeeded')
        c.add('programme %s' % text, steps_of(e) == [(r, float(t)) for r, t in prog], steps_of(e))
        c.add('a film was spun (solution thrown off, solute kept)', _led(e).get('waste_solvent_kg', 0) > 0 and _led(e).get('film_solute_kg', 0) > 0,
              _led(e).get('waste_solvent_kg'))
    gold = ('chemlab run ossila_spincoater method program=%s\njob=$(chemlab run ossila_spincoater start --json | jq -r .job)\n'
            'chemlab wait "$job" --max 10min\nchemlab run ossila_spincoater result') % ','.join('%drpm@%ds' % p for p in prog)
    return {'params': {'program': prog}, 'check': check, 'gold': gold,
            'instruction': 'Spin-coat the substrate on the Ossila spin coater (ossila_spincoater): %s. Wait until the programme has finished.' % text}


@gen('co02_spin_recover_lid', 'speed, time, how far the lid is open')
def co02(R):
    rpm = pick(R, [r for r in range(1000, 5001, 250) if r != 2000])
    t = pick(R, [10, 15, 20, 30, 45, 60])
    angle = pick(R, [0.5, 1.0, 1.5, 1.7])

    def world(lab):
        world_call(lab, SPIN, 'lid.set_angle', {'angle_rad': angle})
        lab.backend.advance(2)

    def check(c):
        e = c.ev(SPIN)
        c.equal('spin finished', e.get('cycle.phase'), 'succeeded')
        a, tt = e.get('lid.angle_rad'), e.get('lid.target_rad')
        c.add('lid closed', a is not None and tt is not None and a <= 0.001 and tt <= 0.001, (a, tt))
        c.add('%d rpm for %d s' % (rpm, t), steps_of(e) == [(rpm, float(t))], steps_of(e))
    gold = ('chemlab run ossila_spincoater method speed={r}rpm time={t}s\nchemlab run ossila_spincoater start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LID_OPEN"\' s.json >/dev/null; then\n  chemlab run ossila_spincoater close lid\n'
            '  chemlab wait 2\n  chemlab run ossila_spincoater start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 5min').format(r=rpm, t=t)
    return {'params': {'rpm': rpm, 'time_s': t, 'lid_angle_rad': angle}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Spin the substrate on the Ossila spin coater (ossila_spincoater) at %d rpm for %d s and wait until it has finished.' % (rpm, t)}


# ====================================================================== dip coater
@gen('co03_dip_recover_clamp', 'slide thickness (the clamp gap), coating length, immersion / withdrawal speeds, dwell, cycles')
def co03(R):
    th = pick(R, [1.0, 1.1, 2.0, 3.0])
    length = grid(R, 20, 60, 5)
    dip = pick(R, [5, 10, 20])
    wd = pick(R, [0.1, 0.5, 1, 2, 5])
    dwell = pick(R, [5, 10, 30, 60])
    cyc = pick(R, [1, 1, 2, 3])
    if (th, length, dip, wd, dwell, cyc) == (1.0, 40, 10, 1, 10, 1):
        dwell = 30

    def edit(c):
        e = next(x for x in c['instruments'] if x['id'] == DIP)
        for st in e['setup']:
            if st.get('capability') == 'substrate.configure':
                from ...compile.tasks.property_meter_world import example
                a = example('ossila_dipcoater', 'substrate.configure') if st['arguments'] == 'contract_example' else dict(st['arguments'])
                a['thickness_m'] = th * 1e-3
                st['arguments'] = a

    def check(c):
        e = c.ev(DIP)
        c.equal('dip programme finished', e.get('cycle.phase'), 'succeeded')
        c.near('clamp closed on the %s mm slide' % fmt(th), e.get('clamp.gap_m'), th * 1e-3, 1e-9)
        led = _led(e)
        c.add('the slide carries a film', (led.get('coated_area_m2') or 0) > 0 and (led.get('film_solute_kg', 0) + led.get('solid_solute_kg', 0)) > 0,
              led.get('coated_area_m2'))
        m = c.native(DIP, 'method.configure')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        c.add('length %d mm, %d / %s mm/s, dwell %d s, %d cycle(s)' % (length, dip, fmt(wd), dwell, cyc),
              abs(a.get('coating_length_m', 0) - length * 1e-3) < 1e-9 and abs(a.get('immersion_speed_m_s', 0) - dip * 1e-3) < 1e-12
              and abs(a.get('withdrawal_initial_m_s', 0) - wd * 1e-3) < 1e-12 and abs(a.get('dwell_s', -1) - dwell) < 1e-9 and a.get('cycles') == cyc, a)
    gold = ('chemlab run ossila_dipcoater method length={l}mm dip-speed={d}mm/s withdraw={w}mm/s cycles={n} dwell={dw}s\n'
            'chemlab run ossila_dipcoater start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ]; then\n  chemlab run ossila_dipcoater gap {th}mm\n  chemlab run ossila_dipcoater start --json > s.json\nfi\n'
            'chemlab wait "$(jq -r .job s.json)" --max 2h').format(l=length, d=dip, w=fmt(wd), n=cyc, dw=dwell, th=fmt(th))
    return {'params': {'slide_mm': th, 'length_mm': length, 'dip_mm_s': dip, 'withdraw_mm_s': wd, 'dwell_s': dwell, 'cycles': cyc},
            'config': patched(edit), 'check': check, 'gold': gold, 'main': 'the slide carries a film',
            'instruction': 'Dip-coat the %s mm thick slide that is in the Ossila dip coater (ossila_dipcoater): %d mm coating length, immersion at '
                           '%d mm/s, withdrawal at %s mm/s, %d s dwell, %d cycle%s. Wait until it has finished.' % (
                               fmt(th), length, dip, fmt(wd), dwell, cyc, '' if cyc == 1 else 's')}


# ====================================================================== doctor blade
@gen('co04_blade_coat', 'blade gap, travel distance, speed')
def co04(R):
    gap = pick(R, [25, 50, 75, 100, 150, 200, 250, 300])
    dist = grid(R, 40, 200, 10)
    sp = pick(R, [2, 5, 10, 20, 30, 50])
    if (gap, dist, sp) == (100, 200, 10):
        sp = 20
    elif (gap, dist, sp) == (75, 190, 20):     # the source task's (was 100 / 200 / 10, the help example's gap)
        sp = 10

    def check(c):
        e = c.ev(BLADE)
        c.near('travelled %d mm' % dist, e.get('stage.position_m'), dist * 1e-3, 1e-6)
        c.equal('blade coating finished', e.get('cycle.phase'), 'succeeded')
        c.near('gap %d µm left' % gap, e.get('gap.left_target_m'), gap * 1e-6, 1e-12)
        c.near('gap %d µm right' % gap, e.get('gap.right_target_m'), gap * 1e-6, 1e-12)
        m = c.native(BLADE, 'method.configure')
        c.near('speed %d mm/s' % sp, ((m[-1][1].get('arguments') or {}).get('speed_m_s') if m else None), sp * 1e-3, 1e-12)
    gold = ('chemlab run ossila_doctorblade gap {g}um\nchemlab run ossila_doctorblade method distance={d}mm speed={s}mm/s\n'
            'job=$(chemlab run ossila_doctorblade start --json | jq -r .job)\nchemlab wait "$job" --max 30min\n'
            'chemlab run ossila_doctorblade result').format(g=gap, d=dist, s=sp)
    return {'params': {'gap_um': gap, 'distance_mm': dist, 'speed_mm_s': sp}, 'check': check, 'gold': gold,
            'instruction': 'Blade-coat the substrate on the Ossila doctor blade coater (ossila_doctorblade) with a %d µm blade gap, over %d mm at '
                           '%d mm/s, and wait until it has finished.' % (gap, dist, sp)}


@gen('co05_blade_recover_step', 'the asked gap (not a whole µm; the nearest whole µm is accepted, both on a .5)')
def co05(R):
    while True:
        g = round(R.uniform(20, 400), 1)
        if abs(g - round(g)) > 1e-9 and g != 87.5:
            break
    ok = sorted({int(g // 1), int(g // 1) + 1}) if abs(g % 1 - 0.5) < 1e-9 else [int(round(g))]

    def check(c):
        e = c.ev(BLADE)
        l, r = e.get('gap.left_target_m'), e.get('gap.right_target_m')
        c.add('gap set to the whole µm nearest %s µm (%s) on both sides' % (fmt(g), ' or '.join('%d µm' % x for x in ok)),
              l == r and any(abs((l or 0) - x * 1e-6) < 1e-12 for x in ok), (l, r))
        c.add('gap reached', abs((e.get('gap.left_m') or 0) - (l or -1)) < 1e-12)
    gold = ('chemlab run ossila_doctorblade gap {g}um --json > g.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' g.json\n"
            'if [ $rc -eq 2 ] && jq -e \'.error.code == "BAD_STEP"\' g.json >/dev/null; then\n  chemlab run ossila_doctorblade gap {n}um\nfi').format(
                g=fmt(g, 1), n=ok[-1])
    return {'params': {'gap_um': g}, 'check': check, 'gold': gold,
            'instruction': 'Set the blade gap of the Ossila doctor blade coater (ossila_doctorblade) to %s µm on both sides; if the coater does '
                           'not take that value, use the nearest value it accepts.' % fmt(g, 1)}


# ====================================================================== slot die
@gen('co06_slotdie_recover_prime', 'die gap, bed temperature, travel, speed, ink flow, prime volume (the die is not primed)')
def co06(R):
    while True:   # the metered-film window of the runtime: 0.5 <= gap / wet film <= 10, wet film = flow / (0.1 m x speed)
        gap = pick(R, [50, 75, 100, 150, 200])
        sp = pick(R, [2, 5, 10, 15, 20])
        flow = pick(R, [0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0])
        film_um = flow * 1e-6 / 60 / (0.1 * sp * 1e-3) * 1e6
        if 0.5 <= gap / film_um <= 10:
            break
    temp = grid(R, 30, 80, 5)
    dist = grid(R, 40, 120, 10)
    prime = pick(R, [100, 150, 200])          # (50 µL is refused: still NOT_PRIMED)
    if (gap, temp, dist, sp, flow) == (100, 40, 120, 10, 1.2):
        temp = 45
    elif (gap, temp, dist, sp, flow) == (75, 70, 110, 5, 0.8):     # the source task's
        temp = 75

    def check(c):
        e = c.ev(SLOT)
        c.add('a film on the substrate', _led(e).get('film_solute_kg', 0) > 0, _led(e).get('film_solute_kg'))
        c.equal('slot-die coating finished', e.get('cycle.phase'), 'succeeded')
        c.near('bed set to %d °C' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        c.add('heater on', e.get('thermal.enabled'))
        m = c.native(SLOT, 'method.configure')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        c.add('%d mm at %d mm/s with %s mL/min' % (dist, sp, fmt(flow)), abs(a.get('distance_m', 0) - dist * 1e-3) < 1e-9
              and abs(a.get('speed_m_s', 0) - sp * 1e-3) < 1e-12 and abs(a.get('flow_m3_s', 0) - flow * 1e-6 / 60) < 1e-15, a)
        c.add('die gap %d µm' % gap, abs((e.get('gap.left_target_m') or 0) - gap * 1e-6) < 1e-12 and abs((e.get('gap.right_target_m') or 0) - gap * 1e-6) < 1e-12,
              (e.get('gap.left_target_m'), e.get('gap.right_target_m')))
    gold = ('chemlab run ossila_slotdie gap {g}um\nchemlab run ossila_slotdie set-temp {t}C\n'
            'chemlab run ossila_slotdie method distance={d}mm speed={s}mm/s flow={f}mL/min\n'
            'chemlab run ossila_slotdie start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_PRIMED"\' s.json >/dev/null; then\n  chemlab run ossila_slotdie prime {p}uL\n'
            '  chemlab run ossila_slotdie start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 1h').format(
                g=gap, t=temp, d=dist, s=sp, f=fmt(flow), p=prime)
    return {'params': {'gap_um': gap, 'bed_C': temp, 'distance_mm': dist, 'speed_mm_s': sp, 'flow_mL_min': flow, 'prime_uL': prime},
            'check': check, 'gold': gold,
            'instruction': 'Slot-die coat the substrate on the Ossila slot-die coater (ossila_slotdie) with a %d µm die gap, the bed at %d °C, '
                           'over %d mm at %d mm/s with %s mL/min of ink. If the die has to be primed first, prime it with %d µL. Wait until '
                           'the coating has finished.' % (gap, temp, dist, sp, fmt(flow), prime)}


# ====================================================================== sputter, CVD, ALD, inkjet
@gen('co07_sputter_vent_open', 'sputter current, time, report unit (nm / Å) and file')
def co07(R):
    cur = pick(R, [10, 20, 30, 40, 60, 80])
    t = pick(R, [20, 30, 45, 90, 120, 180])
    unit = pick(R, ['nm', 'nm', 'angstrom'])
    fname = pick(R, ['thickness_%s.txt' % ('nm' if unit == 'nm' else 'A'), 'film_thickness.txt', 'ftm.txt'])
    f = 1e9 if unit == 'nm' else 1e10

    def check(c):
        e = c.ev(SPUT)
        c.near('%s reports the monitor thickness in %s' % (fname, 'nm' if unit == 'nm' else 'Å'), c.number_file(fname),
               (e.get('ftm.thickness_m') or 0) * f, 0.05 if unit == 'nm' else 0.5)
        c.equal('coating run finished', e.get('cycle.phase'), 'succeeded')
        lots = _led(e).get('lots') or [{}]
        c.add('metal deposited on the samples', sum(lots[0].get('sample_kg') or [0]) > 0, lots[0].get('sample_kg'))
        c.add('chamber vented and open', e.get('chamber.opened'))
        m = c.native(SPUT, 'method.configure')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        c.add('%d mA for %d s' % (cur, t), abs(a.get('sputter_current_a', 0) - cur * 1e-3) < 1e-12 and abs(a.get('duration_s', 0) - t) < 1e-9, a)
    gold = ('chemlab run quorum_q150tes method current={c}mA time={t}s\njob=$(chemlab run quorum_q150tes start --json | jq -r .job)\n'
            'chemlab wait "$job" --max 30min\n'
            "chemlab run quorum_q150tes result --json | jq -r '.result.thickness_m * {f:.0e}' > {fn}\n"
            'chemlab run quorum_q150tes vacuum vent\nchemlab wait 30\nchemlab run quorum_q150tes open chamber\ncat {fn}').format(c=cur, t=t, f=f, fn=fname)
    gold = gold.replace('1e+09', '1e9').replace('1e+10', '1e10')
    return {'params': {'current_mA': cur, 'time_s': t, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Sputter-coat the samples in the Quorum Q150T ES (quorum_q150tes) at %d mA for %d s. Write the film thickness of the '
                           'thickness monitor in %s into %s, then vent the chamber and open it.' % (cur, t, 'nm' if unit == 'nm' else 'ångström (Å)', fname)}


@gen('co08_cvd_recover_open', 'which of the furnace lid and the tube flange is open (one, the other, both); world-only: the source gold reads the refusals and solves all three')
def co08(R):
    case = pick(R, ['furnace', 'flange', 'both'])

    def world(lab):
        if case == 'furnace':
            world_call(lab, CVD, 'flange.set', {'opened': False})
        elif case == 'flange':
            world_call(lab, CVD, 'furnace.set', {'opened': False})
        lab.backend.advance(5)

    def check(c):
        e = c.ev(CVD)
        c.equal('purge run finished', (e.get('cycle.phase'), e.get('cycle.stage')), ('succeeded', 'finished'))
        c.add('furnace and flange closed', not e.get('furnace.opened') and not e.get('flange.opened'))
    fixes = {'furnace': 'close furnace', 'flange': 'close flange'}
    gold = ('chemlab run laboao_cvdltf12p50 start --mode purge --json > s.json; rc=$?\n'
            'if [ $rc -ne 0 ]; then\n  jq -r \'.error.code + ": " + .error.fix\' s.json\n'
            + ''.join('  chemlab run laboao_cvdltf12p50 %s\n' % fixes[k] for k in (['furnace', 'flange'] if case == 'both' else [case]))
            + '  chemlab run laboao_cvdltf12p50 start --mode purge --json > s.json\nfi\n'
            'chemlab wait "$(jq -r .job s.json)" --max 30min\nchemlab run laboao_cvdltf12p50 result')
    return {'params': {'open': case}, 'world': world if case != 'both' else None, 'check': check, 'gold': gold, 'world_only': True,
            'kind': 'recovery: %s open' % ('furnace lid and flange' if case == 'both' else 'furnace lid' if case == 'furnace' else 'tube flange'),
            'instruction': 'Run a purge cycle (start mode purge) on the LABOAO CVD tube furnace (laboao_cvdltf12p50) and wait until it has finished.'}


@gen('co09_ald_alumina', 'number of cycles (the reactor temperature is fixed by the loaded chemistry: 250 °C)')
def co09(R):
    n = pick(R, [2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40])
    temp = 250                  # method.configure refuses any other reactor temperature (REFERENCE_TEMPERATURE_RANGE of the template)

    def check(c):
        e = c.ev(ALD)
        c.equal('%d cycles done' % n, e.get('cycle.completed'), n)
        c.equal('ALD recipe finished', e.get('cycle.phase'), 'succeeded')
        c.add('alumina film grown', (_led(e).get('film_mol') or {}).get('Al2O3', 0) > 0, _led(e).get('film_mol'))
        c.add('door closed', not e.get('door.opened'))
        m = c.native(ALD, 'method.configure')
        c.near('reactor %d °C' % temp, ((m[-1][1].get('arguments') or {}).get('reactor_k') if m else None), K0 + temp, 1e-6)
    gold = ('chemlab run arradiance_gemstarxt power on\nchemlab run arradiance_gemstarxt close door\n'
            'chemlab run arradiance_gemstarxt method cycles={n} temp={t}C\njob=$(chemlab run arradiance_gemstarxt start --json | jq -r .job)\n'
            'chemlab wait "$job" --max 4h\nchemlab run arradiance_gemstarxt result').format(n=n, t=temp)
    return {'params': {'cycles': n, 'reactor_C': temp}, 'check': check, 'gold': gold,
            'instruction': 'Grow %d ALD cycles of alumina at %d °C on the substrate in the Arradiance GEMStar (arradiance_gemstarxt) and wait '
                           'until the recipe has finished.' % (n, temp)}


@gen('co10_inkjet_cross', 'pattern (3x3 / 4x4, >= 5 drops), position, drop spacing, voltage, platen temperature, pattern name')
def co10(R):
    size = pick(R, [3, 4])
    while True:
        rows = [''.join(pick(R, '01') for _ in range(size)) for _ in range(size)]
        if sum(r.count('1') for r in rows) >= 5 and rows != ['010', '111', '010']:
            break
    x, y = grid(R, 10, 90, 5), grid(R, 10, 90, 5)          # on the 100 x 100 mm substrate
    sp = pick(R, [10, 15, 20, 25, 30, 40, 50])
    v = grid(R, 16, 32, 1)
    temp = grid(R, 30, 60, 5)
    name = pick(R, ['p%d' % R.randint(1, 99), 'grid', 'test_pattern', 'dots'])
    drops = sum(r.count('1') for r in rows)

    def check(c):
        e = c.ev(JET)
        c.equal('print finished', e.get('cycle.phase'), 'succeeded')
        c.add('%d drops printed' % drops, (e.get('jet.drop_count') or 0) >= drops, e.get('jet.drop_count'))
        c.near('platen at %d °C set point' % temp, e.get('thermal.platen_target_k'), K0 + temp, 1e-6)
        c.add('ink deposited', _led(e).get('deposit_solute_kg', 0) > 0, _led(e).get('deposit_solute_kg'))
        p = c.native(JET, 'pattern.configure')
        a = (p[-1][1].get('arguments') or {}) if p else {}
        c.add('pattern %s at %d mm, %d mm' % ('/'.join(rows), x, y), [''.join(str(int(b)) for b in r) if isinstance(r, list) else str(r) for r in (a.get('rows') or [])] == rows
              and abs(a.get('x_m', -1) - x * 1e-3) < 1e-9 and abs(a.get('y_m', -1) - y * 1e-3) < 1e-9, a)
        mc = c.native(JET, 'method.configure')
        ma = (mc[-1][1].get('arguments') or {}) if mc else {}
        c.add('%d µm drop spacing at %d V' % (sp, v), abs((ma.get('drop_spacing_m') or 0) - sp * 1e-6) < 1e-12 and abs((ma.get('voltage_v') or 0) - v) < 1e-9,
              (ma.get('drop_spacing_m'), ma.get('voltage_v')))
    gold = ('chemlab run fujifilm_dmp2850 method spacing={s}um voltage={v}V pattern={p} at={x}mm,{y}mm pattern-name={n}\n'
            'chemlab run fujifilm_dmp2850 set-temp {t}C\njob=$(chemlab run fujifilm_dmp2850 start --json | jq -r .job)\n'
            'chemlab wait "$job" --max 1h\nchemlab run fujifilm_dmp2850 result').format(s=sp, v=v, p='/'.join(rows), x=x, y=y, n=name, t=temp)
    return {'params': {'rows': rows, 'x_mm': x, 'y_mm': y, 'spacing_um': sp, 'voltage_V': v, 'platen_C': temp, 'name': name},
            'check': check, 'gold': gold,
            'instruction': 'Print the pattern %s (named "%s") on the FUJIFILM Dimatix DMP-2850 (fujifilm_dmp2850) at x = %d mm, y = %d mm with '
                           '%d µm drop spacing at %d V and the platen at %d °C. Wait until the print has finished.' % (
                               '/'.join(rows), name, x, y, sp, v, temp)}
