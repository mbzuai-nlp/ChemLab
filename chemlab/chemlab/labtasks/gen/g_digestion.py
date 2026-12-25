"""Digestion generators (source: compile/tasks/digestion_tasks.py; world: digestion_world.py).

Ranges (contract input_schema; method / material ids from assets/reactions/multiwave_7101_digestion_library/templates.json):
* Multiwave 7101: 24 rack positions; digestion.load_template sample 1-200 mg (0.05-0.2 g here), acid 0.1-5 mL (3-5 mL);
  library methods "EPA 3051A HNO3" (epa_3051a_hno3), "EPA 3051A HNO3+HCl" (epa_3051a_hno3_hcl), "EPA 3052 HNO3+HF"
  (epa_3052_hno3_hf) on NIST SRM soils / sediments (2709a, 2710a, 2711a, 2702, 1646a); methods.set_step 0-300 °C, <= 99 min,
  power <= 1500 W (new methods: 150-240 °C, 5-30 min, 600-1500 W).
* DigiPREP MS: thermal 20-180 °C (65-110 here), ramp 5-30 min, hold 10-60 min.
* 909 UV Digester: method.configure 80-100 °C, 1-999 min (30-120 min).
* HydrolEx H-506: positions 1-6 (the world's milk-powder beakers moved), hydrolysis 1-7200 s (10-60 min).
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from ...compile.tasks import digestion_world as DW
from ...compile.tasks.digestion_tasks import cfg, _recs, K0, MW, DP, UV, HX
import json

METHODS = {'epa_3051a_hno3': 'EPA 3051A HNO3', 'epa_3051a_hno3_hcl': 'EPA 3051A HNO3+HCl', 'epa_3052_hno3_hf': 'EPA 3052 HNO3+HF'}
MATERIALS = {'nist_srm_2709a': 'NIST SRM 2709a San Joaquin soil', 'nist_srm_2710a': 'NIST SRM 2710a Montana soil',
             'nist_srm_2711a': 'NIST SRM 2711a Montana soil', 'nist_srm_2702': 'NIST SRM 2702 marine sediment',
             'nist_srm_1646a': 'NIST SRM 1646a estuarine sediment'}


def load_args(mat, meth, mass, acid):
    return '--material %s --method %s --mass %sg --acid %smL' % (mat, meth, fmt(mass), fmt(acid))


# ====================================================================== Multiwave
@gen('dg01_multiwave_epa_run', 'rack position, reference material, EPA method, sample mass, acid volume, report file')
def dg01(R):
    pos = R.randint(1, 24)
    mat = pick(R, sorted(MATERIALS))
    meth = pick(R, sorted(METHODS))
    mass = pick(R, [0.05, 0.1, 0.15, 0.2])
    acid = pick(R, [3, 3.5, 4, 4.5, 5])
    fname = report_name(R, 'digest', '.json')

    def check(c):
        e = c.ev(MW)
        recs = _recs(e)
        t = c.work_file(fname) or ''
        try:
            rec = json.loads(t).get('result') or {}
        except ValueError:
            rec = {}
        c.add('%s is the evaluation of vessel %d (%s, programme complete)' % (fname, pos, mat),
              rec.get('slot_index') == pos - 1 and rec.get('material_id') == mat and rec.get('status') == 'complete', str(rec)[:200])
        c.add('one method run recorded', len(recs) == 1, recs)
        c.add('the run used %s and completed' % METHODS[meth], bool(recs) and recs[-1].get('method') == METHODS[meth] and recs[-1].get('result') == 'completed',
              recs[-1] if recs else None)
        c.add('a vessel at position %d' % pos, (e.get('rack.occupied_slots') or [False] * 24)[pos - 1])
        loads_ok(c, [pos - 1], mat, meth, mass, acid)
    gold = ('chemlab run multiwave_7101 open door\nchemlab run multiwave_7101 load {p} {la}\nchemlab run multiwave_7101 close door\n'
            'chemlab run multiwave_7101 method name="{mn}"\njob=$(chemlab run multiwave_7101 start --json | jq -r .job)\n'
            'chemlab wait "$job" --max 3h\nchemlab run multiwave_7101 result --slot {p} --save-to {f}').format(
                p=pos, la=load_args(mat, meth, mass, acid), mn=METHODS[meth], f=fname)
    return {'params': {'position': pos, 'material': mat, 'method': meth, 'mass_g': mass, 'acid_mL': acid, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Anton Paar Multiwave 7101 (multiwave_7101), digest %s g of %s (material %s) in %s mL of acid at rack '
                           'position %d with the %s method (method id %s, library method "%s"). Run it to the end and save the evaluation of '
                           'vessel %d as %s.' % (fmt(mass), MATERIALS[mat], mat, fmt(acid), pos, METHODS[meth].replace('EPA ', 'EPA '), meth,
                                                 METHODS[meth], pos, fname)}


@gen('dg02_multiwave_new_method', 'method name, temperature, ramp time, hold time, power limit')
def dg02(R):
    name = pick(R, ['MYDIGEST2', 'SOIL_200', 'LEAF_DIG', 'TEST%d' % R.randint(1, 99), 'MW_%d' % R.randint(100, 999)])
    temp = grid(R, 150, 240, 10)
    ramp = pick(R, [5, 10, 15, 20, 25, 30])
    hold = pick(R, [5, 10, 15, 20, 30])
    power = grid(R, 600, 1500, 100)

    def check(c):
        e = c.ev(MW)
        m = next((x for x in e.get('methods.library') or [] if x.get('name') == name), None)
        c.add('method %s exists' % name, m is not None)
        steps = (m or {}).get('steps') or []
        c.add('two steps: %d °C for %d min, then %d °C for %d min' % (temp, ramp, temp, hold),
              [(s.get('temperature_C'), s.get('time_s')) for s in steps] == [(float(temp), ramp * 60.0), (float(temp), hold * 60.0)], steps)
        c.near('power limit %d W' % power, (m or {}).get('max_power_W'), float(power), 1e-6)
        c.equal('%s selected' % name, e.get('methods.selected'), name)
    return {'params': {'name': name, 'temperature_C': temp, 'ramp_min': ramp, 'hold_min': hold, 'power_W': power}, 'check': check,
            'instruction': 'On the Multiwave 7101 (multiwave_7101), create a digestion method named %s that ramps to %d °C in %d min and then '
                           'holds %d °C for %d min, with a microwave power limit of %d W, and make it the selected method.' % (
                               name, temp, ramp, temp, hold, power),
            'gold': 'chemlab run multiwave_7101 method name=%s temp=%dC ramp=%dmin hold=%dmin power=%dW && chemlab run multiwave_7101 status' % (
                name, temp, ramp, hold, power)}


@gen('dg03_recover_door', 'rack positions (2-4), material, EPA method, mass, acid (the door is closed for loading, open for starting)')
def dg03(R):
    n = pick(R, [1, 2, 2, 3, 4])
    pos = sorted(R.sample(range(1, 25), n))
    mat = pick(R, sorted(MATERIALS))
    meth = pick(R, sorted(METHODS))
    mass = pick(R, [0.05, 0.1, 0.15, 0.2])
    acid = pick(R, [3, 4, 5])
    if (pos, mat, meth, mass, acid) == ([5, 22], 'nist_srm_2710a', 'epa_3051a_hno3_hcl', 0.1, 4):     # the source task's
        mass = 0.15
    ps = ','.join(map(str, pos))

    def world(lab):
        from . import world_call
        if meth != 'epa_3051a_hno3':
            world_call(lab, MW, 'methods.select', {'name': METHODS[meth]})

    def check(c):
        e = c.ev(MW)
        c.add('the selected method runs', e.get('run.status') in ('running', 'cooling', 'finished') and e.get('run.method') == METHODS[meth],
              (e.get('run.status'), e.get('run.method')))
        occ = e.get('rack.occupied_slots') or []
        c.add('vessels at positions %s' % ps, len(occ) >= 24 and all(occ[p - 1] for p in pos) and sum(1 for x in occ if x) == n, occ)
        c.add('the door is closed', e.get('door.closed'))
        loads_ok(c, [p - 1 for p in pos], mat, meth, mass, acid)
    la = load_args(mat, meth, mass, acid)
    gold = ('chemlab run multiwave_7101 load {p} {la} --json > l.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' l.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "DOOR_CLOSED"\' l.json >/dev/null; then\n  chemlab run multiwave_7101 open door\n'
            '  chemlab run multiwave_7101 load {p} {la}\nfi\nchemlab run multiwave_7101 start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "DOOR_OPEN"\' s.json >/dev/null; then\n  chemlab run multiwave_7101 close door\n'
            '  chemlab run multiwave_7101 start\nfi\nchemlab run multiwave_7101 status').format(p=ps, la=la)
    return {'params': {'positions': pos, 'material': mat, 'method': meth, 'mass_g': mass, 'acid_mL': acid},
            'world': world, 'check': check, 'gold': gold,
            'instruction': 'On the Multiwave 7101 (multiwave_7101), put %s with %s g of %s (%s) and %s mL acid each at position%s %s for %s '
                           '(%s), then start the selected method ("%s").' % (
                               'one vessel' if n == 1 else '%d vessels' % n, fmt(mass), MATERIALS[mat], mat, fmt(acid), '' if n == 1 else 's',
                               ps, METHODS[meth], meth, METHODS[meth])}


def loads_ok(c, slots, mat, meth, mass_g, acid_ml):
    """Each rack index got its last vessel load with the asked material, method, mass and acid (load arguments)."""
    last = {}
    for x in s_calls(c, MW, 'digestion.load_template'):
        last[x[3].get('slot_index')] = x[3]
    bad = {i + 1: last.get(i) for i in slots if not (last.get(i) and last[i].get('material_id') == mat and last[i].get('method_id') == meth
                                                     and s_near(last[i].get('sample_mass_kg'), mass_g * 1e-3, 1e-9)
                                                     and s_near(last[i].get('acid_volume_m3'), acid_ml * 1e-6, 1e-11))}
    return c.add('vessel(s) loaded with %s g of %s in %s mL acid for %s' % (fmt(mass_g), mat, fmt(acid_ml), meth), not bad, bad or sorted(i + 1 for i in slots))


# ====================================================================== DigiPREP
@gen('dg04_digiprep_programme', 'block temperature, ramp time, hold time, report file')
def dg04(R):
    temp = grid(R, 65, 110, 5)
    ramp = pick(R, [5, 10, 15, 20, 30])
    hold = pick(R, [10, 15, 20, 30, 45, 60])
    if (temp, ramp, hold) == (95, 10, 20):
        hold = 30
    fname = report_name(R, 'block')

    def check(c):
        e = c.ev(DP)
        c.equal('cycle succeeded', e.get('cycle.phase'), 'succeeded')
        c.add('held at least %d min at %d °C' % (hold, temp), (e.get('cycle.hold_elapsed_s') or 0) >= hold * 60 - 1e-6, e.get('cycle.hold_elapsed_s'))
        c.near('final programme temperature %d °C' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        c.add('mineral dissolved in the tube', (e.get('truth.dissolved_mol') or 0) > 0, e.get('truth.dissolved_mol'))
        c.near('%s reports the block temperature (°C, ±1 K)' % fname, c.number_file(fname), (e.get('thermal.indicated_temperature_k') or 0) - K0, 1.0)
        m = s_last(c, DP, 'method.configure', before='acquisition.start') or {}
        kn = sorted(((k.get('time_s'), k.get('temperature_k')) for k in m.get('knots') or []), key=lambda k: k[0] or 0)
        c.add('programme: ramp to %d °C in %d min, hold %d min' % (temp, ramp, hold), bool(kn) and s_near(kn[-1][0], ramp * 60.0, 1.0)
              and s_near(kn[-1][1], K0 + temp, 1e-6) and s_near(m.get('hold_s'), hold * 60.0, 1e-6), (kn, m.get('hold_s')))
        c.near('held %d min (not longer)' % hold, e.get('cycle.hold_elapsed_s'), hold * 60.0, 1.0)
    gold = ('chemlab run scp_digiprepms power on\nchemlab run scp_digiprepms method temp={t}C ramp={r}min hold={h}min\n'
            'job=$(chemlab run scp_digiprepms start --json | jq -r .job)\nchemlab wait "$job" --max 6h\nchemlab run scp_digiprepms result\n'
            "chemlab run scp_digiprepms status --json | jq -r '.state.temperature_k - 273.15' > {f}\ncat {f}").format(t=temp, r=ramp, h=hold, f=fname)
    return {'params': {'temperature_C': temp, 'ramp_min': ramp, 'hold_min': hold, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Run a digestion cycle on the SCP DigiPREP MS block (scp_digiprepms): ramp to %d °C in %d min and hold %d min at %d °C. '
                           'Wait until the cycle has ended and write the block temperature in °C into %s.' % (temp, ramp, hold, temp, fname)}


@gen('dg05_recover_power', 'programme temperature and hold (the block is switched off)')
def dg05(R):
    temp = pick(R, [t for t in range(60, 111, 5) if t != 90])
    hold = pick(R, [10, 15, 20, 30, 45, 60])

    def check(c):
        e = c.ev(DP)
        c.equal('cycle running', e.get('cycle.phase'), 'running')
        c.add('switched on', e.get('power.enabled'))
        c.near('constant %d °C programme' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        m = s_last(c, DP, 'method.configure', before='acquisition.start') or {}
        c.add('constant %d °C with a %d min hold' % (temp, hold), bool(m.get('knots')) and all(s_near(k.get('temperature_k'), K0 + temp, 1e-6) for k in m['knots'])
              and s_near(m.get('hold_s'), hold * 60.0, 1e-6), m)
    gold = ('chemlab run scp_digiprepms method temp={t}C hold={h}min\nchemlab run scp_digiprepms start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "POWER_OFF"\' s.json >/dev/null; then\n  chemlab run scp_digiprepms power on\n'
            '  chemlab run scp_digiprepms start\nfi').format(t=temp, h=hold)
    return {'params': {'temperature_C': temp, 'hold_min': hold}, 'check': check, 'gold': gold,
            'instruction': 'Start a constant %d °C digestion programme with a %d-min hold on the DigiPREP MS (scp_digiprepms).' % (temp, hold)}


# ====================================================================== 909 UV
@gen('dg06_uv_recover_shield', 'digestion temperature and time (the protective shield is open)')
def dg06(R):
    temp = pick(R, [t for t in range(80, 96) if t != 90])
    mins = pick(R, [30, 45, 60, 90, 120])

    def check(c):
        e = c.ev(UV)
        c.equal('UV digestion succeeded', e.get('cycle.phase'), 'succeeded')
        c.near('%d °C' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        c.add('the shield is closed', not e.get('shield.open_target'))
        c.add('the sample was digested (parent converted)', sum(e.get('truth.converted_mol') or [0]) > 0, e.get('truth.converted_mol'))
        c.near('digested %d min' % mins, e.get('cycle.elapsed_s'), mins * 60.0, 1.0)
    gold = ('chemlab run metrohm_909uv method temp={t}C hold={m}min\nchemlab run metrohm_909uv start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "SHIELD_OPEN"\' s.json >/dev/null; then\n  chemlab run metrohm_909uv close shield\n'
            '  chemlab wait 2\n  chemlab run metrohm_909uv start --json > s.json\nfi\njob=$(jq -r .job s.json)\nchemlab wait "$job" --max 3h\n'
            'chemlab run metrohm_909uv result').format(t=temp, m=mins)
    return {'params': {'temperature_C': temp, 'minutes': mins}, 'check': check, 'gold': gold, 'time_budget_s': 4 * 3600,
            'instruction': 'Digest the samples in the Metrohm 909 UV Digester (metrohm_909uv) at %d °C for %d min and wait until it has finished.' % (temp, mins)}


@gen('dg07_uv_whole_degree', 'asked temperature (not a whole °C; the nearest whole °C is accepted), time')
def dg07(R):
    while True:
        t = round(R.uniform(80.2, 99.8), 1)
        if abs(t - round(t)) > 0.05 and abs(t % 1 - 0.5) > 1e-9 and t != 92.4 and round(t) != 90:   # 90 °C: the world's set point
            break
    want = int(round(t))
    mins = pick(R, [15, 20, 30, 45, 60, 90, 120])

    def check(c):
        e = c.ev(UV)
        c.near('%d °C (nearest whole degree to %s °C)' % (want, fmt(t, 1)), e.get('thermal.target_k'), K0 + want, 1e-6)
        c.add('method set', e.get('method.configured'))
        c.near('%d min left on the timer' % mins, e.get('cycle.remaining_s'), mins * 60.0, 1e-6)
    gold = ('chemlab run metrohm_909uv method temp={t}C hold={m}min --json > m.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.message' m.json\n"
            'if [ $rc -eq 2 ] && jq -e \'.error.code == "BAD_STEP"\' m.json >/dev/null; then\n  chemlab run metrohm_909uv method temp={w}C hold={m}min\nfi\n'
            'chemlab run metrohm_909uv status').format(t=fmt(t, 1), w=want, m=mins)
    return {'params': {'asked_C': t, 'minutes': mins}, 'check': check, 'gold': gold,
            'instruction': 'Set the Metrohm 909 UV Digester (metrohm_909uv) to digest at %s °C for %d min (do not start it). If the instrument does '
                           'not take that temperature, use the nearest temperature it accepts.' % (fmt(t, 1), mins)}


# ====================================================================== HydrolEx
def hydrolex_config(positions):
    def config(c):
        c = cfg(c)
        e = next(x for x in c['instruments'] if x['id'] == HX)
        e['setup'] = [s for s in e['setup'] if s.get('capability') != 'sample.configure' or s['arguments'].get('substance_id') != 'buchi_milk_powder']
        e['setup'] += [{'capability': 'sample.configure', 'arguments': dict(DW.HYDROLEX_SAMPLE, position=p), 'evaluator': True} for p in positions]
        return c
    return config


def positions(R):
    n = pick(R, [1, 2, 2, 3, 4])
    return sorted(R.sample(range(1, 7), n))


@gen('dg08_hydrolysis', 'beaker positions (1-4 of 6), hydrolysis time, report file')
def dg08(R):
    pos = positions(R)
    mins = pick(R, [15, 20, 30, 40, 45, 60])
    if (pos, mins) == ([1, 3], 30):
        mins = 45
    fname = report_name(R, 'hydrolysis')
    ps = ','.join(map(str, pos))

    def check(c):
        e = c.ev(HX)
        c.equal('hydrolysis complete', (e.get('cycle.phase'), e.get('cycle.stage')), ('succeeded', 'hydrolysis_complete'))
        led = e.get('truth.fat_ledger') or {}
        bound = led.get('bound_in_vessels_kg')
        c.add('bound fat released in the beakers', bound is not None and bound < 0.8 * 0.8 * (led.get('initial_fat_kg') or 0), bound)
        c.add('stopcocks %s open, the others closed' % ps, [round(e.get('valve_%d.angle_rad' % i) or 0, 3) > 1 for i in range(1, 7)] == [i in pos for i in range(1, 7)])
        t = c.work_file(fname) or ''
        c.add('%s has the record (phase succeeded)' % fname, 'succeeded' in t, t[:120])
        m = c.native(HX, 'method.configure')
        c.near('hydrolysis %d min' % mins, ((m[-1][1].get('arguments') or {}).get('hydrolysis_s') if m else None), mins * 60.0, 1e-6)
    gold = ('chemlab run buchi_hydrolexh power on\nchemlab run buchi_hydrolexh method hold={m}min\nchemlab run buchi_hydrolexh preheat on --wait\n'
            'chemlab run buchi_hydrolexh load {p}\njob=$(chemlab run buchi_hydrolexh start --json | jq -r .job)\nchemlab wait "$job" --max 3h\n'
            'chemlab run buchi_hydrolexh result > {f}\ncat {f}').format(m=mins, p=ps, f=fname)
    return {'params': {'positions': pos, 'minutes': mins, 'file': fname}, 'config': hydrolex_config(pos), 'check': check, 'gold': gold,
            'instruction': 'The BUCHI HydrolEx H-506 (buchi_hydrolexh) has sample beakers at position%s %s. Hydrolyse them for %d min (preheat '
                           'the unit first), wait until the hydrolysis is complete and write its record into %s.' % (
                               '' if len(pos) == 1 else 's', ' and '.join(map(str, pos)) if len(pos) <= 2 else ps, mins, fname)}


@gen('dg09_recover_preheat', 'beaker positions, hydrolysis time (the unit is not preheated)')
def dg09(R):
    pos = positions(R)
    mins = pick(R, [10, 15, 30, 40, 45, 60])
    ps = ','.join(map(str, pos))

    def check(c):
        e = c.ev(HX)
        c.equal('hydrolysis running', e.get('cycle.phase'), 'running')
        c.add('preheated 10 min before', (e.get('thermal.preheat_s') or 0) >= 600 - 1e-6, e.get('thermal.preheat_s'))
        lift = e.get('rack.lift_m')
        c.add('rack down', lift is not None and lift <= 1e-9, lift)
        c.add('stopcocks %s open' % ps, [round(e.get('valve_%d.angle_rad' % i) or 0, 3) > 1 for i in range(1, 7)] == [i in pos for i in range(1, 7)])
        c.near('a %d min hydrolysis' % mins, (s_last(c, HX, 'method.configure', before='acquisition.start') or {}).get('hydrolysis_s'), mins * 60.0, 1e-6)
    gold = ('chemlab run buchi_hydrolexh power on\nchemlab run buchi_hydrolexh method hold={m}min\nchemlab run buchi_hydrolexh load {p}\n'
            'chemlab run buchi_hydrolexh start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_PREHEATED"\' s.json >/dev/null; then\n  chemlab run buchi_hydrolexh preheat on --wait\n'
            '  chemlab run buchi_hydrolexh start\nfi').format(m=mins, p=ps)
    return {'params': {'positions': pos, 'minutes': mins}, 'config': hydrolex_config(pos), 'check': check, 'gold': gold,
            'instruction': 'Start a %d-min hydrolysis of the beaker%s at position%s %s of the BUCHI HydrolEx (buchi_hydrolexh).' % (
                mins, '' if len(pos) == 1 else 's', '' if len(pos) == 1 else 's', ' and '.join(map(str, pos)) if len(pos) <= 2 else ps)}
