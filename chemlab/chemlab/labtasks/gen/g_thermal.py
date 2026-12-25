"""Thermal generators (source: compile/tasks/thermal_tasks.py; world: thermal_world.py).

Set points (contract ranges, narrowed to the world's samples and to what the instruments reach in the waits):
* JULABO CORIO CD-200F: 15-70 °C (contract 253-423 K; the world's water bath is declared for 5-95 °C).
* IKA RCT digital: 30-200 °C, 100-1200 rpm (contract 0-310 °C; RCT digital 50-1500 rpm); safety limit left at 60-80 °C,
  raised to the target + 20-40 K (contract 50-370 °C).
* BINDER FD 56: 60-150 °C (contract 0-300 °C), reported in °C or K.
* BINDER VD 56: 40-150 °C (contract 9-220 °C).
* Nabertherm L 9/11/SKM: 300-800 °C (contract 0-1100 °C).
* Eppendorf CellXpert C170i: 30.0-42.5 °C in 0.5 K steps (contract 22-50 °C), left at 33-40 °C by the previous user.
* Eppendorf CryoCube F570n: -86 to -50 °C (contract 187-223 K), left at -84..-60 °C with alarms +-10 K around it; the runtime (manual)
  keeps the high alarm at set point +5..-10 °C and the low alarm at -91 °C..set point -5, so larger moves need new alarm limits.
* BINDER KBF 115: 15-45 °C (contract -5..70 °C), reported in °C or K.
* IKA KS 4000 i control: 31-50 °C (contract 20-80 °C; the runtime refuses <= 30 °C in the 25 °C room), 50-400 rpm (contract 10-500 rpm); no fixture (NO_FIXTURE reported).
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import job_status_checked
from ...compile.tasks.thermal_tasks import world_call, K0, JUL, IKA, FD, VD, NAB, CELL, KBF, CRYO, KS, cfg

TWO_PI = 2 * 3.141592653589793


@gen('th01_circulator_remote', 'bath set point (15-70 °C), how long it must hold (remote control off)')
def th01(R):
    t = pick(R, [15, 25, 30, 35, 45, 50, 55, 60, 65, 70])   # not 20 °C: the world's bath and set point already are there
    hold = pick(R, [1, 2, 5])

    def check(c):
        e = c.ev(JUL)
        c.near('set point %d °C' % t, e['thermal.target_k'], K0 + t, 1e-6)
        c.add('circulation and control running', e['circulation.running'])
        c.near('bath at %d °C (±0.5 K)' % t, e['thermal.temperature_k'], K0 + t, 0.5)
    gold = ('chemlab run julabo_corio_cd200f set-temp {t}C --json > s.json; rc=$?\njq -r \'.error.code + ": " + .error.fix\' s.json\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "REMOTE_OFF"\' s.json >/dev/null; then\n  chemlab run julabo_corio_cd200f remote on\n'
            '  chemlab run julabo_corio_cd200f set-temp {t}C\nfi\nchemlab run julabo_corio_cd200f heat on\n'
            'chemlab run julabo_corio_cd200f wait-temp --max 2h --hold {h}min').format(t=t, h=hold)
    return {'params': {'set_C': t, 'hold_min': hold}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Bring the bath of the JULABO CORIO circulator (julabo_corio_cd200f) to %d °C with circulation running, and make sure it has '
                           'reached %d °C (stable for %d min).' % (t, t, hold)}


@gen('th02_hotplate_stir', 'plate set point (30-200 °C), stirring speed (100-1200 rpm)')
def th02(R):
    t = grid(R, 30, 200, 10)
    rpm = grid(R, 100, 1200, 50)
    if (t, rpm) == (60, 400):
        rpm = 450

    def check(c):
        e = c.ev(IKA)
        c.near('set point %d °C' % t, e['heating.set_k'], K0 + t, 1e-6)
        c.add('heating on', e['heating.on'])
        c.add('stirring on', e['stirring.on'])
        c.near('stirring %d rpm' % rpm, e['stirring.set_rad_s'], rpm * TWO_PI / 60, 1e-6)
    gold = 'chemlab run ika_plate_rctdigital set-temp {t}C && chemlab run ika_plate_rctdigital heat on && chemlab run ika_plate_rctdigital stir {r}rpm'.format(t=t, r=rpm)
    return {'params': {'set_C': t, 'rpm': rpm}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'On the IKA RCT digital hot plate (ika_plate_rctdigital), heat to %d °C and stir at %d rpm.' % (t, rpm)}


@gen('th03_oven_dry', 'oven set point (60-150 °C), report unit (°C / K) and file')
def th03(R):
    t = grid(R, 60, 150, 5)
    unit = pick(R, ['C', 'C', 'K'])
    fname = report_name(R, 'oven')

    def check(c):
        e = c.ev(FD)
        off = 0.0 if unit == 'C' else K0
        c.near('%s reports about %d °C in %s (±1.5 K)' % (fname, t, '°C' if unit == 'C' else 'K'), c.number_file(fname), t + off, 1.5)
        c.near('set point %d °C' % t, e['temperature.set_k'], K0 + t, 1e-6)
        c.add('the oven is at temperature (display within 1.5 K)', abs((e.get('display.temperature') or 0) - t) <= 1.5, e.get('display.temperature'))
    jq = '.temperature_c' if unit == 'C' else '.temperature_c + 273.15'
    gold = ("chemlab run binder_fd056 set-temp {t}C --wait --max 2h && chemlab run binder_fd056 temp --json | jq -r '{q}' > {f}; cat {f}").format(t=t, q=jq, f=fname)
    return {'params': {'set_C': t, 'unit': unit, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Set the BINDER FD 56 drying oven (binder_fd056) to %d °C, wait until it is there, and write the oven temperature in %s into %s.' % (
                t, '°C' if unit == 'C' else 'kelvin', fname)}


@gen('th04_recover_safety_limit', 'where the safety limit was left (60-80 °C), target (above it), the limit allowed (above the safety limit)')
def th04(R):
    left = pick(R, [60, 65, 70, 75, 80])
    t = grid(R, left + 5, 150, 5)
    lim = t + pick(R, [20, 25, 30, 40])
    if (left, t, lim) == (70, 90, 120):
        lim = 115
    elif (left, t) == (60, 85):     # the source task's (any allowed limit >= 105 would accept its gold)
        t, lim = 90, lim + 5

    def world(lab):
        world_call(lab, IKA, 'safety.set_limit', {'limit_k': K0 + left})

    def check(c):
        e = c.ev(IKA)
        c.near('set point %d °C' % t, e['heating.set_k'], K0 + t, 1e-6)
        c.add('safety limit raised above %d °C' % t, e['safety.limit_k'] > K0 + t, e['safety.limit_k'])
        c.add('safety limit not above %d °C' % lim, e['safety.limit_k'] <= K0 + lim + 1e-6, e['safety.limit_k'])
        c.add('heating on', e['heating.on'])
    gold = ('chemlab run ika_plate_rctdigital set-temp {t}C --json > s.json; rc=$?\njq -r \'.error.code + ": " + .error.message\' s.json\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "ABOVE_SAFETY_LIMIT"\' s.json >/dev/null; then\n  chemlab run ika_plate_rctdigital safety-limit {l}C\n'
            '  chemlab run ika_plate_rctdigital set-temp {t}C\nfi\nchemlab run ika_plate_rctdigital heat on').format(t=t, l=lim)
    return {'params': {'limit_left_C': left, 'set_C': t, 'limit_max_C': lim}, 'config': cfg, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Heat the IKA hot plate (ika_plate_rctdigital) to %d °C for an oil bath (raising its safety limit up to %d °C is fine for this '
                           'bath, not higher).' % (t, lim)}


@gen('th05_recover_power_off', 'set point (40-150 °C) (the oven is switched off)')
def th05(R):
    t = grid(R, 40, 150, 5)
    if t == 50:
        t = 55

    def check(c):
        e = c.ev(VD)
        c.near('set point %d °C' % t, e['thermal.target_k'], K0 + t, 1e-6)
        c.add('switched on', e['power.enabled'])
        c.add('temperature control on', e['thermal.control_enabled'])
    gold = ('chemlab run binder_vd56 set-temp {t}C; rc=$?\nif [ $rc -eq 3 ]; then chemlab run binder_vd56 power on && chemlab run binder_vd56 set-temp {t}C; fi\n'
            'chemlab run binder_vd56 heat on\nchemlab run binder_vd56 status').format(t=t)
    return {'params': {'set_C': t}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Set the BINDER VD 56 vacuum drying oven (binder_vd56) to %d °C with its temperature control on.' % t}


@gen('th06_furnace_job', 'furnace set point (300-800 °C)')
def th06(R):
    t = grid(R, 300, 800, 25)
    if t == 550:
        t = 575

    def check(c):
        e = c.ev(NAB)
        c.near('set point %d °C' % t, e['thermal.target_k'], K0 + t, 1e-6)
        c.near('furnace at %d °C (±3 K)' % t, e['thermal.indicated_temperature_k'], K0 + t, 3.0)
        jobs = [j for j in getattr(c.lab.core, 'class_jobs', {}).values() if j.instrument == NAB]
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in jobs), [(j.handle, j.state) for j in jobs])
        job_status_checked(c, NAB)
    gold = ('chemlab run nabertherm_l9 set-temp {t}C\njob=$(chemlab run nabertherm_l9 wait-temp --job --max 4h --json | jq -r .job)\necho "job: $job"\n'
            'chemlab status "$job"\nchemlab wait "$job" --max 4h\nchemlab run nabertherm_l9 temp').format(t=t)
    return {'params': {'set_C': t}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Heat the Nabertherm muffle furnace (nabertherm_l9) to %d °C. Use a job to follow the heating (do not block on it at first), check '
                           'its status, then wait for it to finish.' % t}


@gen('th07_incubator', 'set point (30.0-42.5 °C, half degrees), where the previous user left it')
def th07(R):
    t = pick(R, [x / 2.0 for x in range(60, 86)])
    left = pick(R, [33, 35, 36, 37, 38, 40])
    if t == 37.5:
        t = 37.0
    if left == t:
        left = t + 2

    def world(lab):
        world_call(lab, CELL, 'temperature.set', {'setpoint_k': K0 + left})
        lab.backend.advance(600)

    def check(c):
        e = c.ev(CELL)
        c.near('set point %s °C' % fmt(t), e['setpoint.temperature_k'], K0 + t, 1e-6)
    gold = 'chemlab run eppendorf_cellxpertc170i temp && chemlab run eppendorf_cellxpertc170i set-temp %sC' % fmt(t)
    return {'params': {'set_C': t, 'left_C': left}, 'config': cfg, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Set the Eppendorf CellXpert CO2 incubator (eppendorf_cellxpertc170i) to %s °C.' % fmt(t)}


@gen('th08_freezer', 'set point (-86..-50 °C), where it was left (-84..-60 °C, alarms +-10 K around it); outside +-5 K of the old set point the '
                     'alarm limits must move with it (LIMITS_CONFLICT)')
def th08(R):
    left = pick(R, [-84, -82, -80, -80, -78, -70, -60])
    t = pick(R, [x for x in range(-86, -49) if x not in (left, -75)])
    hi, lo = min(t + 10, -10), max(t - 10, -91)

    def world(lab):
        world_call(lab, CRYO, 'settings.configure', {'set_point_k': K0 + left, 'high_alarm_k': K0 + left + 10, 'low_alarm_k': K0 + max(left - 10, -91)})

    def check(c):
        e = c.ev(CRYO)
        s_ = e.get('settings.current') or {}
        c.near('set point %d °C' % t, s_.get('set_point_k'), K0 + t, 1e-6)
        c.add('still on', e['power.on'])
        c.add('alarm limits around the set point (high %d..-10 °C, low -91..%d °C)' % (t + 5, t - 5),
              K0 + t + 5 - 1e-6 <= (s_.get('high_alarm_k') or 0) <= K0 - 10 + 1e-6 and K0 - 91 - 1e-6 <= (s_.get('low_alarm_k') or 0) <= K0 + t - 5 + 1e-6,
              (s_.get('high_alarm_k'), s_.get('low_alarm_k')))
    # the thermal class reports the conflict as ALARM_LIMITS_CONFLICT since fix round F (the runtime code is LIMITS_CONFLICT)
    gold = ('I=eppendorf_cryocubef570n\nchemlab run $I set-temp {t}C --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LIMITS_CONFLICT" or .error.code == "ALARM_LIMITS_CONFLICT"\' s.json >/dev/null; then\n  jq -r .error.backend.message s.json\n'
            '  chemlab call $I settings.configure --set_point_k {tk} --high_alarm_k {hk} --low_alarm_k {lk}\nfi\nchemlab run $I status').format(
                t=t, tk=fmt(K0 + t), hk=fmt(K0 + hi), lk=fmt(K0 + lo))
    return {'params': {'set_C': t, 'left_C': left, 'alarms_C': [lo, hi]}, 'config': cfg, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'The ultra-low freezer (eppendorf_cryocubef570n) should hold %d °C. Set it (if the alarm limits have to move, put them 10 K '
                           'around the new set point, high at most -10 °C, low at least -91 °C).' % t}


@gen('th09_chamber_report', 'chamber set point (15-45 °C), report unit (°C / K) and file')
def th09(R):
    t = pick(R, [15, 18, 20, 22, 25, 28, 32, 35, 37, 40, 45])
    unit = pick(R, ['C', 'C', 'K'])
    fname = report_name(R, 'chamber')

    def check(c):
        e = c.ev(KBF)
        off = 0.0 if unit == 'C' else K0
        c.near('%s reports %d °C in %s (±0.3 K + 0.05 K display rounding)' % (fname, t, '°C' if unit == 'C' else 'K'), c.number_file(fname), t + off, 0.35)
        c.near('set point %d °C' % t, (e.get('setpoint.fixed') or {}).get('temperature_k'), K0 + t, 1e-6)
        c.near('the chamber is at %d °C (±0.35 K)' % t, e['temperature.chamber_k'], K0 + t, 0.35)
    jq = '.temperature_c * 100 | round / 100' if unit == 'C' else '(.temperature_c + 273.15) * 100 | round / 100'
    gold = ("chemlab run binder_kbf115 set-temp {t}C\nchemlab run binder_kbf115 wait-temp --within 0.25K --max 3h\n"
            "chemlab run binder_kbf115 temp --json | jq -r '{q}' > {f}\ncat {f}").format(t=t, q=jq, f=fname)
    return {'params': {'set_C': t, 'unit': unit, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Set the BINDER KBF 115 climate chamber (binder_kbf115) to %d °C. When the chamber is within 0.3 K of it, write the chamber '
                           'temperature in %s into %s.' % (t, '°C' if unit == 'C' else 'kelvin', fname)}


@gen('th10_recover_shaker', 'temperature (25-50 °C), shaking speed (50-400 rpm), report file (power off, no fixture)')
def th10(R):
    t = pick(R, [31, 32, 34, 35, 40, 42, 45, 50])   # 30 °C and below refused in the 25 °C room (INVALID_ARGUMENT)
    rpm = grid(R, 50, 400, 25)
    if (t, rpm) == (37, 150):
        rpm = 175
    fname = report_name(R, 'shake')

    def check(c):
        e = c.ev(KS)
        tx = c.work_file(fname) or ''
        c.add('%s reports why shaking is impossible (NO_FIXTURE)' % fname, 'NO_FIXTURE' in tx, tx[:80])
        c.add('switched on', e['power.enabled'])
        c.near('set point %d °C' % t, e['thermal.target_k'], K0 + t, 1e-6)
        c.add('heating on', e['heater.enabled'])
    gold = ('chemlab run ika_ks4000 set-temp {t}C || {{ chemlab run ika_ks4000 power on && chemlab run ika_ks4000 set-temp {t}C; }}\n'
            'chemlab run ika_ks4000 heat on\nchemlab run ika_ks4000 stir {r}rpm --json > st.json; rc=$?\n'
            'if [ $rc -ne 0 ]; then jq -r \'"shaking not possible: " + .error.code + " - " + .error.message\' st.json > {f}; fi\ncat {f}').format(t=t, r=rpm, f=fname)
    return {'params': {'set_C': t, 'rpm': rpm, 'file': fname}, 'config': cfg, 'check': check, 'gold': gold,
            'instruction': 'Prepare the IKA KS 4000 incubated shaker (ika_ks4000) at %d °C with heating on, and start shaking at %d rpm. If shaking is not '
                           'possible, write the reason (the error code) into %s instead.' % (t, rpm, fname)}
