"""Enclosure generators (source: compile/tasks/enclosure_tasks.py; world: enclosure_world.py).

* Esco Airstream AC2 biosafety cabinet: sash positions close / safe (190 mm, the working opening) / open (470 mm); the blower starts only with the sash
  open; the UV lamp only with the sash closed and the blower off (opening the sash switches the UV off and the light on).
* Esco Frontier Acela fume hood: sash 0-670 mm, stop at 457 mm (above only held); night setback; fan and light switches.
* Inert PureLab HE glovebox: antechamber cycles, blower speed, box pressure set point -15..+15 mbar gauge (the note of the class
  verb), gas purification on / off.
"""
from . import gen, pick, grid, fmt, report_name, world_call
from ...compile.tasks.strict_checks import calls as s_calls
from ...compile.tasks.enclosure_tasks import GB, BSC, HOOD


# ====================================================================== biosafety cabinet
@gen('en01_bsc_startup', 'starting state (sash closed / fully open / closed with the UV lamp on), work light on or off')
def en01(R):
    start = pick(R, ['closed', 'open', 'uv'])
    light = pick(R, ['on', 'on', 'off'])
    if (start, light) == ('closed', 'on'):
        light = pick(R, ['off'])

    def world(lab):
        if start == 'open':
            world_call(lab, BSC, 'sash.move', {'direction': 'up'})
            lab.backend.advance(5)
            world_call(lab, BSC, 'sash.move', {'direction': 'up'})
            lab.backend.advance(5)
        elif start == 'uv':
            world_call(lab, BSC, 'uv.toggle', {})
            lab.backend.advance(5)

    def check(c):
        e = c.ev(BSC)
        c.equal('sash at the safe height', e['sash.status'], 'safe')
        c.equal('blower on', e['fan.state'], 'on')
        c.equal('airflow OK', e['airflow.status'], 'ok')
        c.add('work light %s' % light, bool(e['lamp.on']) == (light == 'on'), e['lamp.on'])
        c.add('UV lamp off', not e['uv.on'])
    gold = ('chemlab run esco_ac24s8 status\nchemlab run esco_ac24s8 fan on --wait --json > f.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' f.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "SASH_CLOSED"\' f.json >/dev/null; then\n  chemlab run esco_ac24s8 sash safe\n'
            '  chemlab run esco_ac24s8 fan on --wait\nfi\n' + ('chemlab run esco_ac24s8 sash safe\n' if start == 'open' else '') +
            'chemlab run esco_ac24s8 light %s\nchemlab run esco_ac24s8 read' % light)
    return {'params': {'start': start, 'light': light}, 'world': world, 'check': check, 'gold': gold,
            'kind': 'recovery: %s' % {'closed': 'sash closed', 'open': 'sash fully open', 'uv': 'sash closed, UV lamp on'}[start],
            'instruction': 'Prepare the Esco biosafety cabinet (esco_ac24s8) for work: blower running with the airflow OK at the safe working '
                           'height, work light %s.' % light}


@gen('en02_bsc_uv', 'state after the work (sash at the safe height or fully open, blower on or off); world-only variation: the source gold is state-driven')
def en02(R):
    sash, fan = pick(R, [('safe', True), ('open', True), ('safe', False), ('open', False)])

    def world(lab):
        world_call(lab, BSC, 'sash.move', {'direction': 'up'})
        lab.backend.advance(10)
        if sash == 'open':
            world_call(lab, BSC, 'sash.move', {'direction': 'up'})
            lab.backend.advance(10)
        if fan:
            world_call(lab, BSC, 'fan.set', {'state': 'on'})
            lab.backend.advance(200)

    def check(c):
        e = c.ev(BSC)
        c.add('UV lamp on', e['uv.on'])
        c.equal('sash closed', e['sash.status'], 'closed')
        c.equal('blower off', e['fan.state'], 'off')
    gold = ('for i in 1 2 3 4; do\n  chemlab run esco_ac24s8 uv on --json > u.json && break\n  code=$(jq -r .error.code u.json); echo "uv: $code"\n'
            '  case "$code" in\n    SASH_NOT_CLOSED) chemlab run esco_ac24s8 sash close ;;\n    FAN_RUNNING) chemlab run esco_ac24s8 fan off ;;\n'
            '    *) break ;;\n  esac\ndone\nchemlab run esco_ac24s8 status')
    return {'params': {'sash': sash, 'fan_on': fan}, 'world': world, 'check': check, 'gold': gold, 'world_only': True,
            'kind': 'recovery: UV interlocks (%s)' % ', '.join(x for x, on in (('sash open', True), ('blower running', fan)) if on),
            'instruction': 'Work in the Esco biosafety cabinet (esco_ac24s8) is finished. Decontaminate it with its UV lamp (it must be off-duty: '
                           'sash closed, blower off).'}


# ====================================================================== fume hood
@gen('en03_hood_load', 'working height to return to (the stop or lower), settling time before the reading, report unit (m/s / fpm) and file')
def en03(R):
    h = pick(R, ['safe', 300, 350, 400])
    wait_s = pick(R, [10, 20, 30, 60])
    unit = pick(R, ['m/s', 'm/s', 'fpm'])
    if (h, wait_s, unit) == ('safe', 10, 'm/s'):
        wait_s = 20
    fname = report_name(R, 'face')
    hm = 0.457 if h == 'safe' else h / 1000.0
    k = 1.0 if unit == 'm/s' else 196.850393700787        # 1 m/s = 196.85 ft/min

    def check(c):
        e = c.ev(HOOD)
        c.near('%s reports the face velocity (%s)' % (fname, unit), c.number_file(fname), e['monitor.reading_m_s'] * k, 0.02 * k)
        c.near('sash back at %d mm' % round(hm * 1000), e['sash.height_m'], hm, 1e-6)
        c.add('sash not held', not e['sash.held'])
        raised = [x for x in c.lab.core.log.entries if x['argv'][1:4] == ['run', HOOD, 'sash'] and x['exit'] == 0 and '--hold' in x['argv']]
        c.add('it was raised above the stop (held) on the way', bool(raised), len(raised))
        sets = s_calls(c, HOOD, 'sash.set')
        c.add('raised fully (to the top, held above the stop)', any((x[3].get('height_m') or 0) >= 0.67 - 1e-6 and x[3].get('hold') for x in sets),
              [x[3] for x in sets])
        t_low = sets[-1][1] if sets else None
        reads = [x for x in c.looked(HOOD) if t_low is not None and x.get('sim_time_s', 0) >= t_low + wait_s - 1e-6 and x['seq'] > sets[-1][5]]
        c.add('the monitor was read at least %d s after lowering' % wait_s, bool(reads), (t_low, [x.get('sim_time_s') for x in c.looked(HOOD)][-3:]))
    jqf = ".readings[\"monitor.reading_m_s\"]" + ('' if unit == 'm/s' else ' * 196.850393700787')
    gold = ('chemlab run esco_efa5uduvw sash open --json > s.json; rc=$?\n'
            'if [ $rc -eq 2 ] && jq -e \'.error.code == "NEEDS_HOLD"\' s.json >/dev/null; then\n  chemlab run esco_efa5uduvw sash open --hold\nfi\n'
            'chemlab run esco_efa5uduvw sash %s\nchemlab wait %d\n'
            "chemlab run esco_efa5uduvw read --json | jq -r '%s' > %s\ncat %s") % ('safe' if h == 'safe' else '%dmm' % h, wait_s, jqf, fname, fname)
    where = 'the working height (the sash stop)' if h == 'safe' else '%d mm' % h
    return {'params': {'height': h, 'wait_s': wait_s, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Raise the Esco fume hood sash (esco_efa5uduvw) fully to bring a large apparatus in, then lower it back to %s. After '
                           '%d s, write the airflow monitor reading (%s) into %s.' % (
                               where, wait_s, 'm/s' if unit == 'm/s' else 'in feet per minute, fpm', fname)}


@gen('en04_hood_night', 'starting sash height and light, whether the exhaust fan is switched off too')
def en04(R):
    h = pick(R, [200, 300, 457])
    fan_off = R.random() < 0.6

    def world(lab):
        world_call(lab, HOOD, 'sash.set', {'height_m': h / 1000.0})
        lab.backend.advance(10)

    def check(c):
        e = c.ev(HOOD)
        c.add('night setback on', e['night_setback.closed'])
        c.near('sash closed', e['sash.height_m'], 0.0, 1e-9)
        c.add('light off', not e['light.on'])
        if fan_off:
            c.add('exhaust fan off', not e['fan.on'], e['fan.on'])
    gold = 'chemlab run esco_efa5uduvw sash close && chemlab run esco_efa5uduvw mode night && chemlab run esco_efa5uduvw light off' + (
        ' && chemlab run esco_efa5uduvw fan off' if fan_off else '')
    return {'params': {'start_height_mm': h, 'fan_off': fan_off}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'End of the day at the Esco fume hood (esco_efa5uduvw): close the sash, put its airflow monitor into night setback%s '
                           'switch the light off.' % (', switch the exhaust fan off and' if fan_off else ' and')}


# ====================================================================== glovebox
@gen('en05_glovebox_transfer', 'number of evacuate / refill cycles asked (3-5)')
def en05(R):
    n = pick(R, [3, 4, 5])
    item = pick(R, ['a sample vial', 'a bottle of dry solvent', 'a box of pipette tips', 'a balance weight set', 'a schlenk flask'])

    def check(c):
        e = c.ev(GB)
        c.add('inner door open', e['antechamber.inner_door_open'])
        c.add('outer door closed', not e['antechamber.outer_door_open'])
        c.equal('antechamber cycles completed', e['antechamber.phase'], 'completed')
        c.add('at least %d evacuate / refill cycles' % n, (e.get('antechamber.completed_cycles') or 0) >= n, e.get('antechamber.completed_cycles'))
        od, cyc = s_calls(c, GB, 'antechamber.outer_door.set'), s_calls(c, GB, 'antechamber.cycle.start')
        opened = [x[0] for x in od if x[3].get('open')]
        c.add('the outer door was opened (vial in) and closed before the purge cycles', bool(opened) and bool(cyc)
              and any(x[0] > opened[0] and not x[3].get('open') and x[0] < cyc[-1][0] for x in od), [(x[0], x[3].get('open')) for x in od])
    gold = ('chemlab run inert_purelab_he_2gb open outer\nchemlab run inert_purelab_he_2gb close outer\n'
            'chemlab run inert_purelab_he_2gb open inner --json > o.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' o.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "ANTECHAMBER_NOT_PURGED"\' o.json >/dev/null; then\n'
            '  chemlab run inert_purelab_he_2gb cycle --cycles %d --wait --max 1h\n  chemlab run inert_purelab_he_2gb open inner\nfi\n'
            'chemlab run inert_purelab_he_2gb read') % n
    return {'params': {'cycles': n, 'item': item}, 'check': check, 'gold': gold, 'main': 'at least',
            'instruction': 'Bring %s into the Inert PureLab glovebox (inert_purelab_he_2gb) through the antechamber: open the outer door (the '
                           'operator puts it in), close it, and open the inner door so it can be taken into the box - without letting air into '
                           'the box (at least %d evacuate / refill cycles).' % (item, n)}


@gen('en06_glovebox_purify', 'blower speed, box pressure set point, purification on')
def en06(R):
    sp = pick(R, [s for s in range(30, 101, 5) if s != 70])
    p = pick(R, [x for x in (-5, -3, -2, 1, 2, 3, 4, 5, 6, 8, 10) if x != 5])

    def check(c):
        e = c.ev(GB)
        c.add('gas purification on', e['purification.enabled'])   # the main check (the blower may already sit at the asked speed)
        c.near('blower speed %d %%' % sp, (e.get('blower.state') or {}).get('speed_set_pct'), float(sp), 1e-6)
        c.near('box pressure set point %d mbar' % p, e['pressure.target_gauge_pa'], p * 100.0, 1e-6)
    return {'params': {'blower_pct': sp, 'pressure_mbar': p}, 'check': check,
            'instruction': 'On the Inert PureLab glovebox (inert_purelab_he_2gb): set the circulation blower to %d %%, set the box working pressure '
                           'to %d mbar (gauge) and switch the gas purification on.' % (sp, p),
            'gold': 'chemlab run inert_purelab_he_2gb fan %d%% && chemlab run inert_purelab_he_2gb setpoint %dmbar && chemlab run inert_purelab_he_2gb start' % (sp, p)}
