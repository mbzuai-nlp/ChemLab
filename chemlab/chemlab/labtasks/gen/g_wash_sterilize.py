"""Wash / sterilize generators (source: compile/tasks/wash_sterilize_tasks.py; world: wash_sterilize_world.py).

* Miele PLW 6111: the standard programmes of the contract (programme.select enum; the PLW 6111 manual lists them) with drying on
  or off (from the computer only drying can be changed for the standard programmes).
* Tuttnauer 3870ELV-D: custom program 1 or 2, 115-125 °C for 15-45 min (contract 105-138 °C, 1-999 min; liquids are typically
  run at 121 °C), slow liquid exhaust, end temperature 70-90 °C; bottles of 0.5 / 1 / 2 L with 300 / 700 / 1500 g water;
  the running cycle of the world: the instrument programs for solids, 0.5-3 kg of stainless steel, started 1-10 min earlier.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, near as s_near
from ...compile.tasks.wash_sterilize_tasks import (K0, WASH, AUTO, world_call, agent_call, w_washer_loaded, _calls, world_config)

PROGRAMMES = ['quick_wash', 'universal', 'standard', 'intensive', 'inorganic', 'organic', 'plastic', 'pipettes']


@gen('ws01_wash_glassware', 'programme (8 standard programmes), drying on / off (the door is open)')
def ws01(R):
    prog = pick(R, PROGRAMMES)
    dry = pick(R, [True, False])
    if (prog, dry) == ('universal', True):
        dry = False

    def check(c):
        e = c.ev(WASH)
        c.add('a programme ran to its end (cycle counter)', (e.get('programme.cycle_counter') or 0) >= 1, e.get('programme.cycle_counter'))
        c.equal('%s programme' % prog, e['programme.selected'], prog)
        c.equal('drying %s' % ('on' if dry else 'off'), bool(e['programme.drying']), dry)
        c.add('no programme running now', not e['program.running'])
        c.add('not cancelled', e['programme.status'] not in ('cancelled', 'malfunction'), e['programme.status'])
        c.add('door open for unloading', not e['door.closed'])
    gold = ('chemlab run miele_plw6111 program {p}\nchemlab run miele_plw6111 configure drying={d}\nchemlab run miele_plw6111 start --wait --max 4h --json > s.json; rc=$?\n'
            'jq -r \'.error.code // "started"\' s.json\nif [ $rc -eq 3 ] && jq -e \'.error.code == "DOOR_OPEN"\' s.json >/dev/null; then\n'
            '  chemlab run miele_plw6111 close door\n  chemlab run miele_plw6111 start --wait --max 4h\nfi\nchemlab run miele_plw6111 open door\n'
            'chemlab run miele_plw6111 status').format(p=prog, d='on' if dry else 'off')
    return {'params': {'programme': prog, 'drying': dry}, 'config': world_config, 'world': w_washer_loaded, 'check': check, 'gold': gold,
            'instruction': 'The glassware is in the baskets of the Miele PLW 6111 washer (miele_plw6111). Wash it with the %s programme %s drying, wait until '
                           'the programme has ended, then open the door for unloading.' % (prog.replace('_', '-'), 'with' if dry else 'without')}


@gen('ws02_washer_restart', 'the programme that is running, how long it has run, the programme to run instead (the door is locked during a programme)')
def ws02(R):
    prog = pick(R, ['quick_wash', 'universal', 'standard', 'plastic', 'pipettes'])
    ran = pick(R, [120, 300, 600, 900])
    new = pick(R, [p for p in ['quick_wash', 'universal', 'standard', 'plastic', 'pipettes', 'intensive'] if p != prog])

    def world(lab):
        agent_call(lab, WASH, 'programme.select', {'programme_id': prog})
        agent_call(lab, WASH, 'programme.start', {})
        lab.backend.advance(ran)

    def check(c):
        e = c.ev(WASH)
        c.add('the first run was cancelled and a new one started (cycle counter 2)', (e.get('programme.cycle_counter') or 0) >= 2, e.get('programme.cycle_counter'))
        c.equal('programme running again', e['programme.status'], 'running')
        c.equal('%s programme' % new, e['programme.selected'], new)
        c.add('door closed', e['door.closed'])
        c.add('the door was opened in between', bool(_calls(c, WASH, 'door.open')))
    gold = ('chemlab run miele_plw6111 open door --json > o.json; rc=$?\njq -r \'.error.code + ": " + .error.fix\' o.json\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "DOOR_LOCKED"\' o.json >/dev/null; then\n  chemlab run miele_plw6111 stop\n  chemlab run miele_plw6111 open door\nfi\n'
            'chemlab run miele_plw6111 close door\nchemlab run miele_plw6111 program {p}\nchemlab run miele_plw6111 start\nchemlab run miele_plw6111 status').format(p=new)
    return {'params': {'running': prog, 'ran_s': ran, 'restart_with': new}, 'config': world_config, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'You started a %s programme on the Miele washer (miele_plw6111) %d min ago and a beaker was forgotten. Get the door open so the '
                           'operator can put it in, close it again and run the %s programme from the start instead.' % (
                               prog.replace('_', '-'), ran // 60, new.replace('_', '-'))}


BOTTLES = [(0.5, 300), (1, 700), (2, 1500)]


@gen('ws03_autoclave_media', 'custom program (1 / 2), temperature, time, end temperature, bottle size (program not editable)')
def ws03(R):
    prog = pick(R, ['custom_1', 'custom_2'])
    t = pick(R, [115, 118, 121, 121, 125])
    mins = pick(R, [15, 20, 30, 45])
    end = pick(R, [70, 80, 90])
    vol, g = pick(R, BOTTLES)
    if (prog, t, mins, end, vol) == ('custom_1', 121, 20, 80, 1):
        mins = 30
    elif (prog, t, mins, end, vol) == ('custom_2', 125, 20, 70, 0.5):     # the source task's
        mins = 30
    lid = 'media_%d' % R.randint(2, 9)

    def check(c):
        e = c.ev(AUTO)
        cur = e.get('program.current') or {}
        st = e.get('cycle.status') or {}
        c.equal('the cycle ended normally', st.get('result'), 'CYCLE ENDED')
        c.equal('%s program' % prog, cur.get('program'), prog)
        c.near('%d C' % t, cur.get('temperature_k'), K0 + t, 1e-6)
        c.near('%d min' % mins, cur.get('time_s'), mins * 60.0, 1e-6)
        c.equal('slow liquid exhaust', cur.get('exhaust'), 'slow_liquids')
        c.near('end temperature %d C' % end, cur.get('end_temperature_k'), K0 + end, 1e-6)
        c.add('the bottle %s is in the chamber' % lid, any((x.get('load_id') if isinstance(x, dict) else x) == lid for x in (e.get('loads.present') or [])))
        c.add('lid open', (e.get('lid.angle_rad') or 0) > 0)
        jobs = [j for j in getattr(c.lab.core, 'class_jobs', {}).values() if j.instrument == AUTO]
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in jobs), [(j.handle, j.state) for j in jobs])
        ld_ = [x[3] for x in s_calls(c, AUTO, 'load.add') if x[3].get('load_id') == lid]
        a_ = ld_[-1] if ld_ else {}
        c.add('%s: %s L borosilicate bottle, %d g water, cap loose' % (lid, fmt(vol), g), a_.get('kind') == 'liquid' and s_near(a_.get('mass_kg'), g * 1e-3, 1e-9)
              and a_.get('liquid') == 'water' and a_.get('material') == 'borosilicate_glass' and s_near(a_.get('container_volume_m3'), vol * 1e-3, 1e-9)
              and a_.get('closure') == 'loose', a_)
    conf = 'configure temp={t}C time={m}min exhaust=slow_liquids end_temp={e}C'.format(t=t, m=mins, e=end)
    gold = ('A=tuttnauer_3870elvd\nchemlab run $A {conf} --json > c.json; rc=$?\njq -r \'.error.code + ": " + .error.fix\' c.json\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_EDITABLE"\' c.json >/dev/null; then\n  chemlab run $A program {p}\n  chemlab run $A {conf}\nfi\n'
            'chemlab run $A open lid\nchemlab run $A load {l} --kind liquid --mass {g}g --liquid water --volume {v}L --material borosilicate_glass --closure loose\n'
            'chemlab run $A close lid\njob=$(chemlab run $A start --json | jq -r .job)\nchemlab status "$job"\nchemlab wait "$job" --max 6h\n'
            'for i in $(seq 1 18); do\n  chemlab run $A open lid --json > o.json && break\n  jq -r \'.error.code + ": " + .error.message\' o.json\n  chemlab wait 600\ndone\n'
            'chemlab run $A status').format(conf=conf, p=prog, l=lid, g=g, v=fmt(vol))
    return {'params': {'program': prog, 'temp_C': t, 'time_min': mins, 'end_C': end, 'bottle_L': vol, 'water_g': g, 'load_id': lid}, 'config': world_config,
            'check': check, 'gold': gold,
            'instruction': 'Sterilize a %s L borosilicate bottle with %d g of water (cap loose, load id %s) in the Tuttnauer 3870ELV-D autoclave '
                           '(tuttnauer_3870elvd): %d C for %d min, slow liquid exhaust, %d C end temperature, in program %s. Follow the cycle with a job, '
                           'and open the lid when it has finished.' % (fmt(vol), g, lid, t, mins, end, prog.replace('_', ' '))}


@gen('ws04_autoclave_unload', 'the running program, the tray (id, mass), how long ago it started (the lid is locked until the end)')
def ws04(R):
    prog = pick(R, ['unwrapped_instruments', 'solids_134', 'solids_121'])
    mass = pick(R, [0.5, 1.2, 2.0, 3.0])
    ago = pick(R, [60, 300, 600])
    lid = pick(R, ['tray_2', 'tray_3', 'instruments_a', 'tray_b'])

    def world(lab):
        world_call(lab, AUTO, 'lid.set', {'open': True})
        lab.backend.advance(2)
        world_call(lab, AUTO, 'load.add', {'load_id': lid, 'kind': 'solid', 'mass_kg': mass, 'material': 'stainless_316'})
        world_call(lab, AUTO, 'lid.set', {'open': False})
        lab.backend.advance(3)
        world_call(lab, AUTO, 'program.select', {'program': prog})
        world_call(lab, AUTO, 'cycle.start', {}, ok=('accepted', 'succeeded'))
        lab.backend.advance(ago)

    def check(c):
        e = c.ev(AUTO)
        st = e.get('cycle.status') or {}
        c.add('%s taken out' % lid, not any((x.get('load_id') if isinstance(x, dict) else x) == lid for x in (e.get('loads.present') or [])))
        c.equal('the cycle was not aborted (it ended normally)', st.get('result'), 'CYCLE ENDED')
        c.add('lid open', (e.get('lid.angle_rad') or 0) > 0)
    gold = ('for i in $(seq 1 12); do\n  chemlab run tuttnauer_3870elvd open lid --json > o.json && break\n  jq -r \'.error.code + ": " + .error.fix\' o.json\n'
            '  chemlab wait 900\ndone\nchemlab run tuttnauer_3870elvd unload {l}\nchemlab run tuttnauer_3870elvd status').format(l=lid)
    return {'params': {'program': prog, 'mass_kg': mass, 'started_s_ago': ago, 'load_id': lid}, 'config': world_config, 'world': world, 'check': check,
            'gold': gold,
            'instruction': 'A tray of instruments (load %s) is being sterilized in the Tuttnauer autoclave (tuttnauer_3870elvd). Take it out as soon as it is '
                           'safe to open the lid; do not abort the cycle.' % lid}


@gen('ws05_autoclave_abort', 'the wrong program and when it was started; then the program to select instead (not started)')
def ws05(R):
    wrong = pick(R, ['liquids_121', 'solids_121', 'solids_134', 'delicate_wrapped'])
    ago = pick(R, [60, 120, 300, 600])
    right = pick(R, [p for p in ['liquids_121', 'solids_121', 'solids_134', 'unwrapped_instruments', 'delicate_unwrapped'] if p != wrong])

    def world(lab):
        agent_call(lab, AUTO, 'program.select', {'program': wrong})
        agent_call(lab, AUTO, 'cycle.start', {}, ok=('accepted', 'succeeded'))
        lab.backend.advance(ago)

    def check(c):
        e = c.ev(AUTO)
        st = e.get('cycle.status') or {}
        c.add('the cycle was stopped', st.get('stage') in ('exhaust', 'failed', 'idle', 'ready') and st.get('result') != 'CYCLE ENDED' and bool(_calls(c, AUTO, 'cycle.stop')), st)
        c.equal('%s selected for the next cycle' % right, (e.get('program.current') or {}).get('program'), right)
        c.add('no new cycle started', not [x for x in _calls(c, AUTO, 'cycle.start')], len(_calls(c, AUTO, 'cycle.start')))
    gold = ('A=tuttnauer_3870elvd\nchemlab run $A status; chemlab run $A stop; chemlab run $A status\n'
            'for i in $(seq 1 12); do\n  chemlab run $A program {r} --json > p.json && break\n  jq -r \'.error.code + ": " + .error.fix\' p.json\n  chemlab wait 300\ndone\n'
            'chemlab run $A status').format(r=right)
    return {'params': {'wrong': wrong, 'started_s_ago': ago, 'right': right}, 'config': world_config, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'You started the wrong program (%s) on the Tuttnauer autoclave (tuttnauer_3870elvd) %s ago. Stop the cycle, then select the %s program '
                           'for the next cycle (do not start it).' % (wrong.replace('_', ' '), '%d min' % (ago // 60) if ago >= 120 else 'a minute',
                                                                       right.replace('_', ' '))}
