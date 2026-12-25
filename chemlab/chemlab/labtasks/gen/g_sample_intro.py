"""Sample-introduction generators (source: compile/tasks/sample_intro_tasks.py; world: sample_intro_world.py).

* Agilent 8697: the world's vials v1-v4; oven 50-120 °C with loop and transfer line 10 / 20 K above (the usual order oven < loop <
  line, to avoid condensation; Agilent 8697 operation manual guidance), equilibration 5-30 min, 1-3 vials in a sequence.
* Atomx XYZ: the world's two vials (tray positions 1: benzene, 3: toluene); purge 30-60 °C for 5-15 min, desorb 180-260 °C.
* EGA/PY-3030D: single shot at 400-800 °C for 0.1-1 min.
* UNITY-xr: tube desorption up to the sorbent limit 350 °C (the runtime's TOO_HOT above); asked 360-420 °C.
* Analyte Excite+: stage x / y 10-60 mm, z 5-15 mm; the 80 µm square aperture (the 50 µm circle, the only other
  aperture the runtime knows, is below the sample model's grid: SPOT_TOO_SMALL), 5-50 shots.
"""
import math

from . import gen, pick, grid, fmt, report_name, world_call
from ...compile.tasks.checks_common import last_args, native_calls, text_has, used_job
from ...compile.tasks.sample_intro_tasks import HS, ATOMX, EGA, UNITY, LASER, K0, w_atomx_stopped_run


@gen('si01_headspace_sequence', 'vials (1-3 of v1-v4) and tray positions, oven / loop / transfer-line temperatures, equilibration time')
def si01(R):
    n = pick(R, [1, 2, 2, 3])
    vials = sorted(R.sample(['v1', 'v2', 'v3', 'v4'], n))
    pos = sorted(R.sample(range(1, 13), n))
    oven = grid(R, 50, 120, 10)
    loop, line = oven + 10, oven + 20
    eq = pick(R, [5, 8, 12, 15, 20, 30])
    if (vials, pos, oven, eq) == (['v1', 'v2'], [1, 2], 70, 10):
        eq = 15
    elif (vials, pos, oven, eq) == (['v1', 'v3'], [4, 9], 110, 20):     # the source task's
        eq = 15

    def check(c):
        e = c.ev(HS)
        c.equal('vials %s injected in order' % ', '.join(vials), [x.get('sample_id') for x in e.get('injection.log') or []], vials)
        c.equal('%d injection%s' % (n, '' if n == 1 else 's'), e.get('measurement.count'), n)
        c.near('oven set point %d °C' % oven, e.get('thermal.oven.setpoint_k'), K0 + oven, 1e-6)
        c.near('loop set point %d °C' % loop, e.get('thermal.loop_valve.setpoint_k'), K0 + loop, 1e-6)
        c.near('transfer line set point %d °C' % line, e.get('thermal.transfer_line.setpoint_k'), K0 + line, 1e-6)
        c.near('equilibration %d min' % eq, e.get('method.equilibration_time_s'), eq * 60.0, 1e-6)
        c.add('sequence finished', e.get('hs.sequence') is None, e.get('hs.sequence'))
        used_job(c, HS)
        occ = e.get('tray.occupancy') or []
        c.equal('%s in tray positions %s' % (', '.join(vials), ', '.join(map(str, pos))), [occ[p - 1] if len(occ) >= p else None for p in pos], vials)
    loads = '\n'.join('chemlab run agilent_hs8697 load %s --vial %d' % (v, p) for v, p in zip(vials, pos))
    gold = (loads + '\nchemlab run agilent_hs8697 set-temp {o}C --zone oven\nchemlab run agilent_hs8697 set-temp {l}C --zone loop\n'
            'chemlab run agilent_hs8697 set-temp {t}C --zone transfer\nchemlab run agilent_hs8697 method equilibration={e}min\n'
            'job=$(chemlab run agilent_hs8697 start --vials {p} --json | jq -r .job)\nchemlab wait "$job" --max 6h\nchemlab run agilent_hs8697 result').format(
                o=oven, l=loop, t=line, e=eq, p=','.join(map(str, pos)))
    where = ', '.join('%s into tray position %d' % (v, p) for v, p in zip(vials, pos))
    return {'params': {'vials': vials, 'positions': pos, 'oven_C': oven, 'equilibration_min': eq}, 'check': check, 'gold': gold, 'time_budget_s': 8 * 3600,
            'instruction': "On the Agilent 8697 headspace sampler (agilent_hs8697), load the lab's vial%s %s, set the oven to %d °C, the loop to %d °C and "
                           'the transfer line to %d °C, use a %d min equilibration time, and run a headspace sequence of %s. Wait until %s injected.' % (
                               '' if n == 1 else 's', where, oven, loop, line, eq, 'the vial' if n == 1 else 'these vials', 'it is' if n == 1 else 'all are')}


@gen('si02_recover_hs_lid', 'vial and tray position the colleague loaded, the method zones, how far the lid is open')
def si02(R):
    vial = pick(R, ['v1', 'v2', 'v3', 'v4'])
    p = R.randint(1, 12)
    oven = grid(R, 50, 110, 10)
    angle = pick(R, [0.6, 1.0, math.pi / 2])
    if (vial, p) == ('v1', 1):
        p = 2

    def world(lab):
        world_call(lab, HS, 'lid.set_angle', {'angle_rad': math.pi / 2})          # (loading needs the lid fully open)
        world_call(lab, HS, 'sample.load', {'sample_id': vial, 'slot_id': 'tray_%02d' % p})
        for z, k in (('oven', K0 + oven), ('loop_valve', K0 + oven + 10), ('transfer_line', K0 + oven + 20)):
            world_call(lab, HS, 'thermal.set_temperature', {'zone': z, 'temperature_K': k})
        world_call(lab, HS, 'method.set_equilibration_time', {'duration_s': 300.0})
        if angle != math.pi / 2:
            world_call(lab, HS, 'lid.set_angle', {'angle_rad': angle})

    def check(c):
        e = c.ev(HS)
        c.add('vial %s injected' % vial, [x.get('sample_id') for x in e.get('injection.log') or []] == [vial], e.get('injection.log'))
        c.equal('one injection', e.get('measurement.count'), 1)
        c.add('lid closed', e.get('lid.closed') is True, e.get('lid.closed'))
    gold = ('chemlab run agilent_hs8697 start --vials {p} --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LID_OPEN"\' s.json >/dev/null; then\n  chemlab run agilent_hs8697 close lid\n'
            '  chemlab run agilent_hs8697 start --vials {p} --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 4h').format(p=p)
    return {'params': {'vial': vial, 'position': p, 'oven_C': oven, 'lid_angle_rad': angle}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Vial %s is in tray position %d of the Agilent 8697 (agilent_hs8697) and its method is set. Run it as a one-vial headspace '
                           'sequence and wait until it has been injected.' % (vial, p)}


@gen('si03_purge_and_trap', 'purge temperature and time, desorb temperature, which vial (tray position 1 / 3)')
def si03(R):
    pt = grid(R, 30, 60, 5)
    ps = pick(R, [5, 8, 11, 12, 15])
    dt = grid(R, 180, 260, 10)
    vial = pick(R, [1, 3])
    if (pt, ps, dt, vial) == (40, 10, 250, 1):
        ps = 12
    elif (pt, ps, dt, vial) == (60, 12, 230, 3):     # the source task's
        ps = 8

    def check(c):
        e = c.ev(ATOMX)
        starts = native_calls(c, ATOMX, 'acquisition.start')
        c.add('vial at tray position %d run (vial_index %d)' % (vial, vial - 1), bool(starts) and starts[-1][1].get('vial_index') == vial - 1, starts)
        m = last_args(c, ATOMX, 'method.configure') or {}
        c.near('purge %d °C' % pt, m.get('purge_k'), K0 + pt, 1e-6)
        c.near('purge %d min' % ps, m.get('purge_s'), ps * 60.0, 1e-6)
        c.near('desorb %d °C' % dt, m.get('desorb_k'), K0 + dt, 1e-6)
        c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
        used_job(c, ATOMX)
    gold = ('chemlab run teledyne_atomxxyz power on\nchemlab run teledyne_atomxxyz method purge-temp={pt}C purge-time={ps}min desorb-temp={dt}C\n'
            'job=$(chemlab run teledyne_atomxxyz start --vial {v} --json | jq -r .job)\nchemlab wait "$job" --max 2h\nchemlab run teledyne_atomxxyz result').format(
                pt=pt, ps=ps, dt=dt, v=vial)
    return {'params': {'purge_C': pt, 'purge_min': ps, 'desorb_C': dt, 'vial': vial}, 'check': check, 'gold': gold,
            'instruction': 'On the Teledyne Tekmar Atomx XYZ purge-and-trap sampler (teledyne_atomxxyz), purge at %d °C for %d min and desorb the trap at %d °C '
                           '(other settings as documented), then run the vial at tray position %d and wait for the run to end.' % (pt, ps, dt, vial)}


@gen('si04_recover_atomx_stopped_run', 'which vial to run (tray position 1 / 3), report file (the sparger was not rinsed after a stopped run)')
def si04(R):
    vial = pick(R, [1, 3, 3])
    fname = report_name(R, 'blocked')
    if vial == 3 and fname == 'blocked.txt':
        fname = 'blocked_code.txt'

    def check(c):
        e = c.ev(ATOMX)
        starts = native_calls(c, ATOMX, 'acquisition.start')
        c.add('vial at tray position %d run (vial_index %d)' % (vial, vial - 1), bool(starts) and starts[-1][1].get('vial_index') == vial - 1, starts)
        c.add('the sparger was rinsed', bool(native_calls(c, ATOMX, 'system.rinse')))
        c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
        text_has(c, '%s names the refusal (NOT_READY)' % fname, fname, 'NOT_READY')
    gold = ('chemlab run teledyne_atomxxyz start --vial {v} --json > s.json; rc=$?\njq -r \'.error.code\' s.json > {f}; cat {f}\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_READY"\' s.json >/dev/null; then\n  chemlab run teledyne_atomxxyz rinse\n'
            '  chemlab run teledyne_atomxxyz start --vial {v} --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 2h').format(v=vial, f=fname)
    return {'params': {'vial': vial, 'file': fname}, 'world': w_atomx_stopped_run, 'check': check, 'gold': gold,
            'instruction': 'Run the vial at tray position %d of the Atomx XYZ (teledyne_atomxxyz) with the current method and wait for the run. If the '
                           'instrument refuses at first, write the error code into %s and fix the cause.' % (vial, fname)}


@gen('si05_pyrolysis_single_shot', 'pyrolysis temperature and time, report file')
def si05(R):
    t = grid(R, 400, 800, 50)
    secs = pick(R, [6, 12, 18, 30, 60])
    if (t, secs) == (600, 6):
        secs = 12
    fname = report_name(R, 'gc_starts')

    def check(c):
        e = c.ev(EGA)
        c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
        m = last_args(c, EGA, 'method.configure') or {}
        c.equal('single shot', m.get('mode'), 'single')
        c.near('pyrolysis %d °C' % t, m.get('pyrolysis_k'), K0 + t, 1e-6)
        c.near('pyrolysis %d s' % secs, m.get('pyrolysis_s'), float(secs), 1e-6)
        c.equal('one GC start', e.get('gc.trigger_count'), 1)
        c.add('the cup was dropped', bool(native_calls(c, EGA, 'cup.drop')))
        c.near('%s reports 1' % fname, c.number_file(fname), 1, 0)
    gold = ('chemlab run frontier_egapy power on\nchemlab run frontier_egapy method mode=single pyrolysis-temp={t}C pyrolysis-time={m}min\n'
            'job=$(chemlab run frontier_egapy start --json | jq -r .job)\nchemlab run frontier_egapy inject --wait --max 30min\nchemlab wait "$job" --max 1h\n'
            "chemlab run frontier_egapy status --json | jq -r '.state[\"GC starts\"]' > {f}; cat {f}").format(t=t, m=fmt(secs / 60.0, 3), f=fname)
    return {'params': {'pyrolysis_C': t, 'pyrolysis_s': secs, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Run a single-shot pyrolysis of the loaded sample cup on the Frontier EGA/PY-3030D (frontier_egapy) at %d °C for %d s, then write '
                           'the number of GC starts it gave into %s.' % (t, secs, fname)}


@gen('si06_recover_unity_lid', 'tube desorption temperature and hold set before the run, how far the lid is open')
def si06(R):
    tk = grid(R, 250, 340, 10)
    hold = pick(R, [3, 5, 8, 10])
    lift = pick(R, [0.06, 0.12, 0.18])

    def world(lab):
        ex = dict(lab.backend.instruments[UNITY].contract['capabilities']['method.configure']['example_arguments'], recollect=False)
        world_call(lab, UNITY, 'power.set', {'enabled': True})
        world_call(lab, UNITY, 'method.configure', ex)
        world_call(lab, UNITY, 'lid.set', {'lift_m': lift})

    def check(c):
        e = c.ev(UNITY)
        c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
        c.add('lid closed', (e.get('lid.lift_m') or 0) == 0, e.get('lid.lift_m'))
        c.equal('one GC start', e.get('gc.trigger_count'), 1)
        c.equal('leak test passed', e.get('leak.result'), 'passed')
        m = last_args(c, UNITY, 'method.configure') or {}
        c.add('tube desorbed at %d °C for %d min' % (tk, hold), abs((m.get('tube_k') or 0) - (K0 + tk)) < 1e-6 and abs((m.get('tube_hold_s') or 0) - hold * 60) < 1e-6,
              (m.get('tube_k'), m.get('tube_hold_s')))
    gold = ('chemlab run markes_unityxr method mode=analyze desorb-temp={t}C desorb-time={h}min recollect=false\n'
            'chemlab run markes_unityxr start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "COVER_OPEN"\' s.json >/dev/null; then\n  chemlab run markes_unityxr close lid\n'
            '  chemlab run markes_unityxr start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 1h\nchemlab run markes_unityxr status').format(t=tk, h=hold)
    return {'params': {'tube_C': tk, 'hold_min': hold, 'lid_lift_m': lift}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'The UNITY-xr thermal desorber (markes_unityxr) has its tube and method ready. Desorb the tube into the GC at %d °C for %d min (no '
                           're-collection) and wait for the run to end.' % (tk, hold)}


@gen('si07_laser_spot', 'stage position, shots, report file')
def si07(R):
    x, y, z = grid(R, 10, 60, 5), grid(R, 10, 60, 5), grid(R, 5, 15, 1)
    shape, spot = 'square', 80      # the runtime knows the 80 µm square and 50 µm circle apertures; 50 µm is below the sample grid (SPOT_TOO_SMALL)
    shots = pick(R, [5, 10, 20, 30, 50])
    if (x, y, z, shape, spot, shots) == (30, 30, 10, 'square', 80, 20):
        shots = 30
    fname = report_name(R, 'pulses')

    def check(c):
        e = c.ev(LASER)
        c.equal('%d pulses fired' % shots, e.get('laser.pulse_count'), shots)
        m = last_args(c, LASER, 'method.configure') or {}
        c.equal('spot mode', m.get('mode'), 'spot')
        c.equal('%d shots' % shots, m.get('shots'), shots)
        c.equal('%s spot' % shape, m.get('shape'), shape)
        c.near('%d µm spot' % spot, m.get('spot_size_m'), spot * 1e-6, 1e-12)
        c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
        c.near('%s reports %d' % (fname, shots), c.number_file(fname), shots, 0)
        pts_ = m.get('path_m') or []
        c.add('ablated at x %d mm, y %d mm, z %d mm' % (x, y, z), len(pts_) == 1 and all(abs(a_ - b_) < 1e-6 for a_, b_ in zip(pts_[0], (x * 1e-3, y * 1e-3, z * 1e-3))), pts_)
    gold = ('chemlab run teledyne_analyteexcite power on\nchemlab run teledyne_analyteexcite position {x}mm {y}mm {z}mm\n'
            "chemlab run teledyne_analyteexcite method mode=spot shape={sh} spot={s}um shots={n} 'path_m=[[{xm},{ym},{zm}]]'\n"
            'job=$(chemlab run teledyne_analyteexcite start --json | jq -r .job)\nchemlab wait "$job" --max 30min\n'
            "chemlab run teledyne_analyteexcite status --json | jq -r '.state.pulses' > {f}; cat {f}").format(
                x=x, y=y, z=z, sh=shape, s=spot, n=shots, xm=fmt(x / 1000.0, 4), ym=fmt(y / 1000.0, 4), zm=fmt(z / 1000.0, 4), f=fname)
    return {'params': {'xyz_mm': [x, y, z], 'shape': shape, 'spot_um': spot, 'shots': shots, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the Analyte Excite+ laser ablation system (teledyne_analyteexcite), move the stage to x %d mm, y %d mm, z %d mm, set a spot '
                           'method there (%s %d µm spot, %d shots), ablate, and write the number of laser pulses fired into %s.' % (x, y, z, shape, spot, shots, fname)}


@gen('si08_recover_sorbent_limit', 'the asked temperature (above the 350 °C sorbent limit), report file')
def si08(R):
    asked = pick(R, [360, 370, 375, 390, 400, 420])
    fname = report_name(R, 'limit')

    def check(c):
        e = c.ev(UNITY)
        m = last_args(c, UNITY, 'method.configure') or {}
        c.near('tube desorbed at 350 °C (the sorbent limit)', m.get('tube_k'), K0 + 350, 1e-6)
        c.equal('analyze mode without re-collection', (m.get('mode'), m.get('recollect')), ('analyze', False))
        c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
        text_has(c, '%s names the refusal (TOO_HOT)' % fname, fname, 'TOO_HOT')
    gold = ('chemlab run markes_unityxr power on\nchemlab run markes_unityxr method mode=analyze desorb-temp={a}C recollect=false --json > m.json; rc=$?\n'
            'if [ $rc -eq 3 ]; then\n  jq -r \'.error.code + ": " + .error.message\' m.json > {f}\n'
            '  chemlab run markes_unityxr method mode=analyze desorb-temp=350C recollect=false\nfi\ncat {f}\n'
            'job=$(chemlab run markes_unityxr start --json | jq -r .job)\nchemlab wait "$job" --max 1h').format(a=asked, f=fname)
    return {'params': {'asked_C': asked, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Desorb the tube in the UNITY-xr (markes_unityxr) at %d °C in analyze mode without re-collection. If the instrument does not allow '
                           'that temperature, write its error code and message into %s and use the highest temperature it allows instead; then run and '
                           'wait for the end.' % (asked, fname)}
