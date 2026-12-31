"""Solid-preparation generators (source: compile/tasks/solid_prep_tasks.py; world: solid_prep_world.py).

* RETSCH PM 100: 100-650 rpm (RETSCH data: 100-650 min^-1), 0.5-5 min; delayed starts of 1-5 min.
* RETSCH AS 200: amplitude 0.5-3 mm (0.2-3 mm), 1-5 min, continuous; pauses of 10-60 s after 15-60 s.
* RETSCH PT 100: the timer settings 1, 3, 5 min (the runtime offers 1, 3, 5, 10, 20 ... min), feeder intensity 20-90 (0-99).
* Specac Atlas 15T: 65-95 kN (loads the hand pump's strokes reach within the 5 % tolerance; 35-60, 75 and 100 kN overshoot or
  miss), held 5-60 s, the leadscrew at 73 mm over the world's die.
* Claisse LeNeo: programmes of 2 segments, 5-15 min to 1000-1100 °C, then 5-15 min at it.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last
from ...compile.tasks.solid_prep_tasks import ev_call, world, max_speed, PM, AS, PT, SP, LN, RPM, PM_FINISHED, GOLD_PRESS


@gen('sp01_mill', 'speed, grinding time, report unit (s / min) and file')
def sp01(R):
    rpm = grid(R, 150, 650, 50)
    secs = pick(R, [30, 45, 90, 120, 180, 300])
    unit = pick(R, ['s', 's', 'min'])
    fname = report_name(R, 'time')

    def check(c):
        e = c.ev(PM)
        k = 1.0 if unit == 's' else 1 / 60.0
        c.near('%s = grinding time in %s' % (fname, unit), c.number_file(fname), e['cycle.active_s'] * k if e.get('cycle.active_s') else -1, 0.5 * k)
        c.equal('grinding cycle finished', e.get('cycle.phase'), 'succeeded')
        c.near('ground for %d s' % secs, e.get('cycle.active_s'), float(secs), 0.5)
        c.near('at %d rpm' % rpm, max_speed(c), rpm * RPM, 0.05)
    jqf = '.summary["grinding time"]' + ('' if unit == 's' else ' / 60')
    gold = ('chemlab run retsch_pm100 method speed={r}rpm time={t}s\njob=$(chemlab run retsch_pm100 start --json | jq -r .job)\nchemlab wait "$job" --max 20min\n'
            "chemlab run retsch_pm100 result --json | jq -r '{j}' > {f}\ncat {f}").format(r=rpm, t=secs, j=jqf, f=fname)
    return {'params': {'rpm': rpm, 'time_s': secs, 'unit': unit, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Grind the sample in the RETSCH PM 100 planetary mill (retsch_pm100) at %d rpm for %d s (keep the interval and reversal settings '
                           'it has). Write the grinding time in %s it reports into %s.' % (rpm, secs, 'seconds' if unit == 's' else 'minutes', fname)}


@gen('sp02_mill_recover_finished', 'speed and time of the new cycle (the last cycle is not re-armed, the lid is open)')
def sp02(R):
    rpm = grid(R, 150, 600, 50)
    secs = pick(R, [15, 20, 45, 60, 90, 120])

    def check(c):
        e = c.ev(PM)
        c.add('a new cycle was started by the agent (request log)', bool(c.native(PM, 'acquisition.start')), len(c.native(PM, 'acquisition.start')))
        c.near('ground %d s in the new cycle' % secs, e.get('cycle.active_s'), float(secs), 0.5)
        c.equal('second grinding cycle finished', e.get('cycle.phase'), 'succeeded')
        c.near('set speed %d rpm' % rpm, e.get('milling.target_rad_s'), rpm * RPM, 1e-6)
    gold = ('I=retsch_pm100\nchemlab run $I method speed={r}rpm time={t}s --json > m.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "CYCLE_FINISHED"\' m.json >/dev/null; then\n  jq -r \'.error.fix\' m.json\n  chemlab run $I rearm\n'
            '  chemlab run $I method speed={r}rpm time={t}s\nfi\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LID_OPEN"\' s.json >/dev/null; then\n  chemlab run $I close lid\n  chemlab wait 5\n'
            '  chemlab run $I start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 10min\nchemlab run $I status').format(r=rpm, t=secs)
    return {'params': {'rpm': rpm, 'time_s': secs}, 'config': world(PM_FINISHED), 'check': check, 'gold': gold,
            'instruction': 'A colleague has just ground a sample on the PM 100 (retsch_pm100). Grind it once more at %d rpm for %d s.' % (rpm, secs)}


@gen('sp03_sieve', 'amplitude, sieving time, report unit (s / min) and file')
def sp03(R):
    amp = pick(R, [0.5, 0.8, 1.0, 1.2, 2.0, 2.5, 3.0])
    mins = pick(R, [1, 3, 4, 5])
    unit = pick(R, ['s', 's', 'min'])
    fname = report_name(R, 'driven')

    def check(c):
        e = c.ev(AS)
        res = ev_call(c, AS, 'sieving.measure') or {}
        k = 1.0 if unit == 's' else 1 / 60.0
        c.near('%s = driven time in %s' % (fname, unit), c.number_file(fname), res['driven_s'] * k if res.get('driven_s') else -1, 0.5 * k)
        c.equal('sieving finished', e.get('cycle.phase'), 'succeeded')
        c.near('sieved %d min' % mins, res.get('driven_s'), mins * 60.0, 0.5)
        c.near('amplitude %s mm' % fmt(amp), e.get('sieving.target_total_lift_m'), amp * 1e-3, 1e-9)
        c.equal('continuous (interval off)', (s_last(c, AS, 'method.configure', before='acquisition.start') or {}).get('interval_enabled'), False)
    gold = ('chemlab run retsch_as200 method amplitude={a}mm time={m}min interval-on=off\njob=$(chemlab run retsch_as200 start --json | jq -r .job)\n'
            "chemlab wait \"$job\" --max 20min\nchemlab run retsch_as200 result --json | jq -r '.summary.driven{d}' > {f}\ncat {f}").format(
                a=fmt(amp), m=mins, d='' if unit == 's' else ' / 60', f=fname)
    return {'params': {'amplitude_mm': amp, 'minutes': mins, 'unit': unit, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Sieve the sample on the RETSCH AS 200 (retsch_as200) for %d min at %s mm amplitude, continuous (no interval). Write the drive time '
                           'in %s it reports into %s.' % (mins, fmt(amp), 'seconds' if unit == 's' else 'minutes', fname)}


@gen('sp04_sieve_pause', 'amplitude, sieving time, when the pause starts and how long it lasts')
def sp04(R):
    amp = pick(R, [0.5, 1.0, 1.5, 2.0, 3.0])
    mins = pick(R, [1, 2, 3, 4])
    after = pick(R, [15, 20, 30, 45])
    pause = pick(R, [10, 20, 30, 60])
    if (amp, mins, after, pause) == (1.5, 2, 30, 20):
        pause = 30

    def check(c):
        e = c.ev(AS)
        res = ev_call(c, AS, 'sieving.measure') or {}
        c.near('sieved %d min of drive time' % mins, res.get('driven_s'), mins * 60.0, 0.5)
        c.equal('sieving finished', e.get('cycle.phase'), 'succeeded')
        st_, pa_, re_ = s_calls(c, AS, 'acquisition.start'), s_calls(c, AS, 'acquisition.pause'), s_calls(c, AS, 'acquisition.resume')
        c.add('paused and resumed (pause on / pause off succeeded)', bool(pa_) and any(r[0] > pa_[0][0] for r in re_), (len(pa_), len(re_)))   # (strict: any route)
        t_p = (pa_[0][1] - st_[-1][1]) if st_ and pa_ else None
        t_r = next((r[1] - pa_[0][1] for r in re_ if pa_ and r[0] > pa_[0][0]), None)
        c.add('paused for about %d s' % pause, t_r is not None and pause - 2 <= t_r <= pause + 10, t_r)
        c.add('paused about %d s after the start (%d-%d s)' % (after, after - 5, after + 10), t_p is not None and after - 5 <= t_p <= after + 10, t_p)
        c.near('amplitude %s mm' % fmt(amp), e.get('sieving.target_total_lift_m'), amp * 1e-3, 1e-9)
    gold = ('chemlab run retsch_as200 method amplitude={a}mm time={m}min interval-on=off\njob=$(chemlab run retsch_as200 start --json | jq -r .job)\n'
            'chemlab wait {w}\nchemlab run retsch_as200 pause on\nchemlab wait {p}\nchemlab run retsch_as200 pause off\nchemlab wait "$job" --max 20min').format(
                a=fmt(amp), m=mins, w=after, p=pause)
    return {'params': {'amplitude_mm': amp, 'minutes': mins, 'pause_after_s': after, 'pause_s': pause}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Sieve on the AS 200 (retsch_as200) for %d min at %s mm, continuous. After %d s pause it for %d s (a colleague checks the stack), then '
                           'let it finish.' % (mins, fmt(amp), after, pause)}


@gen('sp05_divide_recover_feeder', 'dividing time, feeder intensity (the feeder is off)')
def sp05(R):
    secs = pick(R, [60, 180, 300])             # the PT 100 timer settings (60, 180, 300, 600 ... s)
    inten = grid(R, 20, 90, 10)                # (0-99)
    if (secs, inten) == (60, 60):
        inten = 70

    def check(c):
        e = c.ev(PT)
        res = ev_call(c, PT, 'dividing.measure') or {}
        prod = ev_call(c, PT, 'product.read') or {}
        got = sum(sum(row) for row in prod.get('recipient_mass_kg') or [])
        c.add('material reached the bottles', got > 0.005, got)
        c.equal('division finished', e.get('cycle.phase'), 'succeeded')
        c.equal('feeder intensity %d' % inten, res.get('intensity'), inten)
        c.near('divided for %d s' % secs, (s_last(c, PT, 'method.configure', before='acquisition.start') or {}).get('duration_s'), float(secs), 1e-6)
    gold = ('I=retsch_pt100\nchemlab run $I power on\nchemlab run $I method time={t}s intensity={i}\nchemlab wait 2\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "FEEDER_OFF"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n  chemlab run $I feeder on\n'
            '  chemlab run $I start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 20min\nchemlab run $I result').format(t=secs, i=inten)
    return {'params': {'time_s': secs, 'intensity': inten}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Divide the sample in the RETSCH PT 100 rotary divider (retsch_pt100) for %d s with feeder intensity %d.' % (secs, inten)}


@gen('sp06_press_recover_guard_valve', 'pressing load, hold time (the guard is up and the release valve open)')
def sp06(R):
    kn = pick(R, [65, 68, 70, 85, 90, 95])     # loads the hand pump's strokes reach within the 5 % tolerance (probed; 35-60, 75, 100 kN miss)
    hold = pick(R, [5, 10, 15, 20, 30, 60])
    if (kn, hold) == (68, 12):
        hold = 15

    def check(c):
        e = c.ev(SP)
        res = ev_call(c, SP, 'press.measure') or {}
        c.near('held for the method time (%d s)' % hold, res.get('hold_elapsed_s'), float(hold), 0.1)
        c.equal('press cycle complete (load held)', e.get('cycle.phase'), 'succeeded')
        c.add('load released', (e.get('load.indicated_n') or 0) < 10, e.get('load.indicated_n'))
        c.add('front guard raised again for the die', (e.get('guard_front.lift_m') or 0) > 0.17, e.get('guard_front.lift_m'))
        m = c.native(SP, 'method.configure')
        c.near('pressing load %d kN' % kn, ((m[-1][1].get('arguments') or {}).get('target_load_N') if m else None), kn * 1000.0, 1e-6)
        c.near('leadscrew at 73 mm', e.get('screw.target_m'), 0.073, 1e-6)
    if (kn, hold) == (85, 30):     # the source task's
        hold = 20
    gold = GOLD_PRESS.replace('method load=85kN hold=30s', 'method load=%dkN hold=%ds' % (kn, hold)).replace('pump --to 85kN', 'pump --to %dkN' % kn)
    return {'params': {'load_kN': kn, 'hold_s': hold}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Press a KBr pellet on the Specac Atlas 15T manual press (specac_atlasmanual): %d kN held for %d s. The leadscrew goes to 73 mm to '
                           'close the gap over the die. Afterwards release the load and raise the front guard so the die can be taken out.' % (kn, hold)}


@gen('sp07_fusion_recover_door', 'fusion programme (ramp time, temperature, hold time), report file (the door is open)')
def sp07(R):
    ramp = pick(R, [5, 8, 10, 12, 15])
    temp = grid(R, 1000, 1100, 5)
    hold = pick(R, [5, 7, 9, 12, 15])
    if (ramp, temp, hold) == (10, 1065, 9):
        hold = 12
    fname = report_name(R, 'stage')

    def check(c):
        e = c.ev(LN)
        res = ev_call(c, LN, 'fusion.measure') or {}
        t = c.work_file(fname) or ''
        c.add('%s reports the final stage' % fname, 'cold_product' in t, t[:60])
        c.equal('fusion cycle finished, bead cold', (e.get('cycle.phase'), e.get('cycle.stage')), ('succeeded', 'cold_product'))
        c.near('programme %d min + %d min' % (ramp, hold), res.get('elapsed_s'), (ramp + hold) * 60.0, 1.0)
        m_ = s_last(c, LN, 'method.configure', before='acquisition.start') or {}
        seg = [(round(x.get('duration_s') or 0, 3), round((x.get('end_temperature_K') or 0) - 273.15, 3)) for x in m_.get('segments') or []]
        c.equal('segments: %d min to %d °C, then %d min at %d °C' % (ramp, temp, hold, temp), seg, [(ramp * 60.0, float(temp)), (hold * 60.0, float(temp))])
    gold = ('I=malvern_leneo\nchemlab run $I method segments={r}min@{t}C,{h}min@{t}C\nchemlab run $I start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "DOOR_OPEN"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n  chemlab run $I close door\n'
            "  chemlab wait 5\n  chemlab run $I start --json > s.json\nfi\nchemlab wait \"$(jq -r .job s.json)\" --max 3h\nchemlab run $I result --json | jq -r '.summary.stage' > {f}\n"
            'cat {f}').format(r=ramp, t=temp, h=hold, f=fname)
    return {'params': {'ramp_min': ramp, 'temperature_C': temp, 'hold_min': hold, 'file': fname}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Make a fused bead on the Claisse LeNeo (malvern_leneo) with the programme %d min to %d °C, then %d min at %d °C, and wait until the '
                           'bead is cold. Write the final stage it reports into %s.' % (ramp, temp, hold, temp, fname)}


@gen('sp08_mill_delayed_start', 'speed, time, start delay (1-5 min)')
def sp08(R):
    rpm = grid(R, 150, 600, 50)
    secs = pick(R, [15, 30, 45, 60])
    delay = pick(R, [1, 3, 4, 5])

    def check(c):
        e = c.ev(PM)
        recs = (ev_call(c, PM, 'history.read') or {}).get('records') or []
        t0 = getattr(c.lab.backend, 't_setup', 0.0)
        first = next((r['time_s'] for r in recs if (r.get('speed_rad_s') or 0) > 0), None)
        c.add('the drive started about %d min after the command (delayed start)' % delay, first is not None and delay * 60 - 5 <= first - t0 <= delay * 60 + 10,
              (first, t0))
        c.equal('grinding cycle finished', e.get('cycle.phase'), 'succeeded')
        c.near('set speed %d rpm' % rpm, e.get('milling.target_rad_s'), rpm * RPM, 1e-6)
        c.near('for %d s' % secs, e.get('cycle.active_s'), float(secs), 0.5)
    gold = ('chemlab run retsch_pm100 method speed={r}rpm time={t}s\njob=$(chemlab run retsch_pm100 start --delay {d}min --json | jq -r .job)\n'
            'chemlab status "$job"\nchemlab wait "$job" --max 20min').format(r=rpm, t=secs, d=delay)
    return {'params': {'rpm': rpm, 'time_s': secs, 'delay_min': delay}, 'config': world(), 'check': check, 'gold': gold,
            'instruction': 'Set the PM 100 (retsch_pm100) to %d rpm for %d s and let it start by itself in %d minute%s; wait until it has finished.' % (
                rpm, secs, delay, '' if delay == 1 else 's')}
