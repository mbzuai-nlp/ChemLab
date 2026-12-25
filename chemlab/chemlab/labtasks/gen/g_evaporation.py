"""Evaporation generators (source: compile/tasks/evaporation_tasks.py; world: evaporation_world.py).  ev02 (rotavap + vacuum pump) is a
level-4 task in l2_l3_existing and has no generator here.

Ranges (contract input_schema, narrowed to everyday values for the world's charges):
* IKA RV 10 digital V: rotation 5-280 rpm (20-250), bath <= 180 °C (30-60 for the 200 mL ethanol charge), timer <= 199 min.
* Lyovapor L-250: recipe phases (pre-freeze, primary, secondary), shelf set point (-40..-10 °C), chamber vacuum 0.1-1 mbar.
* miVac: 30-80 °C (method.configure 303.15-353.15 K).
* PILODIST 104: bath 20-250 °C (100-130 for the hexane / heptane charge), reflux ratio 0-1000 (1-10), the first-cut time.
* KDL 1: wall 20-200 °C (50-65: outside ~50-65 °C the charge's vapour-pressure data end, OUTSIDE_SUBSTANCE_DATA), condenser -20..200 °C (5-25), 0.05-1000 mbar (0.05-1), wiper <= 300 rad/s (100-400 rpm),
  feed <= 1 g/s (0.5-2 g/min: 3 g/min is refused, HOST_LIMIT).
* Autosamdri-815: purge 0-45 min (a 5 min purge fails the cycle, insufficient solvent exchange), bleed 11491-17237 Pa/s.
* Mini Spray Dryer S-300: inlet 30-220 °C (100-200), feed 0.1-30 mL/min (2-8), spraying 1-5 min.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from ...compile.tasks.evaporation_tasks import cfg, product, saved, K0, RPM, RV, LYO, SPRAY, CPD, MIVAC, PILO, KDL


@gen('ev01_rotavap_setup', 'bath temperature, rotation speed, timer')
def ev01(R):
    temp = grid(R, 30, 60, 5)
    rpm = grid(R, 20, 250, 10)
    mins = pick(R, [5, 10, 15, 20, 30, 45, 60, 90, 120])
    if (temp, rpm, mins) == (40, 120, 30):
        mins = 45
    elif (temp, rpm, mins) == (50, 160, 10):     # the source task's
        mins = 15

    def check(c):
        e = c.ev(RV)
        c.near('bath set point %d °C' % temp, e['thermal.target_temperature_k'], K0 + temp, 1e-6)
        c.add('bath heating on', e['thermal.enabled'] is True)
        c.add('flask rotating', e['rotation.running'] is True)
        c.near('speed %d rpm' % rpm, e['rotation.target_speed_rad_s'], rpm * RPM, 1e-6)
        c.near('timer %d min' % mins, e['timer.setting_s'], mins * 60.0, 1e-6)
    return {'params': {'bath_C': temp, 'rpm': rpm, 'timer_min': mins}, 'check': check,
            'instruction': 'On the IKA RV 10 digital V rotary evaporator (ika_rv10_digital_v): heat the bath to %d °C with the heating on, rotate the '
                           'flask at %d rpm, and set the timer to %d minutes.' % (temp, rpm, mins),
            'gold': 'chemlab run ika_rv10_digital_v set-temp %dC --heat && chemlab run ika_rv10_digital_v rotate %drpm && chemlab run ika_rv10_digital_v method time=%dmin' % (temp, rpm, mins)}


@gen('ev03_lyo_cycle', 'pre-freeze / primary / secondary times, shelf temperature, vacuum set point')
def ev03(R):
    f, p, s = pick(R, [5, 10, 15, 20]), pick(R, [20, 30, 45, 60]), pick(R, [5, 10, 15, 20])
    shelf = grid(R, -40, -10, 5)
    vac = pick(R, [0.2, 0.3, 0.5, 0.8, 1.0])   # 0.1 / 0.15 mbar are not reached: primary drying waits for the pressure for hours
    if (f, p, s, shelf, vac) == (10, 30, 10, -20, 0.3):
        vac = 0.2

    def check(c):
        e = c.ev(LYO)
        c.equal('cycle complete', e['cycle.phase'], 'complete')
        r = e.get('cycle.recipe') or {}
        c.add('recipe %d / %d / %d min' % (f, p, s), [r.get('pre_freeze_s'), r.get('primary_drying_s'), r.get('secondary_drying_s')]
              == [f * 60.0, p * 60.0, s * 60.0], r)
        c.near('shelf set point %d °C' % shelf, e['thermal.target_shelf_temperature_k'], K0 + shelf, 1e-6)
        c.near('vacuum set point %s mbar' % fmt(vac), e['vacuum.target_pressure_pa'], vac * 100.0, 1e-6)
        c.equal('ends on schedule', e['cycle.endpoint_mode'], 'schedule_only')
    gold = ('chemlab run buchi_lyovapor_l250_pro method freeze={f}min primary={p}min secondary={s}min shelf={sh}C pressure={v}mbar\n'
            'chemlab run buchi_lyovapor_l250_pro endpoint schedule\njob=$(chemlab run buchi_lyovapor_l250_pro start --json | jq -r .job)\n'
            'chemlab wait "$job" --max 3h\nchemlab run buchi_lyovapor_l250_pro result').format(f=f, p=p, s=s, sh=shelf, v=fmt(vac))
    return {'params': {'freeze_min': f, 'primary_min': p, 'secondary_min': s, 'shelf_C': shelf, 'vacuum_mbar': vac}, 'check': check, 'gold': gold,
            'instruction': 'Freeze-dry the loaded samples on the BUCHI Lyovapor L-250 (buchi_lyovapor_l250_pro): %d min pre-freeze, %d min primary and '
                           '%d min secondary drying, shelf at %d °C, vacuum %s mbar, ending on schedule. Run the cycle to its end.' % (
                               f, p, s, shelf, fmt(vac))}


@gen('ev04_lyo_recover_start', 'recipe times; the starting state (chamber open and no recipe, or only no recipe)')
def ev04(R):
    f = pick(R, [0.5, 1, 1.5, 2, 3])
    p = pick(R, [6, 8, 10, 12, 16, 20, 24])
    s = pick(R, [1, 2, 3, 4, 6])
    if (f, p, s) == (1, 12, 3):
        p = 16
    opened = R.random() < 0.7
    hours = lambda x: ('%dmin' % int(round(x * 60))) if x != int(x) else '%dh' % x

    def check(c):
        e = c.ev(LYO)
        c.add('cycle running', e['cycle.running'] is True, e['cycle.phase'])
        c.add('chamber closed', e['chamber.open'] is False)
        r = e.get('cycle.recipe') or {}
        c.add('recipe %s h / %s h / %s h' % (fmt(f), fmt(p), fmt(s)), [r.get('pre_freeze_s'), r.get('primary_drying_s'), r.get('secondary_drying_s')]
              == [f * 3600.0, p * 3600.0, s * 3600.0], r)
    gold = ('for i in 1 2 3 4; do\n  chemlab run buchi_lyovapor_l250_pro start --json > s.json && break\n'
            '  code=$(jq -r .error.code s.json); echo "$code: $(jq -r .error.fix s.json)"\n  case "$code" in\n'
            '    CHAMBER_OPEN) chemlab run buchi_lyovapor_l250_pro close chamber ;;\n'
            '    NO_RECIPE) chemlab run buchi_lyovapor_l250_pro method freeze={f} primary={p} secondary={s} ;;\n    *) break ;;\n  esac\ndone\n'
            'chemlab run buchi_lyovapor_l250_pro status').format(f=hours(f), p=hours(p), s=hours(s))
    return {'params': {'freeze_h': f, 'primary_h': p, 'secondary_h': s, 'chamber_open': opened},
            'config': cfg(variants={LYO: 'open'}) if opened else cfg(), 'check': check, 'gold': gold,
            'kind': 'recovery: %sno recipe' % ('chamber open, then ' if opened else ''),
            'instruction': 'Start a freeze-drying cycle on the Lyovapor (buchi_lyovapor_l250_pro) with %s h pre-freeze, %s h primary and %s h '
                           'secondary drying. Do not wait for it to finish.' % (fmt(f), fmt(p), fmt(s))}


@gen('ev05_mivac_lid_report', 'concentrator temperature, report file (the lid is open)')
def ev05(R):
    temp = pick(R, [t for t in range(30, 66, 5) if t != 45])   # 70 C and above refused REFERENCE_RANGE (since fix round E/F)
    fname = report_name(R, 'mivac')

    def check(c):
        e = c.ev(MIVAC)
        c.near('%s = remaining solvent fraction' % fname, c.number_file(fname), e['output.remaining_fraction'], 0.005)
        c.near('set point %d °C' % temp, e['thermal.target_k'], K0 + temp, 1e-6)
        c.equal('run finished', e['cycle.phase'], 'succeeded')
        c.add('lid closed', e['lid.open'] is False)
    gold = ('chemlab run genevac_mivac2 set-temp {t}C\nchemlab run genevac_mivac2 start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LID_OPEN"\' s.json >/dev/null; then\n  jq -r .error.fix s.json\n'
            '  chemlab run genevac_mivac2 close lid\n  chemlab run genevac_mivac2 start --json > s.json\nfi\n'
            'chemlab wait "$(jq -r .job s.json)" --max 4h\nchemlab run genevac_mivac2 result --json | jq -r .result.remaining_fraction > {f}\ncat {f}').format(t=temp, f=fname)
    return {'params': {'temperature_C': temp, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Concentrate the samples in the Genevac miVac (genevac_mivac2) at %d °C until the run ends, then write the remaining '
                           'solvent fraction (a number between 0 and 1) into %s.' % (temp, fname)}


@gen('ev06_pilodist_cut', 'bath temperature, reflux ratio, first-cut time, receiver of the main cut')
def ev06(R):
    temp = grid(R, 100, 130, 5)
    ratio = pick(R, [1, 2, 3, 5, 8, 10])
    cut = pick(R, [20, 30, 45, 60, 90])
    rec = pick(R, [1, 2])
    if (temp, ratio, cut, rec) == (100, 3, 30, 1):
        ratio = 5

    def check(c):
        e = c.ev(PILO)
        recs = product(c, PILO).get('records') or []
        fr = lambda i: sum(((r.get('fractions_mol') or []) + [0, 0, 0])[i] for r in recs)
        c.add('distillate in receiver %d (main cut)' % rec, fr(rec) > 0, fr(rec))
        c.near('bath set point %d °C' % temp, e['thermal.target_k'], K0 + temp, 1e-6)
        c.near('reflux ratio %d' % ratio, e['reflux.target_ratio'], float(ratio), 1e-9)
        c.equal('run finished', e['cycle.phase'], 'succeeded')
        fr_calls = [x for x in c.lab.core.log.entries if x['argv'][1:4] == ['run', PILO, 'fraction'] and x['exit'] == 0]
        c.add('collector switched to receiver %d' % rec, any(x['argv'][4:5] == [str(rec)] for x in fr_calls) and (e['fraction.index'] or 0) >= rec,
              (e['fraction.index'], [x['argv'][4:] for x in fr_calls]))
        c.add('distillate in receiver 0 (first cut)', fr(0) > 0, fr(0))
        st = s_calls(c, PILO, 'acquisition.start')
        sw = [x for x in s_calls(c, PILO, 'fraction.select') if x[3].get('index') == rec and st and x[0] > st[-1][0]]
        dt = (sw[0][1] - st[-1][1]) if sw else None
        c.add('switched to receiver %d after about %d s (%d-%d s)' % (rec, cut, cut - 5, cut + 10), dt is not None and cut - 5 <= dt <= cut + 10, dt)
    gold = ('chemlab run pilodist_pilodist104 power on\nchemlab run pilodist_pilodist104 set-temp {t}C\nchemlab run pilodist_pilodist104 reflux {r}\n'
            'job=$(chemlab run pilodist_pilodist104 start --json | jq -r .job)\nchemlab wait "$job" --max {c}s\n'
            'chemlab run pilodist_pilodist104 fraction {rec}\nchemlab wait "$job" --max 2h\nchemlab run pilodist_pilodist104 result').format(
                t=temp, r=ratio, c=cut, rec=rec)
    return {'params': {'bath_C': temp, 'reflux': ratio, 'first_cut_s': cut, 'receiver': rec}, 'check': check, 'gold': gold,
            'instruction': 'Distil the charge on the PILODIST 104 (pilodist_pilodist104) with the bath at %d °C and a reflux ratio of %d:1. Collect '
                           'the first %d s of distillate in receiver 0, then switch to receiver %d for the rest of the run, and let the run '
                           'finish.' % (temp, ratio, cut, rec)}


@gen('ev07_kdl_record', 'wall and condenser temperatures, vacuum, wiper speed, feed rate, run time, report file')
def ev07(R):
    wall = grid(R, 50, 65, 5)               # the charge vapour-pressure data cover ~50-65 °C (OUTSIDE_SUBSTANCE_DATA)
    cond = grid(R, 5, 25, 5)
    vac = pick(R, [0.05, 0.1, 0.2, 0.5, 1.0])
    rpm = grid(R, 100, 400, 25)
    feed = pick(R, [0.5, 1.0, 1.5, 2.0])          # (3 g/min: HOST_LIMIT)
    t = pick(R, [1, 2, 3, 5])
    if (wall, cond, vac, rpm, feed, t) == (65, 15, 0.1, 250, 1.5, 2):
        t = 3
    fname = report_name(R, 'kdl', '.json')

    def check(c):
        e = c.ev(KDL)
        rec = saved(c, fname) or {}
        c.equal('%s holds the finished run record' % fname, (rec.get('result') or {}).get('phase'), 'succeeded')
        c.near('wall %d °C' % wall, e['thermal.wall_target_k'], K0 + wall, 1e-6)
        c.near('condenser %d °C' % cond, e['thermal.condenser_target_k'], K0 + cond, 1e-6)
        c.near('vacuum %s mbar' % fmt(vac), e['vacuum.target_pa'], vac * 100.0, 1e-6)
        c.near('wiper %d rpm' % rpm, e['wiper.target_rad_s'], rpm * RPM, 1e-6)
        c.equal('run finished', e['cycle.phase'], 'succeeded')
        m_ = s_last(c, KDL, 'method.configure', before='acquisition.start') or {}
        c.add('feed %s g/min for %d min' % (fmt(feed), t), s_near(m_.get('feed_rate_kg_s'), feed * 1e-3 / 60, 1e-9) and s_near(m_.get('duration_s'), t * 60.0, 1e-6),
              (m_.get('feed_rate_kg_s'), m_.get('duration_s')))
    gold = ('chemlab run uic_kdl1basic power on\nchemlab run uic_kdl1basic method temp={w}C condenser={c}C pressure={v}mbar speed={r}rpm '
            'feed={f}g/min time={t}min timeout={to}min\njob=$(chemlab run uic_kdl1basic start --json | jq -r .job)\nchemlab wait "$job" --max 1h\n'
            'chemlab run uic_kdl1basic result --save-to {fn}').format(w=wall, c=cond, v=fmt(vac), r=rpm, f=fmt(feed), t=t, to=t + 3, fn=fname)
    return {'params': {'wall_C': wall, 'condenser_C': cond, 'vacuum_mbar': vac, 'wiper_rpm': rpm, 'feed_g_min': feed, 'time_min': t, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the UIC KDL 1 short-path still (uic_kdl1basic) distil with the wall at %d °C, the condenser at %d °C, %s mbar, the '
                           'wiper at %d rpm and a feed of %s g/min for %d minutes (timeout %d minutes). Run it and save the full run record to %s.' % (
                               wall, cond, fmt(vac), rpm, fmt(feed), t, t + 3, fname)}


@gen('ev08_cpd_recover', 'purge time, bleed rate (the dryer is switched off and has no method)')
def ev08(R):
    purge = pick(R, [12, 15, 20, 25, 30])         # (5 min fails: insufficient solvent exchange)
    bleed = grid(R, 11500, 17000, 500)

    def check(c):
        e = c.ev(CPD)
        c.equal('cycle finished', e['cycle.phase'], 'succeeded')
        c.near('purge %d min' % purge, e['method.purge_time_s'], purge * 60.0, 1e-6)
        c.add('passed the critical point', e.get('critical.controller_pass') is True, e.get('critical.controller_pass'))
        m = c.native(CPD, 'method.configure')
        c.near('bleed %d Pa/s' % bleed, ((m[-1][1].get('arguments') or {}).get('bleed_rate_pa_s') if m else None), float(bleed), 1e-6)
    gold = ('for i in 1 2 3 4; do\n  chemlab run tousimis_autosamdri815 start --json > s.json && break\n'
            '  code=$(jq -r .error.code s.json); echo "$code: $(jq -r .error.fix s.json)"\n  case "$code" in\n'
            '    POWER_OFF) chemlab run tousimis_autosamdri815 power on ;;\n'
            '    NO_METHOD) chemlab run tousimis_autosamdri815 method purge={p}min bleed={b} ;;\n    *) break ;;\n  esac\ndone\n'
            'chemlab wait "$(jq -r .job s.json)" --max 4h\nchemlab run tousimis_autosamdri815 result').format(p=purge, b=bleed)
    return {'params': {'purge_min': purge, 'bleed_pa_s': bleed}, 'check': check, 'gold': gold, 'time_budget_s': 5 * 3600,
            'instruction': 'Run the critical point drying of the loaded specimen on the Tousimis Autosamdri-815 (tousimis_autosamdri815) with a '
                           '%d min purge and a bleed rate of %d Pa/s, to the end of the cycle.' % (purge, bleed)}


@gen('ev09_spray_preheat', 'inlet temperature, feed rate, spraying time, report file (the dryer is not preheated)')
def ev09(R):
    inlet = grid(R, 100, 200, 10)
    feed = pick(R, [2, 3, 4, 5, 6, 8])
    mins = pick(R, [1, 2, 3, 4, 5])
    if (inlet, feed, mins) == (150, 4, 2):
        mins = 3
    fname = report_name(R, 'spray', '.json')

    def check(c):
        e = c.ev(SPRAY)
        sp = e.get('tiles.setpoints') or {}
        c.add('sprayed for at least %d min' % mins, (e.get('cycle.elapsed_s') or 0) >= mins * 60 - 10, e.get('cycle.elapsed_s'))
        c.near('inlet set point %d °C' % inlet, sp.get('inlet_target_k'), K0 + inlet, 1e-6)
        c.near('feed %d mL/min' % feed, sp.get('feed_m3_s'), feed * 1e-6 / 60, 1e-12)
        c.add('stopped', e['cycle.phase'] in ('cancelled', 'succeeded'), e['cycle.phase'])
        c.add('stopped after about %d min (not later than %d s)' % (mins, mins * 60 + 30), (e.get('cycle.elapsed_s') or 1e9) <= mins * 60 + 30, e.get('cycle.elapsed_s'))
        rec = saved(c, fname) or {}
        c.add('%s holds the run record' % fname, isinstance(rec.get('result'), dict) and 'inlet_k' in rec['result'], str(rec)[:120])
    gold = ('chemlab run buchi_minispray method inlet={i}C feed={f}mL/min\nchemlab run buchi_minispray start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ]; then\n  jq -r \'.error.code + ": " + .error.fix\' s.json\n  chemlab run buchi_minispray preheat on --wait\n'
            '  chemlab run buchi_minispray start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max {m}min\n'
            'chemlab run buchi_minispray stop\nchemlab run buchi_minispray result --save-to {fn}').format(i=inlet, f=feed, m=mins, fn=fname)
    return {'params': {'inlet_C': inlet, 'feed_mL_min': feed, 'spray_min': mins, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Spray-dry the feed on the BUCHI Mini Spray Dryer S-300 (buchi_minispray) at an inlet temperature of %d °C and a feed '
                           'of %d mL/min. Let it spray for %d minute%s of lab time, then stop it and save the run record to %s.' % (
                               inlet, feed, mins, '' if mins == 1 else 's', fname)}
