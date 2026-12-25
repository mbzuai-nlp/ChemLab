"""Titration generators (source: compile/tasks/titration_tasks.py; world: titration_world.py).

* OMNIS: the world's acetic acid sample with 0.6-1.4 mmol in 20-30 mL (the class world has 1 mmol / 25 mL; acetic acid from the
  public pKa library the world uses), 0.1 M NaOH from a 20 mL cylinder (contract cylinders 5 / 10 / 20 / 50 mL), dynamic mode with
  0.05-0.2 mL steps, at most 15-19 mL, 200-500 rpm; content in mol/L or mmol/L, or the end point in mL.
* 899 coulometer: generator current 100 / 200 / 400 mA (contract enum), end-point hold 1-10 s, the world's 10 mg CuSO4·5H2O
  (36.07 % water by formula); water in mg or µg, or in %.
* UDK 159: titrant 0.1-0.5 M (contract 0.001-2 M), the world's digested sample (about 50 mg N); nitrogen in mg, or crude
  protein in mg with the factor 6.25 (the general Kjeldahl factor, AOAC 2001.11 / ISO 5983), protein factor set in the method.
"""
import copy

from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import last_args as s_last, near as s_near
from ...compile.tasks.titration_tasks import OMNIS, KF, UDK, w_udk_door_open, text_has, used_job, world_call
from ...compile.tasks.titration_world import config as ti_config, OMNIS_SAMPLE


def omnis_cfg(n_mmol, vol_ml):
    def cfg(c):
        c = ti_config(c)
        for e in c['instruments']:
            if e['id'] == OMNIS:
                for st in e['setup']:
                    if st.get('host') == 'host_load_template_sample':
                        a = copy.deepcopy(OMNIS_SAMPLE)
                        a['components'][0]['amount_mol'] = n_mmol * 1e-3
                        a['volume_m3'] = vol_ml * 1e-6
                        st['kwargs'] = dict(st['kwargs'], analyte=a)
        return c
    return cfg


@gen('ti01_omnis_acid_content', 'acid amount and sample volume, dose step, maximum volume, stirring, report (mol/L / mmol/L / end point mL) and file')
def ti01(R):
    n = pick(R, [0.6, 0.8, 1.0, 1.2, 1.4])
    vol = pick(R, [20, 25, 30])
    inc = pick(R, [0.05, 0.1, 0.2])
    mx = pick(R, [16, 17, 18, 19]) if n > 1.0 else pick(R, [12, 15, 18])
    rpm = grid(R, 200, 500, 50)
    rep = pick(R, ['M', 'M', 'mM', 'ep'])
    if (n, vol, inc, rpm) == (1.0, 25, 0.1, 300):
        rpm = 350
    fname = report_name(R, 'content' if rep != 'ep' else 'endpoint')
    ep_ml = n / 0.1
    conc = n / vol

    def check(c):
        e = c.ev(OMNIS)
        if rep == 'ep':
            c.near('%s reports the end point, about %s mL (±2 %%)' % (fname, fmt(ep_ml, 2)), c.number_file(fname), (e.get('titration.endpoint_volume_m3') or 0) * 1e6, 0.02 * ep_ml)
        else:
            k = 1.0 if rep == 'M' else 1000.0
            c.near('%s reports about %s %s (±2.5 %%)' % (fname, fmt(conc * k, 4), 'mol/L' if rep == 'M' else 'mmol/L'), c.number_file(fname), conc * k, 0.025 * conc * k)
        c.equal('titration completed', e.get('titration.status'), 'completed')
        c.near('end point about %s mL' % fmt(ep_ml, 2), e.get('titration.endpoint_volume_m3'), ep_ml * 1e-6, 0.02 * ep_ml * 1e-6)
        c.equal('dynamic mode', e.get('method.mode'), 'dynamic_equivalent')
        c.near('steps of %s mL' % fmt(inc), e.get('method.dose_increment_m3'), inc * 1e-6, 1e-12)
        used_job(c, OMNIS)
        c.equal('electrode_01 and beaker_01 registered', (e.get('slot.electrode.connection_id'), e.get('slot.titration_cell.connection_id')),
                ('electrode_01', 'beaker_01'))
        c.add('0.1 M titrant from a 20 mL cylinder', s_near(e.get('titrant.concentration_mol_m3'), 100.0, 1e-9) and s_near(e.get('dosing.cylinder_volume_m3'), 2e-5, 1e-12),
              (e.get('titrant.concentration_mol_m3'), e.get('dosing.cylinder_volume_m3')))
        c.add('at most %d mL, 30 mL/min' % mx, s_near(e.get('method.maximum_volume_m3'), mx * 1e-6, 1e-12) and s_near(e.get('dosing.rate_m3_s'), 30e-6 / 60, 1e-12),
              (e.get('method.maximum_volume_m3'), e.get('dosing.rate_m3_s')))
        st_ = s_last(c, OMNIS, 'titration.configure_stability', before='titration.start') or {}
        c.add('hold 0.5 s, tolerance 0 V', s_near(st_.get('hold_s'), 0.5, 1e-9) and s_near(st_.get('tolerance_v'), 0.0, 1e-12), st_)
        c.near('stirring %d rpm' % rpm, e.get('stirring.angular_speed_rad_s'), rpm * 2 * 3.141592653589793 / 60, 1e-6)
    jq = {'M': '.result.content_mol_m3 / 1000', 'mM': '.result.content_mol_m3', 'ep': '.result["titration.endpoint_volume_m3"] * 1e6'}[rep]
    gold = ('chemlab run metrohm_omnis power on\nchemlab run metrohm_omnis connect electrode=electrode_01 cell=beaker_01\n'
            'chemlab run metrohm_omnis titrant 0.1M --cylinder 20mL\n'
            'chemlab run metrohm_omnis method mode=dynamic increment={i}mL max={m}mL hold=0.5s tolerance=0V rate=30mL/min\n'
            'chemlab run metrohm_omnis stir {r}rpm\njob=$(chemlab run metrohm_omnis start --json | jq -r .job)\nchemlab wait "$job" --max 2h\n'
            "chemlab run metrohm_omnis result --sample {v}mL --json | jq -r '{j}' > {f}\ncat {f}").format(i=fmt(inc), m=mx, r=rpm, v=vol, j=jq, f=fname)
    what = {'M': 'the acid concentration in mol/L', 'mM': 'the acid concentration in mmol/L', 'ep': 'the end-point volume in mL'}[rep]
    return {'params': {'acid_mmol': n, 'sample_mL': vol, 'increment_mL': inc, 'max_mL': mx, 'rpm': rpm, 'report': rep, 'file': fname},
            'config': omnis_cfg(n, vol), 'check': check, 'gold': gold,
            'instruction': 'The OMNIS titrator (metrohm_omnis) has %d mL of an acetic acid sample in its beaker. Register electrode electrode_01 and beaker '
                           'beaker_01, use 0.1 M NaOH from a 20 mL cylinder, titrate in dynamic mode (%s mL steps, at most %d mL, hold 0.5 s, tolerance 0 V, '
                           '30 mL/min) while stirring at %d rpm, and write %s into %s.' % (vol, fmt(inc), mx, rpm, what, fname)}


@gen('ti02_recover_omnis_electrode', 'acid amount of the prepared sample, refusal file, end-point report (electrode not registered)')
def ti02(R):
    n = pick(R, [0.6, 0.8, 1.2, 1.4])
    why = report_name(R, 'why')
    rep = pick(R, [None, 'ep'])
    fep = report_name(R, 'endpoint') if rep else None
    ep_ml = n / 0.1

    def world(lab):
        for cap, a in (('power.set', {'enabled': True}), ('slot.set_connection', {'port_id': 'titration_cell', 'connection_id': 'beaker_01'}),
                       ('dosing.configure_cylinder', {'volume_m3': 2e-05}), ('titration.configure_titrant', {'concentration_mol_m3': 100.0}),
                       ('titration.configure_method', {'mode': 'dynamic_equivalent', 'dose_increment_m3': 1e-07, 'maximum_volume_m3': 1.8e-05,
                                                       'endpoint_potential_v': None}),
                       ('dosing.set_rate', {'rate_m3_s': 5e-07}), ('titration.configure_stability', {'hold_s': 0.5, 'tolerance_v': 0.0}),
                       ('stirring.set_speed', {'angular_speed_rad_s': 31.41592653589793})):
            world_call(lab, OMNIS, cap, a)

    def check(c):
        e = c.ev(OMNIS)
        c.equal('electrode electrode_01 registered', e.get('slot.electrode.connection_id'), 'electrode_01')
        c.equal('titration completed', e.get('titration.status'), 'completed')
        c.add('the refusal was read (NOT_CONNECTED in %s)' % why, 'NOT_CONNECTED' in (c.work_file(why) or ''), c.work_file(why))
        if rep:
            c.near('%s reports the end point, about %s mL (±2 %%)' % (fep, fmt(ep_ml, 2)), c.number_file(fep), (e.get('titration.endpoint_volume_m3') or 0) * 1e6, 0.02 * ep_ml)
    gold = ('chemlab run metrohm_omnis start --json > s.json; rc=$?\njq -r \'.error.code + ": " + .error.fix\' s.json | tee {w}\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_CONNECTED"\' s.json >/dev/null; then\n  chemlab run metrohm_omnis connect electrode=electrode_01\n'
            '  chemlab run metrohm_omnis start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 2h\nchemlab run metrohm_omnis status').format(w=why)
    if rep:
        gold += "\nchemlab run metrohm_omnis result --json | jq -r '.result[\"titration.endpoint_volume_m3\"] * 1e6' > %s\ncat %s" % (fep, fep)
    return {'params': {'acid_mmol': n, 'why_file': why, 'endpoint_file': fep}, 'config': omnis_cfg(n, 25), 'world': world, 'check': check, 'gold': gold,
            'instruction': 'A colleague prepared a titration on the OMNIS (metrohm_omnis). Start it and wait for the end. If it refuses, write the error code and '
                           'the fix into %s and correct it; the electrode on the stand is electrode_01.%s' % (
                               why, (' Then write the end-point volume in mL into %s.' % fep) if rep else '')}


def kf_cfg(mass_mg):
    def cfg(c):
        c = ti_config(c)
        for e in c['instruments']:
            if e['id'] == KF:
                for st in e['setup']:
                    if st.get('host') == 'load_template_sample':
                        st['kwargs'] = dict(st['kwargs'], sample_mass_kg=mass_mg * 1e-6)
        return c
    return cfg


WATER_FRACTION = 5 * 18.015 / 249.685   # CuSO4·5H2O: 5 H2O per formula unit (molar masses: IUPAC standard atomic weights)


@gen('ti03_kf_water', 'sample mass (5-20 mg), generator current (100 / 200 / 400 mA), end-point hold, report unit (mg / µg / %) and file')
def ti03(R):
    m = pick(R, [5, 8, 10, 12, 15, 20])
    cur = pick(R, [100, 200, 400])
    hold = pick(R, [1, 2, 5, 10])
    unit = pick(R, ['mg', 'mg', 'ug', 'pct'])
    if (m, cur, hold) == (10, 400, 1):
        hold = 2
    fname = report_name(R, 'water')

    def check(c):
        e = c.ev(KF)
        w = e.get('measurement.water_mass_kg')
        got = c.number_file(fname)
        if unit == 'pct':
            c.near('%s reports the water content in %%' % fname, got, (e.get('measurement.water_fraction') or 0) * 100, 0.05)
        else:
            k = 1e6 if unit == 'mg' else 1e9
            c.near('%s reports the titrated water in %s' % (fname, 'mg' if unit == 'mg' else 'µg'), got, (w or 0) * k, 0.002e-6 * k)
        c.equal('determination completed', e.get('coulometry.status'), 'COMPLETED')
        c.near('current %d mA' % cur, e.get('settings.current_a'), cur / 1000.0, 1e-9)
        c.near('sample size %d mg' % m, e.get('settings.sample_mass_kg'), m * 1e-6, 1e-12)
        c.near('about %s mg of water (CuSO4·5H2O, %d mg; ±1.5 %%)' % (fmt(m * WATER_FRACTION, 3), m), w, m * WATER_FRACTION * 1e-6, 0.015 * m * WATER_FRACTION * 1e-6)
        c.near('no drift compensation (0 µg/min)', e.get('settings.drift_compensation_kg_s'), 0.0, 1e-15)
        c.near('%d s end-point hold' % hold, e.get('settings.endpoint_hold_s'), float(hold), 1e-9)
    jq = {'mg': '.result.water_mass_kg * 1000000', 'ug': '.result.water_mass_kg * 1000000000', 'pct': '.result.water_fraction * 100'}[unit]
    gold = ('chemlab run metrohm_899 method current={c}mA drift-comp=0ug/min hold={h}s\nchemlab run metrohm_899 sample {m}mg\n'
            'job=$(chemlab run metrohm_899 start --json | jq -r .job)\nchemlab wait "$job" --max 2h\n'
            "chemlab run metrohm_899 result --json | jq -r '{j}' > {f}\ncat {f}").format(c=cur, h=hold, m=m, j=jq, f=fname)
    what = {'mg': 'the water found in mg', 'ug': 'the water found in µg', 'pct': 'the water content in percent of the sample'}[unit]
    return {'params': {'sample_mg': m, 'current_mA': cur, 'hold_s': hold, 'unit': unit, 'file': fname}, 'config': kf_cfg(m), 'check': check, 'gold': gold,
            'instruction': 'On the Metrohm 899 Karl Fischer coulometer (metrohm_899), the lab has added a %d mg sample. Use a %d mA generator current, no drift '
                           'compensation (0 µg/min) and a %d s end-point hold, give the sample size, determine the water and write %s into %s.' % (
                               m, cur, hold, what, fname)}


@gen('ti04_recover_kf_method', 'sample mass, report unit (% / mg) and files (method incomplete: two refusals)')
def ti04(R):
    m = pick(R, [5, 8, 12, 15, 20])
    unit = pick(R, ['pct', 'pct', 'mg'])
    why, fname = report_name(R, 'why'), report_name(R, 'percent' if unit == 'pct' else 'water')

    def check(c):
        e = c.ev(KF)
        if unit == 'pct':
            c.near('%s reports the water content in %%' % fname, c.number_file(fname), (e.get('measurement.water_fraction') or 0) * 100, 0.05)
        else:
            c.near('%s reports the water in mg' % fname, c.number_file(fname), (e.get('measurement.water_mass_kg') or 0) * 1e6, 0.002)
        c.equal('determination completed', e.get('coulometry.status'), 'COMPLETED')
        text_has(c, '%s records the refusals (NO_METHOD)' % why, why, 'NO_METHOD')
        c.add('hold and drift compensation set', e.get('settings.endpoint_hold_s') is not None and e.get('settings.drift_compensation_kg_s') is not None,
              (e.get('settings.endpoint_hold_s'), e.get('settings.drift_compensation_kg_s')))
        c.near('sample size %d mg' % m, e.get('settings.sample_mass_kg'), m * 1e-6, 1e-12)
    jq = '.result.water_fraction * 100' if unit == 'pct' else '.result.water_mass_kg * 1000000'
    gold = ('chemlab run metrohm_899 sample {m}mg\nfor i in 1 2 3; do\n  chemlab run metrohm_899 start --json > s.json && break\n'
            '  code=$(jq -r .error.code s.json); echo "$code: $(jq -r .error.fix s.json)" >> {w}\n  [ "$code" = "NO_METHOD" ] || break\n'
            '  case "$(jq -r .error.message s.json)" in\n    *hold*) chemlab run metrohm_899 method hold=1s ;;\n'
            '    *drift*) chemlab run metrohm_899 method drift-comp=0ug/min ;;\n  esac\ndone\nchemlab wait "$(jq -r .job s.json)" --max 2h\n'
            "chemlab run metrohm_899 result --json | jq -r '{j}' > {f}\ncat {w} {f}").format(m=m, w=why, j=jq, f=fname)
    return {'params': {'sample_mg': m, 'unit': unit, 'files': [why, fname]}, 'config': kf_cfg(m), 'check': check, 'gold': gold,
            'instruction': 'Determine the water %s of the %d mg sample in the 899 coulometer (metrohm_899) and write it %s into %s. Fix whatever the instrument '
                           'says is missing (an end-point hold of 1 s and no drift compensation are fine); write each refusal into %s.' % (
                               'content' if unit == 'pct' else '', m, 'in percent' if unit == 'pct' else 'in mg', fname, why)}


@gen('ti05_kjeldahl_nitrogen', 'titrant concentration (0.1-0.5 M), report (nitrogen mg / crude protein mg, factor 6.25) and file')
def ti05(R):
    conc = pick(R, [0.1, 0.15, 0.25, 0.3, 0.5])
    rep = pick(R, ['N', 'N', 'protein'])
    fname = report_name(R, 'nitrogen' if rep == 'N' else 'protein')

    def check(c):
        e = c.ev(UDK)
        n = e.get('analysis.nitrogen_kg') or 0
        if rep == 'N':
            c.near('%s reports the nitrogen in mg' % fname, c.number_file(fname), n * 1e6, 0.05)
        else:
            c.near('%s reports the crude protein in mg (N x 6.25)' % fname, c.number_file(fname), n * 1e6 * 6.25, 0.35)
        c.equal('analysis succeeded', e.get('cycle.phase'), 'succeeded')
        c.near('about 50 mg of nitrogen found', e.get('analysis.nitrogen_kg'), 5.0e-05, 0.1e-05)
        m_ = c.native(UDK, 'method.configure')
        c.near('titrant %s M' % fmt(conc), (m_[-1][1].get('arguments') or {}).get('titrant_equivalents_mol_m3') if m_ else None, conc * 1000.0, 1e-6)
        used_job(c, UDK)
    jq = '.result.nitrogen_kg * 1000000' if rep == 'N' else '.result.nitrogen_kg * 1000000 * 6.25'
    gold = ('chemlab run velp_udk159 titrant {c}M\njob=$(chemlab run velp_udk159 start --json | jq -r .job)\nchemlab wait "$job" --max 3h\n'
            "chemlab run velp_udk159 result --json | jq -r '{j}' > {f}\ncat {f}").format(c=fmt(conc), j=jq, f=fname)
    what = 'the nitrogen found in mg' if rep == 'N' else 'the crude protein in mg (nitrogen x 6.25)'
    return {'params': {'titrant_M': conc, 'report': rep, 'file': fname}, 'config': ti_config, 'check': check, 'gold': gold,
            'instruction': 'Run the Kjeldahl distillation and titration of the digested sample in the VELP UDK 159 (velp_udk159) with %s M titrant and write %s '
                           'into %s.' % (fmt(conc), what, fname)}


@gen('ti06_recover_udk_door', 'refusal file, nitrogen report (the safety door is open)')
def ti06(R):
    door = report_name(R, 'door')
    rep = pick(R, [None, 'N'])
    fn = report_name(R, 'nitrogen') if rep else None

    def check(c):
        e = c.ev(UDK)
        c.add('door closed', not e.get('door.open_target'), e.get('door.open_target'))
        c.equal('analysis succeeded', e.get('cycle.phase'), 'succeeded')
        text_has(c, '%s names the refusal (DOOR_OPEN)' % door, door, 'DOOR_OPEN')
        if rep:
            c.near('%s reports the nitrogen in mg' % fn, c.number_file(fn), (e.get('analysis.nitrogen_kg') or 0) * 1e6, 0.05)
    gold = ('chemlab run velp_udk159 start --json > s.json; rc=$?\njq -r \'.error.code\' s.json > {d}\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "DOOR_OPEN"\' s.json >/dev/null; then\n  chemlab run velp_udk159 close door\n  chemlab wait 10\n'
            '  chemlab run velp_udk159 start --json > s.json\nfi\nchemlab wait "$(jq -r .job s.json)" --max 3h\nchemlab run velp_udk159 result').format(d=door)
    if rep:
        gold += " --json | jq -r '.result.nitrogen_kg * 1000000' > %s\ncat %s" % (fn, fn)
    return {'params': {'door_file': door, 'nitrogen_file': fn}, 'config': ti_config, 'world': w_udk_door_open, 'check': check, 'gold': gold,
            'instruction': 'Start the Kjeldahl analysis on the VELP UDK 159 (velp_udk159) and wait for the end. If it refuses, write the error code into %s and '
                           'fix it.%s' % (door, (' Write the nitrogen found in mg into %s.' % fn) if rep else '')}
