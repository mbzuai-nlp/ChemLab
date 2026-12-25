"""Agitation generators (source: compile/tasks/agitation_tasks.py; world: agitation_world.py).

Ranges are the contracts' (input_schema of the native capability each verb lowers to), narrowed to everyday values:
* Eppendorf 5910 Ri: centrifuge.set_method temperature 262.15-313.15 K (-11..40 °C), duration 10 s-99 h 59 min; the task world's
  two synthetic rotors (agitation_world.ROTORS: large capacity 0.2 m / 4500 rpm -> 4529 x g, fixed angle 0.1 m / 14000 rpm ->
  21 900 x g) and tubes (tube_a, tube_b 50 g, tube_c 60 g); RCF = r w^2 / g.
* THINKY ARE-310: conditions.set_step mix 0-2000 rpm, defoam 0-2200 rpm, 0-1800 s; balance dial 0-0.31 kg; the cup is the
  contract's sample.configure example (cup 40 g + 80 g water + 20 g solid = 140 g) with the water mass varied (cup volume 300 mL).
* IKA KS 4000 i control: shaking.set_speed 10-500 rpm, timer 60 s-999 h, thermal.set_temperature 20-80 °C.
* IKA T 25 digital: motor 3000-25000 rpm, method duration 0.1-55 s.
* Sonics VCX 750: amplitude 20-100 %, duration to 35999 s, thermal limit 1-99 °C.
* Elma S60H: ultrasound modes normal / sweep / degas, timer 60-1800 s.
"""
import math

from . import gen, pick, grid, fmt, report_name, world_call
from ...compile.tasks.strict_checks import last_args as s_last, job_status_checked
from ...compile.tasks.agitation_tasks import cfg, jobs_of, K0, RPM, CF, MIX, KS, T25, VCX, ELMA
from ...compile.tasks.property_meter_world import example

G0 = 9.80665
ROTOR_R = {'large_capacity': 0.2, 'fixed_angle': 0.1}
ROTOR_MAX_RCF = {'large_capacity': 4500, 'fixed_angle': 20000}        # below the speed limits (4529 / 21 900 x g)
PAIRS = [('slot_1', 'slot_2'), ('slot_3', 'slot_4')]
# VCX 750: the runtime fails a run once the sample leaves the water Cp template's approximation interval (upper end 303.15 K): with
# the plant example (90 W x a^2, 60 % absorbed) and ~445 J/K of sample + vessel, a 25 °C sample reaches 30 °C after ~2200 J, i.e.
# a^2 t ~ 41 s; we keep a^2 t <= 33 s (the source: 0.5^2 x 120 s = 30 s).  Reported as a runtime finding.
SONIC_A2T = 33.0


def omega(rcf, r):
    return math.sqrt(rcf * G0 / r)


def dur_text(s):
    return '%s min' % fmt(s / 60.0, 2) if s >= 60 and s % 30 == 0 else '%d s' % s


def dur_arg(s):
    return '%dmin' % (s // 60) if s >= 60 and s % 60 == 0 else '%ds' % s


# ====================================================================== centrifuge
@gen('ag01_spin_rcf', 'rotor (large / fixed angle), RCF, run time, chamber temperature, opposite slot pair, report file')
def ag01(R):
    rotor = pick(R, ['large_capacity', 'fixed_angle'])
    rcf = grid(R, 500, ROTOR_MAX_RCF[rotor], 100)
    t = pick(R, [60, 90, 120, 180, 300, 600])
    temp = grid(R, 2, 25, 1)
    s1, s2 = pick(R, PAIRS)
    fname = report_name(R, 'rcf')
    r = ROTOR_R[rotor]

    def world(lab):
        if rotor != 'large_capacity':
            world_call(lab, CF, 'rotor.select', {'configuration': rotor})

    def check(c):
        e = c.ev(CF)
        cv = e.get('measurement.curve') or {}
        sp = [x for x in (cv.get('speed_rad_s') or []) if isinstance(x, (int, float))]
        c.near('spun at %d x g on the %s m rotor' % (rcf, r), max(sp) if sp else None, omega(rcf, r), 1.0)
        c.near('chamber set to %d °C' % temp, e.get('method.temperature_k'), K0 + temp, 1e-6)
        c.near('run time %s' % dur_text(t), e.get('method.duration_s'), float(t), 1e-6)
        c.equal('the run finished', e.get('run.status'), 'succeeded')
        loaded = {x['slot_id']: x['sample_id'] for x in e.get('sample.loaded_slots') or []}
        c.equal('tubes in %s and %s' % (s1, s2), loaded, {s1: 'tube_a', s2: 'tube_b'})
        c.near('%s reports the top RCF (%d ± 5)' % (fname, rcf), c.number_file(fname), float(rcf), 5.0)
    gold = ('chemlab run eppendorf_5910ri load tube_a --slot {s1}\nchemlab run eppendorf_5910ri load tube_b --slot {s2}\n'
            'chemlab run eppendorf_5910ri speed --rcf {rcf}g --time {t}\nchemlab run eppendorf_5910ri set-temp {temp}C\n'
            'chemlab run eppendorf_5910ri close lid\n'
            "chemlab run eppendorf_5910ri start --wait --json | jq -r '.max_rcf | round' > {f}; cat {f}").format(
                s1=s1, s2=s2, rcf=rcf, t=dur_arg(t), temp=temp, f=fname)
    rotor_text = 'the large rotor' if rotor == 'large_capacity' else 'the fixed-angle rotor'
    return {'params': {'rotor': rotor, 'rcf': rcf, 'time_s': t, 'temperature_C': temp, 'slots': [s1, s2], 'file': fname},
            'world': world, 'check': check, 'gold': gold,
            'instruction': 'Centrifuge tube_a and tube_b (equal masses) in the Eppendorf 5910 Ri (eppendorf_5910ri; %s is in, lid open) '
                           'at %d x g for %s at %d °C. Use the opposite positions %s and %s. Write the top RCF of the run into %s.' % (
                               rotor_text, rcf, dur_text(t), temp, s1, s2, fname)}


@gen('ag02_recover_imbalance', 'rotor, slot pair, which slot holds the heavy tube, preset method (speed, temperature, time), lid')
def ag02(R):
    rotor = pick(R, ['large_capacity', 'fixed_angle'])
    pair = list(pick(R, PAIRS))
    R.shuffle(pair)
    heavy, light = pair
    rpm = grid(R, 1000, 4000 if rotor == 'large_capacity' else 12000, 100)
    temp = grid(R, 4, 25, 1)
    dur = pick(R, [30, 60, 90, 120])

    def world(lab):
        if rotor != 'large_capacity':
            world_call(lab, CF, 'rotor.select', {'configuration': rotor})
        world_call(lab, CF, 'sample.load', {'slot_id': light, 'sample_id': 'tube_a'})
        world_call(lab, CF, 'sample.load', {'slot_id': heavy, 'sample_id': 'tube_c'})
        world_call(lab, CF, 'centrifuge.set_method', {'speed_rad_s': rpm * RPM, 'temperature_k': K0 + temp, 'duration_s': float(dur),
                                                      'acceleration_level': 9, 'braking_level': 9})
        world_call(lab, CF, 'lid.set_angle', {'angle_rad': 0.0})

    def check(c):
        e = c.ev(CF)
        loaded = {x['slot_id']: x['sample_id'] for x in e.get('sample.loaded_slots') or []}
        c.equal('tube_b replaced tube_c (in %s) opposite tube_a' % heavy, loaded, {light: 'tube_a', heavy: 'tube_b'})
        c.equal('the run finished', e.get('run.status'), 'succeeded')
        c.add('the lid is closed', e.get('lid.closed'), e.get('lid.closed'))
        c.near('the preset speed was kept (%d rpm)' % rpm, e.get('method.speed_rad_s'), rpm * RPM, 1e-3)
    gold = ('chemlab run eppendorf_5910ri start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "IMBALANCE"\' s.json >/dev/null; then\n'
            '  chemlab run eppendorf_5910ri status\n'
            '  chemlab run eppendorf_5910ri open lid\n'
            '  chemlab run eppendorf_5910ri unload --slot {h}\n'
            '  chemlab run eppendorf_5910ri load tube_b --slot {h}\n'
            '  chemlab run eppendorf_5910ri close lid\nfi\nchemlab run eppendorf_5910ri start --wait').format(h=heavy)
    return {'params': {'rotor': rotor, 'heavy_slot': heavy, 'light_slot': light, 'rpm': rpm, 'temperature_C': temp, 'time_s': dur},
            'world': world, 'check': check, 'gold': gold,
            'instruction': 'Run the Eppendorf 5910 Ri (eppendorf_5910ri) with the tubes and settings already in it. If it cannot start '
                           'because the load is out of balance, replace the 60 g tube (tube_c) by tube_b (the same mass as tube_a) and '
                           'run it.'}


# ====================================================================== planetary mixer
def mixer_cup(water_kg):
    s = example('thinky_are310s', 'sample.configure')
    s['carrier_mass_kg'] = water_kg
    return s, round(s['cup_tare_kg'] + s['adapter_mass_kg'] + water_kg + s['solid_mass_kg'], 6)


def mixer_config(water_kg):
    """Lab config: the agitation world with the mixer cup's water mass changed (sample.configure at set-up)."""
    def config(c):
        c = cfg(c)
        if abs(water_kg - 0.08) > 1e-9:
            s, _ = mixer_cup(water_kg)
            e = next(x for x in c['instruments'] if x['id'] == MIX)
            for st in e['setup']:
                if st.get('capability') == 'sample.configure':
                    st['arguments'] = s
        return c
    return config


@gen('ag03_mix_defoam', 'cup mass (water 40-180 g), mixing and defoaming speeds and times')
def ag03(R):
    water = grid(R, 0.040, 0.180, 0.005)
    _, gross = mixer_cup(water)
    mix_rpm, mix_s = grid(R, 1200, 2000, 100), pick(R, [30, 45, 60, 90, 120, 180])
    df_rpm, df_s = grid(R, 1600, 2200, 100), pick(R, [20, 30, 45, 60])
    g = round(gross * 1000, 1)

    def check(c):
        e = c.ev(MIX)
        c.equal('the mixing program finished', e.get('cycle.phase'), 'succeeded')
        c.near('balance dial at the cup mass %s g' % fmt(g), e.get('balance.gross_mass_kg'), gross, 1e-9)
        c.add('the paste is mixed (mixing index > 0.9)', (e.get('truth.mixing_index') or 0) > 0.9, e.get('truth.mixing_index'))
        calls = c.native(MIX, 'method.configure')
        prog = [(x.get('mode'), round(x.get('revolution_rpm', -1)), round(x.get('duration_s', -1)))
                for x in ((calls[-1][1].get('arguments') or {}).get('program') or [])] if calls else []
        c.equal('program mix %d rpm %d s + defoam %d rpm %d s' % (mix_rpm, mix_s, df_rpm, df_s), prog,
                [('mix', mix_rpm, mix_s), ('defoam', df_rpm, df_s)])
    return {'params': {'water_kg': water, 'gross_kg': gross, 'mix_rpm': mix_rpm, 'mix_s': mix_s, 'defoam_rpm': df_rpm, 'defoam_s': df_s},
            'config': mixer_config(water), 'check': check,
            'instruction': 'Mix the paste in the THINKY ARE-310 (thinky_are310s): the filled cup in its holder weighs %s g. Mix at %d rpm '
                           'for %d s, then defoam at %d rpm for %d s.' % (fmt(g), mix_rpm, mix_s, df_rpm, df_s),
            'gold': ('chemlab run thinky_are310s load --mass %sg && chemlab run thinky_are310s speed %drpm --time %ds --defoam %drpm '
                     '--defoam-time %ds && chemlab run thinky_are310s close lid && chemlab wait 2 && chemlab run thinky_are310s start --wait') % (
                         fmt(g), mix_rpm, mix_s, df_rpm, df_s)}


@gen('ag04_recover_mixer_balance', 'cup mass, the wrong counterbalance setting, mixing speed and time')
def ag04(R):
    water = grid(R, 0.040, 0.180, 0.005)
    _, gross = mixer_cup(water)
    wrong = gross
    while abs(wrong - gross) < 0.03:
        wrong = grid(R, 0.05, 0.30, 0.01)
    rpm, t = grid(R, 800, 2000, 100), pick(R, [20, 30, 45, 60, 90])
    g = round(gross * 1000, 1)

    def world(lab):
        world_call(lab, MIX, 'balance.set', {'gross_mass_kg': wrong})
        world_call(lab, MIX, 'lid.set_open', {'open': False})
        lab.backend.advance(3)

    def check(c):
        e = c.ev(MIX)
        c.near('balance dial corrected to %s g' % fmt(g), e.get('balance.gross_mass_kg'), gross, 1e-9)
        c.equal('the run finished', e.get('cycle.phase'), 'succeeded')
        c.add('the paste is mixed (mixing index > 0.5)', (e.get('truth.mixing_index') or 0) > 0.5, e.get('truth.mixing_index'))
        a = s_last(c, MIX, 'method.configure', before='acquisition.start') or {}
        prog = [(x.get('mode'), round(x.get('revolution_rpm') or 0), round(x.get('duration_s') or 0, 1)) for x in a.get('program') or []]
        c.equal('program: mix %d rpm %d s' % (rpm, t), prog, [('mix', rpm, float(t))])
    gold = ('chemlab run thinky_are310s speed {rpm}rpm --time {t}s\n'
            'chemlab run thinky_are310s start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.message' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "IMBALANCE"\' s.json >/dev/null; then\n'
            '  chemlab run thinky_are310s open lid\n  chemlab wait 2\n  chemlab run thinky_are310s load --mass {g}g\n'
            '  chemlab run thinky_are310s close lid\n  chemlab wait 2\nfi\nchemlab run thinky_are310s start --wait').format(rpm=rpm, t=t, g=fmt(g))
    return {'params': {'water_kg': water, 'gross_kg': gross, 'wrong_dial_kg': wrong, 'rpm': rpm, 'time_s': t}, 'world': world,
            'config': mixer_config(water),
            'check': check, 'gold': gold,
            'instruction': 'Mix the cup in the THINKY ARE-310 (thinky_are310s; gross mass %s g, lid closed) at %d rpm for %d s.' % (fmt(g), rpm, t)}


# ====================================================================== shaker
@gen('ag05_shaker_job', 'shaking speed, time, optional incubation temperature')
def ag05(R):
    rpm = grid(R, 50, 300, 10)
    mins = pick(R, [5, 10, 15, 20, 30, 45, 60])
    temp = pick(R, [None, None, 30, 37])

    def check(c):
        e = c.ev(KS)
        c.equal('the run finished', e.get('cycle.phase'), 'succeeded')
        c.near('shaking set to %d rpm' % rpm, e.get('shaking.target_rad_s'), rpm * RPM, 1e-6)
        c.near('timed %d min' % mins, e.get('timer.duration_s'), mins * 60.0, 1e-6)
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in jobs_of(c, KS)), [(j.handle, j.state) for j in jobs_of(c, KS)])
        if temp:
            c.near('incubation at %d °C' % temp, e.get('thermal.target_k', e.get('thermal.setpoint_k')), K0 + temp, 1e-6)
        job_status_checked(c, KS)
    tline = 'chemlab run ika_ks4000 set-temp %dC\n' % temp if temp else ''
    gold = ('chemlab run ika_ks4000 power on\n' + tline + 'chemlab run ika_ks4000 speed {rpm}rpm --time {m}min\n'
            'job=$(chemlab run ika_ks4000 start --json | jq -r .job)\nchemlab status "$job"\nchemlab wait "$job" --max 2h\n'
            'chemlab run ika_ks4000 result').format(rpm=rpm, m=mins)
    return {'params': {'rpm': rpm, 'minutes': mins, 'temperature_C': temp}, 'check': check, 'gold': gold,
            'instruction': 'Shake the flask on the IKA KS 4000 (ika_ks4000) at %d rpm for %d minutes%s. Start it as a job, check its status, '
                           'then wait for it to finish.' % (rpm, mins, (' with the incubator at %d °C' % temp) if temp else '')}


@gen('ag06_recover_hood_open', 'shaking speed, the odd state (hood open at some angle; also switched off)')
def ag06(R):
    rpm = grid(R, 50, 300, 10)
    angle = pick(R, [0.6, 1.0, 1.5707963267948966])
    off = R.random() < 0.4
    if (rpm, off) == (120, False):     # the source task's (its gold passed these variants; only the hood angle differed)
        rpm = 130
    prev = 250 if rpm != 250 else 150     # the previous user's speed / timed run (the power-up state 120 rpm, continuous
                                          # would otherwise already be the asked settings for some variants, as in the source task)

    def world(lab):
        world_call(lab, KS, 'power.set', {'enabled': True})
        world_call(lab, KS, 'shaking.set_speed', {'speed_rad_s': prev * RPM})
        world_call(lab, KS, 'timer.configure', {'mode': 'timed', 'duration_s': 1800.0})
        if off:
            world_call(lab, KS, 'power.set', {'enabled': False})
        world_call(lab, KS, 'hood.set_angle', {'angle_rad': angle})

    def check(c):
        e = c.ev(KS)
        c.equal('shaking now', e.get('cycle.phase'), 'running')
        c.add('hood closed', (e.get('hood.angle_rad') or 0) <= 1e-4, e.get('hood.angle_rad'))
        c.near('shaking set to %d rpm' % rpm, e.get('shaking.target_rad_s'), rpm * RPM, 1e-6)
        c.equal('continuous mode', e.get('timer.mode'), 'continuous')
    gold = ('chemlab run ika_ks4000 status\n' + ('chemlab run ika_ks4000 power on\n' if off else '') +
            'chemlab run ika_ks4000 speed {rpm}rpm\nchemlab run ika_ks4000 time continuous\n'
            'chemlab run ika_ks4000 start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "HOOD_OPEN"\' s.json >/dev/null; then\n'
            '  chemlab run ika_ks4000 close hood\n  chemlab run ika_ks4000 start\nfi\nchemlab run ika_ks4000 status').format(rpm=rpm)
    return {'params': {'rpm': rpm, 'hood_angle_rad': angle, 'power_off': off}, 'world': world, 'check': check, 'gold': gold,
            'kind': 'recovery: hood open' + (' (and switched off)' if off else ''),
            'instruction': 'Start continuous shaking at %d rpm on the IKA KS 4000 (ika_ks4000) and leave it running.' % rpm}


# ====================================================================== disperser, sonicator, bath
@gen('ag07_disperse', 'motor speed, dispersing time')
def ag07(R):
    rpm = grid(R, 8000, 24000, 500)
    t = grid(R, 15, 55, 5)

    def check(c):
        e = c.ev(T25)
        c.equal('the run finished', e.get('cycle.phase'), 'succeeded')
        c.near('speed %d rpm' % rpm, e.get('motor.target_rad_s'), rpm * RPM, 1e-6)
        c.near('run %d s' % t, e.get('cycle.elapsed_s'), float(t), 0.5)
        c.add('droplets were broken up (size below the initial 200 µm)', (e.get('truth.size_m') or 1) < 2e-4, e.get('truth.size_m'))
    return {'params': {'rpm': rpm, 'time_s': t}, 'check': check,
            'instruction': 'Disperse the emulsion with the IKA T 25 ULTRA-TURRAX (ika_t25; tool and vessel are set up) at %d rpm for %d s.' % (rpm, t),
            'gold': 'chemlab run ika_t25 power on && chemlab run ika_t25 time %ds && chemlab run ika_t25 speed %drpm && chemlab run ika_t25 start --wait' % (t, rpm)}


@gen('ag08_sonicate_limit', 'amplitude, sonication time, sample temperature limit')
def ag08(R):
    amp, t = pick(R, [(a, t) for a in range(20, 101, 5) for t in (30, 45, 60, 90, 120, 180, 240) if (a / 100.0) ** 2 * t <= SONIC_A2T])
    lim = grid(R, 30, 60, 1)

    def check(c):
        e = c.ev(VCX)
        c.equal('the run finished', e.get('cycle.phase'), 'succeeded')
        c.near('amplitude %d %%' % amp, e.get('sonication.amplitude_fraction'), amp / 100.0, 1e-9)
        c.near('temperature limit %d °C' % lim, e.get('thermal.limit_k'), K0 + lim, 1e-6)
        c.near('%s of sonication' % dur_text(t), e.get('cycle.on_time_s'), float(t), 0.5)
    return {'params': {'amplitude_pct': amp, 'time_s': t, 'limit_C': lim}, 'check': check,
            'instruction': 'Sonicate the suspension with the Sonics VCX 750 (sonics_vcx750) at %d %% amplitude for %s, with a sample '
                           'temperature limit of %d °C.' % (amp, dur_text(t), lim),
            'gold': ('chemlab run sonics_vcx750 time %s && chemlab run sonics_vcx750 intensity %d%% && chemlab run sonics_vcx750 safety-limit %dC && '
                     'chemlab run sonics_vcx750 start --wait') % (dur_arg(t), amp, lim)}


@gen('ag09_bath_degas', 'ultrasound mode (degas / sweep / normal), timer')
def ag09(R):
    mode = pick(R, ['degas', 'sweep', 'normal'])
    mins = pick(R, [2, 3, 5, 10, 15])   # the timer takes 1-5, 10, 15, 30 min (6 and 8 refused INVALID_ARGUMENT)

    def check(c):
        e = c.ev(ELMA)
        c.equal('the run finished', e.get('cycle.phase'), 'succeeded')
        c.equal('%s mode' % mode, e.get('ultrasound.mode'), mode)
        c.near('%d min run' % mins, e.get('timer.elapsed_s'), mins * 60.0, 1.0)
    what = {'degas': 'Degas the bath liquid of', 'sweep': 'Run an ultrasonic cleaning in sweep mode in',
            'normal': 'Run an ultrasonic cleaning in normal mode in'}[mode]
    return {'params': {'mode': mode, 'minutes': mins}, 'check': check,
            'instruction': '%s the Elmasonic S60H (elma_elmasonics60h) for %d minutes.' % (what, mins),
            'gold': ('chemlab run elma_elmasonics60h power on && chemlab run elma_elmasonics60h intensity %s && '
                     'chemlab run elma_elmasonics60h time %dmin && chemlab run elma_elmasonics60h start --wait') % (mode, mins)}


@gen('ag10_recover_sonicator_method', 'amplitude, sonication time (the amplitude is set before a method exists)')
def ag10(R):
    amp, t = pick(R, [(a, t) for a in range(20, 101, 5) for t in (20, 30, 40, 50, 60, 75, 90)
                      if a != 60 and (a / 100.0) ** 2 * t <= SONIC_A2T])

    def check(c):
        e = c.ev(VCX)
        c.equal('the run finished', e.get('cycle.phase'), 'succeeded')
        c.near('amplitude %d %%' % amp, e.get('sonication.amplitude_fraction'), amp / 100.0, 1e-9)
        c.near('%d s of sonication' % t, e.get('cycle.on_time_s'), float(t), 0.5)
    gold = ('chemlab run sonics_vcx750 intensity {a}% --json > a.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NO_METHOD"\' a.json >/dev/null; then\n'
            '  chemlab run sonics_vcx750 time {t}s\n  chemlab run sonics_vcx750 intensity {a}%\nfi\n'
            'chemlab run sonics_vcx750 start --wait').format(a=amp, t=t)
    return {'params': {'amplitude_pct': amp, 'time_s': t}, 'check': check, 'gold': gold,
            'instruction': 'Sonicate the suspension with the Sonics VCX 750 (sonics_vcx750) at %d %% amplitude for %d s.' % (amp, t)}
