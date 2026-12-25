"""Formulation generators (source: compile/tasks/formulation_tasks.py; world: formulation_world.py).

Ranges (contract input_schema, narrowed to everyday values):
* Thermo Process 11: barrel zones and die 0-350 °C; uniform recipes 165-200 °C, rising profiles 150-200 °C (the default material).
* Linari RT Advanced: climate 15-50 °C (26-35: below the 25 °C room the runtime refuses the set point) and 20-70 % RH (30-60); needle voltage, pump 1 flow 0.1-1 mL/h, collector 300-1200 rpm,
  needle travel and gap; runs of 5-20 s; needle groups 1 / 2 for the cleaning.
* Encapsulator B-390: vibration 40-6000 Hz (500-2000), electrode 250-2500 V (500-2000), nozzle heater 10-80 °C (30-50), feed air
  0-1000 mbar (200-500), processed volume (2-8 mL of the world's 15 mL) at 4-8 mL/min.
* NanoAssemblr Ignite: flow 0.1-20 mL/min (4-12), flow ratio 1-10 (2-5), 1-20 mL (the world's syringes: 3 mL aqueous, 1 mL
  ethanol-lipid -> volume and ratio chosen so both syringes suffice), heater 25-40 °C.
* Mini-Glatt: inlet air 15-80 °C (40-70), air 0-1667 L/min (150-300), spray 0-100 mL/min (1-5), runs of 2-5 min.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from ...compile.tasks.formulation_tasks import jobs_of, cfg, K0, P11, LIN, ENC, IGN, GL, ML_MIN


# ====================================================================== extruder
@gen('fo01_extrude_recover_cold', 'barrel and die temperature (the barrel is cold when the run is started)')
def fo01(R):
    t = pick(R, [x for x in range(165, 201, 5) if x != 180])

    def check(c):
        e = c.ev(P11)
        c.equal('the extrusion run finished', e['cycle.phase'], 'succeeded')
        c.add('every barrel zone set to %d °C' % t, all(abs(x - (K0 + t)) < 1e-6 for x in e['thermal.targets_k']), e['thermal.targets_k'])
        c.near('die set to %d °C' % t, e['die.target_k'], K0 + t, 1e-6)
        c.near('it ran the 20 s recipe', e['cycle.elapsed_s'], 20.0, 0.5)
    gold = ('chemlab run thermo_process11 speed on\nchemlab run thermo_process11 start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "COLD_BARREL"\' s.json >/dev/null; then\n'
            '  for z in 1 2 3 4 5 6 7 die; do chemlab run thermo_process11 set-temp {t}C --zone $z; done\n'
            '  chemlab run thermo_process11 heat on\n  chemlab run thermo_process11 wait-temp --max 1h\n  chemlab run thermo_process11 start\nfi\n'
            'chemlab run thermo_process11 wait --max 10min\nchemlab run thermo_process11 result').format(t=t)
    return {'params': {'temperature_C': t}, 'check': check, 'gold': gold,
            'instruction': 'Run the stored recipe on the Thermo Process 11 extruder (thermo_process11) with every barrel zone and the die at %d °C, '
                           'and wait for the run to finish.' % t}


@gen('fo02_barrel_profile_report', 'rising zone profile (7 zones), die temperature, report file')
def fo02(R):
    while True:
        prof = sorted(grid(R, 150, 200, 5) for _ in range(7))
        die = min(210, prof[-1] + pick(R, [0, 5, 10]))
        if prof != [160, 170, 180, 180, 180, 180, 185] and prof[-1] - prof[0] >= 10:
            break
    fname = report_name(R, 'die')

    def check(c):
        e = c.ev(P11)
        c.add('zone profile %s °C' % '/'.join(map(str, prof)), all(abs(t - (K0 + w)) < 1e-6 for t, w in zip(e['thermal.targets_k'], prof)), e['thermal.targets_k'])
        c.near('die %d °C' % die, e['die.target_k'], K0 + die, 1e-6)
        c.add('heating on', e['thermal.enabled'])
        c.add('every zone at its set point (±2 K)', all(abs(e['thermal.zone_%d_k' % i] - (K0 + w)) <= 2.0 for i, w in enumerate(prof)),
              [round(e['thermal.zone_%d_k' % i] - K0, 2) for i in range(7)])
        c.near('%s reports the die temperature in °C' % fname, c.number_file(fname), e['die.temperature_k'] - K0, 0.5)
    gold = ('i=1; for t in {p}; do chemlab run thermo_process11 set-temp ${{t}}C --zone $i; i=$((i+1)); done\n'
            'chemlab run thermo_process11 set-temp {d}C --zone die\nchemlab run thermo_process11 heat on\nchemlab run thermo_process11 wait-temp --max 1h\n'
            "chemlab run thermo_process11 temp --zone die --json | jq -r .temperature_c > {f}; cat {f}").format(p=' '.join(map(str, prof)), d=die, f=fname)
    return {'params': {'zones_C': prof, 'die_C': die, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Set the barrel profile of the Process 11 extruder (thermo_process11): zones 1-7 at %s °C, the die at %d °C. Heat up, wait '
                           'until everything is at temperature, and write the die temperature in °C into %s.' % (', '.join(map(str, prof)), die, fname)}


# ====================================================================== electrospinning
def spin_params(R):
    # field kept >= 0.3 kV/mm (the source: 15 kV over 40 mm); 10 kV over 60 mm (0.17 kV/mm) spins no fibre in the runtime
    kv, gap = pick(R, [(k, g) for k in (10, 12, 15, 18, 20) for g in (30, 40, 50, 60) if k / float(g) >= 0.3])
    flow = pick(R, [0.1, 0.2, 0.3, 0.5, 0.8, 1.0])
    rpm = pick(R, [300, 600, 800, 1000, 1200])
    t = pick(R, [5, 10, 15, 20])
    return kv, flow, rpm, gap, t


def spin_method(kv, flow, rpm, gap, t):
    return ('method voltage={k}kV,{k}kV flows={f}mL/h,0,0,0,0,0,0,0 rpm={r}rpm needle-low=50mm,50mm needle-high=450mm,450mm gap={g}mm,{g}mm '
            'time={t}s').format(k=kv, f=fmt(flow), r=rpm, g=gap, t=t)


def spin_text(kv, flow, rpm, gap, t):
    return ('Spin for %d s with %d kV on both needle groups, pump 1 at %s mL/h (the other seven pumps off), the collector at %d rpm, needle '
            'travel 50-450 mm and a %d mm gap for both groups.' % (t, kv, fmt(flow), rpm, gap))


def spin_checks(c, kv, flow, rpm, gap, t):
    m = c.native(LIN, 'method.configure')
    a = (m[-1][1].get('arguments') or {}) if m else {}
    c.add('%d kV, pump 1 %s mL/h, %d rpm, %d mm gap, %d s' % (kv, fmt(flow), rpm, gap, t),
          [round(v / 1000.0, 6) for v in a.get('voltage_v') or []] == [kv, kv] and abs((a.get('flows_m3_s') or [0])[0] - flow * 1e-6 / 3600) < 1e-15
          and abs((a.get('rpm') or 0) - rpm) < 1e-9 and [round(g * 1000, 6) for g in a.get('gap_m') or []] == [gap, gap]
          and abs((a.get('duration_s') or 0) - t) < 1e-9, a)
    fl = a.get('flows_m3_s') or []
    c.add('pumps 2-8 off, needle travel 50-450 mm on both groups', len(fl) == 8 and all(abs(v) < 1e-15 for v in fl[1:])
          and [round(v, 6) for v in a.get('needle_low_m') or []] == [0.05, 0.05] and [round(v, 6) for v in a.get('needle_high_m') or []] == [0.45, 0.45], a)


@gen('fo03_electrospin_recover_hv', 'chamber temperature and humidity, needle voltage, pump flow, collector speed, gap, run time, report file '
                                    '(the high voltage is off)')
def fo03(R):
    temp = grid(R, 26, 35, 1)              # (below the 25 °C room the runtime refuses the climate set point)
    rh = grid(R, 30, 60, 5)
    kv, flow, rpm, gap, t = spin_params(R)
    if (temp, rh, kv, flow, rpm, gap, t) == (30, 35, 15, 0.2, 600, 40, 10):
        t = 15
    fname = report_name(R, 'fiber')

    def check(c):
        e = c.ev(LIN)
        d = e.get('fiber.mean_diameter_m') or 0
        c.near('%s reports the mean fibre diameter in nm' % fname, c.number_file(fname), d * 1e9 if d else -1e9, 1.0)
        c.equal('the spinning run finished', e['cycle.phase'], 'succeeded')
        c.near('chamber %d °C' % temp, e['thermal.target_k'], K0 + temp, 1e-6)
        c.near('chamber %d %% RH' % rh, e['climate.target_rh'], rh / 100.0, 1e-9)
        c.add('fibres were spun', d > 1e-8, d)
        spin_checks(c, kv, flow, rpm, gap, t)
    gold = ('chemlab run linari_rtadvanced set-temp {T}C\nchemlab run linari_rtadvanced humidity {h}%\nchemlab run linari_rtadvanced heat on\n'
            'chemlab run linari_rtadvanced wait-temp --max 1h\nchemlab run linari_rtadvanced {m}\n'
            'chemlab run linari_rtadvanced start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "HV_OFF"\' s.json >/dev/null; then\n  jq -r \'.error.fix\' s.json\n'
            '  chemlab run linari_rtadvanced hv on\n  chemlab run linari_rtadvanced start\nfi\nchemlab run linari_rtadvanced wait --max 10min\n'
            "chemlab run linari_rtadvanced result --json | jq -r '.result.mean_fiber_diameter_m * 1000000000' > {f}; cat {f}").format(
                T=temp, h=rh, m=spin_method(kv, flow, rpm, gap, t), f=fname)
    return {'params': {'chamber_C': temp, 'rh_pct': rh, 'kV': kv, 'flow_mL_h': flow, 'rpm': rpm, 'gap_mm': gap, 'time_s': t, 'file': fname},
            'check': check, 'gold': gold,
            'instruction': 'On the Linari RT Advanced (linari_rtadvanced): chamber at %d °C and %d %% RH. %s Write the mean fibre diameter in nm into '
                           '%s.' % (temp, rh, spin_text(kv, flow, rpm, gap, t), fname)}


@gen('fo04_linari_clean_recover', 'spinning run parameters, needle group to clean (the high voltage is still on after the run)')
def fo04(R):
    kv, flow, rpm, gap, t = spin_params(R)
    head = pick(R, [1, 2])
    if (kv, flow, rpm, gap, t, head) == (15, 0.2, 600, 40, 10, 1):
        head = 2

    def check(c):
        e = c.ev(LIN)
        trail = e.get('audit.trail') or []
        cl = [x for x in trail if x.get('event') == 'needle.clean']
        c.add('the needles were cleaned', bool(cl), [x.get('event') for x in trail][-6:])
        c.equal('the spinning run finished', e['cycle.phase'], 'succeeded')
        c.add('high voltage off', not e['hv.enabled'])
        c.add('door open', e['door.opened'])
        spin_checks(c, kv, flow, rpm, gap, t)
        cls = [x for x in c.lab.core.log.entries if x['argv'][1:4] == ['run', LIN, 'clean'] and x['exit'] == 0]
        st_ = s_calls(c, LIN, 'acquisition.start')
        nat = [x for x in s_calls(c, LIN, 'needle.clean') if x[3].get('group') == head - 1 and st_ and x[0] > st_[-1][0]]
        c.add('cleaning ordered for group %d' % head, bool(nat), [x[3] for x in s_calls(c, LIN, 'needle.clean')])
    gold = ('chemlab run linari_rtadvanced {m}\nchemlab run linari_rtadvanced hv on\nchemlab run linari_rtadvanced start\n'
            'chemlab run linari_rtadvanced wait --max 10min\nchemlab run linari_rtadvanced clean --head {h} --json > c.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "HV_ON"\' c.json >/dev/null; then\n  chemlab run linari_rtadvanced hv off\n  chemlab wait 30s\n'
            '  chemlab run linari_rtadvanced clean --head {h}\nfi\nchemlab run linari_rtadvanced open door').format(m=spin_method(kv, flow, rpm, gap, t), h=head)
    return {'params': {'kV': kv, 'flow_mL_h': flow, 'rpm': rpm, 'gap_mm': gap, 'time_s': t, 'head': head}, 'check': check, 'gold': gold,
            'instruction': 'On the Linari RT Advanced (linari_rtadvanced), %s Afterwards clean the needle tips of group %d and open the chamber '
                           'door.' % (spin_text(kv, flow, rpm, gap, t)[0].lower() + spin_text(kv, flow, rpm, gap, t)[1:], head)}


@gen('fo08_spinning_climate_report', 'chamber temperature and humidity, settling time, report unit (% / fraction) and file')
def fo08(R):
    temp = pick(R, [t for t in range(26, 36) if t != 28])   # (below the 25 °C room: refused)
    rh = pick(R, [30, 35, 40, 50, 55, 60])
    settle = pick(R, [5, 10])
    frac = R.random() < 0.3
    fname = report_name(R, 'rh')

    def check(c):
        e = c.ev(LIN)
        k = 1.0 if frac else 100.0
        c.near('%s reports the humidity in %s' % (fname, 'fraction' if frac else '%'), c.number_file(fname), e['climate.humidity'] * k, 0.01 * k)
        c.near('chamber %d °C' % temp, e['thermal.target_k'], K0 + temp, 1e-6)
        c.near('chamber %d %% RH' % rh, e['climate.target_rh'], rh / 100.0, 1e-9)
        c.add('climate control on', e['climate.enabled'])
        c.near('the chamber is at %d °C (±1 K)' % temp, e['thermal.temperature_k'], K0 + temp, 1.0)
    gold = ('chemlab run linari_rtadvanced set-temp {t}C\nchemlab run linari_rtadvanced humidity {h}%\nchemlab run linari_rtadvanced humidity on\n'
            'chemlab run linari_rtadvanced wait-temp --max 1h\nchemlab wait {s}min\n'
            "chemlab run linari_rtadvanced status --json | jq -r '.state.humidity * {k}' > {f}; cat {f}").format(t=temp, h=rh, s=settle, k='1' if frac else '100', f=fname)
    return {'params': {'chamber_C': temp, 'rh_pct': rh, 'settle_min': settle, 'fraction': frac, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Condition the Linari RT Advanced (linari_rtadvanced) chamber to %d °C and %d %% relative humidity, wait until it is there '
                           '(and %d more minutes), and write the chamber humidity %s into %s.' % (
                               temp, rh, settle, 'as a fraction between 0 and 1' if frac else 'in %', fname)}


# ====================================================================== encapsulator
# (vibration frequency, feed pressure) pairs inside the runtime's jet break-up window (probed: 500 Hz needs 150-250 mbar, 1000 Hz
# 300-500 mbar, 1500 Hz 500-700 mbar; outside it no beads form - the frequency must match the jet velocity, as the manual says)
BEAD_WINDOW = [(400, 150), (400, 200), (500, 200), (500, 250), (600, 200), (600, 250), (600, 300), (700, 250), (700, 300), (800, 250),
               (800, 300), (800, 400), (1000, 400), (1000, 500), (1200, 400), (1200, 500), (1200, 600), (1500, 500), (1500, 600), (1500, 700)]
@gen('fo05_encapsulation', 'processed volume, flow, vibration frequency, electrode voltage, nozzle heater, feed pressure')
def fo05(R):
    vol = pick(R, [2, 3, 4, 5, 6, 8])
    flow = pick(R, [4, 5, 6, 8])
    hz, mbar = pick(R, BEAD_WINDOW)
    v = pick(R, [500, 800, 1000, 1200, 1500, 2000])
    temp = pick(R, [30, 35, 40, 45, 50])

    def check(c):
        e = c.ev(ENC)
        c.add('beads were made (polymer in beads)', ((e.get('truth.ledger') or {}).get('bead_polymer_kg') or 0) > 0, (e.get('truth.ledger') or {}).get('bead_polymer_kg'))
        c.equal('the encapsulation run finished', e['cycle.phase'], 'succeeded')
        c.near('vibration %d Hz' % hz, e['vibration.target_hz'], float(hz), 1e-9)
        c.near('electrode %d V' % v, e['electrostatic.target_v'], float(v), 1e-9)
        c.near('nozzle heater %d °C' % temp, e['thermal.target_k'], K0 + temp, 1e-6)
        c.add('feed closed after the run (valve shut, no pressure)', (e.get('valve.target_fraction') or 0) == 0 and (e.get('air.target_pa') or 0) == 0,
              (e.get('valve.target_fraction'), e.get('air.target_pa')))
        st_ = s_calls(c, ENC, 'acquisition.start')
        fp = [x[3].get('gauge_pa') for x in s_calls(c, ENC, 'air.set_pressure') if st_ and x[0] > st_[-1][0] and (x[3].get('gauge_pa') or 0) > 0]
        c.add('feed driven at %d mbar' % mbar, bool(fp) and all(abs(p - mbar * 100.0) <= 1.0 for p in fp), fp)
        m_ = s_last(c, ENC, 'method.configure', before='acquisition.start') or {}
        c.add('%d mL at about %d mL/min' % (vol, flow), s_near(m_.get('target_volume_m3'), vol * 1e-6, 1e-12)
              and s_near(m_.get('target_flow_m3_s'), flow * ML_MIN, 0.5 * ML_MIN), (m_.get('target_volume_m3'), m_.get('target_flow_m3_s')))
    gold = ('chemlab run buchi_encapsulatorb method volume={vol}mL flow={f}mL/min\nchemlab run buchi_encapsulatorb vibration {hz}Hz\n'
            'chemlab run buchi_encapsulatorb vibration on\nchemlab run buchi_encapsulatorb hv {v}V\nchemlab run buchi_encapsulatorb hv on\n'
            'chemlab run buchi_encapsulatorb set-temp {t}C\nchemlab run buchi_encapsulatorb heat on\nchemlab run buchi_encapsulatorb start\n'
            'chemlab run buchi_encapsulatorb feed {p}mbar\nchemlab run buchi_encapsulatorb wait --max 1h\nchemlab run buchi_encapsulatorb feed off\n'
            'chemlab run buchi_encapsulatorb result').format(vol=vol, f=flow, hz=hz, v=v, t=temp, p=mbar)
    return {'params': {'volume_mL': vol, 'flow_mL_min': flow, 'vibration_Hz': hz, 'electrode_V': v, 'heater_C': temp, 'feed_mbar': mbar},
            'check': check, 'gold': gold,
            'instruction': 'Make alginate beads on the BUCHI Encapsulator B-390 (buchi_encapsulatorb): process %d mL (about %d mL/min) with the '
                           'nozzle vibrating at %d Hz, the electrode at %d V and the nozzle heater at %d °C; drive the feed at %d mbar. When the '
                           '%d mL are through, close the feed.' % (vol, flow, hz, v, temp, mbar, vol)}


# ====================================================================== NanoAssemblr
@gen('fo06_lnp_recover_block', 'channel temperature, total flow, flow ratio, volume, dilution, waste volumes, report file '
                               '(the loading block and the lid are open)')
def fo06(R):
    while True:
        temp = pick(R, [25, 30, 35, 37, 40])
        flow = pick(R, [4, 6, 8, 10, 12])
        ratio = pick(R, [2, 3, 4, 5])
        vol = pick(R, [1, 1.5, 2, 2.5, 3])
        w0, w1 = pick(R, [0.1, 0.2, 0.25]), pick(R, [0.05, 0.1])
        tot = vol + w0 + w1
        if tot / (ratio + 1) <= 0.85 and tot * ratio / (ratio + 1) <= 2.6 and (temp, flow, ratio, vol) != (37, 4, 3, 2):
            break
    fname = report_name(R, 'sample')

    def check(c):
        e = c.ev(IGN)
        v = e.get('volume.sample_m3') or 0
        c.near('%s reports the sample volume in mL' % fname, c.number_file(fname), v * 1e6 if v else -1, 0.01)
        c.equal('the formulation run finished', e['cycle.phase'], 'succeeded')
        c.add('the cartridge was used', e['cartridge.used'])
        c.add('both channels heated to %d °C' % temp, e['heating.enabled'] and abs(e['thermal.target_center_k'] - (K0 + temp)) < 1e-6 and
              abs(e['thermal.target_right_k'] - (K0 + temp)) < 1e-6)
        c.add('sample collected', v > 1e-7, v)
        js = jobs_of(c, IGN)
        c.add('the priming ran as a job that succeeded', len([j for j in js if j.state == 'succeeded']) >= 2, [(j.handle, j.description, j.state) for j in js])
        m = c.native(IGN, 'method.configure')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        c.add('%d mL/min, ratio %d, %s mL' % (flow, ratio, fmt(vol)), abs(a.get('flow_m3_s', 0) - flow * 1e-6 / 60) < 1e-15
              and abs(a.get('flow_ratio_c_r', 0) - ratio) < 1e-9 and abs(a.get('volume_m3', 0) - vol * 1e-6) < 1e-15, a)
        c.add('dilution 1, waste %s mL at the start and %s mL at the end' % (fmt(w0), fmt(w1)), s_near(a.get('dilution_ratio'), 1.0, 1e-9)
              and s_near(a.get('start_waste_equiv_m3'), w0 * 1e-6, 1e-13) and s_near(a.get('end_waste_equiv_m3'), w1 * 1e-6, 1e-13), a)
    gold = ('chemlab run cytiva_nanoassemblrignite set-temp {t}C\nchemlab run cytiva_nanoassemblrignite heat on --json > h.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "BLOCK_OPEN"\' h.json >/dev/null; then\n  chemlab run cytiva_nanoassemblrignite close block\n'
            '  chemlab run cytiva_nanoassemblrignite heat on\nfi\nchemlab run cytiva_nanoassemblrignite wait-temp --max 30min\n'
            'chemlab run cytiva_nanoassemblrignite method flow={f}mL/min ratio={r} volume={v}mL dilution=1 waste-start={w0}mL waste-end={w1}mL\n'
            'chemlab run cytiva_nanoassemblrignite prime --json > p.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LID_OPEN"\' p.json >/dev/null; then\n  chemlab run cytiva_nanoassemblrignite close lid\n'
            '  chemlab run cytiva_nanoassemblrignite prime\nfi\nchemlab run cytiva_nanoassemblrignite wait --max 10min\n'
            'chemlab run cytiva_nanoassemblrignite start\nchemlab run cytiva_nanoassemblrignite wait --max 10min\n'
            "chemlab run cytiva_nanoassemblrignite result --json | jq -r '.result.sample_m3 * 1000000' > {fn}; cat {fn}").format(
                t=temp, f=flow, r=ratio, v=fmt(vol), w0=fmt(w0), w1=fmt(w1), fn=fname)
    return {'params': {'temperature_C': temp, 'flow_mL_min': flow, 'ratio': ratio, 'volume_mL': vol, 'waste_start_mL': w0, 'waste_end_mL': w1,
                       'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the NanoAssemblr Ignite (cytiva_nanoassemblrignite): warm both syringe channels to %d °C, then prime the cartridge and '
                           'make %s mL at %d mL/min total flow, flow ratio %d, dilution 1, waste %s mL at the start and %s mL at the end. Write '
                           'the collected sample volume in mL into %s.' % (temp, fmt(vol), flow, ratio, fmt(w0), fmt(w1), fname)}


# ====================================================================== Mini-Glatt
@gen('fo07_fluidbed_recover_power', 'inlet air temperature, air flow, spray rate, run and spray times, spray position (switched off)')
def fo07(R):
    temp = grid(R, 40, 70, 5)
    air = pick(R, [150, 180, 200, 240, 280, 300])
    spray = pick(R, [1, 1.5, 2, 2.5, 3, 3.5, 4, 5])
    run = pick(R, [2, 3, 4, 5])
    st = pick(R, [s for s in (30, 60, 90, 120, 180) if s <= run * 60 - 20])
    pos = pick(R, ['top', 'top', 'bottom'])
    if (temp, air, spray, run, st, pos) == (60, 240, 3.5, 2, 90, 'top'):
        st = 60
    meth = 'operation=granulation air={a}L/min temp={t}C spray={s}mL/min time={r}min spray-time={st}s{p}'.format(
        a=air, t=temp, s=fmt(spray), r=run, st=st, p='' if pos == 'top' else ' spray-position=bottom')

    def check(c):
        e = c.ev(GL)
        c.equal('the fluid-bed run finished', e['cycle.phase'], 'succeeded')
        c.add('switched on', e['power.enabled'])
        c.near('inlet air %d °C' % temp, e['thermal.target_k'], K0 + temp, 1e-6)
        c.near('air %d L/min' % air, e['flow.target_normal_m3_s'], air / 60000.0, 1e-9)
        c.near('spray %s mL/min' % fmt(spray), e['spray.target_m3_s'], spray * ML_MIN, 1e-14)
        c.add('tower closed', not e['tower.opened'])
        m = c.native(GL, 'method.configure')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        c.add('%s spray for %d s in a %d min run' % (pos, st, run), a.get('spray_position', 'top') == pos and abs(a.get('spray_duration_s', -1) - st) < 1e-9
              and abs(a.get('duration_s', -1) - run * 60) < 1e-9, a)
    gold = ('chemlab run glatt_miniglatt method {m} --json > m.json; rc=$?\n'
            "if [ $rc -ne 0 ]; then jq -r '.error.code + \": \" + .error.fix' m.json; fi\n"
            'chemlab run glatt_miniglatt set-temp {t}C --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "POWER_OFF"\' s.json >/dev/null; then\n  chemlab run glatt_miniglatt power on\n'
            '  chemlab run glatt_miniglatt method {m}\nfi\nchemlab run glatt_miniglatt close tower\nchemlab run glatt_miniglatt air on\n'
            'chemlab run glatt_miniglatt heat on\nchemlab run glatt_miniglatt wait-temp --max 30min\nchemlab run glatt_miniglatt start\n'
            'chemlab run glatt_miniglatt wait --max 30min\nchemlab run glatt_miniglatt result').format(m=meth, t=temp)
    return {'params': {'inlet_C': temp, 'air_L_min': air, 'spray_mL_min': spray, 'run_min': run, 'spray_s': st, 'position': pos},
            'check': check, 'gold': gold,
            'instruction': 'Granulate the loaded powder in the Glatt Mini-Glatt (glatt_miniglatt): inlet air %d °C at %d L/min, binder spray %s mL/min '
                           'for %d s within a %d-minute run (%s spray). Wait for the run to finish.' % (temp, air, fmt(spray), st, run, pos)}
