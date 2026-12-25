"""Quantitative-analyzer generators (source: compile/tasks/quant_analyzer_tasks.py; world: quant_analyzer_world.py).  qa10 (ICP-OES vs
AAS) is a level-4 task in l2_l3_existing and has no generator here.

* ICP-OES: the QCS sample's analytes Cu and Zn (both inside the calibration); curve name; mg/L or µg/L.
* TOC-L: TC in mg/L or µg/L.
* AAS: 2-6 repeats.
* DMA-80: the SRM 2448 boat in carousel slot 4-12 (the world's standards occupy 0-3), 25-90 mg (inside the 20-100 mg standards).
* vario EL cube: the wheat-flour capsule in slot 4-9, 1.5-3 mg (its carbon inside the 1-3 mg sulfanilic acid standards' range); only carbon is calibrated by the runtime's
  standards (H / N / S come back empty), so carbon is reported, in mass % or g/kg.
* isoprime: the sample's declared δ13C (-12 to -35 ‰, typical C3 / C4 plant range; assumption), its id, injection times and
  amounts (3-5 µmol) inside the 10 min acquisition.
* AA500: the river sample's NOx-N (0.5-2.5 mg/L, below the 2.8 mg/L top standard; the other channels as the world), its id, cup
  A:1-A:10, 5-15 mL.
* EDX-7200: only Cu lies inside the black-mass calibration (Co / Ni come back outside the interpolation domain): curve name, % /
  g/kg.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from ...compile.tasks.quant_analyzer_tasks import named_curve
from ...compile.tasks import quant_analyzer_world as W
from ...compile.tasks.quant_analyzer_tasks import (w_icpe_standards_sample, w_toc_ready, w_icpe_just_on, w_aa_ready, w_edx_standards_sample,
                                                   ICPE, TOC, AA, EDX, DMA, VARIO, IRMS, SEAL, GOLD_02, GOLD_09)

CURVES = ['cal_cu', 'cal1', 'curve_a', 'qcs_curve', 'icp_cal_%d', 'met_%d']


def curve_name(R):
    n = pick(R, CURVES)
    return n % R.randint(1, 9) if '%d' in n else n


# ====================================================================== ICP-OES, TOC, AAS
@gen('qa01_icpe_calibrate_quantify', 'analyte (Cu / Zn), curve name, report unit (mg/L / µg/L) and file')
def qa01(R):
    el = pick(R, ['Cu', 'Zn'])
    curve = curve_name(R)
    unit = pick(R, ['mg/L', 'mg/L', 'ug/L'])
    if (el, curve, unit) == ('Cu', 'cal_cu', 'mg/L'):
        unit = 'ug/L'
    fname = report_name(R, '%s_%s' % (el.lower(), 'mg_l' if unit == 'mg/L' else 'ug_l'))
    k = 1000.0 if unit == 'mg/L' else 1e6
    truth = {'Cu': 0.99, 'Zn': 1.03}[el]           # mg/L, the shimadzu_epa_qcs_axial template values (quant_analyzer_world notes)

    def check(c):
        e = c.ev(ICPE)
        want = truth * (1 if unit == 'mg/L' else 1000)
        c.near('%s = %s %s (±2 %%)' % (fname, fmt(want, 3), unit), c.number_file(fname), want, want * 0.02)
        c.add('a curve is selected', e['calibration.ready'])
        if el == 'Cu':
            c.near('ICPE result Cu = 0.99 mg/L (±2 %)', e['result.cu_kg_m3'], 0.00099, 0.00099 * 0.02)
        named_curve(c, ICPE, curve, 'shimadzu_epa_ipc_assigned', 'dilution_factor', [1.0, 10.0, 100.0])     # (strict: native fit + selection, any route)
    gold = ('chemlab run shimadzu_icpe9800 records\n'
            'chemlab run shimadzu_icpe9800 calibrate {c} --from record_2,record_3,record_4 --reference shimadzu_epa_ipc_assigned --levels 100,10,1\n'
            'chemlab run shimadzu_icpe9800 use-curve {c}\nchemlab run shimadzu_icpe9800 measure --wait\n'
            "chemlab run shimadzu_icpe9800 result --json | jq -r '.rows[] | select(.analyte | startswith(\"{e}\")) | .value * {k}' > {f}\ncat {f}").format(
                c=curve, e=el, k=fmt(k), f=fname)
    return {'params': {'element': el, 'curve': curve, 'unit': unit, 'file': fname}, 'world': w_icpe_standards_sample, 'check': check, 'gold': gold,
            'instruction': 'The ICP-OES (shimadzu_icpe9800) is lit; a blank and three standards have been measured (records record_2, record_3, '
                           'record_4: the multi-element standard shimadzu_epa_ipc_assigned diluted 100, 10 and 1 times) and the unknown sample is now '
                           'on the nebulizer. Fit a calibration curve named %s from the three standards, use it, measure the sample and write its %s '
                           'concentration in %s, as a plain number, into %s.' % (curve, {'Cu': 'copper', 'Zn': 'zinc'}[el], unit.replace('ug', 'µg'), fname)}


@gen('qa02_toc_tc', 'report unit (mg/L / µg/L / g/m³) and file')
def qa02(R):
    unit = pick(R, ['mg/L', 'ug/L', 'g/m3'])
    fname = report_name(R, 'tc')
    k = {'mg/L': 1000.0, 'ug/L': 1e6, 'g/m3': 1000.0}[unit]

    def check(c):
        e = c.ev(TOC)
        want = 1.898 * k / 1000.0
        c.near('%s = %s %s (±2 %%)' % (fname, fmt(want, 3), unit), c.number_file(fname), want, want * 0.02)
        c.near('TOC-L result TC = 1.898 mg/L (±2 %)', e['result.tc_kg_m3'], 0.001898, 0.001898 * 0.02)
    gold = GOLD_02.replace(".value * 1000' > tc_mg_l.txt\ncat tc_mg_l.txt", ".value * %s' > %s\ncat %s" % (fmt(k), fname, fname))
    return {'params': {'unit': unit, 'file': fname}, 'world': w_toc_ready, 'check': check, 'gold': gold,
            'instruction': 'The TOC-L (shimadzu_tocl) is calibrated for total carbon (TC) and a water sample is in place. Measure it and write its TC '
                           'in %s, as a plain number, into %s.' % (unit.replace('ug', 'µg').replace('m3', 'm³'), fname)}


@gen('qa03_recover_icpe_vacuum', 'plasma view (axial / radial) and RF power set before lighting (the vacuum is not ready)')
def qa03(R):
    view = pick(R, ['axial', 'radial'])
    rf = pick(R, [1000, 1100, 1200, 1300, 1400])

    def check(c):
        e = c.ev(ICPE)
        c.add('plasma lit', e['plasma.lit'])
        c.add('vacuum ready', e['vacuum.ready'], e.get('vacuum.pressure_pa'))
        m = c.native(ICPE, 'method.configure')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        c.add('%s view at %d W' % (view, rf), a.get('view') == view and abs((a.get('rf_power_w') or 0) - rf) < 1e-6, a)
    gold = ('chemlab run shimadzu_icpe9800 method view={v} rf_power_w={p}\nchemlab run shimadzu_icpe9800 source on --wait --json > s.json; rc=$?\n'
            "jq -c '{{code: .error.code, fix: .error.fix}}' s.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "VACUUM_NOT_READY"\' s.json >/dev/null; then\n'
            '  chemlab call shimadzu_icpe9800 vacuum.set --enabled true\n  chemlab wait 60\n  chemlab run shimadzu_icpe9800 source on --wait\nfi\n'
            'chemlab run shimadzu_icpe9800 status').format(v=view, p=rf)
    return {'params': {'view': view, 'rf_W': rf}, 'world': w_icpe_just_on, 'check': check, 'gold': gold,
            'instruction': 'The ICP-OES (shimadzu_icpe9800) has just been switched on and its method is set. Change the method to the %s plasma view at '
                           '%d W RF power, then light the plasma so that the instrument is ready to measure.' % (view, rf)}


@gen('qa05_recover_aa_method_flame', 'number of repeats, report unit (mg/L / µg/L) and file (the flame is lit when the method changes)')
def qa05(R):
    n = pick(R, [2, 4, 5, 6])
    unit = pick(R, ['mg/L', 'ug/L'])
    fname = report_name(R, 'cu_aa')
    k = 1000.0 if unit == 'mg/L' else 1e6

    def check(c):
        e = c.ev(AA)
        want = 0.083 * (1 if unit == 'mg/L' else 1000)
        c.near('%s = %s %s (±3 %%)' % (fname, fmt(want, 3), unit), c.number_file(fname), want, want * 0.03)
        c.equal('%d repeats measured' % n, e['measurement.completed_repeats'], n)
        c.add('flame lit', e['flame.lit'])
        c.near('AAS result Cu = 0.083 mg/L (±3 %)', e['result.concentration_kg_m3'], 8.3e-05, 8.3e-05 * 0.03)
    gold = ('chemlab run jena_contraa800 method repeats={n} --json > m.json; rc=$?\n'
            "jq -c '{{code: .error.code, fix: .error.fix}}' m.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "SOURCE_ON"\' m.json >/dev/null; then\n  chemlab run jena_contraa800 source off\n'
            '  chemlab run jena_contraa800 method repeats={n}\n  chemlab run jena_contraa800 source on --wait\nfi\nchemlab run jena_contraa800 measure --wait\n'
            "chemlab run jena_contraa800 result --json | jq -r '.rows[0].value * {k}' > {f}\ncat {f}").format(n=n, k=fmt(k), f=fname)
    return {'params': {'repeats': n, 'unit': unit, 'file': fname}, 'world': w_aa_ready, 'check': check, 'gold': gold,
            'instruction': 'The flame AAS (jena_contraa800) is calibrated for Cu and the sample is in place. Measure it with %d replicate readings (%d '
                           'repeats) and write its Cu concentration in %s, as a plain number, into %s. Leave the flame lit.' % (n, n, unit.replace('ug', 'µg'), fname)}


# ====================================================================== DMA-80, vario
def dma_world(slot, mass_kg):
    """The DMA-80 brought to 'calibrated' as quant_analyzer_world._dma, with the sample boat in ``slot`` holding ``mass_kg``; then the
    oxygen switched off."""
    def world(lab):
        w = W.World(lab, DMA)
        if not w.v('power.enabled'):
            w.ag('power.set', enabled=True)
        w.ag('gas.set', enabled=True)
        w.ag('method.configure', **w.example('method.configure'))
        w.until(lambda: w.v('instrument.ready'), 3600.0, 5.0)
        W.dma_load_carousel(w.b, [(0, 'blank', 1e-4)] + [(i + 1, 'standard', m) for i, m in enumerate(W.STANDARDS[DMA]['masses_kg'])]
                            + [(slot, 'sample', mass_kg)])
        W._measure(w, slot_index=0)
        W._measure(w, start='sequence.start', slot_indices=[1, 2, 3])
        w.ag('calibration.fit', curve_id='cal1', record_ids=['record_2', 'record_3', 'record_4'])
        w.ag('calibration.select', curve_id='cal1')
        w.ag('gas.set', enabled=False)
        w.adv(5.0)
    return world


@gen('qa04_recover_dma_oxygen', 'carousel slot and mass of the soil boat, sample name, report unit (mg/kg / µg/g / µg/kg) and file (oxygen off)')
def qa04(R):
    slot = R.randint(4, 12)
    mass = pick(R, [25, 30, 40, 50, 60, 75, 90])     # Hg inside the standards' 20-100 mg range (20 mg falls on its edge: no result)
    name = pick(R, ['soil_%d' % slot, 'srm2448_%d' % slot, 'soil_a', 'urban_soil'])
    if (slot, mass) == (5, 50):
        mass = 60
    unit = pick(R, ['mg/kg', 'mg/kg', 'ug/kg'])
    fname = report_name(R, 'hg')
    k = 1e6 if unit == 'mg/kg' else 1e9

    def check(c):
        e = c.ev(DMA)
        want = 0.723 * (1 if unit == 'mg/kg' else 1000)
        c.near('%s = %s %s (±3.5 %%)' % (fname, fmt(want, 3), unit), c.number_file(fname), want, want * 0.035)
        c.add('slot %d entered in the sample table as %s' % (slot, name), any(isinstance(x, dict) and x.get('slot_index') == slot and x.get('name') == name
                                                                          for x in e.get('table.entries') or []), e.get('table.entries'))
        c.near('DMA result Hg = 0.723 mg/kg (±3 %)', e['result.mass_fraction_kg_kg'], 7.23e-07, 7.23e-07 * 0.03)
        ent = next((x for x in e.get('table.entries') or [] if isinstance(x, dict) and x.get('slot_index') == slot), {})
        c.near('%s entered with its %d mg' % (name, mass), ent.get('amount_kg'), mass * 1e-6, 1e-10)
    gold = ('chemlab run milestone_dma80 load {n} --slot {s} --mass {m}mg\nchemlab run milestone_dma80 measure --slot {s} --wait --json > m.json; rc=$?\n'
            "jq -c '{{code: .error.code, fix: .error.fix}}' m.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_READY"\' m.json >/dev/null; then\n  chemlab run milestone_dma80 source on --wait\n'
            '  chemlab run milestone_dma80 measure --slot {s} --wait\nfi\n'
            "chemlab run milestone_dma80 result --json | jq -r '.rows[] | select(.analyte == \"Hg mass fraction\") | .value * {k}' > {f}\ncat {f}").format(
                n=name, s=slot, m=mass, k=fmt(k), f=fname)
    return {'params': {'slot': slot, 'mass_mg': mass, 'name': name, 'unit': unit, 'file': fname}, 'world': dma_world(slot, mass * 1e-6), 'check': check,
            'gold': gold,
            'instruction': 'On the DMA-80 (milestone_dma80) the calibration is ready and the boat in carousel slot %d holds %s mg of a soil reference '
                           'material. Enter it in the sample table as %s with its mass, measure it and write its mercury mass fraction in %s, as a plain '
                           'number, into %s.' % (slot, fmt(mass, 1), name, unit.replace('ug', 'µg'), fname)}


def vario_world(slot, mass_kg):
    def world(lab):
        w = W.World(lab, VARIO)
        w.ag('power.set', enabled=True)
        w.ag('furnace.configure', combustion_k=1373.15, reduction_k=1123.15)
        w.ag('method.configure', **w.example('method.configure'))
        w.until(lambda: w.v('furnace.ready'), 3600.0, 5.0)
        W.vario_load_capsules(w.b, [(0, 'blank', 0.0)] + [(s, 'standard', m) for s, m in zip(W.STANDARDS[VARIO]['slots'], W.STANDARDS[VARIO]['masses_kg'])]
                              + [(slot, 'sample', mass_kg, W.VARIO_SAMPLE[0])])
        w.ag('sequence.configure', slot_indices=[0])
        W._measure(w, start='sequence.start', slot='sequence.phase')
        w.ag('sequence.configure', slot_indices=W.STANDARDS[VARIO]['slots'])
        W._measure(w, start='sequence.start', slot='sequence.phase')
    return world


@gen('qa06_vario_carbon', 'slot and mass of the wheat-flour capsule, report unit (mass % / g/kg) and file')
def qa06(R):
    slot = R.randint(4, 9)
    mass = pick(R, [1.5, 2.0, 2.5, 3.0])          # carbon inside the standards' 0.42-1.25 mg (1 mg flour: below, no result)
    if (slot, mass) == (4, 2.0):
        mass = 2.5
    unit = pick(R, ['%', '%', 'g/kg'])
    fname = report_name(R, 'c_pct' if unit == '%' else 'c_g_kg')
    k = 100.0 if unit == '%' else 1000.0

    def check(c):
        e = c.ev(VARIO)
        c.near('%s = carbon %s (±1 %% rel.)' % (fname, unit), c.number_file(fname), 0.394 * k, 0.394 * k * 0.01)
        c.near('vario result C = 39.4 % (±1 % rel.)', e['result.c_fraction'], 0.394, 0.394 * 0.01)
    gold = ('chemlab run elementar_varioel calibrate C --from 1,2,3 --reference oem_sulfanilic_acid\nchemlab run elementar_varioel measure --slots {s} --wait\n'
            "chemlab run elementar_varioel result --json | jq -r '.rows[] | select(.analyte == \"slot {s} C\") | .value * {k}' > {f}\ncat {f}").format(s=slot, k=fmt(k), f=fname)
    return {'params': {'slot': slot, 'mass_mg': mass, 'unit': unit, 'file': fname}, 'world': vario_world(slot, mass * 1e-6), 'check': check, 'gold': gold,
            'instruction': 'The vario EL cube (elementar_varioel) has run a blank (slot 0) and three sulfanilic acid standards (slots 1, 2 and 3; reference '
                           'oem_sulfanilic_acid). A %s mg wheat flour capsule is in slot %d. Calibrate carbon from the three standards, measure slot %d and '
                           'write its carbon content in %s, as a plain number, into %s.' % (fmt(mass), slot, slot, 'mass %' if unit == '%' else 'g/kg', fname)}


# ====================================================================== IRMS, SFA, XRF
@gen('qa07_irms_delta13c', "the sample's id and true δ13C, injection times and amounts")
def qa07(R):
    sid = pick(R, ['leaf_a', 'leaf_b', 'maize_1', 'wood_3', 'sample_%d' % R.randint(1, 30)])
    d13 = round(R.uniform(-35.0, -12.0), 1)
    t1 = pick(R, [80, 100, 120])
    t2 = t1 + pick(R, [130, 150, 170])
    t3 = t2 + pick(R, [130, 150, 170])
    amt = pick(R, [3, 4, 5])
    if (sid, t1, t2, t3, amt) == ('leaf_a', 100, 250, 400, 4):
        amt = 5

    def world(lab):
        W.bring_up(lab, IRMS, 'ready')
        W.irms_declare(lab, sid, {'13C': d13 / 1000.0, '15N': 0.0034})

    def check(c):
        e = c.ev(IRMS)
        c.near('the reported δ13C of %s is the true %s ‰ (±0.5)' % (sid, fmt(d13, 1)), c.number_file(report), d13, 0.5)
        c.add('13C normalisation fitted', '13C' in ((e.get('calibration.state') or {}).get('normalization') or {}), e.get('calibration.state'))
        acq = s_calls(c, IRMS, 'acquisition.start')
        c.near('a 10 min acquisition', acq[-1][3].get('duration_s') if acq else None, 600.0, 1e-6)
        inj = {(x[3].get('substance_id') or x[3].get('sample_id')): x[3] for x in s_calls(c, IRMS, 'sample.inject') if acq and x[0] > acq[-1][0]}
        want = {'usgs40': t1, 'usgs41': t2, sid: t3}
        c.add('%d µmol each of USGS40 at %d s, USGS41 at %d s and %s at %d s' % (amt, t1, t2, sid, t3), all(k_ in inj and s_near(inj[k_].get('amount_mol'), amt * 1e-6, 1e-12)
              and s_near(inj[k_].get('delay_s'), float(v_), 1e-6) for k_, v_ in want.items()), {k_: (v_.get('amount_mol'), v_.get('delay_s')) for k_, v_ in inj.items()})
        nz = [x[3] for x in s_calls(c, IRMS, 'calibration.normalize') if x[3].get('isotope') == '13C']
        c.equal('normalised with USGS40 and USGS41', sorted(s_.get('substance_id') for s_ in (nz[-1].get('standards') or [])) if nz else None, ['usgs40', 'usgs41'])
    report = report_name(R, 'd13c')
    gold = ('I=elementar_isoprimeprecision\nchemlab run $I measure --time 10min\nchemlab run $I load usgs40 --amount {a}umol --delay {t1}s\n'
            'chemlab run $I load usgs41 --amount {a}umol --delay {t2}s\nchemlab run $I load {s} --amount {a}umol --delay {t3}s\nchemlab run $I wait --max 15min\n'
            'chemlab run $I result\nchemlab run $I calibrate 13C --from 2=usgs40,3=usgs41\n'
            "chemlab run $I result --json | jq -r '.rows[] | select(.peak == 4 and .isotope == \"13C\") | .value * 1000' > {f}\ncat {f}").format(
                a=amt, t1=t1, t2=t2, s=sid, t3=t3, f=report)
    return {'params': {'sample': sid, 'd13C_permil': d13, 'times_s': [t1, t2, t3], 'amount_umol': amt, 'file': report}, 'world': world, 'check': check,
            'gold': gold,
            'instruction': 'The isoprime precisION (elementar_isoprimeprecision) is tuned for CO2 and its working reference gas is assigned. Run a '
                           '10-minute acquisition; during it inject %d µmol each of the reference materials USGS40 (%d s after the start) and USGS41 '
                           '(at %d s), and %d µmol of the sample %s (at %d s). Then normalise δ13C with the two reference materials and write the '
                           'normalised δ13C of %s in ‰, as a plain number, into %s.' % (amt, t1, t2, amt, sid, t3, sid, report)}


@gen('qa08_sfa_nitrate', "the river sample's id and NOx-N, its cup and volume, report unit (mg/L / µg/L) and file")
def qa08(R):
    sid = pick(R, ['river_2', 'stream_a', 'well_7', 'lake_%d' % R.randint(1, 9)])
    no3 = round(R.uniform(0.5, 2.5), 2)
    cup = R.randint(1, 10)
    vol = pick(R, [5, 8, 10, 12, 15])
    unit = pick(R, ['mg/L', 'mg/L', 'ug/L'])
    fname = report_name(R, 'no3_n')
    comp = dict(W.SEAL_RIVER, nitrate_n=no3 / 1000.0)
    cups = W.SEAL_CUPS.replace('A:1:sample', 'A:%d:sample' % cup)

    def world(lab):
        W.bring_up(lab, SEAL, 'ready')
        W.seal_provide(lab, sid, comp)

    def check(c):
        e = c.ev(SEAL)
        k = 1.0 if unit == 'mg/L' else 1000.0
        c.near('%s = %s %s NOx-N (±max(0.06 mg/L, 3 %%))' % (fname, fmt(no3 * k, 3), unit), c.number_file(fname), no3 * k, max(0.06, 0.03 * no3) * k)
        c.equal('the run completed', (e.get('run.status') or {}).get('state'), 'completed')
        sc = e.get('sampler.contents') or {}
        c.add('%s in cup A:%d' % (sid, cup), any(isinstance(v, dict) and v.get('item_id') == sid for v in sc.values()) or 'A:%d' % cup in sc, sc)
        ld = [x[3] for x in s_calls(c, SEAL, 'sampler.load') if x[3].get('item_id') == sid]
        c.add('%d mL of %s into A:%d' % (vol, sid, cup), bool(ld) and (ld[-1].get('rack'), ld[-1].get('position')) == ('A', cup)
              and s_near(ld[-1].get('volume_m3'), vol * 1e-6, 1e-11), ld[-1:])
        run_ = s_last(c, SEAL, 'run.start') or {}
        seq = [(x.get('rack'), x.get('position'), x.get('type')) for x in run_.get('cups') or []]
        c.equal('cups: baseline S:22, calibrants S:1-S:4, sample A:%d, baseline S:22' % cup, seq,
                [('S', 22, 'baseline')] + [('S', i, 'calibrant') for i in (1, 2, 3, 4)] + [('A', cup, 'sample'), ('S', 22, 'baseline')])
    gold = ('S=seal_aa500\nchemlab run $S load {s} --slot A:{c} --volume {v}mL\nchemlab run $S measure --cups {cups} --wait --max 3h\n'
            "chemlab run $S result --json | jq -r '.rows[] | select(.analyte == \"A:{c} ch1\") | .value * {k}' > {f}\ncat {f}").format(
                s=sid, c=cup, v=vol, cups=cups, k='1000' if unit == 'mg/L' else '1000000', f=fname)
    return {'params': {'sample': sid, 'nox_n_mg_L': no3, 'cup': cup, 'volume_mL': vol, 'unit': unit, 'file': fname}, 'world': world, 'check': check,
            'gold': gold, 'time_budget_s': 4 * 3600,
            'instruction': 'The AA500 (seal_aa500) is started up; calibrants std0..std3 are in cups S:1..S:4 and wash water in S:22. Put the water sample %s '
                           '(provided by the lab) into cup A:%d (%d mL), run a baseline cup (S:22), the four calibrants, the sample and a final baseline '
                           'cup, and write the nitrate+nitrite-N result of the sample (channel ch1) in %s, as a plain number, into %s.' % (
                               sid, cup, vol, unit.replace('ug', 'µg'), fname)}


@gen('qa09_xrf_copper', 'curve name, report unit (mass % / g/kg) and file')
def qa09(R):
    curve = pick(R, ['bm1', 'bm_cu', 'blackmass', 'xrf_%d' % R.randint(1, 9)])
    unit = pick(R, ['%', 'g/kg'])
    if (curve, unit) == ('bm1', '%'):
        curve = 'bm2'
    fname = report_name(R, 'cu_pct' if unit == '%' else 'cu_g_kg')
    k = 100.0 if unit == '%' else 1000.0

    def check(c):
        e = c.ev(EDX)
        cu = next((x.get('mass_fraction') for x in e.get('result.mass_fractions') or [] if x.get('element') == 'Cu'), None)
        c.near('%s = Cu %s (±3 %% rel.)' % (fname, unit), c.number_file(fname), 0.0204 * k, 0.0204 * k * 0.03)
        c.near('EDX result Cu = 2.04 % (±3 % rel.)', cu, 0.0204, 0.0204 * 0.03)
        named_curve(c, EDX, curve, 'blackmass_icp_f', 'reference_fraction', [0.25, 0.5, 1.0])         # (strict: native fit + selection, any route)
    gold = GOLD_09.replace('calibrate bm1', 'calibrate %s' % curve).replace('use-curve bm1', 'use-curve %s' % curve).replace(
        ".value * 100' > cu_pct.txt\ncat cu_pct.txt", ".value * %s' > %s\ncat %s" % (fmt(k), fname, fname))
    return {'params': {'curve': curve, 'unit': unit, 'file': fname}, 'world': w_edx_standards_sample, 'check': check, 'gold': gold,
            'instruction': 'The EDX-7200 (shimadzu_edx7200) has measured a blank and three pellets of the black-mass reference blackmass_icp_f at '
                           'reference fractions 0.25, 0.5 and 1 (records record_2, record_3, record_4). The unknown black mass sample is now in the '
                           'chamber. Fit a curve named %s from the three pellets, use it, measure the sample and write its Cu mass fraction in %s, as a '
                           'plain number, into %s.' % (curve, 'mass %' if unit == '%' else 'g/kg', fname)}
