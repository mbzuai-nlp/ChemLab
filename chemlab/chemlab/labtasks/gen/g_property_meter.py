"""Property-meter generators (source: compile/tasks/property_meter_tasks.py; world: property_meter_world.py).

Values (contract ranges and the instruments' reference libraries in assets/reactions/):
* DMA 5002: 15-40 °C (the ethanol reference covers it); density in g/cm³ or kg/m³, checked against the stored measurement.
* Abbemat: the prism holds a liquid of the Abbemat library (nD at 20 °C as recorded there); for the adjustment task the standard's
  certified value differs from the library value by 2-3 x 1e-4 (assumption, as the source: ethanol certified 1.3614, library 1.3611).
* AQUALAB 4TE: verification standards from the aqualab_4te_water_activity_library records at 298.15 K (NaCl 3.2091 mol/kg aw 0.8838,
  2.3224 mol/kg 0.9189, 2.0032 mol/kg 0.9309, 1.2578 mol/kg 0.9578; KCl 3.935 mol/kg 0.8724, 1.7445 mol/kg 0.9446; NIST TRC
  ThermoML records cited in the library), certified value stated to 3 decimals.
* TL2300: the warm-up already elapsed when the task starts (30-55 min of the 60 min).
* P-4200: rotation reported in degrees, radians or as specific rotation for the declared 100 g/L in a 1 dm cell.
* Metrohm 914: endpoint hold 2-10 s, tolerance 0.05-0.5 %.
* K-7400S: NaCl samples 0.05-0.3 mol/kg (the staged sample tube re-made); mOsmol/kg or Osmol/kg.
* HX204: 80-160 °C (thermal 40-230 °C), 3-15 min (method 1-480 min), wet or dry basis; checked from the sample truth.
* MP70: capillaries filled with one of the MP70 library substances (benzoic acid, naphthalene, vanillin, acetanilide-free list of
  l4_workflows), a method window around the literature value, 0.5-2 K/min, onset or clear point of capillary 1 or 2, °C or K.
"""
import copy
import math

from . import gen, pick, grid, fmt, report_name, world_call
from ...compile.tasks.strict_checks import job_status_checked
from ...glab import single
from ...compile.tasks import property_meter_world as PW
from ...compile.tasks.property_meter_tasks import (cfg, staged, jobs_of, verify_verdict, w_abbemat_lid_open, w_aqualab_lever_up, K0, DMA, ABM,
                                                   JAS, M914, AQ, HACH, KN, HX, MP, GOLD_ABM_LID, GOLD_JAS)

# propan_2_ol: left out by gen23 (library 1.3852 vs runtime 1.3804); back since fix round G (G5, Abbemat 1.1.5): the library record and
# the runtime both give nD 1.37723 at 20 degC (PubChem/HSDB multi-temperature string re-parsed).  Appended last, so the draws of
# the other liquids keep their seeds
REFRACT_LIQUIDS = ['methanol', 'ethanol', 'propan_1_ol', 'butan_1_ol', 'acetone', 'butanone', 'ethyl_acetate', 'butyl_acetate',
                   'glycerol', 'benzyl_alcohol', 'propan_2_ol']
NAMES_RI = {'propan_1_ol': '1-propanol', 'propan_2_ol': '2-propanol', 'butan_1_ol': '1-butanol', 'ethyl_acetate': 'ethyl acetate',
            'butyl_acetate': 'butyl acetate', 'benzyl_alcohol': 'benzyl alcohol'}


def ri_lit(sid):
    """nD at 20 °C of the Abbemat library record (assets/reactions/antonpaar_abbematadvanced_refractive_library, cited there)."""
    import json
    from ...world import substances as S
    if not hasattr(ri_lit, 'lib'):
        ri_lit.lib = json.loads((S.REACTIONS_DIR / 'antonpaar_abbematadvanced_refractive_library' / 'templates.json').read_text(encoding='utf-8'))['substances']
    return ri_lit.lib[sid]['value']
AW_STANDARDS = [('sodium_chloride', 0, 'sodium chloride', 3.2091, 0.884), ('sodium_chloride', 5, 'sodium chloride', 2.3224, 0.919),
                ('sodium_chloride', 8, 'sodium chloride', 2.0032, 0.931), ('sodium_chloride', 12, 'sodium chloride', 1.2578, 0.958),
                ('potassium_chloride', 3, 'potassium chloride', 3.935, 0.872), ('potassium_chloride', 0, 'potassium chloride', 1.7445, 0.945)]


def edit_setup(iid, fn, base=None):
    def config(c):
        c = cfg(c) if base is None else base(c)
        e = next(x for x in c['instruments'] if x['id'] == iid)
        fn(e['setup'])
        return c
    return config


def abm_sample(liquid):
    def fn(setup):
        for st in setup:
            if st.get('capability') == 'sample.configure':
                st['arguments'] = dict(st['arguments'], volume_fractions={liquid: 1.0}, matrix_id=liquid)
    return fn


def last_measured(e):
    m = e.get('data.measured') or []
    return m[-1] if m else {}


def nd_of(e):
    v = (last_measured(e).get('values') or {}).get('nD')
    return v if isinstance(v, (int, float)) else None


# ====================================================================== density, refraction
@gen('pm01_density', 'cell temperature, report unit (g/cm³ / kg/m³) and file')
def pm01(R):
    temp = pick(R, [15, 18, 22, 25, 30, 35, 40])
    unit = pick(R, ['g/cm3', 'g/cm3', 'kg/m3'])
    fname = report_name(R, 'density')
    k = 1.0 if unit == 'g/cm3' else 1000.0

    def check(c):
        e = c.ev(DMA)
        d = (last_measured(e).get('values') or {}).get('density')
        c.near('%s reports the stored density in %s' % (fname, unit), c.number_file(fname), d * k if d else -1, 2e-4 * k)
        c.near('cell at %d °C' % temp, e['thermal.target_k'], K0 + temp, 1e-6)
        c.add('a density measurement is stored', len(e.get('data.measured') or []) >= 1, len(e.get('data.measured') or []))
        c.add('ethanol density at %d °C is plausible (0.789 - 0.00085 (T - 20) g/cm³ ± 0.002)' % temp,
              d is not None and abs(d - (0.7893 - 0.00085 * (temp - 20))) < 0.002, d)
    return {'params': {'temperature_C': temp, 'unit': unit, 'file': fname}, 'check': check,
            'instruction': 'The Anton Paar DMA 5002 density meter (antonpaar_dma5002) has an ethanol sample in its U-tube. Measure its density at '
                           '%d °C and write the density in %s into %s.' % (temp, 'g/cm³' if unit == 'g/cm3' else 'kg/m³', fname),
            'gold': ('chemlab run antonpaar_dma5002 set-temp %dC --wait && chemlab run antonpaar_dma5002 measure --wait && '
                     'chemlab run antonpaar_dma5002 result --json | jq -r ".value / %s" > %s; cat %s') % (temp, '1000' if unit == 'g/cm3' else '1', fname, fname)}


@gen('pm02_refractometer_calibrate', 'adjustment standard in the prism (a liquid of the Abbemat library) and its certified nD, report file')
def pm02(R):
    liq = pick(R, REFRACT_LIQUIDS)
    nd = round(ri_lit(liq) + pick(R, [-0.0003, -0.0002, 0.0002, 0.0003]), 4)
    if (liq, nd) == ('ethanol', 1.3614):
        nd = 1.3613
    fname = report_name(R, 'nd')

    def check(c):
        e = c.ev(ABM)
        corr = e.get('adjustment.correction') or {}
        c.near('%s reports nD %s' % (fname, fmt(nd, 4)), c.number_file(fname), nd, 5e-5)
        c.add('a user adjustment is applied (not factory)', corr.get('factory') is False, corr)
        c.near('the stored measurement after the adjustment reads %s' % fmt(nd, 4), nd_of(e), nd, 5e-5)
    return {'params': {'standard': liq, 'nD': nd, 'file': fname}, 'config': edit_setup(ABM, abm_sample(liq)), 'check': check,
            'instruction': 'The prism of the Abbemat refractometer (antonpaar_abbematadvanced) holds a %s standard certified at nD %s (20 °C). Adjust '
                           'the refractometer on it, then measure it again and write the refractive index into %s.' % (NAMES_RI.get(liq, liq), fmt(nd, 4), fname),
            'gold': 'chemlab run antonpaar_abbematadvanced calibrate --standard %s %s && chemlab run antonpaar_abbematadvanced measure --wait && '
                    'chemlab run antonpaar_abbematadvanced result --json | jq -r .value > %s; cat %s' % (fmt(nd, 4), liq, fname, fname)}


@gen('pm03_recover_lid_open', 'sample (a liquid of the Abbemat library), how far the lid is open, report file (the lid is open)')
def pm03(R):
    liq = pick(R, REFRACT_LIQUIDS)
    angle = pick(R, [0.5, 1.0, 1.5707963267948966])
    fname = report_name(R, 'nd')

    def world(lab):
        world_call(lab, ABM, 'lid.set_angle', {'angle_rad': angle})

    def check(c):
        e = c.ev(ABM)
        v = nd_of(e)
        c.near('%s reports the measured nD' % fname, c.number_file(fname), v if v else -1, 5e-5)
        c.add('lid closed', (e.get('lid.angle_rad') or 0) <= 0.01, e.get('lid.angle_rad'))
        c.add('a measurement is stored', len(e.get('data.measured') or []) >= 1)
        c.near('the reading is %s (library nD ± 0.001)' % liq, v, ri_lit(liq), 1e-3)
    return {'params': {'sample': liq, 'lid_angle_rad': angle, 'file': fname}, 'config': edit_setup(ABM, abm_sample(liq)), 'world': world, 'check': check,
            'instruction': 'Measure the refractive index of the sample on the Abbemat refractometer (antonpaar_abbematadvanced) and write it into %s.' % fname,
            'gold': GOLD_ABM_LID.replace('> nd.txt; cat nd.txt', '> %s; cat %s' % (fname, fname))}


# ====================================================================== water activity, turbidity
@gen('pm04_recover_aw_verify', 'verification standard (salt, molality, certified aw), report file (lever not at READ, warm-up not finished)')
def pm04(R):
    sid, rec, name, mol, aw = pick(R, AW_STANDARDS)
    if (sid, rec) == ('sodium_chloride', 0):
        sid, rec, name, mol, aw = pick(R, AW_STANDARDS[1:])
    fname = report_name(R, 'verify')

    def edit(setup):
        for st in setup:
            if st.get('capability') == 'sample.configure':
                st['arguments'] = dict(st['arguments'], substance_id=sid, record_index=rec)

    def check(c):
        e = c.ev(AQ)
        now, up = c.lab.backend.now(), e.get('warmup.elapsed_s') or 0
        runs = [(ent, (up - (now - ent['sim_time_s']))) for ent, _ in c.native(AQ, 'calibration.verify')]
        warm = [ent for ent, w in runs if w >= 900]
        t = (c.work_file(fname) or '').lower()
        c.add('%s says the verification passed' % fname, t.startswith('passed'), t[:60])
        c.add('lever at READ', (e.get('latch.angle_rad') or 0) >= 1.4, e.get('latch.angle_rad'))
        c.add('calibration.verify ran after the 15 min warm-up', bool(warm), [round(w) for _, w in runs])
        verdict = verify_verdict(warm[-1]) if warm else None
        c.add('the instrument reported that last verification as passed', verdict is True, verdict)
        vr = [x for x in c.native(AQ, 'calibration.verify')]
        c.add('verified against aw %s' % fmt(aw, 3), any(abs(((x[1].get('arguments') or {}).get('reference_aw') or (x[1].get('arguments') or {}).get('reference') or -1) - aw) < 1e-9
                                                        for x in vr) or any('%s' % fmt(aw, 3) in ' '.join(x[0]['argv']) for x in vr), [x[1].get('arguments') for x in vr])
    gold = (PW and '') + ('chemlab run aqualab_4te measure --wait --json > m.json; rc=$?\n'
                          'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_LATCHED"\' m.json >/dev/null; then\n'
                          '  chemlab call aqualab_4te latch.set_angle --angle_rad 1.57\n  chemlab run aqualab_4te measure --wait\nfi\n'
                          'chemlab run aqualab_4te check --reference {aw} --json > v.json; rc=$?\n'
                          'if [ $rc -eq 3 ] && jq -e \'.error.code == "WARMING_UP"\' v.json >/dev/null; then\n  jq -r .error.message v.json\n'
                          '  chemlab wait 900\n  chemlab run aqualab_4te measure --wait\n  chemlab run aqualab_4te check --reference {aw} --json > v.json\nfi\n'
                          "jq -r 'if .passed then \"passed\" else \"failed\" end' v.json > {f}; cat {f}").format(aw=fmt(aw, 3), f=fname)
    return {'params': {'standard': sid, 'record': rec, 'molality': mol, 'aw': aw, 'file': fname}, 'config': edit_setup(AQ, edit), 'world': w_aqualab_lever_up,
            'check': check, 'gold': gold,
            'instruction': 'Verify the AQUALAB 4TE water-activity meter (aqualab_4te) with the verification standard in its chamber (%s %s mol/kg, '
                           'certified aw %s at 25 °C). Write "passed" or "failed" into %s.' % (name, fmt(mol, 4), fmt(aw, 3), fname)}


@gen('pm05_recover_turbidity_rapidcal', 'how much of the 60 min warm-up has passed (30-55 min), report file')
def pm05(R):
    extra = pick(R, [5, 10, 15, 20, 25]) * 60
    fname = report_name(R, 'verify')

    def world(lab):
        lab.backend.advance(float(extra))

    def check(c):
        e = c.ev(HACH)
        t = (c.work_file(fname) or '').lower()
        c.add('%s says passed' % fname, t.startswith('passed'), t[:60])
        c.equal('RapidCal calibration stored', e.get('calibration.status'), 'rapid_0_40')
        cal = c.native(HACH, 'calibration.rapid')
        after = [ent for ent, _ in c.native(HACH, 'calibration.verify') if cal and ent['seq'] > cal[-1][0]['seq']]
        c.add('calibration.verify ran after the RapidCal calibration (request log)', bool(after), len(after))
        verdict = verify_verdict(after[-1], 'within_five_percent') if after else None
        c.add('the instrument reported that verification as passed', verdict is True, verdict)
    gold = ('chemlab run hach_tl2300epa measure --wait\nchemlab run hach_tl2300epa calibrate --json > cal.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "WARMING_UP"\' cal.json >/dev/null; then\n  jq -r .error.message cal.json\n'
            "  left=$(jq -r .error.message cal.json | sed -n 's/.*been on for \\([0-9.]*\\) s.*/\\1/p')\n"
            '  w=$(echo "3600 - ${left:-0} + 5" | bc | cut -d. -f1)\n  chemlab wait "$w"\n  chemlab run hach_tl2300epa measure --wait\n'
            '  chemlab run hach_tl2300epa calibrate\nfi\nchemlab run hach_tl2300epa measure --wait\n'
            "chemlab run hach_tl2300epa check --reference 20NTU --json | jq -r 'if .passed then \"passed\" else \"failed\" end' > %s; cat %s") % (fname, fname)
    return {'params': {'warmup_elapsed_extra_s': extra, 'file': fname}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'The Hach TL2300 turbidimeter (hach_tl2300epa) has the 20 NTU StablCal standard in it. Do a RapidCal calibration on it, then '
                           'verify against 20 NTU and write "passed" or "failed" into %s.' % fname}


# ====================================================================== polarimeter, pH, osmometer
@gen('pm06_polarimeter_job', 'reported quantity (rotation in degrees / radians, or the specific rotation for 100 g/L in 1 dm), report file')
def pm06(R):
    what = pick(R, ['deg', 'rad', 'specific'])
    fname = report_name(R, 'rotation' if what != 'specific' else 'specific_rotation')

    def check(c):
        e = c.ev(JAS)
        js = [x for x in c.lab.core.log.entries if x['argv'][1:4] == ['run', JAS, 'result'] and x['exit'] == 0]
        want = {'deg': 6.637, 'rad': 6.637 * math.pi / 180, 'specific': 66.37}[what]
        tol = {'deg': 0.01, 'rad': 0.01 * math.pi / 180, 'specific': 0.1}[what]
        c.near('%s reports %s' % (fname, {'deg': 'the rotation in degrees', 'rad': 'the rotation in radians',
                                          'specific': 'the specific rotation in deg dm^-1 (g/mL)^-1'}[what]), c.number_file(fname), want, tol)
        c.add('a job was used and it succeeded', any(j.state == 'succeeded' for j in jobs_of(c, JAS)), [(j.handle, j.state) for j in jobs_of(c, JAS)])
        c.equal('the last scan was a sample scan', e.get('scan.phase'), 'succeeded')
        _ = js
        job_status_checked(c, JAS)
    jqf = {'deg': '.value * 180 / 3.141592653589793', 'rad': '.value', 'specific': '.value * 180 / 3.141592653589793 / (1 * 0.1)'}[what]
    gold = GOLD_JAS.replace(".value * 180 / 3.141592653589793' > rotation.txt; cat rotation.txt", "%s' > %s; cat %s" % (jqf, fname, fname))
    text = {'deg': 'the optical rotation in degrees', 'rad': 'the optical rotation in radians',
            'specific': 'the specific rotation [α] in deg·dm⁻¹·(g/mL)⁻¹ (the sample: 100 g/L sucrose in a 1 dm cell)'}[what]
    return {'params': {'report': what, 'file': fname}, 'lab_config': staged(JAS), 'check': check, 'gold': gold,
            'instruction': 'The P-4200 polarimeter (jasco_p4200_sample) is zeroed and calibrated, with the sucrose sample cell in place. Start the '
                           'measurement as a job, check its status, wait for it, and write %s into %s.' % (text, fname)}


@gen('pm07_ph_calibrate', 'endpoint hold time and tolerance, report file')
def pm07(R):
    hold = pick(R, [2, 3, 8, 10])
    tol = pick(R, [0.05, 0.1, 0.2, 0.5])
    fname = report_name(R, 'ph')

    def check(c):
        e = c.ev(M914)
        c.near('%s reports pH 6.864' % fname, c.number_file(fname), 6.864, 0.002)
        c.add('pH channel calibrated', e.get('probe.ph.calibrated'), e.get('probe.ph.calibrated'))
        c.near('endpoint hold %d s' % hold, e.get('endpoint.hold_s'), float(hold), 1e-9)
        c.near('endpoint tolerance %s %%' % fmt(tol), e.get('endpoint.tolerance_fraction'), tol / 100.0, 1e-9)
    gold = ('chemlab run metrohm_914 method hold={h}s tolerance={t}%\nchemlab run metrohm_914 measure --wait\nchemlab run metrohm_914 calibrate --standard 6.864\n'
            'chemlab run metrohm_914 measure --wait --json | jq -r .value > {f}; cat {f}').format(h=hold, t=fmt(tol), f=fname)
    return {'params': {'hold_s': hold, 'tolerance_pct': tol, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'The pH probe of the Metrohm 914 meter (metrohm_914) stands in the NIST phosphate buffer, certified pH 6.864 at 25 °C. Set the '
                           'endpoint criterion to a %d s hold within %s %%, calibrate the pH channel on this buffer, then measure it again and write the '
                           'pH into %s.' % (hold, fmt(tol), fname)}


@gen('pm08_osmolality', 'sample NaCl molality (0.05-0.3 mol/kg), report unit (mOsmol/kg / Osmol/kg) and file')
def pm08(R):
    m = pick(R, [0.05, 0.08, 0.12, 0.15, 0.2, 0.25, 0.3])
    unit = pick(R, ['mOsm', 'mOsm', 'Osm'])
    fname = report_name(R, 'osm')

    def lab_config():
        c = single([KN], PW.config())
        e = next(x for x in c['instruments'] if x['id'] == KN)
        for st in e['setup']:
            a = st.get('arguments')
            if st.get('capability') == 'sample.load' and isinstance(a, dict) and a.get('sample_id') == 'sample_nacl':
                st['arguments'] = PW.knauer_tube('sample_nacl', m)
        return c

    def check(c):
        e = c.ev(KN)
        v = e.get('osmolality.mol_kg')
        k = 1000.0 if unit == 'mOsm' else 1.0
        c.near('%s reports the osmolality in %s' % (fname, 'mOsmol/kg' if unit == 'mOsm' else 'Osmol/kg'), c.number_file(fname), v * k if v else -1, 3e-3 * k)
        c.add('the agent started the measurement (request log)', c.native(KN, 'acquisition.start'), len(c.native(KN, 'acquisition.start')))
        c.equal('the measurement run finished', e.get('acquisition.phase'), 'succeeded')
        c.near('about 1.86 Osmol per mol NaCl (osmotic coefficient ~0.93)', v, 1.86 * m, 0.08 * 1.86 * m + 0.003)
    return {'params': {'molality': m, 'unit': unit, 'file': fname}, 'lab_config': lab_config, 'check': check,
            'instruction': 'The K-7400S osmometer (knauer_k7400s_ready) is calibrated and has a sample tube on its measuring head. Measure the sample and '
                           'write its osmolality in %s into %s.' % ('mOsmol/kg' if unit == 'mOsm' else 'Osmol/kg', fname),
            'gold': 'chemlab run knauer_k7400s_ready measure --wait && chemlab run knauer_k7400s_ready result --json | jq -r ".value * %s" > %s; cat %s' % (
                '1000' if unit == 'mOsm' else '1', fname, fname)}


# ====================================================================== moisture, melting point
@gen('pm09_moisture', 'drying temperature, time, basis (wet / dry), report file')
def pm09(R):
    temp = pick(R, [80, 90, 105, 120, 130, 140, 160])
    mins = pick(R, [3, 4, 5, 8, 10, 15])
    basis = pick(R, ['wet', 'wet', 'dry'])
    if (temp, mins, basis) == (105, 5, 'wet'):
        mins = 8
    fname = report_name(R, 'mc')

    def check(c):
        e = c.ev(HX)
        i, r = e.get('sample.initial_kg'), e.get('sample.remaining_kg')
        want = None
        if i and r:
            want = (i - r) / (i if basis == 'wet' else r) * 100.0
        c.near('%s reports the moisture content in %% (%s basis)' % (fname, basis), c.number_file(fname), want if want is not None else -1, 0.05)
        c.near('drying temperature %d °C' % temp, e.get('thermal.target_k'), K0 + temp, 1e-6)
        c.near('drying time %d min' % mins, e.get('method.duration_s'), mins * 60.0, 1e-6)
        c.equal('the drying run finished', e.get('cycle.phase'), 'succeeded')
        c.equal('%s basis' % basis, e.get('method.basis'), basis)
    return {'params': {'temperature_C': temp, 'minutes': mins, 'basis': basis, 'file': fname}, 'check': check,
            'instruction': 'Determine the moisture content of the sample on the HX204 moisture analyzer (mt_hx204): dry it at %d °C for %d minutes '
                           '(standard program, %s basis) and write the moisture content in %% into %s.' % (temp, mins, basis, fname),
            'gold': ('chemlab run mt_hx204 set-temp %dC && chemlab run mt_hx204 method mode=standard time=%dmin basis=%s && '
                     'chemlab run mt_hx204 measure --wait && chemlab run mt_hx204 result --json | jq -r ".value * 100" > %s; cat %s') % (temp, mins, basis, fname, fname)}


MP_SUBSTANCES = ['benzoic_acid', 'naphthalene', 'vanillin', 'salicylic_acid', 'paracetamol', 'succinic_acid', 'hydroquinone']


@gen('pm10_melting_point', 'substance in capillaries 1 and 2, method window, heating rate, onset or clear point, capillary, unit (°C / K)')
def pm10(R):
    from ..l4_workflows import lit_mp_c, NAMES
    sid = pick(R, MP_SUBSTANCES)
    lit = lit_mp_c(sid)
    start = int(math.floor(lit / 5.0) * 5) - pick(R, [5, 10])
    end = start + pick(R, [20, 25, 30])
    rate = pick(R, [0.5, 1, 2])
    point = pick(R, ['clear', 'clear', 'onset'])
    ch = pick(R, [1, 2])
    unit = pick(R, ['C', 'C', 'K'])
    if (sid, start, end, rate, point, ch) == ('benzoic_acid', 110, 130, 1, 'clear', 1):
        rate = 2
    fname = report_name(R, 'mp')

    def edit(setup):
        for st in setup:
            a = st.get('arguments')
            if st.get('capability') == 'sample.configure' and isinstance(a, dict) and a.get('substance_id') == 'benzoic_acid':
                a['substance_id'] = sid

    def check(c):
        e = c.ev(MP)
        v = e.get('channel_%d.%s_k' % (ch - 1, point))
        c.near('%s = %s point of capillary %d in %s' % (fname, point, ch, '°C' if unit == 'C' else 'K'), c.number_file(fname),
               (v - (K0 if unit == 'C' else 0)) if v else -1e9, 0.05)
        c.add('the measurement run finished', e.get('cycle.phase') == 'succeeded', e.get('cycle.phase'))
        c.add('both capillaries melted (onset found)', all(e.get('channel_%d.onset_k' % i) for i in (0, 1)), [e.get('channel_%d.onset_k' % i) for i in (0, 1)])
        c.near('the %s point is near the literature melting point %.1f °C (± 3 K)' % (point, lit), (v or 0) - K0, lit, 3.0)
        m_ = next((x for x in e.get('methods.catalog') or [] if x.get('method_id') == e.get('method.selected')), {})
        c.add('method %d -> %d °C at %s K/min, transmission criterion' % (start, end, fmt(rate)), (m_.get('start_c'), m_.get('end_c'), m_.get('criterion'))
              == (float(start), float(end), 'transmission') and abs((m_.get('rate_c_min') or 0) - rate) < 1e-9, m_)
    jqf = '.%s_k%s' % (point, ' - 273.15' if unit == 'C' else '')
    gold = ('chemlab run mt_mp70 method start={s}C end={e}C rate={r}K/min criterion=transmission && chemlab run mt_mp70 measure --wait --max 4h && '
            "chemlab run mt_mp70 result --channel {ch} --json | jq -r '.result{j}' > {f}; cat {f}").format(s=start, e=end, r=fmt(rate), ch=ch, j=jqf, f=fname)
    return {'params': {'substance': sid, 'start_C': start, 'end_C': end, 'rate_K_min': rate, 'point': point, 'capillary': ch, 'unit': unit, 'file': fname},
            'config': edit_setup(MP, edit), 'check': check, 'gold': gold, 'time_budget_s': 5 * 3600,
            'instruction': 'Capillaries 1 and 2 of the MP70 melting point system (mt_mp70) hold %s. Measure its melting range from %d °C to %d °C at %s K/min '
                           'with the transmission criterion, and write the %s point of capillary %d in %s into %s.' % (
                               NAMES.get(sid, sid), start, end, fmt(rate), point, ch, '°C' if unit == 'C' else 'K', fname)}
