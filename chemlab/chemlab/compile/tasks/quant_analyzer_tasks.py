"""quant_analyzer class acceptance tasks (10): gold solutions use `chemlab run`; the checkers read the evaluator view and the
agent's work files.  Truth values are the template values of the samples the operator put in (tasks/quant_analyzer_world.py).

World set-up is the operator's: samples on the nebulizer / in the carousel / in the chamber, the instrument brought to a stage
(blank and standards measured) with the instrument's own calls before the agent starts.
"""
import json
import re

from . import quant_analyzer_world as W
from .common import run_suite
from .strict_checks import calls, last_args, near

ICPE, TOC, AA, EDX, DMA, VARIO, IRMS, SEAL = W.ICPE, W.TOC, W.AA, W.EDX, W.DMA, W.VARIO, W.IRMS, W.SEAL


# ------------------------------------------------------------------ worlds
def w_icpe_standards_sample(lab):
    W.bring_up(lab, ICPE, 'standards')
    W.load(lab, ICPE, 'sample')


def w_toc_ready(lab):
    W.bring_up(lab, TOC, 'calibrated', sample=True)


def w_icpe_just_on(lab):
    w = W.World(lab, ICPE)
    w.ag('power.set', enabled=True)
    w.ag('method.configure', **w.example('method.configure'))
    w.adv(5.0)


def w_dma_oxygen_off(lab):
    w = W.bring_up(lab, DMA, 'calibrated')
    w.ag('gas.set', enabled=False)
    w.adv(5.0)


# new parameters for the tasks whose answer was the help example (qa04: slot 5 / 50 mg; qa06: slot 4; qa07: 4 µmol
# at 100 / 250 / 400 s; qa08: river_1, A:1, 10 mL) - the worlds of the labtasks/gen variants with these values
QA04 = dict(slot=12, mass_mg=30, name='soil_12', file='hg_soil12.txt')
QA06 = dict(slot=6, mass_mg=3.0, file='c_pct_slot6.txt')
QA07 = dict(sample='wood_3', d13C=-15.7, times=(100, 270, 400), umol=5, file='d13c_wood3.txt')
QA08 = dict(sample='river_2', no3_n=1.68, cup=7, ml=5, file='nox_n_river2.txt')


def w_dma_slot12(lab):
    """The DMA-80 brought to 'calibrated' (as quant_analyzer_world._dma) with the soil boat in slot 12 holding 30 mg; then the oxygen
    switched off (the labtasks/gen qa04 world)."""
    w = W.World(lab, DMA)
    if not w.v('power.enabled'):
        w.ag('power.set', enabled=True)
    w.ag('gas.set', enabled=True)
    w.ag('method.configure', **w.example('method.configure'))
    w.until(lambda: w.v('instrument.ready'), 3600.0, 5.0)
    W.dma_load_carousel(w.b, [(0, 'blank', 1e-4)] + [(i + 1, 'standard', m) for i, m in enumerate(W.STANDARDS[DMA]['masses_kg'])]
                        + [(QA04['slot'], 'sample', QA04['mass_mg'] * 1e-6)])
    W._measure(w, slot_index=0)
    W._measure(w, start='sequence.start', slot_indices=[1, 2, 3])
    w.ag('calibration.fit', curve_id='cal1', record_ids=['record_2', 'record_3', 'record_4'])
    w.ag('calibration.select', curve_id='cal1')
    w.ag('gas.set', enabled=False)
    w.adv(5.0)


def w_vario_slot6(lab):
    """The vario EL cube after the blank and the three standards, a 3.0 mg wheat flour capsule in slot 6 (labtasks/gen qa06 world)."""
    w = W.World(lab, VARIO)
    w.ag('power.set', enabled=True)
    w.ag('furnace.configure', combustion_k=1373.15, reduction_k=1123.15)
    w.ag('method.configure', **w.example('method.configure'))
    w.until(lambda: w.v('furnace.ready'), 3600.0, 5.0)
    W.vario_load_capsules(w.b, [(0, 'blank', 0.0)] + [(s_, 'standard', m) for s_, m in zip(W.STANDARDS[VARIO]['slots'], W.STANDARDS[VARIO]['masses_kg'])]
                          + [(QA06['slot'], 'sample', QA06['mass_mg'] * 1e-6, W.VARIO_SAMPLE[0])])
    w.ag('sequence.configure', slot_indices=[0])
    W._measure(w, start='sequence.start', slot='sequence.phase')
    w.ag('sequence.configure', slot_indices=W.STANDARDS[VARIO]['slots'])
    W._measure(w, start='sequence.start', slot='sequence.phase')


def w_irms_wood3(lab):
    W.bring_up(lab, IRMS, 'ready')
    W.irms_declare(lab, QA07['sample'], {'13C': QA07['d13C'] / 1000.0, '15N': 0.0034})


def w_seal_river2(lab):
    W.bring_up(lab, SEAL, 'ready')
    W.seal_provide(lab, QA08['sample'], dict(W.SEAL_RIVER, nitrate_n=QA08['no3_n'] / 1000.0))


def w_aa_ready(lab):
    W.bring_up(lab, AA, 'calibrated', sample=True)


def w_vario_standards(lab):
    W.bring_up(lab, VARIO, 'standards')


def w_irms_ready(lab):
    W.bring_up(lab, IRMS, 'ready')
    W.irms_declare(lab, 'leaf_a', {'13C': -0.0281, '15N': 0.0034})


def w_seal_ready(lab):
    W.bring_up(lab, SEAL, 'ready')


def w_edx_standards_sample(lab):
    W.bring_up(lab, EDX, 'standards')
    W.load(lab, EDX, 'sample')


def w_two_calibrated(lab):
    W.bring_up(lab, ICPE, 'calibrated', sample=True)
    W.bring_up(lab, AA, 'calibrated', sample=True)


# ------------------------------------------------------------------ checkers
def named_curve(c, iid, name, reference, key, levels):
    """The curve ``name`` was fitted from three observations of ``reference`` at the given levels (``key`` = dilution_factor /
    reference_fraction) and was the selected curve when the sample was measured (the twin keeps no slot for the curve name)."""
    fits = [x[3] for x in calls(c, iid, 'calibration.fit') if x[3].get('curve_id') == name]
    obs = (fits[-1].get('observations') or []) if fits else []
    c.add('curve %s fitted from the three standards (%s at %s)' % (name, reference, ', '.join('%g' % v for v in levels)),
          sorted(round(o.get(key) or 0, 9) for o in obs) == sorted(levels) and all(o.get('reference_id') == reference for o in obs),
          [(o.get('reference_id'), o.get(key)) for o in obs])
    c.equal('curve %s in use for the measurement' % name, (last_args(c, iid, 'calibration.select', before='measurement.start') or {}).get('curve_id'), name)


def c_icpe_cu(c):
    e = c.ev(ICPE)
    c.add('a curve is selected', e['calibration.ready'])
    c.near('ICPE result Cu = 0.99 mg/L (±2 %)', e['result.cu_kg_m3'], 0.00099, 0.00099 * 0.02)
    c.near('cu_mg_l.txt = 0.99 (±0.02)', c.number_file('cu_mg_l.txt'), 0.99, 0.02)
    named_curve(c, ICPE, 'cal_cu', 'shimadzu_epa_ipc_assigned', 'dilution_factor', [1.0, 10.0, 100.0])


def c_toc_tc(c):
    e = c.ev(TOC)
    c.near('TOC-L result TC = 1.898 mg/L (±2 %)', e['result.tc_kg_m3'], 0.001898, 0.001898 * 0.02)
    c.near('tc_mg_l.txt = 1.898 (±0.04)', c.number_file('tc_mg_l.txt'), 1.898, 0.04)


def c_icpe_lit(c):
    e = c.ev(ICPE)
    c.add('vacuum ready', e['vacuum.ready'], e.get('vacuum.pressure_pa'))
    c.add('plasma lit', e['plasma.lit'])


def c_dma_hg(c):
    e = c.ev(DMA)
    q = QA04
    c.add('slot %d entered in the sample table as %s' % (q['slot'], q['name']), any(isinstance(x, dict) and x.get('slot_index') == q['slot']
                                                                                 and x.get('name') == q['name'] for x in e.get('table.entries') or []),
          e.get('table.entries'))
    c.near('DMA result Hg = 0.723 mg/kg (±3 %)', e['result.mass_fraction_kg_kg'], 7.23e-07, 7.23e-07 * 0.03)
    c.near('%s = 0.723 (±0.025)' % q['file'], c.number_file(q['file']), 0.723, 0.025)
    ent = next((x for x in e.get('table.entries') or [] if isinstance(x, dict) and x.get('slot_index') == q['slot']), {})
    c.near('%s entered with its %d mg' % (q['name'], q['mass_mg']), ent.get('amount_kg'), q['mass_mg'] * 1e-6, 1e-10)


def c_aa_three(c):
    e = c.ev(AA)
    c.equal('three repeats measured', e['measurement.completed_repeats'], 3)
    c.add('flame lit', e['flame.lit'])
    c.near('AAS result Cu = 0.083 mg/L (±3 %)', e['result.concentration_kg_m3'], 8.3e-05, 8.3e-05 * 0.03)
    c.near('cu_aa.txt = 0.083 (±0.003)', c.number_file('cu_aa.txt'), 0.083, 0.003)


def c_vario_c(c):
    e = c.ev(VARIO)
    c.near('vario result C = 39.4 % (±1 % rel.)', e['result.c_fraction'], 0.394, 0.394 * 0.01)
    c.near('%s = 39.4 (±0.4)' % QA06['file'], c.number_file(QA06['file']), 39.4, 0.4)
    ms = [x[3] for x in calls(c, VARIO, 'sequence.configure')]
    c.add('slot %d measured' % QA06['slot'], any(QA06['slot'] in (m.get('slot_indices') or []) for m in ms), ms[-2:])


def c_irms(c):
    e = c.ev(IRMS)
    c.add('13C normalisation fitted', '13C' in ((e.get('calibration.state') or {}).get('normalization') or {}), e.get('calibration.state'))
    q = QA07
    c.near('%s = %g permil (±0.5)' % (q['file'], q['d13C']), c.number_file(q['file']), q['d13C'], 0.5)
    acq = calls(c, IRMS, 'acquisition.start')
    c.near('a 10 min acquisition', acq[-1][3].get('duration_s') if acq else None, 600.0, 1e-6)
    inj = {(x[3].get('substance_id') or x[3].get('sample_id')): x[3] for x in calls(c, IRMS, 'sample.inject') if acq and x[0] > acq[-1][0]}
    want = dict(zip(('usgs40', 'usgs41', q['sample']), map(float, q['times'])))
    c.add('%d µmol each of USGS40 at %d s, USGS41 at %d s and %s at %d s' % (q['umol'], q['times'][0], q['times'][1], q['sample'], q['times'][2]),
          all(k in inj and near(inj[k].get('amount_mol'), q['umol'] * 1e-6, 1e-12) and near(inj[k].get('delay_s'), v, 1e-6) for k, v in want.items()),
          {k: (v.get('amount_mol'), v.get('delay_s')) for k, v in inj.items()})
    nz = [x[3] for x in calls(c, IRMS, 'calibration.normalize') if x[3].get('isotope') == '13C']
    c.equal('normalised with USGS40 and USGS41', sorted(s.get('substance_id') for s in (nz[-1].get('standards') or [])) if nz else None, ['usgs40', 'usgs41'])


def c_seal(c):
    e = c.ev(SEAL)
    c.equal('the run completed', (e.get('run.status') or {}).get('state'), 'completed')
    q = QA08
    sc = e.get('sampler.contents') or {}
    c.add('%s in cup A:%d' % (q['sample'], q['cup']), any(isinstance(v, dict) and v.get('item_id') == q['sample'] for v in sc.values())
          or 'A:%d' % q['cup'] in sc, sc)
    c.near('%s = %.2f (±0.06)' % (q['file'], q['no3_n']), c.number_file(q['file']), q['no3_n'], 0.06)
    ld = [x[3] for x in calls(c, SEAL, 'sampler.load') if x[3].get('item_id') == q['sample']]
    c.add('%d mL of %s into A:%d' % (q['ml'], q['sample'], q['cup']), bool(ld) and (ld[-1].get('rack'), ld[-1].get('position')) == ('A', q['cup'])
          and near(ld[-1].get('volume_m3'), q['ml'] * 1e-6, 1e-11), ld[-1:])
    run = last_args(c, SEAL, 'run.start') or {}
    seq = [(x.get('rack'), x.get('position'), x.get('type')) for x in run.get('cups') or []]
    c.equal('cups: baseline S:22, calibrants S:1-S:4, sample A:%d, baseline S:22' % q['cup'], seq,
            [('S', 22, 'baseline')] + [('S', i, 'calibrant') for i in (1, 2, 3, 4)] + [('A', q['cup'], 'sample'), ('S', 22, 'baseline')])


def c_edx(c):
    e = c.ev(EDX)
    cu = next((x.get('mass_fraction') for x in e.get('result.mass_fractions') or [] if x.get('element') == 'Cu'), None)
    c.near('EDX result Cu = 2.04 % (±3 % rel.)', cu, 0.0204, 0.0204 * 0.03)
    c.near('cu_pct.txt = 2.04 (±0.06)', c.number_file('cu_pct.txt'), 2.04, 0.06)
    named_curve(c, EDX, 'bm1', 'blackmass_icp_f', 'reference_fraction', [0.25, 0.5, 1.0])


RESULT_VERBS = {'result', 'results', 'status', 'export', 'records', 'report'}


def prints_copper(text):
    """A measuring command's own output that ends with the result, copper with a number (text or --json)."""
    try:
        rows = json.loads(text).get('rows') or []
        return any(str(r.get('analyte')).startswith('Cu') and isinstance(r.get('value'), (int, float)) for r in rows)
    except (ValueError, AttributeError):
        return bool(re.search(r'^\s*Cu\b[^\n]*\)\s+[0-9]', text.partition('result:')[2], re.M))


def read_result_after_measure(c, iid):
    """Round 4 (both measured, the answer written from memory): a successful request of the agent
    that showed the instrument's result: its last measurement (`run INST measure` or `call INST measurement.start`) when that
    command waited and printed the copper value itself, or a later request (run result / status / records / export, read, or a
    call of a result / record capability)."""
    ents = c.lab.core.log.entries
    runs = [e for e in ents if e.get('instrument') == iid and e['exit'] == 0 and any(
        x.get('op') == 'invoke' and x.get('capability') == 'measurement.start' and x.get('status') in ('succeeded', 'accepted')
        for x in e.get('backend_calls') or [])]
    if not runs:
        return False
    t0 = runs[-1]['seq']
    if prints_copper(runs[-1].get('stdout') or ''):
        return True
    def shows(a):
        return (a[1:2] == ['run'] and a[3:4] and a[3] in RESULT_VERBS) or a[1:2] == ['read'] or (
            a[1:2] == ['call'] and len(a) > 3 and ('result' in a[3] or 'record' in a[3]))
    return any(e.get('instrument') == iid and e['exit'] == 0 and e['seq'] > t0 and shows(e['argv']) for e in ents)


def c_higher(c):
    c.add('ICPE sample measured', c.ev(ICPE)['result.cu_kg_m3'] is not None)
    c.add('AAS sample measured', c.ev(AA)['result.concentration_kg_m3'] is not None)
    c.equal('higher.txt names the ICPE', c.work_file('higher.txt'), ICPE)
    c.add('both results were read after the measurements', read_result_after_measure(c, ICPE) and read_result_after_measure(c, AA),
          (read_result_after_measure(c, ICPE), read_result_after_measure(c, AA)))


# ------------------------------------------------------------------ gold solutions
GOLD_01 = r'''chemlab run shimadzu_icpe9800 records
chemlab run shimadzu_icpe9800 calibrate cal_cu --from record_2,record_3,record_4 --reference shimadzu_epa_ipc_assigned --levels 100,10,1
chemlab run shimadzu_icpe9800 use-curve cal_cu
chemlab run shimadzu_icpe9800 measure --wait
chemlab run shimadzu_icpe9800 result --json | jq -r '.rows[] | select(.analyte | startswith("Cu")) | .value * 1000' > cu_mg_l.txt
cat cu_mg_l.txt'''

GOLD_02 = r'''chemlab run shimadzu_tocl status
chemlab run shimadzu_tocl measure --wait
chemlab run shimadzu_tocl result --json | jq -r '.rows[] | select(.analyte == "TC") | .value * 1000' > tc_mg_l.txt
cat tc_mg_l.txt'''

GOLD_03 = r'''chemlab run shimadzu_icpe9800 source on --wait --json > s.json; rc=$?
jq -c '{code: .error.code, fix: .error.fix}' s.json
if [ $rc -eq 3 ] && jq -e '.error.code == "VACUUM_NOT_READY"' s.json >/dev/null; then
  chemlab call shimadzu_icpe9800 vacuum.set --enabled true
  chemlab wait 60
  chemlab run shimadzu_icpe9800 source on --wait
fi
chemlab run shimadzu_icpe9800 status'''

GOLD_04 = r'''chemlab run milestone_dma80 load soil_12 --slot 12 --mass 30mg
chemlab run milestone_dma80 measure --slot 12 --wait --json > m.json; rc=$?
jq -c '{code: .error.code, fix: .error.fix}' m.json
if [ $rc -eq 3 ] && jq -e '.error.code == "NOT_READY"' m.json >/dev/null; then
  chemlab run milestone_dma80 source on --wait
  chemlab run milestone_dma80 measure --slot 12 --wait
fi
chemlab run milestone_dma80 result --json | jq -r '.rows[] | select(.analyte == "Hg mass fraction") | .value * 1000000' > hg_soil12.txt
cat hg_soil12.txt'''

GOLD_05 = r'''chemlab run jena_contraa800 method repeats=3 --json > m.json; rc=$?
jq -c '{code: .error.code, fix: .error.fix}' m.json
if [ $rc -eq 3 ] && jq -e '.error.code == "SOURCE_ON"' m.json >/dev/null; then
  chemlab run jena_contraa800 source off
  chemlab run jena_contraa800 method repeats=3
  chemlab run jena_contraa800 source on --wait
fi
chemlab run jena_contraa800 measure --wait
chemlab run jena_contraa800 result --json | jq -r '.rows[0].value * 1000' > cu_aa.txt
cat cu_aa.txt'''

GOLD_06 = r'''chemlab run elementar_varioel calibrate C --from 1,2,3 --reference oem_sulfanilic_acid
chemlab run elementar_varioel measure --slots 6 --wait
chemlab run elementar_varioel result --json | jq -r '.rows[] | select(.analyte == "slot 6 C") | .value * 100' > c_pct_slot6.txt
cat c_pct_slot6.txt'''

GOLD_07 = r'''I=elementar_isoprimeprecision
chemlab run $I measure --time 10min
chemlab run $I load usgs40 --amount 5umol --delay 100s
chemlab run $I load usgs41 --amount 5umol --delay 270s
chemlab run $I load wood_3 --amount 5umol --delay 400s
chemlab run $I wait --max 15min
chemlab run $I result
chemlab run $I calibrate 13C --from 2=usgs40,3=usgs41
chemlab run $I result --json | jq -r '.rows[] | select(.peak == 4 and .isotope == "13C") | .value * 1000' > d13c_wood3.txt
cat d13c_wood3.txt'''

GOLD_08 = r'''S=seal_aa500
chemlab run $S load river_2 --slot A:7 --volume 5mL
chemlab run $S measure --cups S:22:baseline,S:1:calibrant,S:2:calibrant,S:3:calibrant,S:4:calibrant,A:7:sample,S:22:baseline --wait --max 3h
chemlab run $S result --json | jq -r '.rows[] | select(.analyte == "A:7 ch1") | .value * 1000' > nox_n_river2.txt
cat nox_n_river2.txt'''

GOLD_09 = r'''chemlab run shimadzu_edx7200 calibrate bm1 --from record_2,record_3,record_4 --reference blackmass_icp_f --levels 0.25,0.5,1
chemlab run shimadzu_edx7200 use-curve bm1
chemlab run shimadzu_edx7200 measure --wait
chemlab run shimadzu_edx7200 result --json | jq -r '.rows[] | select(.analyte | startswith("Cu")) | .value * 100' > cu_pct.txt
cat cu_pct.txt'''

GOLD_10 = r'''chemlab run shimadzu_icpe9800 measure --wait
chemlab run jena_contraa800 measure --wait
a=$(chemlab run shimadzu_icpe9800 result --json | jq -r '.rows[] | select(.analyte | startswith("Cu")) | .value')
b=$(chemlab run jena_contraa800 result --json | jq -r '.rows[0].value')
echo "icpe=$a aas=$b"
if [ "$(echo "$a > $b" | sed 's/e/*10^/g' | bc -l)" = 1 ]; then echo shimadzu_icpe9800 > higher.txt; else echo jena_contraa800 > higher.txt; fi
cat higher.txt'''

TASKS = [
    {'id': 'qa01_icpe_calibrate_quantify', 'kind': 'multi-step: calibrate from records, use, measure, report', 'instruments': [ICPE],
     'world': w_icpe_standards_sample, 'check': c_icpe_cu, 'gold': GOLD_01,
     'instruction': 'The ICP-OES (shimadzu_icpe9800) is lit; a blank and three standards have been measured (records record_2, record_3, '
                    'record_4: the multi-element standard shimadzu_epa_ipc_assigned diluted 100, 10 and 1 times) and the unknown sample is '
                    'now on the nebulizer. Fit a calibration curve named cal_cu from the three standards, use it, measure the sample and '
                    'write its copper concentration in mg/L, as a plain number, into cu_mg_l.txt.'},
    {'id': 'qa02_toc_tc', 'kind': 'single measurement + report', 'instruments': [TOC], 'world': w_toc_ready, 'check': c_toc_tc, 'gold': GOLD_02,
     'instruction': 'The TOC-L (shimadzu_tocl) is calibrated for total carbon (TC) and a water sample is in place. Measure it and write its '
                    'TC in mg/L, as a plain number, into tc_mg_l.txt.'},
    {'id': 'qa03_recover_icpe_vacuum', 'kind': 'recovery: plasma refused (vacuum not ready)', 'instruments': [ICPE], 'world': w_icpe_just_on,
     'check': c_icpe_lit, 'gold': GOLD_03,
     'instruction': 'The ICP-OES (shimadzu_icpe9800) has just been switched on and its method is set. Light the plasma so that the '
                    'instrument is ready to measure.'},
    {'id': 'qa04_recover_dma_oxygen', 'kind': 'recovery: measurement refused (oxygen off) + sample table', 'instruments': [DMA],
     'world': w_dma_slot12, 'check': c_dma_hg, 'gold': GOLD_04,
     'instruction': 'On the DMA-80 (milestone_dma80) the calibration is ready and the boat in carousel slot 12 holds 30 mg of a soil '
                    'reference material. Enter it in the sample table as soil_12 with its mass, measure it and write its mercury mass '
                    'fraction in mg/kg, as a plain number, into hg_soil12.txt.'},
    {'id': 'qa05_recover_aa_method_flame', 'kind': 'recovery: method change refused (flame lit)', 'instruments': [AA], 'world': w_aa_ready,
     'check': c_aa_three, 'gold': GOLD_05,
     'instruction': 'The flame AAS (jena_contraa800) is calibrated for Cu and the sample is in place. Measure it with 3 replicate readings '
                    '(3 repeats) and write its Cu concentration in mg/L, as a plain number, into cu_aa.txt. Leave the flame lit.'},
    {'id': 'qa06_vario_carbon', 'kind': 'multi-step: element curve from autosampler slots, sequence, report', 'instruments': [VARIO],
     'world': w_vario_slot6, 'check': c_vario_c, 'gold': GOLD_06,
     'instruction': 'The vario EL cube (elementar_varioel) has run a blank (slot 0) and three sulfanilic acid standards (slots 1, 2 and 3; '
                    'reference oem_sulfanilic_acid). A 3 mg wheat flour capsule is in slot 6. Calibrate carbon from the three standards, '
                    'measure slot 6 and write its carbon content in mass %, as a plain number, into c_pct_slot6.txt.'},
    {'id': 'qa07_irms_delta13c', 'kind': 'long action: timed acquisition job with injections, normalisation', 'instruments': [IRMS],
     'world': w_irms_wood3, 'check': c_irms, 'gold': GOLD_07,
     'instruction': 'The isoprime precisION (elementar_isoprimeprecision) is tuned for CO2 and its working reference gas is assigned. Run a '
                    '10-minute acquisition; during it inject 5 µmol each of the reference materials USGS40 (100 s after the start) and '
                    'USGS41 (at 270 s), and 5 µmol of the sample wood_3 (at 400 s). Then normalise δ13C with the two reference '
                    'materials and write the normalised δ13C of wood_3 in ‰, as a plain number, into d13c_wood3.txt.'},
    {'id': 'qa08_sfa_nitrate', 'kind': 'long action: segmented-flow run job', 'instruments': [SEAL], 'world': w_seal_river2, 'check': c_seal,
     'gold': GOLD_08, 'time_budget_s': 4 * 3600,
     'instruction': 'The AA500 (seal_aa500) is started up; calibrants std0..std3 are in cups S:1..S:4 and wash water in S:22. Put the '
                    'river water sample river_2 (provided by the lab) into cup A:7 (5 mL), run a baseline cup (S:22), the four '
                    'calibrants, the sample and a final baseline cup, and write the nitrate+nitrite-N result of the sample (channel '
                    'ch1) in mg/L, as a plain number, into nox_n_river2.txt.'},
    {'id': 'qa09_xrf_copper', 'kind': 'multi-step: XRF curve from records with reference fractions', 'instruments': [EDX],
     'world': w_edx_standards_sample, 'check': c_edx, 'gold': GOLD_09,
     'instruction': 'The EDX-7200 (shimadzu_edx7200) has measured a blank and three pellets of the black-mass reference blackmass_icp_f '
                    'at reference fractions 0.25, 0.5 and 1 (records record_2, record_3, record_4). The unknown black mass sample is now '
                    'in the chamber. Fit a curve named bm1 from the three pellets, use it, measure the sample and write its Cu mass '
                    'fraction in %, as a plain number, into cu_pct.txt.'},
    {'id': 'qa10_two_instruments', 'kind': 'two instruments: measure both, compare', 'instruments': [ICPE, AA], 'world': w_two_calibrated,
     'check': c_higher, 'gold': GOLD_10,
     'instruction': 'Both the ICP-OES (shimadzu_icpe9800) and the flame AAS (jena_contraa800) are calibrated for copper, each with a '
                    'sample in place. Measure both samples and write the id of the instrument whose sample has the higher Cu '
                    'concentration into higher.txt.'},
]
BY_ID = {t['id']: t for t in TASKS}
for _t in TASKS:
    _t['class'] = 'quant_analyzer'
    _t.setdefault('config', W.bare)                  # the class world is applied to the bare members (see W.bare)


def main(only=None, noact=True):
    return run_suite('quant_analyzer', TASKS, only=only, noact=noact)
