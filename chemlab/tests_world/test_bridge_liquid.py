"""The liquid-sample analysis bridges (chemlab/world/bridges_liquid.py): Hach DR6000 cuvettes, Anton Paar
Abbemat prism and DMA 5002 syringe filling, Metrohm 914 beaker under the electrodes, Metrohm 899 syringe injection - what the
manuals imply is refused, and what the runtimes measure is what is in the ledger.

    cd chemlab/tests_world && python -m unittest test_bridge_liquid      (about 40 s)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import bridges_liquid as BL             # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

UV, ABB, DMA, PH, KF, XPR = 'hach_dr6000', 'antonpaar_abbematadvanced', 'antonpaar_dma5002', 'metrohm_914', 'metrohm_899', 'mt_xpr204e'
POL = 'jasco_p4200'
BOTTLE = 'labware.duran_gl45_100ml_clear'


def make_lab(ids):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_liquid_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IDS = ()

    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(list(cls.IDS))
        cls.w = cls.lab.backend.world

    def cl(self, *a, ok=True, code=None):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertNotEqual(r.exit_code, 0, (a, r.out))
            if code:
                self.assertIn(code, r.out + r.err)
        return r

    def bottle(self, cid, pos, masses):
        if cid in self.w.containers:
            return self.w.containers[cid]
        c = self.w.new_container(cid, BOTTLE, self.w.parse_location(pos), label=cid, masses=masses, cap='off')
        return c


class DR6000(Base):
    IDS = (UV,)

    def test_cuvettes_absorbance_window_fill(self):
        sa = self.bottle('sa', 'analysis_pad:P1', {'salicylic_acid': 5e-6, 'water': 0.1})            # 50 mg/L
        self.cl('robot', 'goto', 'analysis')
        self.assertIn('cuvette_qs_1', self.w.containers)
        self.assertEqual(self.w.containers['cuvette_qs_1'].location.get('place'), BL.DRAWER)
        for k in ('cuvette_qs_1', 'cuvette_ps_1', 'cuvette_qs_2'):
            if self.w.containers[k].cap == 'on':
                self.cl('robot', 'uncap', k)
        self.cl('robot', 'pipette', '--from', 'sa', '--to', 'cuvette_qs_1', '--volume', '3mL')
        self.cl('robot', 'pipette', '--from', 'sa', '--to', 'cuvette_ps_1', '--volume', '3mL')
        self.cl('robot', 'pipette', '--from', 'sa', '--to', 'cuvette_qs_2', '--volume', '1mL')     # under the beam
        self.cl('robot', 'pick', 'cuvette_qs_1')
        self.cl('robot', 'place', '%s:cell' % UV, ok=False, code='LID_CLOSED')                      # cover closed: refused
        self.cl('run', UV, 'open', 'lid')
        self.cl('robot', 'place', '%s:cell' % UV)
        self.cl('run', UV, 'load', 'cuvette_qs_1')
        self.cl('run', UV, 'close', 'lid')
        self.cl('run', UV, 'method', 'wavelength=302nm')
        b = self.w.bridges[UV]
        # A = eps c l with the library's molar absorption at 302 nm, the cuvette's molar concentration and 10 mm
        tid, _ = b.template_of('salicylic_acid')
        T = b._templates()
        cur = T.common.uv_curve(tid)
        eps = T.common.interp(302e-9, cur['wavelength_m'], cur['epsilon_m2_mol'])
        c = self.w.containers['cuvette_qs_1']
        liq = c.phases()[0]
        conc = liq['salicylic_acid'] / S.molar_mass('salicylic_acid') / sum(m / (S.density(s) or 1000.0) for s, m in liq.items())
        sp = self.lab.backend.evaluator_invoke(UV, 'spectroscopy.measure', {}, 'test-measure')
        self.assertEqual(sp['status'], 'succeeded', sp)
        self.assertAlmostEqual(sp['result']['spectrum']['absorbance'][0], eps * conc * 0.01, places=6)

        def swap(cid):
            self.cl('run', UV, 'open', 'lid')
            self.cl('run', UV, 'unload')
            self.cl('robot', 'pick', self.w.bridges[UV].holding('cell')[0].id)
            self.cl('robot', 'place', 'analysis_pad')                     # the first free pad position
            self.cl('robot', 'pick', cid)
            r = self.cl('robot', 'place', '%s:cell' % UV)
            sid = r.out.split('as sample ')[1].split()[0]
            self.cl('run', UV, 'load', sid)
            self.cl('run', UV, 'close', 'lid')
            return r

        self.cl('run', UV, 'blank')                                       # zero on the SA cuvette itself (a test, not a method)
        r = swap('cuvette_qs_2')
        self.assertIn('beam passes over', r.out)
        n = [x for x in b.notes if x.get('registered') and x.get('container') == 'cuvette_qs_2'][-1]
        self.assertFalse(n['beam_in_liquid'])
        self.cl('run', UV, 'measure')
        swap('cuvette_ps_1')
        self.cl('run', UV, 'measure')
        reads = [x for x in b.notes if x.get('measured') == 'reading.read']
        self.assertFalse(reads[-1]['window_ok'])                          # PS below 340 nm (BRAND 759005: 340-900 nm)
        self.assertEqual(reads[-1]['cuvette'], 'labware.brand_ps_macro_cuvette_759005')


class Refractometer(Base):
    IDS = (ABB,)

    def test_prism_rules_and_reading(self):
        self.bottle('tol', 'analysis_pad:P1', {'toluene': 0.05})
        self.bottle('mix', 'analysis_pad:P2', {'toluene': 0.02, 'ethyl_acetate': 0.02})
        well = self.w.containers[BL.PRISM_ID]
        self.assertGreater(well.masses.get('ethanol', 0.0), 0.0)        # the default lab's ethanol is on the prism, in the ledger
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pipette', '--from', 'tol', '--to', BL.PRISM_ID, '--volume', '1mL', ok=False, code='LID_CLOSED')
        self.cl('run', ABB, 'open', 'lid')
        self.cl('robot', 'pipette', '--from', 'tol', '--to', BL.PRISM_ID, '--volume', '1mL', ok=False, code='PRISM_NOT_CLEAN')
        self.cl('run', ABB, 'clean', '--wait')
        self.assertEqual(well.masses, {})                                  # the cleaning took the sample off (waste)
        self.cl('robot', 'pipette', '--from', 'tol', '--to', BL.PRISM_ID, '--volume', '1mL')
        self.cl('run', ABB, 'close', 'lid')
        r = self.cl('run', ABB, 'measure', '--wait')
        self.assertIn('1.4967', r.out)                                     # toluene nD 1.4967 at 20 C (library, PubChem/HSDB)
        self.cl('run', ABB, 'open', 'lid')
        self.cl('run', ABB, 'clean', '--wait')
        self.cl('robot', 'pipette', '--from', 'mix', '--to', BL.PRISM_ID, '--volume', '1mL')
        self.cl('run', ABB, 'close', 'lid')
        self.cl('run', ABB, 'measure', '--wait')
        rec = [n for n in self.w.bridges[ABB].notes if n.get('measured') == 'refractive_index'][-1]
        f = rec['fractions']
        n1, n2 = 1.4967, 1.3723
        ll = f['toluene'] * (n1 * n1 - 1) / (n1 * n1 + 2) + f['ethyl_acetate'] * (n2 * n2 - 1) / (n2 * n2 + 2)
        self.assertAlmostEqual(rec['index'], ((1 + 2 * ll) / (1 - ll)) ** 0.5, places=5)   # Lorentz-Lorenz of the volume fractions


class DensityAndKF(Base):
    IDS = (DMA, KF, XPR)

    def test_syringe_rules_density_and_kf(self):
        self.bottle('tol', 'analysis_pad:P1', {'toluene': 0.05})
        self.bottle('mixd', 'analysis_pad:P2', {'toluene': 0.02, 'ethyl_acetate': 0.02})
        self.bottle('wet', 'analysis_pad:P3', {'ethyl_acetate': 0.05, 'water': 0.0002})
        self.cl('robot', 'goto', 'analysis')
        for k in range(1, 7):
            self.assertEqual(self.w.containers['syringe_2ml_%d' % k].location, {'place': BL.DRAWER, 'position': 'D%d' % k})
        self.cl('robot', 'pipette', '--from', 'tol', '--to', 'syringe_2ml_1', '--volume', '0.5mL')
        self.cl('robot', 'pick', 'syringe_2ml_1')
        self.cl('robot', 'place', '%s:inlet' % DMA, ok=False, code='CELL_NOT_EMPTY')       # default ethanol still in the U-tube
        self.cl('robot', 'place', 'analysis_pad:P4')
        self.cl('run', DMA, 'clean', '--wait')
        self.assertEqual(self.w.containers[BL.U_TUBE_ID].masses, {})
        self.cl('robot', 'pick', 'syringe_2ml_1')
        self.cl('robot', 'place', '%s:inlet' % DMA, ok=False, code='TOO_LITTLE_SAMPLE')    # 0.5 mL < approx. 1 mL (p.37)
        self.cl('robot', 'place', 'analysis_pad:P4')
        self.cl('robot', 'pipette', '--from', 'tol', '--to', 'syringe_2ml_1', '--volume', '1mL')
        self.cl('robot', 'pick', 'syringe_2ml_1')
        self.cl('robot', 'place', '%s:inlet' % DMA)
        self.assertEqual(self.w.containers['syringe_2ml_1'].masses, {})                    # the entire sample injected (p.37)
        r = self.cl('run', DMA, 'measure', '--wait')
        self.assertIn('0.8623', r.out)                                                     # toluene 0.8623 g/cm3 at 20 C (library)
        self.cl('robot', 'pick', 'syringe_2ml_1')
        self.cl('robot', 'place', 'analysis_pad:P4')
        # a mixture: a world record from ideal volume additivity of the runtime's own component densities
        self.cl('run', DMA, 'clean', '--wait')
        self.cl('robot', 'pipette', '--from', 'mixd', '--to', 'syringe_2ml_2', '--volume', '1.5mL')
        self.cl('robot', 'pick', 'syringe_2ml_2')
        self.cl('robot', 'place', '%s:inlet' % DMA)
        b = self.w.bridges[DMA]
        inj = [n for n in b.notes if 'injected_kg' in n][-1]
        self.assertTrue(inj['registered'].startswith('mixture_'))                          # the runtime's host fill load_mixture
        self.cl('run', DMA, 'start')
        self.cl('robot', 'pick', 'syringe_2ml_2', ok=False, code='MEASURING')            # leave it connected while measuring (p.38)
        self.cl('wait', '60s')
        rho = self.lab.backend.instruments[DMA].host.host.result['density_kg_m3']
        parts = inj['injected_kg']
        ideal = sum(parts.values()) / (parts['toluene'] / 862.3 + parts['ethyl_acetate'] / 900.3)
        self.assertLess(abs(rho - ideal), 0.006)                                           # display step 0.005 kg/m3
        # Karl Fischer: the injected water reaches the cell; an untitrated sample adds up; the syringe's loss = the injection
        kf = self.w.bridges[KF]
        st = kf.ev('truth.water_remaining_kg', 'measurement.sample_time_s')
        left = st['truth.water_remaining_kg'] if st['measurement.sample_time_s'] is None else 0.0
        self.cl('robot', 'pick', 'tol')
        self.cl('robot', 'place', '%s:septum' % KF, ok=False, code='DOES_NOT_FIT')         # not a syringe
        self.cl('robot', 'place', 'analysis_pad:P1')
        self.cl('robot', 'pick', 'syringe_2ml_3')
        self.cl('robot', 'fit-needle', 'syringe_2ml_3', '--needle', 'analysis_needles_70mm')                               # the septum wants a needle
        self.cl('robot', 'place', 'analysis_pad:P5')
        self.cl('robot', 'pipette', '--from', 'wet', '--to', 'syringe_2ml_3', '--volume', '1mL')
        syr = self.w.containers['syringe_2ml_3']
        before = syr.gross_kg()
        water = syr.masses['water']
        self.cl('robot', 'pick', 'syringe_2ml_3')
        self.cl('robot', 'place', '%s:septum' % KF)
        n = [x for x in kf.notes if 'injected_kg' in x][-1]
        self.assertAlmostEqual(n['water_kg'], water, places=12)
        self.assertAlmostEqual(kf.ev('truth.water_remaining_kg')['truth.water_remaining_kg'], water + left, places=12)
        # the syringe's loss = the injection (and the few ug that evaporated through the Luer tip on the way: < 0.01 %)
        self.assertLess(abs(before - syr.gross_kg() - sum(n['injected_kg'].values())), 1e-4 * sum(n['injected_kg'].values()))


class PHMeter(Base):
    IDS = (PH,)

    def test_buffer_and_titration_solution(self):
        b = self.w.bridges[PH]
        sol = b.scene.solution
        self.assertEqual(sol['kind'], 'ph_buffer')                       # the default beaker = NIST SRM 186g equimolal buffer
        self.assertEqual(sol['substance_id'], 'nist_srm_186g_phosphate_equimolal_buffer')
        bk = self.w.new_container('bk', 'labutopia.beaker_100ml', self.w.parse_location('analysis_pad:P4'), label='bk',
                                  masses={'acetic_acid': 6e-5, 'sodium_hydroxide': 2e-5, 'water': 0.03})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', 'beaker_914_buffer')
        self.cl('robot', 'place', 'analysis_pad:P5')
        self.assertIsNone(b.scene.solution)                              # electrodes in air: no reading
        self.cl('robot', 'pick', 'bk')
        self.cl('robot', 'place', '%s:beaker' % PH)
        sol = dict(b.scene.solution)
        self.assertEqual(sol['kind'], 'solution')
        ab = b._acidbase()
        vol = sum(m / S.density(s) for s, m in bk.masses.items())
        comps = [{'record': ab.record('acetic_acid'), 'total_mol_l': 6e-5 / S.molar_mass('acetic_acid') / vol / 1000.0, 'protons_as_added': 1}]
        want = ab.solve_ph(comps, 2e-5 / S.molar_mass('sodium_hydroxide') / vol / 1000.0, bk.temperature_K)['ph']
        r = self.cl('run', PH, 'result', '--json')
        import json
        self.assertAlmostEqual(json.loads(r.out)['value'], want, places=2)


class Polarimeter(Base):
    IDS = (POL,)

    def test_cell_blank_quartz_sample(self):
        import math
        self.bottle('wat', 'analysis_pad:P1', {'water': 0.08})
        self.bottle('suc', 'analysis_pad:P2', {'water': 0.05, 'sucrose': 0.005})
        cell = 'polarimeter_cell_1'
        self.assertEqual(self.w.containers[cell].location, {'place': BL.DRAWER, 'position': 'D15'})
        self.cl('robot', 'goto', 'analysis')
        self.cl('robot', 'pick', cell)
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'uncap', cell)
        self.cl('robot', 'pipette', '--from', 'wat', '--to', cell, '--volume', '5mL')
        self.cl('robot', 'pick', cell)
        self.cl('robot', 'place', '%s:cell' % POL, ok=False, code='LID_CLOSED')
        self.cl('run', POL, 'open', 'lid')
        self.cl('robot', 'place', '%s:cell' % POL, ok=False, code='AIR_IN_LIGHT_PATH')            # 5 of 7.85 mL: a bubble (p.36)
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'pipette', '--from', 'wat', '--to', cell, '--volume', '3mL')
        self.cl('robot', 'pick', cell)
        self.cl('robot', 'place', '%s:cell' % POL)
        self.cl('run', POL, 'close', 'lid')
        self.cl('run', POL, 'method', 'integration=1s', 'repeats=3', 'conc=100g/L', 'path=100mm')
        self.cl('run', POL, 'zero')
        self.cl('run', POL, 'open', 'lid')
        self.cl('robot', 'pick', cell)                                     # the quartz plate goes back into the empty holder
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.assertEqual(self.lab.backend.instruments[POL].host.host.active, BL.QUARTZ_SAMPLE)
        self.cl('run', POL, 'close', 'lid')
        self.cl('run', POL, 'calibrate', '--standard', '10deg')
        self.cl('run', POL, 'open', 'lid')
        self.cl('robot', 'pick', cell)
        self.cl('robot', 'pour', '--to', 'wat', '--all')
        self.cl('robot', 'place', 'analysis_pad:P3')
        self.cl('robot', 'pipette', '--from', 'suc', '--to', cell, '--volume', '8mL')
        self.cl('robot', 'pick', cell)
        self.cl('robot', 'place', '%s:cell' % POL)
        self.cl('robot', 'recap', cell, ok=False, code='NO_ACCESS')                       # it lies in the holder
        self.cl('run', POL, 'close', 'lid')
        self.cl('run', POL, 'measure', '--wait')
        rec = [n for n in self.w.bridges[POL].notes if n.get('measured') == 'sample'][-1]
        liq = self.w.containers[cell].phases()[0]
        c = liq['sucrose'] / sum(m / S.density(s) for s, m in liq.items())             # kg/m3 = g/L
        want = math.radians(66.37 * c / 1000.0 * 1.0)                                    # [alpha] x c (g/mL) x l (dm)
        self.assertAlmostEqual(rec['rotation_rad'], want, delta=2e-4)


class FixRoundJ(Base):
    """The bridges use trusted-host hooks of the runtimes instead of writing into their tables."""
    IDS = (DMA,)

    def test_j1_ethanol_water_excess_volume(self):
        """A U-tube filled with 80:20 (w/w) ethanol-water reads the OIML R 22 density (843.39 kg/m3 at 20 C), not the ideal 823.8."""
        self.bottle('ew', 'analysis_pad:P1', {'ethanol': 0.032, 'water': 0.008})
        self.cl('robot', 'goto', 'analysis')
        self.cl('run', DMA, 'clean', '--wait')
        self.cl('robot', 'pipette', '--from', 'ew', '--to', 'syringe_2ml_1', '--volume', '1.5mL')
        self.cl('robot', 'pick', 'syringe_2ml_1')
        self.cl('robot', 'place', '%s:inlet' % DMA)
        b = self.w.bridges[DMA]
        inj = [n for n in b.notes if 'injected_kg' in n][-1]
        self.assertTrue(inj['registered'].startswith('mixture_'), inj)
        self.assertIn('oiml_r22_ethanol_water', inj['how'])
        rt = self.lab.backend.instruments[DMA].host.host
        self.assertNotIn(inj['registered'], rt.templates)                     # nothing written into the runtime's library table
        self.cl('run', DMA, 'set-temp', '20C')
        self.cl('run', DMA, 'measure', '--wait')
        rho = rt.result['density_kg_m3']
        p = inj['injected_kg']['ethanol'] / sum(inj['injected_kg'].values())
        self.assertAlmostEqual(p, 0.8, places=3)
        self.assertLess(abs(rho - self._oiml(p)), 0.006)                       # display step 0.005 kg/m3
        self.assertGreater(rho, 840.0)                                        # ideal additivity would read about 824 kg/m3
        self.assertLess(abs(inj['density_truth_kg_m3'][293.15] - self._oiml(p)), 1e-9)

    def test_j2_full_cell_and_inactive_solution_as_sample(self):
        """The full 7.85 mL standard cell is registered as it is; a cell of an optically inactive solution measured as a sample reads ~0."""
        lab = make_lab([POL])
        w = lab.backend.world

        def cl(*a):
            r = lab.chemlab(*a)
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
            return r
        w.new_container('wat', BOTTLE, w.parse_location('analysis_pad:P1'), label='wat', masses={'water': 0.08}, cap='off')
        w.new_container('salt', BOTTLE, w.parse_location('analysis_pad:P2'), label='salt', masses={'water': 0.05, 'sodium_chloride': 0.002},
                        cap='off')
        w.containers['salt'].info['dissolved'] = {'sodium_chloride'}
        cell = 'polarimeter_cell_1'
        cl('robot', 'goto', 'analysis')
        cl('robot', 'pick', cell)
        cl('robot', 'place', 'analysis_pad:P3')
        cl('robot', 'uncap', cell)
        cl('robot', 'pipette', '--from', 'wat', '--to', cell, '--volume', '8mL')
        cl('robot', 'pick', cell)
        cl('run', POL, 'open', 'lid')
        cl('robot', 'place', '%s:cell' % POL)
        rt = lab.backend.instruments[POL].host.host
        reg = [n for n in w.bridges[POL].notes if n.get('registered')][-1]
        self.assertGreater(rt.samples[reg['registered']]['volume_m3'], 7.8e-6)        # the whole cell, not capped at 2 mL
        cl('run', POL, 'close', 'lid')
        cl('run', POL, 'method', 'integration=1s', 'repeats=3', 'conc=100g/L', 'path=100mm')
        cl('run', POL, 'zero')
        cl('run', POL, 'open', 'lid')
        cl('robot', 'pick', cell)
        cl('robot', 'place', 'analysis_pad:P3')
        cl('run', POL, 'close', 'lid')
        cl('run', POL, 'calibrate', '--standard', '10deg')
        cl('run', POL, 'open', 'lid')
        cl('robot', 'pick', cell)
        cl('robot', 'pour', '--to', 'wat', '--all')
        cl('robot', 'place', 'analysis_pad:P3')
        cl('robot', 'pipette', '--from', 'salt', '--to', cell, '--volume', '8mL')
        cl('robot', 'pick', cell)
        cl('robot', 'place', '%s:cell' % POL)
        cl('run', POL, 'close', 'lid')
        cl('run', POL, 'measure', '--wait')                                              # was refused: SAMPLE_KIND_MISMATCH
        rec = [n for n in w.bridges[POL].notes if n.get('measured') == 'sample'][-1]
        self.assertLess(abs(rec['rotation_rad']), 1e-4)

    def test_j4_kf_injections_add_up(self):
        """Two syringes into the 899 cell before START: the runtime's cell water is the sum (inject_sample), the result titrates both."""
        lab = make_lab([KF])
        w = lab.backend.world
        kf = w.bridges[KF]
        b = lab.backend
        b.host_call(KF, 'load_sample', instance_id=b.instruments[KF].host.instance_id, water_mass_kg=0.0, background_drift_kg_s=0.0,
                    reagent_ready=True, request_id='j4_conditioned')
        w.new_container('wet', BOTTLE, w.parse_location('analysis_pad:P1'), label='wet', masses={'ethyl_acetate': 0.04, 'water': 0.0002}, cap='off')
        for k in (1, 2):
            r = lab.chemlab('robot', 'goto', 'analysis')
            lab.chemlab('robot', 'pick', 'syringe_2ml_%d' % k)
            r = lab.chemlab('robot', 'fit-needle', 'syringe_2ml_%d' % k, '--needle', 'analysis_needles_70mm')
            self.assertEqual(r.exit_code, 0, r.out)
            lab.chemlab('robot', 'place', 'analysis_pad:P%d' % (k + 2))
            r = lab.chemlab('robot', 'pipette', '--from', 'wet', '--to', 'syringe_2ml_%d' % k, '--volume', '1mL')
            self.assertEqual(r.exit_code, 0, r.out)
            lab.chemlab('robot', 'pick', 'syringe_2ml_%d' % k)
            r = lab.chemlab('robot', 'place', '%s:septum' % KF)
            self.assertEqual(r.exit_code, 0, r.out)
            lab.chemlab('robot', 'pick', 'syringe_2ml_%d' % k)
            lab.chemlab('robot', 'place', 'analysis_pad:P%d' % (k + 2))
        inj = [n for n in kf.notes if 'injected_kg' in n]
        self.assertEqual([n['joined'] for n in inj], ['sample', 'sample'])
        both = inj[0]['water_kg'] + inj[1]['water_kg']
        self.assertAlmostEqual(kf.ev('truth.water_remaining_kg')['truth.water_remaining_kg'], both, places=12)
        self.assertAlmostEqual(inj[1]['cell_water_kg'], both, places=12)

    def test_j3_two_absorbers_add_up(self):
        """A cuvette of aspirin with salicylic acid: both absorbers registered (runtime mixture cuvette), A(280 nm) = l sum(eps_i c_i)."""
        lab = make_lab([UV])
        w = lab.backend.world

        def cl(*a):
            r = lab.chemlab(*a)
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
            return r
        w.new_container('asa', BOTTLE, w.parse_location('analysis_pad:P1'), label='asa', masses={'aspirin': 1e-5, 'salicylic_acid': 3e-6,
                                                                                               'water': 0.1}, cap='off')
        w.containers['asa'].info['dissolved'] = {'aspirin', 'salicylic_acid'}
        cl('robot', 'goto', 'analysis')
        if w.containers['cuvette_qs_1'].cap == 'on':
            cl('robot', 'uncap', 'cuvette_qs_1')
        cl('robot', 'pipette', '--from', 'asa', '--to', 'cuvette_qs_1', '--volume', '3mL')
        cl('robot', 'pick', 'cuvette_qs_1')
        cl('run', UV, 'open', 'lid')
        cl('robot', 'place', '%s:cell' % UV)
        b = w.bridges[UV]
        n = [x for x in b.notes if x.get('registered')][-1]
        self.assertEqual(n['composition']['kind'], 'mixture')
        self.assertTrue({'aspirin', 'salicylic_acid'} <= set(n['composition']['substances']))   # (+ acetic acid of the world's hydrolysis)
        self.assertEqual(n['left_out'], [])
        cl('run', UV, 'load', n['registered'])
        cl('run', UV, 'close', 'lid')
        cl('run', UV, 'method', 'wavelength=280nm')
        T = b._templates()
        liq = w.containers['cuvette_qs_1'].phases()[0]
        vol = sum(m / (S.density(x) or 1000.0) for x, m in liq.items())
        want = 0.0
        for sid in n['composition']['substances']:
            cur = T.common.uv_curve(b.template_of(sid)[0])
            c = liq[sid] / S.molar_mass(sid) / vol
            want += T._component_epsilon(cur, 280e-9, c * 0.01) * c * 0.01
        sp = lab.backend.evaluator_invoke(UV, 'spectroscopy.measure', {}, 'test-j3')
        self.assertEqual(sp['status'], 'succeeded', sp)
        self.assertAlmostEqual(sp['result']['spectrum']['absorbance'][0], want, places=6)

    def test_j6_sucrose_solution_on_the_prism(self):
        """A 10 % w/w sucrose solution on the Abbemat prism reads the OIV/ICUMSA table value at 20 C (1.347824), not water."""
        lab = make_lab([ABB])
        w = lab.backend.world

        def cl(*a):
            r = lab.chemlab(*a)
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
            return r
        w.new_container('suc', BOTTLE, w.parse_location('analysis_pad:P1'), label='suc', masses={'water': 0.045, 'sucrose': 0.005}, cap='off')
        w.containers['suc'].info['dissolved'] = {'sucrose'}
        cl('robot', 'goto', 'analysis')
        cl('run', ABB, 'open', 'lid')
        cl('run', ABB, 'clean', '--wait')
        cl('robot', 'pipette', '--from', 'suc', '--to', BL.PRISM_ID, '--volume', '1mL')
        n = [x for x in w.bridges[ABB].notes if x.get('solution')][-1]
        self.assertEqual(n['registered'], 'prism')
        self.assertAlmostEqual(n['args']['mass_fraction'], 0.1, places=5)              # (a little water evaporates on the way)
        cl('run', ABB, 'close', 'lid')
        cl('run', ABB, 'set-temp', '20C', '--wait')
        r = cl('run', ABB, 'measure', '--wait')
        self.assertIn('1.3478', r.out)
        rec = [x for x in w.bridges[ABB].notes if x.get('measured') == 'refractive_index'][-1]
        from chemlab.hosts import import_runtime
        want = import_runtime('asset_runtime.antonpaar_abbematadvanced').sucrose_n20(100.0 * n['args']['mass_fraction'])
        self.assertAlmostEqual(rec['index'], round(want, 6), places=6)

    @staticmethod
    def _oiml(p):
        from chemlab.hosts import import_runtime
        return import_runtime('asset_runtime.antonpaar_dma5002').ethanol_water_density(p, 20.0)


if __name__ == '__main__':
    unittest.main()
