"""The particle, pore and surface characterisation bridges (chemlab/world/bridges_size.py): PSA 1190 laser
diffraction, Litesizer DLS, SAXSpace, Autosorb 6100, TURBISCAN LAB and DVS Resolution measure what the material world holds - the
PSD of the powder book (world/powder.py), cited optical / sorption data - and refuse what their manuals rule out.

    cd chemlab/tests_world && python -m unittest test_bridge_size      (about 1 min)
"""
import json
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import bridges_size as BS               # noqa: E402
from chemlab.world import powder as W                      # noqa: E402

PSA, DLS, SAXS, ASORB, TS, DVS = (BS.PSA, BS.DLS, BS.SAXS, BS.ASORB, BS.TSCAN, BS.DVS)
BOTTLE = 'labware.duran_gl45_100ml_clear'


def make_lab(ids):
    cfg = single(list(ids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_size_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IDS = ()

    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(cls.IDS)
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

    def job(self, *a):
        r = self.cl(*(list(a) + ['--json']))
        return json.loads(r.out)['job']

    def powder(self, cid, sid, kg, d50, sg=1.8, where='characterization_pad:P1'):
        c = self.w.new_container(cid, BOTTLE, self.w.parse_location(where), label=cid, masses={sid: kg}, cap='off')
        W.set_psd(c, sid, W.lognormal(d50, sg, psi=W.MILLED_PSI, origin='test'), note='test')
        return c


class Optics(unittest.TestCase):
    def test_cited_dispersion_formulas(self):
        # NaCl at 632.8 nm: 1.5416 (Li 1976 fit as tabulated), fused silica 1.4570 (Malitson 1965), calcite o 1.6557 (Ghosh 1999)
        self.assertAlmostEqual(BS.sellmeier_n('nacl', 632.8e-9), 1.5416, places=3)
        self.assertAlmostEqual(BS.sellmeier_n('fused_silica', 632.8e-9), 1.4570, places=3)
        self.assertAlmostEqual(BS.sellmeier_n('calcite_o', 632.8e-9), 1.6557, places=3)
        self.assertTrue(BS.optics('aspirin')['assumed'])

    def test_bet_isotherm_recovers_the_area(self):
        from chemlab.hosts import import_runtime
        rt = import_runtime('asset_runtime.antonpaar_autosorb6100')
        iso = BS.n2_isotherm(12e3)
        pts = [dict(relative_pressure=x, loading_mol_kg=n) for x, n in iso if 0 < x < 0.5]
        self.assertAlmostEqual(rt.bet_fit(pts)['area_m2_kg'] / 12e3, 1.0, places=3)
        meso = BS.n2_isotherm(500e3, {'pore_volume_m3_kg': 0.75e-3, 'pore_d_m': 6e-9, 'ssa_m2_kg': 498e3})
        vl = BS.N2_M / BS.N2_LIQ_KG_M3
        self.assertAlmostEqual(dict(meso)[0.95] * vl / 0.75e-3, 1.0, delta=0.05)          # pore volume filled by 0.95

    def test_deliquescence(self):
        rh, up = BS.water_isotherm('sodium_chloride', 1000.0)
        below = [u for x, u in zip(rh, up) if x < 0.75]
        self.assertLess(max(below), 0.01)                                                  # a film only below 75.3 % RH
        at80 = next(u for x, u in zip(rh, up) if x >= 0.8)
        self.assertAlmostEqual(at80, 1 / (5.15 * 0.058443), delta=0.15)                    # a_w 0.80 near 5.15 mol/kg (Robinson-Stokes)
        self.assertIsNone(BS.water_isotherm('sucrose', 1000.0))


class PSA1190(Base):
    IDS = (PSA,)

    def test_tank_rules_dissolution_and_optical_model(self):
        b = self.w.bridges[PSA]
        self.powder('caco3', 'calcium_carbonate', 0.01, 4e-6)
        self.cl('robot', 'goto', 'characterization')
        self.assertIn('previous user', self.cl('robot', 'look', 'psa_tank').out)
        self.cl('robot', 'scrape', '--from', 'caco3', '--to', 'psa_tank', '--mass', '0.05g', ok=False, code='LID_CLOSED')
        self.assertTrue(b.prepare_clean())
        self.cl('run', PSA, 'unload')
        nacl = self.w.new_container('nacl', BOTTLE, self.w.parse_location('characterization_pad:P2'), label='nacl',
                                    masses={'sodium_chloride': 0.002}, cap='off')
        r = self.cl('robot', 'scrape', '--from', 'nacl', '--to', 'psa_tank', '--mass', '0.05g')
        self.assertIn('dissolved', r.out)                                                  # 50 mg NaCl in 450 mL water
        self.assertIsNone(b._reg)
        self.cl('robot', 'scrape', '--from', 'caco3', '--to', 'psa_tank', '--mass', '0.05g')
        self.assertEqual(b._reg['main'], 'calcium_carbonate')
        self.cl('run', PSA, 'load')
        o = BS.optics('calcium_carbonate')
        self.cl('run', PSA, 'method', 'n635=%.4f' % o['n635'], 'k635=0.01', 'n830=%.4f' % o['n830'], 'k830=0.01', 'regularization=0.1')
        self.cl('wait', self.job('run', PSA, 'start'), '--max', '5min')
        run = b.runs[-1]
        self.assertEqual(run['phase'], 'succeeded')
        self.assertLess(abs(run['result']['d50_m'] / 4e-6 - 1), 0.05)
        self.cl('robot', 'pour', '--to', 'psa_tank', '--volume', '10mL', ok=False, code='NOTHING_HELD')


class DLSandSAXS(Base):
    IDS = (DLS, SAXS)

    def test_sol_in_a_cuvette_and_the_entered_viscosity(self):
        b = self.w.bridges[DLS]
        self.cl('robot', 'goto', 'characterization')
        lat = self.w.new_container('latex_dil', BOTTLE, self.w.parse_location('characterization_pad:P1'), label='sol dilution',
                                   masses={'water': 0.010}, cap='off')
        W.add(lat, 'silica', 1e-6, W.lognormal(100e-9, 1.12, psi=W.SPHERE_PSI))      # a 100 nm sol, 0.1 mg/g (latex: request R5)
        lat.info['mixed_until'] = self.w.backend.now()
        self.cl('robot', 'pick', 'cuvette_dls_1')
        self.cl('robot', 'place', 'characterization_pad:P2')
        self.cl('robot', 'pipette', '--from', 'latex_dil', '--to', 'cuvette_dls_1', '--volume', '0.5mL')
        self.cl('robot', 'pick', 'cuvette_dls_1')
        self.cl('run', DLS, 'power', 'on')
        self.cl('run', DLS, 'unload')
        self.cl('robot', 'place', '%s:cell' % DLS, ok=False, code='FILL_VOLUME')          # 0.5 mL < 0.85 mL (manual p.25)
        self.cl('robot', 'place', 'characterization_pad:P2')
        self.cl('robot', 'pipette', '--from', 'latex_dil', '--to', 'cuvette_dls_1', '--volume', '0.5mL')
        self.cl('robot', 'pick', 'cuvette_dls_1')
        self.cl('robot', 'place', '%s:cell' % DLS)
        self.cl('run', DLS, 'load')
        self.cl('wait', '360')
        self.cl('run', DLS, 'method', 'temp=25C', 'viscosity=0.890mPa*s', 'ri=1.333', 'angle=90deg')
        self.cl('wait', self.job('run', DLS, 'start'), '--max', '20min')
        run = b.runs[-1]
        self.assertEqual(run['phase'], 'succeeded', run)
        from chemlab.labtasks.l4_size import sol_truth_z
        self.assertLess(abs(run['result']['z_average_m'] / sol_truth_z(100e-9, 1.12) - 1), 0.04)

    def test_latex_standard_pipettes_as_a_dispersion(self):
        b = self.w.bridges[DLS]
        self.cl('robot', 'goto', 'characterization')
        lat = self.w.containers['dls_latex_100nm']
        lat.location = self.w.parse_location('characterization_pad:P5')
        lat.cap = 'off'
        self.w.new_container('lat_dil', BOTTLE, self.w.parse_location('characterization_pad:P6'), label='water', masses={'water': 0.010},
                             cap='off')
        self.cl('robot', 'pipette', '--from', 'dls_latex_100nm', '--to', 'lat_dil', '--volume', '0.1mL')
        self.cl('robot', 'pick', 'cuvette_dls_2')
        self.cl('robot', 'place', 'characterization_pad:P4')
        self.cl('robot', 'pipette', '--from', 'lat_dil', '--to', 'cuvette_dls_2', '--volume', '1mL')
        self.assertGreater(self.w.containers['cuvette_dls_2'].masses.get('polystyrene_latex', 0.0), 0.0)     # water-miscible
        if self.w.containers.get('cuvette_dls_1') is not None and self.w.containers['cuvette_dls_1'].location.get('instrument'):
            self.cl('run', DLS, 'unload')
            self.cl('robot', 'pick', 'cuvette_dls_1')
            self.cl('robot', 'place', 'characterization_pad:P3')
        else:
            self.cl('run', DLS, 'power', 'on')
            self.cl('run', DLS, 'unload')
        self.cl('robot', 'pick', 'cuvette_dls_2')
        self.cl('robot', 'place', '%s:cell' % DLS)
        reg = [n for n in b.notes if n.get('registered')][-1]
        self.assertEqual(set(reg['species']), {'polystyrene_latex'})
        self.assertAlmostEqual(reg['particle_kg'], 0.01 * self.w.containers['cuvette_dls_2'].masses['polystyrene_latex'], places=12)
        self.cl('robot', 'pick', 'cuvette_dls_2')                                         # the holder is free again for the next test
        self.cl('robot', 'place', 'characterization_pad:P4')

    def test_saxs_bench_vial(self):
        self.cl('robot', 'goto', 'characterization')
        v = self.w.new_container('saxs_vial', 'labware.agilent_vial_2ml_screw', self.w.parse_location('characterization_pad:P3'),
                                 label='sol', masses={'water': 0.001, 'polystyrene_latex': 5e-4}, cap='off')
        self.assertTrue(v)
        self.cl('robot', 'pick', 'saxs_vial')
        self.cl('robot', 'place', '%s:bench' % SAXS)
        b = self.w.bridges[SAXS]
        reg = [n for n in b.notes if n.get('registered')]
        self.assertTrue(reg)
        comp = reg[-1]['args']['components'][0]['model_parameters']
        self.assertEqual(comp['material'], 'polystyrene')
        self.assertAlmostEqual(comp['radius_m'], 50e-9, delta=3e-9)


class Autosorb(Base):
    IDS = (ASORB,)

    def test_tube_registration_and_bed_volume(self):
        b = self.w.bridges[ASORB]
        self.powder('alu', 'aluminium_oxide', 0.01, 2e-6)
        self.cl('robot', 'goto', 'characterization')
        self.cl('robot', 'scrape', '--from', 'alu', '--to', 'autosorb_tube_2', '--mass', '0.3g', ok=False, code='TUBE_ON_PORT')
        self.cl('run', ASORB, 'unload', '--cell', '2')
        r = self.cl('robot', 'scrape', '--from', 'alu', '--to', 'autosorb_tube_2', '--mass', '0.3g')
        self.assertIn('station 2 holds', r.out)
        reg = b.reg[1]
        truth = W.bet_surface(W.get(self.w.containers['autosorb_tube_2'], 'aluminium_oxide'), 'aluminium_oxide')
        self.assertAlmostEqual(reg['bet_m2_kg'] / truth, 1.0, places=6)
        st = b.host.stations[1]['sample']
        self.assertTrue(st['reference_id'].startswith('world:'))
        self.assertAlmostEqual(st['true_dry_mass_kg'], self.w.containers['autosorb_tube_2'].masses['aluminium_oxide'], places=12)


class Turbiscan(Base):
    IDS = (TS,)

    def test_vial_volume_rule_and_world_inputs(self):
        b = self.w.bridges[TS]
        self.cl('robot', 'goto', 'characterization')
        v = self.w.containers['ts_vial_1']
        v.add('water', 0.0015)
        self.cl('robot', 'pick', 'ts_vial_1')
        self.cl('robot', 'place', '%s:cell' % TS, ok=False, code='FILL_VOLUME')           # 1.5 mL < 2 mL (data sheet)
        self.cl('robot', 'place', 'characterization_pad:P3')
        v.add('water', 0.0165)
        W.add(v, 'calcium_carbonate', 0.3e-3, W.lognormal(6e-6, 1.5))
        self.cl('robot', 'pick', 'ts_vial_1')
        self.cl('robot', 'place', '%s:cell' % TS)
        reg = [n for n in b.notes if n.get('registered')][-1]
        a = reg['args']
        self.assertAlmostEqual(a['particle_diameter_m'], 6e-6, delta=0.2e-6)
        self.assertAlmostEqual(a['particle_density_kg_m3'], 2710.0, places=3)
        self.assertLess(reg['stokes_velocity_m_s'], 0)


class DVSResolution(Base):
    IDS = (DVS,)

    def test_pan_access_and_sorption_data(self):
        b = self.w.bridges[DVS]
        self.powder('salt', 'sodium_chloride', 0.002, 50e-6)
        self.powder('sugar', 'sucrose', 0.002, 50e-6, where='characterization_pad:P2')
        self.cl('robot', 'goto', 'characterization')
        r = self.cl('robot', 'scrape', '--from', 'sugar', '--to', 'dvs_pan', '--mass', '5mg')
        self.assertIn('no water-sorption data', r.out)
        self.assertIsNone(b.reg)
        self.w.containers['dvs_pan'].add('sucrose', -self.w.containers['dvs_pan'].masses['sucrose'])
        self.cl('robot', 'scrape', '--from', 'salt', '--to', 'dvs_pan', '--mass', '5mg')
        self.assertEqual(b.reg['main'], 'sodium_chloride')
        self.assertAlmostEqual(b.reg['drh'], 0.7529)
        self.assertEqual(b.host.reference['conditions']['temperature_k'], 298.15)


class PoreDIAChemFT4(Base):
    IDS = (BS.PMAST, BS.DIA, BS.ACHEM, BS.FT4)

    def test_poremaster_curve(self):
        b = self.w.bridges[BS.PMAST]
        self.powder('cc', 'calcium_carbonate', 0.01, 20e-6)
        self.cl('robot', 'goto', 'characterization')
        self.cl('robot', 'scrape', '--from', 'cc', '--to', 'poremaster_penetrometer', '--mass', '0.3g')
        self.assertIsNotNone(b.reg)
        eps = b.reg['eps']
        self.assertAlmostEqual(b.reg['total_m3_kg'], eps / (1 - eps) / 2710.0, delta=0.02 * eps / (1 - eps) / 2710.0)
        curve = BS.hg_intrusion(W.lognormal(20e-6, 1.8), 'calcium_carbonate', 2710.0, eps)
        D_half = -4 * BS.HG_GAMMA_N_M * math.cos(math.radians(BS.HG_THETA_DEG)) / next(P for P, v in curve if v >= curve[-1][1] / 2)
        self.assertAlmostEqual(D_half / ((2 / 3) * eps / (1 - eps) * 20e-6), 1.0, delta=0.15)        # median throat = Kozeny-Carman D_h

    def test_dia_shape_and_soluble(self):
        b = self.w.bridges[BS.DIA]
        self.cl('robot', 'goto', 'characterization')
        self.powder('cc2', 'calcium_carbonate', 0.01, 60e-6)
        self.cl('run', BS.DIA, 'unload')
        r = self.cl('robot', 'scrape', '--from', 'cc2', '--to', 'dia_tank', '--mass', '0.05g')
        self.assertIn('previous user', r.out)                                             # the default lab's sand is still in the tank
        self.assertIsNone(b.reg)
        self.assertEqual(BS.shape_quantiles(1.0)[0][1], 0.98)

    def test_autochem_palladium_dispersion(self):
        b = self.w.bridges[BS.ACHEM]
        self.cl('robot', 'goto', 'characterization')
        c = self.w.new_container('pd', BOTTLE, self.w.parse_location('characterization_pad:P3'), label='Pd black', masses={'palladium': 0.001},
                                 cap='off')
        self.cl('robot', 'scrape', '--from', 'pd', '--to', 'autochem_tube', '--mass', '0.1g')
        tube = self.w.containers['autochem_tube']
        d32 = W.sauter(W.get(tube, 'palladium'))
        want = 6 * (14.70 / 7.87) * 1e-10 / d32 * tube.masses['palladium'] / 0.10642
        self.assertAlmostEqual(b.reg['capacity_mol'] / want, 1.0, places=3)
        self.assertTrue(c)

    def test_ft4_cited_material_only(self):
        b = self.w.bridges[BS.FT4]
        self.cl('robot', 'goto', 'characterization')
        self.powder('zn', 'zinc_oxide', 0.03, 5e-6, where='characterization_pad:P4')
        r = self.cl('robot', 'scrape', '--from', 'zn', '--to', 'ft4_vessel', '--mass', '20g')
        self.assertIn('no flow data', r.out)


if __name__ == '__main__':
    unittest.main()
