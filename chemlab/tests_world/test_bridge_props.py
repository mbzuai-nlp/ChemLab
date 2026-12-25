"""Property meters, rheometer, calorimeter, titrators, pycnometer, turbidimeter, Kjeldahl unit and SC-XRD in the material world
(chemlab/world/bridges_props.py): the cited models give the textbook numbers, what the manuals imply is
refused, and what the runtimes measure is what is in the ledger.

    cd chemlab/tests_world && python -m unittest test_bridge_props      (about 1-2 min)
"""
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import bridges_props as BP              # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

BOTTLE = 'labware.duran_gl45_100ml_clear'


def make_lab(ids):
    cfg = single(list(ids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_props_'), cfg, sandbox=False)


class Models(unittest.TestCase):
    """The cited models (no lab)."""

    def test_colligative_nacl_and_sucrose(self):
        # 1.000 mol/kg NaCl: Hamer & Wu 1972 phi = 0.936 -> aw = exp(-0.018015 * 2 * 0.936) = 0.9668 (Robinson & Stokes: 0.9669)
        col = BP.colligative({'water': 1.0, 'sodium_chloride': 1.0 * S.molar_mass('sodium_chloride')})
        self.assertAlmostEqual(col['osmolality_mol_kg'] / 2.0, 0.936, delta=0.008)
        self.assertAlmostEqual(col['aw'], 0.9668, delta=0.0010)
        # sucrose is strongly non-ideal (phi > 1): 2 mol/kg reads below the ideal aw
        suc = BP.colligative({'water': 1.0, 'sucrose': 2.0 * S.molar_mass('sucrose')})
        self.assertLess(suc['aw'], math.exp(-0.018015 * 2.0) - 0.005)
        self.assertIsNone(BP.colligative({'ethanol': 0.01}))

    def test_viscosity_and_tension_of_water(self):
        pts = BP.viscosity_points({'water': 1.0})[0]
        eta25 = min(pts, key=lambda p: abs(p[0] - 298.15))
        self.assertAlmostEqual(eta25[1] * 1e3, 0.890, delta=0.02)                 # mPa s at 25 C (Cheng 2008 / IAPWS)
        self.assertAlmostEqual(BP.iapws_water_tension(298.15) * 1e3, 71.97, delta=0.05)   # IAPWS R1-76(2014)

    def test_turbidity_and_kjeldahl_rules(self):
        ntu, _ = BP.turbidity({'water': 0.019, 'formazin': 0.001}, 0.0)
        self.assertAlmostEqual(ntu, 200.0, delta=2.0)
        self.assertEqual(BP.turbidity({'water': 0.02}, 0.0)[0], 0.0)
        self.assertIsNone(BP.turbidity({'water': 0.02}, 0.001)[0])                 # other suspended solids: no model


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

    def run_all(self, *cmds):
        for c in cmds:
            self.cl(*c.split())


class AquaLab(Base):
    IDS = ('aqualab_4te',)

    def test_cup_refusals_and_reading(self):
        b = self.w.bridges['aqualab_4te']
        self.w.new_container('sol', BOTTLE, self.w.parse_location('analysis_pad:P1'), label='sol', cap='off',
                             masses={'water': 0.02, 'sodium_chloride': 1.5 * 0.02 * S.molar_mass('sodium_chloride')})
        self.run_all('robot goto analysis')
        self.cl('robot', 'pick', 'aw_cup_previous', ok=False, code='LID_CLOSED')
        self.run_all('panel aqualab_4te switch lever OPEN', 'run aqualab_4te open lid', 'robot pick aw_cup_previous', 'robot place props_drawer:M19',
                     'robot pick aw_cup_1', 'robot place analysis_pad:P4', 'robot pipette --from sol --to aw_cup_1 --volume 8mL',
                     'robot pick aw_cup_1')
        self.cl('robot', 'place', 'aqualab_4te:chamber', ok=False, code='OVERFILLED')            # more than half of the 14 mL cup
        self.run_all('robot place analysis_pad:P4', 'robot pick aw_cup_2', 'robot place analysis_pad:P5',
                     'robot pipette --from sol --to aw_cup_2 --volume 5mL', 'robot pick aw_cup_2', 'robot place aqualab_4te:chamber',
                     'run aqualab_4te close lid', 'panel aqualab_4te switch lever READ', 'wait 5min')
        m = b.measurements()[-1]
        self.assertEqual(m['container'], 'aw_cup_2')
        self.assertAlmostEqual(m['aw'], m['aw_truth'], delta=0.003)                               # the 4TE's +-0.003
        self.assertAlmostEqual(m['aw_truth'], 0.9492, delta=0.002)                                # 1.5 mol/kg NaCl


class Turbidimeter(Base):
    IDS = ('hach_tl2300epa',)

    def test_cell_refusals_and_reading(self):
        b = self.w.bridges['hach_tl2300epa']
        self.w.new_container('fz', BOTTLE, self.w.parse_location('analysis_pad:P1'), label='fz', masses={'formazin': 0.02}, cap='off')
        self.w.new_container('dw', BOTTLE, self.w.parse_location('analysis_pad:P2'), label='dw', masses={'water': 0.08}, cap='off')
        self.w.new_container('cell2', BP.TL_CELL_TYPE, self.w.parse_location('analysis_pad:P3'), label='cell', cap='off')
        self.run_all('robot goto analysis', 'run hach_tl2300epa open lid', 'robot pick tl_cell_previous', 'robot place analysis_pad:P4',
                     'robot pipette --from fz --to cell2 --volume 1mL', 'robot pick cell2')
        self.cl('robot', 'place', 'hach_tl2300epa:holder', ok=False, code='UNCAPPED')
        self.run_all('robot place analysis_pad:P3', 'robot recap cell2', 'robot pick cell2')
        self.cl('robot', 'place', 'hach_tl2300epa:holder', ok=False, code='TOO_LITTLE')
        self.run_all('robot place analysis_pad:P3', 'robot uncap cell2', 'robot pick dw', 'robot pour --to cell2 --volume 19mL',
                     'robot place analysis_pad:P2', 'robot recap cell2', 'robot pick cell2', 'robot place hach_tl2300epa:holder',
                     'run hach_tl2300epa close lid', 'wait 60min', 'run hach_tl2300epa measure --wait')
        m = b.measurements()[-1]
        self.assertEqual(m['container'], 'cell2')
        self.assertAlmostEqual(m['ntu'], m['ntu_truth'], delta=0.02 * m['ntu_truth'] + 0.01)


class Kjeldahl(Base):
    IDS = ('velp_udk159',)

    def test_tube_refusals_distillation_and_next_tube(self):
        b = self.w.bridges['velp_udk159']
        nh4 = 0.001 * S.molar_mass('ammonium_chloride')                                            # 1 mmol = 14.0 mg N
        self.w.new_container('nh4', BOTTLE, self.w.parse_location('analysis_pad:P1'), label='nh4', cap='off',
                             masses={'water': 0.05, 'ammonium_chloride': nh4})
        self.run_all('robot goto analysis')
        self.cl('robot', 'pick', 'kjeldahl_tube_previous', ok=False, code='DOOR_CLOSED')
        self.run_all('run velp_udk159 open door', 'wait 10')
        self.cl('robot', 'pick', 'kjeldahl_tube_previous', ok=False, code='CLAMPED')
        self.run_all('call velp_udk159 tube.set_clamped --clamped false', 'wait 5', 'robot pick kjeldahl_tube_previous',
                     'robot place props_drawer:M19', 'robot pick kjeldahl_tube_1', 'robot place analysis_pad:P4', 'robot pick nh4',
                     'robot pour --to kjeldahl_tube_1 --volume 50mL', 'robot place analysis_pad:P1', 'robot pick kjeldahl_tube_1',
                     'robot place velp_udk159:tube', 'call velp_udk159 tube.set_clamped --clamped true', 'wait 5', 'run velp_udk159 close door',
                     'wait 10', 'run velp_udk159 start', 'wait 20min')
        m = b.measurements()[-1]
        self.assertEqual(m['measured'], 'succeeded')
        self.assertAlmostEqual(m['nitrogen_kg'] * 1e6, 14.0, delta=0.4)
        tube = self.w.containers['kjeldahl_tube_1']
        self.assertEqual(tube.masses.get('ammonium_chloride', 0.0), 0.0)                         # the ammonia distilled off
        self.assertGreater(tube.masses.get('sodium_hydroxide', 0.0), 0.0)                        # the unit's NaOH is in the tube
        self.run_all('run velp_udk159 open door', 'wait 10', 'call velp_udk159 tube.set_clamped --clamped false', 'wait 5',
                     'robot pick kjeldahl_tube_1', 'robot place analysis_pad:P4')
        self.assertEqual(self.lab.chemlab('read', 'velp_udk159', 'cycle.phase').exit_code, 0)
        self.assertEqual(b.ev('cycle.phase')['cycle.phase'], 'idle')                             # ready for the next tube


class Pycnometer(Base):
    IDS = ('antonpaar_ultrapyc5000',)

    def test_cell_refusals_and_density(self):
        b = self.w.bridges['antonpaar_ultrapyc5000']
        if not b.ev('volume.calibrated')['volume.calibrated']:
            c, v = b.host.cell, b.host.ref
            b.ev_invoke('volume.calibrate', dict(blank_ratio=c / v, sphere_ratio=0.8 * c / v, sphere_volume_m3=0.2 * c))
        self.w.new_container('wet', 'labware.antonpaar_ultrapyc_cell_medium', self.w.parse_location('characterization_pad:P3'), label='wet',
                             masses={'sucrose': 0.01, 'water': 0.002})
        cell = self.w.containers['pyc_cell_1']
        cell.add('sodium_chloride', 0.012)
        cell.add('sucrose', 0.008)
        self.run_all('robot goto characterization', 'robot pick pyc_cell_previous', 'robot place characterization_pad:P1', 'robot pick wet')
        self.cl('robot', 'place', 'antonpaar_ultrapyc5000:cup', ok=False, code='WET')
        self.run_all('robot place characterization_pad:P3', 'robot goto analysis', 'robot pick pyc_cell_1', 'robot goto characterization',
                     'robot place antonpaar_ultrapyc5000:cup', 'run antonpaar_ultrapyc5000 load', 'run antonpaar_ultrapyc5000 method mass=20g',
                     'run antonpaar_ultrapyc5000 start', 'wait 30min')
        m = b.measurements()[-1]
        truth = 0.020 / (0.012 / S.density('sodium_chloride') + 0.008 / S.density('sucrose'))
        self.assertAlmostEqual(m['density_truth_kg_m3'], truth, delta=0.01)
        self.assertAlmostEqual(m['density_kg_m3'], truth, delta=0.5)
        self.cl('robot', 'pick', 'pyc_cell_1', ok=False, code='NO_ACCESS')                       # the cell is closed


class Osmometer(Base):
    IDS = ('knauer_k7400s',)

    def test_tube_volume_rule(self):
        self.w.new_container('sol', BOTTLE, self.w.parse_location('analysis_pad:P1'), label='sol', cap='off',
                             masses={'water': 0.02, 'sodium_chloride': 0.15 * 0.02 * S.molar_mass('sodium_chloride')})
        self.run_all('robot goto analysis', 'call knauer_k7400s head.position --position raised', 'robot pick osmo_tube_previous',
                     'robot place props_drawer:M19', 'robot pick osmo_tube_1', 'robot place analysis_pad:P3',
                     'robot pipette --from sol --to osmo_tube_1 --volume 0.2mL', 'robot pick osmo_tube_1')
        self.cl('robot', 'place', 'knauer_k7400s:head', ok=False, code='WRONG_VOLUME')


class Tensiometer(Base):
    IDS = ('biolin_sigma700',)

    def test_door_rule(self):
        self.run_all('robot goto characterization')
        if (self.w.bridges['biolin_sigma700'].ev('door.angle_rad')['door.angle_rad'] or 0.0) < BP.SIGMA_ACCESS_RAD:
            self.cl('robot', 'pick', 'sigma_vessel_previous', ok=False, code='NO_ACCESS')


class OmnisHead(Base):
    """The titration head on its support rod is slid by hand (raise-probe / lower-probe metrohm_omnis)."""
    IDS = ('metrohm_omnis',)

    def test_head_rules(self):
        from chemlab.world import part_moves_world as PMW
        if not (PMW.OMNIS_HEAD and os.environ.get('CHEMLAB_PART_MOVES', '1') == '1'):
            self.skipTest('CHEMLAB_OMNIS_HEAD=0')
        w = self.w
        self.assertIn('beaker_omnis_previous', w.containers)
        self.run_all('robot goto analysis')
        self.cl('robot', 'pick', 'beaker_omnis_previous', ok=False, code='HEAD_DOWN')          # the day starts with the head down in the previous beaker
        r = self.cl('robot', 'raise-probe', 'metrohm_omnis')
        self.assertIn('raised 120 mm', r.out)
        self.assertAlmostEqual(PMW.value(w, 'metrohm_omnis:head'), 0.12)
        self.run_all('robot pick beaker_omnis_previous', 'robot place analysis_pad:P2', 'run metrohm_omnis power on',
                     'robot pick beaker_omnis_previous', 'robot place metrohm_omnis:stirrer',
                     'run metrohm_omnis connect electrode=omnis_electrode_1 cell=beaker_omnis_previous', 'run metrohm_omnis titrant 0.1M --cylinder 50mL',
                     'run metrohm_omnis method mode=dynamic increment=50uL max=45mL rate=2mL/min hold=1s tolerance=0V', 'run metrohm_omnis stir 300rpm')
        self.cl('run', 'metrohm_omnis', 'start', ok=False, code='HEAD_RAISED')                 # electrode and tip above the liquid
        PMW.apply_measured(w, 'metrohm_omnis:head', 0.030)                                     # a lowering that stopped 30 mm short: neither down nor raised
        self.cl('run', 'metrohm_omnis', 'start', ok=False, code='HEAD_RAISED')
        self.cl('robot', 'pick', 'beaker_omnis_previous', ok=False, code='HEAD_DOWN')
        r = self.cl('robot', 'lower-probe', 'metrohm_omnis')
        self.assertIn('stand in beaker_omnis_previous', r.out)
        self.assertAlmostEqual(PMW.value(w, 'metrohm_omnis:head'), 0.0)
        self.cl('robot', 'pick', 'beaker_omnis_previous', ok=False, code='HEAD_DOWN')
        self.run_all('run metrohm_omnis start')
        self.cl('robot', 'raise-probe', 'metrohm_omnis', ok=False, code='BUSY')                # the electrode stays in while it titrates
        self.run_all('run metrohm_omnis wait --max 2h', 'robot raise-probe metrohm_omnis', 'robot pick beaker_omnis_previous')


class Crystals(unittest.TestCase):
    def test_plugin_registered(self):
        for iid in ('aqualab_4te', 'hach_tl2300epa', 'knauer_k7400s', 'antonpaar_mcr503', 'antonpaar_ultrapyc5000', 'biolin_sigma700',
                    'rigaku_xtalabsynergy', 'ika_c6000', 'metrohm_omnis', 'velp_udk159'):
            self.assertIn(iid, BP.BRIDGES)


if __name__ == '__main__':
    unittest.main()
