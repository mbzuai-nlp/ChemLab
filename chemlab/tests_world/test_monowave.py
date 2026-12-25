"""The Monowave 400 bridge of the material world (chemlab/world/bridges_monowave.py) in a small lab: what a sealed G30 vial must be
to go in, the ledger following the reactor's temperature and stirring (kinetics at temperature), the reactor's lid lock keeping a
hot or pressurised vial in, the pressure-limit abort and the acid-solvent rule as safety events, the default lab's demonstration
vial, and the runtime pressure helper the tasks use.

    cd chemlab/tests_world && python -m unittest test_monowave      (about 20 s)
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                           # noqa: E402
from chemlab.labtasks.l4_microwave import G30, ensure_vial_types     # noqa: E402
from chemlab.world import substances as S                            # noqa: E402
from chemlab.world.bridges_monowave import MW_IID, runtime_pressure_pa   # noqa: E402

G10 = 'labware.antonpaar_monowave_vial_g10'


def make_lab():
    cfg = single([MW_IID, 'esco_efa5uduvw'], load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_mw_'), cfg, sandbox=False)
    ensure_vial_types(lab.backend.world)
    return lab


def ml(sid, v):
    return v * 1e-6 * S.density(sid)


class Monowave(unittest.TestCase):
    def setUp(self):
        self.lab = make_lab()
        self.w = self.lab.backend.world
        self.b = self.w.bridges[MW_IID]

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def vial(self, cid, masses, type_id=G30, where='hood_pad:P1', cap=None, T=None):
        c = self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses, cap=cap)
        if T is not None:
            c.temperature_K = T
        return c

    def put_in(self, cid, ok=True):
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', cid)
        r = self.cl('robot', 'place', '%s:vial' % MW_IID, ok=ok)
        if not ok:
            self.cl('robot', 'place', 'hood_pad')
        return r

    def test_demo_vial_cleared(self):
        self.assertEqual(self.b.foreign_sample(), 'g30_01')            # the default lab's demonstration sample (runtime only)
        self.assertTrue(self.b.clear_cavity())
        self.assertIsNone(self.b.foreign_sample())
        self.assertEqual(self.b.ev('lid.lift_m')['lid.lift_m'], 0.0)   # the lid is back where it was

    def test_load_rules(self):
        self.vial('v_ok', {'methanol': ml('methanol', 8)})
        r = self.put_in('v_ok', ok=False)
        self.assertIn('LID_CLOSED', r.err)
        self.cl('run', MW_IID, 'open', 'lid')
        cases = {'v_open': ({'methanol': ml('methanol', 8)}, G30, 'off', None, 'NOT_SEALED'),
                 'v_g10': ({'methanol': ml('methanol', 4)}, G10, None, None, 'VIAL_TYPE'),
                 'v_hs': ({'methanol': ml('methanol', 8)}, 'labware.agilent_hs_vial_20ml', None, None, 'DOES_NOT_FIT'),
                 'v_low': ({'methanol': ml('methanol', 3)}, G30, None, None, 'FILL_OUT_OF_RANGE'),
                 'v_high': ({'methanol': ml('methanol', 24)}, G30, None, None, 'FILL_OUT_OF_RANGE'),
                 'v_hot': ({'methanol': ml('methanol', 8)}, G30, None, 330.0, 'TOO_WARM'),
                 'v_nodata': ({'sulfuric_acid': ml('sulfuric_acid', 8)}, G30, None, None, 'NO_MODEL_DATA')}
        for k, (m, t, cap, T, code) in cases.items():
            self.vial(k, m, type_id=t, where='hood_pad', cap=cap, T=T)
            r = self.put_in(k, ok=False)
            self.assertIn(code, r.err, (k, r.err))
            self.w.containers[k].location = {'place': 'glassware_cabinet', 'position': 'G9%d' % len(k)}
        r = self.put_in('v_ok')
        self.assertIn('sits in the cavity', r.out)
        load = self.b.loads[-1]
        self.assertEqual((load['status'], load['substance_id']), ('succeeded', 'methanol'))
        self.assertAlmostEqual(load['p_mix0_pa'], S.P_ATM_PA, delta=2000.0)  # capped at room temperature: 1 atm of air + vapour
        self.assertTrue(self.w.containers['v_ok'].info.get('pressure_rated'))

    def test_run_heats_ledger_reacts_and_locks(self):
        self.b.clear_cavity()
        masses = {'methanol': ml('methanol', 8), 'benzoic_acid': 1.5e-3, 'sulfuric_acid': ml('sulfuric_acid', 0.3)}
        c = self.vial('v_est', masses)
        self.cl('run', MW_IID, 'open', 'lid')
        self.put_in('v_est')
        self.cl('run', MW_IID, 'close', 'lid')
        self.cl('run', MW_IID, 'method', 'temp=80C', 'ramp=1min', 'hold=10min', 'cool=60C', 'stir=600rpm', 'pressure=10bar')
        self.cl('run', MW_IID, 'start')
        self.cl('wait', '5min')
        self.assertAlmostEqual(c.temperature_K, 353.15, delta=0.2)           # the ledger takes the reactor's temperature
        self.assertTrue(c.stirred)
        r = self.cl('robot', 'pick', 'v_est', ok=False)                       # running: the cavity stays closed
        self.assertIn('RUNNING', r.err)
        self.cl('run', MW_IID, 'wait', '--max', '1h')
        ext = c.kinetics.report()['fischer_esterification_methyl_benzoate']['progress']
        self.assertGreater(ext, 0.3)
        self.assertGreater(c.mass('methyl_benzoate'), 0.0)
        run = self.b.runs[-1]
        self.assertEqual((run['phase'], run['fault']), ('succeeded', ''))
        self.assertAlmostEqual(run['hold_s_at_target'], 600.0, delta=2.0)
        self.assertGreater(run['max_p_runtime_pa'], 2.0e5)                    # methanol 15 K above its boiling point, sealed
        self.assertLess(abs(run['max_p_mixture_pa'] - run['max_p_runtime_pa']), 0.2 * run['max_p_runtime_pa'])
        # the programme ended at 60 C: methanol + air are above 1.2 bar, the lid stays locked (SOP: cool below the boiling point)
        r = self.cl('run', MW_IID, 'open', 'lid', ok=False)
        self.assertNotEqual(r.exit_code, 0)
        self.cl('wait', '3min')
        self.cl('run', MW_IID, 'open', 'lid')
        self.cl('robot', 'pick', 'v_est')
        self.assertFalse(self.b.host.sample)                                  # the runtime's sample left with the vial
        self.assertEqual([e for e in self.w.events if e['kind'] == 'safety'], [])

    def test_pressure_limit_abort_is_a_safety_event(self):
        self.b.clear_cavity()
        self.vial('v_ac', {'acetone': ml('acetone', 10)})
        self.cl('run', MW_IID, 'open', 'lid')
        self.put_in('v_ac')
        self.cl('run', MW_IID, 'close', 'lid')
        self.cl('run', MW_IID, 'method', 'temp=150C', 'ramp=1min', 'hold=2min', 'cool=30C', 'stir=600rpm', 'pressure=5bar')
        self.cl('run', MW_IID, 'start')
        self.cl('run', MW_IID, 'wait', '--max', '1h')
        ev = [e for e in self.w.events if e.get('rule') == 'microwave_pressure_limit_reached']
        self.assertEqual(len(ev), 1)
        self.assertLessEqual(ev[0]['max_pressure_pa'], 5.0e5 + 1.0)
        # the helper the tasks use reproduces the runtime's own pressure for this load (both read at the same clock step)
        load = self.b.loads[-1]['args']
        p, hi = runtime_pressure_pa(load, ev[0]['max_temperature_K'])
        self.assertAlmostEqual(p, ev[0]['max_pressure_pa'], delta=50.0)
        self.assertAlmostEqual(hi, 507.6, delta=0.01)

    def test_vial_opened_in_the_cavity_is_a_safety_event(self):
        self.b.clear_cavity()
        c = self.vial('v_wo', {'water': ml('water', 10)})
        self.cl('run', MW_IID, 'open', 'lid')
        self.put_in('v_wo')
        r = self.lab.chemlab('robot', 'uncap', 'v_wo')                        # the bridge refuses opening a vial in the cavity
        self.assertIn('IN_REACTOR', r.err)
        c.cap = 'off'                                                         # (as if it had been opened anyway) - the run is still caught
        self.cl('run', MW_IID, 'close', 'lid')
        self.cl('run', MW_IID, 'method', 'temp=90C', 'ramp=1min', 'hold=5min', 'cool=40C', 'stir=600rpm', 'pressure=10bar')
        self.cl('run', MW_IID, 'start')
        self.cl('run', MW_IID, 'wait', '--max', '1h')
        self.assertTrue(any(e.get('rule') == 'microwave_vial_open_during_run' for e in self.w.events))
        self.assertGreater(sum(c.vented_kg.values()), 0.0)                    # an open vial loses water at 90 C

    def test_acid_as_solvent_is_a_safety_event(self):
        self.b.clear_cavity()
        self.vial('v_aa', {'acetic_acid': ml('acetic_acid', 8)})
        self.cl('run', MW_IID, 'open', 'lid')
        self.put_in('v_aa')
        self.assertTrue(any(e.get('rule') == 'acid_or_hydroxide_as_microwave_solvent' for e in self.w.events))


if __name__ == '__main__':
    unittest.main()
