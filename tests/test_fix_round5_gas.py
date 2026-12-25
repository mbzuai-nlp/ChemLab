"""Material world (2026-10-28, agent gas): trusted host entries the material world's gas network needs.

* P-702CV 1.3.2 host_set_upstream: the upstream volume / pressure the controller sees follows the host's gas network.
* CEM W-202A 1.0.1 host_set_supply: the supply gas and pressures follow the real lines also while flowing.

    cd Chemistry-Sim && <matterix python> -m pytest tests/test_fix_round5_gas.py -q
"""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import basic40_runtime_automation as A  # noqa: E402
from asset_runtime import bronkhorst_cemw as C  # noqa: E402

CTOR = dict(control_gain_per_Pa_s=1e-06, downstream_absolute_pressure_Pa=101325.0, inflow_mol_s=0.0, initial_upstream_absolute_pressure_Pa=301325.0,
            pressure_reference_Pa=101325.0, temperature_K=293.15, upstream_volume_m3=0.001, valve_conductance_mol_s_Pa=1e-08)


class P702CVHostSetUpstream(unittest.TestCase):
    def test_volume_and_pressure_follow_the_host(self):
        rt = A.P702CVRuntime('bpr', **CTOR)
        out = rt.host_set_upstream(volume_m3=0.0002, absolute_pressure_Pa=150000.0)
        self.assertAlmostEqual(out['upstream_absolute_pressure_pa'], 150000.0)
        s = rt.debug_snapshot()
        self.assertAlmostEqual(s['configuration']['upstream_volume_m3'], 0.0002)
        self.assertAlmostEqual(s['state']['process.upstream_moles_mol'], 150000.0 * 0.0002 / (A.P702CV_GAS_CONSTANT * 293.15), places=12)
        # a step with inflow now integrates on the new volume: dp = R T / V * q dt (valve closed)
        rt.set_boundary(inflow_mol_s=1e-4, downstream_absolute_pressure_Pa=101325.0)
        rt.step(1.0, world_time_s=1.0)
        p = rt.debug_snapshot()['state']['process.upstream_absolute_pressure_pa']
        self.assertAlmostEqual(p, 150000.0 + A.P702CV_GAS_CONSTANT * 293.15 / 0.0002 * 1e-4, delta=1e-6)

    def test_pressure_only_keeps_the_volume_and_bad_input_is_refused(self):
        rt = A.P702CVRuntime('bpr', **CTOR)
        rt.host_set_upstream(absolute_pressure_Pa=120000.0)
        self.assertAlmostEqual(rt.debug_snapshot()['configuration']['upstream_volume_m3'], 0.001)
        for bad in (dict(volume_m3=0.0), dict(volume_m3=-1.0), dict(absolute_pressure_Pa=-5.0), dict(volume_m3=math.nan)):
            with self.assertRaises(ValueError):
                rt.host_set_upstream(**bad)
        self.assertEqual(A.export_p702cv_contract_metadata(panel=False)['asset_version'], '1.3.2')


class P702CVAutomaticBeforePressure(unittest.TestCase):
    def test_armed_at_ambient_then_regulates(self):
        ctor = dict(CTOR, initial_upstream_absolute_pressure_Pa=101325.0)
        rt = A.P702CVRuntime('bpr', **ctor)
        rt.register_principal('ev', visibility='evaluator')
        se = rt.session('ev')
        inv = lambda cap, **a: se.invoke(capability_id=cap, arguments=a, request_id='r-%s-%d' % (cap, id(a)), instance_id='bpr')
        self.assertEqual(inv('power.set', enabled=True)['status'], 'succeeded')
        self.assertEqual(inv('pressure.set_setpoint', pressure_Pa=200000.0)['status'], 'succeeded')
        r = inv('control.set_mode', mode='automatic')                 # no valid reading at 0 bar g: armed all the same
        self.assertEqual(r['status'], 'succeeded', r)
        self.assertIsNone(rt.debug_snapshot()['state']['pressure.reading_pa'])
        rt.set_boundary(inflow_mol_s=5e-4, downstream_absolute_pressure_Pa=101325.0)
        t = 0.0
        for _ in range(4000):
            t += 0.5
            rt.step(0.5, world_time_s=t)
        s = rt.debug_snapshot()['state']
        self.assertAlmostEqual(s['process.upstream_absolute_pressure_pa'] - 101325.0, 200000.0, delta=5000.0)
        self.assertGreater(s['valve.opening'], 0.0)

    def test_automatic_still_needs_a_target(self):
        rt = A.P702CVRuntime('bpr', **CTOR)
        rt.register_principal('ev', visibility='evaluator')
        se = rt.session('ev')
        se.invoke(capability_id='power.set', arguments={'enabled': True}, request_id='p', instance_id='bpr')
        r = se.invoke(capability_id='control.set_mode', arguments={'mode': 'automatic'}, request_id='m', instance_id='bpr')
        self.assertEqual(r['error']['code'], 'PRECONDITION_FAILED')


class CEMHostSetSupply(unittest.TestCase):
    def _rt(self):
        rt = C.BronkhorstCemwRuntime('cem')
        rt.invoke('plant.configure', **C.PLANT_EXAMPLE)
        rt.invoke('supply.connect_gas', gas='nitrogen', pressure_pa=4.0e5)
        rt.invoke('supply.connect_liquid', composition={'water': 1.0}, pressure_pa=3.0e5)
        rt.invoke('power.set', on=True)
        return rt

    def test_supply_pressure_changes_under_a_running_flow(self):
        rt = self._rt()
        rt.invoke('gas.set_flow', setpoint_m3_s=1e-5)
        rt.step(30.0)
        self.assertGreater(rt.q_gas, 0.9e-5)
        with self.assertRaises(C.ActionRejected):              # the agent's capability still refuses while flowing
            rt.invoke('supply.connect_gas', gas='nitrogen', pressure_pa=1.0e5)
        rt.host_set_supply(gas_pressure_pa=101325.0)          # the cylinder valve closed: no over-pressure left
        rt.step(30.0)
        self.assertLess(rt.q_gas, 1e-8)
        rt.host_set_supply(gas='argon', gas_pressure_pa=4.0e5, liquid_pressure_pa=2.0e5)
        self.assertEqual(rt.gas_supply, {'gas': 'argon', 'p': 4.0e5})
        self.assertEqual(rt.liq_supply['p'], 2.0e5)

    def test_bad_input_is_refused_and_the_version_is_the_constant(self):
        rt = self._rt()
        for bad in (dict(gas='neon'), dict(gas_pressure_pa=-1.0), dict(liquid_pressure_pa=math.inf)):
            with self.assertRaises(C.ActionRejected):
                rt.host_set_supply(**bad)
        self.assertEqual(C.ASSET_VERSION, '1.0.2')                 # 1.0.2 (fixR5): host_connect_liquid


if __name__ == '__main__':
    unittest.main()
