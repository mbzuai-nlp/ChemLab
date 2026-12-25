"""The decapping clamps (world/layout.CLAMPS place per working station, position C1, one standing
container at a time, any up to 140 mm across; uncap / recap work there as on any place (the jaws are automatic: no verb).  No rule: a
container can still be uncapped where it stands.

    cd chemlab/tests_world && python -m unittest test_clamp        (a few seconds)
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from test_executor import SESSION, WATER, make_lab                 # noqa: E402
from chemlab.world import layout as L                               # noqa: E402


class Clamp(unittest.TestCase):
    def setUp(self):
        self.lab = make_lab()
        self.w = self.lab.backend.world

    def cl(self, *a, code=None):
        r = self.lab.chemlab(*a)
        if code is None:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertNotEqual(r.exit_code, 0, (a, r.out))
            self.assertIn(code, r.err)
        return r

    def test_one_clamp_per_working_station(self):
        clamps = {pid: p['station'] for pid, p in self.w.places.items() if p.get('clamp')}
        self.assertEqual(clamps, L.CLAMPS)
        self.assertEqual(set(clamps.values()), {'bench', 'fume_hood', 'workup', 'analysis', 'prep', 'characterization', 'glovebox'})
        self.assertTrue(all(self.w.places[pid]['positions'] == ['C1'] for pid in clamps))
        self.assertEqual(L.station_of_place('hood_clamp'), 'fume_hood')

    def test_uncap_and_recap_in_the_clamp(self):
        self.cl('robot', 'pick', WATER)
        self.cl('robot', 'place', 'bench_clamp:C1')
        self.assertEqual(self.w.container(WATER).where(), 'bench_clamp:C1')
        self.cl('robot', 'uncap', WATER)
        self.assertEqual(self.w.container(WATER).cap, 'off')
        self.cl('robot', 'recap', WATER)
        self.cl('robot', 'pick', WATER)
        self.cl('robot', 'place', 'bench_pad:P2')
        self.cl('robot', 'uncap', WATER)                                   # still possible where it stands (no rule)

    def test_one_container_at_a_time_and_the_jaw_opening(self):
        for c in SESSION[:4]:                                             # beaker_100ml_1 to the bench pad P1
            self.cl(*c)
        self.cl('robot', 'pick', WATER)
        self.cl('robot', 'place', 'bench_clamp')                           # the place's only position
        self.cl('robot', 'pick', 'beaker_100ml_1')
        self.cl('robot', 'place', 'bench_clamp:C1', code='OCCUPIED')
        c = self.w.container('beaker_100ml_1')
        c.info['od_m'] = 0.145                                             # a container wider than the jaws open
        self.cl('robot', 'place', 'bench_pad:P3')
        self.cl('robot', 'pick', WATER)
        self.cl('robot', 'place', 'bench_pad:P2')
        self.cl('robot', 'pick', 'beaker_100ml_1')
        r = self.cl('robot', 'place', 'bench_clamp:C1', code='DOES_NOT_FIT')
        self.assertIn('140 mm', r.err)

    def test_a_round_bottom_flask_is_held(self):
        rbf = next((c for c in self.w.containers.values() if c.family == 'round_bottom_flask'), None)
        if rbf is None:
            self.skipTest('no round-bottom flask in this lab')
        st = self.w.station_of(rbf.location)
        self.cl('robot', 'goto', st)
        self.cl('robot', 'pick', rbf.id)
        self.cl('robot', 'goto', 'bench')
        self.cl('robot', 'place', 'bench_pad:P4', code='NO_STABLE_SUPPORT')   # unchanged: no flat place for a flask
        self.cl('robot', 'place', 'bench_clamp:C1')                            # the jaws hold it


if __name__ == '__main__':
    unittest.main()
