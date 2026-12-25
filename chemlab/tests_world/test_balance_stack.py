"""A balance weighs everything its pan carries: a container on the pan and what stands on it (a reflux tube fitted to a flask,
a Büchner funnel on a suction flask).

    cd chemlab/tests_world && python -m unittest test_balance_stack
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402


class BalanceStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = single(['ohaus_spx2201'], load_config())
        cfg['inventory'] = 'inventory_default.json'
        cfg['world'] = {}
        cls.lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_balstack_'), cfg, sandbox=False)
        cls.w = cls.lab.backend.world
        cls.b = cls.w.bridges['ohaus_spx2201']

    def test_tube_on_flask_is_weighed(self):
        w = self.w
        flask_t = w.find_type({'family': 'round_bottom_flask', 'capacity_ml': 50})
        tube_t = w.find_type({'family': 'reflux_tube'})
        if flask_t is None or tube_t is None:
            self.skipTest('catalog lacks a 50 mL flask or a reflux tube')
        flask = w.new_container('stack_flask', flask_t, w.parse_location('ohaus_spx2201:pan'), masses={'water': 0.010})
        tube = w.new_container('stack_tube', tube_t, {'place': 'storage_pad', 'position': None})
        alone = self.b.load_kg()
        self.assertAlmostEqual(alone, flask.gross_kg(), places=9)
        tube.location = {'on': flask.id}
        self.assertAlmostEqual(self.b.load_kg(), flask.gross_kg() + tube.gross_kg(), places=9)
        self.assertGreater(tube.gross_kg(), 0.0)


if __name__ == '__main__':
    unittest.main()
