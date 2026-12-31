"""The phases the MiniFlex 600 gets from a holder (world/bridges_solid.xrd_phases): the rounded weight fractions of a mixture of
three or four crystalline solids must never add up to more than 1, or the instrument refuses the sample (mended in 2.0.3).

    cd chemlab/tests_world && python -m unittest test_xrd_phases
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.hosts import import_runtime                            # noqa: E402
from chemlab.world import bridges_solid as BS                       # noqa: E402
from chemlab.world import substances as S                           # noqa: E402


class XrdPhases(unittest.TestCase):
    def test_fractions_of_a_mixture_are_accepted(self):
        template = import_runtime('scripts.basic40_templates.rigaku_miniflex600')
        library = BS._xrd_library()
        solids = sorted(s for s, p in BS.XRD_PHASES.items() if p in library and S.ledger_phase(s, 298.15) == 'solid')
        self.assertGreaterEqual(len(solids), 4)
        g = random.Random(11)
        for n in (1, 2, 3, 4):
            for _ in range(300):
                masses = {s: g.uniform(1e-4, 5e-3) for s in g.sample(solids, n)}
                phases = BS.xrd_phases(masses)
                self.assertEqual(len(phases), n)
                self.assertLessEqual(sum(p['weight_fraction'] for p in phases), 1.0 + 1e-9, masses)
                template.validate_phases(phases)                          # raises ValueError when the instrument would refuse
                for p in phases:                                           # each fraction within the rounding of its true share
                    sid = next(s for s in masses if BS.XRD_PHASES[s] == p['phase_id'])
                    self.assertAlmostEqual(p['weight_fraction'], masses[sid] / sum(masses.values()), delta=2.6e-6)

    def test_one_and_two_phases_as_before(self):
        self.assertEqual(BS.xrd_phases({'silica': 2e-3}), [{'phase_id': 'quartz', 'weight_fraction': 1.0}])
        two = BS.xrd_phases({'silica': 1e-3, 'sodium_chloride': 3e-3})
        self.assertEqual(two, [{'phase_id': 'halite', 'weight_fraction': 0.75}, {'phase_id': 'quartz', 'weight_fraction': 0.25}])


if __name__ == '__main__':
    unittest.main()
