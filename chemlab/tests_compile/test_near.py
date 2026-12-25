"""The checks accept a value typed as the lab prints it (six digits), and nothing coarser."""
import unittest

import helpers  # noqa: F401  (puts chemlab on sys.path)
from chemlab.compile.tasks.common import Check

WANT = 15e-3 / 3600                                                         # 15 g/h in kg/s: 4.166666666666667e-06


class Near(unittest.TestCase):
    def ok(self, got, want=WANT, tol=1e-12):
        return bool(Check({}, None).near('flow', got, want, tol))

    def test_the_printed_value_passes(self):
        self.assertTrue(self.ok(WANT))
        self.assertTrue(self.ok(4.16667e-06))
        self.assertTrue(self.ok(float('%.6g' % WANT)))

    def test_a_coarser_value_does_not(self):
        for got in (4.167e-06, 4.17e-06, 4.2e-06, 4.1666e-06, None, float('nan'), True):
            self.assertFalse(self.ok(got), got)

    def test_a_wider_tolerance_stays(self):
        self.assertTrue(self.ok(20.4, 20.0, 0.5))
        self.assertFalse(self.ok(20.6, 20.0, 0.5))
        self.assertFalse(self.ok(1e-9, 0.0, 1e-12))


if __name__ == '__main__':
    unittest.main()
