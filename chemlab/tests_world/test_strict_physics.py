"""The three rules behind CHEMLAB_STRICT_PHYSICS (world/strict.py): off, the lab lets it pass; on, a hand does not go through a shut
draft shield or sash, and gas builds up pressure in a capped vessel.  Without the variable: the rules in DEFAULT.  A quarter of a minute.

    cd chemlab/tests_world && python -m unittest test_strict_physics
"""
import os
import shlex
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from chemlab.glab import GenericLab                      # noqa: E402
from chemlab.labbackend import ConfigError               # noqa: E402
from chemlab.labtasks import common as C                 # noqa: E402
from chemlab.world import strict                         # noqa: E402

VIAL = 'labware.agilent_hs_vial_20ml'
BALANCE, HOOD = 'mt_xpr204e', 'esco_efa5uduvw'


class Strict(unittest.TestCase):
    def lab(self, rules):
        self.enterContext(mock.patch.dict(os.environ, {strict.ENV: rules or ''}))
        if rules is None:                                                                # the variable is not set
            del os.environ[strict.ENV]
        d = tempfile.mkdtemp(prefix='strict_')
        self.addCleanup(shutil.rmtree, d, True)
        lab = GenericLab(d, C.world_config([BALANCE, HOOD]))
        self.addCleanup(lab.stop)
        self.world = lab.backend.world
        self.run_ = lambda c: lab.core.handle(['chemlab'] + shlex.split(c), 'agent')
        return lab

    def ok(self, *cmds):
        for c in cmds:
            r = self.run_(c)
            self.assertEqual(r.exit_code, 0, (c, r.err))

    def refused(self, cmd, code):
        r = self.run_(cmd)
        self.assertEqual(r.exit_code, 3, (cmd, r.out))
        self.assertIn(code, r.err)
        return r.err

    def on_the_pan(self, rules):
        lab = self.lab(rules)
        C.add(lab, 'salt', VIAL, 'bench_pad:P1', 'salt', {'sodium_bicarbonate': 5e-3}, cap='off')
        C.add(lab, 'glass', VIAL, 'bench_pad:P2', 'empty', cap='off')
        self.ok('run %s door open' % BALANCE, 'robot pick glass', 'robot place %s:pan' % BALANCE, 'run %s door close' % BALANCE)

    SCRAPE = 'robot scrape --from salt --to glass --mass 100mg'

    def test_shield_off(self):
        self.on_the_pan('')
        self.ok(self.SCRAPE)

    def test_shield_on(self):
        self.on_the_pan('shield')
        self.refused(self.SCRAPE, 'DOOR_CLOSED')
        self.ok('run %s door open' % BALANCE, self.SCRAPE)

    def test_without_the_variable(self):
        self.on_the_pan(None)
        self.assertEqual(strict.asked(), {x for x in strict.DEFAULT.split(',') if x})
        if strict.on('shield'):
            self.refused(self.SCRAPE, 'DOOR_CLOSED')
        else:
            self.ok(self.SCRAPE)

    def in_the_hood(self, rules):
        lab = self.lab(rules)
        C.add(lab, 'inside', VIAL, 'hood_pad:P1', 'water', {'water': 5e-3}, cap='on')
        self.assertLess(self.world.bridges[HOOD].state()['sash_m'], 0.01)
        self.ok('robot goto fume_hood')

    def test_sash_off(self):
        self.in_the_hood('')
        self.ok('robot pick inside')

    def test_sash_on(self):
        self.in_the_hood('sash')
        self.assertNotIn('fix:', self.refused('robot pick inside', 'SASH_CLOSED'))       # the fact; the way out is the reader's to find
        self.ok('run %s sash safe' % HOOD, 'robot pick inside', 'robot place hood_pad:P2')

    def gas(self, rules, cap, closure='screw_cap'):
        """Oxygen set free in a 20 mL vial, by hand in the book of the vessel: 0.032 g = 1 mmol, about 1.7 bar more in 15 mL of air."""
        lab = self.lab(rules)
        C.add(lab, 'vial', VIAL, 'bench_pad:P1', 'water', {'water': 5e-3}, cap=cap)
        v = self.world.containers['vial']
        v.closure = closure
        v.add('oxygen', 32e-6)
        self.ok('wait 60')
        return v, [e for e in C.safety_events(self.world) if e.get('container') == 'vial']

    def test_gas_off(self):
        self.assertEqual(self.gas('', 'on')[1], [])

    def test_gas_on(self):
        v, events = self.gas('gas', 'on')
        self.assertEqual([e['rule'] for e in events], ['closed_vessel_overpressure'])
        self.assertGreater(events[0]['p_pa'], events[0]['limit_pa'])
        self.assertGreater(v.vented_kg['oxygen'], 0.0)

    def test_gas_on_open_vessel(self):
        self.assertEqual(self.gas('gas', 'off')[1], [])

    def test_gas_on_a_cap_that_is_only_pushed_on(self):                   # (a digestion vial's plug: it lets gas out by itself)
        self.assertEqual(self.gas('gas', 'on', 'plug_cap')[1], [])

    def test_a_rule_that_does_not_exist(self):
        with self.assertRaisesRegex(ConfigError, 'no rule foo; there are shield, sash, gas, or all'):
            self.lab('foo')


if __name__ == '__main__':
    unittest.main()
