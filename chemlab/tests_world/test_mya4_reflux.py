"""The Radleys Mya 4 reflux rule (Mya 4 operating manual issue 16, printed pages):

* a standard round-bottom flask refluxes in the Reflux Head only through a standard reflux tube RR99918/1 fitted to it (p.58-61),
  with the zone's reflux insert seated (p.35) and the coolant flowing (p.23): then nothing leaves the flask;
* without the tube or with the insert pulled out the neck is open: the world's own evaporation takes the solvent
  (unitops.evaporate: heat-limited boiling with the block as heat source); an open vial in zone 1 has no condenser either;
* the tube goes on and off the flask outside the instrument (p.59-61 before p.69); a flask with its tube goes into or out of a
  zone only with the zone's reflux insert pulled out (p.35 photo, p.69 step 6); the tube fits standard B24/29 flasks only (p.58);
* the tube's neck takes no spatula and the flask is not poured out through it; pipetting in and out goes (p.64 aliquots);
* the default lab: four reflux inserts seated (head_1 ... head_4), four tubes in the glassware cabinet; a task world can leave an
  insert out (spec ``mya4_reflux_inserts_missing``).

    cd chemlab/tests_world && python -m unittest test_mya4_reflux      (about 1 min)
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402

IDS = ['radleys_mya4', 'esco_efa5uduvw', 'ika_rv10_digital_v']


def make_lab(world=None):
    cfg = single(IDS, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = dict(world or {})
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_reflux_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    world = None

    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(cls.world)
        cls.w = cls.lab.backend.world
        cls.b = cls.w.bridges['radleys_mya4']
        if not cls.b.reflux_parts or cls.w.find_type({'family': 'reflux_tube'}) is None:
            raise unittest.SkipTest('catalog has no reflux tube / reflux insert types')
        cls.rbf50 = cls.w.find_type({'family': 'round_bottom_flask', 'capacity_ml': 50})
        cls.rbf100 = cls.w.find_type('labware.radleys_rr99054_rbf_100ml')

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertNotEqual(r.exit_code, 0, (a, r.out))
        return r

    def new(self, cid, type_id, where, masses):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses)

    def fetch_tube(self, tube, flask):
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'pick', tube)
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'place', '%s:top' % flask)

    def load(self, flask, zone, seat=True):
        """Pull the zone's reflux insert, set the flask in, seat the insert again (manual p.35, p.69)."""
        n = zone[-1]
        self.cl('robot', 'pick', 'mya4_reflux_insert_%s' % n)
        self.cl('robot', 'place', 'hood_shelf:S%d' % (2 if n == '3' else 3))
        self.cl('robot', 'pick', flask)
        self.cl('robot', 'place', 'radleys_mya4:%s' % zone)
        if seat:
            self.cl('robot', 'pick', 'mya4_reflux_insert_%s' % n)
            self.cl('robot', 'place', 'radleys_mya4:head_%s' % n)


class DefaultLab(Base):
    def test_a_parts_in_the_default_lab(self):                 # runs first (before tubes move)
        for n in range(1, 5):
            c = self.w.containers['mya4_reflux_insert_%d' % n]
            self.assertEqual(c.location, {'instrument': 'radleys_mya4', 'slot': 'head_%d' % n})
        tubes = [c for c in self.w.containers.values() if c.family == 'reflux_tube']
        self.assertEqual(len(tubes), 4)
        self.assertTrue(all(c.location.get('place') == 'glassware_cabinet' for c in tubes))
        r = self.cl('robot', 'look', 'radleys_mya4')
        for s in ('head_3', 'mya4_reflux_insert_3', 'RR99918/1', 'p.35'):
            self.assertIn(s, r.out)
        self.assertEqual(set(self.b.PASSIVE_SLOTS), {'head_1', 'head_2', 'head_3', 'head_4'})   # the head slots need no fine clock
        self.assertFalse(any(c.family == 'mya4_reflux_insert' and c.location.get('slot') not in self.b.PASSIVE_SLOTS
                             for c in self.w.containers.values()))

    def test_fit_rules(self):
        flask = self.new('rf_a', self.rbf50, 'hood_pad:R1', {})
        beaker = self.new('rf_beaker', 'labutopia.beaker_100ml', 'hood_pad:P5', {})
        evap = self.new('rf_evap', 'labware.ika_rv10_82_evaporating_flask_250ml', 'hood_pad:R2', {})
        self.addCleanup(self._home, flask, beaker, evap)
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'pick', 'reflux_tube_4')
        self.cl('robot', 'goto', 'fume_hood')
        self.assertIn('DOES_NOT_FIT', self.cl('robot', 'place', 'rf_beaker:top', ok=False).err)       # not a flask
        self.assertIn('DOES_NOT_FIT', self.cl('robot', 'place', 'rf_evap:top', ok=False).err)         # NS 29/32, not B24/29
        t0 = self.lab.backend.now()
        self.cl('robot', 'place', 'rf_a:top')
        self.assertEqual(self.w.containers['reflux_tube_4'].location, {'on': 'rf_a'})
        self.assertAlmostEqual(self.lab.backend.now() - t0, 30.0, delta=0.5)                       # place + screw the cap
        # liquid goes in down the tube; a spatula does not pass it, the flask is not poured out through it
        self.new('rf_water', 'labutopia.beaker_100ml', 'hood_pad:P6', {'water': 0.02})
        self.addCleanup(self._home, self.w.containers['rf_water'])
        self.cl('robot', 'pipette', '--from', 'rf_water', '--to', 'rf_a', '--volume', '5mL')
        self.assertIn('REFLUX_TUBE_FITTED', self.cl('robot', 'scrape', '--from', 'rf_a', '--to', 'rf_beaker', ok=False).err)
        self.assertIn('NOT_A_VESSEL', self.cl('robot', 'pipette', '--from', 'rf_water', '--to', 'reflux_tube_4', '--volume', '1mL',
                                              ok=False).err)
        self.cl('robot', 'pick', 'rf_a')                                                          # the tube rides along
        self.assertEqual(self.w.station_of(self.w.containers['reflux_tube_4'].location), 'fume_hood')
        self.assertIn('REFLUX_TUBE_FITTED', self.cl('robot', 'pour', '--to', 'rf_beaker', '--all', ok=False).err)
        # into zone 3 only with its reflux insert out; out again only with it out; the tube comes off only outside
        r = self.cl('robot', 'place', 'radleys_mya4:zone_3', ok=False)
        self.assertIn('REFLUX_INSERT_SEATED', r.err)
        self.cl('robot', 'place', 'hood_pad:R1')
        self.load('rf_a', 'zone_3')
        self.assertIn('NO_ACCESS', self.cl('robot', 'pick', 'reflux_tube_4', ok=False).err)
        self.assertIn('REFLUX_INSERT_SEATED', self.cl('robot', 'pick', 'rf_a', ok=False).err)
        self.cl('robot', 'pick', 'mya4_reflux_insert_3')
        self.cl('robot', 'place', 'hood_shelf:S2')
        self.cl('robot', 'pick', 'rf_a')
        self.cl('robot', 'place', 'hood_pad:R1')
        self.cl('robot', 'pick', 'mya4_reflux_insert_3')
        self.cl('robot', 'place', 'radleys_mya4:head_3')
        self.cl('robot', 'pick', 'mya4_reflux_insert_4')
        self.assertIn('DOES_NOT_FIT', self.cl('robot', 'place', 'radleys_mya4:zone_4', ok=False).err)   # an insert is no vessel
        self.cl('robot', 'place', 'hood_shelf:S3')
        self.cl('robot', 'pick', 'rf_beaker')
        self.assertIn('DOES_NOT_FIT', self.cl('robot', 'place', 'radleys_mya4:head_4', ok=False).err)   # only an insert seats there
        self.cl('robot', 'place', 'hood_pad:P5')
        self.cl('robot', 'pick', 'mya4_reflux_insert_4')
        self.cl('robot', 'place', 'radleys_mya4:head_4')
        self.cl('robot', 'pick', 'reflux_tube_4')                                                 # unscrewed
        self.cl('robot', 'place', 'hood_pad:P4')
        self.assertEqual(self.w.containers['reflux_tube_4'].location, {'place': 'hood_pad', 'position': 'P4'})

    def _home(self, *cs):
        for i, c in enumerate(cs):
            for o in self.w.containers.values():
                if o.location.get('on') == c.id:
                    o.location = {'place': 'glassware_cabinet', 'position': 'G9%d' % (5 + i)}
            c.location = {'place': 'glassware_cabinet', 'position': 'G8%d' % (5 + i)}
        if self.w.robot.holding:
            self.w.containers[self.w.robot.holding].location = {'place': 'glassware_cabinet', 'position': 'G99'}
            self.w.robot.holding = None


class RefluxVsOpenNeck(Base):
    """Two flasks of 10 mL water, block 120 C for 30 min: zone 3 with tube + seated insert keeps its water, zone 4 without a
    tube boils dry at the heat-limited rate (UA 6 W/K x 20 K / 2.26 kJ/g, ~3 g/min); zone 3 again with the insert out loses."""

    def heat(self, zones, minutes, T='120C'):
        for z in zones:
            self.cl('run', 'radleys_mya4', 'stir', '300rpm', '--zone', z[-1])
            self.cl('run', 'radleys_mya4', 'set-temp', T, '--zone', z[-1])
            self.cl('run', 'radleys_mya4', 'heat', 'on', '--zone', z[-1])
        self.cl('wait', '%dmin' % minutes)
        for z in zones:
            self.cl('run', 'radleys_mya4', 'heat', 'off', '--zone', z[-1])
            self.cl('run', 'radleys_mya4', 'stir', 'off', '--zone', z[-1])

    def test_reflux_needs_tube_insert_and_coolant(self):
        a = self.new('rx_a', self.rbf50, 'hood_pad:R1', {'water': 0.010})
        b = self.new('rx_b', self.rbf100, 'hood_pad:R2', {'water': 0.010})
        self.fetch_tube('reflux_tube_1', 'rx_a')
        self.load('rx_a', 'zone_3')
        r = self.cl('robot', 'pick', 'rx_b')
        r = self.cl('robot', 'place', 'radleys_mya4:zone_4')
        self.assertIn('no reflux tube', r.out)
        look = self.cl('robot', 'look', 'radleys_mya4').out
        self.assertIn('reflux tube reflux_tube_1 fitted, reflux insert seated', look)
        self.assertIn('no reflux tube (open neck), reflux insert seated', look)
        self.heat(['zone_3', 'zone_4'], 30)
        self.assertGreater(a.temperature_K, 370.0)                              # it boiled (bubble point ~373 K) ...
        self.assertLess(sum(a.vented_kg.values()), 1e-5)                        # ... under reflux: nothing left the flask
        self.assertGreater(sum(b.vented_kg.values()), 0.009)                    # the open neck boiled (nearly) dry
        # the same flask with its insert pulled out: the tube is no longer cooled by the head
        self.cl('wait', '20min')
        self.cl('robot', 'pick', 'mya4_reflux_insert_3')
        self.cl('robot', 'place', 'hood_shelf:S2')
        lost0 = sum(a.vented_kg.values())
        self.heat(['zone_3'], 10)
        self.assertGreater(sum(a.vented_kg.values()) - lost0, 0.003)
        # seated again: refluxing again (the coolant off is not a case here: the Mya 4 runtime refuses to heat without it, NO_COOLING)
        self.cl('wait', '20min')
        self.cl('robot', 'pick', 'mya4_reflux_insert_3')
        self.cl('robot', 'place', 'radleys_mya4:head_3')
        lost1 = sum(a.vented_kg.values())
        self.heat(['zone_3'], 10)
        self.assertLess(sum(a.vented_kg.values()) - lost1, 1e-5)

    def test_open_vial_has_no_condenser(self):
        v = self.new('rx_v', 'labware.agilent_hs_vial_20ml', 'hood_pad:P1', {'water': 0.005})
        v.cap = 'off'
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'rx_v')
        self.cl('robot', 'place', 'radleys_mya4:zone_1')
        self.heat(['zone_1'], 10, T='90C')
        self.assertNotIn('condenser', v.attachments)
        self.assertGreater(sum(v.vented_kg.values()), 1e-5)                    # below its boiling point, through the open mouth


class MissingInsert(Base):
    world = {'mya4_reflux_inserts_missing': [3]}

    def test_no_insert_no_reflux(self):
        self.assertNotIn('mya4_reflux_insert_3', self.w.containers)
        a = self.new('mi_a', self.rbf50, 'hood_pad:R1', {'water': 0.010})
        self.fetch_tube('reflux_tube_1', 'mi_a')
        self.cl('robot', 'pick', 'mi_a')
        r = self.cl('robot', 'place', 'radleys_mya4:zone_3')                     # the bore is open: it goes in
        self.assertIn('nothing condenses', r.out)
        for k, v in (('stir', '300rpm'), ('set-temp', '120C'), ('heat', 'on')):
            self.cl('run', 'radleys_mya4', k, v, '--zone', '3')
        self.cl('wait', '20min')
        self.assertGreater(sum(a.vented_kg.values()), 0.005)


if __name__ == '__main__':
    unittest.main()
