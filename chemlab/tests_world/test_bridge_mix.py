"""Mixing, dispensing, dosing and temperature-chamber bridges (chemlab/world/bridges_mix.py): what the manuals imply
is refused, and what the runtimes do to a container is what the ledger shows.

    cd chemlab/tests_world && python -m unittest test_bridge_mix      (about 1-2 min)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import bridges as B                     # noqa: E402
from chemlab.world import bridges_mix as BM                # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

CORIO, PURE, KBF, CRYO = 'julabo_corio_cd200f', 'elga_purelab_flex3', 'binder_kbf115', 'eppendorf_cryocubef570n'
T25, VCX, ARE, NE, PS = 'ika_t25', 'sonics_vcx750', 'thinky_are310s', 'newera_ne1000', 'inert_puresolvmd'
MINE = (CORIO, PURE, KBF, CRYO, T25, VCX, ARE, NE, PS)


def make_lab(ids):
    cfg = single(list(ids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_mix_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IDS = ()

    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(cls.IDS)
        cls.w = cls.lab.backend.world
        cls.b = cls.lab.backend

    def cl(self, *a, ok=True, code=None):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertNotEqual(r.exit_code, 0, (a, r.out))
            if code:
                self.assertIn(code, r.out + r.err)
        return r

    def add(self, cid, tid, where, masses, cap=None):
        return self.w.new_container(cid, tid, self.w.parse_location(where), label=cid, masses=masses, cap=cap)


class Registered(unittest.TestCase):
    def test_bridges_registered_and_module_loads(self):
        B.load_plugins()
        self.assertNotIn('bridges_mix', B.PLUGIN_ERRORS)
        for iid in MINE:
            self.assertIn(iid, B.BRIDGES)
        self.assertIn('feed-line', B.ROBOT_PLUGIN_VERBS)

    def test_water_density_cipm(self):
        self.assertAlmostEqual(BM.water_density(298.15), 997.047, places=2)       # Tanaka et al. 2001, 25 C
        self.assertAlmostEqual(BM.water_density(277.13), 999.975, places=2)       # the maximum near 4 C

    def test_glycerol_water_viscosity_cheng(self):
        self.assertAlmostEqual(BM.glycerol_water_viscosity(1.0, 293.15) * 1e3, 1414, delta=5)   # pure glycerol 20 C ~1.41 Pa s
        self.assertAlmostEqual(BM.glycerol_water_viscosity(0.5, 293.15) * 1e3, 6.0, delta=0.2)


class Bath(Base):
    IDS = (CORIO,)

    def test_lid_relax_and_reaction_heat(self):
        f = self.add('flask_b1', 'labware.radleys_rr99054_rbf_100ml', 'hood_pad:R1', {'water': 0.040, 'hydrochloric_acid': 0.0029})
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'flask_b1')
        self.cl('robot', 'place', '%s:bath' % CORIO, ok=False, code='LID_CLOSED')
        self.cl('call', CORIO, 'scene.set_bath_lid', '--angle_rad', '1.5')
        self.cl('robot', 'place', '%s:bath' % CORIO)
        self.cl('run', CORIO, 'remote', 'on')
        self.cl('call', CORIO, 'circulation.set_flow_path', '--path', 'internal')
        self.cl('run', CORIO, 'set-temp', '30C')
        self.cl('run', CORIO, 'heat', 'on')
        self.b.advance(1800)
        self.assertAlmostEqual(f.temperature_K, 303.15, delta=0.3)
        T0 = f.temperature_K
        naoh = {'water': 0.010, 'sodium_hydroxide': 0.0020}                    # 0.05 mol: about 2.8 kJ of neutralization
        BM.deliver(self.w, f, naoh, 303.15, 'test', 'test')
        T_peak = T0
        for _ in range(30):
            self.b.advance(2)
            T_peak = max(T_peak, f.temperature_K)
        self.assertGreater(T_peak - T0, 2.0)                                   # the exotherm is felt in the bath vessel
        self.b.advance(1800)
        self.assertAlmostEqual(f.temperature_K, 303.15, delta=0.3)             # and removed by the bath

    def test_temperature_record_and_saponification_in_the_bath(self):
        # the record the saponification_rate checker reads, and the rate the world's kinetics gives at the bath temperature
        import math
        from chemlab.labtasks import l4_mix as M
        f = self.add('flask_b2', 'labware.radleys_rr99054_rbf_100ml', 'hood_pad:R2', M.solution('sodium_hydroxide', 0.0100, 45.0))
        f.info['dissolved'] = {'sodium_hydroxide'}
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('call', CORIO, 'scene.set_bath_lid', '--angle_rad', '1.5')
        for c in list(self.w.bridges[CORIO].holding('bath')):                 # the other test's flask out first
            self.cl('robot', 'pick', c.id)
            self.cl('robot', 'place', 'hood_pad:R1')
        self.cl('robot', 'pick', 'flask_b2')
        self.cl('robot', 'place', '%s:bath' % CORIO)
        self.cl('run', CORIO, 'remote', 'on')
        self.cl('call', CORIO, 'circulation.set_flow_path', '--path', 'internal')
        self.cl('run', CORIO, 'set-temp', '35C')
        self.cl('run', CORIO, 'heat', 'on')
        self.b.advance(1500)
        br = self.w.bridges[CORIO]
        t0 = self.b.now()
        self.assertAlmostEqual(br.temperature_at('flask_b2', t0), 308.15, delta=0.3)
        self.assertIsNone(br.temperature_at('flask_b2', -1.0))
        ester = M.solution('ethyl_acetate', 0.250, 4.0)
        BM.deliver(self.w, f, ester, 308.15, 'test', 'test')
        nb0 = f.masses['sodium_hydroxide'] / S.molar_mass('sodium_hydroxide')
        ne0 = f.masses['ethyl_acetate'] / S.molar_mass('ethyl_acetate')
        V = 49e-3
        self.b.advance(600)
        nb = f.masses['sodium_hydroxide'] / S.molar_mass('sodium_hydroxide')
        cb0, ce0, cb = nb0 / V, ne0 / V, nb / V
        ce = ce0 - (cb0 - cb)
        k = math.log(cb0 * ce / (ce0 * cb)) / ((ce0 - cb0) * 600)
        self.assertAlmostEqual(k / M.sapon_k(308.15), 1.0, delta=0.03)        # second order, k(T) of the shared template


class Purelab(Base):
    IDS = (PURE,)

    def test_no_receiver_then_dispense_books_water(self):
        self.cl('run', PURE, 'dispense', '100mL', '--rate', '1L/min', ok=False)  # the default virtual bottle is gone: no receiver
        bt = self.add('pl_bottle', 'labware.duran_gl45_500ml_clear', 'workup_pad:P1', {}, cap='off')
        self.cl('robot', 'goto', 'workup')
        self.cl('robot', 'pick', 'pl_bottle')
        self.cl('robot', 'place', '%s:dispense' % PURE)
        self.cl('run', PURE, 'dispense', '200mL', '--rate', '1L/min', '--wait')
        self.assertAlmostEqual(bt.mass('water'), 200e-6 * BM.water_density(298.15), delta=1e-6)
        self.cl('robot', 'pick', 'pl_bottle')

    def test_capped_vessel_spills(self):
        bt = self.add('pl_capped', 'labware.duran_gl45_250ml_clear', 'workup_pad:P2', {}, cap='on')
        self.cl('robot', 'goto', 'workup')
        self.cl('robot', 'pick', 'pl_capped')
        self.cl('robot', 'place', '%s:dispense' % PURE)
        n0 = len([e for e in self.w.events if e['kind'] == 'spill'])
        self.cl('run', PURE, 'dispense', '50mL', '--rate', '1L/min', '--wait')
        self.assertEqual(bt.mass('water'), 0.0)
        self.assertGreater(len([e for e in self.w.events if e['kind'] == 'spill']), n0)
        self.cl('robot', 'pick', 'pl_capped')
        self.cl('robot', 'place', 'workup_pad:P2')


class Climate(Base):
    IDS = (KBF,)

    def test_doors_and_deliquescence(self):
        d1 = self.add('kb_nacl', 'labware.globe_weighing_boat_3620', 'storage_pad:P1', {'sodium_chloride': 2e-3})
        d2 = self.add('kb_kcl', 'labware.globe_weighing_boat_3620', 'storage_pad:P2', {'potassium_chloride': 2e-3})
        self.cl('robot', 'goto', 'storage')
        self.cl('call', KBF, 'setpoint.set', '--temperature_k', '303.15', '--relative_humidity', '0.8')
        self.cl('robot', 'pick', 'kb_nacl')
        self.cl('robot', 'place', '%s:shelf_1_1' % KBF, ok=False, code='DOOR_CLOSED')
        self.cl('call', KBF, 'door.move', '--angle_rad', '1.6')
        self.cl('robot', 'place', '%s:shelf_1_1' % KBF, ok=False, code='GLASS_DOOR_CLOSED')
        self.cl('call', KBF, 'glass_door.move', '--angle_rad', '1.5')
        self.cl('robot', 'place', '%s:shelf_1_1' % KBF)
        self.cl('robot', 'pick', 'kb_kcl')
        self.cl('robot', 'place', '%s:shelf_1_2' % KBF)
        self.cl('call', KBF, 'glass_door.move', '--angle_rad', '0')
        self.cl('call', KBF, 'door.move', '--angle_rad', '0')
        self.b.advance(6 * 3600)
        self.assertGreater(d1.mass('water'), 50e-6)                           # NaCl above its deliquescence humidity (75 %)
        self.assertEqual(d2.mass('water'), 0.0)                               # KCl below its (84 %)
        self.assertTrue(self.w.bridges[KBF].encloses(d1, 'shelf_1_1'))


class Freezer(Base):
    IDS = (CRYO,)

    def test_doors_and_freezing(self):
        self.b.advance(5 * 3600)
        tb = self.add('cc_tube', 'labware.falcon_tube_50ml', 'storage_pad:P3', {'water': 0.020}, cap='on')
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'pick', 'cc_tube')
        self.cl('robot', 'place', '%s:compartment_3_1' % CRYO, ok=False, code='DOOR_CLOSED')
        self.cl('call', CRYO, 'handle.set', '--locked', 'false')
        self.cl('call', CRYO, 'door.move', '--angle_rad', '1.5')
        self.cl('robot', 'place', '%s:compartment_3_1' % CRYO, ok=False, code='INNER_DOOR_CLOSED')
        self.cl('call', CRYO, 'inner_door.move', '--compartment', '3', '--angle_rad', '1.5')
        self.cl('robot', 'place', '%s:compartment_3_1' % CRYO)
        self.cl('call', CRYO, 'inner_door.move', '--compartment', '3', '--angle_rad', '0')
        self.cl('call', CRYO, 'door.move', '--angle_rad', '0')
        self.b.advance(2 * 3600)
        self.assertLess(tb.temperature_K, 233.15)
        self.assertAlmostEqual((tb.info.get('frozen') or {}).get('water', 0.0), 0.020, delta=1e-6)


class Agitators(Base):
    IDS = (T25, VCX)

    def test_vcx_rules_and_heating(self):
        org = self.add('vx_org', 'labutopia.beaker_150ml', 'workup_pad:P1', {'toluene': 0.08})
        self.cl('robot', 'goto', 'workup')
        self.cl('robot', 'raise-probe', VCX)                                   # nothing goes in under a lowered probe
        self.cl('robot', 'pick', 'vx_org')
        self.cl('robot', 'place', '%s:vessel' % VCX, ok=False, code='WRONG_PROBE')      # manual p.14: water-based samples only
        self.cl('robot', 'place', 'workup_pad:P1')
        bk = self.add('vx_water', 'labutopia.beaker_150ml', 'workup_pad:P2', {'water': 0.10})
        self.cl('robot', 'pick', 'vx_water')
        self.cl('robot', 'place', '%s:vessel' % VCX)
        self.cl('robot', 'lower-probe', VCX)
        self.cl('run', VCX, 'time', '60s')
        self.cl('run', VCX, 'intensity', '100%')
        self.b.advance(10)
        T0 = bk.temperature_K
        self.cl('run', VCX, 'start', '--wait')
        self.assertGreater(bk.temperature_K - T0, 4.0)                        # ~54 W absorbed into 100 g for 60 s
        self.assertTrue(self.w.bridges[VCX].runs and self.w.bridges[VCX].runs[-1]['container'] == 'vx_water')

    def test_t25_rules_emulsion_and_rerun(self):
        narrow = self.add('t2_narrow', 'labware.falcon_tube_15ml', 'workup_pad:P3', {'water': 0.010}, cap='off')
        self.cl('robot', 'goto', 'workup')
        self.cl('robot', 'pick', 't2_narrow')
        self.cl('robot', 'place', '%s:vessel' % T25, ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'workup_pad:P3')
        tb = self.add('t2_em', 'labware.falcon_tube_50ml', 'workup_pad:P4', {'water': 0.035, 'toluene': 0.005}, cap='on')
        self.cl('robot', 'pick', 't2_em')
        self.cl('robot', 'place', '%s:vessel' % T25, ok=False, code='CAPPED')
        self.cl('robot', 'place', 'workup_pad:P4')
        self.cl('robot', 'uncap', 't2_em')
        self.cl('robot', 'pick', 't2_em')
        self.cl('robot', 'place', '%s:vessel' % T25)
        self.cl('run', T25, 'power', 'on')
        self.cl('run', T25, 'time', '30s')
        self.cl('run', T25, 'speed', '20000rpm')
        self.b.advance(5)
        self.cl('run', T25, 'start', '--wait')
        self.cl('run', T25, 'start', '--wait')                                # 1.0.2: a second run
        from chemlab.world import lle
        self.b.advance(600)
        self.assertEqual(lle.state(tb, self.b.now()), 'dispersed')           # fine drops: the emulsion holds


class MixerPumpSolvent(Base):
    IDS = (ARE, NE, PS)

    def test_are310_designated_cup_and_balance(self):
        self.cl('robot', 'goto', 'workup')
        bk = self.add('ar_beaker', 'labutopia.beaker_100ml', 'workup_pad:P1', {'water': 0.05})
        self.cl('robot', 'pick', 'ar_beaker')
        self.cl('robot', 'place', '%s:cup' % ARE, ok=False, code='DOES_NOT_FIT')
        self.cl('robot', 'place', 'workup_pad:P1')
        cup = self.w.containers['thinky_cup_1']
        self.cl('robot', 'pick', 'thinky_cup_1')
        self.cl('robot', 'place', 'workup_pad:P2')
        self.cl('robot', 'uncap', 'thinky_cup_1')
        cup.put({'glycerol': 0.08, 'water': 0.04})
        self.cl('robot', 'recap', 'thinky_cup_1')
        self.cl('robot', 'pick', 'thinky_cup_1')
        self.cl('run', ARE, 'open', 'lid')
        self.b.advance(3)
        self.cl('robot', 'place', '%s:cup' % ARE)
        self.cl('run', ARE, 'speed', '2000rpm', '--time', '30s', '--defoam', '2200rpm', '--defoam-time', '20s')
        self.cl('run', ARE, 'close', 'lid')
        self.b.advance(3)
        self.cl('run', ARE, 'start', ok=False)                                # balance dial not set (manual 4-2-6)
        self.cl('run', ARE, 'open', 'lid')
        self.b.advance(3)
        self.cl('run', ARE, 'load', '--mass', '%.1fg' % (cup.gross_kg() * 1e3))
        self.cl('run', ARE, 'close', 'lid')
        self.b.advance(3)
        self.cl('run', ARE, 'start', '--wait')
        self.assertGreater(cup.info.get('are310_mixing_index', 0.0), 0.99)

    def test_ne1000_feed_line_delivery(self):
        self.cl('robot', 'goto', 'fume_hood')
        self.assertIn('ne1000_syringe', self.w.containers)                     # the default lab's syringe is a ledger container
        rec = self.add('ne_vial', 'labware.agilent_hs_vial_20ml', 'hood_pad:P1', {}, cap='off')
        self.cl('robot', 'feed-line', NE, '--into', 'ne_vial')
        r = self.cl('robot', 'look', NE)
        self.assertIn('leads into ne_vial', r.out)
        self.cl('run', NE, 'syringe', 'loaded')
        self.cl('run', NE, 'direction', 'infuse')
        self.cl('run', NE, 'rate', '4mL/min')
        self.cl('run', NE, 'volume', '2mL')
        syr0 = self.w.containers['ne1000_syringe'].mass('water')
        v0 = rec.vented_kg.get('water', 0.0) + self.w.containers['ne1000_syringe'].vented_kg.get('water', 0.0)
        self.cl('run', NE, 'run')
        self.b.advance(60)
        got = rec.mass('water')
        syr = self.w.containers['ne1000_syringe']
        vented = rec.vented_kg.get('water', 0.0) + syr.vented_kg.get('water', 0.0) - v0
        self.assertAlmostEqual(got + syr.mass('water') + vented, syr0, delta=1e-9)                 # mass conserved (evaporation counted)
        self.assertGreater(got, 1.8e-3)
        self.cl('robot', 'feed-line', NE, '--into', 'none')

    def test_puresolv_joint_rules_and_booking(self):
        self.cl('robot', 'goto', 'fume_hood')
        full = self.add('ps_full', 'labware.radleys_rr99054_rbf_100ml', 'hood_pad:R1', {'water': 0.01})
        self.cl('robot', 'pick', 'ps_full')
        self.cl('robot', 'place', '%s:ch1' % PS, ok=False, code='FLASK_NOT_EMPTY')
        self.cl('robot', 'place', 'hood_pad:R1')
        f = self.add('ps_flask', 'labware.radleys_rr99054_rbf_100ml', 'hood_pad:R2', {})
        f.info['oven_dried'] = True
        self.cl('robot', 'pick', 'ps_flask')
        self.cl('robot', 'place', '%s:ch1' % PS)
        self.cl('call', PS, 'gas.isolation', '--open', 'true')
        self.cl('call', PS, 'valve.turn', '--channel', '1', '--position', 'refill')
        self.b.advance(20)
        self.cl('call', PS, 'valve.turn', '--channel', '1', '--position', 'dispense', '--direction', 'counterclockwise')
        self.cl('call', PS, 'needle.set', '--channel', '1', '--opening', '0.5')
        self.b.advance(60)
        self.cl('call', PS, 'needle.set', '--channel', '1', '--opening', '0')
        self.cl('robot', 'pick', 'ps_flask', ok=False, code='VALVE_OPEN')
        self.cl('call', PS, 'valve.turn', '--channel', '1', '--position', 'closed', '--direction', 'clockwise')
        self.cl('robot', 'pick', 'ps_flask')
        self.assertGreater(f.mass('tetrahydrofuran'), 0.005)
        self.assertGreater(f.mass('water'), 0.0)


if __name__ == '__main__':
    unittest.main()
