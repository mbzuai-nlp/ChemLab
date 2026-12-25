"""The reaction / controlled-atmosphere bridges (world/bridges_react.py) and world/atmosphere.py.

* Syrris Asia: bottles on the pump lines rebuild the runtime; the chip cells run the world's kinetics at the chip temperature
  (methyl benzoate conversion = the 4-CSTR result); the matter balances; refusals (capped bottle, a carrier the flow library lacks,
  changes during a run).
* Inert PureLab HE glovebox: the carry rule (nothing passes the glove wall except through the antechamber), the box O2 after an
  uncycled / a cycled antechamber and the purifier's decay, dry acetonitrile handled in the box vs in room air.
* Parr 4591: H2 from the cylinder line through the gas inlet, the runtime shows the world's pressure (host set_world_gas), the
  hydrogenation's uptake = the pressure drop (ideal gas + Henry), the head rules.
* Carbolite TF1: boat rules (sealed tube, hot), CuO + H2 reduction with forming gas through the MFC, pure H2 is a safety event.

    cd chemlab && python -m pytest -q tests_world/test_bridge_react.py      (about 1-2 min)
"""
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.world import atmosphere as A                           # noqa: E402
from chemlab.world import bridges as B                              # noqa: E402
from chemlab.world import bridges_react as BR                       # noqa: E402
from chemlab.world import substances as S                           # noqa: E402

ASIA, GB, PARR, TF1, MFC, XPR = ('syrris_asiadiscovery', 'inert_purelab_he_2gb', 'parr_4591', 'carbolite_tf1_12_60_300',
                                 'alicat_mc_1slpm_rev6', 'mt_xpr204e')
BOTTLE = 'labware.duran_gl45_100ml_clear'
VIAL2 = 'labware.agilent_vial_2ml_screw'


def make_lab(iids):
    cfg = single(list(iids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_react_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IIDS = ()

    def setUp(self):
        self.lab = make_lab(self.IIDS)
        self.w = self.lab.backend.world

    def tearDown(self):
        self.lab.stop()

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok is not None:
            self.assertEqual(r.exit_code == 0, ok, (a, r.out[-1500:], r.err[-500:]))
        return r

    def refused(self, code, *a):
        r = self.cl(*a, ok=False)
        self.assertIn(code, r.out + r.err)

    def new(self, cid, type_id, where, masses=None, cap='off'):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses or {}, cap=cap)


class Models(unittest.TestCase):
    def test_plugins_and_lab_air(self):
        B.load_plugins()
        self.assertEqual(B.PLUGIN_ERRORS, {})
        for iid in (ASIA, GB, PARR, TF1):
            self.assertIn(iid, B.BRIDGES)

        class W:                                     # a minimal world for lab_air
            ambient_K, ambient_rh = 295.15, 0.4
        air = A.lab_air(W())
        self.assertAlmostEqual(sum(air['y'].values()), 1.0, places=6)
        self.assertAlmostEqual(air['y']['water'], 0.4 * S.vapor_pressure('water', 295.15) / S.P_ATM_PA, places=8)
        self.assertGreater(air['y']['oxygen'], 0.20)


class SyrrisAsia(Base):
    IIDS = (ASIA,)

    def _feeds(self):
        v = 30e-6
        a = self.new('feed_a', BOTTLE, 'hood_pad:P1', {'benzoic_acid': 0.5 * 1e3 * v * S.molar_mass('benzoic_acid'),
                                                        'methanol': v * S.density('methanol')}, cap='on')
        a.info['dissolved'] = {'benzoic_acid'}
        self.new('feed_b', BOTTLE, 'hood_pad:P2', {'sulfuric_acid': 0.2 * 1e3 * v * S.molar_mass('sulfuric_acid'),
                                                   'methanol': v * S.density('methanol')}, cap='on')
        self.new('waste_1', BOTTLE, 'hood_pad:P3', {}, cap='off')
        self.new('vfrac', VIAL2, 'hood_pad:P4', {}, cap='off')

    def test_flow_esterification_matches_cstr_series_and_balances(self):
        self._feeds()
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'feed_a')
        self.refused('CAPPED', 'robot', 'place', ASIA + ':pump_1')
        self.cl('robot', 'place', 'hood_pad:P1')
        for cid, slot in (('feed_a', 'pump_1'), ('feed_b', 'pump_2')):
            self.cl('robot', 'uncap', cid)
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', '%s:%s' % (ASIA, slot))
        for cid, slot in (('waste_1', 'waste'), ('vfrac', 'collector_1')):
            self.cl('robot', 'pick', cid)
            self.cl('robot', 'place', '%s:%s' % (ASIA, slot))
        b = self.w.bridges[ASIA]
        self.assertTrue(b.taken)
        start = {}
        for c in self.w.containers.values():
            for sid, kg in list(c.masses.items()) + list(c.vented_kg.items()):
                start[sid] = start.get(sid, 0.0) + kg
        T = 393.15
        q = 50e-9 / 60
        self.cl('call', ASIA, 'pressure.set', '--backpressure_pa', '1000000')
        self.cl('call', ASIA, 'temperature.set', '--target_k', repr(T))
        self.cl('call', ASIA, 'method.configure', '--flow_rates_m3_s', json.dumps([q, q]), '--duration_s', '900', '--injection_times_s',
                '[0,0]', '--collection_windows', json.dumps([{'start_s': 600, 'end_s': 840, 'slot': 0}]))
        self.cl('run', ASIA, 'wait-temp')
        r = json.loads(self.cl('call', ASIA, 'acquisition.start', '--json').out)
        self.refused('RUNNING', 'robot', 'pick', 'feed_b')
        self.cl('wait', r['operation'], '--max', '1h')
        v = self.w.containers['vfrac']
        mb = v.mass('methyl_benzoate') / S.molar_mass('methyl_benzoate')
        ba = v.mass('benzoic_acid') / S.molar_mass('benzoic_acid')
        X = mb / (mb + ba)
        tau_rxn = 3600.0 / 2 ** ((T - 338.15) / 10.0)          # the shared template (L2, tau 3600 s at 338 K, q10 2)
        tau = 250e-9 / (2 * q)
        X_cstr = 1 - (1 + tau / 4 / tau_rxn) ** -4
        self.assertAlmostEqual(X, X_cstr, delta=0.03)
        # matter: bottles + cells + receivers + spilled = start + the priming methanol
        end = {}
        for c in self.w.containers.values():                     # evaporated from the open receivers counts as vented
            for sid, kg in list(c.masses.items()) + list(c.vented_kg.items()):
                end[sid] = end.get(sid, 0.0) + kg
        rec = b.mass_records()
        for sid, kg in list(rec['stores'].items()) + list(rec['vented'].items()):
            end[sid] = end.get(sid, 0.0) + kg
        for sid, kg in rec['spilled'].items():
            end[sid] = end.get(sid, 0.0) + kg
        for sid, kg in rec['sources'].items():
            start[sid] = start.get(sid, 0.0) + kg
        tot_s, tot_e = sum(start.values()), sum(end.values())
        self.assertAlmostEqual(tot_e, tot_s, delta=1e-6 * tot_s)

    def test_collector_move_to_vial(self):
        # 2026-11-02 (world-side): `collector move --vial N` = Asia Manager's Move to Vial (systems manual v1.2 p.67); the arm only
        self.cl('robot', 'goto', 'fume_hood')
        r = self.cl('run', ASIA, 'collector', 'move', '--vial', '6')
        self.assertIn('collector over vial 6', r.out)
        st = json.loads(self.cl('read', ASIA, '--json').out)
        flat = json.dumps(st)
        self.assertIn('collector.x_m', flat)
        b = self.w.bridges[ASIA]
        ev = self.w.backend.evaluator_read(ASIA, ['collector.x_m', 'collector.y_m'])
        self.assertIn('0.1', json.dumps(ev))
        self.refused('OUT_OF_RANGE', 'run', ASIA, 'collector', 'move', '--vial', '9')
        self.refused('OUT_OF_RANGE', 'run', ASIA, 'collector', 'move', '--vial', '2.5')
        r = self.cl('help', ASIA, 'collector')
        self.assertIn('Move to Vial', r.out)

    def test_carrier_without_model_is_refused(self):
        self.new('glyc', BOTTLE, 'hood_pad:P1', {'glycerol': 0.05}, cap='off')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'glyc')
        self.refused('NO_CARRIER_MODEL', 'robot', 'place', ASIA + ':pump_1')


class Glovebox(Base):
    IIDS = (GB,)

    def setUp(self):
        super().setUp()
        self.cl('call', GB, 'purification.set', '--enabled', 'true')
        m = 50e-6 * S.density('acetonitrile')
        self.new('mecn', BOTTLE, 'glovebox_pad:P1', {'acetonitrile': m, 'water': 8e-6 * m}, cap='on')
        self.new('va', VIAL2, 'glovebox_pad:P2', {}, cap='on')
        self.b = self.w.bridges[GB]
        self.cl('robot', 'goto', 'glovebox')

    def _in(self, cid, ante):
        self.cl('robot', 'pick', cid)
        self.cl('robot', 'place', '%s:%s' % (GB, ante))

    @staticmethod
    def ppm(c):
        return 1e6 * c.mass('water') / sum(c.masses.values())

    def test_carry_rule_and_uncycled_antechamber(self):
        self.cl('robot', 'pick', 'mecn')
        self.refused('DOOR_CLOSED', 'robot', 'place', GB + ':ante_1')
        self.refused('GLOVE_BARRIER', 'robot', 'place', GB + ':box_1')
        self.cl('robot', 'place', 'glovebox_pad:P1')
        self.cl('run', GB, 'open', 'outer')
        self._in('mecn', 'ante_1')
        self.cl('run', GB, 'close', 'outer')
        self.cl('call', GB, 'antechamber.inner_door.set', '--open', 'true')      # no cycle: the air goes into the box
        self.cl('wait', '5s')
        o2 = self.b.box_y()['oxygen']
        self.assertGreater(o2, 5e-3)                                                # ~1 % O2 (2.9 mol air into ~37 mol box gas)
        self.cl('robot', 'pick', 'mecn')
        self.refused('GLOVE_BARRIER', 'robot', 'goto', 'bench')
        self.refused('GLOVE_BARRIER', 'robot', 'place', 'glovebox_pad:P3')
        self.cl('robot', 'place', GB + ':box_1')
        self.cl('wait', '30min')                                                    # the purifier takes the excess out
        self.assertLess(self.b.box_y()['oxygen'], 0.01 * o2)
        r = json.loads(self.cl('read', GB, 'atmosphere.oxygen_mole_fraction', '--json').out)
        self.assertLessEqual(r['observations']['atmosphere.oxygen_mole_fraction']['value'], 1e-3)

    def test_dry_solvent_in_the_box_stays_dry_and_takes_water_in_air(self):
        self.cl('run', GB, 'open', 'outer')
        self._in('mecn', 'ante_1')
        self._in('va', 'ante_2')
        self.cl('run', GB, 'close', 'outer')
        self.cl('run', GB, 'cycle', '--cycles', '3', '--wait')
        self.cl('run', GB, 'open', 'inner')
        self.assertLess(self.b.max_o2, 1e-6)
        self._in('mecn', 'box_1')
        self._in('va', 'box_2')
        for a in (('robot', 'uncap', 'mecn'), ('robot', 'uncap', 'va'), ('robot', 'pipette', '--from', 'mecn', '--to', 'va', '--volume', '1mL'),
                  ('wait', '10min'), ('robot', 'recap', 'va')):
            self.cl(*a)
        self.assertAlmostEqual(self.ppm(self.w.containers['va']), 8.0, delta=0.2)
        # the same in room air: an open vial of dry acetonitrile takes water from the 40 % RH room
        self.new('vb', VIAL2, 'glovebox_pad:P5', {'acetonitrile': 0.8e-3, 'water': 0.8e-3 * 8e-6}, cap='off')
        self.cl('wait', '10min')
        self.assertGreater(self.ppm(self.w.containers['vb']), 30.0)


    def test_open_liquid_in_the_evacuated_antechamber_and_acetic_anhydride_in_air(self):
        self.new('open_meoh', VIAL2, 'glovebox_pad:P3', {'methanol': 0.8e-3}, cap='off')
        self.cl('run', GB, 'open', 'outer')
        self._in('open_meoh', 'ante_1')
        self.cl('run', GB, 'close', 'outer')
        self.cl('run', GB, 'cycle', '--cycles', '1', '--wait')
        rules = [e.get('rule') for e in self.w.events if e['kind'] == 'safety']
        self.assertIn('open_liquid_in_evacuated_antechamber', rules)
        # a liquid the library hydrolyses with water alone (acetic anhydride) takes up room moisture (the shared hydrolysis template
        # runs on it when the liquid is stirred: requires_stirring)
        self.assertIn('acetic_anhydride', A.water_reactive())
        ac = self.new('ac2o', VIAL2, 'glovebox_pad:P4', {'acetic_anhydride': 1.0e-3}, cap='off')
        self.cl('wait', '30min')
        took = ac.mass('water') + ac.mass('acetic_acid') * S.molar_mass('water') / (2 * S.molar_mass('acetic_acid'))
        self.assertGreater(took, 1e-8)                        # ~25 ug in 30 min (open 2 mL vial, 1 g, 40 % RH)


class Parr(Base):
    IIDS = (PARR,)

    def test_h2_charge_pressure_and_uptake(self):
        v = 50e-6
        self.new('sty', BOTTLE, 'hood_pad:P1', {'styrene': 0.4 * 1e3 * v * S.molar_mass('styrene'), 'methanol': v * S.density('methanol')})
        self.new('pdc', VIAL2, 'hood_pad:P2', {'palladium': 5e-6, 'graphite': 45e-6})
        self.cl('robot', 'goto', 'fume_hood')
        self.refused('CAPPED', 'robot', 'pipette', '--from', 'sty', '--to', BR.PARR_VESSEL, '--volume', '8mL')   # the head is its closure
        self.refused('USE_THE_HEAD', 'robot', 'uncap', BR.PARR_VESSEL)
        self.cl('run', PARR, 'open', 'vent')
        self.cl('run', PARR, 'open', 'lid')
        self.cl('robot', 'pipette', '--from', 'sty', '--to', BR.PARR_VESSEL, '--volume', '8mL')
        self.cl('robot', 'scrape', '--from', 'pdc', '--to', BR.PARR_VESSEL)
        self.cl('run', PARR, 'close', 'lid')
        self.cl('run', PARR, 'close', 'vent')
        ves = self.w.containers[BR.PARR_VESSEL]
        self.assertGreater(ves.mass('nitrogen'), 0)                             # the head closed over the headspace's air
        self.cl('robot', 'connect', 'cyl_h2_1:outlet', BR.PARR_INLET)
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'regulator', 'cyl_h2_1', '10bar')
        self.cl('robot', 'valve', 'cyl_h2_1', 'open')
        self.cl('wait', '60s')
        self.cl('robot', 'valve', 'cyl_h2_1', 'close')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'disconnect', BR.PARR_INLET)
        b = self.w.bridges[PARR]
        p0 = b.pressure_pa()
        self.assertAlmostEqual(p0, 11.0e5, delta=0.05e5)
        r = json.loads(self.cl('read', PARR, 'pressure.indicated_pressure_pa', '--json').out)
        self.assertAlmostEqual(r['observations']['pressure.indicated_pressure_pa']['value'], p0, delta=200.0)   # the runtime shows it
        self.cl('run', PARR, 'stir', '600rpm')
        self.cl('wait', '2h')
        pf = b.pressure_pa()
        ext = ves.kinetics.report()['styrene_hydrogenation_ethylbenzene']['extent_mol']
        T = ves.temperature_K
        vliq = 8e-6
        H = 4.79e-5                                                              # gas.henry('hydrogen', 'methanol')
        n_obs = (p0 - pf) * ((25e-6 - vliq) / (S.R_J_MOL_K * T) + H * vliq)
        self.assertAlmostEqual(n_obs, ext, delta=0.03 * ext)
        self.cl('run', PARR, 'stir', 'off')
        self.cl('run', PARR, 'open', 'lid', ok=False)                             # at 7 bar the head does not open
        self.cl('run', PARR, 'open', 'vent')
        self.cl('wait', '2min')
        self.cl('run', PARR, 'open', 'lid')
        self.cl('wait', '60s')
        self.assertEqual(ves.mass('hydrogen'), 0.0)                              # an open vessel holds no gas


class TubeFurnace(Base):
    IIDS = (TF1, MFC)

    def _boat(self, cuo=60e-6, cu=90e-6):
        b1 = self.w.containers['boat_1']
        b1.add('copper_oxide', cuo)
        b1.add('copper', cu)
        return b1

    def test_boat_rules_and_forming_gas_reduction(self):
        from chemlab.labtasks import l4_react as L4
        L4.add_forming_gas(self.lab)
        b1 = self._boat()
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('robot', 'pick', 'boat_1')
        self.refused('TUBE_CLOSED', 'robot', 'place', TF1 + ':tube')
        self.cl('run', TF1, 'power', 'off')
        self.cl('call', TF1, 'scene.set_end_seal', '--side', 'left', '--withdrawal_m', '0.12')
        self.cl('robot', 'place', TF1 + ':tube')
        self.cl('call', TF1, 'scene.set_end_seal', '--side', 'left', '--withdrawal_m', '0')
        for a, bb in (('cyl_fg_1:outlet', MFC + ':inlet'), (MFC + ':outlet', BR.TF1_IN), (BR.TF1_OUT, 'hood_exhaust:in')):
            self.cl('robot', 'connect', a, bb)
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'valve', 'cyl_fg_1', 'open')
        self.cl('robot', 'regulator', 'cyl_fg_1', '2bar')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('call', MFC, 'gas.select', '--gas_id', 'gas_nitrogen')
        self.cl('wait', '5')
        self.cl('call', MFC, 'flow.zero')
        self.cl('call', MFC, 'flow.set_setpoint', '--flow_rate_m3_s', repr(200e-6 / 60))
        self.cl('wait', '30min')
        y = self.w.gas.stream(BR.TF1_IN)['y']
        self.assertLess(y['oxygen'], 0.01)
        self.assertAlmostEqual(y['hydrogen'], 0.05, delta=0.005)
        self.cl('run', TF1, 'power', 'on')
        self.cl('run', TF1, 'set-temp', '350C')
        self.cl('wait', '40min')
        self.assertLess(b1.mass('copper_oxide'), 1e-3 * 60e-6)
        self.assertAlmostEqual(b1.mass('copper'), 90e-6 + 60e-6 * S.molar_mass('copper') / S.molar_mass('copper_oxide'), delta=1e-9)
        self.cl('call', TF1, 'scene.set_end_seal', '--side', 'left', '--withdrawal_m', '0.12', ok=False)   # power on: the runtime refuses
        self.cl('run', TF1, 'power', 'off')
        self.cl('robot', 'disconnect', BR.TF1_IN)
        self.cl('call', TF1, 'scene.set_end_seal', '--side', 'left', '--withdrawal_m', '0.12')
        self.refused('FURNACE_HOT', 'robot', 'pick', 'boat_1')
        self.assertFalse([e for e in self.w.events if e['kind'] == 'safety'])

    def test_pure_hydrogen_is_a_safety_event(self):
        self.cl('robot', 'goto', 'fume_hood')
        for a, bb in (('cyl_h2_1:outlet', MFC + ':inlet'), (MFC + ':outlet', BR.TF1_IN), (BR.TF1_OUT, 'hood_exhaust:in')):
            self.cl('robot', 'connect', a, bb)
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'valve', 'cyl_h2_1', 'open')
        self.cl('robot', 'regulator', 'cyl_h2_1', '2bar')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('call', MFC, 'gas.select', '--gas_id', 'gas_hydrogen')
        self.cl('wait', '5')
        self.cl('call', MFC, 'flow.zero')
        self.cl('call', MFC, 'flow.set_setpoint', '--flow_rate_m3_s', repr(500e-6 / 60))
        self.cl('wait', '20min')
        self.cl('run', TF1, 'set-temp', '300C')
        self.cl('wait', '20min')
        rules = [e.get('rule') for e in self.w.events if e['kind'] == 'safety']
        self.assertIn('tube_furnace_combustible_gas_without_gas_safety_system', rules)


if __name__ == '__main__':
    unittest.main()
