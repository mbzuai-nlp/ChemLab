"""The physics round of the material world: the models switched on and the world fixes, one test each,
plus the bridge wiring (Mya 4 1.2.5, FLLEX 1.1.3, H-Cube 1.1.2, Selekt 1.2.2; the RV 10 1.3.2 charge calls are
in test_rv10).

    cd chemlab/tests_world && python -m unittest test_physics_round4      (about 60 s)
"""
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import kinetics as K                    # noqa: E402
from chemlab.world import layout as L                      # noqa: E402
from chemlab.world import ledger as LG                     # noqa: E402
from chemlab.world import robot as RB                      # noqa: E402
from chemlab.world import substances as S                  # noqa: E402
from chemlab.world import unitops as U                     # noqa: E402
from chemlab.world import workup as WU                     # noqa: E402
from chemlab.world.bridges_fllex import aqueous_pH         # noqa: E402

IDS = ['radleys_mya4', 'vacuubrand_pc3001_vario_select', 'ika_plate_rctdigital', 'esco_efa5uduvw', 'syrris_asiafllex']


def make_lab(ids=IDS, world=None):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = dict(world or {})
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_phys4_'), cfg, sandbox=False)


def run_evap(c, minutes, dt=1.0, **kw):
    """Evaporate container c for ``minutes`` at its own temperature (held), returns kg lost per species."""
    lost = {}
    T0 = c.temperature_K
    for _ in range(int(minutes * 60 / dt)):
        for sid, kg in U.evaporate(c, dt, **kw).items():
            lost[sid] = lost.get(sid, 0.0) + kg
        c.temperature_K = T0
    return lost


class Data(unittest.TestCase):
    """Substance data and pure model functions (no lab)."""

    def test_boiling_point_at_inverts_vapor_pressure(self):
        for sid, p in (('water', 1000.0), ('water', 101325.0), ('methyl_benzoate', 2000.0), ('ethanol', 15000.0),
                       ('phenylpropanol', 100.0), ('isoamyl_alcohol', 500.0), ('p_cymene', 101325.0)):
            T = S.boiling_point_at(sid, p)
            self.assertIsNotNone(T, sid)
            self.assertAlmostEqual(S.vapor_pressure(sid, T) / p, 1.0, delta=1e-6, msg=(sid, p, T))

    def test_salts_are_solids_that_dissolve(self):
        for sid, rho in (('sodium_chloride', 2170.0), ('sodium_sulfate', 2671.0), ('sodium_acetate', 1528.0), ('potassium_iodide', 3120.0),
                         ('sodium_hydroxide', 2130.0), ('silver_nitrate', 4350.0)):
            self.assertEqual(S.ledger_phase(sid, 298.15), 'solid', sid)
            self.assertEqual(S.density(sid), rho)
            self.assertIsNotNone(S.water_solubility(sid, 298.15), sid)
        c = LG.Container('brine', 't', capacity_m3=1e-4, empty_mass_kg=0.05, masses={'water': 0.010, 'sodium_chloride': 0.005})
        liquid, solid, _ = c.phases()
        self.assertAlmostEqual(liquid['sodium_chloride'], S.water_solubility('sodium_chloride', 295.15) * 0.010, delta=1e-9)
        self.assertGreater(solid['sodium_chloride'], 0.0013)                           # 5 g in 10 g water: ~1.4 g stays solid

    def test_organic_solubility_tables(self):
        self.assertAlmostEqual(S.organic_solubility('salicylic_acid', 'ethanol', 298.0), 0.32538 / (1 - 0.32538), delta=1e-3)
        self.assertAlmostEqual(S.organic_solubility('benzoic_acid', 'ethanol', 303.15), 0.6461, delta=1e-4)
        b20, b60 = S.organic_solubility('biphenyl', 'ethanol', 292.65), S.organic_solubility('biphenyl', 'ethanol', 333.15)
        self.assertAlmostEqual(b20, 0.0998, delta=1e-6)
        self.assertGreater(b60 / b20, 2.0)                                              # the ideal-solution slope (dHfus 18.6 kJ/mol)
        self.assertIsNone(S.organic_solubility('biphenyl', 'toluene', 298.15))
        # ledger: biphenyl in ethanol crystallizes on cooling (it used to be 0.2 kg/kg at every temperature)
        c = LG.Container('bp', 't', capacity_m3=1e-4, empty_mass_kg=0.05, masses={'ethanol': 0.010, 'biphenyl': 0.0025}, temperature_K=333.15)
        self.assertNotIn('biphenyl', c.phases()[1])
        c.temperature_K = 292.65
        self.assertAlmostEqual(c.phases()[1]['biphenyl'], 0.0025 - 0.0998 * 0.010, delta=1e-7)
        # an organic solid without data keeps the shared assumed limit
        c = LG.Container('ac', 't', capacity_m3=1e-4, empty_mass_kg=0.05, masses={'ethanol': 0.010, 'acetanilide': 0.005})
        self.assertAlmostEqual(c.phases()[0]['acetanilide'], LG.ORGANIC_SOLUBILITY_KG_PER_KG * 0.010, delta=1e-9)

    def test_partition_measured_ratio_and_ionized_without_logp(self):
        # acetic acid between butyl acetate and water: the measured D_w 0.541 (Ince 2002), mass basis
        org, aq = U.partition({'butyl_acetate': 0.010, 'acetic_acid': 0.001}, {'water': 0.010}, 2.5)
        share = org['acetic_acid'] / 0.001
        neutral = 1 - U.ionized_fraction('acetic_acid', 2.5)
        d = 0.541 * neutral
        self.assertAlmostEqual(share, d * 0.011 / (d * 0.011 + 0.010), delta=1e-6)     # D M_org / (D M_org + M_aq), the pools' masses
        # phenylboronic acid has no logP: neutral form organic, the boronate (pKa 8.83) stays in the water at pH 10.5
        org, aq = U.partition({'ethyl_acetate': 0.010, 'phenylboronic_acid': 0.001}, {'water': 0.010}, 10.5)
        self.assertGreater(aq['phenylboronic_acid'], 0.95 * 0.001)
        org, aq = U.partition({'ethyl_acetate': 0.010, 'phenylboronic_acid': 0.001}, {'water': 0.010}, 4.0)
        self.assertGreater(org['phenylboronic_acid'], 0.99 * 0.001)

    def test_fllex_potassium_salts_count(self):
        n = 0.002
        na = aqueous_pH(({'sodium_carbonate': n * S.molar_mass('sodium_carbonate'), 'acetic_acid': 0.001},), 1e-5)
        k = aqueous_pH(({'potassium_carbonate': n * S.molar_mass('potassium_carbonate'), 'acetic_acid': 0.001},), 1e-5)
        self.assertAlmostEqual(na, k, delta=1e-6)
        kb = aqueous_pH(({'potassium_bicarbonate': n * S.molar_mass('potassium_bicarbonate')},), 1e-5)
        nb = aqueous_pH(({'sodium_bicarbonate': n * S.molar_mass('sodium_bicarbonate')},), 1e-5)
        self.assertAlmostEqual(kb, nb, delta=1e-6)

    def test_quantos_rate_from_the_brochure(self):
        cfg = json.loads(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs', 'all203.json')).read())
        e = next(x for x in cfg['instruments'] if x['id'] == 'mt_quantos_q2_xpe206dr')
        rates = [st['kwargs']['rate_kg_s'] for st in e['setup'] if st.get('host') == 'host_configure_dosing']
        self.assertEqual(len(rates), 1)
        self.assertAlmostEqual(rates[0] * 71.0, 1e-3, delta=1e-9)                       # 1000 mg CaCO3 in 71 s (brochure p.5)


class Kinetics(unittest.TestCase):
    def _fischer(self, acid_mol, alcohol_mol, water_mol=0.0, T=393.15, hours=12):
        c = LG.Container('x', 't', capacity_m3=1e-4, empty_mass_kg=0.05)
        c.add('acetic_acid', acid_mol * S.molar_mass('acetic_acid'))
        c.add('isoamyl_alcohol', alcohol_mol * S.molar_mass('isoamyl_alcohol'))
        c.add('sulfuric_acid', 2e-4)
        if water_mol:
            c.add('water', water_mol * S.molar_mass('water'))
        c.temperature_K, c.stirred = T, True
        k = K.VesselKinetics()
        for _ in range(int(hours * 60)):
            k.step(c, 60.0)
        return c, k

    def test_fischer_equilibrium_follows_the_charge(self):
        t = S.templates()['fischer_esterification_isoamyl_acetate']
        self.assertIsNone(t['rate']['max_conversion'])
        K393 = K.VesselKinetics.equilibrium_K(t, 393.15)
        x1 = math.sqrt(K393) / (1 + math.sqrt(K393))
        c, _ = self._fischer(0.05, 0.05)
        self.assertAlmostEqual(c.mass('isoamyl_acetate') / S.molar_mass('isoamyl_acetate') / 0.05, x1, delta=0.01)
        c, _ = self._fischer(0.05 * 2.53, 0.05)                                          # the L5 gold's acid excess
        self.assertGreater(c.mass('isoamyl_acetate') / S.molar_mass('isoamyl_acetate') / 0.05, 0.85)
        # an ester with much water runs back (hydrolysis) towards the same K
        c = LG.Container('h', 't', capacity_m3=1e-4, empty_mass_kg=0.05)
        c.add('isoamyl_acetate', 0.02 * S.molar_mass('isoamyl_acetate'))
        c.add('water', 0.2 * S.molar_mass('water'))
        c.add('acetic_acid', 1e-4 * S.molar_mass('acetic_acid'))
        c.add('isoamyl_alcohol', 1e-4 * S.molar_mass('isoamyl_alcohol'))
        c.add('sulfuric_acid', 2e-4)
        c.temperature_K, c.stirred = 393.15, True
        k = K.VesselKinetics()
        for _ in range(12 * 60):
            k.step(c, 60.0)
        n = {s: c.mass(s) / S.molar_mass(s) for s in ('isoamyl_acetate', 'water', 'acetic_acid', 'isoamyl_alcohol')}
        Q = n['isoamyl_acetate'] * n['water'] / (n['acetic_acid'] * n['isoamyl_alcohol'])
        self.assertAlmostEqual(Q / K393, 1.0, delta=0.02)
        self.assertLess(n['isoamyl_acetate'], 0.02 * 0.9)

    def test_patched_templates(self):
        T = S.templates()
        a = T['aspirin_synthesis_acetylation']
        self.assertEqual(a['conditions']['temperature_K'][0], 303.15)
        k55 = 1.0 / a['rate']['time_constant_s'] * a['rate']['q10'] ** ((328.15 - a['rate']['reference_temperature_K']) / 10)
        self.assertGreater(k55, 6.45e-3)                                                 # Vogel: >= 99.7 % in 15 min at 50-60 C
        self.assertEqual(T['fischer_esterification_methyl_benzoate']['conditions']['temperature_K'][1], 423.15)
        self.assertEqual(T['aniline_acetylation_acetanilide']['conditions']['temperature_K'][1], 423.15)
        self.assertEqual(S.shared_templates()['aspirin_synthesis_acetylation']['conditions']['temperature_K'][0], 323.15)   # shared file untouched
        for rid in ('alpha_terpinene_photooxygenation_rose_bengal_550nm', 'suzuki_coupling_biphenyl_iodobenzene',
                    'fischer_esterification_methyl_benzoate'):
            t = T[rid]
            m_in = sum(float(nu) * S.molar_mass(s) for s, nu in t['reactants'].items())
            m_out = sum(float(nu) * S.molar_mass(s) for s, nu in t['products'].items())
            self.assertAlmostEqual(m_in, m_out, delta=1e-4 * m_in, msg=rid)
        self.assertEqual(T['alpha_terpinene_photooxygenation_rose_bengal_550nm']['products']['ascaridole'], 0.91)


class Evaporation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab()
        cls.w = cls.lab.backend.world
        cls.rbf50 = cls.w.find_type({'family': 'round_bottom_flask', 'capacity_ml': 50})

    def new(self, cid, type_id, masses, T=None):
        c = self.w.new_container(cid, type_id, {'place': 'glassware_cabinet', 'position': 'G99'}, masses=masses)
        c.location = {}
        if T is not None:
            c.temperature_K = T
        return c

    def test_headspace_rate_of_a_flask(self):
        c = self.new('ev_rbf', self.rbf50, {'ethanol': 12e-6 * S.density('ethanol')}, T=295.15)
        mg_min = sum(run_evap(c, 10, 5.0, model='headspace', rh=0.0).values()) * 1e6 / 10
        self.assertTrue(0.3 < mg_min < 0.7, mg_min)                                     # Stefan-tube estimate 0.55 mg/min (fidelity_world)
        c2 = self.new('ev_rbf2', self.rbf50, {'ethanol': 12e-6 * S.density('ethanol')}, T=295.15)
        film = sum(run_evap(c2, 10, 5.0, model='film', rh=0.0).values()) * 1e6 / 10
        self.assertGreater(film, 5 * mg_min)

    def test_humidity_holds_water_back(self):
        c = self.new('ev_w', self.rbf50, {'water': 10e-3})
        dry = sum(run_evap(c, 10, 5.0, rh=0.0, ambient_K=c.temperature_K).values())
        wet = sum(run_evap(c, 10, 5.0, rh=0.4, ambient_K=c.temperature_K).values())
        self.assertAlmostEqual(wet / dry, 0.6, delta=0.05)

    def test_vacuum_speeds_surface_evaporation(self):
        a = self.new('ev_mb1', self.rbf50, {'methyl_benzoate': 1.2e-3}, T=313.15)
        b = self.new('ev_mb2', self.rbf50, {'methyl_benzoate': 1.2e-3}, T=313.15)
        at_atm = sum(run_evap(a, 5, 1.0, p_env=101325.0).values())
        at_vac = sum(run_evap(b, 5, 1.0, p_env=15000.0).values())
        self.assertGreater(at_vac, 3 * at_atm)

    def test_boiling_falls_through_to_the_surface_route(self):
        """0.3 g methanol in methyl benzoate at a 40 C source and 150 mbar: the bubble point reaches the source, the heat-limited
        boiling stops, and the methanol keeps leaving by the surface route (l5mb: it used to stay for good)."""
        c = self.new('ev_mix', self.rbf50, {'methanol': 0.3e-3, 'methyl_benzoate': 1.2e-3, 'sulfuric_acid': 0.05e-3}, T=313.15)
        lost = {}
        for _ in range(3600):
            for sid, kg in U.evaporate(c, 1.0, source_K=313.15, ua_w_k=3.0, p_env=15000.0).items():
                lost[sid] = lost.get(sid, 0.0) + kg
            c.temperature_K = 313.15
        # the old branch boiled ever more slowly towards the composition whose bubble point is the source temperature and then
        # stopped (q -> 0); now the methanol keeps leaving past it
        self.assertGreater(U.bubble_point(c, 15000.0), 313.15 + 1.0)
        self.assertLess(lost.get('methyl_benzoate', 0.0), 0.05 * 1.2e-3)

    def test_biphenyl_sublimes_slowly(self):
        wg = self.w.find_type({'family': 'watch_glass'})
        c = self.new('sub_bp', wg, {'biphenyl': 1e-3})
        atm = sum(run_evap(c, 60, 10.0).values())
        self.assertTrue(1e-7 < atm < 1e-4, atm)                                          # sub-mg per hour from a watch glass at 22 C
        d = self.new('sub_bp2', wg, {'biphenyl': 1e-3}, T=333.15)
        vac = sum(run_evap(d, 60, 10.0, p_env=1500.0).values())
        self.assertGreater(vac, 20 * atm)                                                # a warm vacuum oven takes noticeably more


class WorldWorkup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab()
        cls.w = cls.lab.backend.world
        cls.funnel = cls.w.find_type({'family': 'buchner_funnel'})
        cls.flask = cls.w.find_type({'family': 'filter_flask'})
        cls.beaker = cls.w.find_type('labutopia.beaker_100ml')

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def test_empty_vessel_cools(self):
        f = self.w.new_container('pw_funnel', self.funnel, self.w.parse_location('bench_pad:P5'), masses={})
        f.temperature_K = f.info['wall_K'] = 353.15
        self.cl('wait', '5min')
        T5 = f.temperature_K
        self.assertTrue(self.w.ambient_K + 5 < T5 < 353.15 - 5, T5)                    # pre-warmed, cooling in air (it used to stay at 80 C)
        self.cl('wait', '60min')
        self.assertLess(f.temperature_K, self.w.ambient_K + 1.0)
        f.location = {'place': 'glassware_cabinet', 'position': 'G95'}

    def test_funnel_wall_is_its_own_node(self):
        """A boiling-hot pour into a cold porcelain funnel: the contents are not at once at the mixed temperature with 224 g of
        porcelain (as before); a pre-warmed funnel keeps them hotter."""
        out = {}
        for tag, wall in (('cold', self.w.ambient_K), ('warm', 363.15)):
            fl = self.w.new_container('wf_fl_' + tag, self.flask, self.w.parse_location('hood_pad:P%d' % (3 if tag == 'cold' else 5)), masses={})
            f = self.w.new_container('wf_' + tag, self.funnel, {'on': fl.id}, masses={})
            f.temperature_K = f.info['wall_K'] = wall
            src = self.w.new_container('wf_src_' + tag, self.beaker, self.w.parse_location('hood_pad:P%d' % (4 if tag == 'cold' else 6)),
                                       masses={'water': 0.020})
            src.temperature_K = 368.15
            self.cl('robot', 'goto', 'fume_hood')
            self.cl('robot', 'pick', src.id)
            self.cl('robot', 'pour', '--to', f.id, '--all')
            T0 = f.temperature_K if f.masses else None
            self.cl('robot', 'place', src.where() if False else 'hood_pad:P%d' % (4 if tag == 'cold' else 6))
            out[tag] = (T0, fl)
        self.assertGreater(out['cold'][0], 360.0)                                        # contents still hot right after the pour
        self.assertGreater(self.w.containers['wf_warm'].info['wall_K'], self.w.containers['wf_cold'].info['wall_K'])

    def test_stirred_vessel_pours_its_solid(self):
        """A flask lifted off a running stirrer pours its suspended solid (l4wu: it used to pour clear liquid)."""
        b = self.w.new_container('st_b', self.beaker, self.w.parse_location('bench_pad:P1'), masses={'water': 0.030, 'silica': 0.002})
        dst = self.w.new_container('st_d', self.beaker, self.w.parse_location('bench_pad:P2'), masses={})
        self.cl('robot', 'goto', 'bench')
        self.cl('robot', 'pick', b.id)
        self.cl('robot', 'place', 'ika_plate_rctdigital:plate')
        self.cl('run', 'ika_plate_rctdigital', 'stir', '300rpm')
        self.cl('wait', '2min')
        self.assertTrue(b.stirred)
        self.cl('robot', 'pick', b.id)
        self.cl('robot', 'pour', '--to', dst.id, '--all')
        self.assertGreater(dst.mass('silica'), 0.5 * 0.002 * RB.SUSPENDED_SHARE)
        self.cl('robot', 'place', 'bench_pad:P1')
        for c in (b, dst):
            c.location = {'place': 'glassware_cabinet', 'position': 'G9%d' % (0 if c is b else 1)}


class Mya4VesselChange(unittest.TestCase):
    """radleys_mya4 1.2.5 : a vessel can be changed in a zone that was heated, once its heating and stirring
    are off; the bridge passes the new liquid's temperature (a trial runs was blocked: every zone refused new vessels)."""

    def test_heat_cool_swap_reheat(self):
        lab = make_lab(['radleys_mya4', 'esco_efa5uduvw'])
        w = lab.backend.world

        def cl(*a, ok=True):
            r = lab.chemlab(*a)
            if ok:
                self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
            return r
        rbf = w.find_type({'family': 'round_bottom_flask', 'capacity_ml': 50})
        st = L.station_of_instrument('radleys_mya4')
        pad = [p for p, s in L.PADS.items() if s == st][0]
        rings = L.CORK_RING_POSITIONS.get(pad) or []
        a = w.new_container('m4_a', rbf, w.parse_location('%s:%s' % (pad, rings[0])), masses={'water': 0.010})
        b = w.new_container('m4_b', rbf, w.parse_location('%s:%s' % (pad, rings[1])), masses={'water': 0.010})
        vial = w.new_container('m4_v', 'labware.agilent_hs_vial_20ml', w.parse_location('%s:P1' % pad), masses={'water': 0.005}, cap='on')
        cl('robot', 'goto', st)
        cl('robot', 'pick', a.id)
        cl('robot', 'place', 'radleys_mya4:zone_3')
        cl('run', 'radleys_mya4', 'stir', '300rpm', '--zone', '3')
        cl('run', 'radleys_mya4', 'set-temp', '60C', '--zone', '3')
        cl('run', 'radleys_mya4', 'heat', 'on', '--zone', '3')
        cl('wait', '20min')
        self.assertGreater(a.temperature_K, 323.15)
        cl('run', 'radleys_mya4', 'heat', 'off', '--zone', '3')
        cl('run', 'radleys_mya4', 'stir', 'off', '--zone', '3')
        cl('wait', '2min')
        cl('robot', 'pick', a.id)
        cl('robot', 'place', '%s:%s' % (pad, rings[0]))
        cl('robot', 'pick', b.id)
        cl('robot', 'place', 'radleys_mya4:zone_3')                                      # the same zone, still warm
        cl('robot', 'pick', vial.id)
        cl('robot', 'place', 'radleys_mya4:zone_1')                                      # another zone
        self.assertEqual([n for n in w.bridges['radleys_mya4'].notes if n.get('container') == b.id][-1]['configure'], 'succeeded')
        self.assertEqual([n for n in w.bridges['radleys_mya4'].notes if n.get('container') == vial.id][-1]['configure'], 'succeeded')
        cl('run', 'radleys_mya4', 'stir', '300rpm', '--zone', '3')
        cl('run', 'radleys_mya4', 'set-temp', '60C', '--zone', '3')
        cl('run', 'radleys_mya4', 'heat', 'on', '--zone', '3')
        cl('wait', '20min')
        self.assertGreater(b.temperature_K, 330.0)                                       # the new flask (it came at 22 C) is heated


class FllexMembrane(unittest.TestCase):
    """syrris_asiafllex 1.1.3 : out of service only while the membrane is wetted; the bridge never rebuilds a
    wetted module; the agent's membrane.replace puts it back in service."""

    def test_wetted_module_waits_for_a_new_membrane(self):
        lab = make_lab(['syrris_asiafllex', 'esco_efa5uduvw'])
        b = lab.backend.world.bridges['syrris_asiafllex']
        rt = b.host
        rt.wetted = True
        b.out_of_service = 'its PTFE membrane is wetted by the aqueous phase (MEMBRANE_WETTING); the membrane must be replaced'
        self.assertFalse(b.rebuild(why='test'))                                         # refused: a rebuild would hide the wetting
        self.assertTrue(b.host.wetted)
        self.assertIn('membrane.replace', b._try_load())
        lab.chemlab('call', 'syrris_asiafllex', 'pressure.release')                       # manual p.31: pressure to 0 before the fluidics come apart
        lab.chemlab('wait', '2min')
        r = lab.chemlab('call', 'syrris_asiafllex', 'membrane.replace')
        self.assertEqual(r.exit_code, 0, (r.out, r.err))
        self.assertFalse(b.host.wetted)
        self.assertIsNone(b.out_of_service)


class HcubeReconfigure(unittest.TestCase):
    """thalesnano_hcube 1.1.2 : a bottle change re-runs plant.configure on the same runtime (no rebuild)."""

    def test_bottle_change_reconfigures(self):
        lab = make_lab(['thalesnano_hcube', 'esco_efa5uduvw'])
        w = lab.backend.world
        b = w.bridges['thalesnano_hcube']
        st = L.station_of_instrument('thalesnano_hcube')
        pad = [p for p, s in L.PADS.items() if s == st][0]
        bottle = w.find_type({'family': 'media_bottle', 'capacity_ml': 100}) or w.find_type('labutopia.beaker_100ml')
        f1 = w.new_container('hc_f1', bottle, w.parse_location('%s:P1' % pad), masses={'ethanol': 0.020, 'cinnamyl_alcohol': 0.0005}, cap='off')
        f2 = w.new_container('hc_f2', bottle, w.parse_location('%s:P2' % pad), masses={'ethanol': 0.020}, cap='off')

        def cl(*a):
            r = lab.chemlab(*a)
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
            return r
        cl('robot', 'goto', st)
        cl('robot', 'pick', f1.id)
        cl('robot', 'place', 'thalesnano_hcube:sample_inlet')
        rt_first = b.host
        cl('robot', 'pick', f2.id)
        cl('robot', 'place', 'thalesnano_hcube:solvent_inlet')
        self.assertTrue(b.loads[-1].get('reconfigured'), b.loads[-1]['steps'])
        self.assertIs(b.host, rt_first)                                                  # the same runtime, set up again
        self.assertAlmostEqual(b.host.plant['solvent_volume_m3'], f2.liquid_volume_phase_m3(), delta=1e-9)


if __name__ == '__main__':
    unittest.main()
