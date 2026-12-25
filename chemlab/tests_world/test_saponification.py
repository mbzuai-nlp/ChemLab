"""Alkaline ester hydrolysis in basic washes: kinetics.py law 'alkaline_hydrolysis' and the
saponification_* templates of assets/reactions/world_template_patches.json (k, Ea, D cited there).

    cd chemlab/tests_world && python -m unittest test_saponification        (about 1 s)
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.world import kinetics as K                    # noqa: E402
from chemlab.world import ledger as LG                     # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

M = S.molar_mass
ISOAMYL_3ML = 3.0e-6 * 876.0           # kg: 3 mL isoamyl acetate (the L5 task's scale)


def vial(masses, T=295.15, stirred=True, dissolved=()):
    c = LG.Container('w', 't', capacity_m3=1e-4, empty_mass_kg=0.05, info={'interior': {'radius_m': 0.0125},
                                                                           'dissolved': set(dissolved)})
    for sid, kg in masses.items():
        c.add(sid, kg)
    c.temperature_K, c.stirred = T, stirred
    return c


def run(c, minutes, dt=10.0):
    k = K.VesselKinetics()
    for _ in range(int(round(minutes * 60 / dt))):
        k.step(c, dt)
    return k


def wash(base, kg_per_kg_water, minutes, stirred=True):
    """3 mL isoamyl acetate shaken with 10 mL of an aqueous base; returns the share of the ester lost."""
    c = vial({'isoamyl_acetate': ISOAMYL_3ML, 'water': 0.010, base: kg_per_kg_water * 0.010}, stirred=stirred, dissolved=(base,))
    run(c, minutes)
    return 1.0 - c.mass('isoamyl_acetate') / ISOAMYL_3ML, c


class Templates(unittest.TestCase):
    def test_cited_constants(self):
        T = S.templates()
        e = T['saponification_ethyl_acetate_naoh']['rate']
        self.assertEqual(e['law'], 'alkaline_hydrolysis')
        self.assertAlmostEqual(e['k_ref_m3_mol_s'], 0.1120e-3, delta=1e-9)              # Tsujikawa and Inoue 1966: 0.1120 L/mol/s
        self.assertAlmostEqual(e['Ea_J_mol'], 11.56 * 4184.0, delta=1.0)                # 11.56 kcal/mol
        self.assertAlmostEqual(K.hydrolysis_k(T['saponification_ethyl_acetate_naoh'], 298.15), 0.1120e-3, delta=1e-8)   # A to 6 digits
        self.assertAlmostEqual(T['saponification_butyl_acetate_naoh']['rate']['k_ref_m3_mol_s'], 0.065e-3, delta=1e-9)
        self.assertAlmostEqual(T['saponification_methyl_benzoate_naoh']['rate']['k_ref_m3_mol_s'], 0.030e-3 * 9.01 / 2.87, delta=1e-9)
        for ester in ('ethyl_acetate', 'butyl_acetate', 'isoamyl_acetate', 'methyl_benzoate'):
            for base in ('naoh', 'na2co3', 'nahco3'):
                t = T['saponification_%s_%s' % (ester, base)]
                self.assertEqual(t['rate']['ester'], ester)
                self.assertTrue(K.is_hydrolysis(t))
        # the shared file keeps Matterix's template
        self.assertNotIn('law', S.shared_templates()['saponification_ethyl_acetate_naoh']['rate'])

    def test_arrhenius(self):
        t = S.templates()['saponification_ethyl_acetate_naoh']
        r = K.hydrolysis_k(t, 308.15) / K.hydrolysis_k(t, 298.15)
        self.assertAlmostEqual(r, math.exp(-t['rate']['Ea_J_mol'] / 8.314462618 * (1 / 308.15 - 1 / 298.15)), delta=1e-9)


class Law(unittest.TestCase):
    def test_homogeneous_second_order(self):
        """0.01 M ethyl acetate + 0.02 M NaOH in water at 25 C: the textbook second-order solution with k = 0.112 L/mol/s."""
        a0, b0, k = 0.01, 0.02, 0.1120
        c = vial({'water': 0.0997, 'ethyl_acetate': a0 * 0.1 * M('ethyl_acetate'), 'sodium_hydroxide': b0 * 0.1 * M('sodium_hydroxide')},
                 T=298.15, dissolved=('sodium_hydroxide',))
        run(c, 5, dt=5.0)
        e = math.exp((b0 - a0) * k * 300.0)
        x = a0 * b0 * (e - 1) / (b0 * e - a0)
        self.assertAlmostEqual(c.mass('ethyl_acetate') / (a0 * 0.1 * M('ethyl_acetate')), (a0 - x) / a0, delta=0.005)

    def test_short_bicarbonate_wash_costs_nothing(self):
        lost, _ = wash('sodium_bicarbonate', 0.05, 5)
        self.assertLess(lost, 1e-6)
        lost, _ = wash('sodium_bicarbonate', 0.05, 60)
        self.assertLess(lost, 1e-5)

    def test_long_naoh_wash_costs(self):
        lost, c = wash('sodium_hydroxide', 0.040, 30)             # 1 M NaOH, stirred 30 min
        self.assertGreater(lost, 0.10)
        self.assertGreater(c.mass('isoamyl_alcohol'), 0)
        self.assertGreater(c.mass('sodium_acetate'), 0)
        quiet, _ = wash('sodium_hydroxide', 0.040, 30, stirred=False)   # unstirred layers: limited by the interface
        self.assertLess(quiet, 0.02)
        self.assertGreater(quiet, 1e-4)
        carb, _ = wash('sodium_carbonate', 0.106, 30)             # 1 M Na2CO3: between
        self.assertGreater(carb, 1e-3)
        self.assertLess(carb, lost / 10)

    def test_bases_in_order_and_products(self):
        c = vial({'isoamyl_acetate': ISOAMYL_3ML, 'water': 0.010, 'sodium_hydroxide': 4e-5, 'sodium_carbonate': 1e-3},
                 dissolved=('sodium_hydroxide', 'sodium_carbonate'))
        k = run(c, 30)
        self.assertLess(c.mass('sodium_hydroxide'), 0.5 * 4e-5)                          # the hydroxide goes first ...
        self.assertEqual(k.extent_mol.get('saponification_isoamyl_acetate_na2co3', 0.0), 0.0)   # ... the carbonate waits
        for _ in range(6 * 360):
            k.step(c, 10.0)
        self.assertAlmostEqual(c.mass('sodium_hydroxide'), 0.0, delta=1e-9)
        self.assertGreater(k.extent_mol['saponification_isoamyl_acetate_na2co3'], 0)
        self.assertGreater(c.mass('sodium_bicarbonate'), 0)                              # then carbonate -> bicarbonate
        c = vial({'methyl_benzoate': 1e-3, 'ethyl_acetate': 1e-2, 'water': 0.010, 'sodium_bicarbonate': 5e-4},
                 dissolved=('sodium_bicarbonate',))
        k = run(c, 60)
        self.assertGreater(k.extent_mol['saponification_ethyl_acetate_nahco3'], 0)
        self.assertGreater(c.vented_kg.get('carbon_dioxide', 0.0) + c.mass('carbon_dioxide'), 0)   # bicarbonate -> CO2

    def test_acid_carried_over_takes_the_base_first(self):
        """The crude's acetic acid in excess over the bicarbonate: the charge balance gives an acidic water, no hydrolysis."""
        c = vial({'isoamyl_acetate': ISOAMYL_3ML, 'water': 0.010, 'sodium_bicarbonate': 2e-4, 'acetic_acid': 2e-3},
                 dissolved=('sodium_bicarbonate',))
        st = K.aqueous_state(c.phases()[0], c.temperature_K)
        self.assertLess(st['pH'], 6.0)
        run(c, 30)
        self.assertGreater(c.mass('isoamyl_acetate') / ISOAMYL_3ML, 1 - 1e-8)

    def test_salt_stays_in_the_water(self):
        st = K.aqueous_state({'isoamyl_acetate': 1e-3, 'water': 0.01, 'sodium_acetate': 1e-3, 'sodium_benzoate': 1e-3}, 295.15)
        self.assertEqual(set(st['org']), {'isoamyl_acetate'})

    def test_pool_hook(self):
        org = {'isoamyl_acetate': 3.5e-5}
        aq = {'water': 6.0e-5, 'sodium_hydroxide': 2.4e-6}
        o2, a2, ext = K.hydrolyse_pools(org, aq, 295.15, 17.0)
        self.assertGreater(ext.get('saponification_isoamyl_acetate_naoh', 0.0), 0)
        self.assertAlmostEqual(sum(o2.values()) + sum(a2.values()), sum(org.values()) + sum(aq.values()), delta=1e-15)
        self.assertGreater(a2.get('sodium_acetate', 0.0), 0)
        self.assertNotIn('sodium_acetate', o2)
        self.assertEqual(K.hydrolyse_pools({'isoamyl_acetate': 3.5e-5}, {'water': 6e-5}, 295.15, 17.0)[2], {})


if __name__ == '__main__':
    unittest.main()
