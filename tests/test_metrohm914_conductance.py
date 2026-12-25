"""Metrohm 914 (CHEM-005) 1.2.5 regression (2026-10-28, fix conductance_of_salt_solutions): template conductance of dilute
1:1 salt solutions (Kohlrausch + Debye-Hueckel-Onsager limiting law, ED 64002 ion library) and of pure water.
Run: python -m pytest -q tests/test_metrohm914_conductance.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "scripts", ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from basic40_runtime_measure import KS_ASSET_VERSION, Metrohm914Runtime  # noqa: E402
from basic40_templates import metrohm_914 as mt  # noqa: E402


class Metrohm914ConductanceTemplateTests(unittest.TestCase):
    def setUp(self):
        self.host = Metrohm914Runtime()
        self.host.create_instance("m_a")
        self.host.register_principal("learner", visibility="agent", instance_ids=["m_a"])
        self.host.register_principal("judge", visibility="evaluator")
        self.agent, self.judge = self.host.session("learner"), self.host.session("judge")
        self.n = 0

    def call(self, cap, session=None, **args):
        self.n += 1
        return (session or self.agent).invoke(instance_id="m_a", capability_id=cap, arguments=args, request_id=f"m_cond_{self.n}")

    def ok(self, cap, session=None, **args):
        response = self.call(cap, session, **args)
        self.assertEqual(response["status"], "succeeded", response)
        return response["result"]

    def prepare(self, slot="conductance"):
        self.ok("probe.set_installed", slot=slot, installed=True)
        self.ok("electrochemistry.select_probe", slot=slot)
        self.ok("electrochemistry.configure_endpoint", hold_s=2, tolerance_fraction=0)
        self.ok("power.set", enabled=True)

    def settle(self, solution):
        for _ in range(3):
            self.host.host_step_template(self.host.time_s + 1, solutions={"m_a": solution})
        return self.ok("electrochemistry.reading")

    def test_version(self):
        self.assertEqual(KS_ASSET_VERSION, "1.2.8")

    def test_electrolyte_conductance_of_dilute_salt_solutions(self):
        """1.2.5 (2026-10-28): conductance of dilute 1:1 salts (Kohlrausch + Debye-Hueckel-Onsager) and of pure water."""
        cell = 100.0

        def kappa(electrolytes, t=298.15):
            return mt.build_sample({"kind": "solution", "temperature_k": t, "electrolytes": electrolytes, "cell_constant_m_inv": cell})["sample"]["conductance_s"] * cell
        water = mt.build_sample({"kind": "water", "temperature_k": 298.15, "cell_constant_m_inv": cell})["sample"]
        self.assertIsNone(water["ph"])
        self.assertAlmostEqual(water["conductance_s"] * cell * 1e4 / 0.05501, 1.0, delta=0.01)  # ultrapure water 0.05501 uS/cm (18.18 MOhm cm) at 25 C
        for c, measured in ((1.0, 123.74), (10.0, 118.51)):                                     # NaCl molar conductivity, S cm2/mol
            lam = (kappa([{"substance_id": "nacl", "concentration_mol_m3": c}]) - water["conductance_s"] * cell) / c * 1e4
            self.assertAlmostEqual(lam / measured, 1.0, delta=0.012)
        kcl = kappa([{"substance_id": "kcl", "concentration_mol_m3": 10.0}])
        self.assertAlmostEqual(kcl / mt.conductivity_s_m(mt.standard("kcl_0p01_mol_kg_conductivity_wu1991"), 298.15), 1.0, delta=0.006)
        mix = kappa([{"substance_id": "nacl", "concentration_mol_m3": 2.0}, {"substance_id": "kno3", "concentration_mol_m3": 3.0}])
        self.assertGreater(mix, kappa([{"substance_id": "nacl", "concentration_mol_m3": 2.0}]))
        warm = kappa([{"substance_id": "nacl", "concentration_mol_m3": 1.0}], 308.15)
        cold = kappa([{"substance_id": "nacl", "concentration_mol_m3": 1.0}])
        self.assertAlmostEqual(warm / cold, 1.191, delta=0.01)  # 0.0191 /K: the meter's default compensation returns kappa(25 C)
        base = {"kind": "solution", "temperature_k": 298.15, "cell_constant_m_inv": cell, "electrolytes": [{"substance_id": "nacl", "concentration_mol_m3": 1.0}]}
        for bad in ({**base, "electrolytes": [{"substance_id": "nacl", "concentration_mol_m3": 10.5}]},           # above the limiting-law range
                    {**base, "electrolytes": [{"substance_id": "na2so4", "concentration_mol_m3": 1.0}]},          # not 1:1
                    {**base, "electrolytes": [{"substance_id": "sodium_chloride", "concentration_mol_m3": 1.0}]},  # not an ion-library id
                    {**base, "cell_constant_m_inv": None}, {**base, "temperature_k": 323.15},
                    {**base, "components": [{"substance_id": "acetic_acid", "concentration_mol_m3": 1.0}]},
                    {**base, "kind": "water"}, {**base, "kind": "conductivity_standard", "substance_id": "kcl_0p01_mol_kg_conductivity_wu1991"}):
            with self.assertRaises(ValueError):
                mt.build_sample(bad)
        self.prepare("conductance")
        reading = self.settle(base)
        self.assertAlmostEqual(reading["conductance_s"], mt.build_sample(base)["sample"]["conductance_s"], places=12)
        self.assertAlmostEqual(mt.build_sample(base)["sample"]["ph"], 7.0, delta=0.01)  # a neutral salt: the pH of water (ideal solution)
        report = self.ok("electrochemistry.template_reading")
        self.assertTrue(report["template_backed"])
        self.assertIn(mt.ION_REL, report["template_sources"])
        self.assertIsNone(report["truth"])
        self.assertEqual(self.ok("electrochemistry.template_reading", session=self.judge)["truth"]["solution"]["electrolytes"][0]["substance_id"], "nacl")

