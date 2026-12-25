"""Sample consumables of the particle / dispersion characterisation instruments (2026-10-28) for the chemlab
material world (chemlab/chemlab/world/bridges_size.py; stocked in the characterisation room's characterization_drawer).

* labware.microtrac_turbiscan_vial_20ml - Microtrac (Formulaction) TURBISCAN standard 20 mL cylindrical glass vial: disposable, closed
  with a cap and a disposable PTFE seal against evaporation at elevated temperature (TURBISCAN range brochure, accessories 'STANDARD
  VIALS (20 ML)', and TURBISCAN LAB product data sheet (de) 'STANDARD-FLÄSCHCHEN (20 ML)'; sample volume 2-20 mL in the LAB's
  specifications); outer diameter 27.5 mm x 72.5 mm, wall 1.2 mm (TURBISCAN consumables list as recorded in the instrument asset's
  contract source 'manufacturer_consumables', norlab.com file 9806 p.3; the instrument runtime's sample geometry uses the same
  25.1 mm inner diameter).

Documented: identity, use, volume, outer diameter, height and wall.  Not published, therefore stated assumptions: the floor thickness
(1.5 mm, flat), the mass (modelled glass volume x 2230 kg/m3), and the cap (not modelled: the world treats a vial in the instrument as
closed by its cap - the bridge stops evaporation there).  Manufacturer documents read on this machine are not copied.  No Isaac/USD
conversion this round.

Register (one small Edit): "size_ware" in build_labware.registries().
"""
from __future__ import annotations

from containers import GLASS_CLEAR
import consumables as CS
from sources import SOURCES as _GLOBAL_SOURCES

MAN = "Chemistry-Sim/references/manuals"

LOCAL = {
    "turbiscan_vials": {
        "kind": "manufacturer",
        "reference": "Microtrac TURBISCAN range brochure and TURBISCAN LAB product data sheet (de) (" + MAN + "/microtrac_turbiscanlab/, local copies)",
        "locator": "brochure accessories: 'STANDARD VIALS (20 ML) Cylindrical glass vials have a recommended volume of approximately 20 mL. They are "
                   "disposable ... closed thanks to a cap and a disposable PTFE seal'; data sheet: 'STANDARD-FLÄSCHCHEN (20 ML)', 'Probenmenge 2 - 20 mL'",
        "note": "Identity and use of the TURBISCAN standard vial.", "licence": "facts (page references)"},
    "turbiscan_vial_dims": {
        "kind": "manufacturer",
        "reference": "TURBISCAN consumables list (norlab.com/file/9806, p.3 Consumables), as recorded in the TURBISCAN LAB asset contract "
                     "(assets/expansion_batch03/t4_measure/microtrac_turbiscanlab/asset.contract.json, source manufacturer_consumables)",
        "locator": "'20 mL vial OD 27.5 x 72.5 mm, wall 1.2 mm' (4 mL vial OD 15 x 45 mm)",
        "note": "Dimensions of the 20 mL vial.", "licence": "facts"},
    "turbiscan_vial_assumption": {
        "kind": "assumption", "reference": "floor, mass and cap of the 20 mL TURBISCAN vial (not published)",
        "locator": "flat floor 1.5 mm; mass = modelled glass volume x 2230 kg/m3 (borosilicate); cap and PTFE seal not modelled",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def turbiscan_vial():
    R, H, wall, floor = 0.01375, 0.0725, 0.0012, 0.0015
    outer = [(0.0, 0.0), (R, 0.0), (R, H)]
    inner = [(R - wall, H), (R - wall, floor), (0.0, floor)]
    a = CS._open_revolved("microtrac_turbiscan_vial_20ml", "TURBISCAN 20 mL 标准玻璃样品瓶（Ø27.5 × 72.5 mm）",
                          "Microtrac TURBISCAN standard 20 mL glass vial, OD 27.5 x 72.5 mm",
                          "turbiscan_vial", "turbiscan_vial_20ml", outer, inner, "borosilicate_3_3", GLASS_CLEAR, 2.0e-5,
                          "documented (TURBISCAN brochure: recommended volume about 20 mL)",
                          ("turbiscan_vial", "turbiscan_cell", "vial"), "Microtrac (Formulaction)", "TURBISCAN standard vial 20 mL (with cap and PTFE seal)",
                          "TURBISCAN 20 mL vial", ("turbiscan_vials", "turbiscan_vial_dims", "turbiscan_vial_assumption", "robot_access"),
                          "turbiscan_vial_dims",
                          ["Ø27.5 × 72.5 mm、壁厚 1.2 mm 按 TURBISCAN 耗材表（仪器资产合同来源 manufacturer_consumables）；推荐装样约 20 mL、一次性、"
                           "带盖与 PTFE 垫按 TURBISCAN 宣传册；底厚与质量为假设；瓶盖未建模（瓶在仪器中视为盖紧）。",
                           "装样 2–20 mL（LAB 规格）；瓶从顶部放入测量室，扫描头沿瓶高 0–55 mm 扫描。"],
                          "Microtrac TURBISCAN LAB 分散体稳定性分析仪的 20 mL 标准玻璃样品瓶。", n_ring=16, min_t=0.0012,
                          fit={"instrument.microtrac_turbiscanlab": {"slot": "cell", "note_zh": "装入测量室（样品位抬起、盖打开时）"}})
    a.labware.update({"material": "borosilicate_3_3", "single_use": True, "min_fill_m3": 2e-6, "max_fill_m3": 2e-5})
    return a


BUILDERS = {
    "microtrac_turbiscan_vial_20ml": turbiscan_vial,
}
