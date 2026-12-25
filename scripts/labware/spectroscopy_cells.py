"""Sample cells and holders of the molecular-spectroscopy instruments (2026-10-28).

* labware.hellma_101_10_40_fluorescence_cell - Hellma macro cell type 101-QS for fluorescence, 10 mm light path, 3500 uL, PTFE lid, FOUR
  polished windows (the right-angle emission leaves through a clear side wall; the absorption cell 100-QS has two frosted sides).  JASCO
  FP-8350, Edinburgh FLS1000 and JASCO CPL-300 cell holders (12.5 mm square standard).
* labware.wilmad_707_sq_250m_epr_tube - Wilmad-LabGlass 707-SQ-250M thin-wall clear fused quartz EPR sample tube, 4 mm OD, 3 mm ID, 250 mm
  (Bruker Magnettech ESR5000: quartz tubes of 3-6 mm OD, brochure T177515 p.7).
* labware.wilmad_513_7pp_7_nmr_tube_10mm - Wilmad 513-7PP-7 10 mm OD thin-wall precision NMR tube, 7 in (Bruker minispec mq20: sample
  tubes 7.5-50 mm, the runtime's probe takes up to 10 mm).
* labware.marienfeld_superior_slide_plain - Marienfeld SUPERIOR microscope slide, plain, cut edges, 76 x 26 x 1 mm (a few mg of powder
  on it under the JASCO NRS-5500 Raman microscope objective).

Documented: the catalogue / listing facts named in LOCAL.  Assumed (stated): lid and bottom thicknesses, the EPR / NMR tube bottoms, the
nominal fills (EPR: 28 mm column of the 3 mm bore = 0.2 mL; slide: a powder heap of at most 0.2 mL), the masses (modelled volume x density).

Register : add "spectroscopy_cells" to the module list in build_labware.registries().
"""
from __future__ import annotations

import math

import numpy as np

import consumables as C
from consumables import QUARTZ, _open_revolved, flat_item, square_cuvette
from containers import GLASS_CLEAR
from labware_kit import HAND_ABOVE_TCP_M, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = 'accessed 2026-10-28'
LOCAL = {
    "hellma_101_10_40": {"kind": "manufacturer",
                         "reference": "Hellma macro cell type 101-QS for fluorescence, 10 mm, 3500 uL, PTFE lid, art. 101-10-40 "
                                      "(https://www.analytics-shop.com/gb/hl101-10-40; Sigma-Aldrich Z600172, "
                                      "https://www.sigmaaldrich.com/US/en/product/sigma/z600172 - customer answer: 'Hellma art 101-10-40')",
                         "locator": "macro cell type 101-QS with PTFE lid for fluorescence measurements, light path 10 mm, volume 3500 uL, outside "
                                    "45 x 12.5 x 12.5 mm, 4 polished windows, high-performance quartz 200-2500 nm",
                         "note": "Four-window fluorescence cell (right-angle detection). " + ACCESS + ".", "licence": "facts"},
    "wilmad_707_sq_250m": {"kind": "manufacturer",
                           "reference": "Wilmad-LabGlass 707-SQ-250M thin-wall clear fused quartz EPR sample tube (Sigma-Aldrich Z566535, "
                                        "https://b2b.sigmaaldrich.com/US/en/product/aldrich/z566535; Fisher Scientific 15368578)",
                           "locator": "4 mm OD, 3 mm ID (wall 0.5 mm), 250 mm long, clear fused quartz, low paramagnetic impurities, X-band",
                           "note": "Standard X-band CW EPR tube (Caltech EPR sample guide: 'X Band tubes: SQ or PQ tubes: ID 3mm, OD ~ 4mm'). "
                                   + ACCESS + ".", "licence": "facts"},
    "esr5000_brochure_tubes": {"kind": "manufacturer",
                               "reference": "Bruker Magnettech ESR5000 brochure T177515 (references/manuals/bruker_magnettechesr5000, not included)",
                               "locator": "p.7 'Glassware for Dedicated Applications: Sample tubes made of high-quality quartz with 3-, 4-, 5-, and 6-mm OD"
                                          " ... Flat cells for liquid samples with high dielectric loss such as water'",
                               "note": "Which tubes the ESR5000 takes.", "licence": "facts (page cited)"},
    "wilmad_513_7pp_7": {"kind": "manufacturer",
                         "reference": "Wilmad 10 mm OD thin-walled precision NMR tube 513-7PP-7, 500 MHz, 7 in (Fisher Scientific 16800438, "
                                      "https://www.fishersci.com/shop/products/wilmad-10mm-o-d-thin-walled-precision-nmr-tube-14/16800438; "
                                      "Sigma-Aldrich listing of the same part)",
                         "locator": "OD 9.9935 +/- 0.0065 mm, ID 9.070 +/- 0.013 mm, wall 0.46 mm, length 178 mm (7 in)",
                         "note": "10 mm NMR tube. " + ACCESS + ".", "licence": "facts"},
    "minispec_brochure_tubes": {"kind": "manufacturer",
                                "reference": "Bruker minispec mq series brochure (references/manuals/bruker_minispecmq20, not included)",
                                "locator": "p.2: 'the minispec can be delivered with ... sample tubes with sizes from 7.5 to 50 mm diameter'",
                                "note": "Tube sizes of the minispec family; the mq20 runtime's probe proxy takes up to 10 mm OD.", "licence": "facts"},
    "marienfeld_superior_plain": {"kind": "manufacturer",
                                  "reference": "Marienfeld SUPERIOR microscope slides, plain, cut edges, 76 x 26 mm (Electron Microscopy Sciences "
                                               "71861-100, https://www.emsdiasum.com/marienfeld-superior-microscope-slides)",
                                  "locator": "76 x 26 mm, 1 mm thick (+/- 0.05 mm), soda-lime glass of the third hydrolytic class, pre-cleaned, "
                                             "DIN ISO 8037/1",
                                  "note": "Plain glass slide for a powder under a Raman microscope. " + ACCESS + ".", "licence": "facts"},
    "spec_cells_assumption": {"kind": "assumption", "reference": "geometry details not published ",
                              "locator": "fluorescence cell: bottom 1.5 mm and PTFE lid as the Hellma 100-QS asset; EPR / NMR tube: hemispherical "
                                         "bottom, wall as listed; EPR nominal fill 0.2 mL (28 mm of the 3 mm bore, about the active height of an "
                                         "X-band resonator); slide: a powder heap of at most 0.2 mL (about 15 x 15 mm, 1 mm high)",
                              "note": "Only grasp frames, interiors and empty masses depend on it.", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)
for _k in ("consumable_assumption", "pp_hdpe_density", "robot_access"):
    assert _k in _GLOBAL_SOURCES, _k


def _grip_near_top(a, outer_d):
    """Long thin tubes: the top-down grasp holds the tube 33 mm below its rim, so the hand (37 mm above the TCP) clears the top
    (the generic helper grips at 60 % of the height, which a 178-250 mm tube does not allow)."""
    top = a.labware["interior"]["height_m"]
    z_g = top - HAND_ABOVE_TCP_M + 0.004
    a.labware["frames"] = top_down_frames(z_g, top, outer_d, yaw_free=True, contact_z=(z_g - 0.009, z_g + 0.009),
                                          note_zh="俯抓管口下方约 33 mm 处（细长管）")
    return a


def fluorescence_cell():
    return square_cuvette("hellma_101_10_40_fluorescence_cell", "Hellma 101-QS 荧光比色皿（10 mm，3.5 mL，四面通光，PTFE 盖，101-10-40）",
                          "Hellma fluorescence macro cell 101-QS, 10 mm, 3500 uL, four polished windows, PTFE lid", "fused_silica", QUARTZ, 2200.0,
                          3.5e-6, ("cuvette_12p5", "cell_holder_12p5", "fluorescence_cell_12p5"), "Hellma",
                          "Macro cell type 101-QS for fluorescence, high-performance quartz, 10 mm, 3500 uL, PTFE lid", "101-10-40",
                          ("hellma_101_10_40", "spec_cells_assumption", "consumable_assumption", "pp_hdpe_density", "robot_access"),
                          "hellma_101_10_40", True,
                          ["外形 45×12.5×12.5 mm、光程 10 mm、3.5 mL、四面抛光窗按目录；底厚、盖尺寸为假设（同 100-QS 资产）。",
                           "荧光直角检测需要侧面通光：只有四面通光的荧光池适配 FP-8350 / FLS1000 / CPL-300 的荧光池架（fits fluorescence_cell_12p5）；"
                           "两面磨砂的吸收池 100-QS 不适配。"],
                          "荧光比色皿 Hellma 101-10-40：四面抛光石英窗，12.5 mm 方形标准外形，用于 JASCO FP-8350、Edinburgh FLS1000、JASCO CPL-300 的直角荧光检测。")


def epr_tube():
    R, r, L = 0.002, 0.0015, 0.250
    outer = [(0.0, 0.0)] + [(R * math.sin(a_), R * (1 - math.cos(a_))) for a_ in np.linspace(0.3, math.pi / 2, 6)] + [(R, L)]
    inner = [(r, L), (r, R)] + [(r * math.sin(a_), (R - r) + r * (1 - math.cos(a_))) for a_ in np.linspace(math.pi / 2, 0.3, 6)] + [(0.0, R - r)]
    return _grip_near_top(_open_revolved("wilmad_707_sq_250m_epr_tube", "Wilmad 707-SQ-250M 石英 EPR 样品管（外径 4 mm，内径 3 mm，250 mm）",
                          "Wilmad-LabGlass 707-SQ-250M thin-wall quartz EPR sample tube, 4 mm OD x 3 mm ID x 250 mm", "tube", "epr_tube_4mm",
                          outer, inner, "fused_silica", GLASS_CLEAR, 2.0e-7, "assumption: 28 mm column of the 3 mm bore (spec_cells_assumption)",
                          ("epr_tube_4mm", "esr5000_sample_tube"), "Wilmad-LabGlass", "Thin-wall EPR sample tube, clear fused quartz, 4 mm OD, 250 mm",
                          "707-SQ-250M", ("wilmad_707_sq_250m", "esr5000_brochure_tubes", "spec_cells_assumption", "robot_access"), "wilmad_707_sq_250m",
                          ["外径 4 mm、内径 3 mm、长 250 mm、透明熔融石英按目录；管底形状为假设。", "细长管不能自立：平放在抽屉格位；无盖（顶端开口）。",
                           "ESR5000 接受 3–6 mm 外径石英管（宣传册 p.7）；水等高介电损耗溶剂应使用扁平池（本管只用于非极性/弱极性溶剂）。"],
                          "Bruker Magnettech ESR5000 X 波段样品管：Wilmad 707-SQ-250M 薄壁石英 EPR 管（外径 4 mm，内径 3 mm，长 250 mm）。", upright=False,
                          fit={"instrument.bruker_magnettechesr5000": {"slot": "sample_holder", "tube_od_m": 2 * R}}), 2 * R)


def nmr_tube_10mm():
    R, r, L = 0.0049968, 0.004535, 0.178
    outer = [(0.0, 0.0)] + [(R * math.sin(a_), R * (1 - math.cos(a_))) for a_ in np.linspace(0.3, math.pi / 2, 6)] + [(R, L)]
    inner = [(r, L), (r, R)] + [(r * math.sin(a_), (R - r) + r * (1 - math.cos(a_))) for a_ in np.linspace(math.pi / 2, 0.3, 6)] + [(0.0, R - r)]
    return _grip_near_top(_open_revolved("wilmad_513_7pp_7_nmr_tube_10mm", "Wilmad 513-7PP-7 10 mm NMR 管（外径 9.99 mm，内径 9.07 mm，7 in）",
                          "Wilmad 513-7PP-7 10 mm OD thin-wall precision NMR tube, 7 in", "tube", "nmr_tube_10mm", outer, inner, "borosilicate_3_3",
                          GLASS_CLEAR, 1.0e-6, "assumption: 1 mL (about 16 mm of the 9.07 mm bore; the minispec samples a short zone of the tube)",
                          ("nmr_tube_10mm", "minispec_sample_tube"), "Wilmad-LabGlass", "10 mm OD thin-walled precision NMR tube, 500 MHz, 7 in",
                          "513-7PP-7", ("wilmad_513_7pp_7", "minispec_brochure_tubes", "spec_cells_assumption", "robot_access"), "wilmad_513_7pp_7",
                          ["外径 9.9935 mm、内径 9.070 mm、壁 0.46 mm、长 178 mm 按目录；管底形状为假设。",
                           "minispec 家族样品管 7.5–50 mm（宣传册 p.2）；mq20 运行层探头只接受外径 ≤10 mm。无盖。"],
                          "Bruker minispec mq20 弛豫测量用 10 mm 样品管：Wilmad 513-7PP-7（外径 10 mm，7 in）。", upright=False,
                          fit={"instrument.bruker_minispecmq20": {"slot": "probe_bore", "tube_od_m": 2 * R}}), 2 * R)


def microscope_slide():
    X, Y, Z = 0.076, 0.026, 0.001
    return flat_item("marienfeld_superior_slide_plain", "Marienfeld SUPERIOR 载玻片（素面，切边，76 × 26 × 1 mm）",
                     "Marienfeld SUPERIOR microscope slide, plain, cut edges, 76 x 26 x 1 mm", "microscope_slide", "slide_76x26", (X, Y, Z),
                     GLASS_CLEAR, "soda_lime_glass", 2500.0, ("microscope_slide_76x26", "nrs5500_stage"), "Paul Marienfeld GmbH",
                     "SUPERIOR microscope slides, plain, cut edges, 76 x 26 mm, 1 mm", "EMS 71861-100",
                     ("marienfeld_superior_plain", "spec_cells_assumption", "robot_access"), "marienfeld_superior_plain",
                     ["76×26×1 mm、钠钙玻璃按目录；放在 Raman 显微镜载物台上，粉末（几 mg）堆在中部。",
                      "世界模型：载玻片当作只盛少量固体的开口容器（最多约 0.2 mL 粉末堆，假设）。"],
                     "JASCO NRS-5500 拉曼显微镜的粉末样品载体：Marienfeld 素面载玻片 76×26×1 mm。",
                     extra={"nominal_capacity_m3": 2.0e-7, "nominal_capacity_evidence": "assumption: a powder heap of at most 0.2 mL (spec_cells_assumption)",
                            "brim_capacity_m3": 2.0e-7,
                            "interior": {"shape": "box", "size_m": [0.015, 0.015], "radius_m": 0.0075, "floor_m": Z, "height_m": Z + 0.001,
                                         "note_zh": "粉末堆：约 15×15 mm、高 1 mm（假设）；开口"}})


BUILDERS = {
    "hellma_101_10_40_fluorescence_cell": fluorescence_cell,
    "wilmad_707_sq_250m_epr_tube": epr_tube,
    "wilmad_513_7pp_7_nmr_tube_10mm": nmr_tube_10mm,
    "marienfeld_superior_slide_plain": microscope_slide,
}
