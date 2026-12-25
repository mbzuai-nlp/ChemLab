"""Consumables of the elemental and quantitative analyzers (2026-10-28): the sample carriers the bridges of
chemlab/chemlab/world/bridges_quant.py take.

* labware.milestone_dma8347_quartz_boat - Milestone quartz sample boat for the DMA-80, 1.5 mL, set of 10, part number DMA8347
  (Government Scientific Source product listing "Quartz sample boats for DMA 80 set of 10 pcs 1.5 ml", govsci.com product-detail
  Milestone/DMA8347; ARPA Toscana tender annex 2019 "allegato A scheda dettaglio tecnico materiali FKV": "Navicelle in quarzo da 1,5 mL
  ML DMA8347").  DMA-80 practice (local documents): solids or liquids are weighed / pipetted into a boat, the weight goes to the
  software, the quartz or metal boat is put into the 40-position autosampler (DMA-80 evo brochure CAT261EN p.6); liquids up to 500 uL
  (UBA guideline for direct mercury analysis of solids p.3), normally 100-200 uL; solids 400-500 mg at most (application book p.6).
  Not published, assumption: the boat's outer size 60 x 10 x 6 mm, wall 1.5 mm (a trough of about 1.8 mL to the brim).
* labware.jena_multix_quartz_boat - Analytik Jena quartz boat of the multi X 2500 manual / automatic boat drive: 40 mm x 9 mm
  (multi X 2500 operating manual p.40, "quartz boats (40 mm x 9 mm)"); solids and highly viscous liquids max. 100 mg (manual p.80;
  technical data p.12: max. 100 mg for TX of solid samples, max. 100 uL of EOX extracts and liquids); a layer of quartz wool carrier
  is put into the boat and tempered before first use (ABD manual p.17-18).  The part number is not in the local documents.
  Assumption: height 7 mm, wall 1 mm.
* labware.leco_502_822_nickel_capsule - LECO nickel capsule 502-822 (LECO application note 203-821-427 "Oxygen, Nitrogen and
  Hydrogen in Refractory Metals" (ONH836), p.1 accessories list: 502-822 Nickel Capsule, 502-344 Nickel Baskets, 782-720 graphite
  crucibles).  Powders and chips are weighed into the capsule, which is closed (folded) and dropped into the graphite crucible.
  Not published, assumption: Ø 6 mm x 12 mm, foil 0.1 mm; closure 'folded' like the Elementar tin capsule.
* labware.shimadzu_219_85000_55_xcell - Shimadzu part 219-85000-55, Chemplex 3571 31 mm Open-End X-Cell, OD 31.6 mm, 10 mL, 100 pcs,
  "for liquid and powder samples with Mylar or polypropylene film" (Shimadzu Scientific Instruments "EDX Supplies & Maintenance
  Parts" sheet, ssi.shimadzu.com brochures 15008).  The EDX-7200 brochure (C142-E047 p.16): "To measure a liquid sample, simply add
  it to a sample cell with film on the bottom"; the film raises the detection limit of light elements (p.7).  Assumption: height
  16 mm, wall 1.2 mm, a 6 um polypropylene film bottom (modelled as part of the body).

Manufacturer documents read on this machine are not copied.  No Isaac/USD conversion this round.

Register (one small Edit): "quant_ware" in build_labware.registries().
"""
from __future__ import annotations

import consumables as CS
from consumables import _box_link, _finish, _open_revolved
from containers import DENSITY
from labware_kit import FRANKA_MAX_GRASP_M, LabwareAsset, Prim, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
DENSITY.setdefault("quartz", 2200.0)          # fused silica 2.20 g/cm3 (handbook value)
DENSITY.setdefault("nickel", 8900.0)          # nickel 8.90 g/cm3 (handbook value)
DENSITY.setdefault("polypropylene", 905.0)    # PP 0.90-0.91 g/cm3 (typical data sheets)
QUARTZ = (0.93, 0.95, 0.97, 0.45)
NICKEL = (0.72, 0.72, 0.70, 1.0)
PP_WHITE = (0.95, 0.95, 0.93, 0.9)

LOCAL = {
    "milestone_dma8347": {
        "kind": "manufacturer",
        "reference": "Government Scientific Source, product listing 'Quartz sample boats for DMA 80 set of 10 pcs 1 5ml' "
                     "(https://www.govsci.com/product-detail/Milestone/DMA8347/EA/); ARPA Toscana, tender annex 2019 'allegato A scheda dettaglio "
                     "tecnico materiali FKV' (arpat.toscana.it)",
        "locator": "part number DMA8347, quartz sample boats for the DMA-80, 1.5 mL, set of 10 (" + ACCESS + ", search-indexed listing text)",
        "note": "Identity, capacity and pack of the DMA-80 quartz boat.", "licence": "facts"},
    "dma80_local_docs": {
        "kind": "manufacturer",
        "reference": "Milestone DMA-80 evo brochure CAT261EN; DMA-80 evo application book of methods; UBA guideline for direct mercury "
                     "analysis of solids (local copies in Chemistry-Sim/references/manuals/milestone_dma80, never published)",
        "locator": "brochure p.6: samples weighed in a boat, quartz or metal boat into the 40-position autosampler; application book p.6: weigh "
                   "about 400-500 mg; UBA guideline p.3: 500 uL volume should not be exceeded, p.4: normally 200 uL",
        "note": "How DMA-80 boats are used.", "licence": "facts (page references)"},
    "multix_manual_boat": {
        "kind": "manufacturer",
        "reference": "Analytik Jena multi X 2500 operating manual, technical data sheet and automatic boat drive manual (local copies in "
                     "Chemistry-Sim/references/manuals/jena_multix, never published)",
        "locator": "operating manual p.40: quartz boats (40 mm x 9 mm) moved by the MBD into the combustion tube; p.80: solids and highly "
                   "viscous liquids (max. 100 mg) are weighed into quartz glass boats; technical data p.12: max. 100 mg for TX in solid "
                   "samples, max. 100 uL of EOX extracts and liquids; ABD manual p.17-18: quartz-wool carrier in the boat, tempered first",
        "note": "Size and use of the multi X quartz boat.", "licence": "facts (page references)"},
    "leco_onh836_appnote": {
        "kind": "manufacturer",
        "reference": "LECO application note 203-821-427 'ONH836 - Oxygen, Nitrogen, and Hydrogen in Refractory Metals' (local copy in "
                     "Chemistry-Sim/references/manuals/leco_onh836, never published)",
        "locator": "p.1 accessories: 782-720 Graphite Crucibles; 502-344 Nickel Baskets; 501-598 Nibble Nickel Flux; 502-822 Nickel Capsule",
        "note": "Part number of the ONH836 nickel capsule.", "licence": "facts (page references)"},
    "shimadzu_edx_supplies": {
        "kind": "manufacturer",
        "reference": "Shimadzu Scientific Instruments, 'EDX Supplies & Maintenance Parts' "
                     "(https://www.ssi.shimadzu.com/sites/ssi.shimadzu.com/files/pim/pim_document_file/ssi/brochures/15008/EDX_Supplies_Maintenance_Parts.pdf)",
        "locator": "sample cells: 3571 31 mm Open-End X-Cell, for liquid and powder samples with Mylar or polypropylene film, 100 pcs/set, "
                   "OD 31.6 mm, volume 10 mL, P/N 219-85000-55 (" + ACCESS + ", search-indexed text)",
        "note": "Identity, size and volume of the EDX liquid / powder cell.", "licence": "facts"},
    "edx7200_brochure_cell": {
        "kind": "manufacturer",
        "reference": "Shimadzu EDX-7200 brochure C142-E047 (local copy in Chemistry-Sim/references/manuals/shimadzu_edx7200, never published)",
        "locator": "p.16 liquids: 'simply add it to a sample cell with film on the bottom'; p.7: the detection limit of light elements "
                   "(Ca and below) gets worse with the cell film; p.9 helium purge for liquids",
        "note": "How liquids and powders are measured in the EDX-7200.", "licence": "facts (page references)"},
    "quant_ware_assumption": {
        "kind": "assumption",
        "reference": "sizes the makers do not publish (2026-10-28)",
        "locator": "DMA8347 boat 60 x 10 x 6 mm, wall 1.5 mm; multi X boat height 7 mm, wall 1 mm; LECO 502-822 capsule 6 mm x 12 mm, foil "
                   "0.1 mm; X-Cell 3571 height 16 mm, wall 1.2 mm; masses = modelled volume x density (quartz 2200, nickel 8900, PP 905 kg/m3)",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _boat(slug, name_zh, name_en, family, cls, L, W, H, t, nominal_m3, nominal_ev, fits, maker, model, cat, sources, dims_src, limitations,
          notes, fit, extra=None):
    """An open quartz trough (boat) lying on its floor: floor + 4 walls of thickness t."""
    a = LabwareAsset(slug, f"labware.{slug}", name_zh, name_en, "consumables", f"labware.consumable.{family}", "passive", description_zh=notes,
                     sources=CS._src(*sources))
    prims = [Prim("box", [L, W, t], [0, 0, t / 2]),
             Prim("box", [t, W, H - t], [-(L - t) / 2, 0, t + (H - t) / 2]), Prim("box", [t, W, H - t], [(L - t) / 2, 0, t + (H - t) / 2]),
             Prim("box", [L - 2 * t, t, H - t], [0, -(W - t) / 2, t + (H - t) / 2]),
             Prim("box", [L - 2 * t, t, H - t], [0, (W - t) / 2, t + (H - t) / 2])]
    _box_link(a, "body", prims, QUARTZ, "quartz", DENSITY["quartz"], name_zh.split("（")[0], "盛放样品（固体称入或液体移入）",
              f"石英舟 {L*1000:.0f}×{W*1000:.0f}×{H*1000:.0f} mm")
    fr = top_down_frames(H * 0.6, H, W, yaw_free=False, contact_z=(t, H),
                         note_zh="俯身捏住舟的两侧壁（手指沿 Y 合拢；实验室用镊子）")
    inner = (L - 2 * t) * (W - 2 * t) * (H - t)
    ext = {"nominal_capacity_m3": nominal_m3, "nominal_capacity_evidence": nominal_ev, "brim_capacity_m3": round(inner, 10),
           "interior": {"shape": "box", "size_m": [round(L - 2 * t, 5), round(W - 2 * t, 5)], "radius_m": round((W - 2 * t) / 2, 5),
                        "floor_m": t, "height_m": H},
           "outer": {"size_m": [L, W, H], "source_id": dims_src}, "stands_upright": True, "franka_grasp_ok": bool(W <= FRANKA_MAX_GRASP_M),
           "closure": None, "material": "quartz", "instrument_fit": fit}
    ext.update(extra or {})
    _finish(a, family, cls, fits, maker, model, cat, fr, ext, limitations)
    a.prop("body", "outer_size_m", [L, W, H], "m", "外形", "assumption", ["quant_ware_assumption"])
    return a


def dma_boat() -> LabwareAsset:
    return _boat("milestone_dma8347_quartz_boat", "Milestone DMA-80 石英样品舟（DMA8347，1.5 mL，10 个/套）",
                 "Milestone DMA-80 quartz sample boat, 1.5 mL (DMA8347)", "dma_boat", "sample_boat", 0.060, 0.010, 0.006, 0.0015, 1.5e-6,
                 "documented (Milestone DMA8347: 1.5 mL)", ("dma_boat", "dma80_carousel", "balance_pan"), "Milestone",
                 "Quartz sample boats for DMA-80, 1.5 mL, set of 10", "DMA8347",
                 ("milestone_dma8347", "dma80_local_docs", "quant_ware_assumption", "robot_access"), "quant_ware_assumption",
                 ["件号、容量与包装按 DMA8347 列表；外形 60×10×6 mm、壁厚 1.5 mm 与质量为假设（Milestone 不公布尺寸）。",
                  "液体每舟最多约 500 µL（UBA 指南 p.3），固体每舟最多约 500 mg（应用手册 p.6）；舟在 850 °C 下灼烧后可重复使用。"],
                 "DMA-80 直接测汞仪的石英样品舟（Milestone DMA8347，1.5 mL）：固体称入、液体移入后放进 40 位自动进样盘。",
                 {"instrument.milestone_dma80": {"slot": "carousel position 0-39", "note_zh": "装样后放入 40 位转盘；测完后舟内只剩灰分"}},
                 {"max_temperature_K": 1173.15})


def multix_boat() -> LabwareAsset:
    return _boat("jena_multix_quartz_boat", "Analytik Jena multi X 石英舟（40 × 9 mm）", "Analytik Jena multi X 2500 quartz boat, 40 mm x 9 mm",
                 "multix_boat", "sample_boat", 0.040, 0.009, 0.007, 0.001, 1e-7, "documented (multi X: max. 100 mg / 100 uL per boat)",
                 ("multix_boat", "multix_sample_sluice", "balance_pan"), "Analytik Jena", "Quartz boat for the multi X 2500 boat drive (MBD / ABD)",
                 "not given in the local documents",
                 ("multix_manual_boat", "quant_ware_assumption", "robot_access"), "multix_manual_boat",
                 ["40×9 mm 按操作手册 p.40；高 7 mm、壁厚 1 mm 与质量为假设；件号本地资料未给。",
                  "固体与黏稠液体最多 100 mg、液体 100 µL（技术数据 p.12）；舟内先铺石英棉载体并预先灼烧（ABD 手册 p.17-18，载体未单独建模）。"],
                 "multi X 2500 卧式进样（手动/自动舟驱动）的石英舟：40 × 9 mm，固体称入或液体滴入后经样品闸送入燃烧管。",
                 {"instrument.jena_multix": {"slot": "sample sluice (horizontal mode)", "note_zh": "用镊子放入打开的样品闸；舟由舟驱动送入燃烧管"}},
                 {"max_temperature_K": 1323.15})


def leco_capsule() -> LabwareAsset:
    R, H, t = 0.003, 0.012, 0.0001
    outer = [(0.0, 0.0), (R, 0.0), (R, H)]
    inner = [(R - t, H), (R - t, t), (0.0, t)]
    a = _open_revolved("leco_502_822_nickel_capsule", "LECO 镍囊（502-822）", "LECO nickel capsule 502-822 (ONH836)",
                       "capsule", "nickel_capsule", outer, inner, "nickel", NICKEL, 2e-7, "assumption (about 0.2 mL; LECO gives no volume)",
                       ("nickel_capsule", "onh836_loading_head"), "LECO", "Nickel capsule (ONH / ON analyzers)", "502-822",
                       ("leco_onh836_appnote", "quant_ware_assumption", "robot_access"), "quant_ware_assumption",
                       ["件号按 LECO 应用说明 203-821-427 p.1；Ø6×12 mm、箔厚 0.1 mm 与质量为假设。",
                        "粉末与碎屑称入后把囊口捏紧折叠（宿主 recap = 折叠），投入石墨坩埚；镍同时作助熔剂。"],
                       "LECO ONH836 粉末样品用镍囊（502-822）：称样后折叠封口，经装样口投入石墨坩埚。",
                       fit={"instrument.leco_onh836": {"slot": "sample loading head", "note_zh": "折叠后的镍囊放入装样口，随后落入坩埚"}})
    a.labware["closure"] = {"type": "folded", "irreversible": True, "starts": "open",
                            "rule_zh": "称样后把镍囊口捏扁、折叠（宿主 recap = 折叠）；折叠后不可再打开、不再加样。",
                            "source_ids": ["chn_capsule_fold"]}
    a.sources["chn_capsule_fold"] = _GLOBAL_SOURCES["chn_capsule_fold"]
    a.labware["material"] = "nickel"
    return a


def edx_cell() -> LabwareAsset:
    R, H, t = 0.0158, 0.016, 0.0012
    outer = [(0.0, 0.0), (R, 0.0), (R, H)]
    inner = [(R - t, H), (R - t, 0.00001), (0.0, 0.00001)]
    a = _open_revolved("shimadzu_219_85000_55_xcell", "Shimadzu EDX 液体/粉末样品杯（219-85000-55，Chemplex 3571 X-Cell，Ø31.6 mm，10 mL）",
                       "Shimadzu 219-85000-55 sample cell (Chemplex 3571 31 mm Open-End X-Cell, 10 mL)",
                       "xrf_cell", "xrf_sample_cell", outer, inner, "polypropylene", PP_WHITE, 1e-5, "documented (Shimadzu: volume 10 mL)",
                       ("xrf_cell", "edx_sample_chamber"), "Chemplex Industries (supplied by Shimadzu)",
                       "3571 31 mm Open-End X-Cell with polypropylene film bottom", "219-85000-55 (Chemplex 3571)",
                       ("shimadzu_edx_supplies", "edx7200_brochure_cell", "quant_ware_assumption", "robot_access"), "shimadzu_edx_supplies",
                       ["外径 31.6 mm、容积 10 mL 按 Shimadzu 耗材表；高 16 mm、壁厚 1.2 mm 与质量为假设。",
                        "杯底为 6 µm 聚丙烯膜（并入杯体建模）：膜使轻元素（Ca 及以下）检出限变差（样本 p.7）；液体在大气或氦气下测，不能抽真空（p.9）。"],
                       "EDX-7200 测液体和粉末用的开口样品杯：底部绷聚丙烯膜，样品放在膜上，杯口朝上放入样品室（X 射线自下方照射）。",
                       fit={"instrument.shimadzu_edx7200": {"slot": "sample chamber (over the irradiation window)",
                                                            "note_zh": "开盖放入样品室，膜面朝下对准照射窗"}})
    a.labware["material"] = "polypropylene"
    return a


BUILDERS = {
    "milestone_dma8347_quartz_boat": dma_boat,
    "jena_multix_quartz_boat": multix_boat,
    "leco_502_822_nickel_capsule": leco_capsule,
    "shimadzu_219_85000_55_xcell": edx_cell,
}
