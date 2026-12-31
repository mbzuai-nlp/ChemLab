"""Where things are in the default lab: stations (the places a mobile robot drives to), what stands at each, the travel times
between them, and the clean glassware the lab keeps for the day.

The floor plan is an assumption (a teaching and research lab around one robot), stated as such: no manufacturer document
places these instruments.  Travel times are distance / 0.5 m/s, a mobile manipulator's usual indoor speed, with distances of a
lab of about 10 m x 8 m.  The bench station is the one Matterix models physically (the Franka bench with the shelf, the
balance, the hotplate and the Quantos); at the others the robot's work is simulated here only.
"""

ROBOT_SPEED_M_S = 0.5

STATIONS = {
    'bench': {'about': 'the robot bench: two-tier shelf, work pad, analytical balances, hotplate stirrer, Quantos, vial rack, desiccator',
              'places': ['bench_shelf', 'vial_rack_bench', 'desiccator', 'bench_pad'],
              'instruments': ['ohaus_px224e', 'mt_xpr204e', 'ika_plate_rctdigital', 'mt_quantos_q2_xpe206dr', 'ohaus_spx2201']},
    'fume_hood': {'about': 'the fume hood (Esco Frontier Acela) and the synthesis instruments run in it; ice bath, filtration line',
                  'places': ['hood_pad', 'hood_shelf', 'ice_bath'],
                  'instruments': ['esco_efa5uduvw', 'radleys_mya4', 'antonpaar_monowave400', 'thalesnano_hcube', 'ika_rv10_digital_v',
                                  'vacuubrand_pc3001_vario_select', 'syrris_asiafllex', 'syrris_asiadiscovery', 'hepatochem_photoredoxbox',
                                  'ika_electrasyn2', 'biotage_selekt', 'julabo_corio_cd200f',
                                  # reactors, digestion, distillation, extraction and the gas lines
                                  'inert_puresolvmd', 'newera_ne1000', 'parr_4591', 'carbolite_tf1_12_60_300', 'mt_rc1mxhfcal',
                                  'netzsch_mmc315', 'multiwave_7101', 'scp_digiprepms', 'buchi_hydrolexh', 'pilodist_pilodist104',
                                  'uic_kdl1basic', 'buchi_speedextractore', 'biotage_extrahera_classic', 'gilson_cpc250', 'sft_sft110',
                                  'alicat_mc_1slpm_rev6', 'bronkhorst_cemw', 'bronkhorst_p702cv_5bar_gauge_n2', 'vici_euta_2sd6mwe',
                                  'vaisala_dmt152', 'eco_ncld822', 'inficon_ul1000fab']},
    'workup': {'about': 'drying and separation: vacuum oven, drying oven, centrifuge, freeze dryer, concentrator, ultrasonic bath, '
                        'orbital shaker',
               'places': ['workup_pad'],
               'instruments': ['binder_vd56', 'eppendorf_5910ri', 'buchi_lyovapor_l250_pro', 'genevac_mivac2', 'binder_fd056',
                               # sample preparation (world/bridges_sampleprep.py)
                               'elma_elmasonics60h', 'ika_ks4000',
                               # mixing, water, tube/rack handling, washing, autoclave, membrane processes
                               'ika_t25', 'sonics_vcx750', 'thinky_are310s', 'elga_purelab_flex3', 'azenta_intellixcap_s1_46_0001',
                               'brooks_preciseflex_400', 'ziath_dp5_mirage_2023', 'miele_plw6111', 'tuttnauer_3870elvd', 'esco_ac24s8',
                               'pccell_ed64002', 'sartorius_vivaflow200']},
    # solid sample preparation and formulation (mills, sieves, presses, spray drying, granulation, extrusion)
    'prep': {'about': 'sample preparation and formulation room: ball mill, sieve shaker, sample divider, pellet press, fusion bead '
                      'maker, spray dryer, fluid bed, encapsulator, nanoparticle formulation, extruder, electrospinning',
             'places': ['prep_pad'],
             'instruments': ['retsch_pm100', 'retsch_as200', 'retsch_pt100', 'malvern_leneo', 'specac_atlasmanual', 'buchi_minispray',
                             'glatt_miniglatt', 'buchi_encapsulatorb', 'cytiva_nanoassemblrignite', 'thermo_process11',
                             'linari_rtadvanced']},
    # particle, surface and rheology characterisation
    'characterization': {'about': 'particle and material characterisation room: particle size, light scattering, image analysis, '
                                  'surface area and pores, chemisorption, vapour sorption, dispersion stability, powder and melt '
                                  'flow, SAXS, rheometer, gas pycnometer, tensiometer',
                         'places': ['characterization_pad'],
                         'instruments': ['antonpaar_psa1190', 'antonpaar_litesizerdls', 'antonpaar_litesizerdia',
                                         'antonpaar_autosorb6100', 'antonpaar_poremaster60', 'micromeritics_autochemiii',
                                         'surface_dvsresolution', 'microtrac_turbiscanlab', 'freeman_ft4powder', 'antonpaar_saxspace',
                                         'antonpaar_mcr503', 'antonpaar_ultrapyc5000', 'biolin_sigma700', 'zwick_mflow']},
    'analysis': {'about': 'the analytical room: GC, HPLC, FT-IR, benchtop NMR, melting point, UV-Vis, Karl Fischer',
                 'places': ['analysis_pad'],
                 'instruments': ['agilent_7890b_ssl_fid', 'agilent_gc8890b', 'agilent_hplc1260', 'jasco_ftir4700', 'magritek_spinsolve80',
                                 'mt_mp70', 'hach_dr6000', 'metrohm_899', 'thermo_orbitrapexploris',
                                 # solid and thermal analysis (world/bridges_thermal.py)
                                 'ta_dsc2500', 'ta_tga5500', 'elementar_varioel', 'mt_hx204', 'nabertherm_l9',
                                 'rigaku_miniflex600_external_cooling',
                                 # liquid-sample analysis (world/bridges_liquid.py)
                                 'antonpaar_dma5002', 'antonpaar_abbematadvanced', 'jasco_p4200', 'metrohm_914',
                                 # chromatography, elemental and quantitative analysis, spectroscopy, property
                                 # meters, calorimetry, titration, polymers, gas analysis on the GC side, electrochemistry
                                 'agilent_1260infinity', 'camag_tlcscanner', 'gas_flavourspec25gc', 'sciex_pa800',
                                 'thermo_dionexintegrion', 'agilent_hs8697', 'teledyne_atomxxyz', 'elementar_isoprimeprecision',
                                 'jena_contraa800', 'jena_multix', 'leco_onh836', 'milestone_dma80', 'seal_aa500', 'shimadzu_edx7200',
                                 'shimadzu_icpe9800', 'shimadzu_icpms2030', 'shimadzu_tocl', 'bruker_magnettechesr5000',
                                 'bruker_minispecmq20', 'edinburgh_fls1000tcspc', 'jasco_cpl300', 'jasco_fp8350', 'jasco_fvs6000',
                                 'jasco_j1500', 'jasco_nrs5500', 'ultrafast_helios', 'aqualab_4te', 'hach_tl2300epa', 'knauer_k7400s',
                                 'rigaku_xtalabsynergy', 'ika_c6000', 'metrohm_omnis', 'velp_udk159', 'agilent_1290infinity',
                                 'wyatt_eclipseaf4', 'frontier_egapy', 'ta_tamiv', 'applied_sx20', 'metrohm_909uv',
                                 'peak_precisionhydrogen', 'stanford_rga100', 'markes_unityxr', 'gamry_reference620', 'ch_chi440c',
                                 'ch_chi920d', 'pine_wavevortex10']},
    'storage': {'about': 'the storage room: reagent rack, safety cabinets, fridge, freezer, standards, glassware',
                'places': ['reagent_shelf_a', 'standards_cabinet', 'flammables_cabinet', 'acids_cabinet', 'bases_cabinet', 'toxics_cabinet',
                           'oxidizers_cabinet', 'fridge_4c', 'freezer_m20c', 'consumables_cabinet', 'glassware_cabinet', 'storage_pad',
                           'watch_glass_tray'],     # the watch glasses' bench tray (GLASSWARE_PLACES)
                # stability chamber and ULT freezer stand in the storage room
                'instruments': ['binder_kbf115', 'eppendorf_cryocubef570n']},
    # Inert PureLab HE 2GB (external 2000 x 1067 x 1921 mm; datasheet p.1-2): the outer door of
    # its large antechamber and a work pad in front of it; the box itself is worked through its glove ports (world/bridges_react.py)
    'glovebox': {'about': 'the inert-atmosphere glovebox (Inert PureLab HE 2GB): the outer door of its large antechamber and a work '
                          'pad in front of it; the box itself is worked through its glove ports',
                 'places': ['glovebox_pad'], 'instruments': ['inert_purelab_he_2gb']},
}

# metres between stations (symmetric); a station not listed is 'room' at 6 m from everything
DISTANCE_M = {
    ('bench', 'fume_hood'): 4.0, ('bench', 'workup'): 5.0, ('bench', 'analysis'): 7.0, ('bench', 'storage'): 6.0,
    ('fume_hood', 'workup'): 3.0, ('fume_hood', 'analysis'): 8.0, ('fume_hood', 'storage'): 7.0,
    ('workup', 'analysis'): 6.0, ('workup', 'storage'): 8.0, ('analysis', 'storage'): 9.0,
    # the prep room beside the work-up area, the characterisation room beside the analytical room (assumption)
    ('prep', 'bench'): 6.0, ('prep', 'fume_hood'): 5.0, ('prep', 'workup'): 3.0, ('prep', 'analysis'): 7.0, ('prep', 'storage'): 7.0,
    ('characterization', 'bench'): 8.0, ('characterization', 'fume_hood'): 9.0, ('characterization', 'workup'): 5.0,
    ('characterization', 'analysis'): 3.0, ('characterization', 'storage'): 9.0, ('characterization', 'prep'): 4.0,
}
OTHER_DISTANCE_M = 6.0

# work surfaces where the robot can set things down at each station (positions P1..P6)
PADS = {'bench_pad': 'bench', 'hood_pad': 'fume_hood', 'workup_pad': 'workup', 'analysis_pad': 'analysis', 'storage_pad': 'storage',
        'prep_pad': 'prep', 'characterization_pad': 'characterization', 'glovebox_pad': 'glovebox'}
PAD_POSITIONS = ['P%d' % i for i in range(1, 7)]
# cork rings on the bench and hood pads (R1, R2): where a round-bottom flask stands (catalog family cork_ring)
CORK_RING_POSITIONS = {'bench_pad': ['R1', 'R2'], 'hood_pad': ['R1', 'R2']}
# a small shelf in the hood for consumables (the filter-paper box) and the day's ice bath (positions from its catalog type)
EXTRA_PLACES = {'hood_shelf': {'station': 'fume_hood', 'positions': ['S1', 'S2', 'S3', 'S4'],
                               'about': 'shelf in the fume hood (consumables: filter paper)'},
                # the drawer of the analytical room with the sample consumables of the liquid instruments,
                # stocked by world/bridges_liquid.py (not the glassware cabinet): D1-D6 the DMA M accessory kit's 2 mL Luer syringes
                # (Anton Paar 51974; DMA M manual C76IB003EN-U Table 5-1 p.11), D7-D10 BRAND 759005 PS cuvettes taken from the lab's
                # pack of 100 (inventory cons_cuvettes_ps), D11-D14 the case of 4 Hellma 100-QS quartz cells (cons_cuvettes_quartz), D15 the
                # JASCO P-4200's standard cell (cylindrical glass cell 10 mm x 100 mm, 1103-4206; scripts/labware/polarimeter_cells.py)
                'analysis_drawer': {'station': 'analysis', 'positions': ['D%d' % k for k in range(1, 16)],
                                    'about': 'drawer of the analytical room: 2 mL Luer sample syringes (Anton Paar 51974), 10 mm cuvettes '
                                             '(BRAND 759005 PS 340-900 nm, Hellma 100-QS quartz 200-2500 nm), the polarimeter cell '
                                             '(JASCO 10 mm x 100 mm)'},
                # the consumables tray at the thermal / elemental analysis bench, stocked by
                # world/bridges_thermal.py from the lab's packs (not the glassware cabinet): TA Tzero pans (inventory cons_dsc_pans),
                # Elementar tin capsules (cons_tin_capsules), HX204 aluminium pans 13865 (scripts/labware/moisture_pans.py)
                'thermal_tray': {'station': 'analysis', 'positions': ['T%d' % k for k in range(1, 11)],
                                 'about': 'consumables tray at the thermal analysis bench: TA Tzero DSC pans, Elementar tin capsules, '
                                          'HX204 aluminium sample pans'},
                # the solid-analysis tray next to the TGA, muffle furnace and XRD, stocked by
                # world/bridges_solid.py (not the glassware cabinet): TA 100 uL platinum TGA pans 952018.906, Haldenwanger 79 MF/6
                # porcelain crucibles, Rigaku glass XRD sample holders 0.2 mm (scripts/labware/thermal_ware.py, consumables.py)
                'solid_tray': {'station': 'analysis', 'positions': ['S%d' % k for k in range(1, 11)],
                               'about': 'solid-analysis tray: TGA platinum pans (TA 952018.906), porcelain crucibles (Haldenwanger '
                                        '79 MF/6), XRD glass sample holders (0.2 mm well)'},
                # the drawer of the property-measurement bench, stocked by world/bridges_props.py
                # (DRAWER_STOCK), not the glassware cabinet
                'props_drawer': {'station': 'analysis', 'positions': ['M%d' % k for k in range(1, 21)],
                                 'about': 'drawer of the property-measurement bench: osmometer sample tubes, water-activity sample '
                                          'cups, combustion crucibles, tensiometer vessels, pycnometer cups, Kjeldahl tubes'},
                # consumables tray at the calorimetry bench, stocked by world/bridges_heat.stock_tray
                'calorimetry_tray': {'station': 'analysis', 'positions': ['K%d' % k for k in range(1, 13)],
                                     'about': 'consumables tray at the calorimetry bench: ARC titanium sample spheres, stopped-flow '
                                              'reservoir syringes'},
                # drawer of the spectroscopy bench, stocked by world/bridges_spectroscopy.py
                'spec_drawer': {'station': 'analysis', 'positions': ['F%d' % k for k in range(1, 25)],
                                'about': 'drawer of the spectroscopy bench: fluorescence cells (Hellma 101-QS 10 mm), CD cells '
                                         '(Hellma 100-QS 10 mm quartz), EPR quartz tubes (4 mm OD), minispec 10 mm NMR tubes, '
                                         'microscope slides (Raman)'},
                # electrochemistry consumables, stocked by world/bridges_echem.py
                'echem_drawer': {'station': 'analysis', 'positions': ['E%d' % k for k in range(1, 13)],
                                 'about': 'electrochemistry drawer: CH Instruments electrodes (CHI104 glassy carbon 3 mm disk, '
                                          'CHI115 Pt wire counter, CHI150 saturated calomel reference), Pine RRDE tip with '
                                          'glassy-carbon disk, the glass cells (CHI222, 25 x 40 mm) of the CHI220 cell stand'},
                'electrasyn_tray': {'station': 'fume_hood', 'positions': ['X%d' % k for k in range(1, 9)],
                                    'about': 'IKA ElectraSyn 2.0 accessories: 10 mL glass vials (complete), graphite electrodes'},
                # digestion vessels in a tray in the hood, stocked by world/bridges_digest.stock_rack
                'digest_rack': {'station': 'fume_hood',
                                'positions': ['V%d' % k for k in range(1, 9)] + ['T%d' % k for k in range(1, 9)] + ['H%d' % k for k in range(1, 7)],
                                'about': 'digestion vessels: Multiwave 8 mL glass vials with plug-on caps (V), SCP DigiTUBE 50 mL with '
                                         'screw caps (T), BUCHI hydrolysis sample tubes (H)'},
                # RETSCH test sieve rack 32.012.0001 (10 sieves 200 mm; AS 200 control datasheet p.9) and
                # the consumables drawer of the prep room; stocked by world/bridges_powder.py
                'sieve_rack': {'station': 'prep', 'positions': ['R%d' % k for k in range(1, 11)],
                               'about': 'RETSCH test sieve rack (10 sieves 200 mm): ISO 3310-1 test sieves 200 x 50 mm and the '
                                        'collecting pan of the AS 200'},
                'prep_drawer': {'station': 'prep', 'positions': ['D%d' % k for k in range(1, 17)],
                                'about': 'consumables drawer of the prep room: grinding jars with balls (PM 100), 13 mm evacuable '
                                         'pellet die and pellet holders (Specac), fusion crucibles and moulds (LeNeo), weighing '
                                         'boats'},
                # polymer-analysis tray, stocked by world/bridges_poly.stock_tray and the task worlds
                'polymer_tray': {'station': 'analysis', 'positions': ['Y%d' % k for k in range(1, 17)],
                                 'about': 'polymer-analysis tray: GPC standard and sample vials (Agilent 2 mL), pyrolyzer sample '
                                          'cups (Frontier Eco-Cup 50 uL)'},
                # consumables drawer of the characterisation room, stocked by world/bridges_size.py
                'characterization_drawer': {'station': 'characterization', 'positions': ['C%d' % k for k in range(1, 21)],
                                            'about': 'consumables drawer of the characterisation room: Autosorb sample cells, '
                                                     'Turbiscan 20 mL vials, 10 mm cuvettes for the Litesizer, PoreMaster '
                                                     'penetrometers'}}


# one decapping clamp per working station - a Robotiq 2F-140
# adaptive gripper mounted fixed on the bench as a clamp, with V-jaws (product sheet: stroke 140 mm, grip force 10-125 N).  It holds one
# standing container at a time, any up to 140 mm across (the catalog's outer diameter), so a one-arm robot can turn a cap or pull a lid
# without the container turning with it.  Its jaws are automatic: they close for an uncap or a recap and open after (assumption, as the
# PAL3-Decapper module clamps by itself); no world verb.  No rule: a container can still be uncapped anywhere, the clamp is a place.
CLAMP_MAX_OD_M = 0.140
CLAMPS = {'bench_clamp': 'bench', 'hood_clamp': 'fume_hood', 'workup_clamp': 'workup', 'analysis_clamp': 'analysis', 'prep_clamp': 'prep',
          'characterization_clamp': 'characterization', 'glovebox_clamp': 'glovebox'}
for _pid, _st in CLAMPS.items():
    EXTRA_PLACES[_pid] = {'station': _st, 'positions': ['C1'], 'clamp': True,
                          'about': 'decapping clamp at the %s (a fixed Robotiq 2F-140 with V-jaws, 0-140 mm): one standing container; its '
                                   'jaws close for an uncap / recap and open after' % _st}


def register_place(pid, station, positions, about):
    """Round 5: a consumables drawer / tray a bridge module needs, registered at its import (world/bridges_*.py are
    imported by make_bridges before LabWorld builds its places from EXTRA_PLACES).  Same id twice must mean the same place."""
    if station not in STATIONS:
        raise ValueError('register_place %r: no station %r' % (pid, station))
    entry = {'station': station, 'positions': list(positions), 'about': about}
    old = EXTRA_PLACES.get(pid)
    if old is not None and (old['station'], list(old['positions'])) != (station, list(positions)):
        raise ValueError('place %r is already defined differently' % pid)
    EXTRA_PLACES.setdefault(pid, entry)
    return EXTRA_PLACES[pid]

# robot action durations (s): measured order of magnitude from the Matterix bench runs (pick, place, uncap, pour), rounded
DURATION_S = {'pick': 15.0, 'place': 15.0, 'uncap': 12.0, 'recap': 15.0, 'pour_base': 20.0, 'pour_per_ml': 0.2, 'pipette': 20.0,
              'fit_paper': 20.0, 'scrape': 60.0,
              # a needle out of its box, its sheath off, twisted onto the
              # held syringe's Luer tip; the hub turned in the sharps container's twist-off inlet until the needle drops
              'fit_needle': 20.0, 'remove_needle': 10.0,
              # L6 storage doors (11-25 doors round; only with a lab inventory's station table, world/part_moves_world.py): grasp the
              # handle, swing the door(s) of a cabinet / fridge / freezer open or shut.  No bench measurement: assumption of the order
              # of the freezer drawer's pull (part_moves_world.SECONDS, 10 s) and below a pick (15 s)
              'open_door': 10.0, 'close_door': 10.0}

# clean glassware the lab keeps in the glassware cabinet at the start of a day: (id prefix, catalog type, count)
GLASSWARE = [
    ('beaker_100ml', 'labutopia.beaker_100ml', 4),
    ('beaker_250ml', 'labutopia.beaker_250ml', 4),
    ('erlenmeyer_100ml', 'labutopia.erlenmeyer_100ml', 4),
    ('erlenmeyer_250ml', 'labutopia.erlenmeyer_250ml', 4),
    ('vial_2ml', 'labware.agilent_vial_2ml_screw', 12),
    ('hs_vial_20ml', 'labware.agilent_hs_vial_20ml', 6),
    ('tube_50ml', 'labware.falcon_tube_50ml', 6),
    ('tube_15ml', 'labware.falcon_tube_15ml', 6),
    ('nmr_tube', 'labware.norell_nmr_tube_5mm_7in', 4),
    ('bottle_100ml', 'labware.duran_gl45_100ml_clear', 4),
    # the work-up glassware, found in the catalog by family (and capacity)
    ('rbf_50ml', {'family': 'round_bottom_flask', 'capacity_ml': 50}, 4),
    ('rbf_100ml', {'family': 'round_bottom_flask', 'capacity_ml': 100}, 2),
    ('buchner', {'family': 'buchner_funnel'}, 2),
    ('filter_flask', {'family': 'filter_flask'}, 2),
    ('watch_glass', {'family': 'watch_glass'}, 6),
    ('g30', 'labware.antonpaar_monowave_vial_g30', 4),        # Anton Paar G30 microwave vials (snap cap + septum)
    ('evap_flask_250ml', 'labware.ika_rv10_82_evaporating_flask_250ml', 2),     # IKA RV 10.82 rotavap flasks (NS 29/32)
    # Radleys RR99918/1 standard reflux tubes (B24/29): a flask refluxes in the Mya 4 Reflux Head only through one (manual p.58-61;
    # scripts/labware/reflux_ware.py); appended last so the cabinet positions of the others stay
    ('reflux_tube', {'family': 'reflux_tube'}, 4),
]
# A store for watch glasses that the robot reaches: the six watch glasses lie flat in a bench
# tray at the storage station (Buerkle LaboPlast laboratory tray 4201-1824, PP, 310 x 250 x 65 mm outside, base 240 x 180 mm, 3 L; Fisher
# 10028320), left of storage_pad; the long-finger hand cannot pick a flat dish from under a cabinet tier.  They still take their cabinet
# positions in the GLASSWARE sequence (left empty), so every other item keeps its G position.
GLASSWARE_PLACES = {'watch_glass': ('watch_glass_tray', ['W1', 'W2', 'W3', 'W4', 'W5', 'W6'])}
EXTRA_PLACES['watch_glass_tray'] = {
    'station': 'storage', 'positions': ['W1', 'W2', 'W3', 'W4', 'W5', 'W6'],
    'about': 'bench tray of watch glasses at the storage station (Buerkle LaboPlast laboratory tray 4201-1824, PP, 310 x 250 x 65 mm, base '
             '240 x 180 mm; the 60 mm watch glasses lie flat in it, in two columns of three; a store the robot can '
             'reach)'}

# EB_NMR_RACK=1, default off until the swap: the clean Norell 5 mm x 7 in NMR tubes stand from the start of the day in an SP Bel-Art
# F18854-0005 NMR sample tube rack (72 places for 5 mm tubes, polypropylene, 21 x 11 x 22 cm; the catalog's labware.belart_nmr_rack_5mm_f18854_0005) on the bench row left of the fume hood
# (the aliquots are taken in the hood), and go back there after the measurement.  Capped and free standing on its 2 mm base the tube tips over.  R1-R10 are the rack's every-other-hole robot seats.  As for the
# watch glasses, their cabinet positions stay empty, so every other item keeps its G position.
import os as _os

from .. import additions as _additions
NMR_RACK = _os.environ.get('EB_NMR_RACK', '1') == '1'
if NMR_RACK:
    NMR_RACK_POSITIONS = ['R%d' % _k for _k in range(1, 11)]
    GLASSWARE_PLACES['nmr_tube'] = ('nmr_tube_rack', NMR_RACK_POSITIONS)
    EXTRA_PLACES['nmr_tube_rack'] = {
        'station': 'fume_hood', 'positions': NMR_RACK_POSITIONS,
        'about': 'rack of clean 5 mm NMR tubes on the bench row left of the fume hood (SP Bel-Art F18854-0005, polypropylene, 21 x 11 x 22 cm, 72 places, holed upper deck, solid lower deck): the '
                 'tubes stand in it; put them back here'}

# EB_PRESS_TOOL=1, default off until the swap: the Alicat MC's soft keys (13.4 x 6.3 mm at 16.3 mm pitch) are pressed with a Menda 35618 nylon
# probe (drawing 35618, 2/03: 7 in = 178 mm, O 6.35 mm body, pencil point and screwdriver end 13 mm each).  It lies on a tray position at the hood's bench row, in labs that have the Alicat.
PRESS_TOOL = _os.environ.get('EB_PRESS_TOOL', '1') == '1'
if PRESS_TOOL:
    EXTRA_PLACES['press_tool_tray'] = {'station': 'fume_hood', 'positions': ['T1'], 'about': 'bench spot of the nylon press probe (Menda 35618) for the small soft keys of the gas-line panels'}

# stocked at the start of the day: a box of filter paper on the hood shelf, the ice bath (crushed ice and water) in the hood
SUPPLIES = [('filter_paper_box', {'family': 'filter_paper'}, {'place': 'hood_shelf', 'position': 'S1'}),
            # Cytiva Whatman NL 17 0.45 um membranes (10414114, 100/pk; scripts/labware/filter_media.py), next to the Celite jar
            ('membrane_box_nl17', 'labware.whatman_nl17_membrane_50mm', {'place': 'consumables_cabinet', 'position': 'S4-02'})]
ICE_BATH = ('ice_bath', {'family': 'ice_bath'})


# at each station where syringes are filled and
# emptied a needle tray holds two boxes of B. Braun Sterican Luer-Lock needles (100 each; labware.bbraun_sterican_0p90x70_4665791b,
# labware.bbraun_sterican_0p80x120_4665643) and a B. Braun Medibox 0.8 l sharps container (labware.bbraun_medibox_0p8l_6314344,
# EN ISO 23907, lid with a twist-off inlet).  ``robot fit-needle SYRINGE --needle BOX`` / ``robot remove-needle SYRINGE`` (robot.py).
NEEDLE_TRAYS = {'analysis_needle_tray': 'analysis', 'hood_needle_tray': 'fume_hood', 'prep_needle_tray': 'prep'}
NEEDLE_BOXES = (('needles_70mm', 'labware.bbraun_sterican_0p90x70_4665791b', 'N1'),
                ('needles_120mm', 'labware.bbraun_sterican_0p80x120_4665643', 'N2'))
SHARPS = ('sharps', 'labware.bbraun_medibox_0p8l_6314344', 'N3')
NEEDLE_DISPOSAL_M3 = 2e-6     # assumption: one needle with its hub takes about 2 mL of a sharps container's filling volume as it lies
# the syringe stand next to each needle tray is a world place - the tools
# agent's fixture, an SP Bel-Art H18303-0005 compact support stand with a Bochem 5625 'Automatic' burette clamp (0-25 mm; scratch
# embodied/notes/tools.md, Matterix chemlab_embodied/assets/tool_specs.py).  'base': a vessel standing on the stand's base under the
# clamp; 'clamp': a syringe held by its barrel in the sprung jaws.  No rule: any container may stand there, a syringe anywhere else.
SYRINGE_STANDS = {'analysis_syringe_stand': 'analysis', 'hood_syringe_stand': 'fume_hood', 'prep_syringe_stand': 'prep'}
# EB_BENCH_STAND (0 = before): the weighing bench gets the same stand (SP Bel-Art
# H18303-0005 with a Bochem 5625 burette clamp): a syringe with a needle on is not set down on a flat pad, so the hand that works the XPR204E's
# draft-shield doors parks it in the stand's clamp (kf_water: syringe back-weighing, 899 manual p.29-31).
BENCH_STAND = _os.environ.get('EB_BENCH_STAND', '1') == '1'
if BENCH_STAND:
    SYRINGE_STANDS['bench_syringe_stand'] = 'bench'
# CHEMLAB_XPR_ERGOCLIP (0 = before): a syringe with its needle on
# (177.5 mm empty, 194.3 mm with 1 mL drawn) does not fit lying in the XPR204E's weighing chamber (clear width 160 mm, reference manual 9.3
# 'Dimensions').  The balance's own accessory for it stands on the pan in the tasks that weigh a syringe: the METTLER TOLEDO ErgoClip Syringe
# (material no. 30460859, 'holds 1 - 10 mL glass or plastic syringes in the correct position on your XPR/XSR analytical balance'; labware
# catalog labware.mt_ergoclip_syringe_30460859, tared).  The syringe stands in it needle down and goes in from above, through the top door,
# which slides by hand (manual 3.4.1; `chemlab run mt_xpr204e door open --side top`).  The golds that back-weigh a syringe use that door.
XPR_ERGOCLIP = _os.environ.get('CHEMLAB_XPR_ERGOCLIP', '1') == '1'
# CHEMLAB_XPR_ERGOCLIP_BASKET (0 = before): a
# round-bottom 10 mm NMR tube (Wilmad 513-7PP-7, 9.99 x 178 mm, catalog stands_upright false) does not stand on the flat pan.  The balance's own
# accessory for tubes is on the pan in the tasks that weigh one: the METTLER TOLEDO ErgoClip basket small (material no. 11106747, 'tare container
# holder for test, centrifuge or small plastic tubes, 32 x 32 mm', XPR reference manual 10.1; labware catalog
# labware.mt_ergoclip_basket_small_11106747, tared).  The tube leans in it and goes in from above (the basket's top edge plus the tube's length
# is more than the chamber's height), through the top door, which slides by hand (`chemlab run mt_xpr204e door open --side top`).  The golds
# that weigh such a tube use that door.
XPR_ERGOCLIP_BASKET = _os.environ.get('CHEMLAB_XPR_ERGOCLIP_BASKET', '1') == '1'
STANDS_OUTSIDE_HOOD = ('hood_syringe_stand',)     # stations 11-01: no worktop room under the sash; the stand stands left of the hood
if NMR_RACK:
    STANDS_OUTSIDE_HOOD = STANDS_OUTSIDE_HOOD + ('nmr_tube_rack',)     #
if PRESS_TOOL:
    STANDS_OUTSIDE_HOOD = STANDS_OUTSIDE_HOOD + ('press_tool_tray',)     # on the bench row, left of the hood
# EB_HOOD_TRAYS_OUTSIDE, 0 = before: the trays, racks and drawers of the fume_hood
# station stand on the bench row beside the hood, OUTSIDE it - as the simulator lays the station out (Matterix chemlab_embodied
# stations_more.HOOD_PLACES: under the 457 mm sash the hood's 1.3 m worktop holds the pad block, the shelf row, the decapping clamp and the ice
# bath only; measured for the 22-position digest_rack: no room - 0.76 m of row packed, 1.55 m at finger pitch, against two
# free strips of about 0.4 x 0.10-0.145 m - and no reach, 8-15 cm short behind the back row) and as a real lab keeps them (clean, capped
# vessels are fetched from a tray beside the hood; adding acid, uncapping and the digestion itself are done inside it, on the pads and in the
# clamp).  Before, only hood_syringe_stand carried the mark: nmr_tube_rack and press_tool_tray were listed in STANDS_OUTSIDE_HOOD, but the mark
# was set in the syringe-stand loop below only, and digest_rack, electrasyn_tray, hydrolex_tray, furnace_tray, pump_drawer, td_sampling (the
# bridges' own trays), hood_needle_tray and hood_tube_rack were never listed - so World.in_hood took an open container standing on any of them
# as standing in the hood.  On: every place of the fume_hood station that is not one of the hood's own worktop places is outside the
# hood for World.in_hood (derived from the station and the place, not listed per tray), and its description says so.  The 'outside_hood' mark
# on the place record itself is unchanged (the syringe stand only): the embodied gold's sash plug-in parks a held container on the place that
# carries it.
HOOD_TRAYS_OUTSIDE = _os.environ.get('EB_HOOD_TRAYS_OUTSIDE', '1') == '1'
HOOD_INSIDE_PLACES = ('hood_pad', 'hood_shelf', 'hood_clamp', 'ice_bath')     # = Matterix chemlab_embodied stations_more.HOOD_PLACES
OUTSIDE_HOOD_NOTE = 'beside the fume hood, outside it'
# hood_tube_rack (EB_HOOD_TUBE_RACK_OUTSIDE: default 1 = it counts as outside, as it stands in the simulator; 0 = as before,
# counted inside): it was held back because the hood rule honestly objected to l4_mw_ester_target_1-3 - their gold
# left the G30 vial open in that rack with the benzoic acid / sulfuric acid charge in it (open_corrosive_or_toxic_outside_hood for g30_1 at
# hood_tube_rack:A1).  Those golds now keep the open vial in the hood's clamp (labtasks/l4_microwave.py make_ester_target),
# so the rack follows the simulator; the embodied sash plug-in parks a vial that cannot stand by itself in it.
HOOD_TUBE_RACK_OUTSIDE = _os.environ.get('EB_HOOD_TUBE_RACK_OUTSIDE', '1') == '1'
HOOD_TRAYS_PENDING = () if HOOD_TUBE_RACK_OUTSIDE else ('hood_tube_rack',)
if HOOD_TRAYS_OUTSIDE:
    EXTRA_PLACES['digest_rack'] = dict(EXTRA_PLACES['digest_rack'], about=(
        'tray of digestion vessels on the bench beside the fume hood, outside it: Multiwave 8 mL glass vials with plug-on caps (V), SCP '
        'DigiTUBE 50 mL with screw caps (T), BUCHI hydrolysis sample tubes (H)'))


def place_outside_hood(pid, entry=None):
    """A place of the fume_hood station that stands outside the hood (World.in_hood): the entry's own mark (STANDS_OUTSIDE_HOOD: the syringe
    stand, where a held container is parked while the sash is moved), or (HOOD_TRAYS_OUTSIDE) any other place of the station that
    is not one of the hood's worktop places (HOOD_INSIDE_PLACES).  ``entry``: the place's record (layout.EXTRA_PLACES or World.places)."""
    e = entry if entry is not None else (EXTRA_PLACES.get(pid) or {})
    if e.get('outside_hood'):
        return True
    return bool(HOOD_TRAYS_OUTSIDE and e.get('station') == 'fume_hood' and pid not in HOOD_INSIDE_PLACES and pid not in HOOD_TRAYS_PENDING)


STAND_CORK_RING = 'labware.witeg_cork_ring_80mm'   # on the stand's base: witeg 9 302 001, round-bottom flasks 50-250 mL (labware)
for _pid, _st in SYRINGE_STANDS.items():
    EXTRA_PLACES[_pid] = {'station': _st, 'positions': ['base', 'clamp', 'base_2', 'clamp_2', 'base_3', 'clamp_3'], 'syringe_stand': True,
                          'about': 'syringe stands at the %s%s (Bel-Art H18303-0005 support stands with Bochem 5625 burette clamps, jaws '
                                   '0-25 mm; 11-01): base / clamp - the clamp 150 mm over the base, for bottles and flasks (a witeg 80 '
                                   'mm cork ring on base takes a 50-250 mL round-bottom flask); base_2 / clamp_2 - 258 mm, for tubes in a '
                                   'rack; base_3 / clamp_3 - 190 mm, for headspace vials; clamp positions hold a syringe by its barrel' % (
                                       _st, ' - outside the hood, left of it' if _pid in STANDS_OUTSIDE_HOOD else '')}
    if _pid in STANDS_OUTSIDE_HOOD:
        EXTRA_PLACES[_pid]['outside_hood'] = True
for _pid, _st in NEEDLE_TRAYS.items():
    EXTRA_PLACES[_pid] = {'station': _st, 'positions': ['N1', 'N2', 'N3'],
                          'about': 'needle tray at the %s: boxes of B. Braun Sterican Luer-Lock needles (N1 0.90 x 70 mm, N2 0.80 x 120 mm) '
                                   'and a B. Braun Medibox 0.8 l sharps container (N3)' % _st}

# EB_HEAD_BOX=1: the Quantos QH016 dosing heads stand in the plastic containers they are supplied in
# (METTLER TOLEDO Quantos operating instructions p.27 'supplied in a plastic container', p.94 'store heads in the delivered plastic container'; catalog
# labware.mt_quantos_head_container, 70 x 70 x 60 mm), one container per position H1-H6, in a row on the bench right of the Quantos.  A head does not stand
# on its own (catalog stands_upright false).  H4 is the container of the lab's CaCO3 check head (in the Quantos by the default set-up): the inventory's
# qh_caco3_1_container stands there instead of on the bench shelf (INVENTORY_DROP: no separate item).
HEAD_BOX = _os.environ.get('EB_HEAD_BOX', '1') == '1'
INVENTORY_DROP = ()
if HEAD_BOX:
    HEAD_BOX_POSITIONS = ['H%d' % _k for _k in range(1, 7)]
    EXTRA_PLACES['head_containers'] = {
        'station': 'bench', 'positions': HEAD_BOX_POSITIONS,
        'about': 'the Quantos dosing heads\' own plastic storage containers (one per head, as METTLER TOLEDO supplies them; 70 mm cups), six in a row on '
                 'the bench right of the Quantos: a head stands upright only in its container; H4 is the CaCO3 check head\'s container'}
    INVENTORY_DROP = ('qh_caco3_1_container',)

# EB_VIAL_TRAY=1: the twelve Agilent
# 2 mL vials of the day stand upright on an open tray area of the storage bench, right of storage_pad (positions V1-V12, 4 x 3 at 60 mm), instead of in the
# glassware cabinet's 178 mm deep G17-G28 tier, where a level hand reaches only their 0.24 g caps.  Not a vial rack: the long fingers' pads reach 7 mm over a
# 2 mL vial's base, so a rack as tall as MACHEREY-NAGEL 702502 (50 x 12 mm, 190 x 100 x 22 mm) leaves no grip.  As for the watch glasses, their cabinet
# positions stay empty, so every other item keeps its G position.
VIAL_TRAY = _os.environ.get('EB_VIAL_TRAY', '1') == '1'
if VIAL_TRAY:
    VIAL_TRAY_POSITIONS = ['V%d' % _k for _k in range(1, 13)]
    GLASSWARE_PLACES['vial_2ml'] = ('vial_2ml_tray', VIAL_TRAY_POSITIONS)
    EXTRA_PLACES['vial_2ml_tray'] = {
        'station': 'storage', 'positions': VIAL_TRAY_POSITIONS,
        'about': 'open tray area of the storage bench, right of storage_pad, where the day\'s 2 mL autosampler vials stand upright (4 x 3 positions, 60 mm apart)'}

# EB_TUBE_RACK=1: the conical 50 mL tubes and the Anton
# Paar G30 vials do not stand on a flat pad (catalog stands_upright false); each working station has an SP Bel-Art No-Wire test tube rack for
# 25-30 mm tubes (21 places 3 x 7, 245.9 x 103.9 x 63.8 mm; Fisher 22288145 / Bel-Art 18746-0004; catalog labware.belart_nowire_rack_30mm) of
# which the robot uses every other hole of each row (A1 A3 A5 A7 B1 B3 B5 B7 C1 C3 C5 C7: the long fingers close along the rows).  A tube a task
# puts on a pad position starts / goes into its station's rack instead (labtasks/tube_rack.py: pad P1-P6, R1, R2 -> the rack's positions in order).
TUBE_RACK = _os.environ.get('EB_TUBE_RACK', '1') == '1'
TUBE_RACK_POSITIONS = ['A1', 'A3', 'A5', 'A7', 'B1', 'B3', 'B5', 'B7', 'C1', 'C3', 'C5', 'C7']
TUBE_RACK_PAD_ORDER = PAD_POSITIONS + ['R1', 'R2']
TUBE_RACK_OF_PAD = {}
if TUBE_RACK:
    # no bench rack: the bench line has no free 0.25 m stretch (instruments, shelf, pads, tool stand, Quantos head containers; 11-07)
    for _pad, _rk in (('hood_pad', 'hood_tube_rack'), ('workup_pad', 'workup_tube_rack'),
                      ('analysis_pad', 'analysis_tube_rack'), ('storage_pad', 'storage_tube_rack')):
        TUBE_RACK_OF_PAD[_pad] = _rk
        EXTRA_PLACES[_rk] = {'station': PADS[_pad], 'positions': list(TUBE_RACK_POSITIONS),
                             'about': 'SP Bel-Art No-Wire test tube rack for 25-30 mm tubes at the %s (50 mL conical tubes, Anton Paar G30 vials): '
                                      'they do not stand on a flat pad' % PADS[_pad]}

# 'start place of the 30 mL microwave vial -> the storage area's tube rack';
# EB_G30_STORAGE_RACK, 0 = before: the clean Anton Paar G30 vials a microwave task lays out (labtasks/l4_microwave.add_vials) stand in the
# storage bench's tube rack (row C, the four seats no pad position maps onto: storage_pad P1-P6, R1, R2 -> A1 ... B7) instead of in the
# glassware cabinet.  Added to the cabinet without a position they took the first free one, G81: the column 58 mm from the cabinet's centre
# partition, where the hand meets the cabinet by 29.4 mm (labware-6 11-03, triage-2 11-06).  The day's own glassware list is unchanged.
G30_STORAGE_RACK = TUBE_RACK and _os.environ.get('EB_G30_STORAGE_RACK', '1') == '1'
G30_START = ('storage_tube_rack', ['C1', 'C3', 'C5', 'C7']) if G30_STORAGE_RACK else None


# EB_BENCH_TUBE_RACK (0 = before): a second SP Bel-Art No-Wire rack for 25-30 mm tubes
# (Bel-Art 18746-0004, catalog labware.belart_nowire_rack_30mm, as the four station racks) stands on the weighing bench, its short side
# to the front; the robot uses the hole at the front end of each outer row (A1, C1).  It is a place of its own: bench_pad positions are NOT
# mapped onto it (TUBE_RACK_OF_PAD unchanged), only the golds that name it use it (centrifuge_clarify).
# default ON (0 = before) - the bench's 50 mL tubes / G30 vials stand in it.
BENCH_TUBE_RACK = TUBE_RACK and _os.environ.get('EB_BENCH_TUBE_RACK', '1') == '1'
BENCH_TUBE_RACK_POSITIONS = ['A1', 'C1']
if BENCH_TUBE_RACK:
    EXTRA_PLACES['bench_tube_rack'] = {'station': 'bench', 'positions': list(BENCH_TUBE_RACK_POSITIONS),
                                       'about': 'SP Bel-Art No-Wire test tube rack for 25-30 mm tubes on the weighing bench (50 mL conical '
                                                'tubes, Anton Paar G30 vials: they do not stand on a flat pad); A1 and C1 are the two holes '
                                                'at its front end'}

# part A batch 1, EB_TUBE_RACK20, 0 = before: the 15 mL conical tubes (Corning Falcon 352096) and the
# Metrohm 12 mL quartz digestion vessels (6.2414.000) do not stand on a flat pad either (catalog stands_upright false).  The analysis bench has a
# Thermo Scientific Nalgene Unwire test tube rack for 20 mm tubes (5970-0020: 40 places 4 x 10, 250 x 102 x 83 mm, polyketone; catalog
# labware.nalgene_unwire_rack_20mm_5970_0020, its fits falcon_15ml / quartz_uv_vessel; sources in its asset contract), beside the station's other
# racks.  The robot uses every other hole of its rows A and C (A1 ... A9, C1 ... C9: the long fingers close along the rows).  A 15 mL tube / quartz
# vessel a task puts on an analysis_pad position starts in it instead (labtasks/tube_rack.py); the golds that set such a tube down name the rack.
TUBE_RACK20 = _os.environ.get('EB_TUBE_RACK20', '1') == '1'
TUBE_RACK20_POSITIONS = ['A1', 'A3', 'A5', 'A7', 'A9', 'C1', 'C3', 'C5', 'C7', 'C9']
TUBE_RACK20_OF_PAD = {}
if TUBE_RACK20:
    for _pad, _rk in (('analysis_pad', 'analysis_tube_rack_20mm'),):
        TUBE_RACK20_OF_PAD[_pad] = _rk
        EXTRA_PLACES[_rk] = {'station': PADS[_pad], 'positions': list(TUBE_RACK20_POSITIONS),
                             'about': 'Nalgene Unwire test tube rack for 20 mm tubes at the %s (15 mL conical tubes, 12 mL quartz digestion '
                                      'vessels): they do not stand on a flat pad' % PADS[_pad]}

# EB_BENCH_RACK13 (0 = before): a round-bottom 10 mm NMR
# tube (Wilmad 513-7PP-7, 9.99 x 178 mm, catalog stands_upright false) does not stand on a flat pad.  The bench has a Thermo Scientific Nalgene
# Unwire test tube rack for 13 mm tubes (5970-0013: 72 positions 6 x 12, 200 x 102 x 57 mm, three tiers, polypropylene; the catalog asset
# labware.nalgene_unwire_rack_13mm_5970_0013 that already holds the 10 mm tubes in the spec_drawer; its fits list has nmr_tube_10mm), behind the
# bench vial rack.  The positions are the six robot holes of its front row (every other hole).  A place of its own: no pad position is mapped
# onto it; only the golds that name it use it (fat_water_t2).
BENCH_RACK13 = _os.environ.get('EB_BENCH_RACK13', '1') == '1'
BENCH_RACK13_PLACE = 'bench_tube_rack_13mm'
BENCH_RACK13_POSITIONS = ['A1', 'A3', 'A5', 'A7', 'A9', 'A11']
if BENCH_RACK13:
    EXTRA_PLACES[BENCH_RACK13_PLACE] = {'station': 'bench', 'positions': list(BENCH_RACK13_POSITIONS),
                                        'about': 'Nalgene Unwire test tube rack for 13 mm tubes on the weighing bench, behind the vial rack '
                                                 '(10 mm NMR / minispec tubes, 13 mm test tubes: they do not stand on a flat pad); A1 ... A11 '
                                                 'are holes of its front row'}


for _iid, _own in _additions.instruments().items():            # instruments of your additions (chemlab/additions.py) that name a station
    if _own['station'] in STATIONS:
        STATIONS[_own['station']]['instruments'].append(_iid)


def station_of_place(place):
    if place in PADS:
        return PADS[place]
    if place in EXTRA_PLACES:
        return EXTRA_PLACES[place]['station']
    for sid, s in STATIONS.items():
        if place in s['places']:
            return sid
    return 'storage'


def station_of_instrument(iid):
    for sid, s in STATIONS.items():
        if iid in s['instruments']:
            return sid
    return 'room:%s' % iid


def travel_s(a, b):
    if a == b:
        return 0.0
    d = DISTANCE_M.get((a, b)) or DISTANCE_M.get((b, a)) or OTHER_DISTANCE_M
    return d / ROBOT_SPEED_M_S
