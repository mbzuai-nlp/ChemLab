"""Panel ladder tasks, batch 28: TA Instruments DSC 2500, TGA 5500, DMA 850, TMA 450 (Discovery touch screens).
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
DS = 'ta_dsc2500'
TG = 'ta_tga5500'
DM = 'ta_dma850'
TM = 'ta_tma450'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


DS_LID_CLOSED = [{'call': 'lid.set', 'args': {'opened': False}}, {'advance': 5}]
TM_PROBE_DOWN = ['touch touchscreen 640 298', 'touch touchscreen 743 438', 'touch touchscreen 640 298', 'touch touchscreen 645 186', 'wait 14',
                 'touch touchscreen 743 438', 'touch touchscreen 390 134']

TASKS = [
    # ---------------------------------------------------------------- DSC 2500 (operating_manual__dsc_q_series_getting_started_guide; UCSB quick guide)
    {'id': 'dsc2500_close_lid', 'inst': DS, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__dsc_q_series_getting_started_guide (survey: touch LID CLOSED on the control menu after loading the pans)',
     'instruction': 'Close the AutoLid of the TA Instruments DSC 2500 (ta_dsc2500) from its touch screen.',
     'goal': [['false', 'lid.opened', {'name': 'lid closed'}]],
     'l1': 'chemlab call %s lid.set --opened false\nchemlab wait 3' % DS,
     'keys': ['touch touchscreen 335 438', 'wait 3']},
    {'id': 'dsc2500_open_lid', 'inst': DS, 'kind': 'switch a mode', 'tier': 1, 'world': DS_LID_CLOSED,
     'evidence': 'operating_manual__dsc_q_series_getting_started_guide (survey: touch LID OPEN on the control menu to load the pans manually)',
     'instruction': 'Open the AutoLid of the TA Instruments DSC 2500 (ta_dsc2500) from its touch screen to load pans by hand.',
     'goal': [['true', 'lid.opened', {'name': 'lid open'}]],
     'l1': 'chemlab call %s lid.set --opened true\nchemlab wait 3' % DS,
     'keys': ['touch touchscreen 335 438', 'wait 3']},
    # ---------------------------------------------------------------- TGA 5500 (WWU SOPs; Q-series guide)
    # ---------------------------------------------------------------- DMA 850 (UCSB MRL quick start 2023)
    {'id': 'dma850_float', 'inst': DM, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'quick_guide__ucsb_mrl_dma850_quick_start_2023 (motor modes on the touch screen: Preload / Float / Unlocked / Lock)',
     'instruction': 'Put the drive of the TA Instruments DMA 850 (ta_dma850) into Float mode (air bearing on).',
     'goal': [['true', 'gas.opened', {'name': 'air bearing on (float)'}]],
     'l1': 'chemlab call %s gas.set_open --opened true' % DM,
     'keys': ['touch touchscreen 294 288']},
    {'id': 'dma850_shut_down', 'inst': DM, 'kind': 'stop a run', 'tier': 2,
     'evidence': 'quick_guide__ucsb_mrl_dma850_quick_start_2023 ("shut down": press Lock first, press the power button on the side for the shutdown sequence)',
     'instruction': 'Shut the TA Instruments DMA 850 (ta_dma850) down as its quick guide says: lock the drive first, then use the power button.',
     'goal': [['false', 'power.enabled', {'name': 'switched off'}]],
     'l1': 'chemlab call %s power.set --enabled false' % DM,
     'keys': touches('touchscreen', (481, 288), (668, 288)) + ['press power_button']},
    # ---------------------------------------------------------------- TMA 450 (quick_guide__txst_tma_q400_sop_2015)
]
