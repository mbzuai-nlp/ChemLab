"""Panel ladder tasks, batch 22: OHAUS Pioneer PX224/E, OHAUS Scout SPX2201, Opentrons Flex.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py.
The two OHAUS balances still show their power-on screen in the default lab: the first key press clears it (the golds begin with Zero)."""
PX = 'ohaus_px224e'
SP = 'ohaus_spx2201'
FX = 'opentrons_flex_single_5_1000ul'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- Pioneer PX224/E (operating_manual__pioneer_px_series_instruction_manual)
    {'id': 'px224e_unit_ct', 'inst': PX, 'kind': 'change a unit', 'tier': 2,
     'evidence': 'operating_manual__pioneer_px_series_instruction_manual p.34 (hold Print/Unit until the Unit menu, No advances, Yes sets the unit)',
     'instruction': 'Change the weighing unit of the OHAUS Pioneer PX224/E balance (ohaus_px224e) to carat (ct).',
     'goal': [['eq', 'weighing.unit', 'ct', {'name': 'unit ct'}]],
     'l1': 'chemlab call %s weighing.set_unit --unit ct' % PX,
     'keys': ['press key_zero', 'wait 15', 'press key_print --hold 2.5', 'press key_print', 'press key_print', 'press key_print', 'press key_zero']},
    {'id': 'px224e_filter_high', 'inst': PX, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__pioneer_px_series_instruction_manual p.26, p.31 (hold Tare/Menu-Cal; Setup; Filter Level; No until the level blinks; Yes; Exit)',
     'instruction': 'Set the filter level of the OHAUS Pioneer PX224/E balance (ohaus_px224e) to High.',
     'goal': [['eq', 'settings/filter', 'high', {'name': 'filter high'}]],
     'l1': 'chemlab call %s settings.configure --filter high' % PX,
     'keys': ['press key_zero', 'wait 10', 'press key_tare --hold 2.5', 'press key_print', 'press key_zero', 'press key_print', 'press key_print',
              'press key_zero', 'press key_print', 'press key_zero', 'press key_tare']},
    # ---------------------------------------------------------------- Scout SPX2201 (operating_manual__scout_spx_instruction_manual_rev_f_2023)
    {'id': 'spx2201_filter_high', 'inst': SP, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__scout_spx_instruction_manual_rev_f_2023 p.11-12 (hold Menu; No to SEtUP, Yes; No to FILtEr, Yes; No to HI, Yes; Exit)',
     'instruction': 'Set the filter level of the OHAUS Scout SPX2201 balance (ohaus_spx2201) to HI.',
     'goal': [['eq', 'settings/filter', 'high', {'name': 'filter high'}]],
     'l1': 'chemlab call %s settings.configure --filter high' % SP,
     'keys': ['press key_zero', 'wait 5', 'press key_tare --hold 2.5', 'press key_print', 'press key_zero', 'press key_print', 'press key_zero',
              'press key_print', 'press key_zero', 'press key_tare']},
    {'id': 'spx2201_switch_off', 'inst': SP, 'kind': 'stop a run', 'tier': 1,
     'evidence': 'operating_manual__scout_spx_instruction_manual_rev_f_2023 p.7 (hold On/Zero Off until OFF is displayed)',
     'instruction': 'Switch the OHAUS Scout SPX2201 balance (ohaus_spx2201) off.',
     'goal': [['false', 'power.on', {'name': 'switched off'}]],
     'l1': 'chemlab call %s power.set --on false' % SP,
     'keys': ['press key_zero --hold 2.5']},
    # ---------------------------------------------------------------- Opentrons Flex (operating_manual__flex_touchscreen_*, docs index)
]
