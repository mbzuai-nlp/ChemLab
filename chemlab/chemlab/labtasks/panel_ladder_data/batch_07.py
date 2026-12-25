"""Panel ladder tasks, batch 07: Biotage Selekt, BioTek 405 TS, Bronkhorst EL-PRESS P-702CV, Bruker X4 POSEIDON.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
SE = 'biotage_selekt'
BT = 'biotek_405ts'
BR = 'bronkhorst_p702cv_5bar_gauge_n2'
X4 = 'bruker_x4poseidon'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


SE_SOLVENTS = [{'call': 'solvents.setup', 'args': {'inlet': 0, 'solvent': 'Heptane'}}, {'call': 'solvents.setup', 'args': {'inlet': 1, 'solvent': 'Ethyl acetate'}}]
SWITCH_CLICK = ['switch switch pressed', 'switch switch released']

TASKS = [
    # ---------------------------------------------------------------- Selekt (operating_manual__biotage_selekt_user_manual)
    # ---------------------------------------------------------------- BioTek 405 TS (operating_manual__405ts_getting_started_guide)
    {'id': '405ts_daily_rinse', 'inst': BT, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__405ts_getting_started_guide p.28 (Home > Maintenance, select W-Day_Rinse, press Start)',
     'instruction': 'Run the daily rinse maintenance program W-DAY_RINSE on the BioTek 405 TS washer (biotek_405ts) and let it finish.',
     'goal': [['eq', 'protocol.run/name', 'W-DAY_RINSE', {'name': 'daily rinse run'}], ['eq', 'protocol.run/status', 'completed', {'name': 'run completed'}]],
     'l1': 'chemlab call %s protocol.run --name W-DAY_RINSE\nchemlab wait 40' % BT,
     'keys': touches('screen', (542, 238), (14, 86), (560, 456)) + ['wait 40']},
    {'id': '405ts_autoprime', 'inst': BT, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__405ts_getting_started_guide p.73 (Home > Instrument > AutoPrime: idle interval, submerge duration, rate, volume, buffer)',
     'instruction': 'Set AutoPrime on the BioTek 405 TS washer (biotek_405ts): enabled, idle interval 30 min, submerge 10 min, rate 8, volume 40 mL, buffer B.',
     'goal': [['true', 'autoprime.settings/enabled', {'name': 'AutoPrime on'}], ['eq', 'autoprime.settings/interval_min', 30, {'name': 'interval 30 min'}],
              ['eq', 'autoprime.settings/submerge_min', 10, {'name': 'submerge 10 min'}], ['eq', 'autoprime.settings/rate', 8, {'name': 'rate 8'}],
              ['near', 'autoprime.settings/volume_m3', 4e-05, 1e-9, {'name': 'volume 40 mL'}], ['eq', 'autoprime.settings/buffer', 'B', {'name': 'buffer B'}]],
     'l1': 'chemlab call %s autoprime.configure --enabled true --interval_min 30 --submerge_min 10 --rate 8 --volume_m3 4e-05 --buffer B' % BT,
     'keys': touches('screen', (542, 322), (400, 456), (14, 64), (320, 255), (14, 104), (560, 270), (400, 390), (240, 450), (560, 450), (14, 144),
                     (560, 270), (80, 390), (240, 450), (560, 450), (14, 184), (560, 270), (240, 270), (560, 450), (14, 224), (560, 270),
                     (80, 330), (240, 450), (560, 450), (14, 264), (320, 217), (560, 20))},
    # ---------------------------------------------------------------- EL-PRESS P-702CV (operating_manual__el_press_digital_pressure_9_17_101)
    {'id': 'elpress_control_mode_12', 'inst': BR, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__el_press_digital_pressure_9_17_101 p.24 (press briefly 4 times; green fast flash: hold and release at the tens '
                 'count; red: the units; returns to normal mode)',
     'instruction': 'With its multifunctional switch, set the control mode of the Bronkhorst EL-PRESS controller (bronkhorst_p702cv_5bar_gauge_n2) '
                    'to mode 12 (set point 0 %).',
     'goal': [['eq', 'control.control_mode', 12, {'name': 'control mode 12'}]],
     'l1': 'chemlab call %s control.set_control_mode --control_mode 12 --set_default true' % BR,
     'keys': SWITCH_CLICK * 4 + ['wait 1.5', 'switch switch pressed', 'wait 1.3', 'switch switch released', 'wait 0.1', 'switch switch pressed',
                                 'wait 2.4', 'switch switch released']},
    {'id': 'elpress_restart', 'inst': BR, 'kind': 'stop a run', 'tier': 2,
     'world': [{'call': 'control.set_control_mode', 'args': {'control_mode': 18, 'set_default': False}}, {'advance': 2}],
     'evidence': 'operating_manual__el_press_digital_pressure_9_17_101 p.23 (press and hold the switch in normal operation, release in the 4-8 s pattern: restart)',
     'instruction': 'Restart the Bronkhorst EL-PRESS controller (bronkhorst_p702cv_5bar_gauge_n2) with its multifunctional switch.',
     'goal': [['eq', 'control.control_mode', 0, {'name': 'restarted (temporary mode 18 back to the default 0)'}]],
     'l1': 'chemlab call %s device.reset\nchemlab wait 2' % BR,
     'keys': ['switch switch pressed', 'wait 5', 'switch switch released', 'wait 2']},
    # ---------------------------------------------------------------- X4 POSEIDON (brochure; the touch screens are undocumented, buttons only)
    {'id': 'x4_emergency_stop', 'inst': X4, 'kind': 'stop a run', 'tier': 1,
     'world': [{'agent_call': 'xray.enable', 'args': {'enabled': True}}, {'advance': 30}],
     'evidence': 'menu survey bruker_x4poseidon: front emergency-stop button (X-ray off, motion stops; latching); touch screens undocumented',
     'instruction': 'The X-ray tube of the Bruker X4 POSEIDON CT (bruker_x4poseidon) is on. Stop it immediately with the emergency stop.',
     'goal': [['true', 'emergency.stopped', {'name': 'emergency stop latched'}], ['false', 'xray.on', {'name': 'X-ray off'}]],
     'l1': 'chemlab call %s emergency.stop' % X4,
     'keys': ['switch button_emergency_stop pressed']},
    {'id': 'x4_switch_off', 'inst': X4, 'kind': 'stop a run', 'tier': 1,
     'evidence': 'menu survey bruker_x4poseidon: mains button on the front (press once to switch on or off)',
     'instruction': 'Switch the Bruker X4 POSEIDON CT (bruker_x4poseidon) off with its mains button.',
     'goal': [['false', 'power.enabled', {'name': 'switched off'}]],
     'l1': 'chemlab call %s power.press_button' % X4,
     'keys': ['press button_mains']},
]
