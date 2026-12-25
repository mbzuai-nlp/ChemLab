"""Panel ladder tasks, batch 04: AQUALAB 4TE, Azenta a4S roll heat sealer, Azenta IntelliXcap S1.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
AQ = 'aqualab_4te'
A4 = 'azenta_automated_roll_heat_sealer_a4s'
IX = 'azenta_intellixcap_s1_46_0001'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# the default lab loads the seal roll after power-on, so the a4S shows its seal-loading prompt: the task world power-cycles it
# (switch off / on, a 30 s settle) so that the main screen comes up with the roll detected
A4_MAIN = [{'call': 'panel.switch', 'args': {'input_id': 'power_switch', 'position': 'off'}},
           {'call': 'panel.switch', 'args': {'input_id': 'power_switch', 'position': 'on'}}, {'advance': 30}]

TASKS = [
    # ---------------------------------------------------------------- AQUALAB 4TE (operating_manual__aqualab4_manual_v3_18280-6)
    {'id': 'aqualab_chamber_20c', 'inst': AQ, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__aqualab4_manual_v3_18280-6 p.30-31 (MENU to the Configuration tab, Temperature, ENTER, UP/DOWN in 0.1 °C steps, SAVE)',
     'instruction': 'Set the chamber temperature of the AQUALAB 4TE water activity meter (aqualab_4te) to 20.0 °C.',
     'goal': [['near', 'thermal.target_k', 293.15, 0.01, {'name': 'chamber temperature 20.0 °C'}]],
     'l1': 'chemlab call %s thermal.set_temperature --temperature_k 293.15' % AQ,
     'keys': ['press btn3', 'press down', 'press btn2'] + ['press down'] * 50 + ['press btn2', 'press btn2', 'press up', 'press btn3']},
    {'id': 'aqualab_read_aw', 'inst': AQ, 'kind': 'read a value', 'tier': 2,
     'evidence': 'operating_manual__aqualab4_manual_v3_18280-6 p.11-12 (close the lid, turn the lever to READ: the reading starts; the final result shows with a beep)',
     'instruction': 'The sample cup is already in the chamber of the AQUALAB 4TE (aqualab_4te). Measure its water activity and report the final aw value.',
     'goal': [['len_ge', 'data.records', 1, {'name': 'a reading is stored'}]],
     'report': {'key': 'aw', 'truth': 'water_activity.indicated', 'tol': 0.00015},
     'l1': 'chemlab call {0} acquisition.start\nchemlab wait 190\n'
           'chemlab read {0} water_activity.indicated --json | jq \'{{aw: .observations["water_activity.indicated"].value}}\' > report.json'.format(AQ),
     'keys': ['switch lever READ', 'wait 190'],
     'read2': 'chemlab screen %s --text --json | jq \'{aw: ([.displays.lcd.lines[].text | select(test(" aw")) | capture("(?<v>[0-9.]+)").v][0] | tonumber)}\' > report.json' % AQ,
     'oracle': {'aw': 0.8821}},
    # ---------------------------------------------------------------- Azenta a4S (operating_manual__a4s_user_manual_347598)
    {'id': 'a4s_temp_165', 'inst': A4, 'kind': 'set a value', 'tier': 1, 'world': A4_MAIN,
     'evidence': 'operating_manual__a4s_user_manual_347598 p.35-36 (touch the temperature icon, up/down arrows 1 °C per tap, Yes confirms)',
     'instruction': 'Set the sealing temperature of the a4S roll heat sealer (azenta_automated_roll_heat_sealer_a4s) to 165 °C.',
     'goal': [['near', 'thermal.setpoint_k', 438.15, 0.01, {'name': 'sealing temperature 165 °C'}]],
     'l1': 'chemlab call %s thermal.set_temperature --temperature_K 438.15' % A4,
     'keys': ['touch screen 83 147'] + ['touch screen 204 199'] * 10 + ['touch screen 276 199']},
    {'id': 'a4s_time_2_5', 'inst': A4, 'kind': 'set a value', 'tier': 1, 'world': A4_MAIN,
     'evidence': 'operating_manual__a4s_user_manual_347598 p.35 (touch the sealing-time icon, up/down arrows 0.1 s per tap, Yes confirms)',
     'instruction': 'Set the sealing time of the a4S roll heat sealer (azenta_automated_roll_heat_sealer_a4s) to 2.5 s.',
     'goal': [['near', 'configuration.press_time_s', 2.5, 1e-6, {'name': 'sealing time 2.5 s'}]],
     'l1': 'chemlab call %s sealing.set_time --press_time_s 2.5' % A4,
     'keys': ['touch screen 241 147'] + ['touch screen 204 199'] * 5 + ['touch screen 276 199']},
    # ---------------------------------------------------------------- IntelliXcap S1 (operating_manual__intellixcap_s1_user_manual_393573)
]
