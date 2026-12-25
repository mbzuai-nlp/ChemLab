"""Panel ladder tasks, batch 05: BINDER FD 56, BINDER KBF 115, BINDER VD 56.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
FD = 'binder_fd056'
KB = 'binder_kbf115'
VD = 'binder_vd56'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# KBF 115: Menu > User management > Log in, Authorization Admin, password "2" (the test rig's factory admin password), Confirm
KB_LOGIN = touches('screen', (45, 454), (320, 66), (320, 66), (16, 64), (320, 236), (16, 100), (24, 444), (87, 300), (613, 444), (480, 454))
KB_LOGIN_L1 = 'chemlab call %s user.login --level admin --password 2' % KB
VD_RUNNING = [{'call': 'power.set', 'args': {'enabled': True}}, {'call': 'pressure.set_setpoint', 'args': {'pressure_Pa': 5000}}, {'advance': 600}]

TASKS = [
    # ---------------------------------------------------------------- BINDER FD 56 (operating_manual__binder_bd_bf_ed_fd_fed_e3-1_7001-0292)
    {'id': 'fd056_temp_105', 'inst': FD, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__binder_bd_bf_ed_fd_fed_e3-1_7001-0292 p.33 (arrow-up once to the set-point menu, OK, arrows to 105 in 1 °C steps, OK)',
     'instruction': 'Set the temperature set point of the BINDER FD 56 drying oven (binder_fd056) to 105 °C.',
     'goal': [['near', 'temperature.set_k', 378.15, 0.01, {'name': 'set point 105 °C'}]],
     'l1': 'chemlab call %s temperature.set --temperature_k 378.15' % FD,
     'keys': ['press btn_up', 'press btn_ok'] + ['press btn_up'] * 80 + ['press btn_ok', 'press btn_back']},
    {'id': 'fd056_safety_110', 'inst': FD, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__binder_bd_bf_ed_fd_fed_e3-1_7001-0292 p.40 (arrow-up 4x to the safety controller, OK, arrows to the value, OK)',
     'instruction': 'Set the safety controller of the BINDER FD 56 drying oven (binder_fd056) to 110 °C.',
     'goal': [['near', 'safety.limit_k', 383.15, 0.01, {'name': 'safety controller 110 °C'}]],
     'l1': 'chemlab call %s safety.set_limit --limit_k 383.15' % FD,
     'keys': ['press btn_up'] * 4 + ['press btn_ok'] + ['press btn_down'] * 190 + ['press btn_ok', 'press btn_back']},
    # ---------------------------------------------------------------- BINDER KBF 115 (operating_manual__binder_kbf_kbf-pro_e7_7001-0569)
    {'id': 'kbf115_setpoints', 'inst': KB, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__binder_kbf_kbf-pro_e7_7001-0569 p.53 (Setpoint setting: temperature, humidity, fan; Confirm takes them over)',
     'instruction': 'On the BINDER KBF 115 climate chamber (binder_kbf115), log in as Admin (password 2) and enter the fixed-value set points: '
                    'temperature 40 °C, humidity 75 %RH, fan 90 %.',
     'goal': [['near', 'setpoint.fixed/temperature_k', 313.15, 0.01, {'name': 'temperature 40 °C'}],
              ['near', 'setpoint.fixed/relative_humidity', 0.75, 1e-6, {'name': 'humidity 75 %RH'}],
              ['near', 'setpoint.fixed/fan_fraction', 0.9, 1e-6, {'name': 'fan 90 %'}]],
     'l1': KB_LOGIN_L1 + '\nchemlab call %s setpoint.set --temperature_k 313.15 --relative_humidity 0.75 --fan_fraction 0.9' % KB,
     'keys': KB_LOGIN + touches('screen', (320, 454), (16, 100), (560, 270), (80, 330), (240, 450), (560, 450), (16, 136), (560, 270), (80, 270),
                                (240, 330), (560, 450), (16, 172), (560, 270), (400, 270), (240, 450), (560, 450), (480, 454))},
    {'id': 'kbf115_safety_limit_45', 'inst': KB, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__binder_kbf_kbf-pro_e7_7001-0569 p.87-88 (Setpoint setting > Safety controller: Mode Limit, Limit (high), Confirm)',
     'instruction': 'On the BINDER KBF 115 climate chamber (binder_kbf115), log in as Admin (password 2) and set the safety controller to mode '
                    '"Limit" with a high limit of 45 °C.',
     'goal': [['eq', 'safety.settings/mode', 'limit', {'name': 'safety controller mode Limit'}],
              ['near', 'safety.settings/value_k', 318.15, 0.01, {'name': 'limit 45 °C'}]],
     'l1': KB_LOGIN_L1 + '\nchemlab call %s safety.configure --mode limit --value_k 318.15' % KB,
     'keys': KB_LOGIN + touches('screen', (320, 454), (16, 352), (320, 214), (16, 388), (560, 270), (80, 330), (240, 330), (560, 450), (480, 454))},
    # ---------------------------------------------------------------- BINDER VD 56 (operating_manual__binder_vd_e3-1_7001-0383)
    {'id': 'vd56_on_60c_50mbar', 'inst': VD, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__binder_vd_e3-1_7001-0383 p.49 (hold Standby 5 s), p.55 (Setpoints > Temperature, OK, arrows, OK; Pressure, OK, arrows, OK)',
     'instruction': 'Wake the BINDER VD 56 vacuum drying oven (binder_vd56) from standby and set its set points to 60 °C and 50 mbar.',
     'goal': [['true', 'power.enabled', {'name': 'oven on'}], ['near', 'thermal.target_k', 333.15, 0.01, {'name': 'temperature 60 °C'}],
              ['near', 'pressure.target_pa', 5000.0, 1.0, {'name': 'pressure 50 mbar'}]],
     'l1': 'chemlab call {0} power.set --enabled true\nchemlab call {0} thermal.set_temperature --temperature_K 333.15\n'
           'chemlab call {0} pressure.set_setpoint --pressure_Pa 5000'.format(VD),
     'keys': ['press key_standby --hold 5', 'press key_down', 'press key_ok', 'press key_ok', 'press key_up --hold 29.4', 'wait 0.2', 'press key_ok',
              'press key_down', 'press key_ok', 'press key_down --hold 60.0', 'press key_down --hold 45.85', 'press key_ok', 'press key_back', 'press key_back']},
     # hold durations re-measured 2026-10-27 (key repeat of the pressure set point: 1 mbar per 0.1 s after the first minute)
    {'id': 'vd56_ventilate', 'inst': VD, 'kind': 'stop a run', 'tier': 2, 'world': VD_RUNNING,
     'evidence': 'operating_manual__binder_vd_e3-1_7001-0383 p.58, p.65 (OK opens quick access, Ventilate, OK, arrows to No, OK: "Pressure control off")',
     'instruction': 'The BINDER VD 56 vacuum drying oven (binder_vd56) is evacuating under pressure control. Ventilate the chamber: switch the '
                    'pressure control off so that the vent valve opens.',
     'goal': [['false', 'pressure.control_enabled', {'name': 'pressure control off'}], ['true', 'vent.valve_open', {'name': 'vent valve open'}],
              ['false', 'vacuum.valve_open', {'name': 'vacuum valve closed'}]],
     'l1': 'chemlab call {0} pressure.set_control --enabled false\nchemlab call {0} vent.set_valve --opened true'.format(VD),
     'keys': ['press key_ok', 'press key_ok', 'press key_down', 'press key_ok']},
]
