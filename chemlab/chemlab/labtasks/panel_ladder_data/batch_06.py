"""Panel ladder tasks, batch 06: Bio-Rad CFX Opus 96, Bio-Rad Mini-PROTEAN Tetra + PowerPac Basic, Biotage Extrahera Classic.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
CF = 'biorad_cfxopus'
MP = 'biorad_miniprotean'
EX = 'biotage_extrahera_classic'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- CFX Opus 96 (operating_manual__cfx_opus_instrument_guide_10000119983)
    # ---------------------------------------------------------------- PowerPac Basic (operating_manual__powerpac_basic_power_supply_4006213)
    {'id': 'powerpac_program_180v', 'inst': MP, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__powerpac_basic_power_supply_4006213 p.10-12 (Constant key to V, scroll to the voltage; Display Mode to mA for the '
                 'current limit; Display Mode to the time in minutes)',
     'instruction': 'Program the PowerPac Basic power supply of the Mini-PROTEAN tank (biorad_miniprotean) for a constant-voltage run at 180 V with a '
                    '0.30 A current limit and a run time of 30 min. Do not start the run.',
     'goal': [['near', 'psu.voltage_set_v', 180.0, 0.01, {'name': '180 V'}], ['eq', 'psu.constant', 'voltage', {'name': 'constant voltage'}],
              ['near', 'psu.current_set_a', 0.3, 1e-6, {'name': 'limit 0.30 A'}], ['near', 'psu.time_set_s', 1800.0, 0.01, {'name': '30 min'}],
              ['eq', 'psu.state', 'stopped', {'name': 'not started'}]],
     'l1': 'chemlab call %s psu.program --constant voltage --voltage_v 180 --current_a 0.3 --time_s 1800 --power_failure_detection false' % MP,
     'keys': ['press key_down --hold 1.51'] + ['press key_down'] * 5 + ['press key_display_mode', 'press key_down --hold 3.11'] + ['press key_down'] * 5
             + ['press key_display_mode', 'press key_up --hold 1.71'] + ['press key_up'] * 5},
    {'id': 'powerpac_pfd_10min', 'inst': MP, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__powerpac_basic_power_supply_4006213 p.11 (program a timed run; with the time LED lit hold Stop about 2 s until Pfd shows)',
     'instruction': 'On the PowerPac Basic power supply of the Mini-PROTEAN tank (biorad_miniprotean), program a run time of 10 min and switch on power '
                    'failure detection. Do not start the run.',
     'goal': [['true', 'psu.power_failure_detection', {'name': 'power failure detection on'}], ['near', 'psu.time_set_s', 600.0, 0.01, {'name': 'run time 10 min'}],
              ['eq', 'psu.state', 'stopped', {'name': 'not started'}]],
     'l1': 'chemlab call %s psu.program --constant voltage --voltage_v 200 --current_a 0.4 --time_s 600 --power_failure_detection true' % MP,
     'keys': ['press key_display_mode', 'press key_display_mode'] + ['press key_up'] * 10 + ['press key_stop --hold 2']},
    # ---------------------------------------------------------------- Extrahera Classic (operating_manual__extrahera_user_manual_414158)
    {'id': 'extrahera_shut_down', 'inst': EX, 'kind': 'stop a run', 'tier': 1,
     'evidence': 'operating_manual__extrahera_user_manual_414158 p.50 (press Shut Down in the main menu and Yes; then it is safe to turn the system off)',
     'instruction': 'Shut down the Extrahera Classic sample preparation system (biotage_extrahera_classic) from its touch screen (do not switch the mains off).',
     'goal': [['eq', 'system.state', 'shut_down', {'name': 'system shut down'}]],
     'l1': 'chemlab call %s system.shutdown' % EX,
     'keys': touches('screen', (1062, 501), (861, 441))},
    {'id': 'extrahera_alarm_lamps_off', 'inst': EX, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__extrahera_user_manual_414158 p.56-57 (Maintenance: audible alarm and lamp settings)',
     'instruction': 'On the Extrahera Classic (biotage_extrahera_classic), switch off the audible alarm and the upper lamps in the Maintenance settings.',
     'goal': [['false', 'settings.values/audible_alarm', {'name': 'audible alarm off'}], ['false', 'settings.values/lights_upper', {'name': 'upper lamps off'}],
              ['true', 'settings.values/lights_lower', {'name': 'lower lamps still on'}]],
     'l1': 'chemlab call %s settings.configure --settings \'{"audible_alarm": false, "lights_upper": false}\'' % EX,
     'keys': touches('screen', (1062, 325), (612, 88), (640, 372), (612, 136), (640, 372))},
]
