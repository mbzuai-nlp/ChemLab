"""Panel ladder tasks, batch 24: Parr 4591 micro reactor (4848 controller), PEAK Precision Hydrogen Trace 500, Quorum Q150T ES Plus.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
PA = 'parr_4591'
PK = 'peak_precisionhydrogen'
QU = 'quorum_q150tes'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- Parr 4591 / 4848 (operating_manual__parr_399m_4590_micro_bench_top_reactors)
    {'id': 'parr_heat_150', 'inst': PA, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__parr_399m_4590_micro_bench_top_reactors (survey "initial leak and controller test": run the temperature up to 150 °C '
                 'with the controller; heater switch to full)',
     'instruction': 'On the Parr 4591 reactor controller (parr_4591), set the temperature set point to 150 °C and switch the heater on at full power.',
     'goal': [['near', 'thermal.target_k', 423.15, 0.5, {'name': 'set point 150 °C'}], ['true', 'heater.enabled', {'name': 'heater on'}]],
     'l1': 'chemlab call {0} thermal.set_temperature --temperature_K 423.15\nchemlab call {0} heater.set_level --level full\n'
           'chemlab call {0} heater.set_enabled --enabled true'.format(PA),
     'keys': ['press key_up --hold 12.9', 'switch heater_switch full']},
    {'id': 'parr_stirrer_check', 'inst': PA, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__parr_399m_4590_micro_bench_top_reactors (survey "check the stirrer drive": speed knob fully counterclockwise, motor '
                 'switch on, slightly increase the speed; heater off)',
     'instruction': 'Check the stirrer drive of the Parr 4591 reactor (parr_4591) as its manual describes for the first run: turn the speed knob fully '
                    'counterclockwise, switch the motor on and raise the speed slightly to about 170 rpm. Keep the heater off.',
     'goal': [['near', 'stirrer.speed_rad_s', 17.80, 2.0, {'name': 'stirring at about 170 rpm'}], ['false', 'heater.enabled', {'name': 'heater off'}]],
     'l1': 'chemlab call %s stirrer.set_speed --speed_rad_s 17.802358\nchemlab wait 30' % PA,
     'keys': ['turn speed_knob -60', 'switch motor_switch on', 'turn speed_knob 5', 'wait 30']},
    # ---------------------------------------------------------------- Precision Hydrogen (quick_guide__precision_hydrogen_bw_installation_guide_rev5)
    # ---------------------------------------------------------------- Q150T ES Plus (operating_manual__q150tes_missouri)
    {'id': 'q150_run_chromium', 'inst': QU, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__q150tes_missouri (survey "run a default sputter profile": profile drop-down, tap the profile, Run Profile)',
     'instruction': 'Run the sputter profile "QT Time Chromium" on the Quorum Q150T ES Plus coater (quorum_q150tes); the sample is loaded and the cover latched.',
     'goal': [['eq', 'terminal.run/profile', 'QT Time Chromium', {'name': 'profile QT Time Chromium'}], ['eq', 'cycle.phase', 'running', {'name': 'run started'}]],
     'l1': 'chemlab call %s profile.select --name "QT Time Chromium"\nchemlab call %s profile.run' % (QU, QU),
     'keys': touches('touch', (246, 86), (183, 148), (120, 88))},
    {'id': 'q150_sputter_time_60', 'inst': QU, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__q150tes_missouri (survey: Edit Profile, tap the Sputter Time value, Edit, numeric keypad, OK, OK)',
     'instruction': 'Set the sputter time of the active profile (QT Time Chromium) of the Quorum Q150T ES Plus (quorum_q150tes) to 60 s and save the profile.',
     'goal': [['near', 'terminal.profiles/0/parameters/sputter_time', 60.0, 1e-6, {'name': 'sputter time 60 s'}]],
     'l1': 'chemlab call %s profile.edit --name "QT Time Chromium" --parameters \'{"material": "Chromium", "sputter_current": 20.0, "sputter_time": 60.0, '
           '"tooling": 2.3, "clean_target": false, "flush_chamber": false}\' --system \'{}\'' % QU,
     'keys': touches('touch', (120, 148), (16, 146), (560, 270), (400, 330), (240, 450), (560, 450), (480, 456))},
]
