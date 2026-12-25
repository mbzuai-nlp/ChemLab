"""Panel ladder tasks, batch 03: Anton Paar MCR 503, Monowave 400, Ultrapyc 5000.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
MC = 'antonpaar_mcr503'
MW = 'antonpaar_monowave400'
UP = 'antonpaar_ultrapyc5000'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


UP_METHOD = {"cell": "medium", "reference": "auto", "direction": "powder_protect", "preparation": "pulse", "flow_m3_s": 1e-06,
             "preparation_s": 60.0, "purge_pulses": 3, "target_gauge_pa": 120000.0, "max_runs": 5, "runs_to_average": 3, "automatic": False,
             "finish_rsd": 0.0001, "stage_timeout_s": 600.0, "equilibration_s": 0.5, "mode": "measure", "leak_hold_s": 20.0, "leak_limit_pa_s": 1.0}

MW_TEST1 = [{'call': 'experiment.save', 'args': {'experiment': {
    'name': 'Test 1', 'type': 'Standard', 'heating': 'As fast as possible', 'temperature_c': 120, 'heat_time_s': 60, 'hold_s': 600, 'cool_to_c': 55,
    'stir_rpm': 600, 'vial': 'G30', 'power_limit_w': 850, 'pressure_limit_bar': 30}}}]

TASKS = [
    # ---------------------------------------------------------------- MCR 503 (operating_manual__mcr702e_space_multidrive_imsi_c92ib037en)
    {'id': 'mcr503_warnings_off', 'inst': MC, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__mcr702e_space_multidrive_imsi_c92ib037en p.23 (Menu: select the setting, Edit, change the value, Select; Save activates it)',
     'instruction': 'In the settings of the MCR 503 rheometer panel (antonpaar_mcr503), switch off "Motion Warning" and "Show Temperature" and save.',
     'goal': [['false', 'device.settings/motion_warning', {'name': 'motion warning off'}], ['false', 'device.settings/show_temperature', {'name': 'show temperature off'}],
              ['eq', 'device.settings/status_information', 'ON', {'name': 'other settings unchanged'}]],
     'l1': 'chemlab call %s settings.configure --settings \'{"motion_warning": false, "show_temperature": false}\'' % MC,
     'keys': touches('screen', (500, 452), (16, 150), (400, 258), (16, 190), (400, 258), (700, 452))},
    {'id': 'mcr503_viscosity_test', 'inst': MC, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__mcr702e_space_multidrive_imsi_c92ib037en p.23 (start a prepared test from the panel; the guided steps are confirmed on the screen)',
     'instruction': 'Run the guided test "Viscosity at constant shear rate" on the MCR 503 rheometer (antonpaar_mcr503) from its panel: the PP25 '
                    'system is mounted and the sample is already on the lower plate, so skip the zero-gap step, and follow the prompts to the end.',
     'goal': [['eq', 'acquisition.phase', 'succeeded', {'name': 'test finished'}], ['ge', 'acquisition.points', 100, {'name': 'data points recorded'}]],
     'l1': 'chemlab call {0} test.start --template viscosity\nchemlab call {0} test.confirm\nchemlab call {0} test.skip\nchemlab call {0} test.confirm\n'
           'chemlab wait 5\nchemlab call {0} test.confirm\nchemlab wait 5\nchemlab call {0} test.confirm\nchemlab wait 5'.format(MC),
     'keys': touches('screen', (100, 452), (16, 70), (700, 452), (186, 352), (71, 352)) + ['wait 5', 'touch screen 186 352', 'wait 5',
                                                                                          'touch screen 186 352', 'wait 5', 'touch screen 186 352']},
    # ---------------------------------------------------------------- Monowave 400 (quick_guide__ceitec_monowave400_sop)
    {'id': 'monowave_new_experiment', 'inst': MW, 'kind': 'set a program', 'tier': 2,
     'evidence': 'quick_guide__ceitec_monowave400_sop p.1 step 6 (Task list, [A] in the last row, name, Standard, Add Experiment: temperature, '
                 'hold time, cooling, vial; OK)',
     'instruction': 'On the Monowave 400 microwave reactor (antonpaar_monowave400), create a new Standard experiment named "EtOH 80": heat as fast as '
                    'possible to 80 °C, hold 30 s, cool down to 50 °C, vial type G30.',
     'goal': [['eq', 'experiments.list/0/name', 'EtOH 80', {'name': 'experiment EtOH 80 saved'}], ['eq', 'experiments.list/0/temperature_c', 80, {'name': '80 °C'}],
              ['eq', 'experiments.list/0/hold_s', 30, {'name': 'hold 30 s'}], ['eq', 'experiments.list/0/cool_to_c', 50, {'name': 'cool to 50 °C'}],
              ['eq', 'experiments.list/0/vial', 'G30', {'name': 'vial G30'}]],
     'l1': 'chemlab call %s experiment.save --experiment \'{"name": "EtOH 80", "type": "Standard", "heating": "As fast as possible", "temperature_c": 80, '
           '"heat_time_s": 60, "hold_s": 30, "cool_to_c": 50, "stir_rpm": 600, "vial": "G30", "power_limit_w": 850, "pressure_limit_bar": 30}\'' % MW,
     'keys': touches('screen', (80, 568), (16, 508), (16, 78), (36, 465), (181, 375), (36, 465), (327, 375), (36, 465), (618, 375), (472, 465),
                     (676, 555), (31, 555), (545, 375), (691, 375), (766, 555), (720, 568), (720, 568), (16, 122), (700, 337), (300, 337),
                     (300, 562), (700, 562), (16, 166), (700, 337), (500, 487), (300, 562), (700, 562), (16, 210), (700, 337), (300, 412),
                     (300, 562), (700, 562), (16, 298), (400, 272), (720, 568))},
    {'id': 'monowave_copy_experiment', 'inst': MW, 'kind': 'set a program', 'tier': 1, 'world': MW_TEST1,
     'evidence': 'quick_guide__ceitec_monowave400_sop p.1 step 7 (Task list, highlight the experiment, Copy: the copy is named XXX_copy1)',
     'instruction': 'On the Monowave 400 microwave reactor (antonpaar_monowave400), make a copy of the stored experiment "Test 1".',
     'goal': [['eq', 'experiments.list/1/name', 'Test 1_copy1', {'name': 'copy Test 1_copy1 stored'}], ['eq', 'experiments.list/1/temperature_c', 120, {'name': 'copy keeps 120 °C'}]],
     'l1': 'chemlab call %s experiment.copy --name "Test 1"' % MW,
     'keys': touches('screen', (80, 568), (400, 78), (240, 568))},
    # ---------------------------------------------------------------- Ultrapyc 5000 (operating_manual__ultrapyc_1200e_operating_manual_i15ib010en-b)
    {'id': 'ultrapyc_run_parameters', 'inst': UP, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__ultrapyc_1200e_operating_manual_i15ib010en-b p.31-33 (Run > Run Parameters: target pressure, purge, run mode; ENTER)',
     'instruction': 'Set the run parameters of the Ultrapyc 5000 gas pycnometer (antonpaar_ultrapyc5000): target pressure 120 kPa, preparation '
                    '"pulse" with 3 purge pulses, at most 5 runs, average of 3 runs; save the method.',
     'goal': [['eq', 'method.settings/target_gauge_pa', 120000.0, {'name': 'target pressure 120 kPa'}], ['eq', 'method.settings/preparation', 'pulse', {'name': 'preparation pulse'}],
              ['eq', 'method.settings/max_runs', 5, {'name': 'max runs 5'}], ['eq', 'method.settings/purge_pulses', 3, {'name': 'purge pulses 3'}],
              ['eq', 'method.settings/runs_to_average', 3, {'name': 'average of 3'}]],
     'l1': 'chemlab call %s method.configure --args \'%s\'' % (UP, __import__('json').dumps(UP_METHOD)),
     'keys': ['press home_key'] + touches('screen', (80, 452), (16, 70), (16, 190), (700, 270), (100, 390), (300, 390), (300, 450), (700, 450),
                                          (16, 270), (400, 258), (16, 310), (700, 270), (500, 390), (700, 450), (16, 350), (700, 270),
                                          (300, 330), (700, 450), (16, 390), (700, 270), (500, 390), (700, 450), (720, 452)) + ['press home_key']},
    {'id': 'ultrapyc_shut_down', 'inst': UP, 'kind': 'stop a run', 'tier': 2,
     'evidence': 'operating_manual__ultrapyc_1200e_operating_manual_i15ib010en-b p.31 (Main Menu: Shutdown, wait at least 1 minute, turn off the power switch)',
     'instruction': 'Shut the Ultrapyc 5000 gas pycnometer (antonpaar_ultrapyc5000) down for the night as its manual says and switch it off.',
     'goal': [['false', 'power.enabled', {'name': 'switched off'}], ['eq', 'device.status/shutdown', 'done', {'name': 'shutdown procedure completed first'}]],
     'l1': 'chemlab call %s system.shutdown\nchemlab wait 61\nchemlab call %s power.set --enabled false' % (UP, UP),
     'keys': touches('screen', (400, 452), (16, 390), (537, 290)) + ['wait 61', 'switch power_switch off']},
]
