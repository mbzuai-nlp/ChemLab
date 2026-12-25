"""Panel ladder HARD tasks, file 07: Radleys Mya 4, Anton Paar Monowave 400, Anton Paar Multiwave 7101, OHAUS Pioneer PX224E (train-split
instruments).  Long multi-step front-panel procedures from the manuals (menu survey key procedures,
references/manuals/<id>/, PDF pages); format: panel_ladder.py (set 'hard')."""
MY = 'radleys_mya4'
MO = 'antonpaar_monowave400'
MW = 'multiwave_7101'
PX = 'ohaus_px224e'

PX_MAINS = [{'agent_call': 'power.connect_adapter', 'args': {'connected': True}}]


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- Mya 4 (operating_manual__mya4_instructions_issue16)
    {'id': 'h_mya4_zone2_profile_run', 'inst': MY, 'kind': 'create a program', 'tier': 2,
     'evidence': 'manual p.93-98 (zone page: Profile mode; the step table - duration, rpm, from, to, control, end -; + duplicates a step; '
                 'Save; Start runs the profile, the set point follows the ramp), p.109',
     'instruction': 'In zone 2 of the Radleys Mya 4 reaction station (radleys_mya4), create a temperature profile and run it to the end: '
                    'step 1 ramps the block (Tb control) from 20 °C to 60 °C over 10 min with stirring at 250 rpm and ends on time; step 2 '
                    'holds 60 °C for 5 min at 250 rpm and ends on time.  Save the experiment before starting it.',
     'goal': [['eq', 'zone_2.pad.experiment/result', 'completed', {'name': 'profile run completed'}],
              ['eq', 'zone_2.pad.experiment/mode', 'profile', {'name': 'profile mode'}],
              ['eq', 'zone_2.pad.experiment/steps/0/duration_min', 10, {'name': 'step 1 10 min'}],
              ['eq', 'zone_2.pad.experiment/steps/0/speed_rpm', 250, {'name': 'step 1 250 rpm'}],
              ['eq', 'zone_2.pad.experiment/steps/0/from_C', 20, {'name': 'step 1 from 20 °C'}],
              ['eq', 'zone_2.pad.experiment/steps/0/to_C', 60, {'name': 'step 1 to 60 °C'}],
              ['eq', 'zone_2.pad.experiment/steps/0/end', 'time', {'name': 'step 1 ends on time'}],
              ['eq', 'zone_2.pad.experiment/steps/1/duration_min', 5, {'name': 'step 2 5 min'}],
              ['eq', 'zone_2.pad.experiment/steps/1/from_C', 60, {'name': 'step 2 from 60 °C'}],
              ['eq', 'zone_2.pad.experiment/steps/1/to_C', 60, {'name': 'step 2 holds 60 °C'}],
              ['eq', 'zone_2.pad.experiment/steps/1/speed_rpm', 250, {'name': 'step 2 250 rpm'}],
              ['eq', 'zone_2.pad.experiment/steps/1/end', 'time', {'name': 'step 2 ends on time'}],
              ['len_ge', 'pad.library', 1, {'name': 'experiment saved'}]],
     'l1': 'chemlab call {i} pad.set_mode --zone_index 1 --mode profile\n'
           'chemlab call {i} pad.set_step --zone_index 1 --index 0 --duration_min 10 --speed_rpm 250 --from_C 20 --to_C 60 --control tb --end time\n'
           'chemlab call {i} pad.add_step --zone_index 1 --index 0\n'
           'chemlab call {i} pad.set_step --zone_index 1 --index 1 --duration_min 5 --speed_rpm 250 --from_C 60 --to_C 60 --control tb --end time\n'
           'chemlab call {i} pad.save_experiment --zone_index 1\nchemlab call {i} pad.profile_start --zone_index 1\nchemlab wait 910'.format(i=MY),
     'keys': touches('pad', (34, 150), (212, 22), (34, 150), (312, 305), (100, 390), (300, 450), (700, 450), (372, 305), (300, 390), (300, 330),
                     (300, 450), (700, 450), (492, 305), (500, 330), (300, 450), (700, 450), (638, 305), (746, 305), (290, 150), (432, 305),
                     (500, 330), (300, 450), (700, 450), (312, 305), (300, 330), (700, 450), (733, 44), (112, 451)) + ['wait 910']},
    # ---------------------------------------------------------------- Monowave 400 (quick_guide__ceitec_monowave400_sop, manual)
    {'id': 'h_monowave_ramp_experiment', 'inst': MO, 'kind': 'create a program', 'tier': 2,
     'evidence': 'quick guide (CEITEC SOP) p.1 steps 5-7 (Experiments > new Standard experiment: name, vial, stirring; <Insert steps> on the '
                 'main screen: Heat to temperature in time / Hold time / Cool down; Save)',
     'instruction': 'On the Anton Paar Monowave 400 (antonpaar_monowave400), create a new Standard experiment "Ramp" for a G30 vial with '
                    'stirring at 600 rpm: heat to 90 °C within 2 min (a timed ramp, not as fast as possible), hold for 5 min, then cool down '
                    'to 50 °C.  Save it (do not run it).',
     'goal': [['eq', 'experiments.list/0/name', 'Ramp', {'name': 'experiment "Ramp" saved'}],
              ['eq', 'experiments.list/0/heating', 'In time', {'name': 'heating in time'}],
              ['near', 'experiments.list/0/temperature_c', 90, 0.01, {'name': 'to 90 °C'}],
              ['near', 'experiments.list/0/heat_time_s', 120, 0.01, {'name': 'within 2 min'}],
              ['near', 'experiments.list/0/hold_s', 300, 0.01, {'name': 'hold 5 min'}],
              ['near', 'experiments.list/0/cool_to_c', 50, 0.01, {'name': 'cool to 50 °C'}],
              ['near', 'experiments.list/0/stir_rpm', 600, 0.01, {'name': '600 rpm'}],
              ['eq', 'experiments.list/0/vial', 'G30', {'name': 'G30 vial'}]],
     'l1': 'chemlab call %s experiment.save --experiment \'{"name": "Ramp", "type": "Standard", "heating": "In time", "temperature_c": 90, '
           '"heat_time_s": 120, "hold_s": 300, "cool_to_c": 50, "stir_rpm": 600, "vial": "G30", "power_limit_w": 850, "pressure_limit_bar": 30}\'' % MO,
     'keys': touches('screen', (16, 166), (80, 568), (16, 508), (16, 78), (36, 465), (254, 375), (36, 465), (109, 465), (462, 555), (691, 375),
                     (769, 555), (720, 568), (720, 568), (16, 122), (700, 337), (300, 337), (300, 562), (700, 562), (16, 166), (700, 337),
                     (500, 487), (300, 562), (700, 562), (16, 210), (700, 337), (300, 412), (300, 562), (700, 562), (720, 568), (16, 78),
                     (80, 568), (240, 568), (16, 122), (16, 122), (700, 337), (500, 337), (300, 562), (700, 562), (16, 166), (700, 337),
                     (100, 487), (300, 487), (300, 562), (700, 562), (720, 568), (240, 568), (16, 166), (16, 122), (700, 337), (500, 487),
                     (300, 562), (300, 562), (700, 562), (720, 568))},
    # ---------------------------------------------------------------- Multiwave 7101 (operating_manual__multiwave5000_reference_guide_e38ib001en-g)
    {'id': 'h_multiwave_method_ash_test', 'inst': MW, 'kind': 'create a program', 'tier': 2,
     'evidence': 'reference guide p.50-51 (Menu > Methods > Create Method: name, application group; Create; Temperature program, limits; '
                 'Next; Add Step / Delete Step; temperature, step type, time and fan per step; Save)',
     'instruction': 'On the Anton Paar Multiwave 7101 (multiwave_7101), create a temperature-controlled acid-digestion method "ash test" '
                    '(limits 1500 W and 200 °C) with two steps: ramp to 150 °C in 2 min, then hold 150 °C for 3 min (fan level 1 in both '
                    'steps).  Save it so that it becomes the selected method.',
     'goal': [['eq', 'methods.selected', 'ash test', {'name': 'method "ash test" selected'}],
              ['eq', 'methods.library/5/name', 'ash test', {'name': 'method stored'}],
              ['eq', 'methods.library/5/program', 'temperature', {'name': 'temperature program'}],
              ['near', 'methods.library/5/max_power_W', 1500.0, 0.01, {'name': 'limit 1500 W'}],
              ['near', 'methods.library/5/max_temperature_C', 200.0, 0.01, {'name': 'limit 200 °C'}],
              ['near', 'methods.library/5/steps/0/temperature_C', 150.0, 0.01, {'name': 'step 1 150 °C'}],
              ['near', 'methods.library/5/steps/0/time_s', 120.0, 0.01, {'name': 'step 1 2 min'}],
              ['eq', 'methods.library/5/steps/0/step_type', 'temperature', {'name': 'step 1 ramp'}],
              ['near', 'methods.library/5/steps/1/temperature_C', 150.0, 0.01, {'name': 'step 2 150 °C'}],
              ['near', 'methods.library/5/steps/1/time_s', 180.0, 0.01, {'name': 'step 2 3 min'}],
              ['len_ge', 'methods.library/5/steps', 2, {'name': 'two steps'}]],
     'l1': 'chemlab call {i} methods.create --name "ash test" --program temperature --max_power_W 1500 --max_temperature_C 200\n'
           'chemlab call {i} methods.set_step --name "ash test" --index 0 --temperature_C 150 --time_s 120 --step_type temperature --fan 1\n'
           'chemlab call {i} methods.add_step --name "ash test"\n'
           'chemlab call {i} methods.set_step --name "ash test" --index 1 --temperature_C 150 --time_s 180 --step_type temperature --fan 1\n'
           'chemlab call {i} methods.select --name "ash test"'.format(i=MW),
     'keys': touches('screen', (103, 219), (200, 452), (400, 168), (109, 372), (181, 372), (472, 372), (676, 444), (327, 300), (181, 300),
                     (181, 372), (327, 300), (769, 444), (400, 256), (300, 390), (300, 450), (300, 450), (700, 450), (537, 356), (560, 452),
                     (400, 168), (100, 390), (300, 330), (300, 450), (700, 450), (400, 212), (300, 390), (700, 450), (400, 256), (400, 258),
                     (537, 356), (240, 452), (16, 148), (560, 452), (400, 212), (500, 390), (700, 450), (537, 356), (560, 452), (400, 168),
                     (300, 390), (300, 330), (300, 450), (700, 450), (537, 356), (400, 279), (263, 356))},
    # ---------------------------------------------------------------- Pioneer PX224E (operating_manual__pioneer_px_series_instruction_manual)
    {'id': 'h_px224e_azt_autotare_password', 'inst': PX, 'kind': 'change settings', 'tier': 2, 'world': PX_MAINS,
     'evidence': 'manual p.24-26 (menu: hold Menu/Tare; Yes = On/Zero, No = Print, Back = Function, Exit = Menu/Tare; Setup > AZT Off / 0.5 d / '
                 '1 d / 3 d; Auto Tare On / Off), p.30 (Setup > Password: key the digits with On/Zero = 1, Function = 2, Print = 3, Exit, '
                 '"Do you confirm?" Yes; the protected menus are then locked)',
     'instruction': 'On the OHAUS Pioneer PX224E balance (ohaus_px224e), switch automatic zero tracking (AZT) off and Auto Tare on, and then '
                    'protect the menus with the password 231.',
     'goal': [['eq', 'settings/password', '231', {'name': 'password 231'}],
              ['eq', 'settings/azt', 'off', {'name': 'AZT off'}],
              ['true', 'settings/auto_tare', {'name': 'auto tare on'}],
              ['true', 'menu.locks/setup', {'name': 'menus locked'}]],
     'l1': 'chemlab call %s settings.configure --azt off --auto_tare true\nchemlab call %s settings.configure --password 231' % (PX, PX),
     'keys': ['press key_tare --hold 2.5', 'press key_print', 'press key_zero', 'press key_print', 'press key_print', 'press key_print',
              'press key_zero', 'press key_print', 'press key_print', 'press key_print', 'press key_zero', 'press key_print', 'press key_zero',
              'press key_print', 'press key_zero', 'press key_tare', 'press key_tare --hold 2.5', 'press key_print', 'press key_zero',
              'press key_zero', 'press key_function', 'press key_print', 'press key_zero', 'press key_tare', 'press key_zero', 'press key_tare']},
]
