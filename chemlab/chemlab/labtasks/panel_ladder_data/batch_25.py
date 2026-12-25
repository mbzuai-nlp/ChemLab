"""Panel ladder tasks, batch 25: Radleys Mya 4, RETSCH AS 200 control, RETSCH PM 100.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
MY = 'radleys_mya4'
AS = 'retsch_as200'
PM = 'retsch_pm100'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- Mya 4 (operating_manual__mya4_instructions_issue16)
    {'id': 'mya4_manual_experiment', 'inst': MY, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__mya4_instructions_issue16 (survey "run a manual experiment in one zone": zone, File > New experiment, name, Create; '
                 'Manual; Tb; temperature setting; stirrer; start)',
     'instruction': 'On the Radleys Mya 4 (radleys_mya4), create a new experiment "Hydrolysis 1" in zone 1 and run it in manual mode: control on the '
                    'block temperature Tb at 60 °C, stirring at 300 rpm; start the temperature control.',
     'goal': [['eq', 'zone_1.pad.experiment/name', 'Hydrolysis 1', {'name': 'experiment Hydrolysis 1'}],
              ['eq', 'zone_1.pad.experiment/manual/setpoint_C', 60, {'name': 'Tb 60 °C'}],
              ['eq', 'zone_1.pad.experiment/manual/speed_rpm', 300, {'name': 'stirring 300 rpm'}],
              ['eq', 'zone_1.pad.experiment/status', 'running', {'name': 'experiment running'}]],
     'l1': 'chemlab call {0} pad.new_experiment --zone_index 0 --name "Hydrolysis 1"\nchemlab call {0} pad.set_mode --zone_index 0 --mode manual\n'
           'chemlab call {0} pad.set_manual --zone_index 0 --setpoint_C 60 --control tb --speed_rpm 300\n'
           'chemlab call {0} pad.set_temperature_control --zone_index 0 --on true'.format(MY),
     'keys': touches('pad', (34, 90), (646, 44), (400, 234), (50, 400), (488, 348), (50, 400), (440, 295), (222, 348), (280, 295), (680, 295), (755, 348),
                     (440, 295), (133, 348), (600, 295), (133, 348), (300, 453), (33, 242), (750, 453), (537, 286), (140, 22), (179, 396), (221, 356),
                     (500, 330), (300, 450), (700, 450), (221, 449), (500, 390), (300, 450), (300, 450), (700, 450), (102, 354))},
    {'id': 'mya4_safety_limits', 'inst': MY, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__mya4_instructions_issue16 (survey "set zone safety limits": zone Settings tab, Temperature Control option, '
                 'Safety Limits boxes, Apply)',
     'instruction': 'In the Settings tab of zone 1 of the Radleys Mya 4 (radleys_mya4), choose temperature control option B and set the safety limits: '
                    'max Tr 95 °C, max Tb 100 °C, max stirrer speed 600 rpm.',
     'goal': [['eq', 'zone_1.pad.experiment/option', 'B', {'name': 'option B'}], ['eq', 'zone_1.pad.experiment/limits/max_tr_C', 95, {'name': 'max Tr 95'}],
              ['eq', 'zone_1.pad.experiment/limits/max_tb_C', 100, {'name': 'max Tb 100'}],
              ['eq', 'zone_1.pad.experiment/limits/max_speed_rpm', 600, {'name': 'max speed 600'}]],
     'l1': 'chemlab call {0} pad.set_option --zone_index 0 --option B\nchemlab call {0} pad.set_limits --zone_index 0 --max_tr_C 95 --max_tb_C 100 '
           '--max_speed_rpm 600'.format(MY),
     'keys': touches('pad', (34, 90), (528, 46), (365, 136), (719, 284), (100, 390), (300, 450), (300, 450), (700, 450), (400, 277), (719, 356), (500, 270),
                     (300, 330), (700, 450), (719, 284), (100, 390), (300, 450), (300, 450), (700, 450), (719, 212), (500, 330), (300, 450), (300, 450),
                     (700, 450))},
    # ---------------------------------------------------------------- AS 200 control (operating_manual__as200control_en)
    # ---------------------------------------------------------------- PM 100 (operating_manual__pm100_pm200_index_p)
    {'id': 'pm100_grind_50s_350rpm', 'inst': PM, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__pm100_pm200_index_p (survey: rotate KR to Grinding time, press, rotate, press; same for Speed; START)',
     'instruction': 'Grind on the RETSCH PM 100 planetary ball mill (retsch_pm100) for 50 s at 350 rpm in manual mode and let the run finish.',
     'goal': [['eq', 'cycle.phase', 'succeeded', {'name': 'run finished'}], ['near', 'cycle.active_s', 50.0, 1.0, {'name': 'ground 50 s'}],
              ['near', 'milling.target_rad_s', 36.652, 0.01, {'name': '350 rpm'}]],
     'l1': 'chemlab call %s milling.set_parameters --duration_s 50 --speed_rad_s 36.65191429188092\nchemlab call %s acquisition.start\nchemlab wait 120' % (PM, PM),
     'keys': ['turn knob 1'] + ['press knob_push'] * 5 + ['turn knob 3', 'press knob_push', 'press knob_push', 'turn knob 1', 'press knob_push', 'turn knob 10',
                                                         'press knob_push', 'press key_start', 'press knob_push', 'wait 120']},
    {'id': 'pm100_open_hood', 'inst': PM, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__pm100_pm200_index_p p.27 (press the open-cover button: the safety lock opens)',
     'instruction': 'Open the hood of the RETSCH PM 100 planetary ball mill (retsch_pm100) to load a jar.',
     'goal': [['ge', 'lid.target_rad', 1.5, {'name': 'hood opening / open'}]],
     'l1': 'chemlab call %s lid.set --angle_rad 1.55\nchemlab wait 10' % PM,
     'keys': ['press key_open', 'wait 10']},
]
