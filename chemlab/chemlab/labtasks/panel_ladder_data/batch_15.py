"""Panel ladder tasks, batch 15: INFICON UL1000 Fab leak detector, JASCO P-4200 polarimeter, JEOL JEM-1400Flash TEM.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
UL = 'inficon_ul1000fab'
JA = 'jasco_p4200'
JE = 'jeol_jem1400flash'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


JA_PARAMS = {"data_mode": "specific_rotation", "concentration_kg_m3": 100.0, "path_m": 0.05, "sample_name": "Sucrose 1"}

TASKS = [
    # ---------------------------------------------------------------- UL1000 Fab (operating_manual__ul1000_fab_iina70en1-14)
    # ---------------------------------------------------------------- P-4200 (operating_manual__p2000_irm_operation_manual: P-2000 predecessor)
    {'id': 'p4200_specific_rotation_params', 'inst': JA, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__p2000_irm_operation_manual p.15-17 (Parameters icon, page arrows, tap a field: choose from a list or type on '
                 'the pad, OK)',
     'instruction': 'On the JASCO P-4200 polarimeter (jasco_p4200), set the measurement parameters: data mode "Specific O.R.", integration time (D.I.T) '
                    '2 s, 3 cycles, concentration 10 g/100 mL, path length 50 mm, sample name "Sucrose 1"; confirm with OK.',
     'goal': [['eq', 'device.settings/params/data_mode', 'specific_rotation', {'name': 'specific rotation mode'}],
              ['near', 'device.settings/params/concentration_kg_m3', 100.0, 1e-6, {'name': 'concentration 10 g/100 mL'}],
              ['near', 'device.settings/params/path_m', 0.05, 1e-9, {'name': 'path 50 mm'}],
              ['eq', 'device.settings/params/sample_name', 'Sucrose 1', {'name': 'sample name'}],
              ['eq', 'device.settings/method/integration_s', 2, {'name': 'D.I.T 2 s'}], ['eq', 'device.settings/method/repeats', 3, {'name': '3 cycles'}]],
     'l1': 'chemlab call %s device.parameters --settings \'%s\'\nchemlab call %s method.configure --lamp Na --wavelength_m 5.89e-07 --integration_s 2 '
           '--repeats 3 --declared_concentration_kg_m3 100 --declared_path_m 0.05' % (JA, __import__('json').dumps(JA_PARAMS), JA),
     'keys': touches('screen', (136, 91), (286, 454), (16, 68), (400, 170), (16, 112), (700, 330), (300, 390), (700, 450), (16, 156), (700, 330),
                     (500, 390), (700, 450), (80, 454), (16, 112), (700, 330), (100, 390), (300, 450), (700, 450), (16, 68), (700, 330), (300, 330),
                     (300, 450), (700, 450), (200, 454), (16, 68), (763, 372), (181, 372), (36, 372), (472, 300), (199, 444), (254, 300),
                     (618, 300), (181, 372), (181, 300), (628, 444), (28, 444), (36, 300), (763, 444), (640, 454))},
    {'id': 'p4200_power_off', 'inst': JA, 'kind': 'stop a run', 'tier': 1,
     'evidence': 'operating_manual__p2000_irm_operation_manual p.24 (return to the main menu, check there is no sample, turn the Power switch OFF)',
     'instruction': 'Shut the JASCO P-4200 polarimeter (jasco_p4200) down for the day (it is on the main menu).',
     'goal': [['false', 'power.enabled', {'name': 'switched off'}]],
     'l1': 'chemlab call %s power.set --enabled false' % JA,
     'keys': ['switch power_switch off']},
    # ---------------------------------------------------------------- JEM-1400Flash (operating_manual__radboud_jem1400flash_user_guide_v1_06a)
    {'id': 'jem1400_low_mag_200', 'inst': JE, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__radboud_jem1400flash_user_guide_v1_06a p.8 (press [LOW MAG], turn the MAGNIFICATION knob; read the magnification)',
     'instruction': 'On the operation panels of the JEOL JEM-1400Flash (jeol_jem1400flash), switch to LOW MAG mode and set the magnification to 200x.',
     'goal': [['eq', 'optics.mode', 'LOW_MAG', {'name': 'LOW MAG mode'}], ['near', 'optics.magnification', 200.0, 0.5, {'name': '200x'}]],
     'l1': 'chemlab call %s optics.set_mode --mode LOW_MAG\nchemlab call %s optics.set_magnification --magnification 200' % (JE, JE),
     'keys': ['press button_low_mag', 'turn knob_magnification 3']},
    {'id': 'jem1400_mag_50k', 'inst': JE, 'kind': 'set a value', 'tier': 1,
     'evidence': 'operating_manual__radboud_jem1400flash_user_guide_v1_06a p.8-9 (MAG mode: turn the MAGNIFICATION knob; the magnification shows in the task bar)',
     'instruction': 'On the JEOL JEM-1400Flash (jeol_jem1400flash), set the magnification to 50,000x in MAG mode.',
     'goal': [['near', 'optics.magnification', 50000.0, 1.0, {'name': '50,000x'}], ['eq', 'optics.mode', 'MAG', {'name': 'MAG mode'}]],
     'l1': 'chemlab call %s optics.set_magnification --magnification 50000' % JE,
     'keys': ['turn knob_magnification 2']},
]
