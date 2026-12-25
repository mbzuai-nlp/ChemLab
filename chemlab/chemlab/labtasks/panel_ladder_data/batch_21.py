"""Panel ladder tasks, batch 21: Anton Paar Multiwave 7101, Nabertherm L 9 (B510 controller), New Era NE-1000.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
MW = 'multiwave_7101'
NB = 'nabertherm_l9'
NE = 'newera_ne1000'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- Multiwave 7101 (operating_manual__multiwave5000_reference_guide_e38ib001en-g)
    {'id': 'multiwave_run_epa3052', 'inst': MW, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__multiwave5000_reference_guide_e38ib001en-g (survey: Menu > Methods, pick the pre-installed method, START)',
     'instruction': 'On the Anton Paar Multiwave 7101 (multiwave_7101), select the pre-installed method "EPA 3052 HNO3+HF" and start the digestion '
                    '(the rotor is loaded and the door closed).',
     'goal': [['eq', 'run.method', 'EPA 3052 HNO3+HF', {'name': 'method EPA 3052'}], ['eq', 'run.status', 'running', {'name': 'run started'}]],
     'l1': 'chemlab call %s methods.select --name "EPA 3052 HNO3+HF"\nchemlab call %s run.start' % (MW, MW),
     'keys': touches('screen', (103, 219), (16, 150), (333, 452), (720, 452))},
    {'id': 'multiwave_open_door', 'inst': MW, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__multiwave5000_reference_guide_e38ib001en-g p.52 (finish a run: unload the vessels; the Home screen has Open door)',
     'instruction': 'Open the door of the Anton Paar Multiwave 7101 (multiwave_7101) from its touch screen.',
     'goal': [['false', 'door.closed', {'name': 'door open'}]],
     'l1': 'chemlab call %s door.open' % MW,
     'keys': ['touch screen 400 452']},
    # ---------------------------------------------------------------- Nabertherm B510 (operating_manual__controller_b500_b510_c540_c550_p570_p580)
    {'id': 'nabertherm_language_de', 'inst': NB, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__controller_b500_b510_c540_c550_p570_p580 p.22 (Settings > System > Language, select the language)',
     'instruction': 'Change the display language of the Nabertherm L 9 furnace controller (nabertherm_l9) to German (Deutsch).',
     'goal': [['eq', 'b510.settings/language', 'de', {'name': 'language German'}]],
     'l1': 'chemlab call %s settings.configure --language de' % NB,
     'keys': touches('screen', (55, 420), (387, 426), (323, 201), (545, 97), (503, 200))},
    {'id': 'nabertherm_power_outage_cancel', 'inst': NB, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__controller_b500_b510_c540_c550_p570_p580 p.87 (log in as ADMINISTRATOR; Settings > Power Outage: CANCEL / DELTA T / TIME / CONTINUE)',
     'instruction': 'On the Nabertherm L 9 furnace controller (nabertherm_l9), log in as administrator (password 000031) and set the power-outage '
                    'behaviour to "Cancel".',
     'goal': [['eq', 'b510.settings/power_outage_mode', 'cancel', {'name': 'power outage: cancel'}]],
     'l1': 'chemlab call %s access.login --user administrator --password 000031\nchemlab call %s settings.configure --power_outage_mode cancel' % (NB, NB),
     'keys': touches('screen', (55, 420), (899, 347), (419, 300), (672, 8), (419, 297), (640, 216), (640, 272), (640, 252), (480, 450), (480, 450),
                     (480, 450), (480, 450), (800, 390), (160, 390), (1120, 450), (861, 300), (55, 420), (899, 347), (545, 97), (640, 182))},
    # ---------------------------------------------------------------- NE-1000 (operating_manual__ne1000_user_manual)
    {'id': 'ne1000_withdraw', 'inst': NE, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__ne1000_user_manual p.2, p.14 (press the direction key: Withdraw LED lit = withdraw)',
     'instruction': 'Set the New Era NE-1000 syringe pump (newera_ne1000) to withdraw.',
     'goal': [['eq', 'pump.direction', 'WDR', {'name': 'direction withdraw'}]],
     'l1': 'chemlab call %s direction.set --direction WDR' % NE,
     'keys': ['press direction']},
    {'id': 'ne1000_diameter_26_59', 'inst': NE, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__ne1000_user_manual p.2, p.17 (press Diameter; set the digits with the arrow keys, decimal point with two adjacent '
                 'arrows; a non-arrow key or 2 s stores)',
     'instruction': 'Set the syringe inside diameter of the New Era NE-1000 syringe pump (newera_ne1000) to 26.59 mm.',
     'goal': [['near', 'syringe.diameter_m', 0.02659, 1e-7, {'name': 'diameter 26.59 mm'}]],
     'l1': 'chemlab call %s syringe.set_diameter --diameter_m 0.02659' % NE,
     'keys': ['press diameter', 'press up3 --with up2'] + ['press up1'] * 2 + ['press up2'] * 6 + ['press up3'] * 5 + ['press up4'] * 9 + ['wait 3']},
]
