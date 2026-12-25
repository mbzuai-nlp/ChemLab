"""Panel ladder HARD tasks, file 09: IKA C 6000 calorimeter, WTW OxiTop-IDS (train-split instruments).  Long multi-step front-panel
procedures from the manuals (menu survey key procedures, references/manuals/<id>/, PDF pages); format: panel_ladder.py (set 'hard')."""
C6 = 'ika_c6000'
OX = 'wtw_oxitopi'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- C 6000 (operating_manual__c6000_operating_instructions_en)
    {'id': 'h_c6000_calibration_measurement', 'inst': C6, 'kind': 'multi-field form', 'tier': 2,
     'evidence': 'manual p.15 (Measurement menu > create: name - user-defined, by date or automatic -, sample weight, measurement or '
                 'calibration, decomposition vessel, ignition / combustion aids; confirm)',
     'instruction': 'On the IKA C 6000 calorimeter (ika_c6000), create a new calibration measurement (benzoic acid tablet) named "BA cal 1" '
                    'with a sample weight of 1.0000 g in decomposition vessel "C6012 no. 1", without combustion aids, and confirm it.',
     'goal': [['eq', 'measurements.list/0/name', 'BA cal 1', {'name': 'measurement "BA cal 1" created'}],
              ['eq', 'measurements.list/0/kind', 'calibration', {'name': 'a calibration'}],
              ['near', 'measurements.list/0/sample_mass_kg', 0.001, 1e-9, {'name': 'sample 1.0000 g'}],
              ['eq', 'measurements.list/0/vessel_name', 'C6012 no. 1', {'name': 'vessel C6012 no. 1'}]],
     'l1': 'chemlab call %s measurement.create --name "BA cal 1" --sample_mass_kg 0.001 --kind calibration --vessel_name "C6012 no. 1" '
           '--aids \'[]\'' % C6,
     'keys': touches('screen', (103, 133), (467, 452)) + ['touch screen 400 55 --to 400 413']
             + touches('screen', (400, 68), (400, 198), (400, 104), (36, 372), (339, 444), (109, 372), (676, 444), (36, 372), (216, 444), (109, 372),
                       (691, 372), (676, 444), (31, 444), (36, 300), (766, 444), (400, 140), (100, 390), (500, 450), (300, 450), (300, 450),
                       (300, 450), (300, 450), (700, 450), (400, 212), (400, 255), (400, 248), (400, 255), (400, 320), (400, 255))
             + ['touch screen 400 413 --to 400 55', 'touch screen 550 452']},
    # ---------------------------------------------------------------- OxiTop-IDS (operating_manual__oxitop_i_ids_ba77059e04)
    {'id': 'h_oxitop_h1_date_time', 'inst': OX, 'kind': 'change settings', 'tier': 2,
     'evidence': 'manual p.15-16 (switch the measuring head on with <M>; system menu with <ENTER> held; Clock function; Date... / Time...: '
                 'change the underscored digit with the navigation key, <ENTER> confirms and moves to the next digit; exit with <M>)',
     'instruction': 'Set the clock of OxiTop measuring head H1 (wtw_oxitopi) to 24.12.2026, 17:30.',
     'goal': [['eq', 'heads.settings/h1/date', '24.12.2026', {'name': 'H1 date 24.12.2026'}],
              ['eq', 'heads.settings/h1/time', '17:30', {'name': 'H1 time 17:30'}]],
     'l1': 'chemlab call %s head.set_clock --head h1 --date 24.12.2026 --time 17:30' % OX,
     'keys': ['press h1_m --hold 0.1', 'press h1_enter --hold 2.5', 'press h1_nav --hold 0.1', 'press h1_enter --hold 0.1', 'press h1_enter --hold 0.1',
              'press h1_nav --hold 0.1', 'press h1_enter --hold 0.1'] + ['press h1_nav --hold 0.1'] * 5
             + ['press h1_enter --hold 0.1', 'press h1_enter --hold 0.1', 'press h1_nav --hold 0.1', 'press h1_nav --hold 0.1']
             + ['press h1_enter --hold 0.1'] * 4 + ['press h1_m --hold 0.1', 'press h1_nav --hold 0.1', 'press h1_enter --hold 0.1',
                                                    'press h1_nav --hold 0.1', 'press h1_enter --hold 0.1'] + ['press h1_nav --hold 0.1'] * 9
             + ['press h1_enter --hold 0.1', 'press h1_nav --hold 0.1', 'press h1_nav --hold 0.1', 'press h1_nav --hold 0.1',
                'press h1_enter --hold 0.1', 'press h1_m --hold 0.1']},
]
