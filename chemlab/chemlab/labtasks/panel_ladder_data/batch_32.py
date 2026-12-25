"""Panel ladder tasks, batch 32: WTW OxiTop-i, ZwickRoell HIT5.5P, ZwickRoell Mflow.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
OX = 'wtw_oxitopi'
HIT = 'zwick_hit5p'
MF = 'zwick_mflow'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# HIT keypad (overlay y 240-480, keys 200x60): C clears the entry, OK confirms
_HK = {'7': (100, 270), '8': (300, 270), '9': (500, 270), '4': (100, 330), '5': (300, 330), '6': (500, 330), '1': (100, 390), '2': (300, 390),
       '3': (500, 390), '0': (300, 450), '.': (500, 450)}


def _hit_type(text):
    return touches('touch', (700, 330), *[_HK[ch] for ch in text]) + touches('touch', (700, 450))


TASKS = [
    # ---------------------------------------------------------------- OxiTop-i (operating_manual__oxitop_i_ids_ba77059e04)
    {'id': 'oxitop_h3_start_3d', 'inst': OX, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__oxitop_i_ids_ba77059e04 p.18-19 (info display with <M>, change the settings with <ENTER>, start the '
                 'measurement with <M>; the display shows AutoTemp)',
     'instruction': 'On the OxiTop-i measuring head in position P3 (ID 13) of the WTW OxiTop-i system (wtw_oxitopi), set the measuring '
                    'duration to 3 days and start the BOD measurement.',
     'goal': [['eq', 'heads.status/h3/duration_days', 3, {'name': 'duration 3 d'}],
              ['in', 'heads.status/h3/state', ['adaption', 'measuring'], {'name': 'measurement started'}]],
     'l1': 'chemlab call {0} head.configure --head h3 --duration_days 3\nchemlab call {0} head.start --head h3'.format(OX),
     'keys': ['press h3_m', 'press h3_enter', 'press h3_enter'] + ['press h3_nav'] * 5 + ['press h3_enter', 'press h3_m', 'press h3_m']},
    {'id': 'oxitop_h2_french', 'inst': OX, 'kind': 'set a value', 'tier': 1,
     'evidence': 'operating_manual__oxitop_i_ids_ba77059e04 p.14-15 (system menu with <ENTER_>, General, Language, select with the '
                 'navigation key, confirm with <ENTER>)',
     'instruction': 'Set the display language of the OxiTop-i measuring head in position P2 (ID 12) of the WTW OxiTop-i system '
                    '(wtw_oxitopi) to French.',
     'goal': [['eq', 'heads.settings/h2/language', 'fr', {'name': 'head 2 French'}]],
     'l1': 'chemlab call %s head.set_language --head h2 --language fr' % OX,
     'keys': ['press h2_m', 'press h2_enter --hold 2.5', 'press h2_enter', 'press h2_enter', 'press h2_nav', 'press h2_enter']},
    # ---------------------------------------------------------------- HIT5.5P (datasheet__hit_5_50j_brochure_fp573, the vendor's only description)
    # ---------------------------------------------------------------- Mflow (datasheet__mflow_product_information, the vendor's only description)
    {'id': 'mflow_230c_density', 'inst': MF, 'kind': 'set a program', 'tier': 2,
     'evidence': 'datasheet__mflow_product_information p.1-3 (stand-alone: guided test configuration on the touch display)',
     'instruction': 'In the test setup of the ZwickRoell Mflow melt flow tester (zwick_mflow), set the test temperature to 230 °C and the '
                    'melt density to 0.739 g/cm3, and save the setup.',
     'goal': [['near', 'thermal.target_k', 503.15, 0.01, {'name': 'test temperature 230 °C'}],
              ['near', 'method.density_kg_m3', 739.0, 0.01, {'name': 'melt density 0.739 g/cm3'}]],
     'l1': 'chemlab call {0} thermal.set_temperature --target_k 503.15\nchemlab call {0} method.set_density --density_kg_m3 739'.format(MF),
     'keys': touches('touch', (133, 452), (400, 104)) + _hit_type('230') + touches('touch', (400, 392)) + _hit_type('0.739')
             + touches('touch', (600, 452))},
    {'id': 'mflow_run_read_mvr', 'inst': MF, 'kind': 'read a value', 'tier': 2,
     'evidence': 'datasheet__mflow_product_information p.1-3 (fill and pre-compact the barrel, start the test, watch the live MVR; results '
                 'are stored on the instrument)',
     'instruction': 'The barrel of the ZwickRoell Mflow melt flow tester (zwick_mflow) is filled and preheated. Run the test to its end and '
                    'report the MVR result in cm3/10 min.',
     'world': [{'advance': 300}],
     'report': {'key': 'mvr_cm3_10min', 'truth': {'slot': 'measurement.mvr_m3_s', 'scale': 6e8}, 'tol': 0.006},
     'goal': [['eq', 'acquisition.phase', 'succeeded', {'name': 'test finished'}]],
     'l1': 'chemlab call {0} acquisition.start\nchemlab wait 250\n'
           'chemlab read {0} measurement.mvr_m3_s --json | jq \'{{mvr_cm3_10min: (.observations["measurement.mvr_m3_s"].value * 6e8)}}\' '
           '> report.json'.format(MF),
     'keys': ['press start', 'wait 250', 'touch touch 666 452'],
     'read2': 'chemlab screen %s --text --json | jq \'{mvr_cm3_10min: ([.displays.touch.widgets[] | select(.rect[0] == 402 and .rect[1] == 50) '
              '| .text][0] | split(" ")[0] | tonumber)}\' > report.json' % MF,
     'oracle': {'mvr_cm3_10min': 9.5}},
]
