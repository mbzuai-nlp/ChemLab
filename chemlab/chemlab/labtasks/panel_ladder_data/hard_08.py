"""Panel ladder HARD tasks, file 08: Biotage Selekt and ELGA PURELAB flex 3 (test split), BUCHI Mini Spray Dryer S-300, BINDER KBF 115,
Anton Paar Abbemat (train split).  Long multi-step front-panel procedures from the manuals (menu survey key procedures,
references/manuals/<id>/, PDF pages); format: panel_ladder.py (set 'hard')."""
SE = 'biotage_selekt'
FX = 'elga_purelab_flex3'
MS = 'buchi_minispray'
KB = 'binder_kbf115'
AB = 'antonpaar_abbematadvanced'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


KB_LOGIN = touches('screen', (45, 454), (320, 66), (320, 66), (16, 64), (320, 236), (16, 100), (24, 444), (87, 300), (613, 444), (480, 454))
SE_SETUP = {'user': 'System Owner', 'column_type': 'Sfar Silica D 10g', 'flow_ml_min': 30, 'solvent_a': 'Heptane', 'solvent_b': 'Ethyl acetate',
            'uv1_nm': 300.0, 'uv2_nm': 350.0, 'racks': ['A', 'B'],
            'segments': [{'start_pct': 5.0, 'end_pct': 5.0, 'length_cv': 1.0}, {'start_pct': 5.0, 'end_pct': 40.0, 'length_cv': 10.0},
                         {'start_pct': 40.0, 'end_pct': 40.0, 'length_cv': 2.0}]}

TASKS = [
    # ---------------------------------------------------------------- Selekt (operating_manual__biotage_selekt_user_manual)
    # ---------------------------------------------------------------- PURELAB flex 3 (operating_manual__purelab_flex3_operator_manual)
    # ---------------------------------------------------------------- Mini Spray Dryer S-300 (operating_manual__mini_spray_dryer_s300_om_11594255)
    {'id': 'h_minispray_pump_calibration', 'inst': MS, 'kind': 'calibration routine', 'tier': 2,
     'world': [{'call': 'pump.configure_error', 'args': {'delivery_factor': 0.9}}],
     'evidence': 'manual p.61-62 (pump calibration: fill the tube with a sample of the same viscosity; Menu bar > Instrument > Calibrations; '
                 'calibration volume and time; Start Calibration and wait; enter the difference between the target and the volume in the '
                 'measuring cylinder; the correction factor is shown)',
     'instruction': 'Calibrate the peristaltic pump of the BUCHI Mini Spray Dryer S-300 (buchi_minispray) (the tube is filled with water and '
                    'leads into a measuring cylinder): run the pump calibration with the default 10 ml in 60 s; at the end the measuring '
                    'cylinder holds 9.0 ml - enter that result so that the pump correction is applied.',
     'goal': [['near', 'pump.calibration/correction', 1.1111111, 0.001, {'name': 'correction 10/9 applied'}],
              ['eq', 'pump.calibration/state', 'calibrated', {'name': 'pump calibrated'}]],
     'l1': 'chemlab call %s pump.calibrate --volume_m3 1e-05 --time_s 60\nchemlab wait 61\nchemlab call %s pump.set_calibration --difference_m3 1e-06' % (MS, MS),
     'keys': touches('screen', (40, 610), (240, 296), (240, 76), (360, 612)) + ['wait 61.0'] + touches('screen', (18, 158), (420, 360), (60, 520), (420, 600))},
    # ---------------------------------------------------------------- KBF 115 (operating_manual__binder_kbf_kbf-pro_e7_7001-0569)
    {'id': 'h_kbf115_tolerance_alarm', 'inst': KB, 'kind': 'alarm limits', 'tier': 2,
     'evidence': 'manual p.60-61 (log in: Admin), p.83-84 (Main menu > Settings > Various: Range alarm delay 15-120 min, Temperature range '
                 '2-10 °C, Humidity range 5-20 %RH, each confirmed; Confirm to leave)',
     'instruction': 'On the BINDER KBF 115 climate chamber (binder_kbf115), log in as Admin (password 2) and set the tolerance-range alarm: '
                    'alarm delay 30 min, temperature range ±4 °C, humidity range ±8 %RH.',
     'goal': [['near', 'tolerance.settings/delay_s', 1800.0, 0.5, {'name': 'alarm delay 30 min'}],
              ['near', 'tolerance.settings/temperature_k', 4.0, 0.001, {'name': 'temperature range 4 °C'}],
              ['near', 'tolerance.settings/relative_humidity', 0.08, 1e-4, {'name': 'humidity range 8 %RH'}]],
     'l1': 'chemlab call %s user.login --level admin --password 2\nchemlab call %s tolerance.configure --temperature_k 4 --relative_humidity 0.08 '
           '--delay_s 1800' % (KB, KB),
     'keys': KB_LOGIN + touches('screen', (45, 454), (320, 154), (320, 242), (16, 100), (560, 270), (400, 390), (240, 450), (560, 450), (16, 136),
                                (560, 270), (80, 330), (560, 450), (16, 172), (560, 270), (240, 270), (560, 450), (480, 454))},
    # ---------------------------------------------------------------- Abbemat (operating_manual__abbemat_350_550_instruction_manual_d22ib001pl-g)
    {'id': 'h_abbemat_result_field_brix', 'inst': AB, 'kind': 'edit a method', 'tier': 2,
     'evidence': 'manual p.76 (tap a result field on the main screen; choose Group, Quantity, Unit and Digits; OK saves it to the current '
                 'method)',
     'instruction': 'On the Anton Paar Abbemat refractometer (antonpaar_abbematadvanced), change the second result field of the current method '
                    'from the set temperature to the sugar concentration in g/kg with one decimal place.',
     'goal': [['eq', 'methods.list/0/fields/1/q', 'concentration', {'name': 'field 2 shows the concentration'}],
              ['eq', 'methods.list/0/fields/1/unit', 'g/kg', {'name': 'unit g/kg'}],
              ['eq', 'methods.list/0/fields/1/digits', 1, {'name': 'one decimal'}]],
     'l1': 'chemlab call %s methods.configure --method "Refractive Index" --settings \'{"fields": [{"q": "nD", "unit": "nD", "digits": 5}, '
           '{"q": "concentration", "unit": "g/kg", "digits": 1}, {"q": "ri_temperature", "unit": "\u00b0C", "digits": 2}, '
           '{"q": "ri_wavelength", "unit": "nm", "digits": 0}, {"q": "master_condition", "unit": "", "digits": 0}]}\'' % AB,
     'keys': touches('screen', (187, 225), (16, 70), (400, 126), (16, 110), (400, 258), (16, 150), (400, 280), (16, 190), (700, 270), (100, 390),
                     (700, 450), (720, 452))},
]
