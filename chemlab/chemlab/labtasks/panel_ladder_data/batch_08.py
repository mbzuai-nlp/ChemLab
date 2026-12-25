"""Panel ladder tasks, batch 08: BUCHI Encapsulator B-390, Lyovapor L-250 Pro, Mini Spray Dryer S-300.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
EN = 'buchi_encapsulatorb'
LY = 'buchi_lyovapor_l250_pro'
MS = 'buchi_minispray'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# a drying-gas flow started by the agent itself (a run another caller started is guarded against the agent's changes)
MS_DRYING = [{'agent_call': 'drying_gas.set', 'args': {'drying_gas_m3_s': 0.008333333333333333, 'enabled': True}}, {'advance': 30}]

TASKS = [
    # ---------------------------------------------------------------- Encapsulator B-390 (operating_manual__encapsulator_b390_om_11593477)
    {'id': 'encapsulator_vibration_1250', 'inst': EN, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__encapsulator_b390_om_11593477 p.32, p.35 (Set Freq., (+)/(-) to the frequency, on/off activates, Esc)',
     'instruction': 'Set the vibration frequency of the BUCHI Encapsulator B-390 (buchi_encapsulatorb) to 1250 Hz and switch the vibration on.',
     'goal': [['near', 'vibration.target_hz', 1250.0, 0.01, {'name': 'frequency 1250 Hz'}], ['true', 'vibration.enabled', {'name': 'vibration on'}]],
     'l1': 'chemlab call %s vibration.set_frequency --frequency_hz 1250\nchemlab call %s vibration.toggle' % (EN, EN),
     'keys': touches('touch', (203, 28)) + touches('touch', (119, 128)) * 4 + touches('touch', (198, 128)) * 5 + touches('touch', (30, 72), (276, 21))},
    {'id': 'encapsulator_heat_60', 'inst': EN, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__encapsulator_b390_om_11593477 p.32 (Set Heat., (+)/(-) to the temperature, on/off, Esc)',
     'instruction': 'Set the heating of the BUCHI Encapsulator B-390 (buchi_encapsulatorb) to 60 °C and switch the heating on.',
     'goal': [['near', 'thermal.target_k', 333.15, 0.01, {'name': 'heating 60 °C'}], ['true', 'thermal.enabled', {'name': 'heating on'}]],
     'l1': 'chemlab call %s thermal.set_temperature --temperature_k 333.15\nchemlab call %s thermal.toggle' % (EN, EN),
     'keys': touches('touch', (203, 184), (54, 128), (54, 128), (30, 72), (276, 21))},
    # ---------------------------------------------------------------- Lyovapor L-250 Pro (operating_manual__lyovapor_l250_om_11594477)
    {'id': 'lyovapor_condition', 'inst': LY, 'kind': 'start a run', 'tier': 1,
     'evidence': 'operating_manual__lyovapor_l250_om_11594477 p.40 (Start menu: tap Start conditioning; wait until the status bar shows Unload / Load)',
     'instruction': 'Condition the BUCHI Lyovapor L-250 freeze dryer (buchi_lyovapor_l250_pro) and wait until it is ready for loading.',
     'goal': [['eq', 'system.status', 'Unload / Load', {'name': 'conditioned: Unload / Load'}]],
     'l1': 'chemlab call %s process.condition\nchemlab wait 1810' % LY,
     'keys': ['touch screen 66 452', 'wait 1810']},
    {'id': 'lyovapor_vacuum_0_3', 'inst': LY, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__lyovapor_l250_om_11594477 p.41-42 (Start menu: select the parameter, Edit, enter the value, Save)',
     'instruction': 'Set the vacuum set point of the BUCHI Lyovapor L-250 (buchi_lyovapor_l250_pro) to 0.30 mbar.',
     'goal': [['near', 'vacuum.target_pressure_pa', 30.0, 0.01, {'name': 'vacuum set point 0.30 mbar'}]],
     'l1': 'chemlab call %s vacuum.set_pressure --pressure_pa 30' % LY,
     'keys': touches('screen', (400, 130), (700, 270), (300, 450), (500, 450), (500, 390), (700, 450))},
    # ---------------------------------------------------------------- Mini Spray Dryer S-300 (operating_manual__mini_spray_dryer_s300_om_11594255)
    {'id': 'minispray_drying_gas_30', 'inst': MS, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__mini_spray_dryer_s300_om_11594255 (survey: open the Control panel, adjust the drying gas, tap its start button)',
     'instruction': 'On the BUCHI Mini Spray Dryer S-300 (buchi_minispray), set the drying gas to 30 m³/h and start it.',
     'goal': [['true', 'airflow.enabled', {'name': 'drying gas on'}], ['near', 'tiles.setpoints/drying_gas_m3_s', 0.0083333, 1e-6, {'name': '30 m³/h'}]],
     'l1': 'chemlab call %s drying_gas.set --drying_gas_m3_s 0.008333333333333333 --enabled true' % MS,
     'keys': touches('screen', (360, 610), (78, 138), (420, 360), (300, 520), (180, 600), (420, 600), (194, 153))},
    {'id': 'minispray_spray_gas_500', 'inst': MS, 'kind': 'start a run', 'tier': 2, 'world': MS_DRYING,
     'evidence': 'operating_manual__mini_spray_dryer_s300_om_11594255 (survey: adjust the spray gas, tap its start button, after the drying gas)',
     'instruction': 'The drying gas of the BUCHI Mini Spray Dryer S-300 (buchi_minispray) is running. Set the spray (dispersion) gas to 500 L/h and start it.',
     'goal': [['true', 'tiles.dispersion_on', {'name': 'spray gas on'}], ['near', 'tiles.setpoints/spray_gas_m3_s', 0.00013889, 1e-7, {'name': '500 L/h'}]],
     'l1': 'chemlab call %s dispersion_gas.set --spray_gas_m3_s 0.0001388888888888889 --enabled true' % MS,
     'keys': touches('screen', (360, 610), (78, 238), (420, 360), (180, 440), (180, 600), (180, 600), (420, 600), (194, 253))},
]
