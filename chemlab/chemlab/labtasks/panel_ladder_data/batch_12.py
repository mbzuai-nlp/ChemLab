"""Panel ladder tasks, batch 12: Genevac miVac 2 Duo, Gilson CPC 250, Hach DR6000.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
MV = 'genevac_mivac2'
CP = 'gilson_cpc250'
DR = 'hach_dr6000'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# a rotor run the agent itself started from the panel's local control (elution speed 1600 rpm)
CP_SPINNING = [{'agent_call': 'control.take_local', 'args': {}}, {'agent_call': 'rotor.set_speed', 'args': {'speed_rad_s': 167.55160819145564}},
               {'agent_call': 'rotor.start', 'args': {}}, {'advance': 20}]

TASKS = [
    # ---------------------------------------------------------------- miVac 2 (operating_manual__mivac_modular_concentrator_user_manual_04-5057)
    # ---------------------------------------------------------------- CPC 250 (operating_manual__cpc_user_guide_lt309176-02)
    {'id': 'cpc250_loading_speed', 'inst': CP, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__cpc_user_guide_lt309176-02 p.29 (touch the screen to open the control interface), p.31 (Loading Speed 500 rpm, RUN)',
     'instruction': 'Spin the rotor of the Gilson CPC 250 (gilson_cpc250) at the loading speed (500 rpm) under local control and wait until it is at speed.',
     'goal': [['near', 'rotor.speed_rad_s', 52.36, 0.5, {'name': 'rotor at 500 rpm'}], ['eq', 'rotor.state', 'at_setpoint', {'name': 'at set point'}]],
     'l1': 'chemlab call {0} control.take_local\nchemlab call {0} rotor.set_speed --speed_rad_s 52.35987755982988\nchemlab call {0} rotor.start\nchemlab wait 12'.format(CP),
     'keys': ['touch screen 160 120', 'press key_loading', 'press key_run', 'wait 12']},
    {'id': 'cpc250_stop_rotor', 'inst': CP, 'kind': 'stop a run', 'tier': 1, 'world': CP_SPINNING,
     'evidence': 'operating_manual__cpc_user_guide_lt309176-02 p.32 (press STOP: flashes red while slowing, steady when stopped)',
     'instruction': 'Stop the rotor of the Gilson CPC 250 (gilson_cpc250) and wait until it stands still.',
     'goal': [['near', 'rotor.speed_rad_s', 0.0, 0.01, {'name': 'rotor at standstill'}], ['eq', 'rotor.state', 'stopped', {'name': 'stopped'}]],
     'l1': 'chemlab call %s rotor.stop\nchemlab wait 40' % CP,
     'keys': ['press key_stop', 'wait 40']},
    # ---------------------------------------------------------------- DR6000 (operating_manual__dr6000_user_manual_doc022.53.90367)
    {'id': 'dr6000_single_520nm', 'inst': DR, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__dr6000_user_manual_doc022.53.90367 p.98, p.100 (Single Wavelength, Options > Wavelength, enter 190-1100 nm, OK)',
     'instruction': 'On the Hach DR6000 spectrophotometer (hach_dr6000), set up a single-wavelength absorbance reading at 520 nm (do not read yet).',
     'goal': [['any', [['near', 'measurement.wavelength_m', 5.2e-07, 1e-11], ['near', 'dr.mode_settings/single/wavelength_m', 5.2e-07, 1e-11]],
               {'name': 'single wavelength 520 nm'}]],
     'l1': 'chemlab call %s spectroscopy.set_mode --mode absorbance\nchemlab call %s spectroscopy.set_wavelength --wavelength_m 5.2e-7' % (DR, DR),
     'keys': touches('touch', (344, 184), (258, 452), (515, 201), (400, 234), (700, 270), (300, 330), (300, 390), (300, 450), (700, 450), (537, 290))},
    {'id': 'dr6000_sleep', 'inst': DR, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__dr6000_user_manual_doc022.53.90367 p.22 (press the power save key beneath the display: "Sleep mode")',
     'instruction': 'Put the Hach DR6000 spectrophotometer (hach_dr6000) into sleep mode.',
     'goal': [['eq', 'dr.status/phase', 'sleep', {'name': 'sleep mode'}]],
     'l1': 'chemlab call %s power.sleep' % DR,
     'keys': ['press power_save_key']},
]
