"""Panel ladder tasks, batch 02: Alicat MC 1 SLPM, AMETEK OX-TRAN 2/22, Anton Paar Abbemat 5201, Anton Paar DMA 5002.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
AL = 'alicat_mc_1slpm_rev6'
OX = 'ametek_oxtran'
AB = 'antonpaar_abbematadvanced'
DM = 'antonpaar_dma5002'
N2 = [{'call': 'gas.select', 'args': {'gas_id': 'gas_nitrogen'}}]


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- Alicat MC (operating_manual__alicat_mc_fw9v_rev4)
    {'id': 'alicat_gas_n2', 'inst': AL, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__alicat_mc_fw9v_rev4 p.18 (MENU > SETUP > Active Gas, PAGE through the categories, SELECT, highlight the gas, SET)',
     'instruction': 'Make nitrogen (N2) the active gas of the Alicat mass flow controller (alicat_mc_1slpm_rev6).',
     'goal': [['eq', 'gas.selected_id', 'gas_nitrogen', {'name': 'active gas N2'}]],
     'l1': 'chemlab call %s gas.select --gas_id gas_nitrogen' % AL,
     'keys': ['press sk_br', 'press sk_br', 'press sk_bc', 'press sk_br', 'press sk_tl', 'press sk_tl'] + ['press sk_tr'] * 9 + ['press sk_br']
             + ['press sk_tr'] * 8 + ['press sk_br']},
    {'id': 'alicat_setpoint_0_5', 'inst': AL, 'kind': 'set a value', 'tier': 2, 'world': N2,
     'evidence': 'operating_manual__alicat_mc_fw9v_rev4 p.13 (press SETPT, enter the value with SELECT DIGIT / UP / DOWN, press SET)',
     'instruction': 'Set the flow set point of the Alicat mass flow controller (alicat_mc_1slpm_rev6) to 0.5 SLPM (standard litres per minute). '
                    'Nitrogen is the active gas.',
     'goal': [['near', 'flow.setpoint_m3_s', 8.3333e-06, 1e-9, {'name': 'set point 0.5 SLPM'}]],
     'l1': 'chemlab call %s flow.set_setpoint --flow_rate_m3_s 8.333333333333334e-06' % AL,
     'keys': ['press sk_tr', 'press sk_bc', 'press sk_tl'] + ['press sk_tc'] * 5 + ['press sk_br', 'wait 2']},
    # ---------------------------------------------------------------- OX-TRAN 2/22 (operating_manual__oxtran_2_22_operator_manual_revr)
    # ---------------------------------------------------------------- Abbemat 5201 (operating_manual__abbemat_350_550_instruction_manual_d22ib001pl-g)
    {'id': 'abbemat_method_30c', 'inst': AB, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__abbemat_350_550_instruction_manual_d22ib001pl-g p.76 (Menu > Methods > Method Settings > method > refractometer module: '
                 'set temperature, measurement accuracy, hold time, timeout; OK)',
     'instruction': 'In the method settings of the Abbemat refractometer (antonpaar_abbematadvanced), change the method "Refractive Index": '
                    'temperature 30 °C, measurement accuracy "Fast Measuring", hold time 5 s, timeout 300 s; save it.',
     'goal': [['eq', 'methods.list/0/settings/ri.temperature', 30.0, {'name': 'method temperature 30 °C'}],
              ['eq', 'methods.list/0/settings/ri.accuracy', 'Fast Measuring', {'name': 'accuracy Fast Measuring'}],
              ['eq', 'methods.list/0/settings/ri.hold_s', 5, {'name': 'hold time 5 s'}], ['eq', 'methods.list/0/settings/ri.timeout_s', 300, {'name': 'timeout 300 s'}]],
     'l1': 'chemlab call %s methods.configure --method "Refractive Index" --settings \'{"ri.temperature": 30.0, "ri.accuracy": "Fast Measuring", '
           '"ri.hold_s": 5, "ri.timeout_s": 300}\'' % AB,
     'keys': touches('screen', (80, 452), (16, 150), (16, 70), (16, 70), (16, 150), (16, 150), (700, 270), (500, 390), (300, 450), (700, 450),
                     (16, 190), (400, 280), (16, 230), (700, 270), (300, 330), (700, 450), (16, 270), (700, 270), (500, 390), (300, 450), (300, 450),
                     (700, 450), (720, 452))},
    {'id': 'abbemat_measure_nd', 'inst': AB, 'kind': 'read a value', 'tier': 2,
     'evidence': 'operating_manual__abbemat_350_550_instruction_manual_d22ib001pl-g p.86 (tap <Start>; red Measuring bar, then green Finished; read the result)',
     'instruction': 'Measure the sample on the prism of the Abbemat refractometer (antonpaar_abbematadvanced) and report the refractive index nD of the finished measurement.',
     'goal': [['len_ge', 'data.measured', 1, {'name': 'a measurement is stored'}]],
     'report': {'key': 'nd', 'truth': 'optical.indicated_index', 'tol': 0.00002},
     'l1': 'chemlab call %s measurement.start\nchemlab wait 120\n'
           'chemlab read %s optical.indicated_index --json | jq \'{nd: .observations["optical.indicated_index"].value}\' > report.json' % (AB, AB),
     'keys': ['touch screen 720 452', 'wait 120'],
     'read2': 'chemlab screen %s --text --json | jq \'{nd: ([.displays.screen.widgets[] | select(.rect == [12, 74, 648, 102]) | .text][0] | tonumber)}\' > report.json' % AB,
     'oracle': {'nd': 1.3611}},
    # ---------------------------------------------------------------- DMA 5002 (operating_manual__dma_m_series_4100m_4500m_5000m)
    {'id': 'dma5002_method_25c', 'inst': DM, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__dma_m_series_4100m_4500m_5000m p.35 (Menu > Methods > Method Settings > method > Density Module: temperature, '
                 'timeout, filling check, measurement delay; Next; precision class; OK)',
     'instruction': 'In the method settings of the DMA 5002 density meter (antonpaar_dma5002), change the method "Density": temperature 25 °C, '
                    'timeout 900 s, filling check "Not active", measurement delay 10 s, precision class "Equilibrium slow"; save it.',
     'goal': [['eq', 'methods.list/0/settings/den.temperature', 25.0, {'name': 'method temperature 25 °C'}],
              ['eq', 'methods.list/0/settings/den.timeout_s', 900, {'name': 'timeout 900 s'}],
              ['eq', 'methods.list/0/settings/den.filling_check', 'Not active', {'name': 'filling check off'}],
              ['eq', 'methods.list/0/settings/den.delay_s', 10, {'name': 'delay 10 s'}],
              ['eq', 'methods.list/0/settings/den.precision', 'Equilibrium slow', {'name': 'precision Equilibrium slow'}]],
     'l1': 'chemlab call %s methods.configure --method Density --settings \'{"den.temperature": 25.0, "den.timeout_s": 900, '
           '"den.filling_check": "Not active", "den.delay_s": 10, "den.precision": "Equilibrium slow"}\'' % DM,
     'keys': touches('screen', (80, 452), (16, 150), (16, 70), (16, 70), (16, 190), (16, 70), (700, 270), (300, 390), (300, 330), (700, 450),
                     (16, 110), (700, 270), (500, 270), (300, 450), (300, 450), (700, 450), (16, 150), (400, 236), (16, 190), (700, 270),
                     (100, 390), (300, 450), (700, 450), (560, 452), (16, 70), (400, 302), (720, 452))},
    {'id': 'dma5002_measure_density', 'inst': DM, 'kind': 'read a value', 'tier': 2,
     'evidence': 'operating_manual__dma_m_series_4100m_4500m_5000m p.40-41 (tap <Start>; red bar Measuring; green bar Finished; read the density)',
     'instruction': 'Measure the sample in the cell of the DMA 5002 density meter (antonpaar_dma5002) and report the density of the finished measurement in g/cm³.',
     'goal': [['len_ge', 'data.measured', 1, {'name': 'a measurement is stored'}]],
     'report': {'key': 'density_g_cm3', 'truth': {'slot': 'density.indicated_kg_m3', 'scale': 0.001}, 'tol': 0.00002},
     'l1': 'chemlab call %s measurement.start\nchemlab wait 200\n'
           'chemlab read %s density.indicated_kg_m3 --json | jq \'{density_g_cm3: (.observations["density.indicated_kg_m3"].value / 1000)}\' > report.json' % (DM, DM),
     'keys': ['touch screen 720 452', 'wait 200'],
     'read2': 'chemlab screen %s --text --json | jq \'{density_g_cm3: ([.displays.screen.widgets[] | select(.rect == [12, 74, 648, 102]) | .text][0] | tonumber)}\' > report.json' % DM,
     'oracle': {'density_g_cm3': 0.7893}},
]
