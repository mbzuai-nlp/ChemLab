"""Panel ladder HARD tasks, file 17: Malvern LeNeo, Thermo iBright FL1500, Gilson CPC 250, ECO PHYSICS nCLD 822, Anton Paar Ultrapyc 5000,
Signatone QuadPro (Keithley SMU panel) (train split); Opentrons Flex (test split).  Long multi-step front-panel procedures from the
manuals (menu survey key procedures, references/manuals/<id>/, PDF pages); format: panel_ladder.py (set 'hard').  Key sequences recorded
from the instruments' panel tests and re-checked in the default lab."""
LE = 'malvern_leneo'
IB = 'thermo_ibrightfl1500'
CP = 'gilson_cpc250'
NC = 'eco_ncld822'
UP = 'antonpaar_ultrapyc5000'
SG = 'signatone_quadpro2'
OF = 'opentrons_flex_single_5_1000ul'
RPM = 0.10471975511965977


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- LeNeo (operating_manual__leneo)
    {'id': 'h_leneo_preheat_300c_shutoff', 'inst': LE, 'kind': 'timed start', 'tier': 2,
     'evidence': 'LeNeo user manual (menu survey: Settings > Login with the supervisor password; Timers: Preheat timer On, Preheat starts in, '
                 'Preheat temperature, Heat shut-off after; Save)',
     'instruction': 'On the Malvern Panalytical LeNeo fusion instrument (malvern_leneo), log in at supervisor level (password 0000) and set a '
                    'preheat: start preheating to 300 °C in 1 min, and switch the heating off 2 min after the end of the program (heat '
                    'shut-off).  Save the timers.',
     'goal': [['near', 'timers.preheat_temperature_k', 573.15, 0.01, {'name': 'preheat 300 °C'}],
              ['near', 'timers.shutoff_after_s', 120.0, 0.01, {'name': 'shut-off after 2 min'}],
              ['ge', 'timers.preheat_at_s', 1.0, {'name': 'preheat timer armed'}],
              ['eq', 'access.level', 'supervisor', {'name': 'supervisor level'}]],
     'l1': 'chemlab call {i} access.unlock --password 0000\nchemlab call {i} timers.configure --preheat_delay_s 60 --preheat_temperature_K 573.15 --shutoff_after_s 120'.format(i=LE),
     'keys': touches('touchscreen', (729, 26), (400, 134), (400, 234), (31, 444), (691, 300), (691, 300), (691, 300), (691, 300), (766, 444),
                     (547, 290), (400, 82), (16, 116), (400, 258), (16, 156), (100, 390), (700, 450), (16, 196), (500, 390), (300, 450),
                     (300, 450), (700, 450), (16, 236), (300, 390), (700, 450), (600, 448))},
    # ---------------------------------------------------------------- iBright FL1500 (operating_manual__ibright_fl1500)
    {'id': 'h_ibright_fluor_af647_af488_capture', 'inst': IB, 'kind': 'start a run', 'tier': 2,
     'evidence': 'iBright user guide (menu survey "image a fluorescent blot with several dyes": Fluorescent Blots, Dyes: pick the dyes, Done, '
                 'Smart Exposure, Capture)',
     'instruction': 'Image the fluorescent western blot in the Thermo iBright FL1500 (thermo_ibrightfl1500) in two channels: choose the '
                    'Fluorescent Blots mode, select the dyes Alexa Fluor 647 and Alexa Fluor 488, run Smart Exposure, then capture the image.',
     'goal': [['ne', 'result.last_image_id', None, {'name': 'an image was captured'}],
              ['eq', 'mode', 'fluorescent_blots', {'name': 'fluorescent blots mode'}],
              ['contains', 'channels.selected', 'EX3:alexa_fluor_647', {'name': 'Alexa Fluor 647 channel'}],
              ['contains', 'channels.selected', 'EX1:alexa_fluor_488', {'name': 'Alexa Fluor 488 channel'}],
              ['len_ge', 'channels.selected', 2, {'name': 'two channels'}]],
     'l1': 'chemlab call {i} mode.select --mode fluorescent_blots\nchemlab call {i} channels.set --channels \'[{{"channel": "EX3", "dye": "alexa_fluor_647"}}, {{"channel": "EX1", "dye": "alexa_fluor_488"}}]\'\nchemlab call {i} smart_exposure.run\nchemlab wait 300\nchemlab call {i} capture.run --hdr false\nchemlab wait 1500'.format(i=IB),
     'keys': touches('screen', (50, 228), (512, 336), (290, 325)) + ['wait 5'] + touches('screen', (290, 325)) + ['wait 5']
             + touches('screen', (837, 268)) + ['touch screen 20 619 --to 20 109'] + touches('screen', (206, 234)) + ['touch screen 20 109 --to 20 619']
             + touches('screen', (206, 286), (914, 730), (747, 590)) + ['wait 300'] + touches('screen', (926, 590)) + ['wait 1500']},
    # ---------------------------------------------------------------- CPC 250 (operating_manual__cpc_250)
    {'id': 'h_cpc250_elution_then_19g', 'inst': CP, 'kind': 'start a run', 'tier': 2,
     'evidence': 'CPC user guide p.27 (local control; Loading key spins the rotor at loading speed, Run; Elution key: 1600 rpm; the g field: '
                 'type an acceleration set point, Enter - the keys then set g values)',
     'instruction': 'On the Gilson CPC 250 (gilson_cpc250), take local control and spin the rotor at loading speed, then switch to the elution '
                    'speed, and finally set the rotor to an acceleration set point of 19 g.',
     'goal': [['eq', 'rotor.setpoint_mode', 'acceleration', {'name': 'acceleration set point'}],
              ['near', 'rotor.setpoint_rad_s', 1600 * RPM * (19 / 195.0) ** 0.5, 0.05, {'name': 'set point 19 g'}],
              ['true', 'rotor.local_run', {'name': 'rotor running locally'}],
              ['eq', 'control.source', 'local', {'name': 'local control'}],
              ['ever', [['near', 'rotor.setpoint_rad_s', 500 * RPM, 0.01], ['true', 'rotor.local_run']],
               {'name': 'spun at the loading speed 500 rpm on the way'}],
              ['ever', [['near', 'rotor.setpoint_rad_s', 1600 * RPM, 0.01]], {'name': 'elution speed 1600 rpm on the way'}]],
     'l1': 'chemlab call {i} control.take_local\nchemlab call {i} rotor.set_speed --speed_rad_s 52.359878\nchemlab call {i} rotor.start\nchemlab wait 10\nchemlab call {i} rotor.set_speed --speed_rad_s 167.5516\nchemlab wait 11\nchemlab call {i} rotor.set_acceleration --acceleration_m_s2 186.32635'.format(i=CP),   # loading speed first
     'keys': ['touch screen 160 120', 'press key_loading', 'press key_run', 'wait 10', 'press key_elution', 'wait 11',
              'touch screen 346 78', 'touch screen 60 210', 'touch screen 300 129', 'touch screen 420 170']},
    # ---------------------------------------------------------------- nCLD 822 (operating_manual__ncld_822)
    {'id': 'h_ncld822_range4_2000_filter5', 'inst': NC, 'kind': 'change settings', 'tier': 2,
     'evidence': 'nCLD 822 manual (menu survey: Settings form - Active range, the full scale of each range (ascending), Filter time constant)',
     'instruction': 'On the ECO PHYSICS nCLD 822 NO analyzer (eco_ncld822), make range 4 the active range, change the full scale of range 4 '
                    'to 2000 ppm, and set the filter time constant to 5 s.',
     'goal': [['eq', 'range.index', 3, {'name': 'range 4 active'}],
              ['near', 'range.full_scales_mol_mol/3', 2e-3, 1e-9, {'name': 'range 4 full scale 2000 ppm'}],
              ['near', 'filter.time_constant_s', 5.0, 1e-6, {'name': 'filter 5 s'}]],
     'l1': 'chemlab call {i} range.configure --full_scales_mol_mol \'[5e-06, 5e-05, 0.0005, 0.002]\'\nchemlab call {i} range.select --index 3\nchemlab call {i} filter.set --time_constant_s 5'.format(i=NC),
     'keys': touches('screen', (741, 302), (18, 228), (400, 302), (18, 188), (700, 270), (300, 390), (300, 450), (300, 450), (300, 450),
                     (700, 450), (18, 268), (700, 270), (300, 330), (700, 450))},
    # ---------------------------------------------------------------- Ultrapyc 5000 (operating_manual__ultrapyc_5000)
    {'id': 'h_ultrapyc_lab2_psig_n2_30c', 'inst': UP, 'kind': 'change settings', 'tier': 2,
     'evidence': 'Ultrapyc reference guide (menu survey: Settings > Units, Gas, User ID, Reports: User ID, Pressure units, Gas type, OK; '
                 'Settings > Temperature, OK)',
     'instruction': 'Configure the Anton Paar Ultrapyc 5000 (antonpaar_ultrapyc5000) for nitrogen runs: user ID "LAB2", pressure unit psig, '
                    'gas type "Nitrogen", and a cell temperature of 30 °C.',
     'goal': [['eq', 'device.settings/user_id', 'LAB2', {'name': 'user ID LAB2'}],
              ['eq', 'device.settings/pressure_unit', 'psig', {'name': 'psig'}],
              ['eq', 'device.settings/gas_name', 'Nitrogen', {'name': 'gas Nitrogen'}],
              ['near', 'thermal.target_k', 303.15, 0.01, {'name': 'temperature 30 °C'}]],
     'l1': 'chemlab call {i} settings.configure --settings \'{{"user_id": "LAB2", "pressure_unit": "psig", "gas_name": "Nitrogen"}}\'\nchemlab call {i} thermal.set_temperature --temperature_k 303.15'.format(i=UP),
     'keys': touches('screen', (400, 452), (16, 110), (16, 70), (36, 372), (691, 372), (109, 372), (339, 444), (31, 444), (109, 300), (766, 444),
                     (16, 110), (400, 258), (16, 150), (763, 300), (36, 372), (400, 444), (36, 372), (545, 300), (327, 300), (254, 300),
                     (618, 300), (400, 372), (181, 300), (400, 444), (769, 444), (720, 452), (400, 452), (16, 70), (16, 70), (700, 270),
                     (500, 390), (300, 450), (700, 450), (720, 452))},
    # ---------------------------------------------------------------- SMU panel (operating_manual__keithley_2450 / QuadPro)
    {'id': 'h_quadpro_simv_100ua_2v_200mv', 'inst': SG, 'kind': 'change settings', 'tier': 2,
     'evidence': 'SMU reference manual p.125-126 (FUNCTION: source current / measure voltage; Source and Limit with the keypad; measure range; '
                 'OUTPUT ON; TERMINALS front / rear)',
     'instruction': 'On the source-measure unit of the Signatone QuadPro station (signatone_quadpro2), use the rear terminals, set the '
                    'function to source current / measure voltage with a source level of 100 µA, a voltage limit of 2 V and a fixed '
                    'measure range of 200 mV, then switch the output on.',
     'goal': [['true', 'smu.state/output', {'name': 'output on'}],
              ['eq', 'smu.settings/function', 'SIMV', {'name': 'source I, measure V'}],
              ['near', 'smu.settings/src/source.level', 1e-4, 1e-10, {'name': 'source 100 µA'}],
              ['near', 'smu.settings/src/source.limit', 2.0, 1e-9, {'name': 'limit 2 V'}],
              ['near', 'smu.settings/meas/measure.range', 0.2, 1e-9, {'name': 'range 200 mV'}],
              ['eq', 'smu.state/terminals', 'rear', {'name': 'rear terminals'}]],
     'l1': 'chemlab call {i} smu.set --setting terminals --value rear\nchemlab call {i} smu.set --setting function --value SIMV\nchemlab call {i} smu.set --setting source.level --value 0.0001\nchemlab call {i} smu.set --setting source.limit --value 2\nchemlab call {i} smu.set --setting measure.range_auto --value false\nchemlab call {i} smu.set --setting measure.range --value 0.2\nchemlab call {i} smu.output --on true'.format(i=SG),
     'keys': ['press terminals_key', 'press function_key'] + touches('smu_screen', (301, 193)) + ['press home_key']
             + touches('smu_screen', (436, 444), (100, 390), (700, 330), (700, 390), (100, 330), (700, 450), (706, 444), (300, 390), (700, 450),
                       (289, 198), (400, 212)) + ['press output_key']},
    # ---------------------------------------------------------------- Opentrons Flex (operating_manual__flex_touchscreen_*)
]
