"""Panel ladder HARD tasks, file 18: IKA RV 10 digital, JASCO P-4200, Agilent 7890B (SSL inlet), Agilent 8697 headspace, BioTek 405 TS
(train split); Lake Shore M91 FastHall (test split).  Long multi-step front-panel procedures from the manuals (menu survey key procedures,
references/manuals/<id>/, PDF pages); format: panel_ladder.py (set 'hard').  Key sequences explored on the panels in the default lab
on the runtimes; the harvested panel tests were the starting point."""
RV = 'ika_rv10_digital_v'
JP = 'jasco_p4200'
G7 = 'agilent_7890b_ssl_fid'
HS = 'agilent_hs8697'
BT = 'biotek_405ts'
LK = 'lakeshore_measurereadym91'
RPM = 0.10471975511965977
ML_MIN = 1e-6 / 60.0
PSI = 6894.757293168


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# number pads (centres of the keys as the panels draw them)
HS_PAD = {'7': (100, 270), '8': (300, 270), '9': (500, 270), '4': (100, 330), '5': (300, 330), '6': (500, 330), '1': (100, 390), '2': (300, 390),
          '3': (500, 390), '0': (300, 450), '.': (500, 450), 'OK': (700, 450), 'Del': (700, 270)}
BT_PAD = {'7': (80, 270), '8': (240, 270), '9': (400, 270), '4': (80, 330), '5': (240, 330), '6': (400, 330), '1': (80, 390), '2': (240, 390),
          '3': (400, 390), '0': (240, 450), '.': (400, 450), 'OK': (560, 450), 'Del': (560, 270)}
LK_PAD = {'7': (100, 270), '8': (300, 270), '9': (500, 270), '4': (100, 330), '5': (300, 330), '6': (500, 330), '1': (100, 390), '2': (300, 390),
          '3': (500, 390), '.': (133, 450), '0': (400, 450), 'OK': (666, 450)}


def typed(display, pad, text):
    return touches(display, *[pad[c] for c in text]) + touches(display, pad['OK'])


TASKS = [
    # ---------------------------------------------------------------- RV 10 digital (operating_manual__rv10_basic_digital_nist)
    {'id': 'h_rv10_interval_20s_timer_10min', 'inst': RV, 'kind': 'timed start', 'tier': 2,
     'evidence': 'RV 10 basic / digital operating instructions p.22 (rotating knob sets the speed; Int key: interval cycle for right-left '
                 'running in seconds, set with the knob, store with Int; Timer key: 1-199 min, store with Timer, starts with the rotation '
                 'drive; in interval mode the speed is limited to 200 rpm)',
     'instruction': 'On the IKA RV 10 digital rotary evaporator drive (ika_rv10_digital_v), prepare a drying run: set the rotation speed '
                    'to 150 rpm, switch on interval operation with a 20 s interval (the flask changes direction every 20 s), set the '
                    'timer to 10 min and start the rotation.',
     'goal': [['near', 'rotation.target_speed_rad_s', 150 * RPM, 0.01, {'name': 'speed 150 rpm'}],
              ['eq', 'interval.setting_s', 20, {'name': 'interval 20 s'}],
              ['near', 'timer.setting_s', 600.0, 0.01, {'name': 'timer 10 min'}],
              ['true', 'rotation.running', {'name': 'rotation running'}]],
     'l1': 'chemlab call {i} rotation.set_speed --speed_rad_s 15.707963\nchemlab call {i} interval.set --interval_s 20\nchemlab call {i} timer.set_duration --duration_s 600\nchemlab call {i} rotation.start'.format(i=RV),
     'keys': ['turn knob 26', 'press key_int', 'turn knob 20', 'press key_int', 'press key_timer', 'turn knob 10', 'press key_timer',
              'press knob']},
    # ---------------------------------------------------------------- P-4200 (operating_manual__p2000_irm_operation_manual)
    {'id': 'h_p4200_specific_rotation_sucrose', 'inst': JP, 'kind': 'edit a method', 'tier': 2,
     'evidence': 'P-2000 iRM operation manual p.15-17 (Parameters icon, page arrows, tap a field: list or number pad, OK) and p.28-29 '
                 '(Data Mode, D.I.T, Cycle Times; Path Length, Concentration; Sample name); the P-4200 screens follow it',
     'instruction': 'On the JASCO P-4200 polarimeter (jasco_p4200), set the measurement parameters for a sucrose sample: data mode '
                    'specific optical rotation, a digital integration time (D.I.T.) of 2 s, 3 cycles, a 50 mm cell, a concentration of '
                    '10 w/v% and the sample name "Sucrose 1"; confirm with OK.',
     'goal': [['eq', 'device.settings/params/data_mode', 'specific_rotation', {'name': 'data mode Specific O.R.'}],
              ['eq', 'device.settings/method/integration_s', 2, {'name': 'D.I.T. 2 s'}],
              ['eq', 'device.settings/method/repeats', 3, {'name': '3 cycles'}],
              ['near', 'device.settings/params/path_m', 0.05, 1e-9, {'name': 'path length 50 mm'}],
              ['near', 'device.settings/params/concentration_kg_m3', 100.0, 1e-6, {'name': 'concentration 10 w/v%'}],
              ['eq', 'device.settings/params/sample_name', 'Sucrose 1', {'name': 'sample name'}],
              ['true', 'method.configured', {'name': 'parameters confirmed'}]],
     'l1': 'chemlab call {i} method.configure --lamp Na --wavelength_m 5.89e-07 --integration_s 2 --repeats 3 --declared_concentration_kg_m3 100 --declared_path_m 0.05\nchemlab call {i} device.parameters --settings \'{{"data_mode": "specific_rotation", "path_m": 0.05, "concentration_kg_m3": 100, "sample_name": "Sucrose 1"}}\''.format(i=JP),
     'keys': touches('screen', (136, 91), (286, 454), (16, 68), (400, 170), (16, 112), (700, 330), (300, 390), (700, 450), (16, 156),
                     (700, 330), (500, 390), (700, 450), (80, 454), (16, 112), (700, 330), (100, 390), (300, 450), (700, 450), (16, 68),
                     (700, 330), (300, 330), (300, 450), (700, 450), (200, 454), (16, 68), (763, 372), (181, 372), (36, 372), (472, 300),
                     (199, 444), (254, 300), (618, 300), (181, 372), (181, 300), (628, 444), (28, 444), (36, 300), (763, 444), (640, 454))},
    # ---------------------------------------------------------------- 7890B SSL inlet (operating_manual__7890b_operation_manual)
    {'id': 'h_7890b_pulsed_splitless_gas_saver', 'inst': G7, 'kind': 'edit a method', 'tier': 2,
     'evidence': '7890B operation manual p.25 (component key, scroll, type the value, Enter), p.28 ([Mode/Type] of the split/splitless '
                 'inlet: split, splitless, pulsed split, pulsed splitless), p.24 (gas saver)',
     'instruction': 'On the Agilent 7890B GC (agilent_7890b_ssl_fid), set the front split/splitless inlet to pulsed splitless with an '
                    'injection pulse of 30 psi for 0.75 min, a purge flow of 60 mL/min to the split vent at 1 min, and switch the gas '
                    'saver on at 25 mL/min after 3 min.',
     'goal': [['eq', 'inlet.method/mode', 'pulsed_splitless', {'name': 'pulsed splitless'}],
              ['near', 'inlet.method/pulse_pressure', 30 * PSI, 1.0, {'name': 'pulse 30 psi'}],
              ['near', 'inlet.method/pulse_time_s', 45.0, 0.01, {'name': 'pulse 0.75 min'}],
              ['near', 'inlet.method/purge_flow', 60 * ML_MIN, 1e-10, {'name': 'purge 60 mL/min'}],
              ['near', 'inlet.method/purge_time_s', 60.0, 0.01, {'name': 'purge at 1 min'}],
              ['true', 'inlet.method/gas_saver', {'name': 'gas saver on'}],
              ['near', 'inlet.method/saver_flow', 25 * ML_MIN, 1e-10, {'name': 'saver 25 mL/min'}],
              ['near', 'inlet.method/saver_time_s', 180.0, 0.01, {'name': 'saver after 3 min'}]],
     'l1': 'chemlab call {i} inlet.configure --mode pulsed_splitless --pulse_pressure_pa 206842.7188 --pulse_time_s 45 --purge_flow_m3_s 1e-06 --purge_time_s 60 --gas_saver true --saver_flow_m3_s 4.1666667e-07 --saver_time_s 180'.format(i=G7),
     'keys': ['press key_front_inlet', 'press key_mode_type', 'press key_down', 'press key_down', 'press key_down', 'press key_enter',
              'press key_down', 'press key_down', 'press key_down', 'press key_3', 'press key_0', 'press key_enter',
              'press key_down', 'press key_0', 'press key_dot', 'press key_7', 'press key_5', 'press key_enter',
              'press key_down', 'press key_6', 'press key_0', 'press key_enter',
              'press key_down', 'press key_1', 'press key_enter',
              'press key_down', 'press key_down', 'press key_down', 'press key_on',
              'press key_down', 'press key_2', 'press key_5', 'press key_enter',
              'press key_down', 'press key_3', 'press key_enter']},
    # ---------------------------------------------------------------- 8697 headspace (operating_manual__8697_headspace_operation)
    {'id': 'h_hs8697_concentrated_constant_volume', 'inst': HS, 'kind': 'edit a method', 'tier': 2,
     'evidence': '8697 headspace operation manual p.82 (Method > Headspace temperatures: oven, loop, transfer line), p.43 (Vial Fill Mode '
                 'Constant Volume, Fill Volume), p.44 and p.51 (Extraction mode Concentrated, Number of extractions)',
     'instruction': 'In the headspace method of the Agilent 8697 sampler (agilent_hs8697, GC touchscreen), set the oven to 70 °C, the loop '
                    'to 70 °C and the transfer line to 85 °C, a vial equilibration of 20 min, the vial fill mode Constant Volume with a '
                    'fill volume of 1.5 mL, and concentrated extraction with 3 extractions per vial.',
     'goal': [['near', 'thermal.oven.setpoint_k', 343.15, 0.01, {'name': 'oven 70 °C'}],
              ['near', 'thermal.loop_valve.setpoint_k', 343.15, 0.01, {'name': 'loop 70 °C'}],
              ['near', 'thermal.transfer_line.setpoint_k', 358.15, 0.01, {'name': 'transfer line 85 °C'}],
              ['near', 'method.equilibration_time_s', 1200.0, 0.01, {'name': 'equilibration 20 min'}],
              ['eq', 'hs.method/fill_mode', 'Constant Volume', {'name': 'fill mode Constant Volume'}],
              ['near', 'hs.method/fill_volume_m3', 1.5e-6, 1e-12, {'name': 'fill volume 1.5 mL'}],
              ['eq', 'hs.method/extraction_mode', 'Concentrated', {'name': 'concentrated extraction'}],
              ['eq', 'hs.method/extractions', 3, {'name': '3 extractions'}]],
     'l1': 'chemlab call {i} thermal.set_temperature --zone oven --temperature_K 343.15\nchemlab call {i} thermal.set_temperature --zone loop_valve --temperature_K 343.15\nchemlab call {i} thermal.set_temperature --zone transfer_line --temperature_K 358.15\nchemlab call {i} method.set_equilibration_time --duration_s 1200\nchemlab call {i} hs.method.configure --settings \'{{"fill_mode": "Constant Volume", "fill_volume_m3": 1.5e-06, "extraction_mode": "Concentrated", "extractions": 3}}\''.format(i=HS),
     'keys': touches('gc_touch', (114, 20), (164, 180)) + typed('gc_touch', HS_PAD, '70')
             + touches('gc_touch', (164, 260)) + typed('gc_touch', HS_PAD, '70')
             + touches('gc_touch', (164, 340)) + typed('gc_touch', HS_PAD, '85')
             + ['touch gc_touch 164 405 --to 164 85'] + touches('gc_touch', (164, 100)) + typed('gc_touch', HS_PAD, '20')
             + touches('gc_touch', (164, 380), (400, 280))
             + ['touch gc_touch 164 405 --to 164 85'] + touches('gc_touch', (164, 100)) + typed('gc_touch', HS_PAD, '1.5')
             + touches('gc_touch', (164, 300), (400, 280), (164, 340), HS_PAD['Del']) + typed('gc_touch', HS_PAD, '3')},
    # ---------------------------------------------------------------- 405 TS (operating_manual__405ts_getting_started_guide)
    {'id': 'h_405ts_prime_c_autoprime', 'inst': BT, 'kind': 'maintenance routine', 'tier': 2,
     'evidence': '405 TS getting started guide p.40 (Quick > Prime: buffer, volume, flow rate, Start) and p.72-73 (Instrument > AutoPrime: '
                 'On, idle interval, submerge duration, rate, volume, buffer valve)',
     'instruction': 'On the BioTek 405 TS washer (biotek_405ts), prime the manifold from buffer bottle C with 120 mL (Quick Prime, flow '
                    'rate 9), and when it has finished, switch AutoPrime on so that the washer primes 80 mL of buffer C after every '
                    '120 min of idle time.',
     'goal': [['ne', 'result.last_record_id', None, {'name': 'prime finished'}],
              ['near', 'buffer.c.volume_m3', 0.004 - 120e-6, 1e-7, {'name': '120 mL of buffer C used'}],
              ['true', 'autoprime.settings/enabled', {'name': 'AutoPrime on'}],
              ['eq', 'autoprime.settings/interval_min', 120, {'name': 'every 120 min'}],
              ['near', 'autoprime.settings/volume_m3', 80e-6, 1e-9, {'name': 'AutoPrime 80 mL'}],
              ['eq', 'autoprime.settings/buffer', 'C', {'name': 'AutoPrime buffer C'}]],
     'l1': 'chemlab call {i} prime.run --buffer C --volume_m3 0.00012 --rate 9\nchemlab wait 15\nchemlab call {i} autoprime.configure --enabled true --interval_min 120 --submerge_min 0 --rate 9 --volume_m3 8e-05 --buffer C'.format(i=BT),
     'keys': touches('screen', (542, 70), (320, 72), (14, 64), (320, 255), (14, 104), BT_PAD['Del']) + typed('screen', BT_PAD, '120')
             + touches('screen', (320, 456)) + ['wait 10'] + touches('screen', (320, 456), (542, 322), (400, 456), (14, 64), (320, 255),
                                                                     (14, 104)) + typed('screen', BT_PAD, '120')
             + touches('screen', (14, 224)) + typed('screen', BT_PAD, '80') + touches('screen', (14, 264), (320, 255))},
    # ---------------------------------------------------------------- M91 FastHall (operating_manual__m91_fasthall_users_manual)
]
