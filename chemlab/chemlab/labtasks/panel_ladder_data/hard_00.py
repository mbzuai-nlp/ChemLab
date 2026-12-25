"""Panel ladder HARD tasks, file 00: Agilent 8890B GC.  Long multi-step front-panel procedures from the instrument's manual (survey
key procedures and the menu tests); format: panel_ladder.py (set 'hard').  Manual: references/manuals/agilent_gc8890b/
operating_manual__8890_8850_gc_operation_manual (PDF pages)."""
GC = 'agilent_gc8890b'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# 8890B touch screen: tabs Method (114,20), Home (32,20); Method pages Inlets (75,66), Oven (75,154); the number pad of a field:
# 7 (100,270) 8 (300,270) 9 (500,270) Del (700,270) / 4 (100,330) 5 (300,330) 6 (500,330) C (700,330) / 1 (100,390) 2 (300,390)
# 3 (500,390) Cancel (700,390) / - (100,450) 0 (300,450). (500,450) OK (700,450); form rows at x 475, y 100 + 40 (n - 1)
TASKS = [
    {'id': 'h_gc8890_oven_two_ramps', 'inst': GC, 'kind': 'edit a method', 'tier': 2,
     'evidence': 'operating manual p.80 (Method > Oven: set the initial oven temperature, ramp temperatures and times), p.90 (multiple-ramp '
                 'temperature program: Rate, Final temperature, Final time per ramp; Rate 0 ends the program)',
     'instruction': 'On the touch screen of the Agilent 8890B GC (agilent_gc8890b), program the oven of the active method: start at 50 °C and '
                    'hold 2 min, then ramp at 15 °C/min to 200 °C (no hold), then at 25 °C/min to 280 °C and hold 3 min. No further ramps.',
     'goal': [['near', 'gc.method/oven/ramp_2_final_K', 553.15, 0.01, {'name': 'second ramp ends at 280 °C'}],
              ['near', 'gc.method/oven/initial_K', 323.15, 0.01, {'name': 'initial 50 °C'}],
              ['near', 'gc.method/oven/initial_time_s', 120.0, 0.01, {'name': 'initial hold 2 min'}],
              ['near', 'gc.method/oven/ramp_1_rate_K_s', 0.25, 1e-4, {'name': 'ramp 1 at 15 °C/min'}],
              ['near', 'gc.method/oven/ramp_1_final_K', 473.15, 0.01, {'name': 'ramp 1 to 200 °C'}],
              ['near', 'gc.method/oven/ramp_1_final_time_s', 0.0, 0.01, {'name': 'no hold after ramp 1'}],
              ['near', 'gc.method/oven/ramp_2_rate_K_s', 0.416667, 1e-4, {'name': 'ramp 2 at 25 °C/min'}],
              ['near', 'gc.method/oven/ramp_2_final_time_s', 180.0, 0.01, {'name': 'final hold 3 min'}],
              ['near', 'gc.method/oven/ramp_3_rate_K_s', 0.0, 1e-9, {'name': 'no third ramp'}],
              ['true', 'gc.method/oven/heater_on', {'name': 'oven heater on'}]],
     'l1': 'chemlab call %s chromatography.set_oven_program --initial_temperature_K 323.15 --initial_hold_s 120 --ramps '
           '\'[{"rate_K_s": 0.25, "final_temperature_K": 473.15, "final_hold_s": 0}, '
           '{"rate_K_s": 0.4166667, "final_temperature_K": 553.15, "final_hold_s": 180}]\'' % GC,
     'keys': touches('touch', (114, 20), (75, 154),
                     (475, 140), (300, 330), (300, 450), (700, 450),               # Oven temperature 50
                     (475, 180), (300, 390), (700, 450),                           # Initial time 2
                     (475, 220), (100, 390), (300, 330), (700, 450),               # Rate 1 15
                     (475, 260), (300, 390), (300, 450), (300, 450), (700, 450),   # Final temperature 1 200
                     (475, 340), (300, 390), (300, 330), (700, 450))               # Rate 2 25
             + ['touch touch 164 405 --to 164 85']                                # scroll the form down
             + touches('touch', (475, 180), (300, 390), (300, 270), (300, 450), (700, 450),   # Final temperature 2 280
                       (475, 220), (500, 390), (700, 450))},                                   # Final time 2 3
    {'id': 'h_gc8890_gas_saver_25', 'inst': GC, 'kind': 'edit a method', 'tier': 2,
     'evidence': 'operating manual p.87 (About gas saver: Method > Inlets, select the Gas saver checkbox, input the setpoint (at least 15 '
                 'mL/min above the column flow) and the time)',
     'instruction': 'On the touch screen of the Agilent 8890B GC (agilent_gc8890b), switch on the gas saver of the front inlet in the active '
                    'method, with a gas saver flow of 25 mL/min that starts 3 min after the injection.',
     'goal': [['true', 'gc.method/inlet/gas_saver', {'name': 'gas saver on'}],
              ['near', 'gc.method/inlet/gas_saver_flow_m3_s', 4.166667e-7, 2e-10, {'name': 'gas saver flow 25 mL/min'}],
              ['near', 'gc.method/inlet/gas_saver_time_s', 180.0, 0.01, {'name': 'gas saver time 3 min'}],
              ['eq', 'gc.method/inlet/mode', 'Split', {'name': 'inlet mode unchanged'}]],
     'l1': 'chemlab call %s method.configure --component inlet --settings \'{"gas_saver": true, "gas_saver_flow_m3_s": 4.166667e-7, '
           '"gas_saver_time_s": 180}\'' % GC,
     'keys': touches('touch', (114, 20), (75, 66), (475, 380), (400, 214)) + ['touch touch 164 405 --to 164 85']
             + touches('touch', (475, 220), (300, 390), (300, 330), (700, 450), (475, 260), (500, 390), (700, 450))},
]
