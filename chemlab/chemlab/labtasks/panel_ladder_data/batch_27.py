"""Panel ladder tasks, batch 27: Signatone QuadPro2 (Keithley 2450 SMU panel), Sonics VCX 750, Syrris Asia Discovery, Syrris Asia FLLEX.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
SG = 'signatone_quadpro2'
SO = 'sonics_vcx750'
AD = 'syrris_asiadiscovery'
AF = 'syrris_asiafllex'

TASKS = [
    # ---------------------------------------------------------------- QuadPro2 / 2450 (communication_manual__keithley_2450_reference_manual_2450-901-01d)
    {'id': 'quadpro2_4wire_sense', 'inst': SG, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'communication_manual__keithley_2450_reference_manual_2450-901-01d p.53 (MENU > Measure Settings > Sense: 4-wire)',
     'instruction': 'On the SMU front panel of the Signatone QuadPro2 station (signatone_quadpro2), set the measurement sense to 4-wire.',
     'goal': [['eq', 'smu.settings/meas/measure.sense', '4W', {'name': '4-wire sense'}]],
     'l1': 'chemlab call %s smu.set --setting measure.sense --value 4W' % SG,
     'keys': ['press menu_key', 'touch smu_screen 199 169', 'touch smu_screen 400 112', 'touch smu_screen 400 260']},
    {'id': 'quadpro2_digits_6_5', 'inst': SG, 'kind': 'set a value', 'tier': 2,
     'evidence': 'communication_manual__keithley_2450_reference_manual_2450-901-01d p.70 (swipe to the SETTINGS screen, Display Digits, select)',
     'instruction': 'Set the display resolution of the SMU of the Signatone QuadPro2 station (signatone_quadpro2) to 6½ digits.',
     'goal': [['eq', 'smu.display/digits', '6.5', {'name': '6.5 digits'}]],
     'l1': 'chemlab call %s smu.set --setting measure.digits --value 6' % SG,
     'keys': ['touch smu_screen 600 350 --to 200 350', 'touch smu_screen 504 350', 'touch smu_screen 400 308']},
    # ---------------------------------------------------------------- VCX 750 (operating_manual__vcx750_vcx500_instructions_2-23)
    {'id': 'vcx750_amp40_30min', 'inst': SO, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__vcx750_vcx500_instructions_2-23 p.17 (AMPL, type 40, ENTER; TIMER, type 0 30 00, ENTER)',
     'instruction': 'Program the Sonics VCX 750 ultrasonic processor (sonics_vcx750): amplitude 40 % and a processing time of 30 min (do not start).',
     'goal': [['eq', 'method.parameters/amplitude_percent', 40, {'name': 'amplitude 40 %'}], ['eq', 'method.parameters/duration_s', 1800, {'name': 'time 30 min'}]],
     'l1': 'chemlab call %s method.set_parameter --parameter amplitude_percent --value 40\nchemlab call %s method.set_parameter --parameter duration_s --value 1800' % (SO, SO),
     'keys': ['press key_ampl', 'press key_4', 'press key_0', 'press key_enter', 'press key_timer', 'press key_0', 'press key_3', 'press key_0', 'press key_0',
              'press key_0', 'press key_enter']},
    {'id': 'vcx750_pulse_10_10', 'inst': SO, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__vcx750_vcx500_instructions_2-23 p.17-18 (PULSE, type 10, ENTER, type 10, ENTER, ENTER: "Pulse 10 10")',
     'instruction': 'Set the pulse mode of the Sonics VCX 750 ultrasonic processor (sonics_vcx750) to 10 s on / 10 s off.',
     'goal': [['eq', 'method.parameters/pulse_on_s', 10, {'name': 'pulse on 10 s'}], ['eq', 'method.parameters/pulse_off_s', 10, {'name': 'pulse off 10 s'}]],
     'l1': 'chemlab call %s method.set_parameter --parameter pulse_on_s --value 10\nchemlab call %s method.set_parameter --parameter pulse_off_s --value 10' % (SO, SO),
     'keys': ['press key_pulser', 'press key_1', 'press key_0', 'press key_enter', 'press key_1', 'press key_0', 'press key_enter', 'press key_enter']},
    # ---------------------------------------------------------------- Asia Discovery (operating_manual__asia_syringe_pump_manual_v1p7, chip climate controller)
    {'id': 'asia_p1_100ul', 'inst': AD, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__asia_syringe_pump_manual_v1p7 (survey "set a pump flow rate": twist the knob to P1, push, turn to the value, push)',
     'instruction': 'Start syringe pump channel P1 of the Syrris Asia (syrris_asiadiscovery) at 100 µL/min.',
     'goal': [['near', 'pump.flow_set_m3_s/0', 1.6667e-09, 1e-12, {'name': 'P1 100 µL/min'}], ['near', 'pump.flow_set_m3_s/1', 0.0, 1e-15, {'name': 'P2 idle'}]],
     'l1': 'chemlab call %s pump.set_flow --channel P1 --flow_m3_s 1.6666666666666667e-09\nchemlab wait 3' % AD,
     'keys': ['turn pump_knob -10', 'turn pump_knob 1', 'press pump_knob', 'turn pump_knob 500', 'press pump_knob', 'wait 3']},
    {'id': 'asia_chip_40c', 'inst': AD, 'kind': 'set a value', 'tier': 1,
     'evidence': 'operating_manual__asia_chip_climate_controller_manual_v1p4 p.21 (push the knob, turn to the temperature, push within 5 s)',
     'instruction': 'Set the chip temperature of the Syrris Asia chip climate controller (syrris_asiadiscovery) to 40 °C.',
     'goal': [['near', 'temperature.target_k', 313.15, 0.01, {'name': 'chip 40 °C'}]],
     'l1': 'chemlab call %s temperature.set --target_k 313.15\nchemlab call %s temperature.enable --enabled true' % (AD, AD),
     'keys': ['press climate_knob', 'turn climate_knob 15', 'press climate_knob']},
    # ---------------------------------------------------------------- Asia FLLEX (operating_manual__asia_fllex_manual_v1p3)
    {'id': 'fllex_main_5bar', 'inst': AF, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__asia_fllex_manual_v1p3 (survey "set the main pressure": one click CW (Set LED), turn to Main Pressure, push, turn, push)',
     'instruction': 'Set the main (back) pressure of the Syrris Asia FLLEX separator (syrris_asiafllex) to 5.0 bar.',
     'goal': [['near', 'pressure.bpr_target_pa', 500000.0, 1.0, {'name': 'main pressure 5.0 bar'}]],
     'l1': 'chemlab call %s pressure.setpoint --setpoint main --value_pa 500000' % AF,
     'keys': ['turn knob 1', 'turn knob 1', 'press knob', 'turn knob 30', 'press knob']},
    {'id': 'fllex_cmp_220', 'inst': AF, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__asia_fllex_manual_v1p3 (survey "set the cross membrane pressure": Set LED, CMP LED, push, turn to the mbar value, push)',
     'instruction': 'Set the cross-membrane pressure (CMP) of the Syrris Asia FLLEX separator (syrris_asiafllex) to 220 mbar.',
     'goal': [['near', 'pressure.cmp_target_pa', 22000.0, 1.0, {'name': 'CMP 220 mbar'}]],
     'l1': 'chemlab call %s pressure.setpoint --setpoint cmp --value_pa 22000' % AF,
     'keys': ['turn knob 1', 'turn knob 1', 'turn knob 1', 'press knob', 'turn knob 15', 'press knob']},
]
