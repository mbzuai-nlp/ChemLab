"""Panel ladder HARD tasks, file 06: Sonics VCX 750, Syrris Asia (pumps, injector), Cytiva NanoAssemblr Ignite (train-split
instruments).  Long multi-step front-panel procedures from the manuals (menu survey key procedures, references/manuals/<id>/, PDF
pages); format: panel_ladder.py (set 'hard')."""
VC = 'sonics_vcx750'
AD = 'syrris_asiadiscovery'
NA = 'cytiva_nanoassemblrignite'

VC_PROBE_IN = [{'agent_call': 'mount.set_immersion', 'args': {'fraction': 0.5}}, {'advance': 5}]
NA_CLOSED = [{'agent_call': 'block.set', 'args': {'opened': False}}, {'agent_call': 'lid.set', 'args': {'opened': False}}]
NA_PARAMS = {'syringe_l': 'BD10', 'syringe_c': 'BD3', 'syringe_r': 'BD1', 'flow_ratio': 3.0, 'total_volume_ml': 2.0,
             'total_flow_ml_min': 4.0, 'dilution_ratio': 1.0, 'start_waste_ml': 0.2, 'end_waste_ml': 0.05}

TASKS = [
    # ---------------------------------------------------------------- VCX 750 (operating_manual__vcx750_vcx500_instructions_2-23)
    {'id': 'h_vcx750_job4_60pct_15min_pulse', 'inst': VC, 'kind': 'create a program', 'tier': 2, 'world': VC_PROBE_IN,
     'evidence': 'manual p.16-18 (AMPL: type the amplitude, ENTER; TIMER: type h:mm:ss, ENTER; PULSE: type the on and the off time, ENTER after '
                 'each, ENTER), p.20 (SAVE shows *RECALL JOB, SAVE again *SAVE JOB, ENTER/REVIEW, type the job number, ENTER/REVIEW)',
     'instruction': 'On the Sonics VCX 750 ultrasonic processor (sonics_vcx750), set amplitude 60 %, a processing time of 15 min and pulsed '
                    'operation 5 s on / 15 s off, and save these settings as job 4 (do not start sonication).',
     'goal': [['eq', 'program.slots/4/amplitude_percent', 60, {'name': 'job 4 stored at 60 %'}],
              ['eq', 'program.slots/4/duration_s', 900, {'name': 'job 4: 15 min'}],
              ['eq', 'program.slots/4/pulse_on_s', 5, {'name': 'job 4: pulse on 5 s'}],
              ['eq', 'program.slots/4/pulse_off_s', 15, {'name': 'job 4: pulse off 15 s'}],
              ['never', [['eq', 'cycle.phase', 'running']], {'name': 'not sonicated'}]],
     'l1': 'chemlab call %s method.configure --amplitude_fraction 0.6 --duration_s 900 --pulse_enabled true --pulse_on_s 5 --pulse_off_s 15 '
           '--energy_endpoint_J 0 --probe "630-0220"\nchemlab call %s program.save --slot 4' % (VC, VC),
     'keys': ['press key_ampl', 'press key_6', 'press key_0', 'press key_enter', 'press key_timer', 'press key_0', 'press key_1', 'press key_5',
              'press key_0', 'press key_0', 'press key_enter', 'press key_pulser', 'press key_5', 'press key_enter', 'press key_1', 'press key_5',
              'press key_enter', 'press key_enter', 'press key_save', 'press key_save', 'press key_enter', 'press key_4', 'press key_enter']},
    # ---------------------------------------------------------------- Asia (operating_manual__asia_syringe_pump_manual_v1p7, ..._reagent_injector_manual_v1p3)
    {'id': 'h_asia_pumps_500ul_inject_both', 'inst': AD, 'kind': 'start a run', 'tier': 2,
     'evidence': 'syringe pump manual p.22-24 (select P1 / P2 on the home screen with the knob, push, turn to the flow rate - fine then coarse '
                 'steps -, push to start pumping), reagent injector manual p.11 and p.16-17 (both valves show F; turn the knob until the '
                 'required active LEDs are lit, push to switch them to I)',
     'instruction': 'On the Syrris Asia flow system (syrris_asiadiscovery), pump both channels P1 and P2 at 500 µl/min, then inject both '
                    'reagent loops into the streams (both injector valves to "I").',
     'goal': [['eq', 'injector.positions', ['inject', 'inject'], {'name': 'both loops injecting'}],
              ['near', 'pump.channels/0/flow_m3_s', 8.333333e-9, 1e-12, {'name': 'P1 500 µl/min'}],
              ['near', 'pump.channels/1/flow_m3_s', 8.333333e-9, 1e-12, {'name': 'P2 500 µl/min'}],
              ['eq', 'pump.channels/0/drive', 'pumping', {'name': 'P1 pumping'}],
              ['eq', 'pump.channels/1/drive', 'pumping', {'name': 'P2 pumping'}]],
     'l1': 'chemlab call {i} pump.set_flow --channel P1 --flow_m3_s 8.333333e-9\nchemlab call {i} pump.set_flow --channel P2 --flow_m3_s 8.333333e-9\n'
           'chemlab call {i} injector.set_valve --valve left --position inject\nchemlab call {i} injector.set_valve --valve right --position inject'.format(i=AD),
     'keys': ['turn pump_knob -10', 'turn pump_knob 1', 'press pump_knob --hold 0.1', 'turn pump_knob 900', 'press pump_knob --hold 0.1',
              'turn pump_knob -10', 'turn pump_knob 4', 'press pump_knob --hold 0.1', 'turn pump_knob 900', 'press pump_knob --hold 0.1',
              'turn injector_knob 2', 'press injector_knob --hold 0.1']},
    # ---------------------------------------------------------------- Ignite (operating_manual__nanoassemblr_ignite_operating_instructions)
    {'id': 'h_ignite_quick_run_complete', 'inst': NA, 'kind': 'start a run', 'tier': 2, 'world': NA_CLOSED,
     'evidence': 'manual p.88-89 (Main > Quick Run: syringes, mixing and waste parameters, fix red validation errors, Next to the formulation '
                 'screen), p.101-102 (check START is green, tap START, watch the status Working / Completed and the progress bar)',
     'instruction': 'On the NanoAssemblr Ignite (cytiva_nanoassemblrignite) run a Quick Run formulation (the cartridge, syringes, lid and '
                    'block are in place): syringes left BD 10 ml, centre BD 3 ml, right BD 1 ml; flow rate ratio 3:1; total volume 2 ml; '
                    'total flow rate 4 ml/min; dilution ratio 1; start waste 0.2 ml; end waste 0.05 ml.  Start it and let it finish.',
     'goal': [['eq', 'term.history/0/result', 'SUCCESS', {'name': 'formulation completed'}],
              ['eq', 'term.history/0/name', 'Quick Run', {'name': 'a Quick Run'}],
              ['eq', 'term.history/0/params/syringe_l', 'BD10', {'name': 'left BD 10 ml'}],
              ['eq', 'term.history/0/params/syringe_c', 'BD3', {'name': 'centre BD 3 ml'}],
              ['eq', 'term.history/0/params/syringe_r', 'BD1', {'name': 'right BD 1 ml'}],
              ['near', 'term.history/0/params/flow_ratio', 3.0, 1e-6, {'name': 'ratio 3:1'}],
              ['near', 'term.history/0/params/total_volume_ml', 2.0, 1e-6, {'name': 'total volume 2 ml'}],
              ['near', 'term.history/0/params/total_flow_ml_min', 4.0, 1e-6, {'name': 'total flow 4 ml/min'}],
              ['near', 'term.history/0/params/start_waste_ml', 0.2, 1e-6, {'name': 'start waste 0.2 ml'}],
              ['near', 'term.history/0/params/end_waste_ml', 0.05, 1e-6, {'name': 'end waste 0.05 ml'}]],
     'l1': 'chemlab call %s run.load --source quick --name "Quick Run" --params \'%s\'\nchemlab call %s acquisition.start\nchemlab wait 60' % (
         NA, __import__('json').dumps(NA_PARAMS), NA),
     'keys': ['switch switch_power I', 'wait 10.5'] + ['touch screen %d %d' % xy for xy in (
         (240, 318), (18, 76), (89, 252), (18, 116), (89, 300), (18, 156), (89, 204), (18, 196), (300, 650), (420, 750), (18, 236), (180, 650),
         (420, 750), (18, 276), (60, 550), (420, 750), (18, 316), (60, 650), (420, 750), (18, 356), (180, 750), (300, 750), (180, 650),
         (420, 750), (18, 396), (180, 750), (300, 750), (180, 750), (180, 550), (420, 750), (360, 768), (144, 768))] + ['wait 60']},
]
