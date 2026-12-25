"""Panel ladder HARD tasks, file 14: Thermo Process 11 extruder, BUCHI Encapsulator B-390, Alicat MC mass flow controller, Azenta a4S
heat sealer, IKA ElectraSyn 2.0 (train-split instruments).  Long multi-step front-panel procedures from the manuals (menu survey key
procedures, references/manuals/<id>/, PDF pages); format: panel_ladder.py (set 'hard').  Key sequences recorded from the instrument's
panel tests and re-checked in the default lab."""
P11 = 'thermo_process11'
EN = 'buchi_encapsulatorb'
AL = 'alicat_mc_1slpm_rev6'
A4 = 'azenta_automated_roll_heat_sealer_a4s'
ES = 'ika_electrasyn2'
RPM = 0.10471975511965977

TASKS = [
    # ---------------------------------------------------------------- Process 11 (operating_manual__process11_user_guide)
    {'id': 'h_process11_recipe_pva_load', 'inst': P11, 'kind': 'create a program', 'tier': 2,
     'evidence': 'user guide (menu survey "create or edit a recipe": Recipe Index, Edit Recipe, Recipe Name, Set Speed and the zone '
                 'temperatures, feed rate, Save Recipe, OK; "load a recipe into the extruder": Menu > RECIPES, recipe number, Write Recipe '
                 'to PLC, YES, close to the Overview)',
     'instruction': 'On the HMI of the Thermo Process 11 twin-screw extruder (thermo_process11), create recipe 3 named "pva": screw speed '
                    '120 rpm, all eight temperature zones (barrel zones and die) at 160 °C, feed rate 0.6 kg/h.  Save it, then load it into '
                    'the extruder (write it to the PLC) and close the recipe page.',
     'goal': [['eq', 'recipe.loaded', 3, {'name': 'recipe 3 loaded'}],
              ['eq', 'recipes/2/name', 'pva', {'name': 'recipe 3 named pva'}],
              ['near', 'recipes/2/speed_rad_s', 120 * RPM, 1e-4, {'name': 'recipe speed 120 rpm'}],
              ['near', 'recipes/2/feed_kg_s', 0.6 / 3600, 1e-9, {'name': 'recipe feed 0.6 kg/h'}],
              ['eq', 'recipes/2/temperatures_k', [433.15] * 8, {'name': 'all recipe zones 160 °C'}],
              ['eq', 'thermal.targets_k', [433.15] * 7, {'name': 'barrel zones set to 160 °C'}],
              ['near', 'die.target_k', 433.15, 0.01, {'name': 'die set to 160 °C'}],
              ['near', 'drive.target_rad_s', 120 * RPM, 1e-4, {'name': 'screw speed set to 120 rpm'}]],
     'l1': 'chemlab call {i} recipe.save --index 3 --name pva --speed_rad_s 12.566371 --temperatures_k \'[433.15, 433.15, 433.15, 433.15, 433.15, '
           '433.15, 433.15, 433.15]\' --alarm_deviation_k \'[15, 15, 15, 15, 15, 15, 15, 15]\' --feed_kg_s 0.000166667\nchemlab call {i} '
           'recipe.write --index 3'.format(i=P11),
     'keys': ["touch hmi 80 42", "touch hmi 400 386", "touch hmi 205 218", "touch hmi 650 428", "touch hmi 30 136", "touch hmi 691 375",
             "touch hmi 277 555", "touch hmi 109 465", "touch hmi 769 555", "touch hmi 30 176", "touch hmi 100 487", "touch hmi 300 487",
             "touch hmi 300 562", "touch hmi 700 562", "touch hmi 30 216", "touch hmi 100 487", "touch hmi 500 412", "touch hmi 300 562",
             "touch hmi 700 562", "touch hmi 30 256", "touch hmi 100 487", "touch hmi 500 412", "touch hmi 300 562", "touch hmi 700 562",
             "touch hmi 30 296", "touch hmi 100 487", "touch hmi 500 412", "touch hmi 300 562", "touch hmi 700 562", "touch hmi 30 336",
             "touch hmi 100 487", "touch hmi 500 412", "touch hmi 300 562", "touch hmi 700 562", "touch hmi 30 376", "touch hmi 100 487",
             "touch hmi 500 412", "touch hmi 300 562", "touch hmi 700 562", "touch hmi 30 416", "touch hmi 100 487", "touch hmi 500 412",
             "touch hmi 300 562", "touch hmi 700 562", "touch hmi 30 456", "touch hmi 100 487", "touch hmi 500 412", "touch hmi 300 562",
             "touch hmi 700 562", "touch hmi 30 471 --to 30 121", "touch hmi 30 136", "touch hmi 100 487", "touch hmi 500 412",
             "touch hmi 300 562", "touch hmi 700 562", "touch hmi 30 121 --to 30 471", "touch hmi 30 471 --to 30 121", "touch hmi 30 471 --to 30 121",
             "touch hmi 30 456", "touch hmi 300 562", "touch hmi 500 562", "touch hmi 500 412", "touch hmi 700 562", "touch hmi 670 208",
             "touch hmi 400 339", "touch hmi 670 336", "touch hmi 140 428", "touch hmi 263 350", "touch hmi 778 70"]},
    # ---------------------------------------------------------------- Encapsulator B-390 (operating_manual__encapsulator_b390_om_11593477)
    {'id': 'h_encapsulator_vibration_amp9_strobe1', 'inst': EN, 'kind': 'change settings', 'tier': 2,
     'evidence': 'operation manual p.33 (More: (+)/(-) amplitude 1-9 and light intensity 1-9, effective immediately; Esc), p.31-32 (vibration '
                 'frequency and the vibration on/off key)',
     'instruction': 'On the BUCHI Encapsulator B-390 (buchi_encapsulatorb), switch the vibration on at 800 Hz with the maximum amplitude 9 '
                    'and turn the strobe light intensity down to 1.',
     'goal': [['true', 'vibration.enabled', {'name': 'vibration on'}],
              ['eq', 'vibration.amplitude', 9, {'name': 'amplitude 9'}],
              ['eq', 'strobe.intensity', 1, {'name': 'strobe intensity 1'}],
              ['near', 'vibration.target_hz', 800.0, 0.5, {'name': '800 Hz'}]],
     'l1': 'chemlab call {i} vibration.set_frequency --frequency_hz 800\nchemlab call {i} vibration.set_amplitude --level 9\n'
           'chemlab call {i} strobe.set_intensity --level 1\nchemlab call {i} vibration.toggle'.format(i=EN),
     'keys': ["touch touch 276 114", "touch touch 242 80", "touch touch 242 80", "touch touch 242 80", "touch touch 242 80", "touch touch 242 80",
             "touch touch 242 80", "touch touch 242 80", "touch touch 242 80", "touch touch 292 150", "touch touch 276 21", "touch touch 203 28",
             "touch touch 40 128", "touch touch 276 21", "touch touch 276 114", "touch touch 242 80", "touch touch 242 80", "touch touch 242 80",
             "touch touch 242 80", "touch touch 292 150", "touch touch 292 150", "touch touch 292 150", "touch touch 292 150",
             "touch touch 292 150", "touch touch 292 150", "touch touch 292 150", "touch touch 292 150", "touch touch 292 150",
             "touch touch 292 150", "touch touch 292 150", "touch touch 292 150", "touch touch 276 21", "touch touch 203 28",
             "touch touch 40 196", "touch touch 30 72"]},
    # ---------------------------------------------------------------- Alicat MC (operating_manual__alicat_mc_fw9v_rev4)
    {'id': 'h_alicat_units_sccm_kpa', 'inst': AL, 'kind': 'change a unit', 'tier': 2,
     'evidence': 'operating manual p.20 and p.27 (MENU > SETUP > Sensor > Engineering Units: choose the parameter, choose the unit, confirm)',
     'instruction': 'On the Alicat MC mass flow controller (alicat_mc_1slpm_rev6), change the engineering units: mass flow in SCCM instead of '
                    'SLPM and pressure in kPa (absolute) instead of PSIA.',
     'goal': [['eq', 'device.settings/units_mass_flow', 'SCCM', {'name': 'mass flow in SCCM'}],
              ['eq', 'device.settings/units_pressure', 'kPaA', {'name': 'pressure in kPaA'}]],
     'l1': None,
     'keys': ["press sk_br --hold 0.1", "press sk_br --hold 0.1", "press sk_bc --hold 0.1", "press sk_tr --hold 0.1", "press sk_br --hold 0.1",
             "press sk_br --hold 0.1", "press sk_br --hold 0.1", "press sk_tr --hold 0.1", "press sk_br --hold 0.1", "press sk_tr --hold 0.1",
             "press sk_tr --hold 0.1", "press sk_br --hold 0.1", "press sk_tr --hold 0.1", "press sk_tr --hold 0.1", "press sk_tr --hold 0.1",
             "press sk_br --hold 0.1", "press sk_bc --hold 0.1"]},
    # ---------------------------------------------------------------- a4S (operating_manual__a4s_user_manual_347598)
    {'id': 'h_a4s_protocol_pcr96', 'inst': A4, 'kind': 'create a program', 'tier': 2,
     'evidence': 'user manual p.38-39 (Protocol, New; touch each column and key in the name, temperature, time and information; Save; security '
                 'level or none, Enter; Select returns to the main screen)',
     'instruction': 'On the Azenta a4S automated roll heat sealer, create a new protocol "PCR96": sealing temperature 168 °C, sealing time '
                    '2.5 s, information "Clear", no security; save it and make it the current protocol.',
     'goal': [['eq', 'protocol.current', 'PCR96', {'name': 'PCR96 current'}],
              ['has', 'protocol.list', {'name': 'PCR96', 'temperature_K': 441.15, 'press_time_s': 2.5, 'information': 'Clear', 'security': 'none'},
               {'name': 'PCR96 stored with 168 °C / 2.5 s / Clear'}]],
     'l1': 'chemlab call %s protocol.save --original_name null --name PCR96 --temperature_K 441.15 --press_time_s 2.5 --information Clear '
           '--security none --password "" --current_password ""\nchemlab call %s protocol.select --name PCR96 --password ""' % (A4, A4),
     'keys': ["touch screen 83 60 --hold 0.1", "touch screen 48 296 --hold 0.1", "touch screen 240 68 --hold 0.1", "touch screen 22 248 --hold 0.1",
             "touch screen 415 200 --hold 0.1", "touch screen 129 296 --hold 0.1", "touch screen 153 200 --hold 0.1", "touch screen 18 296 --hold 0.1",
             "touch screen 371 200 --hold 0.1", "touch screen 240 200 --hold 0.1", "touch screen 460 296 --hold 0.1", "touch screen 240 112 --hold 0.1",
             "touch screen 60 260 --hold 0.1", "touch screen 300 220 --hold 0.1", "touch screen 180 180 --hold 0.1", "touch screen 420 300 --hold 0.1",
             "touch screen 240 156 --hold 0.1", "touch screen 180 260 --hold 0.1", "touch screen 300 300 --hold 0.1", "touch screen 180 220 --hold 0.1",
             "touch screen 420 300 --hold 0.1", "touch screen 240 200 --hold 0.1", "touch screen 22 248 --hold 0.1", "touch screen 129 296 --hold 0.1",
             "touch screen 22 248 --hold 0.1", "touch screen 415 248 --hold 0.1", "touch screen 109 200 --hold 0.1", "touch screen 66 248 --hold 0.1",
             "touch screen 153 200 --hold 0.1", "touch screen 461 296 --hold 0.1", "touch screen 120 296 --hold 0.1", "touch screen 143 232 --hold 0.1",
             "touch screen 336 296 --hold 0.1"]},
    # ---------------------------------------------------------------- ElectraSyn 2.0 (operating_manual__electrasyn2_operating_instructions_en_062018)
    {'id': 'h_electrasyn_cc_15ma_charge_altpol', 'inst': ES, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating instructions p.15 (new experiment: constant voltage or constant current; reference electrode; current; duration by '
                 'total charge, timer or continuous; alternate polarity; save the parameters; start on the edit screen)',
     'instruction': 'On the IKA ElectraSyn 2.0 (ika_electrasyn2), set up and start a new constant-current experiment without a reference '
                    'electrode: 15 mA with a 30 V voltage limit, duration by total charge for 0.1 mmol substrate and 1.0 F/mol, alternating '
                    'polarity every 30 s; save the parameters in memory 1 before starting.',
     'goal': [['eq', 'cycle.phase', 'running', {'name': 'experiment running'}],
              ['near', 'method.current_a', 0.015, 1e-6, {'name': '15 mA'}],
              ['near', 'method.voltage_limit_v', 30.0, 1e-6, {'name': 'voltage limit 30 V'}],
              ['near', 'experiment.settings/substrate_mmol', 0.1, 1e-6, {'name': '0.1 mmol substrate'}],
              ['near', 'experiment.settings/equivalents', 1.0, 1e-6, {'name': '1.0 F/mol'}],
              ['true', 'experiment.settings/alternate_polarity', {'name': 'alternating polarity'}],
              ['near', 'experiment.settings/interval_s', 30.0, 1e-6, {'name': 'every 30 s'}],
              ['near', 'experiment.memory/0/method/current_a', 0.015, 1e-6, {'name': 'saved in memory 1'}]],
     'l1': 'chemlab call {i} method.configure --mode constant_current --current_a 0.015 --cell_voltage_v 4 --voltage_limit_v 30.0 --stop_by '
           'charge --duration_s 360000 --charge_target_c 9.6485\nchemlab call {i} experiment.configure --duration_mode charge --substrate_mmol 0.1 '
           '--equivalents 1.0 --alternate_polarity true --interval_s 30\nchemlab call {i} experiment.save --slot 1\n'
           'chemlab call {i} acquisition.start'.format(i=ES),
     'keys': ["press key_menu --hold 0.1", "press knob --hold 0.1", "press knob --hold 0.1", "press knob --hold 0.1", "turn knob 50",
             "press knob --hold 0.1", "turn knob -2", "press knob --hold 0.1", "turn knob -40", "press knob --hold 0.1", "turn knob -10",
             "press knob --hold 0.1", "turn knob 1", "press knob --hold 0.1", "turn knob -30", "press knob --hold 0.1", "turn knob 1",
             "press knob --hold 0.1", "press knob --hold 0.1"]},
]
