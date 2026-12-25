"""Panel ladder HARD tasks, file 16: JULABO CORIO CD-200F, Bio-Rad PowerPac (Mini-PROTEAN), BUCHI Lyovapor L-250, OHAUS Scout SPX2201,
Inert PureLab HE glovebox (train split); JEOL JSM-IT200, Thermo Dionex Integrion (test split).  Long multi-step front-panel procedures
from the manuals (menu survey key procedures, references/manuals/<id>/, PDF pages); format: panel_ladder.py (set 'hard').  Key
sequences recorded from the instruments' panel tests and re-checked in the default lab."""
JU = 'julabo_corio_cd200f'
MP = 'biorad_miniprotean'
LY = 'buchi_lyovapor_l250_pro'
SX = 'ohaus_spx2201'
HE = 'inert_purelab_he_2gb'
JS = 'jeol_jsmit200'
IG = 'thermo_dionexintegrion'
MP_CELL = [{'agent_call': 'lid.place', 'args': {}}, {'agent_call': 'leads.connect', 'args': {'polarity': 'normal'}}]
# the Tetra cell of the default lab holds the gels and the buffer; the lid is placed and the leads connected before the task (robot skills)
JS_EVACUATED = [{'panel': 'switch main_power START'}, {'advance': 61}, {'panel': 'switch chamber_door open'}, {'advance': 3},
                {'panel': 'turn knob_stage_z 330'}, {'advance': 30}, {'panel': 'switch chamber_door closed'}, {'advance': 3},
                {'panel': 'press button_evac'}, {'advance': 240}]

TASKS = [
    # ---------------------------------------------------------------- CORIO CD-200F (operating_manual__julabo_corio_cd)
    {'id': 'h_julabo_30c_timer_60min_start', 'inst': JU, 'kind': 'timed start', 'tier': 2,
     'evidence': 'operating manual (menu survey "program a 60 min timer": set point with the arrow keys and OK; Down + OK opens the timer '
                 '<t O>, set the minutes, OK; start tempering with OK held; the timer counts down once the set point is reached)',
     'instruction': 'On the JULABO CORIO CD-200F circulator (julabo_corio_cd200f), set the set point to 30.0 °C, program the timer for 60 min '
                    'and start tempering, so that the timer runs for one hour once the bath has reached 30 °C.',
     'goal': [['near', 'timer.duration_s', 3600.0, 0.5, {'name': 'timer 60 min'}],
              ['near', 'thermal.target_k', 303.15, 0.01, {'name': 'set point 30 °C'}],
              ['true', 'circulation.running', {'name': 'tempering started'}],
              ['in', 'timer.phase', ['waiting', 'running'], {'name': 'timer armed'}]],
     'l1': 'chemlab call {i} interface.set_remote --enabled true\nchemlab call {i} thermal.set_temperature --temperature_K 303.15\n'
           'chemlab call {i} timer.set --duration_s 3600\n'
           'chemlab call {i} circulation.set_running --running true'.format(i=JU),
     'keys': ["press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up",
             "press key_up", "press key_up", "press key_up", "press key_ok", "press key_ok", "press key_ok", "wait 2", "press key_ok --with key_down",
             "press key_up --hold 6.4", "press key_ok", "wait 2", "press key_ok --hold 2.0"]},
    {'id': 'h_julabo_cutoff_50_setpoint_45', 'inst': JU, 'kind': 'alarm limits', 'tier': 2,
     'evidence': 'operating manual p.69 (set the high-temperature cut-off with a screwdriver on the adjustable safety thermostat; the display '
                 'shows the set value), survey "set and check the high temperature cut-off"; set point with the arrow keys, OK; start with '
                 'OK held',
     'instruction': 'Prepare the JULABO CORIO CD-200F (julabo_corio_cd200f) for a 45 °C run: set the high-temperature cut-off (safety '
                    'thermostat) to 50 °C, the set point to 45.0 °C, and start tempering.',
     'goal': [['near', 'safety.cutoff_k', 323.15, 0.6, {'name': 'cut-off 50 °C'}],
              ['near', 'thermal.target_k', 318.15, 0.01, {'name': 'set point 45 °C'}],
              ['true', 'circulation.running', {'name': 'tempering started'}]],
     'l1': 'chemlab call {i} safety.set_cutoff --temperature_K 323.15\nchemlab call {i} interface.set_remote --enabled true\n'
           'chemlab call {i} thermal.set_temperature --temperature_K 318.15\n'
           'chemlab call {i} circulation.set_running --running true'.format(i=JU),
     'keys': ["turn cutoff_screw -200", "wait 2", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up",
             "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up",
             "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_up",
             "press key_up", "press key_up", "press key_up", "press key_up", "press key_up", "press key_ok", "press key_ok", "press key_ok",
             "wait 2", "press key_ok --hold 2.0"]},
    # ---------------------------------------------------------------- PowerPac Basic (operating_manual__powerpac_basic)
    {'id': 'h_powerpac_180v_300ma_30min_run', 'inst': MP, 'kind': 'timed start', 'tier': 2, 'world': MP_CELL,
     'evidence': 'PowerPac Basic manual p.10 (switch on: constant voltage, the voltage shown; the constant key toggles V / A; set the voltage, '
                 'the current limit (mA) and the run time (min) with the arrow keys and the display mode key; Run/Pause starts the run)',
     'instruction': 'Run the Mini-PROTEAN gel on the Bio-Rad PowerPac power supply (biorad_miniprotean) at constant voltage: 180 V with a '
                    'current limit of 300 mA for 30 min.  Start the run.',
     'goal': [['near', 'psu.voltage_set_v', 180.0, 0.01, {'name': '180 V'}],
              ['near', 'psu.current_set_a', 0.3, 1e-6, {'name': '300 mA limit'}],
              ['near', 'psu.time_set_s', 1800.0, 0.5, {'name': '30 min'}],
              ['eq', 'psu.state', 'running', {'name': 'run started'}]],
     'l1': 'chemlab call {i} psu.program --constant voltage --voltage_v 180 --current_a 0.3 --time_s 1800 --power_failure_detection false\n'
           'chemlab call {i} psu.start'.format(i=MP),
     'keys': ["press key_constant", "press key_constant", "press key_down --hold 1.51", "press key_down", "press key_down", "press key_down",
             "press key_down", "press key_down", "press key_display_mode", "press key_down --hold 3.11", "press key_down", "press key_down",
             "press key_down", "press key_down", "press key_down", "press key_display_mode", "press key_up --hold 1.71", "press key_up",
             "press key_up", "press key_up", "press key_up", "press key_up", "press key_run_pause"]},
    # ---------------------------------------------------------------- Lyovapor L-250 Pro (operating_manual__lyovapor_l250_pro)
    {'id': 'h_lyovapor_method_vials1', 'inst': LY, 'kind': 'create a program', 'tier': 2,
     'evidence': 'operation manual (menu survey "create and edit a method step": Methods > New, name; Steps: Term, Shelf temperature, the step '
                 'arrows, Pressure zone)',
     'instruction': 'On the BUCHI Lyovapor L-250 Pro freeze dryer (buchi_lyovapor_l250_pro), create a new method "Vials 1": in step 1 (primary '
                    'drying) set the term to 240 min and the shelf temperature to -15 °C; in step 2 (secondary drying) set the pressure zone '
                    'to "Minimum".',
     'goal': [['has', 'methods.list', {'name': 'Vials 1', 'steps': [{'term_min': 240, 'shelf_temperature_k': 258.15},
                                                                    {'pressure_zone': 'Minimum'}]}, {'name': 'method Vials 1 with both steps'}],
              ['eq', 'methods.list/0/name', 'Vials 1', {'name': 'method Vials 1'}],
              ['near', 'methods.list/0/steps/0/term_min', 240, 0.01, {'name': 'step 1 240 min'}],
              ['near', 'methods.list/0/steps/0/shelf_temperature_k', 258.15, 0.01, {'name': 'step 1 -15 °C'}],
              ['eq', 'methods.list/0/steps/1/pressure_zone', 'Minimum', {'name': 'step 2 pressure zone Minimum'}]],
     'l1': None,
     'keys': ["touch screen 332 49", "touch screen 57 452", "touch screen 16 120", "touch screen 400 130", "touch screen 16 130",
             "touch screen 763 300", "touch screen 36 372", "touch screen 277 444", "touch screen 36 372", "touch screen 545 300",
             "touch screen 109 372", "touch screen 691 372", "touch screen 181 372", "touch screen 676 444", "touch screen 31 444",
             "touch screen 36 300", "touch screen 766 444", "touch screen 200 452", "touch screen 400 218", "touch screen 16 194",
             "touch screen 700 270", "touch screen 300 390", "touch screen 100 330", "touch screen 300 450", "touch screen 700 450",
             "touch screen 16 230", "touch screen 700 270", "touch screen 100 450", "touch screen 100 390", "touch screen 300 330",
             "touch screen 700 450", "touch screen 333 452", "touch screen 16 266", "touch screen 400 258"]},
    # ---------------------------------------------------------------- Scout SPX2201 (operating_manual__scout_spx)
    {'id': 'h_spx2201_check_limits_100_120g', 'inst': SX, 'kind': 'alarm limits', 'tier': 2,
     'evidence': 'instruction manual (menu survey "check weighing limits": hold Function to step the application to CHECK, Clear ref, Set Lo '
                 'and Set Hi entered digit by digit with Yes / No)',
     'instruction': 'Set the OHAUS Scout SPX2201 balance (ohaus_spx2201) up for check weighing: switch to the Check weighing application '
                    'with an under limit of 100.0 g and an over limit of 120.0 g.',
     'goal': [['eq', 'app.active', 'check', {'name': 'check weighing application'}],
              ['near', 'app.check/low_kg', 0.1, 1e-7, {'name': 'low limit 100.0 g'}],
              ['near', 'app.check/high_kg', 0.12, 1e-7, {'name': 'high limit 120.0 g'}]],
     'l1': 'chemlab call {i} app.select --app check\nchemlab call {i} check.set_limits --low_kg 0.1 --high_kg 0.12'.format(i=SX),
     'keys': ["press key_zero", "wait 5", "press key_function --hold 2.5", "press key_tare", "press key_function --hold 2.5", "press key_tare",
             "press key_function --hold 2.5", "press key_zero", "press key_zero", "press key_zero", "press key_zero", "press key_print",
             "press key_zero", "press key_zero", "press key_zero", "press key_zero", "press key_zero", "press key_zero", "press key_zero",
             "press key_print", "press key_zero", "press key_print", "press key_print", "press key_zero", "press key_zero", "press key_zero",
             "press key_zero"]},
    {'id': 'h_spx2201_custom_unit', 'inst': SX, 'kind': 'change a unit', 'tier': 2,
     'evidence': 'instruction manual p.15 (Unit menu: Unit C On; conversion factor digit by digit; exponent; least significant digit)',
     'instruction': 'On the OHAUS Scout SPX2201 balance (ohaus_spx2201), define the custom unit C: conversion factor 1.5000000, exponent -1 '
                    '(so 1 g shows as 0.15 C), least significant digit 1, and enable it.',
     'goal': [['near', 'settings/custom_factor', 1.5, 1e-9, {'name': 'factor 1.5'}],
              ['eq', 'settings/custom_exponent', -1, {'name': 'exponent -1'}],
              ['near', 'settings/custom_lsd', 1.0, 1e-9, {'name': 'LSD 1'}],
              ['contains', 'weighing.units_enabled', 'C', {'name': 'unit C enabled'}]],
     'l1': None,
     'keys': ["press key_zero", "wait 5", "press key_tare --hold 2.5", "press key_print", "press key_print", "press key_print",
             "press key_zero", "press key_print", "press key_print", "press key_print", "press key_print", "press key_print",
             "press key_print", "press key_print", "press key_print", "press key_print", "press key_print", "press key_print",
             "press key_print", "press key_print", "press key_print", "press key_print", "press key_zero", "press key_print",
             "press key_zero", "press key_zero", "press key_zero", "press key_print", "press key_print", "press key_print", "press key_print",
             "press key_print", "press key_zero", "press key_zero", "press key_zero", "press key_zero", "press key_zero", "press key_zero",
             "press key_zero", "press key_zero", "press key_print", "press key_print", "press key_print", "press key_print", "press key_print",
             "press key_print", "press key_zero", "press key_zero", "press key_zero", "press key_tare"]},
    # ---------------------------------------------------------------- PureLab HE (operating_manual__purelab_he)
    {'id': 'h_purelab_he_box_window_10_12', 'inst': HE, 'kind': 'alarm limits', 'tier': 2,
     'evidence': 'HMI manual (menu survey "set the working box pressure window": log in, Configuration, maximum and minimum box pressure set '
                 'points in mbar; the box is held between them)',
     'instruction': 'On the HMI of the Inert PureLab HE glovebox (inert_purelab_he_2gb), log in (code 7990) and set the working box pressure '
                    'window to 10 mbar minimum and 12 mbar maximum.',
     'goal': [['near', 'system.config/min_sp_pa', 1000.0, 0.5, {'name': 'minimum 10 mbar'}],
              ['near', 'system.config/max_sp_pa', 1200.0, 0.5, {'name': 'maximum 12 mbar'}],
              ['near', 'pressure.target_gauge_pa', 1100.0, 0.5, {'name': 'box held at 11 mbar (window centre)'}]],
     'l1': 'chemlab call {i} hmi.login --code 7990\nchemlab call {i} config.set --max_sp_pa 1200 --min_sp_pa 1000'.format(i=HE),
     'keys': ["touch screen 731 443", "touch screen 260 225", "touch screen 100 270", "touch screen 500 270", "touch screen 500 270",
             "touch screen 100 450", "touch screen 700 450", "touch screen 715 439", "touch screen 598 443", "touch screen 465 327",
             "touch screen 100 390", "touch screen 300 390", "touch screen 700 450", "touch screen 465 281", "touch screen 100 390",
             "touch screen 100 450", "touch screen 700 450"]},
    # ---------------------------------------------------------------- JSM-IT200 (operating_manual__jsmit300_instructions_manual_mirror)
    # ---------------------------------------------------------------- Integrion (operating_manual__integrion_hpic_operator_manual)
]
