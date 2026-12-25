"""Panel ladder tasks, batch 14: IKA ElectraSyn 2.0, IKA RV 10 digital V, Inert PureLab HE 2GB glovebox.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
ES = 'ika_electrasyn2'
RV = 'ika_rv10_digital_v'
HE = 'inert_purelab_he_2gb'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# HMI login with the user code 7990 of the manual (Login Logout, Login User, 7 9 9 0, Enter, Main Screen)
HE_LOGIN = touches('screen', (731, 443), (260, 225), (100, 270), (500, 270), (500, 270), (100, 450), (700, 450), (715, 439))

TASKS = [
    # ---------------------------------------------------------------- ElectraSyn 2.0 (operating_manual__electrasyn2_operating_instructions_en_062018)
    {'id': 'electrasyn_cv_parameters', 'inst': ES, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__electrasyn2_operating_instructions_en_062018 (survey "run a cyclic voltammetry measurement": CV button, parameters with the knob)',
     'instruction': 'On the IKA ElectraSyn 2.0 (ika_electrasyn2), set the cyclic-voltammetry parameters: upper potential 1.70 V and sweep rate 300 mV/s '
                    '(keep the others). Do not start the measurement.',
     'goal': [['near', 'cv.parameters/upper_v', 1.7, 1e-6, {'name': 'upper 1.70 V'}], ['near', 'cv.parameters/sweep_v_s', 0.3, 1e-6, {'name': 'sweep 300 mV/s'}],
              ['near', 'cv.parameters/lower_v', -1.0, 1e-6, {'name': 'lower potential kept'}]],
     'l1': 'chemlab call %s cv.configure --segments 3 --initial_v 0 --direction rising --upper_v 1.7 --lower_v -1.0 --final_v -0.1 --sweep_v_s 0.3' % ES,
     'keys': ['press key_cv', 'turn knob 3', 'press knob', 'turn knob 20', 'press knob', 'turn knob 3', 'press knob', 'turn knob -10', 'press knob']},
    {'id': 'electrasyn_lock', 'inst': ES, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__electrasyn2_operating_instructions_en_062018 p.6-7 (press the Lock button: all operation elements locked)',
     'instruction': 'Lock the controls of the IKA ElectraSyn 2.0 (ika_electrasyn2).',
     'goal': [['true', 'controls.locked', {'name': 'controls locked'}]],
     'l1': 'chemlab call %s lock.set --locked true' % ES,
     'keys': ['press key_lock']},
    # ---------------------------------------------------------------- RV 10 digital V (operating_manual__rv10_basic_digital_nist)
    {'id': 'rv10_rotate_120', 'inst': RV, 'kind': 'start a run', 'tier': 1,
     'evidence': 'operating_manual__rv10_basic_digital_nist p.22 (turn the knob to 120 rpm, press the knob to start rotation)',
     'instruction': 'Start the rotation of the IKA RV 10 rotary evaporator (ika_rv10_digital_v) at 120 rpm.',
     'goal': [['near', 'rotation.target_speed_rad_s', 12.566, 0.06, {'name': '120 rpm'}], ['true', 'rotation.running', {'name': 'rotating'}]],
     'l1': 'chemlab call %s rotation.set_speed --speed_rad_s 12.566370614359172\nchemlab call %s rotation.start' % (RV, RV),
     'keys': ['turn knob 20', 'press knob']},
    {'id': 'rv10_timer_30', 'inst': RV, 'kind': 'set a value', 'tier': 1,
     'evidence': 'operating_manual__rv10_basic_digital_nist p.22 (press Timer, turn the knob to 30, press Timer again to save)',
     'instruction': 'Set the timer of the IKA RV 10 rotary evaporator (ika_rv10_digital_v) to 30 min.',
     'goal': [['near', 'timer.setting_s', 1800.0, 0.01, {'name': 'timer 30 min'}]],
     'l1': 'chemlab call %s timer.set_duration --duration_s 1800' % RV,
     'keys': ['press key_timer', 'turn knob 30', 'press key_timer']},
    # ---------------------------------------------------------------- PureLab HE (operating_manual__purelab_he_itinc_2006_nist)
    {'id': 'purelab_he_start_circulation', 'inst': HE, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__purelab_he_itinc_2006_nist p.18-19, p.25 (log in with 7990), p.22-23 (press Blower START on the main screen)',
     'instruction': 'Log in to the HMI of the Inert PureLab HE glovebox (inert_purelab_he_2gb) with the user code 7990 and start the gas circulation (blower).',
     'goal': [['true', 'purification.enabled', {'name': 'circulation on'}], ['ge', 'blower.state/speed_pct', 1.0, {'name': 'blower running'}]],
     'l1': 'chemlab call %s hmi.login --code 7990\nchemlab call %s purification.set --enabled true' % (HE, HE),
     'keys': HE_LOGIN + ['touch screen 630 327']},
    {'id': 'purelab_he_timed_purge_2min', 'inst': HE, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__purelab_he_itinc_2006_nist p.32 (Purge Control: set the timed purge duration, press Timed Purge START)',
     'instruction': 'Log in to the HMI of the Inert PureLab HE glovebox (inert_purelab_he_2gb) with the user code 7990 and run a timed purge of 2 minutes.',
     'goal': [['true', 'purge.control/timed_active', {'name': 'timed purge running'}], ['near', 'purge.control/timed_min', 2.0, 1e-6, {'name': 'duration 2 min'}]],
     'l1': 'chemlab call %s hmi.login --code 7990\nchemlab call %s purge.configure --timed_min 2\nchemlab call %s purge.control --action timed_start' % (HE, HE, HE),
     'keys': HE_LOGIN + touches('screen', (332, 443), (465, 143), (300, 390), (700, 450), (465, 189))},
]
