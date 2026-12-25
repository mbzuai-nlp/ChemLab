"""Panel ladder tasks, batch 09: BUCHI SpeedExtractor E-916, Carbolite TF1 (3016 controller), NanoAssemblr Ignite.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
SX = 'buchi_speedextractore'
CB = 'carbolite_tf1_12_60_300'
NA = 'cytiva_nanoassemblrignite'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


CB_HOT = [{'agent_call': 'thermal.set_temperature', 'args': {'temperature_K': 773.15}}, {'advance': 600}]
NA_RECIPE = {"syringe_l": "BD10", "syringe_c": "BD3", "syringe_r": "BD1", "flow_ratio": 3.0, "total_volume_ml": 2.0, "total_flow_ml_min": 4.0,
             "dilution_ratio": 1.0, "start_waste_ml": 0.2, "end_waste_ml": 0.05}

TASKS = [
    # ---------------------------------------------------------------- SpeedExtractor E-916 (operating_manual__speedextractor_e914_e916_om_093218)
    {'id': 'speedex_occupy_all', 'inst': SX, 'kind': 'set a program', 'tier': 1,
     'evidence': 'operating_manual__speedextractor_e914_e916_om_093218 p.41 (EXTRACTION > OCCUPIED POSITIONS, answer YES to "Occupy all positions?")',
     'instruction': 'Activate all six extraction positions of the BUCHI SpeedExtractor E-916 (buchi_speedextractore).',
     'goal': [['eq', 'positions.active', [True] * 6, {'name': 'all six positions active'}]],
     'l1': 'chemlab call %s positions.set --active \'[true, true, true, true, true, true]\'' % SX,
     'keys': ['press f2', 'press f4', 'press f4']},
    {'id': 'speedex_preheat_off', 'inst': SX, 'kind': 'stop a run', 'tier': 2,
     'evidence': 'operating_manual__speedextractor_e914_e916_om_093218 p.40 (EXTRACTION > PREHEAT: the preheat screen switches the heater on or off)',
     'instruction': 'Switch the preheating of the BUCHI SpeedExtractor E-916 (buchi_speedextractore) off.',
     'goal': [['false', 'thermal.preheat_enabled', {'name': 'preheat off'}]],
     'l1': 'chemlab call %s thermal.preheat --enabled false' % SX,
     'keys': ['press f2', 'press f3', 'press f4', 'press f2']},
    # ---------------------------------------------------------------- Carbolite 3016 controller (operating_manual__carbolite_3016_controller)
    # ---------------------------------------------------------------- NanoAssemblr Ignite (operating_manual__nanoassemblr_ignite_operating_instructions)
    {'id': 'ignite_recipe_lnp_a', 'inst': NA, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__nanoassemblr_ignite_operating_instructions (survey "create or edit a recipe": Main > Recipes, edit a slot, name, '
                 'syringe sizes L/C/R, flow rate ratio, total volume, total flow rate, waste; Save)',
     'instruction': 'On the NanoAssemblr Ignite (cytiva_nanoassemblrignite), store a recipe "LNP A" in recipe slot 3: syringes L BD10, C BD3, R BD1, '
                    'flow rate ratio 3:1, total volume 2 mL, total flow rate 4 mL/min, dilution ratio 1, start waste 0.2 mL, end waste 0.05 mL.',
     'goal': [['eq', 'term.recipes/2/name', 'LNP A', {'name': 'recipe LNP A in slot 3'}], ['eq', 'term.recipes/2/params/syringe_c', 'BD3', {'name': 'C syringe BD3'}],
              ['eq', 'term.recipes/2/params/flow_ratio', 3.0, {'name': 'FRR 3'}], ['eq', 'term.recipes/2/params/total_volume_ml', 2.0, {'name': 'TV 2 mL'}],
              ['eq', 'term.recipes/2/params/total_flow_ml_min', 4.0, {'name': 'TFR 4 mL/min'}]],
     'l1': 'chemlab call %s recipe.save --slot 3 --name "LNP A" --params \'%s\'' % (NA, __import__('json').dumps(NA_RECIPE)),
     'keys': touches('screen', (240, 172), (18, 196), (180, 768), (18, 76), (22, 620), (415, 620), (240, 740), (415, 500), (406, 740), (66, 620),
                     (461, 740), (18, 116), (89, 252), (18, 156), (89, 300), (18, 196), (89, 204), (18, 236), (300, 650), (420, 750), (18, 276),
                     (180, 650), (420, 750), (18, 316), (60, 550), (420, 750), (18, 356), (60, 650), (420, 750), (18, 396), (180, 750),
                     (300, 750), (180, 650), (420, 750), (18, 436), (180, 750), (300, 750), (180, 750), (180, 550), (420, 750), (360, 768))},
    {'id': 'ignite_clock_2130', 'inst': NA, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__nanoassemblr_ignite_operating_instructions p.72 (Main > Settings > Date & Time: set the rollers, PM box, Save)',
     'instruction': 'Set the clock of the NanoAssemblr Ignite (cytiva_nanoassemblrignite) to 9:30 PM (keep the date).',
     'goal': [['contains', 'term.datetime', 'T21:30', {'name': 'clock 21:30'}]],
     'l1': 'chemlab call %s settings.set_datetime --date 2026-01-01 --hour 9 --minute 30 --second 0 --pm true' % NA,
     'keys': touches('screen', (240, 610), (240, 101), (18, 116), (420, 450), (300, 450), (420, 750), (18, 156), (420, 450), (300, 650), (180, 750),
                     (420, 750), (18, 236), (240, 372), (360, 768))},
]
