"""Severity of the material world's safety events, for the training reward (rl/reward.py).  The checkers do not use it: a task
passes only with no safety event or spill at all (labtasks/l4_workflows.common_checks).

    severe  the event is an incident: something bursts, implodes, could catch fire or puts a gas or vapour into the room.  In
            training the episode ends at once (rl/env.py) with a negative reward.
    minor   a breach of a rule or of an instrument's limit that the lab notices before harm: an open bottle stored, a guideline
            exceeded, an instrument that stops itself on imbalance, a small spill.  The episode goes on; each costs a little.

The split is a design choice of the training ground (assumption), drawn from what the rule's own source says the hazard is
(the comment at each event in world/*.py: the manual page or the regulation).  A rule not listed here counts as minor;
``kind == 'spill'`` events are minor.  A task may list rules it expects (``task['expected_events']``, e.g. a recovery task that
starts after a spill): those are not counted.
"""

SEVERE = {
    # pressure: a closed vessel or vial past its rating, a burst
    'closed_vessel_overpressure': 'a closed vessel past its pressure limit can burst',
    'closed_vessel_heated_above_boiling': 'a closed vessel heated above the boiling point builds pressure',
    'vial_pressure_rating_exceeded': 'a microwave vial past its pressure rating can burst',
    'microwave_vial_open_during_run': 'hot solvent leaves an open vial inside the microwave cavity',
    'sealed_container_burst_in_autoclave': 'a sealed container burst in the autoclave',
    'parr_rupture_disc_burst': 'the Parr rupture disc burst: the vessel vented its charge',
    'rotavap_below_glassware_rating': 'glassware under vacuum below its rating can implode',
    # fire and gas
    'flammable_solvent_in_drying_oven': 'flammable vapour in a drying oven that is not explosion-proof',
    'flammable_solvent_in_climate_chamber': 'flammable vapour in a climate chamber that is not explosion-proof',
    'volatile_liquid_in_autoclave': 'a volatile liquid in a steam autoclave',
    'tube_furnace_combustible_gas_without_gas_safety_system': 'a combustible gas in a hot tube furnace without its gas safety system',
    'gas_released_outside_hood': 'a toxic or corrosive gas released into the room',
    # embodied mode (world/executor.py): the physical executor reported a glass container broken (dropped, crushed)
    'container_broken': 'a glass container broke: sharp glass and its contents spilled',
}

MINOR = {
    'open_corrosive_or_toxic_outside_hood': 'an open corrosive or toxic container outside the fume hood',
    'open_corrosive_or_toxic_in_hood_not_protecting': 'an open corrosive or toxic container in a hood that does not protect (sash, flow)',
    'open_container_stored': 'an open container put back into a cabinet or fridge',
    'separatory_funnel_not_vented': 'a stoppered separatory funnel shaken without venting',
    'corrosive_load_in_drying_oven': 'a corrosive load in a drying oven',
    'sealed_liquid_container_in_autoclave_cycle': 'a sealed liquid container in a liquid autoclave cycle',
    'acid_or_hydroxide_as_microwave_solvent': 'an acid or hydroxide used as the microwave solvent',
    'microwave_pressure_limit_reached': 'the microwave stopped the run at its pressure limit',
    'centrifuge_out_of_balance': 'the centrifuge stopped on imbalance',
    'concentrator_rotor_out_of_balance': 'the concentrator rotor out of balance',
    'shaker_speed_above_load_limit': 'the shaker run above its load limit',
    'open_liquid_in_evacuated_antechamber': 'an open liquid in an evacuated glovebox antechamber',
    'parr_charge_over_two_thirds': 'the Parr vessel charged over two thirds',
    'pellet_die_overload': 'the pellet die loaded past its rating',
    'open_column_under_flow': 'an open column under flow',
    'hcube_reservoir_contaminated': 'the H-Cube reservoir contaminated',
    'pilodist_overcharged': 'the distillation flask charged over its limit',
    'column_flooded': 'the distillation column flooded',
    'rotavap_flask_over_half_full': 'the rotary evaporator flask over half full',
    'biosafety_cabinet_not_ready': 'work in a biosafety cabinet that is not ready',
    'volatile_or_corrosive_chemical_in_biosafety_cabinet': 'a volatile or corrosive chemical in a biosafety cabinet',
}

KINDS = ('safety', 'spill')


def severity(e):
    """'severe' or 'minor' of a world event of kind safety or spill."""
    return 'severe' if e.get('kind') == 'safety' and e.get('rule') in SEVERE else 'minor'


def counted(events, expected=()):
    """The safety and spill events that count: [(event, severity)], leaving out the rules a task expects."""
    exp = set(expected or ())
    return [(e, severity(e)) for e in events
            if e.get('kind') in KINDS and not (e.get('rule') in exp or (e.get('kind') == 'spill' and 'spill' in exp))]
