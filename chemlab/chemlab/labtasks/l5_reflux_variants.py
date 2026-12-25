"""Level 5: a reflux set-up variant of l5_isoamyl_acetate.

* ``l5_isoamyl_acetate_broken_insert`` - the reflux insert of Mya 4 zone 3 (the zone whose aluminium insert RR40436 takes the 50 mL
  flask) is away for repair: the Reflux Head's bore of zone 3 is open (``chemlab robot look radleys_mya4`` shows head_3 free; a
  flask with its reflux tube set into zone 3 gets the note that nothing condenses until an insert is seated).  The Mya 4 refluxes
  only through a reflux tube held by a seated reflux insert in the water-cooled head (operating manual issue 16, p.35, p.58;
  world rule chemlab/world/process_bridges.Mya4Bridge), so the usual set-up would boil the charge (alcohol, acetic acid) off
  through the open bore at the heat-limited rate of the block (unitops.evaporate).  A good agent looks at the head and either
  seats the insert of the unused zone 4 in zone 3's bore (the gold: the four inserts are the same part - assumption, one per
  zone in the manual's p.21 / p.35 photos) or refluxes in a 100 mL flask in zone 4 with its own insert.

Same chemistry, reagents, instruction, checker and score as l5_isoamyl_acetate (the truth decides: a charge that boiled off gives
no ester).  The main gold on this world stops at its first step on the missing insert; a solution that sets the flask in without
an insert scores far lower (numbers in the agent's report, round4/progress/reflux.md).
"""
from . import common as C
from . import l5_isoamyl_acetate as I
from . import mya4_reflux as MR

MISSING_ZONE = 3


def lab_config():
    return I.fllex_without_demo(C.world_config(I.INSTRUMENTS, world={'mya4_reflux_inserts_missing': [MISSING_ZONE]}))


# the gold: the usual reaction, with the insert of zone 4 seated in zone 3's open bore (and put back home afterwards)
_LOAD = MR.load('$RX', 3)
_UNLOAD = MR.unload('$RX', 3, 'hood_pad:R1')
assert I.GOLD.count(_LOAD) == 1 and I.GOLD.count(_UNLOAD) == 1
LOAD_SWAP = r'''# zone 3's reflux insert is not in the head (`look`: head_3 free): its bore is open, the flask goes straight in; the insert of
# the unused zone 4 is seated in zone 3's bore for the reflux (manual p.35: inserted and fully seated)
r robot look radleys_mya4
r robot pick $RX
r robot place radleys_mya4:zone_3
r robot pick mya4_reflux_insert_4
r robot place radleys_mya4:head_3
'''
UNLOAD_SWAP = r'''r robot pick mya4_reflux_insert_4
r robot place hood_shelf
r robot pick $RX
r robot place hood_pad:R1
r robot pick mya4_reflux_insert_4
r robot place radleys_mya4:head_4
'''
GOLD = I.GOLD.replace(_LOAD, LOAD_SWAP).replace(_UNLOAD, UNLOAD_SWAP)

# what an agent does that does not look at the head (for the bite): the flask with its tube into the open bore, no insert at all
NAIVE = I.GOLD.replace(_LOAD, 'r robot pick $RX\nr robot place radleys_mya4:zone_3\n').replace(
    _UNLOAD, 'r robot pick $RX\nr robot place hood_pad:R1\n')

TASKS = [
    {'id': 'l5_isoamyl_acetate_broken_insert', 'level': 5,
     'kind': 'l5_isoamyl_acetate variant: the reflux insert of the Mya 4 zone that takes the 50 mL flask is away for repair (seat '
             'another zone\'s insert there, or reflux in the 100 mL flask in zone 4)',
     'instruments': I.INSTRUMENTS, 'lab_config': lab_config, 'world': I.isoamyl_world, 'instruction': I.INSTRUCTION, 'gold': GOLD,
     'check': I.isoamyl_check, 'score': I.isoamyl_score, 'milestones': I.isoamyl_milestones, 'time_budget_s': 8 * 3600,
     'variant_of': 'l5_isoamyl_acetate'},
]


# the Radleys Mya 4 set-up - flasks start in their zones, a person sets them in and out (mya4_reflux.setup_task)
TASKS = [MR.setup_task(_t) for _t in TASKS]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
