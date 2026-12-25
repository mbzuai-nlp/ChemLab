"""A person's step at the Cytiva NanoAssemblr Ignite (CHEMLAB_IGNITE_TUBES_PERSON=1, default on).

The sample collection tube goes into the right clip and the waste collection tube into the left clip of the sample arm (operating
instructions NIN1134 AA p.96 step 7: 'Make sure that the tubes sit as low as possible in the clips.  The threads of the tubes should sit
directly above the plastic clips'; p.104: after the run the tubes are removed first).  The clips stand beside the instrument's tower: a
hand's work, not the robot's.  A person does the clipping in and out:

* ``chemlab robot person-tubes-out cytiva_nanoassemblrignite:sample_arm``   the person takes the tubes out of the clips (or, with empty
  clips, makes the hand-over places ready): the positions ``:sample_tube`` and ``:waste_tube`` now are the two hand-over places on the
  bench beside the instrument, where the robot sets tubes down and takes them (place, pick);
* ``chemlab robot person-tubes-in cytiva_nanoassemblrignite:sample_arm``    the person clips the tubes standing there into the sample arm.

Both need the lid open and no run going, as every access to the sample arm.  The positions keep their names in both states.  While the
tubes are out, the lid does not matter for them, and the Ignite starts no run (world/bridges_form.IgniteBridge).  The embodied executor
records these steps as person steps, not physically verified (as the Extrahera racks, world/bridges_spe_rack.py), and its scene follows
the world.  No verb, no move: no tube goes in or out by itself."""
import os

from . import bridges as _B
from . import bridges_form as _BF
from .world import WorldError

FLAG = os.environ.get('CHEMLAB_IGNITE_TUBES_PERSON', '1') == '1'
IID = 'cytiva_nanoassemblrignite'
PERSON_S = 30.0
"""Lab time of one person's step (an assumption, as world/bridges_spe_rack.PERSON_S)."""
VERBS = ('person-tubes-out', 'person-tubes-in')


def _parse(world, verb, pos):
    if len(pos) != 1 or ':' not in str(pos[0]):
        raise WorldError('USAGE', 'usage: chemlab robot %s %s:sample_arm' % (verb, IID))
    iid, part = str(pos[0]).split(':', 1)
    br = (getattr(world, 'bridges', None) or {}).get(IID)
    if iid != IID or br is None or not hasattr(br, 'tubes'):
        raise WorldError('NO_INSTRUMENT', 'this lab has no NanoAssemblr Ignite (%s).' % pos[0])
    if part != 'sample_arm':
        raise WorldError('NOT_THE_SAMPLE_ARM', '%s is not the sample arm of the Ignite.' % pos[0], 'its tubes: %s:sample_arm.' % IID)
    return br


def _tubes(br):
    return ['%s (%s)' % (c.id, s) for s in _BF.IGNITE_TUBE_SLOTS for c in br.holding(s)]


def tubes_out(world, robot, verb, pos, opts):
    br = _parse(world, verb, pos)
    if br.tubes == 'out':
        raise WorldError('TUBES_OUT', 'the tubes of %s are out of the sample arm already (%s).' % (IID, _BF.IGNITE_TUBES_OUT_AT))
    br._need_open()
    tubes = _tubes(br)
    robot._spend(PERSON_S, verb, {'part': '%s:sample_arm' % IID, 'state': 'out', 'at': _BF.IGNITE_TUBES_OUT_AT, 'tubes': tubes, 'by': 'person'})
    br.person_tubes('out')
    br.note(tubes_out=tubes)
    return 'a person took the tubes out of the sample arm of %s (not the robot): %s %s' % (
        IID, ('%s now stand' % ', '.join(tubes)) if tubes else 'its positions sample_tube / waste_tube now are', _BF.IGNITE_TUBES_OUT_AT)


def tubes_in(world, robot, verb, pos, opts):
    br = _parse(world, verb, pos)
    if br.tubes != 'out':
        raise WorldError('TUBES_IN', 'the tubes of %s are in the sample arm.' % IID)
    br._need_open()
    tubes = _tubes(br)
    robot._spend(PERSON_S, verb, {'part': '%s:sample_arm' % IID, 'state': 'in', 'at': IID, 'tubes': tubes, 'by': 'person'})
    msg = br.person_tubes('in')
    br.note(tubes_in=tubes)
    return 'a person clipped the tubes into the sample arm of %s (not the robot)%s%s' % (
        IID, (': ' + ', '.join(tubes)) if tubes else ': none stood there', ('; ' + msg) if msg else '')


HELP = ['  chemlab robot person-tubes-out cytiva_nanoassemblrignite:sample_arm   a person takes the sample / waste tubes out of the clips of the '
        'Ignite\'s sample arm (lid open, no run): the positions :sample_tube / :waste_tube are then the hand-over places on the bench beside it',
        '  chemlab robot person-tubes-in cytiva_nanoassemblrignite:sample_arm    a person clips the tubes standing there into the sample arm']
if FLAG and _BF.IGNITE_TUBES_PERSON:
    _B.register_robot_verbs({'person-tubes-out': tubes_out, 'person-tubes-in': tubes_in}, HELP)
