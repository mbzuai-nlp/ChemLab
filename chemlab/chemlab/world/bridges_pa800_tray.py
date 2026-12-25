"""A person's step at the SCIEX PA 800 Plus (CHEMLAB_PA800_TRAY=1, default on).

The inlet sample tray (SCIEX A94461, 'Sample tray, 6 x 8') is a removable part: the vials are installed in the tray and the tray is put
in the system (overview guide RUO-IDV-05-5521-E PDF p.41 step 7, p.42 step 8).  It carries six universal vials abreast - wider than the
robot's hand opens - and has no handle, so the robot does not carry it.  A person does:

* ``chemlab robot person-tray-out sciex_pa800:sample_tray``   the person lifts the tray out of the sample compartment and sets it on the
  bench beside the instrument (``sciex_pa800:tray_bench``); the vials standing in it go with it.  There the robot sets vials into its
  positions from above (``robot place pa800_sample_tray:A1`` ...) and takes them out;
* ``chemlab robot person-tray-in sciex_pa800:sample_tray``    the person puts the tray back into the sample compartment: its vials now
  stand at ``sciex_pa800:SI:A1`` ... and the instrument knows them.

Both need the sample cover open and no run going (overview guide p.25: with the sample cover open no tray moves; p.42: the instrument
detects the trays when the sample cover is closed again).  While the tray is out no run starts and nothing goes to an SI position
(world/bridges_chromatography.PA800Bridge).  The embodied executor records these steps as person steps, not physically verified (as the
Extrahera racks, world/bridges_spe_rack.py), and its scene follows the world.  No verb, no move: the tray goes nowhere by itself."""
from . import bridges as _B
from . import bridges_chromatography as _BC
from .world import WorldError

FLAG = _BC.CE_TRAY_ON
IID = _BC.CE
PERSON_S = 30.0
"""Lab time of one person's step (an assumption, as world/bridges_spe_rack.PERSON_S)."""
VERBS = ('person-tray-out', 'person-tray-in')


TRAY_HANDLERS: dict = {}
"""other instruments' removable trays moved by a person with the same verbs, keyed by the argument
('buchi_speedextractore:collection_unit' -> world/bridges_e916_tray.py: out by a person; in by the robot's `slide`); the PA 800's own
handling below is unchanged."""


def _routed(world, robot, verb, pos, opts):
    h = TRAY_HANDLERS.get(str(pos[0])) if len(pos) == 1 else None
    return None if h is None else h[verb](world, robot, verb, pos, opts)


def _parse(world, robot, verb, pos):
    if len(pos) != 1 or str(pos[0]) != '%s:sample_tray' % IID:
        raise WorldError('USAGE', 'usage: chemlab robot %s %s:sample_tray' % (verb, IID))
    br = (getattr(world, 'bridges', None) or {}).get(IID)
    if br is None or br.tray() is None:
        raise WorldError('NO_INSTRUMENT', 'this lab has no SCIEX PA 800 Plus with a sample tray item (%s).' % pos[0])
    st = world.station_of({'instrument': IID})
    if robot.station != st:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (IID, st, robot.station))
    return br


def tray_out(world, robot, verb, pos, opts):
    if len(pos) == 1 and str(pos[0]) in TRAY_HANDLERS:
        return _routed(world, robot, verb, pos, opts)
    br = _parse(world, robot, verb, pos)
    if not br.tray_in():
        raise WorldError('TRAY_OUT', 'the sample tray of %s is out already (%s stands at %s:tray_bench).' % (IID, _BC.CE_TRAY, IID))
    other = world.occupant({'instrument': IID, 'slot': 'tray_bench'})
    if other is not None:
        raise WorldError('OCCUPIED', '%s:tray_bench is taken by %s.' % (IID, other.id))
    br.check_tray_move('the sample tray cannot come out')
    vials = ['%s (%s)' % (c.id, p) for p, c in br.tray_vials()]
    robot._spend(PERSON_S, verb, {'container': _BC.CE_TRAY, 'from': '%s:sample_tray' % IID, 'at': '%s:tray_bench' % IID, 'vials': vials,
                                  'by': 'person'})
    br.tray_out()
    return 'a person took the sample tray %s out of %s (not the robot) and set it on the bench beside it (%s:tray_bench)%s' % (
        _BC.CE_TRAY, IID, IID, (', with ' + ', '.join(vials)) if vials else '; it is empty')


def tray_in(world, robot, verb, pos, opts):
    if len(pos) == 1 and str(pos[0]) in TRAY_HANDLERS:
        return _routed(world, robot, verb, pos, opts)
    br = _parse(world, robot, verb, pos)
    if br.tray_in():
        raise WorldError('TRAY_IN', 'the sample tray of %s is in the instrument.' % IID)
    t = br.tray()
    if robot.holding == t.id or t.location.get('robot'):
        raise WorldError('HELD', '%s is in the gripper.' % t.id)
    br.check_tray_move('the sample tray cannot go in')
    vials = ['%s (SI:%s)' % (c.id, p) for p, c in br.tray_vials()]
    robot._spend(PERSON_S, verb, {'container': _BC.CE_TRAY, 'from': '%s:tray_bench' % IID, 'at': '%s:sample_tray' % IID, 'vials': vials,
                                  'by': 'person'})
    br.tray_install()
    return 'a person put the sample tray %s into %s again (not the robot)%s' % (
        _BC.CE_TRAY, IID, (': ' + ', '.join(vials)) if vials else '; no vial in it')


HELP = ['  chemlab robot person-tray-out buchi_speedextractore:collection_unit   a person pulls the E-916 collection unit (053698, no handle) off its holding fixture onto buchi_speedextractore:tray_stand (no run, rack down), with the vials in it',
        '  chemlab robot person-tray-out sciex_pa800:sample_tray   a person takes the PA 800 sample tray (6 x 8, A94461) out of the instrument '
        'to the bench beside it (sample cover open, no run): the robot sets vials into pa800_sample_tray:A1 ... there',
        '  chemlab robot person-tray-in sciex_pa800:sample_tray    a person puts it back into the instrument with its vials (sample cover open)']
if FLAG:
    _B.register_robot_verbs({'person-tray-out': tray_out, 'person-tray-in': tray_in}, HELP)
