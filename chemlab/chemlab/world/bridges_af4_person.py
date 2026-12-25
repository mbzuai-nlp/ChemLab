"""A person's step at the Wyatt Eclipse AF4: the sample vial into / out of the HPLC autosampler (
CHEMLAB_AF4_PERSON=1, default on).

The Eclipse is fed by an HPLC autosampler, a host module (bridges_poly.AF4Bridge slot 'vial': 'autosampler position of the AF4 system'),
e.g. an Agilent 1260 Infinity II Vialsampler G7129A (324 x 396 x 468 mm, 132 x 2 mL vials in two drawers; InfinityLab LC Series
Specification Compendium, Table 25).  Its vials are loaded by hand: open the doors, pull the vial drawer out, insert the vial, push the
drawer back, close the doors (InfinityLab LC Series Vialsamplers User Manual SD-29000242, 'Insert a Vial Into the Sampler').  The lab has
no autosampler in front of the robot (the position is inside the module), so a person does it:

* ``chemlab robot person-load VIAL wyatt_eclipseaf4:vial``   the person takes VIAL where it stands at the Eclipse's station (a pad, a
  tray position) and sets it into the autosampler; the AF4 system then knows it as a sample (as after a place there);
* ``chemlab robot person-unload VIAL PLACE``                 the person takes it out of the autosampler and sets it down at PLACE, a
  free place position at the same station.

The position's own rules stand (a 2 mL screw vial, one at a time, not while a run goes).  ``chemlab robot place VIAL
wyatt_eclipseaf4:vial`` by the robot is unchanged in the text world.  The embodied executor records these steps as person steps, not
physically verified (as the Mya 4's person-load, world/bridges_mya4_person.py, whose two verbs these are)."""
import os

from . import bridges_mya4_person as _M4
from .world import WorldError

FLAG = os.environ.get('CHEMLAB_AF4_PERSON', '1') == '1'
IID = 'wyatt_eclipseaf4'
SLOT = 'vial'
PERSON_S = 30.0
"""Lab time of one person's step: doors open, drawer out, vial in / out, drawer in, doors shut (an assumption, as the other person steps)."""


def _bridge(world):
    br = (getattr(world, 'bridges', None) or {}).get(IID)
    if br is None:
        raise WorldError('NO_INSTRUMENT', 'this lab has no Wyatt Eclipse AF4.')
    return br


def _vial(world, robot, cid):
    c = world.container(cid)
    if robot.holding == cid or c.location.get('robot'):
        raise WorldError('HELD', '%s is in the gripper.' % cid, 'set it down at the %s first.' % world.station_of({'instrument': IID}))
    return c


def load(world, robot, verb, pos, opts):
    br = _bridge(world)
    c = _vial(world, robot, str(pos[0]))
    loc = world.parse_location(str(pos[1]))
    if loc.get('instrument') != IID or loc.get('slot') != SLOT:
        raise WorldError('NOT_A_POSITION', '%s is not the autosampler position of the Eclipse.' % pos[1], 'it is %s:%s.' % (IID, SLOT))
    st = world.station_of({'instrument': IID})
    if c.location.get('instrument') or c.location.get('on') or not c.location.get('place') or world.station_of(c.location) != st:
        raise WorldError('NOT_AT_STATION', '%s is %s; the person takes it from a place at the %s, where the Eclipse stands.' % (
            c.id, c.where(), st), 'set it down there first (a pad or its tray).')
    other = world.occupant(loc)
    if other is not None:
        raise WorldError('OCCUPIED', '%s:%s holds %s.' % (IID, SLOT, other.id), 'the autosampler position takes one vial at a time.')
    br.check_place(c, SLOT)
    frm = c.where()
    robot._spend(PERSON_S, verb, {'container': c.id, 'at': '%s:%s' % (IID, SLOT), 'from': frm, 'by': 'person'})
    c.location = loc
    note = br.on_place(c, SLOT) or ''
    return 'a person set %s from %s into the autosampler of %s (%s:%s; not the robot)%s' % (c.id, frm, IID, IID, SLOT,
                                                                                         ('; ' + note) if note else '')


def unload(world, robot, verb, pos, opts):
    br = _bridge(world)
    c = _vial(world, robot, str(pos[0]))
    if c.location.get('instrument') != IID or c.location.get('slot') != SLOT:
        raise WorldError('NOT_IN_THE_AUTOSAMPLER', '%s is %s, not in the autosampler of %s.' % (c.id, c.where(), IID))
    loc = world.parse_location(str(pos[1]))
    st = world.station_of({'instrument': IID})
    if loc.get('instrument') or loc.get('on') or not loc.get('place') or world.station_of(loc) != st:
        raise WorldError('NOT_AT_STATION', 'the person sets the vial down at a place position of the %s, where the Eclipse stands, not at %s.' % (
            st, pos[1]))
    other = world.occupant(loc)
    if other is not None:
        raise WorldError('OCCUPIED', '%s is taken by %s.' % (pos[1], other.id), 'choose a free position.')
    robot._support_rules(c, loc)
    br.check_remove(c, SLOT)
    to = robot._where_text(loc)
    robot._spend(PERSON_S, verb, {'container': c.id, 'at': to, 'from': '%s:%s' % (IID, SLOT), 'by': 'person'})
    br.on_remove(c, SLOT)
    c.location = loc
    return 'a person took %s out of the autosampler of %s (not the robot) and set it down at %s' % (c.id, IID, to)


HELP = ['  chemlab robot person-load VIAL wyatt_eclipseaf4:vial   a person sets a 2 mL vial standing at the analysis station into the HPLC '
        'autosampler that feeds the Eclipse AF4 (the robot cannot reach into the autosampler)',
        '  chemlab robot person-unload VIAL PLACE                 a person takes it out of the autosampler to PLACE (same station)']
if FLAG and _M4.FLAG:
    _M4.OTHER_HOSTS[IID] = (load, unload)
    for _h in HELP:
        if _h not in _M4._B.ROBOT_PLUGIN_HELP:
            _M4._B.ROBOT_PLUGIN_HELP.append(_h)
