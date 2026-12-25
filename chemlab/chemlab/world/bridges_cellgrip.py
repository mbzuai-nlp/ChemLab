"""``chemlab robot grip OBJECT`` / ``set PLACE`` / ``release``: a container handled by its head with the gripping tool the hand holds
(EB_E916_GRIPPER=1, default 0 = the world as before: no verbs, no tool, no extra places).

What the verbs are: the hand holds a gripping tool (a labware item whose catalog entry has ``grip_tool``: the families whose head it
takes, its length); ``grip OBJECT`` puts the tool's fork under the head of OBJECT where it stands (closed, upright, at this station,
its top free); ``set PLACE`` carries the gripped object to PLACE (a free position of a place, or a slot of an instrument: the
instrument's own rules for taking it out and putting it in apply, with its hooks, as for a pick and a place), sets it down and takes
the tool off it; ``release`` takes the tool off the object where it stands.  The object's location in the world changes only with
``set``.  While the tool is on an object the robot does not drive and does not put the tool down (facts, refused).

The first such tool is BUCHI's extraction cell gripper P/N 053030 for the SpeedExtractor E-916 (operation manual 093218, section 6.4.1:
'Use the extraction cell gripper ... to place the cells into the heating block'; 6.4.9: cells are taken out with it), see
world/bridges_sep.py.  Times: assumptions of the order of a pick and a place."""

import os

from . import bridges as _B
from .world import WorldError

GRIPPER = os.environ.get('EB_E916_GRIPPER', '0') == '1'
GRIP_S = 15.0          # assumption: the fork brought to the neck and slid under the head, a short lift (the order of a pick)
SET_S = 25.0           # assumption: a slow level carry, the set-down, the fork drawn back (a place with a slower carry)
RELEASE_S = 8.0        # assumption: lowered and the fork drawn back


def tool_spec(world, cid):
    """The grip-tool facts of container cid (its catalog entry's ``grip_tool``), or None."""
    c = world.containers.get(cid) if cid else None
    if c is None:
        return None
    return (world.catalog().get(c.type_id) or {}).get('grip_tool') or c.info.get('grip_tool')


def engaged(world, robot):
    """(tool, object) when the tool in the hand is on an object, else (tool or None, None)."""
    tool = world.containers.get(robot.holding) if robot.holding else None
    if tool is None or not tool_spec(world, tool.id):
        return None, None
    cid = tool.info.get('gripped')
    return tool, (world.containers.get(cid) if cid else None)


def _tool(world, robot, what):
    if robot.holding is None:
        raise WorldError('NOTHING_HELD', 'the gripper is empty: nothing in it %s.' % what)
    tool = world.container(robot.holding)
    if not tool_spec(world, tool.id):
        raise WorldError('NOT_A_GRIP_TOOL', '%s in the gripper is not a gripping tool: it does not take hold of a container.' % tool.id)
    return tool


def _acting(tool, fn):
    """Run a bridge's check while the tool is marked as the thing that acts (a bridge may ask: the tool or the bare hand?)."""
    tool.info['acting'] = True
    try:
        return fn()
    finally:
        tool.info.pop('acting', None)


def grip(world, robot, verb, pos, opts):
    """chemlab robot grip OBJECT (module doc)."""
    if len(pos) != 1:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot grip OBJECT (the gripper holds the gripping tool).')
    c = world.container(pos[0])
    if robot.holding == c.id:
        raise WorldError('HELD', '%s is in the gripper.' % c.id)
    tool = _tool(world, robot, 'takes hold of %s' % c.id)
    spec = tool_spec(world, tool.id)
    if tool.info.get('gripped'):
        raise WorldError('TOOL_FULL', '%s is on %s.' % (tool.id, tool.info['gripped']))
    if c.family not in (spec.get('families') or ()):
        raise WorldError('DOES_NOT_FIT', '%s takes the head of %s; %s is a %s.' % (tool.id, ' / '.join(spec.get('families') or ()), c.id, c.family))
    here = c.location
    if here.get('robot') or here.get('on'):
        raise WorldError('NOT_STANDING', '%s does not stand on a place of its own (%s).' % (c.id, c.where()))
    st = world.station_of(here)
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (c.id, st, robot.station), '`chemlab robot goto %s` first.' % st)
    if c.closure and c.cap != 'on':
        raise WorldError('NO_HEAD', '%s is open: its head (the screwed-on top end) is not on it.' % c.id)
    if world.occupant({'on': c.id}) is not None:
        raise WorldError('SOMETHING_ON_TOP', '%s carries %s.' % (c.id, world.occupant({'on': c.id}).id))
    if here.get('instrument'):
        _acting(tool, lambda: world.bridges[here['instrument']].check_remove(c, here.get('slot')))
    robot._spend(GRIP_S, verb, {'container': c.id, 'tool': tool.id, 'type_id': c.type_id, 'family': c.family, 'at': dict(here), 'at_text': c.where()})
    tool.info['gripped'] = c.id
    return '%s is on the head of %s (%s)' % (tool.id, c.id, c.where())


def set_(world, robot, verb, pos, opts):
    """chemlab robot set PLACE (module doc)."""
    if len(pos) != 1:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot set PLACE:POSITION | INSTRUMENT:SLOT (the gripping tool holds the object).')
    tool = _tool(world, robot, 'holds an object')
    cid = tool.info.get('gripped')
    if not cid:
        raise WorldError('NOTHING_GRIPPED', '%s is on nothing.' % tool.id)
    c = world.container(cid)
    loc = world.parse_location(pos[0])
    st = world.station_of(loc)
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (pos[0], st, robot.station))
    here = dict(c.location)
    same = all(here.get(k) == loc.get(k) for k in ('place', 'position', 'instrument', 'slot'))
    other = world.occupant(loc)
    if other is not None and other.id != c.id:
        raise WorldError('OCCUPIED', '%s is taken by %s.' % (robot._where_text(loc), other.id))
    if not same:
        if here.get('instrument'):
            _acting(tool, lambda: world.bridges[here['instrument']].check_remove(c, here.get('slot')))
        robot._support_rules(c, loc)
        if loc.get('instrument'):
            _acting(tool, lambda: world.bridges[loc['instrument']].check_place(c, loc['slot']))
    robot._spend(SET_S, verb, {'container': c.id, 'tool': tool.id, 'type_id': c.type_id, 'family': c.family, 'from': here, 'to': dict(loc),
                               'to_text': robot._where_text(loc)})
    note = ''
    if not same:
        if here.get('instrument'):
            world.bridges[here['instrument']].on_remove(c, here.get('slot'))
        c.location = dict(loc)
        if loc.get('instrument'):
            note = world.bridges[loc['instrument']].on_place(c, loc['slot']) or ''
    tool.info.pop('gripped', None)
    return 'set %s at %s with %s%s' % (c.id, robot._where_text(loc), tool.id, ('; ' + note) if note else '')


def release(world, robot, verb, pos, opts):
    """chemlab robot release (module doc)."""
    if pos:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot release (the gripping tool is taken off the object it is on).')
    tool = _tool(world, robot, 'is on an object')
    cid = tool.info.get('gripped')
    if not cid:
        raise WorldError('NOTHING_GRIPPED', '%s is on nothing.' % tool.id)
    c = world.container(cid)
    robot._spend(RELEASE_S, verb, {'container': c.id, 'tool': tool.id})
    tool.info.pop('gripped', None)
    return '%s is off %s (%s)' % (tool.id, c.id, c.where())


HELP = ('  grip OBJECT                   put the gripping tool the gripper holds on the head of OBJECT where it stands',
        '  set PLACE:POS|INSTRUMENT:SLOT carry the object the gripping tool is on to that place, set it down, take the tool off',
        '  release                       take the gripping tool off the object it is on')


def _guard(robot_cls):
    """While the tool is on an object the robot neither drives nor lets the tool go (the object would be dragged along)."""
    if getattr(robot_cls, '_cellgrip_guard', False):
        return
    robot_cls._cellgrip_guard = True
    goto0, place0 = robot_cls.goto, robot_cls.place

    def _check(self, doing):
        tool, c = engaged(self.world, self)
        if c is not None:
            raise WorldError('TOOL_ON_OBJECT', '%s is on the head of %s: the robot does not %s.' % (tool.id, c.id, doing),
                             '`chemlab robot set ...` or `chemlab robot release` first.')

    def goto(self, station):
        _check(self, 'drive')
        return goto0(self, station)

    def place(self, where):
        _check(self, 'put the tool down')
        return place0(self, where)

    robot_cls.goto, robot_cls.place = goto, place


if GRIPPER:
    _B.register_robot_verbs({'grip': grip, 'set': set_, 'release': release}, HELP)
    from .robot import Robot as _Robot
    _guard(_Robot)
