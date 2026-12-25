"""``chemlab robot push OBJECT INSTRUMENT:SLOT``: slide an object along a guide of an instrument with the long tool the gripper holds
(EB_PUSH_TOOL=1, default 0 = the world as before: no verb,
no tool, no extra slot).

What the verb is: the gripper holds a rod (a labware item whose catalog entry has ``push_tool``: its length, whether its end is
hooked, its section); OBJECT lies in a slot of INSTRUMENT; the instrument's bridge says which of its slots one guide joins and how far
inside its opening they lie (``Bridge.push_guide(c, slot_from, slot_to)`` -> None | {'opening', 'reach_m', 'clear_m'}).  The rod's
end moves the object along that guide from the slot it lies in to SLOT.  Nothing else moves: the rod stays in the gripper, the
instrument's own rules for putting something into / taking something out of the two slots apply (``check_remove`` / ``check_place``),
and its ``on_remove`` / ``on_place`` hooks run as for a pick and a place.

Refusals are facts only (what is held, where the object lies, what the guide is, lengths): the world does not say how a task is done.
Time: PUSH_S of lab time per push (assumption: the order of a pick or a place with a slow straight stroke)."""

import os

from . import bridges as _B
from .world import WorldError

PUSH_TOOL = os.environ.get('EB_PUSH_TOOL', '0') == '1'
PUSH_S = 30.0          # assumption: one slow straight stroke of 0.3-0.4 m at ~2 cm/s plus getting the rod's end to the object
HAND_HOLD_M = 0.10     # the gripper's hold on the rod's tail: palm width plus the fingers (Franka Hand 63 mm case, 21 mm pads), rounded up


def tool_spec(world, cid):
    """The push-tool facts of container cid (its catalog entry's ``push_tool``), or None."""
    c = world.containers.get(cid) if cid else None
    if c is None:
        return None
    return (world.catalog().get(c.type_id) or {}).get('push_tool') or c.info.get('push_tool')


def push(world, robot, verb, pos, opts):
    """chemlab robot push OBJECT INSTRUMENT:SLOT (module doc)."""
    if len(pos) != 2:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot push OBJECT INSTRUMENT:SLOT (the gripper holds the rod).')
    c = world.container(pos[0])
    if robot.holding is None:
        raise WorldError('NOTHING_HELD', 'the gripper is empty: nothing in it reaches %s.' % c.id)
    if robot.holding == c.id:
        raise WorldError('HELD', '%s is in the gripper.' % c.id)
    tool = world.container(robot.holding)
    spec = tool_spec(world, tool.id)
    if not spec:
        raise WorldError('NOT_A_ROD', '%s in the gripper is not a rod: its end does not move %s.' % (tool.id, c.id))
    loc = world.parse_location(pos[1])
    iid = loc.get('instrument')
    if not iid or iid not in world.bridges:
        raise WorldError('BAD_TARGET', '%s is not a slot of an instrument.' % pos[1])
    here = c.location
    if here.get('instrument') != iid:
        raise WorldError('NOT_IN_INSTRUMENT', '%s is at %s, not in %s.' % (c.id, c.where(), iid))
    s0, s1 = here.get('slot'), loc['slot']
    if s0 == s1:
        raise WorldError('ALREADY_THERE', '%s already lies at %s:%s.' % (c.id, iid, s1))
    st = world.station_of(loc)
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (iid, st, robot.station), '`chemlab robot goto %s` first.' % st)
    b = world.bridges[iid]
    if s1 not in b.slots:
        raise WorldError('NO_SLOT', '%s has no slot %r (slots: %s).' % (iid, s1, ', '.join(sorted(b.slots))))
    guide = getattr(b, 'push_guide', None)
    g = guide(c, s0, s1) if guide is not None else None
    if not g:
        raise WorldError('NO_GUIDE', '%s:%s and %s:%s are not joined by a guide along which %s slides.' % (iid, s0, iid, s1, c.id))
    other = world.occupant(loc)
    if other is not None:
        raise WorldError('OCCUPIED', '%s:%s is taken by %s.' % (iid, s1, other.id))
    b.check_remove(c, s0)
    b.check_place(c, s1)
    length = float(spec.get('length_m') or 0.0)
    reach = length - HAND_HOLD_M
    need = float(g.get('reach_m') or 0.0)
    if reach < need:
        raise WorldError('ROD_TOO_SHORT', '%s is reached %.0f mm inside %s; %s is %.0f mm long and reaches %.0f mm past the gripper.' % (
            c.id, need * 1e3, g.get('opening') or iid, tool.id, length * 1e3, max(reach, 0.0) * 1e3))
    section = float(spec.get('section_m') or 0.0)
    if g.get('clear_m') is not None and section > float(g['clear_m']):
        raise WorldError('ROD_TOO_THICK', '%s is %.0f mm across at its end; %s leaves %.0f mm over %s.' % (
            tool.id, section * 1e3, g.get('opening') or iid, float(g['clear_m']) * 1e3, c.id))
    pull = bool(g.get('toward_opening'))
    if pull and not spec.get('hook'):
        raise WorldError('NO_HOLD_ON_OBJECT', 'the end of %s is straight: drawn back it leaves %s where it lies.' % (tool.id, c.id))
    robot._spend(PUSH_S, verb, {'container': c.id, 'tool': tool.id, 'instrument': iid, 'slot_from': s0, 'slot_to': s1, 'from': dict(here),
                                'to': dict(loc), 'to_text': '%s:%s' % (iid, s1), 'pull': pull, 'reach_m': need})
    b.on_remove(c, s0)
    c.location = dict(loc)
    note = b.on_place(c, s1) or ''
    return '%s %s to %s:%s with %s%s' % ('drew' if pull else 'pushed', c.id, iid, s1, tool.id, ('; ' + note) if note else '')


HELP = ('  push OBJECT INSTRUMENT:SLOT   slide OBJECT, which lies in a slot of INSTRUMENT, along the instrument\'s guide to SLOT with the rod '
        'the gripper holds',)

if PUSH_TOOL:
    _B.register_robot_verbs({'push': push}, HELP)
