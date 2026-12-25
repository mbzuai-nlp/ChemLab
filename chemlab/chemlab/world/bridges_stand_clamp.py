"""The syringe stand's clamp slid along its rod (CHEMLAB_STAND_CLAMP_SLIDE=1, default on).

The syringe stands (layout.SYRINGE_STANDS: SP Bel-Art H18303-0005 support stands, 9.4 x 500 mm rod, with a Bochem 5625 'Automatic' burette
clamp on a bosshead) hold a syringe by its barrel in the clamp's sprung jaws over the stand's base.  The clamp is set on the rod at
150 / 258 / 190 mm (clamp / clamp_2 / clamp_3).  Its bosshead slides on the rod once its thumb screw is loosened and holds where the screw
is tightened again, with what the jaws hold:

* ``chemlab robot lower-clamp <stand>:clamp[_N] --by 70mm``   the clamp with the syringe in its jaws slid 70 mm down the rod (free hand);
* ``chemlab robot raise-clamp <stand>:clamp[_N] --by 70mm``   ... up the rod.

The world keeps the jaws' height over the stand's base (``world.stand_clamp_h``, 'PLACE:POS' -> m; a clamp not in it stands where it was
set).  Refused: the robot not at the stand's station, the gripper not free, nothing in the jaws (the hand moves the clamp by the barrel it
holds), and the rod's ends: the bosshead block (26 mm, its middle at the jaws' height - an assumption of the Matterix tool_specs) cannot go
into the base nor off the top of the 500 mm rod, so the jaws stand between 13 mm and 487 mm over the base.  No verb, no move: nothing slides
by itself.  The embodied executor runs the verb as a gesture (Matterix chemlab_embodied/stand_slide.py): the hand on the barrel, the screw
loosened, the clamp moved, tightened; the needle's way into the source on the base (its floor, its opening, its rim) is judged there,
by the geometry."""
import os
import re

from . import bridges as _B
from . import layout as L
from .world import WorldError

FLAG = os.environ.get('CHEMLAB_STAND_CLAMP_SLIDE', '1') == '1'
SET_H_M = {'clamp': 0.150, 'clamp_2': 0.258, 'clamp_3': 0.190}
"""The jaws' height over the stand's base as the clamps are set on the rods (layout's place description; = Matterix stations_more.SYRINGE_JAW_H_M)."""
ROD_LEN_M = 0.500             # SP Bel-Art H18303-0005: 9.4 mm x 500 mm rod (Matterix tool_specs.SYRINGE_STAND, source belart_h18303_0005)
BOSS_H_M = 0.026              # the Bochem 5625 bosshead block, 22 x 22 x 26 mm round the rod, the jaws at its middle (tool_specs.SYRINGE_CLAMP, assumption)
LOW_M, HIGH_M = BOSS_H_M / 2, ROD_LEN_M - BOSS_H_M / 2
SLIDE_S = 20.0
"""Lab time of one slide: loosen the thumb screw, slide, tighten (an assumption)."""
VERBS = ('lower-clamp', 'raise-clamp')


def heights(world):
    d = world.__dict__.get('stand_clamp_h')
    if d is None:
        d = world.stand_clamp_h = {}
    return d


def height_m(world, place, pos):
    return float(heights(world).get('%s:%s' % (place, pos), SET_H_M.get(pos, 0.0)))


def _length(text):
    m = re.fullmatch(r'\s*([0-9]*\.?[0-9]+)\s*(mm|cm|m)?\s*', str(text or ''))
    if not m:
        raise WorldError('BAD_ARGUMENTS', 'a distance like 70mm, 7cm or 0.07m, not %r.' % text)
    return float(m.group(1)) * {'mm': 1e-3, 'cm': 1e-2, 'm': 1.0, None: 1.0}[m.group(2)]


def slide(world, robot, verb, pos, opts):
    if len(pos) != 1 or ':' not in str(pos[0]) or not opts.get('by'):
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot %s STAND:clamp|clamp_2|clamp_3 --by 70mm' % verb)
    place, p = str(pos[0]).split(':', 1)
    pl = world.places.get(place) or {}
    if not pl.get('syringe_stand') or p not in SET_H_M or p not in (pl.get('positions') or []):
        raise WorldError('NOT_A_CLAMP', '%s is not the clamp of a syringe stand.' % pos[0],
                         'the stands: %s (positions clamp, clamp_2, clamp_3).' % ', '.join(sorted(L.SYRINGE_STANDS)))
    st = pl.get('station')
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (place, st, robot.station), '`chemlab robot goto %s` first.' % st)
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s; this takes the free hand.' % robot.holding)
    y = world.occupant({'place': place, 'position': p})
    if y is None:
        raise WorldError('NOTHING_IN_CLAMP', 'nothing is held in the jaws of %s: the hand slides the clamp by the barrel it holds.' % pos[0])
    d = _length(opts['by'])
    h0 = height_m(world, place, p)
    h1 = h0 - d if verb == 'lower-clamp' else h0 + d
    if h1 < LOW_M - 1e-9:
        raise WorldError('ROD_LIMIT', 'the jaws of %s stand %.0f mm over the stand\'s base: %.1f mm down would put the bosshead into the base (they go no '
                                      'lower than %.0f mm).' % (pos[0], h0 * 1e3, d * 1e3, LOW_M * 1e3))
    if h1 > HIGH_M + 1e-9:
        raise WorldError('ROD_LIMIT', 'the jaws of %s stand %.0f mm over the stand\'s base: %.1f mm up would take the bosshead off the top of the %.0f mm '
                                      'rod (they go no higher than %.0f mm).' % (pos[0], h0 * 1e3, d * 1e3, ROD_LEN_M * 1e3, HIGH_M * 1e3))
    robot._spend(SLIDE_S, verb, {'clamp': '%s:%s' % (place, p), 'syringe': y.id, 'by_m': round(d, 6), 'from_m': round(h0, 6), 'to_m': round(h1, 6)})
    heights(world)['%s:%s' % (place, p)] = h1
    return 'the clamp %s slid %.1f mm %s its rod with %s in its jaws: they stand %.1f mm over the stand\'s base' % (
        pos[0], d * 1e3, 'down' if verb == 'lower-clamp' else 'up', y.id, h1 * 1e3)


HELP = ['  chemlab robot lower-clamp STAND:clamp|clamp_2|clamp_3 --by 70mm   slide that clamp of a syringe stand down its rod with the syringe in its jaws (free hand)',
        '  chemlab robot raise-clamp STAND:clamp|clamp_2|clamp_3 --by 70mm   slide it up the rod by as much']
if FLAG:
    _B.register_robot_verbs({'lower-clamp': slide, 'raise-clamp': slide}, HELP)
