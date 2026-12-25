"""The SpeedExtractor E-916's collection unit as the removable tray it is (
CHEMLAB_E916_TRAY=1, default on; 0 = the world as before).

BUCHI SpeedExtractor E-916 operation manual 093218 (local copy only, never published): sec. 6.4.1 (printed p.49) 'Fill the collection tray
with empty vials and push it to holding fixture.  The tray will automatically move upwards as the extraction process starts.'; 'The
collection tray must be placed properly on the instrument to start a method.  It is not possible to start a run in the absence of the
tray.'; sec. 10: 'Collection unit for E-916, 053698'; technical data: 'Collection unit: Stainless steel, POM'.

Before, the six collection positions ``buchi_speedextractore:vial_1..6`` were seats inside the instrument that the robot filled one by one -
under the collection hood and the needles, where no hand reaches (tried in the simulator: every way in blocked; the vial's cap would sit
13 mm into the extract needle).  Now:

* the collection unit is an item, ``e916_collection_unit`` (catalog type labware.buchi_e916_collection_unit_053698, six positions 1..6 from
  the left; dimensions and mass are labelled assumptions - Chemistry-Sim scripts/labware/e916_trays.py).  It stands either on the holding
  fixture (``buchi_speedextractore:collection_unit``, under the needles) or pulled forward out of the compartment
  (``buchi_speedextractore:tray_stand``: 213.5 mm forward, on a loading plate flush with the instrument's base plate, its vial positions
  117 mm in front of the collection hood - the plate is an assumption, BUCHI shows the tray filled outside the instrument);
* there the robot sets closed collection vials into its positions from above (``robot place e916_collection_unit:1`` ...) and takes them
  out;
* ``chemlab robot slide e916_collection_unit buchi_speedextractore:collection_unit``: the robot's closed, empty fingers push the unit from
  the stand along the base plate onto the holding fixture (213.5 mm).  The vials standing in it then stand at
  ``buchi_speedextractore:vial_<n>`` (position n under needle n) and the runtime collects into them as before.  The unit has no handle:
  the fingers push it, they do not draw it back - a person pulls it out (``chemlab robot person-tray-out
  buchi_speedextractore:collection_unit``, a person's step);
* no run starts without the unit on the fixture; the unit moves only while no run goes and the rack is down; a vial does not go into or
  out of ``vial_<n>`` by hand while the unit is in the instrument (under the hood and the needles).
"""
import os

from . import bridges as _B
from . import bridges_sep as _S
from .world import WorldError

FLAG = os.environ.get('CHEMLAB_E916_TRAY', '1') == '1'
IID = _S.PSE_IID
TRAY, TRAY_TYPE, TRAY_FAMILY = 'e916_collection_unit', 'labware.buchi_e916_collection_unit_053698', 'e916_collection_unit'
SLOT, STAND = 'collection_unit', 'tray_stand'
POSITIONS = tuple(str(k) for k in range(1, 7))
STROKE_M = 0.2135
"""The unit's way from the stand onto the fixture (Matterix e916_tray.py): pulled out, its vial positions stand 117 mm in front of the
collection hood's front face, where the hand over a vial clears the hood and the shield (the instrument's collision boxes)."""
PERSON_S = 30.0
"""Lab time of one person's step (an assumption, as world/bridges_pa800_tray.PERSON_S)."""
SLIDE_S = 20.0
"""Lab time of the push: the hand to the unit's front edge and a slow 0.14 m stroke (an assumption)."""
TRAY_SPEC = {'name_en': 'BUCHI SpeedExtractor E-916 collection unit 053698 (six 60 mL collection vials)', 'family': TRAY_FAMILY,
             'labware_class': 'collection_unit', 'fits': [TRAY_FAMILY], 'size_m': [0.332, 0.163, 0.155], 'empty_mass_kg': 1.646,
             'total_mass_kg': 1.646, 'franka_grasp_ok': False, 'stands_upright': True, 'closure': None, 'interior': {},
             'maker': 'BUCHI Labortechnik AG', 'catalogue_no': '053698',
             'note': 'dimensions and mass are assumptions (BUCHI publishes none); scripts/labware/e916_trays.py'}
ABOUT = {SLOT: 'holding fixture of the collection unit %s (BUCHI 053698), under the needles: the unit is pushed onto it from %s:%s; no run '
               'starts without it (operation manual 093218 sec. 6.4.1)' % (TRAY, IID, STAND),
         STAND: 'the collection unit %s pulled forward out of the collection compartment onto a loading plate flush with the base '
                'plate: its positions %s:1 ... %s:6 (from the left) stand in front of the collection hood, where vials go in from above'
                % (TRAY, TRAY, TRAY)}
_Cls = _S.SpeedExtractorBridge


def _tray(br):
    return br.world.containers.get(TRAY) if FLAG else None


def tray_in(br):
    t = _tray(br)
    return t is not None and t.location.get('instrument') == br.iid and t.location.get('slot') == SLOT


def tray_vials(br):
    """[(position, container)] of the vials standing in the unit, wherever it is."""
    t = _tray(br)
    out = []
    for c in br.world.containers.values():
        l = c.location
        if t is not None and l.get('on') == t.id and l.get('position'):
            out.append((l['position'], c))
        elif t is not None and tray_in(br) and l.get('instrument') == br.iid and str(l.get('slot') or '').startswith('vial_'):
            out.append((l['slot'][5:], c))
    return sorted(out, key=lambda pc: pc[0])


def _stock(br):
    w = br.world
    if not FLAG or TRAY in w.containers:
        return
    w.catalog().setdefault(TRAY_TYPE, dict(TRAY_SPEC))
    t = w.new_container(TRAY, TRAY_TYPE, {'instrument': br.iid, 'slot': SLOT},             # (on its holding fixture, as the instrument stands)
                        label='collection unit of %s (BUCHI 053698): six positions for closed 60 mL collection vials' % br.iid)
    t = t if t is not None else w.containers[TRAY]
    t.info['holds'] = [_S.PSE_VIAL_FAMILY]
    t.info['holds_text'] = 'a closed E-916 collection vial (60 mL, 049535)'
    t.info['hold_positions'] = list(POSITIONS)
    t.info['carried_with_load'] = True
    t.info['graspable'] = False                                # 332 mm wide, no handle: not carried (slid by the fingers, pulled out by a person)
    t.info['check_hold'] = lambda c, loc, _br=br: _check_hold(_br, c, loc)


def _check_hold(br, c, loc):
    if tray_in(br):
        raise WorldError('TRAY_IN', 'the collection unit %s is on the holding fixture of %s, under the collection hood and the needles: no hand '
                         'reaches its positions there.' % (TRAY, br.iid))
    if c.closure and c.cap != 'on':
        raise WorldError('NO_SEPTUM', '%s has no septum cap on: the needle seals through the septum.' % c.id, '`chemlab robot recap %s`.' % c.id)


def check_tray_move(br, what):
    rt = br._rt()
    if rt.phase == 'running' or rt.rack > 1e-9:
        raise WorldError('BUSY', '%s: the collection rack is up (a run is going): %s.' % (br.iid, what), 'wait for the run to end.')


def install(br):
    """The unit is on the holding fixture with its vials: each stands at vial_<position>."""
    t = _tray(br)
    vials = tray_vials(br)
    t.location = {'instrument': br.iid, 'slot': SLOT}
    moved = []
    for pos, c in vials:
        c.location = {'instrument': br.iid, 'slot': 'vial_' + pos}
        moved.append('%s (vial_%s)' % (c.id, pos))
    br.note(collection_unit='in', vials=moved)
    return moved


def take_out(br):
    """The unit leaves the fixture with its vials (the runtime's vial records are exchanged, as a vial taken out before)."""
    t = _tray(br)
    vials = tray_vials(br)
    if vials:
        _ORIG['on_remove'](br, vials[0][1], 'vial_' + vials[0][0])   # (vials.exchange: one exchange takes all six)
    moved = []
    for pos, c in vials:
        c.location = {'on': t.id, 'position': pos}
        moved.append('%s (%s)' % (c.id, pos))
    t.location = {'instrument': br.iid, 'slot': STAND}
    br.note(collection_unit='out', vials=moved)
    return moved


# ---------------------------------------------------------------- the bridge's hooks
_ORIG = {}


def _wrap():
    if not FLAG or _ORIG:
        return
    for name in ('__init__', 'check_place', 'check_remove', 'look_extra', 'on_remove'):
        _ORIG[name] = getattr(_Cls, name)
    _ORIG['before_invoke'] = getattr(_Cls, 'before_invoke', None)
    _Cls.slots = dict(_Cls.slots, **{SLOT: {'fits': (TRAY_FAMILY,), 'about': ABOUT[SLOT]}, STAND: {'fits': (TRAY_FAMILY,), 'about': ABOUT[STAND]}})
    for k in POSITIONS:
        s = dict(_Cls.slots['vial_%s' % k])
        s['about'] = ('collection position %s: a closed collection vial standing in position %s of the collection unit %s while the unit is on '
                      'the holding fixture (it receives the extract of cell %s); vials go in and out with the unit' % (k, k, TRAY, k))
        _Cls.slots['vial_%s' % k] = s
    _Cls.PASSIVE_SLOTS = tuple(_Cls.PASSIVE_SLOTS) + (SLOT, STAND)

    def __init__(self, world, iid, _o=_ORIG['__init__']):
        _o(self, world, iid)
        _stock(self)

    def check_place(self, c, slot, _o=_ORIG['check_place']):
        if slot in (SLOT, STAND) or c.type_id == TRAY_TYPE:
            raise WorldError('NOT_CARRIED', 'the collection unit %s is 332 mm wide and has no handle: the hand does not carry it; it slides on the '
                             'base plate between %s:%s and %s:%s.' % (TRAY, self.iid, STAND, self.iid, SLOT),
                             'usage: `chemlab robot slide %s %s:%s`.' % (TRAY, self.iid, SLOT))
        if str(slot).startswith('vial_') and _tray(self) is not None:
            raise WorldError('NO_ACCESS', '%s:%s is under the collection hood and the needles: a collection vial stands there in the collection '
                             'unit %s, which is filled at %s:%s (operation manual 6.4.1).' % (self.iid, slot, TRAY, self.iid, STAND))
        return _o(self, c, slot)

    def check_remove(self, c, slot, _o=_ORIG['check_remove']):
        if str(slot).startswith('vial_') and _tray(self) is not None:
            raise WorldError('NO_ACCESS', '%s stands in the collection unit on the holding fixture of %s, under the hood and the needles: no hand '
                             'reaches it there.' % (c.id, self.iid))
        return _o(self, c, slot)

    def look_extra(self, _o=_ORIG['look_extra']):
        out = list(_o(self))
        t = _tray(self)
        if t is not None:
            v = ', '.join('%s %s' % (p, c.id) for p, c in tray_vials(self)) or 'no vial'
            out.append('collection unit %s: %s; in it: %s' % (t.id, 'on the holding fixture' if tray_in(self) else 'pulled out (%s:%s)' % (self.iid, STAND), v))
        return out

    def before_invoke(self, cap, args, _o=_ORIG['before_invoke']):
        if _tray(self) is not None and not tray_in(self) and str(cap) == 'acquisition.start':
            raise WorldError('NO_TRAY', 'the collection unit of %s is not on its holding fixture (it is at %s:%s): it is not possible to start a run '
                             'in the absence of the tray (operation manual 6.4.1).' % (self.iid, self.iid, STAND))
        return _o(self, cap, args) if _o is not None else None

    def slide_guide(self, c, here, slot):
        """{'stroke_m', 'pull'} when ``c`` slides along a guide of this instrument from ``here`` to ``slot``, else None (world 'slide')."""
        if c.type_id != TRAY_TYPE or here.get('instrument') != self.iid:
            return None
        s0 = here.get('slot')
        if (s0, slot) == (STAND, SLOT):
            return {'stroke_m': STROKE_M, 'pull': False, 'what': 'from the loading plate onto the holding fixture'}
        if (s0, slot) == (SLOT, STAND):
            return {'stroke_m': STROKE_M, 'pull': True, 'what': 'off the holding fixture onto the loading plate'}
        return None

    def check_slide(self, c, slot):
        check_tray_move(self, 'the collection unit cannot move')

    def on_slide(self, c, slot):
        if slot == SLOT:
            moved = install(self)
            return 'the vials in it now stand at %s' % ', '.join(moved) if moved else 'no vial in it'
        moved = take_out(self)
        return 'with %s' % ', '.join(moved) if moved else 'it is empty'

    _Cls.__init__ = __init__
    _Cls.check_place = check_place
    _Cls.check_remove = check_remove
    _Cls.look_extra = look_extra
    _Cls.before_invoke = before_invoke
    _Cls.slide_guide = slide_guide
    _Cls.check_slide = check_slide
    _Cls.on_slide = on_slide


# ---------------------------------------------------------------- the robot's push (a plug-in robot verb; any bridge with slide_guide)
def slide(world, robot, verb, pos, opts):
    """chemlab robot slide OBJECT INSTRUMENT:SLOT: the closed, empty fingers push OBJECT along a guide of INSTRUMENT to SLOT."""
    if len(pos) != 2:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot slide OBJECT INSTRUMENT:SLOT (the gripper is empty).')
    c = world.container(pos[0])
    loc = world.parse_location(pos[1])
    iid = loc.get('instrument')
    if not iid or iid not in world.bridges:
        raise WorldError('BAD_TARGET', '%s is not a slot of an instrument.' % pos[1])
    b = world.bridges[iid]
    s1 = loc.get('slot')
    here = dict(c.location)
    if here.get('instrument') == iid and here.get('slot') == s1:
        raise WorldError('ALREADY_THERE', '%s already stands at %s:%s.' % (c.id, iid, s1))
    g = getattr(b, 'slide_guide', None)
    g = g(c, here, s1) if g is not None else None
    if not g:
        raise WorldError('NO_GUIDE', '%s at %s does not stand on a guide of %s that leads to %s:%s.' % (c.id, c.where(), iid, iid, s1))
    if robot.holding is not None:
        raise WorldError('HOLDING', 'the gripper holds %s: the push is made with the closed, empty fingers.' % robot.holding)
    st = world.station_of(loc)
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (iid, st, robot.station), '`chemlab robot goto %s` first.' % st)
    if g.get('pull'):
        raise WorldError('NO_HOLD_ON_OBJECT', '%s has no handle: the closed fingers push it %s, they do not draw it back.' % (c.id, 'away from the robot'))
    other = world.occupant(loc)
    if other is not None and other.id != c.id:
        raise WorldError('OCCUPIED', '%s:%s is taken by %s.' % (iid, s1, other.id))
    chk = getattr(b, 'check_slide', None)
    if chk is not None:
        chk(c, s1)
    riders = ['%s (%s)' % (o.id, o.location.get('position')) for o in world.containers.values() if o.location.get('on') == c.id]
    robot._spend(SLIDE_S, verb, {'container': c.id, 'instrument': iid, 'slot_from': here.get('slot'), 'slot_to': s1, 'from': here,
                                 'to': dict(loc), 'to_text': '%s:%s' % (iid, s1), 'stroke_m': g.get('stroke_m'), 'vials': riders, 'by': 'robot'})
    note = b.on_slide(c, s1) if hasattr(b, 'on_slide') else ''
    return 'pushed %s %s (%s:%s) with the closed fingers%s' % (c.id, g.get('what') or 'along the guide', iid, s1, ('; ' + note) if note else '')


# ---------------------------------------------------------------- a person's step out (verbs shared with the PA 800 tray)
def _parse(world, robot, verb, pos):
    br = (getattr(world, 'bridges', None) or {}).get(IID)
    if br is None or _tray(br) is None:
        raise WorldError('NO_INSTRUMENT', 'this lab has no SpeedExtractor E-916 with a collection unit item (%s).' % pos[0])
    st = world.station_of({'instrument': IID})
    if robot.station != st:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (IID, st, robot.station))
    return br


def person_out(world, robot, verb, pos, opts):
    br = _parse(world, robot, verb, pos)
    if not tray_in(br):
        raise WorldError('TRAY_OUT', 'the collection unit of %s is not on the holding fixture (%s stands at %s:%s).' % (IID, TRAY, IID, STAND))
    check_tray_move(br, 'the collection unit cannot come out')
    vials = ['%s (vial_%s)' % (c.id, p) for p, c in tray_vials(br)]
    robot._spend(PERSON_S, verb, {'container': TRAY, 'from': '%s:%s' % (IID, SLOT), 'at': '%s:%s' % (IID, STAND), 'vials': vials, 'by': 'person'})
    take_out(br)
    return 'a person pulled the collection unit %s off the holding fixture of %s (not the robot: it has no handle) onto %s:%s%s' % (
        TRAY, IID, IID, STAND, (', with ' + ', '.join(vials)) if vials else '; it is empty')


def person_in(world, robot, verb, pos, opts):
    _parse(world, robot, verb, pos)
    raise WorldError('NOT_A_PERSON_STEP', 'the collection unit %s goes onto the holding fixture under a push of the robot\'s fingers, not by a '
                     'person.' % TRAY, 'usage: `chemlab robot slide %s %s:%s`.' % (TRAY, IID, SLOT))


HELP = ('  slide OBJECT INSTRUMENT:SLOT   push OBJECT, which stands on a guide of INSTRUMENT, along it to SLOT with the closed, empty fingers '
        '(the E-916 collection unit from buchi_speedextractore:tray_stand onto buchi_speedextractore:collection_unit)',)

if FLAG:
    _wrap()
    _B.register_robot_verbs({'slide': slide}, HELP)
    from . import bridges_pa800_tray as _PA                 # the person-tray verbs are one pair for every instrument (routed by the argument)
    if hasattr(_PA, 'TRAY_HANDLERS'):
        _PA.TRAY_HANDLERS['%s:%s' % (IID, SLOT)] = {'person-tray-out': person_out, 'person-tray-in': person_in}
