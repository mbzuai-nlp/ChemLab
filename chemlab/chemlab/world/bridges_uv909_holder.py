"""The Metrohm 909 UV Digester's sample holder as the removable rack it is (
CHEMLAB_UV909_HOLDER=1, default on; 0 = the world as before).

909 UV Digester Manual 8.909.8001EN (local copy Chemistry-Sim/references/manuals/metrohm_909uv, never published; printed page numbers):
p.17 3.5 'Inserting the sample holder': 'Guide the sample holder on the mounting bracket into the wet end so that the slot between sample
positions 1 and 12 ends up located at the front at the lamp holder'; p.27 'Insert the sample holder into the wet end'; 'Only a fully filled
sample holder enables even temperature distribution to the samples.  If you use fewer than twelve samples, fill the remaining sample
vessels with distilled water'; p.28 'Remove the sample holder with the samples from the wet end'; p.47 '6.2041.240 Sample holder for 12
quartz sample vessels 12 mL ... Stainless steel (AISI 304), height 185 mm, outer diameter 100 mm'.

Before, the twelve positions ``metrohm_909uv:pos_1..12`` were seats inside the wet end that the robot filled one by one, under the wet end's
top plate where no hand reaches (tried in the simulator: level, the fingers into the wet end's wall; from above, the top plate).  Now:

* the holder is an item, ``uv909_sample_holder`` (catalog type labware.metrohm_909_sample_holder_6_2041_240; Chemistry-Sim
  scripts/labware/uv909_holders.py: its inner construction and mass are labelled assumptions).  It stands in the wet end
  (``metrohm_909uv:holder``) - as the instrument stands in the default lab, with the twelve vessels of the demonstration set - or on a pad,
  where the robot sets vessels into its positions (``robot place uv909_sample_holder:pos_1``) and takes them out;
* the robot carries it by its mounting bracket with the vessels in it (carried_with_load); in the wet end the vessels stand at
  ``metrohm_909uv:pos_<k>`` (position k of the holder) and the runtime digests them as before;
* it goes in only fully filled: twelve stoppered quartz vessels, each with liquid in it (distilled water in the unused ones), none over
  12 mL; it goes in and comes out only with the UV shield open, no digestion running and the fan's cooling over;
* no vessel goes into or out of ``metrohm_909uv:pos_<k>`` by hand (they go in and out with the holder), and no digestion starts without
  the holder in the wet end.
Not modelled (stated): the temperature sensor's insertion at position 6 (the runtime's single sample temperature stands for it)."""
import os

from . import bridges_digest as _D
from .world import WorldError

FLAG = os.environ.get('CHEMLAB_UV909_HOLDER', '1') == '1'
IID = _D.UV_IID
HOLDER, HOLDER_TYPE, HOLDER_FAMILY, HOLDER_FIT = ('uv909_sample_holder', 'labware.metrohm_909_sample_holder_6_2041_240', 'uv_sample_holder',
                                                  'metrohm_909_holder')
SLOT = 'holder'
POSITIONS = tuple(_D.UV_SLOTS)                      # pos_1 ... pos_12 (the holder's positions = the wet end's positions)
VESSEL_FAMILY = 'uv_digestion_vessel'
MIN_FILL_M3 = 1e-6
"""A position counts as filled with at least 1 mL of liquid in a stoppered vessel (an assumption: the manual says 'fully filled')."""
HOLDER_SPEC = {'name_en': 'Metrohm sample holder for 12 quartz sample vessels 12 mL (6.2041.240), 909 UV Digester', 'family': HOLDER_FAMILY,
               'labware_class': 'sample_holder', 'fits': [HOLDER_FIT], 'size_m': [0.100, 0.100, 0.185], 'empty_mass_kg': 0.288,
               'total_mass_kg': 0.288, 'franka_grasp_ok': True, 'stands_upright': True, 'closure': None, 'interior': {},
               'maker': 'Metrohm', 'catalogue_no': '6.2041.240',
               'note': 'height 185 mm, OD 100 mm, AISI 304 (manual p.47); the mounting bracket is the hook of manual Fig. 17-19; every other size and the mass are assumptions (scripts/labware/uv909_holders.py)'}
ABOUT = ('the wet end, where the sample holder %s (Metrohm 6.2041.240) goes in whole on its mounting bracket, the slot between positions 1 '
         'and 12 at the lamp holder (manual p.17); it goes in fully filled - twelve stoppered vessels, distilled water in the unused ones '
         '(p.27) - and comes out whole after the digestion (p.28); UV shield open' % HOLDER)
POS_ABOUT = ('position %d of the sample holder %s while it stands in the wet end (quartz vessels 6.2414.000, at most 12 mL each, PTFE '
             'stopper on; the vessel at position 6 holds the temperature sensor in the same sample); vessels go in and out with the holder, '
             'which is filled on the bench (%s:pos_%d)')
_Cls = _D.Metrohm909Bridge
_ORIG = {}


def _holder(br):
    return br.world.containers.get(HOLDER) if FLAG else None


def holder_in(br):
    h = _holder(br)
    return h is not None and h.location.get('instrument') == br.iid and h.location.get('slot') == SLOT


def riders(world):
    """[(position, container)] of the vessels standing in the holder, wherever it is."""
    out = []
    h = world.containers.get(HOLDER)
    for c in world.containers.values():
        l = c.location
        if h is not None and l.get('on') == HOLDER and l.get('position') in POSITIONS:
            out.append((l['position'], c))
        elif h is not None and h.location.get('instrument') == IID and h.location.get('slot') == SLOT and l.get('instrument') == IID \
                and l.get('slot') in POSITIONS:
            out.append((l['slot'], c))
    return sorted(out, key=lambda pc: int(pc[0].split('_')[1]))


def _stock(br):
    w = br.world
    if not FLAG or HOLDER in w.containers:
        return
    w.catalog().setdefault(HOLDER_TYPE, dict(HOLDER_SPEC))
    h = w.new_container(HOLDER, HOLDER_TYPE, {'instrument': br.iid, 'slot': SLOT},       # (in the wet end, as the instrument stands)
                        label='sample holder of %s (Metrohm 6.2041.240): twelve positions for the quartz sample vessels' % br.iid)
    h = h if h is not None else w.containers[HOLDER]
    h.info['holds'] = [VESSEL_FAMILY]
    h.info['holds_text'] = 'a Metrohm 12 mL quartz sample vessel (6.2414.000)'
    h.info['hold_positions'] = list(POSITIONS)
    h.info['carried_with_load'] = True
    h.info['check_hold'] = lambda c, loc, _br=br: _check_hold(_br, c, loc)


def _check_hold(br, c, loc):
    if holder_in(br):
        raise WorldError('HOLDER_IN', 'the sample holder %s stands in the wet end of %s: its positions are reached there only by taking the '
                         'holder out (manual p.28).' % (HOLDER, br.iid), '`chemlab robot pick %s` (UV shield open), set it on a pad.' % HOLDER)
    if _D.UV_FIT not in c.fits:
        raise WorldError('DOES_NOT_FIT', '%s (%s) does not go into the 909 sample holder: only the quartz vessels 6.2414.000 (normal glass does '
                         'not let the UV through, manual p.27).' % (c.id, c.info.get('name')), 'use a uv_vessel_* quartz vessel.')


def full_check(world):
    """None, or (code, message, hint) why the holder may not go into the wet end."""
    have = dict(riders(world))
    empty = [p for p in POSITIONS if p not in have]
    if empty:
        return ('NOT_FULL', 'the sample holder has no vessel at %s: only a fully filled sample holder goes in (manual p.27: fill the '
                'remaining vessels with distilled water).' % ', '.join(empty), 'set a quartz vessel with distilled water there.')
    dry = [c.id for p, c in have.items() if c.liquid_volume_phase_m3() < MIN_FILL_M3]
    if dry:
        return ('NOT_FULL', '%s hold no liquid: every position of the holder needs a filled vessel (manual p.27: distilled water in the unused '
                'ones).' % ', '.join(sorted(dry)), 'fill them with distilled water and stopper them.')
    open_ = [c.id for p, c in have.items() if not (c.closure and c.cap == 'on')]
    if open_:
        return ('NOT_STOPPERED', '%s %s open: put the PTFE stoppers on first (manual p.27).' % (', '.join(sorted(open_)), 'is' if len(open_) == 1 else 'are'),
                '`chemlab robot recap VESSEL` (standing on a pad).')
    over = [c.id for p, c in have.items() if c.fill_m3() > _D.UV_MAX_FILL_M3 * 1.02]
    if over:
        return ('OVERFILL', '%s hold more than 12 mL (manual p.26).' % ', '.join(sorted(over)), 'take some out.')
    return None


def _install(br):
    """The holder stands in the wet end: each vessel in it stands at pos_<k>."""
    moved = []
    for pos, c in riders(br.world):
        c.location = {'instrument': br.iid, 'slot': pos}
        moved.append('%s (%s)' % (c.id, pos))
    return moved


def _take_out(br, h):
    moved = []
    for pos, c in riders(br.world):
        c.location = {'on': h.id, 'position': pos}
        moved.append('%s (%s)' % (c.id, pos))
    return moved


def _wrap():
    if not FLAG or _ORIG:
        return
    for name in ('__init__', 'check_place', 'check_remove', 'on_place', 'on_remove', 'look_extra', 'holding'):
        _ORIG[name] = getattr(_Cls, name)
    _ORIG['before_invoke'] = getattr(_Cls, 'before_invoke', None)
    _Cls.slots = dict(_Cls.slots, **{SLOT: {'fits': (HOLDER_FIT,), 'about': ABOUT}})
    for i, s in enumerate(POSITIONS):
        _Cls.slots[s] = dict(_Cls.slots[s], about=POS_ABOUT % (i + 1, HOLDER, HOLDER, i + 1))
    _Cls.PASSIVE_SLOTS = tuple(_Cls.PASSIVE_SLOTS) + (SLOT,)

    def __init__(self, world, iid, _o=_ORIG['__init__']):
        _o(self, world, iid)
        _stock(self)

    def holding(self, slot=None, _o=_ORIG['holding']):
        """The vessels (the holder itself is the wet end's fitting, not a sample)."""
        return [c for c in _o(self, slot) if c.type_id != HOLDER_TYPE]

    def check_place(self, c, slot, _o=_ORIG['check_place']):
        if c.type_id == HOLDER_TYPE:
            if slot != SLOT:
                raise WorldError('DOES_NOT_FIT', 'the sample holder goes into the wet end whole (%s:%s), not into a position.' % (self.iid, SLOT))
            self._check_open('the sample holder does not go in now')
            bad = full_check(self.world)
            if bad:
                raise WorldError(*bad)
            return None
        if slot == SLOT:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes the sample holder %s (6.2041.240) only.' % (self.iid, SLOT, HOLDER))
        if slot in POSITIONS and _holder(self) is not None:
            raise WorldError('NO_ACCESS', '%s:%s is under the wet end\'s top plate: a vessel goes into position %s of the sample holder %s on the '
                             'bench, and the holder goes in whole (manual p.17, p.27).' % (self.iid, slot, slot[4:], HOLDER),
                             '`chemlab robot place %s:%s` with the holder on a pad.' % (HOLDER, slot))
        return _o(self, c, slot)

    def check_remove(self, c, slot, _o=_ORIG['check_remove']):
        if c.type_id == HOLDER_TYPE:
            self._check_open('the sample holder stays in')
            return None
        if slot in POSITIONS and _holder(self) is not None:
            raise WorldError('NO_ACCESS', '%s stands in the sample holder in the wet end of %s: the holder comes out whole with the samples '
                             '(manual p.28).' % (c.id, self.iid), '`chemlab robot pick %s` (UV shield open), set it on a pad.' % HOLDER)
        return _o(self, c, slot)

    def on_place(self, c, slot, _o=_ORIG['on_place']):
        if c.type_id == HOLDER_TYPE:
            moved = _install(self)
            self._sync('holder in (%s)' % ', '.join(moved))
            return 'the sample holder stands in the wet end; %s' % (', '.join(moved) or 'no vessel in it')
        return _o(self, c, slot)

    def on_remove(self, c, slot, _o=_ORIG['on_remove']):
        if c.type_id == HOLDER_TYPE:
            moved = _take_out(self, c)
            self._sync('holder out (%s)' % ', '.join(moved))
            return None
        return _o(self, c, slot)

    def look_extra(self, _o=_ORIG['look_extra']):
        out = list(_o(self))
        h = _holder(self)
        if h is not None:
            v = ', '.join('%s %s' % (p, c.id) for p, c in riders(self.world)) or 'no vessel'
            out.append('sample holder %s: %s; in it: %s' % (h.id, 'in the wet end' if holder_in(self) else 'out (%s)' % h.where(), v))
        return out

    def before_invoke(self, cap, args, _o=_ORIG['before_invoke']):
        if _holder(self) is not None and not holder_in(self) and str(cap) == 'acquisition.start':
            raise WorldError('NO_HOLDER', 'the sample holder %s is not in the wet end of %s (it is at %s): insert it, fully filled, before the '
                             'digestion (manual p.27).' % (HOLDER, self.iid, _holder(self).where()),
                             '`chemlab robot place %s:%s` with the holder in the gripper.' % (self.iid, SLOT))
        return _o(self, cap, args) if _o is not None else None

    _Cls.__init__ = __init__
    _Cls.holding = holding
    _Cls.check_place = check_place
    _Cls.check_remove = check_remove
    _Cls.on_place = on_place
    _Cls.on_remove = on_remove
    _Cls.look_extra = look_extra
    _Cls.before_invoke = before_invoke


def take_out_to(world, where):
    """A task's start (labtasks): the holder with its vessels out of the wet end onto ``where`` (a pad position) - the task's own item, set
    there before the task starts (the robot then works it on the bench)."""
    br = world.bridges.get(IID)
    h = world.containers.get(HOLDER)
    if br is None or h is None:
        raise WorldError('NO_HOLDER', 'this lab has no 909 sample holder item')
    if holder_in(br):
        _take_out(br, h)
    h.location = world.parse_location(where)
    br._sync('holder out at the start (%s)' % where)
    return h


if FLAG:
    _wrap()
