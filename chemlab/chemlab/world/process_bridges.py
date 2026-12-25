"""Bridges of the instruments that hold, weigh, dose, heat and dry containers (registered into bridges.BRIDGES on import).

Patterns follow Matterix (balance pan load = what stands on the pan; ``BridgedVesselLink`` for the IKA plate; ``BridgedDosingLink``
for the Quantos), so a container behaves the same on the fast lab's instruments as on Isaac's.
"""
from . import substances as S
from . import unitops as U
from .bridges import BRIDGES, Bridge
from .world import WorldError

import os as _os
MYA4_PERSON = _os.environ.get('CHEMLAB_MYA4_PERSON', '1') == '1'
"""world spec 'mya4_reflux_head': False takes the Reflux Head off the Mya 4 (vials / tubes only: Mya 4 manual
issue 16 6.7, a removable head is needed unless only vials or tubes are used); a person's step sets flasks in and out under the head
(world/bridges_mya4_person.py).  Off: the world as before."""

G = 9.80665


def _num(v, default=None):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default


# ======================================================================== balances
class BalanceBridge(Bridge):
    """A balance: what stands on the pan pushes its gross mass (container, cap if on, condensed contents) into the runtime -
    ``pan.set_load`` (OHAUS) or the contact force on the weighing cell (XPR, as the Matterix scene gives it).  The load follows
    the contents every step (evaporation shows on the display).  The draft shield must be open to put in or take out."""
    slots = {'pan': {'fits': None, 'about': 'weighing pan (inside the draft shield; a flask ring for round-bottom flasks, tared)'}}
    RBF_SLOTS = ('pan',)
    DOOR_SLOTS = ()            # state slots of the shield doors: (slot id, open threshold)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._last = None

    def after_read(self, values):
        """with a net weight read, the balance's tare and gross weight at that moment (net = gross - tare: a net
        reading taken against a known tare is the same weighing as the gross reading - checkers compare gross weights)."""
        if 'balance.net_kg' in values or 'display.weight' in values:
            ev = self.ev('balance.tare_kg', 'balance.gross_kg')
            return {'tare_kg': _num(ev.get('balance.tare_kg'), None), 'gross_kg': _num(ev.get('balance.gross_kg'), None)}
        return None

    def door_open(self):
        if not self.DOOR_SLOTS:
            return True
        ev = self.ev(*[s for s, _ in self.DOOR_SLOTS])
        return any(_num(ev.get(s), 0.0) >= th for s, th in self.DOOR_SLOTS)

    def _check_door(self, c, verb):
        if not self.door_open():
            raise WorldError('DOOR_CLOSED', 'the draft shield of %s is closed; the robot cannot reach the pan.' % self.iid,
                             'open a shield door first (see `chemlab describe %s`).' % self.iid)

    def check_place(self, c, slot):
        self._check_door(c, 'place')

    def check_remove(self, c, slot):
        self._check_door(c, 'remove')

    def push(self, kg):
        if self._last is not None and abs(kg - self._last) < 1e-9:
            return
        self._last = kg
        if 'pan.set_load' in self.inst.contract['capabilities']:
            r = self.ev_invoke('pan.set_load', {'mass_kg': kg})
            if r.get('status') != 'succeeded':
                self.note(push_failed=r.get('error'))
        else:
            h = self.host
            h._instances[self.inst.host.instance_id]['host_force_N'] = kg * G

    def load_kg(self):
        """Everything the pan carries: the containers on it and whatever stands on them (a reflux tube on a flask, a funnel on a
        suction flask)."""
        total, todo, seen = 0.0, list(self.holding('pan')), set()
        while todo:
            c = todo.pop()
            if c.id in seen:
                continue
            seen.add(c.id)
            total += c.gross_kg()
            todo += [o for o in self.world.containers.values() if o.location.get('on') == c.id]
        return total

    def on_place(self, c, slot):
        self.push(self.load_kg())
        return ''

    def on_remove(self, c, slot):
        c.location = {}                              # off the pan before the load is recomputed
        self.push(self.load_kg())

    def on_fill(self, c, slot):
        self.push(self.load_kg())

    def post_step(self, dt):
        if self.holding('pan'):
            self.push(self.load_kg())


class XPRBridge(BalanceBridge):
    from . import layout as _L52
    if getattr(_L52, 'XPR_ERGOCLIP', False):   #
        slots = {'pan': dict(BalanceBridge.slots['pan'], about=BalanceBridge.slots['pan']['about'][:-1] + '; for a syringe with its needle '
                             'on the ErgoClip Syringe holder 30460859, tared: the syringe stands in it needle down and goes in from above, '
                             'through the top door - the chamber is 160 mm wide, too short for it lying)')}
    if getattr(_L52, 'XPR_ERGOCLIP_BASKET', False):   #
        _pan100 = locals().get('slots', BalanceBridge.slots)['pan']
        slots = {'pan': dict(_pan100, about=_pan100['about'][:-1] + '; for a round-bottom tube the ErgoClip basket small 11106747, tared: '
                             'the tube leans in it and goes in from above, through the top door)')}
    DOOR_SLOTS = (('door.left.opening_m', 0.05), ('door.right.opening_m', 0.05), ('door.top.opening_m', 0.05))

    # CHEMLAB_XPR_BASKET_ITEM, 0 = before: the ErgoClip basket small as a loose item of the
    # world (add_xpr_tube_basket below).  Only a bridge that got the item has the slot CLIP_SLOT; every other world is as before.
    CLIP_SLOT = 'ergoclip'

    def _clip(self):
        """The accessory clipped on the pan (the tube basket), or None."""
        h = self.holding(self.CLIP_SLOT) if self.CLIP_SLOT in self.slots else []
        return h[0] if h else None

    def _clip_items(self):
        return [c for c in self.world.containers.values() if (c.info.get('pan_holder') or {}).get('instrument') == self.iid]

    def _goes_in(self, c, k):
        """Container c's body goes into holder k's opening (catalog 'outer' diameter against the holder's inside width)."""
        d = (self.world.type_info(c.type_id).get('outer') or {}).get('diameter_m')
        return d is not None and d <= k.info['pan_holder']['inside_m'] + 1e-9

    def load_kg(self):
        k = self._clip()
        return super().load_kg() + (k.gross_kg() if k is not None else 0.0)

    def post_step(self, dt):
        if self.holding('pan') or self._clip() is not None:
            self.push(self.load_kg())

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if self.CLIP_SLOT not in self.slots:
            return
        k = self._clip()
        if slot == self.CLIP_SLOT:
            Bridge.check_place(self, c, slot)
            on = self.holding('pan')
            if on:
                raise WorldError('PAN_OCCUPIED', '%s stands on the pan of %s: the basket clips onto the empty pan.' % (on[0].id, self.iid),
                                 'take %s off the pan first.' % on[0].id)
            return
        if slot != 'pan':
            return
        if (c.info.get('pan_holder') or {}).get('instrument') == self.iid:
            raise WorldError('CLIP_POSITION', 'the tube basket %s goes on the pan at its clip-on position, %s:%s.' % (c.id, self.iid, self.CLIP_SLOT),
                             '`chemlab robot place %s:%s`.' % (self.iid, self.CLIP_SLOT))
        if k is not None and not self._goes_in(c, k):
            mm = k.info['pan_holder']['inside_m'] * 1e3
            raise WorldError('HOLDER_ON_PAN', 'the tube basket %s is clipped on the pan of %s: its %.0f x %.0f mm opening does not take %s.' % (
                k.id, self.iid, mm, mm, c.id), 'take the basket off first (`chemlab robot pick %s`, set it on a free pad); it goes back at '
                '%s:%s.' % (k.id, self.iid, self.CLIP_SLOT))
        if k is None and not c.info.get('stands_upright', True):
            hs = [h for h in self._clip_items() if self._goes_in(c, h)]
            if hs:
                raise WorldError('NO_STABLE_SUPPORT', '%s does not stand on the flat pan of %s, and the tube basket %s is off the pan (%s).' % (
                    c.id, self.iid, hs[0].id, hs[0].where()), 'the basket goes back at %s:%s.' % (self.iid, self.CLIP_SLOT))

    def check_remove(self, c, slot):
        super().check_remove(c, slot)
        if slot == self.CLIP_SLOT and self.CLIP_SLOT in self.slots:
            on = self.holding('pan')
            if on:
                raise WorldError('SOMETHING_IN_IT', '%s stands in the basket %s.' % (on[0].id, c.id), 'take %s out first.' % on[0].id)


XPR_BASKET_ITEM = _os.environ.get('CHEMLAB_XPR_BASKET_ITEM', '1') == '1'
XPR_BASKET_TYPE = 'labware.mt_ergoclip_basket_small_11106747'
XPR_BASKET_INSIDE_M = 0.032 - 2 * 0.0005
"""The basket's inside width: the maker's 32 x 32 mm plan (XPR reference manual 10.1) less two sheets of 0.5 mm (the labware catalog's
labelled photo reading; the maker publishes no sheet thickness)."""


def add_xpr_tube_basket(world, cid='tube_basket_1', iid='mt_xpr204e'):
    """(hg_water_2: the basket comes off the pan before the quartz boat is weighed, and goes back after) the
    XPR204E's tube holder as a loose item of this world - the METTLER TOLEDO ErgoClip basket small (material no. 11106747, 'tare container
    holder for test, centrifuge or small plastic tubes, 32 x 32 mm', XPR reference manual 10.1; catalog XPR_BASKET_TYPE, 28.35 g).  It is
    clipped on the pan at IID:ergoclip (a second slot of this bridge only).  What follows from it, as facts of the world: with the basket
    on, the pan takes only what goes into its opening (it stands in the basket: the place stays IID:pan) and the balance carries the
    basket too; with it off, a tube that does not stand on its own has no support on the flat pan; the basket goes on only with the pan
    empty and comes off only when empty.  Returns the container, or None (flag off / no such balance in this lab)."""
    b = world.bridges.get(iid)
    if not XPR_BASKET_ITEM or not isinstance(b, XPRBridge):
        return None
    inside = XPR_BASKET_INSIDE_M
    b.slots = dict(b.slots)                                           # this bridge only
    pan = b.slots['pan']
    cut = pan['about'].rfind('; for a round-bottom tube the ErgoClip basket small')
    about = (pan['about'][:cut] if cut > 0 else pan['about'][:-1]) + (
        '; the tube basket %s - ErgoClip basket small 11106747, %.0f x %.0f mm inside, a loose accessory clipped on the pan at %s:%s: a '
        'tube set on the pan stands in it; the balance carries the basket too; anything that does not go into it needs the basket taken '
        'off first)' % (cid, inside * 1e3, inside * 1e3, iid, b.CLIP_SLOT))
    b.slots['pan'] = dict(pan, about=about)
    b.slots[b.CLIP_SLOT] = {'fits': ('balance_holder',), 'about': 'the clip-on position of the tube basket on the weighing pan (inside the '
                            'draft shield; the pan must be empty when the basket goes on or comes off)'}
    c = world.new_container(cid, XPR_BASKET_TYPE, {'instrument': iid, 'slot': b.CLIP_SLOT},
                            label='tube basket of the XPR204E (ErgoClip basket small 11106747; holds a tube upright on the pan)')
    c.info['graspable'] = True                                        # across its 32 mm walls (the catalog flag is for the fixed holder)
    c.info['pan_holder'] = {'instrument': iid, 'inside_m': inside}
    b.push(b.load_kg())                                               # the balance carries it from the start
    return c


class OhausBridge(BalanceBridge):
    DOOR_SLOTS = (('doors.open_fraction', 0.5), ('door.top.opening_m', 0.05))   # the PX224E top door (runtime 1.2.3)


class OhausOpenBridge(BalanceBridge):
    """A precision balance without a draft shield."""


# ======================================================================== IKA hotplate stirrer
class IkaPlateBridge(Bridge):
    """IKA RCT digital: a vessel on the plate is registered with the runtime's own ``vessel.place`` (its thermal model: the
    charge's heat capacity, the plate, the probe), as Matterix ``BridgedVesselLink`` does.  The runtime holds one pure liquid
    in one of its vessel types, so the vessel goes in as its main liquid with the container's liquid volume.  The container
    takes the runtime's charge temperature (capped at its mixture's bubble point when open) and its stirring; evaporation and
    boiling are the world's (unitops.evaporate with the plate as the heat source, UA_W_K) for the container's own opening and
    contents - a capped container loses nothing, and a capped one on a plate hotter than its bubble point is the world's
    closed-vessel safety event.  The runtime's own pure liquid evaporates in its model; when it has lost more than
    REREGISTER_SHARE of its charge the vessel is registered again from the ledger (otherwise its stir bar would run dry)."""
    slots = {'plate': {'fits': None, 'about': 'heating plate (one vessel, magnetic stir bar included)'}}
    VESSELS = {'labutopia.beaker_250ml': 'beaker_250ml', 'labutopia.beaker_600ml': 'beaker_600ml'}
    UA_W_K = 2.0                 # plate-to-vessel heat transfer when boiling (assumption, a 20-250 mL vessel on a 135 mm plate)
    REREGISTER_SHARE = 0.25

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._liquids = None
        self._reg_kg = None
        self._last_loss = None

    def liquids(self):
        if self._liquids is None:
            import json
            p = S.CHEMSIM_ROOT / 'assets' / 'expansion_batch05' / 't4_measure' / 'ika_plate_rctdigital' / 'liquid_templates.json'
            self._liquids = set(json.loads(p.read_text(encoding='utf-8'))['substances'])
        return self._liquids

    def op_invoke(self, cap, args):
        from ..labbackend import OPERATOR
        b = self.world.backend
        return b._invoke_raw(self.inst, OPERATOR, cap, args, self.request_id(cap))

    def _register(self, c):
        liquid, _, _ = c.phases()
        known = {sid: m for sid, m in liquid.items() if sid in self.liquids()}
        main = max(known, key=known.get) if known else 'water'
        vol = max(c.liquid_volume_phase_m3(), 1e-6)
        vessel = self.VESSELS.get(c.type_id, 'beaker_250ml')
        args = {'vessel': vessel, 'substance_id': main, 'volume_m3': vol, 'initial_k': c.temperature_K, 'stir_bar_length_m': 0.04}
        r = self.op_invoke('vessel.place', args)
        self.note(container=c.id, vessel_place=args, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._reg_kg = _num((self.truth().get('liquid') or {}).get('mass_kg'))
        return r

    def on_place(self, c, slot):
        if not c.masses:
            return 'the vessel is empty: the plate heats nothing yet'
        r = self._register(c)
        if r.get('status') != 'succeeded':
            return 'the plate model did not take the vessel (%s)' % ((r.get('error') or {}).get('code'))
        return ''

    def on_remove(self, c, slot):
        r = self.op_invoke('vessel.remove', {})
        self.note(container=c.id, vessel_remove=r.get('status'))
        self._reg_kg = None

    def on_fill(self, c, slot):
        self.op_invoke('vessel.remove', {})
        self._register(c)

    def truth(self):
        return self.ev('truth.process').get('truth.process') or {}

    def environment(self, c, slot):
        t = self.truth()
        charge, plate = _num(t.get('charge_k')), _num(t.get('plate_k'))
        stirred = bool(t.get('bar_coupled')) and _num(t.get('bar_rad_s'), 0.0) > 0.5
        tb = U.bubble_point(c)
        temp = charge if charge is not None else c.temperature_K
        if tb is not None and not (c.closure and c.cap == 'on'):
            temp = min(temp, tb)
        return {'temperature_K': temp, 'stirred': stirred, 'source_K': plate, 'ua_w_k': self.UA_W_K}

    def post_step(self, dt):
        cs = self.holding('plate')
        if not cs or not cs[0].masses:
            return
        have = _num((self.truth().get('liquid') or {}).get('mass_kg'))
        if self._reg_kg and have is not None and have < (1.0 - self.REREGISTER_SHARE) * self._reg_kg:
            self.op_invoke('vessel.remove', {})
            self._register(cs[0])


def remove_vapour(c, kg):
    """Take kg of vapour out of container c, split by the vapour composition y_i ~ x_i p_i*(T) (Raoult) of its liquid."""
    n = U.liquid_moles(c)
    tot = sum(n.values())
    if tot <= 0 or kg <= 0:
        return {}
    w = {sid: x / tot * (S.vapor_pressure(sid, c.temperature_K) or 0.0) * S.molar_mass(sid) for sid, x in n.items()}
    ws = sum(w.values())
    if ws <= 0:
        return {}
    out = {}
    for sid, wi in w.items():
        got = min(kg * wi / ws, c.mass(sid))
        if got > 0:
            c.add(sid, -got)
            out[sid] = got
    return out


# ======================================================================== Radleys Mya 4 reaction station
class Mya4Bridge(Bridge):
    """Radleys Mya 4: four independent zones.  A vessel set into a zone is declared to the runtime with its capacity and fill
    volume and its liquid's temperature (``vessel.configure``; runtime 1.2.5: with the zone's temperature control and stirring
    off, at any block temperature).  The zone's liquid
    temperature drives the container, the block is its heat source (block-liquid conductance 6 W/K, the runtime's own
    assumption).

    Reflux (Mya 4 operating manual issue 16, printed pages): the Reflux Head (RR40402) sits bolted over
    the zones (p.21-22).  A round-bottom flask refluxes only when it carries a standard reflux tube (RR99918/1, catalog family
    ``reflux_tube``, standing on the flask: location {'on': flask}), the zone's reflux insert is seated in the head (slot
    head_N holds a ``mya4_reflux_insert`` part) and the coolant flows: in the Reflux Head the tube is actively cooled and acts
    as the condenser (p.58), "all of the reflux inserts [must be] inserted and fully seated" (p.35), the coolant flow is
    essential for refluxing (p.23).  Then vapour returns, nothing is lost.  Anything else is an open neck: the world's own
    evaporation (unitops.evaporate - headspace diffusion below the bubble point, heat-limited boiling with the block as heat
    source at it), so the solvent of a flask heated near or above its boiling point leaves.  A flask with its tube goes into or
    out of a zone only with that zone's reflux insert pulled out (p.35 photo; p.69 step 6: the assembly is angled into the insert
    under the fixed head); the tube is fitted to the flask before it goes in (p.59-61, then p.69; the robot refuses it in a zone).
    Vials and tubes take no reflux tube (p.19: no head is needed for them; p.58 tubes for flasks): a capped vial keeps its
    vapour, an open one evaporates.  Without the catalog types of the parts (an older catalog) the zone refluxes whenever the
    coolant flows, as before."""
    # the aluminium inserts the default lab keeps in the zones (Mya 4 operating manual issue 16, p.56-57; one vessel per zone):
    # RR40426 1 x 24 mm vials/tubes, RR40436 50 mL and RR40438 100 mL round-bottom flasks (Radleys Carousel 6 Plus RBFs)
    INSERTS = {'zone_1': ('RR40426', 'vial', 0.024), 'zone_2': ('RR40426', 'vial', 0.024),
               'zone_3': ('RR40436', 'round_bottom_flask', 5e-5), 'zone_4': ('RR40438', 'round_bottom_flask', 1e-4)}
    ZONE_SLOTS = {z: {'fits': None, 'about': 'reaction zone %s with insert %s (%s), Reflux Head above: %s' % (
        z[-1], ins, 'a vial or tube up to 24 mm' if kind == 'vial' else 'a %g mL round-bottom flask' % (cap * 1e6),
        'no reflux tube for vials - a capped vial keeps its vapour, an open one evaporates' if kind == 'vial' else
        'it refluxes only with a reflux tube (RR99918/1) on the flask, the reflux insert seated at head_%s and the coolant on '
        '(manual p.35, p.58-61); the flask with its tube goes in and out angled, with that insert pulled out (p.69)' % z[-1])}
        for z, (ins, kind, cap) in INSERTS.items()}
    # the Reflux Head's four reflux inserts (manual p.21: one per zone, front of the head); a head slot holding one = seated
    HEADS = {'head_%d' % i: 'zone_%d' % i for i in range(1, 5)}
    HEAD_SLOTS = {h: {'fits': ['mya4_reflux_insert'], 'about': 'Reflux Head bore of zone %s: its reflux insert seats here (seated: '
                      'it closes the bore around a flask\'s reflux tube, which the cooled head then cools - the condenser, p.35, '
                      'p.58; pulled out (pick it): a flask with its reflux tube can be angled in or out, but nothing condenses)' % h[-1]}
                  for h in HEADS}
    PASSIVE_SLOTS = tuple(HEADS)
    REFLUX_TUBE_FAMILY = 'reflux_tube'
    REFLUX_INSERT_FAMILY = 'mya4_reflux_insert'
    RBF_SLOTS = tuple(z for z, (_, kind, _) in INSERTS.items() if kind == 'round_bottom_flask')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._bp_sent = {}
        self._person = False        # mya-1: a person's step (bridges_mya4_person) pulls and seats the reflux insert itself
        self.head_on = not (MYA4_PERSON and world.spec.get('mya4_reflux_head', True) is False)
        # the default lab's Reflux Head comes with its four reflux inserts seated (world spec 'mya4_reflux_inserts_missing': the
        # zone numbers whose insert is not there, for task worlds)
        tid = world.find_type({'family': self.REFLUX_INSERT_FAMILY})
        self.reflux_parts = tid is not None
        skip = world.spec.get('mya4_reflux_inserts_missing') or ()
        if tid is not None and self.head_on:
            for h in self.HEADS:
                cid = 'mya4_reflux_insert_%s' % h[-1]
                if cid not in world.containers and int(h[-1]) not in skip:
                    world.new_container(cid, tid, {'instrument': iid, 'slot': h},
                                        label='reflux insert %s of the Mya 4 Reflux Head (seated in the bore of zone %s)' % (h[-1], h[-1]))

    @property
    def slots(self):
        """The zones and the head bores, each with what stands in it now (``chemlab robot look radleys_mya4``)."""
        out = {}
        for z, e in self.ZONE_SLOTS.items():
            out[z] = dict(e)
            if not getattr(self, 'head_on', True):
                out[z]['about'] = out[z]['about'].split(', Reflux Head above: ')[0] + (
                    ', no Reflux Head on (taken off: only vials or tubes are used, Mya 4 manual 6.7): nothing condenses over the zone')
            c = self.world.occupant({'instrument': self.iid, 'slot': z}) if self.world.containers else None
            if c is not None and c.family == 'round_bottom_flask' and self.reflux_parts:
                t = self._tube(c)
                ok = self._seated(z)
                out[z]['about'] += ' | now: %s, reflux insert %s' % ('reflux tube %s fitted' % t.id if t else 'no reflux tube (open neck)',
                                                                    'seated' if ok else 'pulled out')
        if self.reflux_parts and getattr(self, 'head_on', True):
            out.update({h: dict(e) for h, e in self.HEAD_SLOTS.items()})
        return out

    def _tube(self, c):
        """The reflux tube standing on container c (None if none)."""
        if c is None:
            return None
        for o in self.world.containers.values():
            if o.location.get('on') == c.id and o.family == self.REFLUX_TUBE_FAMILY:
                return o
        return None

    def _seated(self, zone):
        """Is the reflux insert of this zone seated in the head (True when the catalog has no reflux parts: the old model)."""
        if not getattr(self, 'head_on', True):
            return False
        if not self.reflux_parts:
            return True
        o = self.world.occupant({'instrument': self.iid, 'slot': 'head_%s' % zone[-1]})
        return o is not None and o.family == self.REFLUX_INSERT_FAMILY

    def _refluxes(self, c, zone):
        """Does the vapour of container c in this zone return (before the coolant is checked)."""
        if not getattr(self, 'head_on', True):
            return False
        if not self.reflux_parts:
            return True
        return c.family == 'round_bottom_flask' and self._tube(c) is not None and self._seated(zone)
    UA_W_K = 6.0
    MIN_FILL_M3 = 1e-6            # the runtime's vessel.configure takes fill volumes of 1 mL to 400 mL
    LIQ_T_MIN_K, LIQ_T_MAX_K = 243.15, 453.15     # vessel.configure liquid_temperature_K range (radleys_mya4 1.2.5 schema)
    BP_RESEND_K = 0.05            # tell the runtime the vessel's boiling point again when it moved this much

    def _boiling_point(self, c, slot):
        """Tell the runtime the bubble point of the zone's liquid (sim.set_liquid_boiling_point, Mya 4 1.2.4): its liquid
        temperature then stops there and the rest of the heat boils (the display and wait-temp plateau as at a real reflux)."""
        from . import unitops as U
        tb = U.bubble_point(c) if c is not None and c.masses else None
        tb = tb if tb is not None and 200.0 <= tb <= 700.0 else None
        last = self._bp_sent.get(slot, 'unset')
        if last != 'unset' and ((tb is None and last is None) or (tb is not None and last is not None and abs(tb - last) < self.BP_RESEND_K)):
            return
        zi = int(slot.split('_')[1]) - 1
        try:
            self.host_call('host_set_liquid_boiling_point', instance_id=self.inst.host.instance_id, zone_index=zi, boiling_point_K=tb)
            self._bp_sent[slot] = tb
        except Exception as exc:                                            # noqa: BLE001 - an older runtime without the call
            self.note(boiling_point_call_failed=str(exc), zone=slot)
            self._bp_sent[slot] = tb

    def op_invoke(self, cap, args):
        from ..labbackend import OPERATOR
        return self.world.backend._invoke_raw(self.inst, OPERATOR, cap, args, self.request_id(cap))

    def check_place(self, c, slot):
        if not getattr(self, 'head_on', True) and (slot in self.HEADS or c.family == self.REFLUX_INSERT_FAMILY):
            raise WorldError('NO_REFLUX_HEAD', 'the Reflux Head is off the Mya 4 (only vials or tubes are used here): there is no bore for a reflux '
                             'insert.', 'the zones are %s:zone_1 ... zone_4.' % self.iid)
        if slot in self.HEADS:
            if c.family != self.REFLUX_INSERT_FAMILY:
                raise WorldError('DOES_NOT_FIT', '%s:%s is the bore of zone %s in the Reflux Head: only its reflux insert seats there.' % (
                    self.iid, slot, slot[-1]), 'the zone itself is %s:%s.' % (self.iid, self.HEADS[slot]))
            return
        if c.family == self.REFLUX_INSERT_FAMILY:
            raise WorldError('DOES_NOT_FIT', 'a reflux insert seats in the Reflux Head, not in a zone.',
                             'place it at %s:head_%s (or head_1 ... head_4).' % (self.iid, slot[-1]))
        tube = self._tube(c) if self.reflux_parts else None
        if tube is not None and self._seated(slot) and not getattr(self, '_person', False):
            ins = self.world.occupant({'instrument': self.iid, 'slot': 'head_%s' % slot[-1]})
            raise WorldError('REFLUX_INSERT_SEATED', '%s carries reflux tube %s, but the reflux insert of zone %s is seated in the Reflux '
                             'Head: the tube cannot pass into the bore (Mya 4 manual p.35, p.69: the flask is angled in with the insert out).' % (
                                 c.id, tube.id, slot[-1]),
                             'set the flask down, pull the insert out (`chemlab robot pick %s`, set it aside), put the flask in, then seat '
                             'the insert again (`chemlab robot place %s:head_%s`).' % (ins.id, self.iid, slot[-1]))
        if not c.capacity_m3:
            raise WorldError('DOES_NOT_FIT', '%s has no known capacity for a Mya 4 zone.' % c.id)
        ins, kind, size = self.INSERTS[slot]
        if kind == 'round_bottom_flask':
            ok = c.family == 'round_bottom_flask' and abs(c.capacity_m3 - size) < 0.1 * size
        else:
            ok = (c.family in ('vial', 'tube') or 'vial' in c.fits) and (c.info.get('od_m') or 1.0) <= size + 5e-4
        if not ok:
            fit = [z for z, (_, k, sz) in self.INSERTS.items() if (k == 'round_bottom_flask' and c.family == k and
                                                                    abs(c.capacity_m3 - sz) < 0.1 * sz)
                   or (k == 'vial' and c.family != 'round_bottom_flask' and (c.info.get('od_m') or 1.0) <= sz + 5e-4)]
            raise WorldError('DOES_NOT_FIT', '%s (%s) does not fit the insert of %s (%s: %s).' % (
                c.id, c.info.get('name'), slot, ins, self.slots[slot]['about'].split('(')[1].split(')')[0]),
                'zones that take it: %s.' % ', '.join(fit) if fit else 'the Mya 4 takes vials up to 24 mm and 50 / 100 mL round-bottom flasks.')
        zi = int(slot.split('_')[1]) - 1
        fill = min(max(c.fill_m3(), self.MIN_FILL_M3), c.capacity_m3)     # an empty vessel is declared with the runtime's least fill
        # radleys_mya4 1.2.5 : a vessel can be changed at any block temperature once the zone's temperature
        # control and stirring are off (manual p.8: only a burn warning); the new liquid comes in at its own temperature
        t_liq = min(self.LIQ_T_MAX_K, max(self.LIQ_T_MIN_K, c.temperature_K))
        r = self.op_invoke('vessel.configure', {'zone_index': zi, 'capacity_m3': c.capacity_m3, 'fill_volume_m3': fill,
                                                'liquid_temperature_K': t_liq})
        self.note(container=c.id, zone=slot, configure=r.get('status'), error=r.get('error'))
        if r.get('status') != 'succeeded':
            err = r.get('error') or {}
            if err.get('code') == 'INVALID_ARGUMENT':
                raise WorldError('DOES_NOT_FIT', 'zone %d of %s cannot take %s (capacity %g mL, contents %g mL): %s.' % (
                    zi + 1, self.iid, c.id, c.capacity_m3 * 1e6, c.fill_m3() * 1e6, err.get('message') or err.get('code')),
                    'the Mya 4 holds vessels of 2-400 mL.')
            raise WorldError('ZONE_NOT_READY', 'zone %d of %s does not take a new vessel now (%s: %s).' % (
                zi + 1, self.iid, err.get('code'), err.get('message') or 'the zone is busy'),
                'switch the zone\'s temperature control and stirring off (and stop a running programme) first.')

    def _zone(self, slot):
        n = slot.split('_')[1]
        ks = ['zone_%s.thermal.indicated_liquid_temperature_k' % n, 'zone_%s.thermal.indicated_temperature_k' % n,
              'zone_%s.stirring.enabled' % n, 'zone_%s.stirring.actual_rad_s' % n, 'cooling.available', 'cooling.flow_m3_s']
        ev = self.ev(*ks)
        return [ev.get(k) for k in ks]

    def environment(self, c, slot):
        if slot in self.HEADS:                          # a reflux insert in the water-cooled head: room temperature
            return {'target_K': self.world.ambient_K}
        if not hasattr(self, '_bp_sent'):
            self._bp_sent = {}
        self._boiling_point(c, slot)
        liq, block, st_on, st_rad, cool, flow = self._zone(slot)
        if bool(cool) and _num(flow, 0.0) > 0 and self._refluxes(c, slot):
            c.attachments.add('condenser')
        else:
            c.attachments.discard('condenser')
        env = {'stirred': bool(st_on) and _num(st_rad, 0.0) > 0.5, 'source_K': _num(block), 'ua_w_k': self.UA_W_K}
        if _num(liq) is not None:
            env['temperature_K'] = _num(liq)
        return env

    def check_remove(self, c, slot):
        if slot in self.HEADS:                          # pulling a reflux insert out by its knob: the head is water-cooled
            return None
        tube = self._tube(c) if self.reflux_parts else None
        if tube is not None and self._seated(slot) and not getattr(self, '_person', False):
            ins = self.world.occupant({'instrument': self.iid, 'slot': 'head_%s' % slot[-1]})
            raise WorldError('REFLUX_INSERT_SEATED', 'reflux tube %s of %s is held in the Reflux Head by the seated reflux insert of zone %s.' % (
                tube.id, c.id, slot[-1]), 'pull the insert out first (`chemlab robot pick %s`, set it aside), then take the flask out '
                                          '(angled, Mya 4 manual p.69).' % ins.id)
        return None

    def on_place(self, c, slot):
        """What the agent sees when it sets something in: the reflux set-up of the zone (manual p.35, p.58)."""
        if not self.reflux_parts:
            return ''
        if slot in self.HEADS:
            z = self.HEADS[slot]
            occ = self.world.occupant({'instrument': self.iid, 'slot': z})
            t = self._tube(occ)
            return 'the reflux insert is seated in the bore of zone %s%s' % (
                z[-1], ('; it closes around reflux tube %s of %s' % (t.id, occ.id)) if t is not None else '')
        if c.family != 'round_bottom_flask':
            return ''
        if not getattr(self, 'head_on', True):
            return 'no Reflux Head on the Mya 4: nothing condenses over %s (heated, its solvent evaporates)' % c.id
        t = self._tube(c)
        if t is None:
            return ('no reflux tube on %s: its neck is open under the Reflux Head, so heated its solvent evaporates (a standard flask '
                    'refluxes in the Reflux Head only through a reflux tube, manual p.58)' % c.id)
        if not self._seated(slot):
            return ('reflux tube %s stands in the bore of zone %s with the reflux insert out: nothing condenses until the insert is '
                    'seated (place it at %s:head_%s, manual p.35)' % (t.id, slot[-1], self.iid, slot[-1]))
        return ''

    def on_remove(self, c, slot):
        if slot in self.HEADS:
            return None
        c.attachments.discard('condenser')
        if not hasattr(self, '_bp_sent'):
            self._bp_sent = {}
        self._boiling_point(None, slot)


# ======================================================================== BINDER VD 56 vacuum drying oven
class VD56Bridge(Bridge):
    """BINDER VD 56: open containers on its shelves dry at the chamber's temperature and pressure (evaporation at the reduced
    pressure, unitops.evaporate: below the bubble point the film model, above it boiling with the shelf as heat source,
    shelf-to-vessel UA 1 W/K in vacuum, an assumption).  The door must be open to put in or take out."""
    slots = {'shelf_%d' % i: {'fits': None, 'about': 'shelf position %d' % i} for i in range(1, 7)}
    UA_W_K = 1.0

    def _door_open(self):
        return (_num(self.ev('door.angle_rad').get('door.angle_rad'), 0.0) or 0.0) >= 1.2

    def check_place(self, c, slot):
        if not self._door_open():
            raise WorldError('DOOR_CLOSED', 'the door of %s is closed.' % self.iid, 'open it first (door.set_angle or the door handle).')

    check_remove = check_place

    def environment(self, c, slot):
        ev = self.ev('thermal.indicated_temperature_k', 'pressure.indicated_pressure_pa')
        T = _num(ev.get('thermal.indicated_temperature_k'), self.world.ambient_K)
        P = _num(ev.get('pressure.indicated_pressure_pa'), S.P_ATM_PA)
        return {'source_K': T, 'p_env': max(P, 1.0), 'ua_w_k': self.UA_W_K}


# ======================================================================== METTLER TOLEDO Quantos
class QuantosBridge(Bridge):
    """Quantos Q2: a dosing head in the head slot and a container on the balance pan are loaded into the runtime
    (``host_load_head`` / ``host_load_container``); the powder the runtime doses is booked from the head's ledger into the
    container's with the head's composition (Matterix ``BridgedDosingLink``).  The front door must be open to put in or take
    out; a locked head stays in."""
    slots = {'head': {'fits': ('quantos_head_slot', 'dosing_head'), 'about': 'dosing-head holder'},
             'pan': {'fits': ('vial',), 'about': 'balance pan (20 mL vial)'}}
    POSITIONS = {'head_slot': 'head', 'balance_pan': 'pan'}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.head_id = None
        self.vial_id = None
        self._last_truth = None

    @property
    def iid_rt(self):
        return self.inst.host.instance_id

    def _door(self):
        return _num(self.ev('scene.door_opening_m').get('scene.door_opening_m'), 0.0) or 0.0

    def check_place(self, c, slot):
        Bridge.check_place(self, c, slot)
        if self._door() < 0.05:
            raise WorldError('DOOR_CLOSED', 'the front door of %s is closed.' % self.iid, 'open it first (the dosing class: door open).')

    def check_remove(self, c, slot):
        if self._door() < 0.05:
            raise WorldError('DOOR_CLOSED', 'the front door of %s is closed.' % self.iid, 'open it first.')
        if slot == 'head' and self.ev('head.locked').get('head.locked'):
            raise WorldError('HEAD_LOCKED', 'the dosing head is locked in %s.' % self.iid, 'unlock it (head.unlock) first.')

    def adopt(self, c, position):
        slot = self.POSITIONS.get(position)
        if slot == 'head':
            self.head_id = c.id
        elif slot == 'pan':
            self.vial_id = c.id
            self._last_truth = _num(self.ev('truth.container_mass_kg').get('truth.container_mass_kg'))
        return slot

    def on_place(self, c, slot):
        h = self.host
        if slot == 'head':
            h.host_load_head(self.iid_rt, head_id=c.id, source_mass_kg=c.contents_kg(), free_flowing=True,
                             evidence='chemlab world: the robot seated %s in the head holder' % c.id)
            self.head_id = c.id
        else:
            h.host_load_container(self.iid_rt, container_id=c.id, position_id='balance_pan', content_mass_kg=c.contents_kg(),
                                  evidence='chemlab world: the robot set %s on the balance pan' % c.id)
            self.vial_id = c.id
            self._last_truth = _num(self.ev('truth.container_mass_kg').get('truth.container_mass_kg'))
        self.note(loaded=slot, container=c.id)
        return ''

    def on_remove(self, c, slot):
        self.post_step(0.0)                     # book what was dosed before the runtime forgets it
        h = self.host
        if slot == 'head':
            h.host_unload_head(self.iid_rt)
            self.head_id = None
        else:
            h.host_unload_container(self.iid_rt)
            self.vial_id = None
            self._last_truth = None

    def post_step(self, dt):
        if not self.head_id or not self.vial_id:
            return
        truth = _num(self.ev('truth.container_mass_kg').get('truth.container_mass_kg'))
        if truth is None:
            return
        if self._last_truth is not None and truth > self._last_truth:
            self._book(truth - self._last_truth)
        self._last_truth = truth

    def _book(self, kg):
        src, dst = self.world.containers.get(self.head_id), self.world.containers.get(self.vial_id)
        if src is None or dst is None:
            return
        if dst.closure and dst.cap == 'on':                 # the powder lands on the cap and falls off: lost (an event)
            for sid, m in list(src.masses.items()):
                src.add(sid, -min(m, kg * m / max(src.contents_kg(), 1e-30)))
            self.world.event('spill', container=dst.id, verb='dose', cause='dosed onto a capped vial', kg=kg)
            return
        tot = src.contents_kg()
        if tot <= 0:
            return
        for sid, m in list(src.masses.items()):
            part = min(kg * m / tot, m)
            if part > 0:
                src.add(sid, -part)
                dst.add(sid, part)
        self.note(booked_kg=kg, head=self.head_id, vial=self.vial_id)


BRIDGES.update({
    'mt_xpr204e': XPRBridge,
    'ohaus_px224e': OhausBridge,
    'ohaus_spx2201': OhausOpenBridge,
    'ika_plate_rctdigital': IkaPlateBridge,
    'radleys_mya4': Mya4Bridge,
    'binder_vd56': VD56Bridge,
    'mt_quantos_q2_xpe206dr': QuantosBridge,
})
