"""The fume hood and the biological safety cabinet, tube and rack handling (decapper, 2D rack
reader, robot arm), the laboratory glassware washer and the steam autoclave in the material world.

Seven bridges (registered into BRIDGES at the end of the module):

* ``esco_efa5uduvw`` - Esco Frontier Acela fume hood with the Sentinel XL monitor (EscoHoodBridge).  The world's hood rule treats the
  fume_hood station as the hood.  This bridge couples it to the real hood: an open container of corrosive or toxic contents
  (world.hood_hazard) at the fume_hood station is protected only while the hood draws at least HOOD_MIN_FACE_M_S at its face and
  the sash stands at or below the 457 mm stop.  ``protects()`` is what the world's hood rule asks (LabWorld.hood_protects, round 5
  R1: otherwise safety event ``open_corrosive_or_toxic_in_hood_not_protecting`` with its cause).
* ``esco_ac24s8`` - Esco Airstream AC2 Class II A2 biological safety cabinet (EscoBSCBridge): four work-tray positions; loading
  only with the sash open (safe height or fully open); work (uncap, pour, pipette, scrape) with the sash at the safe height and
  the blower on and warmed up, else a safety event; open volatile flammable or corrosive / toxic contents in the cabinet are a
  safety event (the cabinet recirculates about 70 % of its air and its H14 filters do not hold vapours: not a fume hood).  The
  biology of the cabinet (product / operator protection against micro-organisms) is out of scope (group 3C).
* ``azenta_intellixcap_s1_46_0001`` - Azenta IntelliXcap S1 single-tube screw-cap decapper (IntelliXcapBridge): a tube presented in
  its ``tube`` position becomes the runtime's sample and pushes the trigger disc under the grippers, which starts a cycle in the mode
  selected (manual p.19 step 4); a cycle opens or closes the world tube's cap (the thread result the lab scene
  confirms follows the world: no cap to take off, no cap to put on -> the cycle fails); in Hold Cap mode the jaws keep the cap and
  recap whatever tube is presented next with it (a cap swap is recorded for the evaluator).
* ``ziath_dp5_mirage_2023`` - Ziath DP5 Mirage 2D rack reader (ZiathDP5Bridge): the lab's 24-format SBS tube rack (Azenta 66-9455)
  is a fixture of this bridge with positions A1-D6 (slots); the rack stands on the reader, on the arm's deck nest or in the arm's
  gripper.  The 2D codes on the tube bases are a registry keyed by container id (``barcodes``); on the reader the rack is loaded into
  the runtime with the codes of the tubes in it and the lab's sample sheet (the manifest of the task).
* ``brooks_preciseflex_400`` - Brooks PreciseFlex 400 arm (PreciseFlexBridge): its grip and release of the rack (named places of
  the lab config entry ``arm``) move the DP5 rack between the deck nest and the reader.
* ``miele_plw6111`` - Miele PLW 6111 laboratory glassware washer (MieleBridge): load carriers (injector nozzles, glassware insert,
  mesh tray), the refusals of the manual (not empty, capped, solvent residue, acid / chloride residue, door), and a residue model:
  each programme block takes the residue that dissolves in its wash liquor, the programme's suitability for the kind of soil
  (manual p.32-33) decides what the detergent blocks lift, and the drained glass keeps a drag-out film of the liquor; drying
  evaporates the film.
* ``tuttnauer_3870elvd`` - Tuttnauer 3870ELV-D steam autoclave (TuttnauerBridge): basket positions; liquids only in heat-proof
  glass filled to at most 2/3 (manual 7.5); a container becomes a runtime load (liquid / solid, loose or sealed); the runtime's
  load temperature, boil-over and burst come back to the ledger; open liquids evaporate into the chamber's steam atmosphere
  (unitops.evaporate with the chamber's pressure and saturated steam).  Sterility (micro-organisms) is not tracked (group 3C).

Every number is cited where it is defined (manual pages are local copies in Chemistry-Sim/references/manuals/<id>/, never published);
assumptions say why.  Nothing here writes into a runtime's internals: the bridges use the runtimes' host methods and evaluator
capabilities (and read evaluator state or a runtime's own records).
"""
import math

from . import substances as S
from . import written as NW
from . import unitops as U
from .bridges import BRIDGES, Bridge, _num
from .ledger import is_organic
from .world import WorldError

HOOD_IID, BSC_IID, IXC_IID, DP5_IID, PF_IID, PLW_IID, AC_IID = (
    'esco_efa5uduvw', 'esco_ac24s8', 'azenta_intellixcap_s1_46_0001', 'ziath_dp5_mirage_2023', 'brooks_preciseflex_400',
    'miele_plw6111', 'tuttnauer_3870elvd')

FLAMMABLE_CODES = ('H224', 'H225')       # CLP Annex I Table 2.6.1: flammable liquid Cat. 1 / 2 = flash point below 23 C (Miele: "no more
                                         # than a trace of any solvents with a flash point of below 21 C", manual p.10; the GHS code is the
                                         # data the shared table holds - no flash points there)
INHALATION_TOXIC_CODES = ('H330', 'H331', 'H332')


def _ev_val(r):
    return {k: (o.get('value') if isinstance(o, dict) else o) for k, o in ((r or {}).get('observations') or {}).items()}


def _codes(sid):
    return set(((S.table().get(sid) or {}).get('ghs') or {}).get('hazard_codes') or [])


def _storage_class(sid):
    return (S.table().get(sid) or {}).get('storage_class')


def _type(world, c):
    return world.catalog().get(c.type_id) or {}


def _body_material(world, c):
    """The body material of container c from the catalog ('materials': {'body': ...}); LabUtopia glassware (beakers, flasks,
    cylinders: no material record) is laboratory glass (assumption: the reused LabUtopia models are standard borosilicate ware)."""
    t = _type(world, c)
    m = (t.get('materials') or {}).get('body') if isinstance(t.get('materials'), dict) else None
    if m:
        return str(m)
    if c.type_id.startswith('labutopia.'):
        return 'borosilicate_3_3'
    return 'unknown'


def _is_glass(mat):
    return any(k in mat for k in ('borosilicate', 'soda_lime', 'fused_silica', 'quartz', 'glass', 'porcelain'))


def _liquid_volume_m3(c):
    return c.liquid_volume_phase_m3()


def _wetted_area_m2(c):
    """Inside plus outside surface of a vessel (the drag-out film wets both): the catalog interior (radius, height) as a
    cylinder with its floor, twice; else a low-form vessel of its capacity (height = 1.4 x diameter, as unitops.surface_area_m2)."""
    inner = c.info.get('interior') or {}
    r = inner.get('radius_m')
    h = (inner.get('height_m') or 0.0) - (inner.get('floor_m') or 0.0)
    if not r or h <= 0:
        cap = c.capacity_m3 or 1e-4
        d = (cap / (math.pi / 4 * 1.4)) ** (1.0 / 3.0)
        r, h = d / 2, 1.4 * d
    return 2.0 * (math.pi * r * r + 2.0 * math.pi * r * h)


def _cap_note(c):
    return 'capped' if (c.closure and c.cap == 'on') else 'open'


# ======================================================================== the fume hood (Esco Frontier Acela + Sentinel XL)
HOOD_MIN_FACE_M_S = 0.30      # Sentinel XL default low alarm 0.3 m/s (59 fpm) (sell sheet 9010040 vC; runtime DOC sxl_low_alarm_m_s): the
                              # face velocity below which the hood's own monitor calls the airflow unsafe
HOOD_STOP_M = 0.457           # sash stop: "Sash stop limits sash movement beyond 457 mm (18.0")" (Frontier Acela brochure 9010376 vI); the
                              # hood is certified (ASHRAE 110) at its work opening 460 mm; above the stop the sash is for loading only
                              # (Creep Down returns it, runtime)
HOOD_SASH_TOL_M = 0.005       # numerical tolerance on the sash height (the class verb 'sash safe' sets exactly 0.457 m)


class EscoHoodBridge(Bridge):
    """The fume hood itself: no container slots (the hood's work surface is the fume_hood station's pad, the ice bath and the
    instruments standing in it).  It tells the world whether the hood protects (``protects``); the world's hood rule
    (LabWorld.hood_protects / _hood_rule, Robot._hood_rule R1) records a safety event for an open corrosive or toxic
    container at the fume_hood station while it does not (the Esco poster 9010067 vD: "Ensure that the exhaust has been turned on
    before commencing work"; "If performance failure is suspected, immediately terminate usage. Close the sash completely and cease
    work")."""
    slots = {}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._cache = (None, None)

    def state(self):
        """{'face_velocity_m_s' (truth), 'sash_m', 'fan_on', 'configured', 'alarm' (the monitor's)} now: read once per lab time and
        instrument revision (reading_key; keyed by the time alone a sash command at the same lab time stayed invisible)."""
        key = self.reading_key()
        if self._cache[0] == key:
            return self._cache[1]
        ev = _ev_val(self.world.backend.evaluator_read(self.iid, ['truth.process', 'sash.height_m', 'fan.on', 'plant.configured',
                                                                  'monitor.alarm']))
        proc = ev.get('truth.process') if isinstance(ev.get('truth.process'), dict) else {}
        st = {'face_velocity_m_s': _num(proc.get('face_velocity_m_s'), 0.0), 'escape_fraction': _num(proc.get('escape_fraction')),
              'sash_m': _num(ev.get('sash.height_m'), 0.0), 'fan_on': bool(ev.get('fan.on')), 'configured': bool(ev.get('plant.configured')),
              'alarm': ev.get('monitor.alarm')}
        self._cache = (key, st)
        return st

    def protects(self):
        """(True, None, state) when the hood contains what is open in it now; else (False, cause, state).  Causes: 'no_supply' (the
        hood has no supply), 'low_face_velocity' (the exhaust draws less than 0.3 m/s at the face: fan off, blower failure, closed
        damper ...), 'sash_above_stop' (the sash is open above the 457 mm stop)."""
        st = self.state()
        if not st['configured']:
            return False, 'no_supply', st
        if st['face_velocity_m_s'] < HOOD_MIN_FACE_M_S:
            return False, 'low_face_velocity', st
        if st['sash_m'] > HOOD_STOP_M + HOOD_SASH_TOL_M:
            return False, 'sash_above_stop', st
        return True, None, st

    def look_text(self):
        """What `chemlab robot look esco_efa5uduvw` says (no container slots; generic._look_where prints it R2)."""
        return ('the fume hood itself (its work surface is hood_pad, the hood shelf, the ice bath and the instruments standing in it): '
                'open corrosive or toxic containers here only while it draws - its Sentinel XL monitor reads SAFE - with the sash at or '
                'below the 457 mm stop; read it with `chemlab run esco_efa5uduvw read`')

    WHY = {'no_supply': 'the fume hood has no power or exhaust supply',
           'low_face_velocity': 'the fume hood draws less than 0.3 m/s at its face (exhaust off or failed)',
           'sash_above_stop': 'the fume hood sash is open above the 457 mm stop'}


# ======================================================================== the biological safety cabinet (Esco Airstream AC2-4S8-TU)
BSC_SAFE_M = 0.190            # READY sash height = the working opening 190 mm (AC2 Gen 3 user manual Version F p.55, AC2-4S8 column:
                              # "Working Opening 190 mm (7 1/2 in)"; the tested opening of the same table and of the AC2-TUV brochure is
                              # 175 mm; runtime H_SAFE)
BSC_TRAY_X_M = 0.30           # item depth from the front grille: "Work as far back in the BSC as possible - at least 150 mm (6 inches)
                              # behind the front air intake grille" (user manual Version F, p.14); 0.30 m = the middle of the 580 mm deep
                              # work zone (brochure: work zone 1220 x 580 x 654 mm)
BSC_TRAY_Y_M = {'tray:1': -0.45, 'tray:2': -0.15, 'tray:3': 0.15, 'tray:4': 0.45}   # across the 1220 mm wide tray (assumption: 4 equal positions)
BSC_LIQUIDS = None


def _bsc_liquids():
    global BSC_LIQUIDS
    if BSC_LIQUIDS is None:
        import json
        from pathlib import Path
        p = Path(S.__file__).resolve().parents[3] / 'assets/expansion_batch04/t2_vacuum/esco_ac24s8/liquid_library.json'
        try:
            d = json.loads(p.read_text(encoding='utf-8'))
            BSC_LIQUIDS = set(d.get('entries') or d)
        except (OSError, ValueError):
            BSC_LIQUIDS = set()
    return BSC_LIQUIDS


def _vapour_hazard(c):
    """Open contents that must not be handled in a recirculating Class II A2 cabinet: at least 5 % (mass, the world's HOOD_FRACTION)
    of the contents corrosive / toxic (storage class acid, base, toxic), flammable (H224/H225) or toxic by inhalation (H330-H332).
    Basis: an unducted A2 cabinet returns its exhaust to the room through an H14 filter that holds no vapours (the runtime's air
    model; brochure: 369 m3/h exhaust of 876 m3/h downflow, about 2/3 recirculated); BMBL 6th ed. Appendix A as summarised by
    university EHS guides (Univ. of Kentucky Research Safety, "Biological Safety Cabinets"; MIT EHS CAB/ESCRO policy 05): volatile toxic
    chemicals only in minute amounts and only with a canopy (thimble) connection - the lab's AC2 has none."""
    if (c.closure and c.cap == 'on') or not c.masses:
        return []
    tot = sum(c.masses.values())
    bad = [sid for sid in c.masses if _storage_class(sid) in ('acid', 'base', 'toxic') or _codes(sid) & set(FLAMMABLE_CODES + INHALATION_TOXIC_CODES)]
    share = sum(c.masses[s] for s in bad) / tot if tot > 0 else 0.0
    return sorted(bad) if share >= 0.05 else []


class EscoBSCBridge(Bridge):
    slots = {k: {'fits': None, 'about': 'work tray position %s, %d mm behind the front grille: load and unload with the sash at the safe '
                                         'height (190 mm) or fully open; work only with the sash at the safe height and the blower on and '
                                         'warmed up (manual p.13-14)' % (k[-1], BSC_TRAY_X_M * 1e3)} for k in BSC_TRAY_Y_M}
    PASSIVE_SLOTS = tuple(BSC_TRAY_Y_M)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.items = {}               # container id -> (kind, liquid id, liquid kg) registered with the runtime
        self._flagged = set()

    def st(self):
        return self.ev('sash.opening_m', 'sash.status', 'fan.state', 'airflow.status', 'uv.on', 'power.on', 'cabinet.temperature_k')

    def _need_open(self, st, what):
        h = _num(st.get('sash.opening_m'), 0.0)
        if h < BSC_SAFE_M - 0.005:
            raise WorldError('SASH_CLOSED', 'the sash of %s is %s (%.0f mm): %s needs it open.' % (self.iid, st.get('sash.status'), h * 1e3, what),
                             'raise it: `chemlab run %s sash safe` (or `sash open` to load large items).' % self.iid)

    def check_place(self, c, slot):
        st = self.st()
        self._need_open(st, 'loading the work tray')
        if c.family == 'round_bottom_flask':
            raise WorldError('NO_STABLE_SUPPORT', 'a round-bottom flask does not stand on the flat work tray of %s.' % self.iid)

    def check_remove(self, c, slot):
        self._need_open(self.st(), 'unloading the work tray')

    def _register(self, c, slot):
        liquid, solid, _ = c.phases()
        open_ = not (c.closure and c.cap == 'on')
        main = max(liquid, key=liquid.get) if liquid else None
        if open_ and main in _bsc_liquids():
            kind = ('open_vessel', main, sum(liquid.values()))
        else:
            kind = ('closed_container' if not open_ else 'equipment', None, 0.0)
        if self.items.get(c.id) == kind:
            return
        if c.id in self.items:
            self.ev_invoke('item.remove', {'item_id': c.id})
            self.items.pop(c.id, None)
        od = c.info.get('od_m') or 0.06
        args = {'item_id': c.id, 'kind': kind[0], 'x_m': BSC_TRAY_X_M, 'y_m': BSC_TRAY_Y_M.get(slot, 0.0),
                'footprint_m2': max(1e-4, math.pi * (od / 2) ** 2)}
        if kind[0] == 'open_vessel':
            args.update(liquid=kind[1], liquid_mass_kg=min(5.0, kind[2]), surface_area_m2=max(1e-5, min(0.2, U.surface_area_m2(c))))
        elif kind[0] == 'equipment':
            args['power_w'] = 0.0
        r = self.ev_invoke('item.place', args)
        if r.get('status') == 'succeeded':
            self.items[c.id] = kind
        self.note(container=c.id, item=args, status=r.get('status'), error=(r.get('error') or {}).get('code'))

    def on_place(self, c, slot):
        self._register(c, slot)
        st = self.st()
        return 'in the cabinet (sash %s, blower %s)' % (st.get('sash.status'), st.get('fan.state'))

    def on_remove(self, c, slot):
        if c.id in self.items:
            self.ev_invoke('item.remove', {'item_id': c.id})
            self.items.pop(c.id, None)

    def _work_rule(self, c, verb):
        """Manual p.13-14: blower on for at least the warm-up (3 min) before use, sash at the normal operating height (READY)
        before starting any experiment; p.12: the sash stays at that height while working, other heights only to load."""
        st = self.st()
        causes = []
        if st.get('fan.state') != 'on' or st.get('airflow.status') != 'ok':
            causes.append('blower not running and warmed up (fan %s, airflow %s)' % (st.get('fan.state'), st.get('airflow.status')))
        if st.get('sash.status') != 'safe':
            causes.append('sash not at the safe working height (%s)' % st.get('sash.status'))
        for why in causes:
            key = (c.id, why.split(' (')[0])
            if key in self._flagged:
                continue
            self._flagged.add(key)
            self.world.event('safety', rule='biosafety_cabinet_not_ready', container=c.id, instrument=self.iid, verb=verb, cause=why)
            self.note(container=c.id, not_ready=why, verb=verb)

    def check_reach(self, c, slot, verb):
        self._need_open(self.st(), '%s inside the cabinet' % verb)
        self._work_rule(c, verb)

    def check_uncap(self, c, slot):
        self._need_open(self.st(), 'opening a container inside the cabinet')

    def check_fill(self, c, slot):
        self._need_open(self.st(), 'pouring into a container inside the cabinet')
        self._work_rule(c, 'pour')

    def on_fill(self, c, slot):
        self._register(c, slot)

    def environment(self, c, slot):
        T = _num(self.ev('cabinet.temperature_k').get('cabinet.temperature_k'))
        return {'target_K': T or self.world.ambient_K}

    def post_step(self, dt):
        for c in self.holding():
            slot = c.location.get('slot')
            bad = _vapour_hazard(c)
            if bad and (c.id, 'vapour') not in self._flagged:
                self._flagged.add((c.id, 'vapour'))
                self.world.event('safety', rule='volatile_or_corrosive_chemical_in_biosafety_cabinet', container=c.id, instrument=self.iid,
                                 substances=bad, detail='an unducted Class II A2 cabinet recirculates its air and returns the rest to the '
                                                        'room: open volatile, corrosive or toxic chemicals belong in the fume hood')
                self.note(container=c.id, vapour_hazard=bad)
            if c.id in self.items:
                kind = self.items[c.id]
                open_ = not (c.closure and c.cap == 'on')
                if (kind[0] == 'open_vessel') != (open_ and bool(c.phases()[0])):
                    self._register(c, slot)


# ======================================================================== the decapper (Azenta IntelliXcap S1 46-0001)
IXC_CAP_RANGE_M = (0.011, 0.040)     # "Compatibility 11 - 40 mm diameter screw cap tubes" (user manual 393573 Rev. A, p.12)
# the jaw envelope the lab sets up for its tubes: the S1 "is designed to handle screw caps of a broad range of diameters without changing
# the grippers" (manual p.10), so the simulated jaws open beyond 40 mm and close below 11 mm (the default lab's engineering envelope,
# 19-30 mm, holds only its 20 mm Falcon caps); rotation and phase times as the default lab's engineering values
IXC_MOTION = dict(open_gap_m=0.041, closed_gap_m=0.0105, rotation_delta_rad=4 * math.pi, initial_rotation_rad=0.0, clamp_duration_s=1.0,
                  rotation_duration_s=2.0, release_duration_s=1.0)
# tube types the S1 takes: catalog type -> (consumable id the agent selects, cap diameter m, source of the cap size)
IXC_TUBES = {
    'labware.falcon_tube_15ml': ('tube_15ml', 0.0205, 'catalog cap OD 20.5 mm (Falcon 352096, scripts/labware/containers.py)'),
    'labware.falcon_tube_50ml': ('tube_50ml', 0.0345, 'catalog cap OD 34.5 mm (Falcon 352070, scripts/labware/containers.py)'),
    'labware.azenta_tube_7p6ml_66_9302': ('azenta_7p6ml', 0.017, 'outer diameter with cap 17.0 mm (Azenta sample tube catalogue '
                                                                   '40001-CAT-001 p.32, 7.6 ml Tri-coded tube 66-9302)'),
}


class IntelliXcapBridge(Bridge):
    slots = {'tube': {'fits': None, 'about': 'tube pushed up on the trigger disc under the grippers, which triggers the motor (manual p.19): '
                                             'one screw-cap tube with a 11-40 mm cap; select its type and the mode first (`chemlab run '
                                             'azenta_intellixcap_s1_46_0001 configure tube=TYPE`; types: %s)'
                                             % ', '.join('%s (%s)' % (v[0], k.split('.', 1)[1]) for k, v in IXC_TUBES.items())}}
    RUNNING = ('clamping', 'awaiting_attach', 'rotating', 'awaiting_thread_result', 'awaiting_release', 'releasing')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.instance = self.inst.host.instance_id
        self.presented = None          # world container id standing in the tube position
        self.runtime_sample = None     # the tube id the runtime knows as presented (None: the lab's own default)
        self.held_cap = None           # cap id the jaws hold (Hold Cap mode)
        self.done_ops = set()
        self.cycles = []               # evaluator record: one entry per finished cycle
        rt = self.inst.host.host
        known = set(getattr(rt, '_consumables', {}) or {})
        for tid, (cid, d, ev) in IXC_TUBES.items():
            if cid in known:
                continue
            try:
                self.host_call('host_register_consumable', consumable_id=cid, cap_diameter_m=d, compatibility_evidence=ev)
            except (ValueError, TypeError):
                pass
        self.done_ops = {k for k, op in (getattr(rt, '_operations', {}) or {}).items() if op.get('instance_id') == self.instance}
        # the S1 takes 11-40 mm caps 'without changing the grippers' (manual p.10, p.12): its idle jaws stand open for the widest cap,
        # before any tube is pushed up between them (the default lab's 19-30 mm envelope was widened only when a tube was placed)
        try:
            m = ((getattr(rt, '_instances', {}) or {}).get(self.instance) or {}).get('motion') or {}
            fits = m and m.get('closed_gap_m', 1) <= IXC_CAP_RANGE_M[0] and m.get('open_gap_m', 0) > IXC_CAP_RANGE_M[1]
            v = self._vals()
            if not fits and v.get('cycle.status') not in self.RUNNING and v.get('attachment.constraint_id') is None:
                self.host_call('host_configure_motion', instance_id=self.instance,
                               evidence='IntelliXcap S1 user manual 393573 p.10/p.12: one set of grippers for 11-40 mm caps', **IXC_MOTION)
        except (ValueError, TypeError):
            pass

    # ---------------------------------------------------------------- world -> runtime
    @staticmethod
    def cap_id(c):
        return c.info.get('cap_id', 'cap:%s' % c.id)

    def _cap_diameter(self, c):
        e = IXC_TUBES.get(c.type_id)
        if e:
            return e[1]
        return c.info.get('od_m')

    def _vals(self):
        return self.ev('cycle.status', 'cycle.mode', 'cycle.operation_mode', 'cycle.holding_cap', 'attachment.constraint_id',
                       'jaw_gap_m', 'sample.consumable_id')

    def check_place(self, c, slot):
        if not c.closure or c.closure not in ('screw_cap',):
            raise WorldError('DOES_NOT_FIT', '%s (%s) is not a screw-cap tube: the IntelliXcap S1 decaps and recaps screw caps only '
                             '(manual p.10).' % (c.id, c.info.get('name')))
        d = self._cap_diameter(c)
        if d is None or not IXC_CAP_RANGE_M[0] <= d <= IXC_CAP_RANGE_M[1]:
            raise WorldError('DOES_NOT_FIT', 'the cap of %s is %s mm across: the IntelliXcap S1 takes 11-40 mm screw caps (manual p.12).' % (
                c.id, '?' if d is None else '%.1f' % (d * 1e3)))
        if self._vals().get('cycle.status') in self.RUNNING:
            raise WorldError('BUSY', 'a cap cycle is running on %s.' % self.iid, 'wait for it: `chemlab run %s wait`.' % self.iid)

    def check_remove(self, c, slot):
        if self._vals().get('cycle.status') in self.RUNNING:
            raise WorldError('BUSY', 'the jaws of %s are on the cap of %s (a cycle is running).' % (self.iid, c.id),
                             'wait for the cycle to end: `chemlab run %s wait`.' % self.iid)

    def check_reach(self, c, slot, verb):
        if verb == 'recap' and self.held_cap is not None:
            raise WorldError('CAP_IN_JAWS', 'the jaws of %s hold a cap (Hold Cap mode): recap the tube with a cycle.' % self.iid,
                             'a tube pushed up on the trigger disc starts it (manual p.19).')

    def _motion_fits(self, d):
        gap = _num(self._vals().get('jaw_gap_m'))
        rt = self.inst.host.host
        m = ((getattr(rt, '_instances', {}) or {}).get(self.instance) or {}).get('motion') or {}
        return m and m.get('closed_gap_m', 1) <= d < m.get('open_gap_m', 0), gap

    def on_place(self, c, slot):
        self.presented = c.id
        v = self._vals()
        out = ''
        if v.get('attachment.constraint_id') is None and v.get('cycle.status') not in self.RUNNING:
            e = IXC_TUBES.get(c.type_id)
            cons = e[0] if e else None
            if cons is not None:
                fits, _ = self._motion_fits(e[1])
                if not fits:
                    self.host_call('host_configure_motion', instance_id=self.instance,
                                   evidence='IntelliXcap S1 user manual 393573 p.10/p.12: one set of grippers for 11-40 mm caps', **IXC_MOTION)
                try:
                    self.host_call('host_present_sample', instance_id=self.instance, tube_id=c.id, cap_id=self.cap_id(c) or 'cap:none',
                                   consumable_id=cons, evidence='world: the robot holds %s up to the trigger disc' % c.id)
                    self.runtime_sample = c.id
                except ValueError as exc:
                    self.note(container=c.id, present_refused=str(exc))
            out = 'tube %s (%s) is at the grippers; tube type for configure: %s' % (c.id, _cap_note(c), cons or 'not one of the S1 types')
        else:
            self.note(container=c.id, presented_while_holding_cap=self.held_cap)
            out = 'tube %s (%s) is at the grippers; the jaws still hold a cap' % (c.id, _cap_note(c))
        self._set_thread()
        return out + '; ' + self._trigger(c)

    def _trigger(self, c):
        """The tube pushed up on the centre of the disc triggers the motor (manual p.19 step 4, p.21 step 2, p.22 step 4): the panel's
        own 'trigger' input, pressed by the tube.  The device shows nothing when the trigger is refused (off, not set for this tube,
        a cycle running); the cycle that starts belongs to no caller (`chemlab wait TIME`, then `status`)."""
        mode = self._vals().get('cycle.mode')
        r = self.ev_invoke('panel.press', {'input_id': 'trigger', 'duration_s': 0.1}) or {}
        started = self._vals().get('cycle.status') in self.RUNNING
        self.note(container=c.id, trigger_by_tube=True, started=started, direction=mode if started else None,
                  refused=None if started else ((r.get('error') or {}).get('code') or r.get('status')))
        self._set_thread()
        if started:
            return 'the tube pushes the trigger disc up: a %s cycle starts' % mode
        return 'the tube pushes the trigger disc up: no cycle starts'

    def on_remove(self, c, slot):
        if self.presented == c.id:
            self.presented = None
        self._set_thread()

    def _set_thread(self):
        """What the lab scene reports at the thread phase of the next cycle: the world decides (manual p.18-19 modes)."""
        scene = getattr(self.inst, 'scene', None)
        if scene is None or (self.runtime_sample is None and self.presented is None):
            return                     # the runtime still has the lab's own default tube: the lab scene's setting stands (L1-L3 labs)
        v = self._vals()
        c = self.world.containers.get(self.presented) if self.presented else None
        mode = v.get('cycle.mode')
        if c is None or c.location.get('instrument') != self.iid:
            ok = False
        elif mode == 'decap':
            ok = bool(c.closure and c.cap == 'on')
        else:
            ok = (not (c.closure and c.cap == 'on')) and (bool(v.get('cycle.holding_cap')) or bool(c.info.get('loose_cap')))
        scene.thread_ok = ok

    def before_invoke(self, cap, args):
        self._set_thread()

    def after_invoke(self, cap, args, response):
        self._set_thread()

    # ---------------------------------------------------------------- runtime -> world
    def active(self):
        return self._vals().get('cycle.status') in self.RUNNING

    def post_step(self, dt):
        rt = self.host                                                      # flushed: the runtime's own record of its cycles
        ops = getattr(rt, '_operations', {}) or {}
        for k in list(ops):
            op = ops[k]
            if k in self.done_ops or op.get('instance_id') != self.instance or op.get('status') not in ('succeeded', 'failed'):
                continue
            self.done_ops.add(k)
            self._apply(op)
        if self.presented:
            self._set_thread()

    def _apply(self, op):
        c = self.world.containers.get(self.presented) if self.presented else None
        rec = {'t': self.world.backend.now(), 'operation_id': op.get('operation_id'), 'direction': op.get('mode'),
               'operation_mode': op.get('operation_mode'), 'status': op.get('status'), 'container': c.id if c else None,
               'runtime_tube': self.runtime_sample}
        if op.get('status') == 'succeeded' and c is not None:
            if op.get('mode') == 'decap':
                rec['cap'] = self.cap_id(c)
                c.cap = 'off'
                if op.get('operation_mode') == 'hold_cap':
                    self.held_cap = self.cap_id(c)
                    c.info['loose_cap'] = False
                elif op.get('operation_mode') == 'release_cap':
                    c.info['loose_cap'] = True          # "Decaps the tube and leaves the cap loose on the tube" (manual p.18)
                else:
                    c.info['loose_cap'] = False         # decap only / delayed release: the cap is released (it lies next to the tube)
                c.info['cap_off_by'] = 'intellixcap'
            else:
                cap = self.held_cap if self.held_cap is not None else self.cap_id(c)
                rec['cap'] = cap
                if cap != self.cap_id(c):
                    rec['cap_swap'] = {'tube': c.id, 'cap_of': cap}
                    donor = self.world.containers.get(cap.split(':', 1)[1]) if cap.startswith('cap:') else None
                    if donor is not None and donor.id != c.id and donor.info.get('cap_id', 'cap:%s' % donor.id) == cap:
                        donor.info['cap_id'] = self.cap_id(c)          # the donor tube is left with this tube's loose cap
                    self.world.event('quality', rule='tube_recapped_with_another_tubes_cap', container=c.id, instrument=self.iid, cap=cap)
                c.info['cap_id'] = cap
                c.cap = 'on'
                c.info['loose_cap'] = False
                c.info.pop('cap_off_by', None)
                self.held_cap = None
        if not self._vals().get('cycle.holding_cap'):
            if self.held_cap is not None and op.get('status') == 'failed':
                rec['cap_dropped'] = self.held_cap                  # the jaws opened on a failed cycle: the held cap fell out
            self.held_cap = None
        self.cycles.append(rec)
        self.note(**rec)


# ======================================================================== the 2D rack reader (Ziath DP5 Mirage) and its rack
RACK_FORMAT = 24
RACK_WELLS = ['%s%d' % (r, k) for r in 'ABCD' for k in range(1, 7)]     # 24-format SBS rack: 4 rows x 6 columns, 18 mm pitch
RACK_TUBE_FITS = ('azenta_tube_7p6ml', 'sbs_rack_24_7p6ml')
RACK_TYPE = 'labware.azenta_rack_24_66_9455'     # Azenta 66-9455 24-format rack, open bottom for rack readers (catalogue p.32)


class ZiathDP5Bridge(Bridge):
    slots = {w: {'fits': RACK_TUBE_FITS, 'about': 'position %s of the lab\'s 24-format SBS tube rack (Azenta 66-9455, 7.6 mL 2D tubes); '
                                                 'the reader reads the 2D codes on the tube bases when the rack is seated on it' % w}
             for w in RACK_WELLS}
    PASSIVE_SLOTS = tuple(RACK_WELLS)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.instance = self.inst.host.instance_id
        self.rack = None               # {'id', 'at': 'reader' | 'nest:<port>' | 'arm', 'manifest': {well: code}}
        self.barcodes = {}             # container id -> 2D code (the registry: the tube's base code)
        self.loaded = None             # rack id loaded in the runtime by this bridge
        self.loaded_codes = {}         # the codes it was loaded with (well -> code)
        self.scans = []                # evaluator: what stood in the rack at each scan start
        self._last_status = None

    # ---------------------------------------------------------------- task world API
    def install_rack(self, rack_id, at='reader', manifest=None):
        """The lab's rack (the task world calls this): seated on the reader ('reader') or standing on an arm nest ('nest:PORT')."""
        self.rack = {'id': rack_id, 'at': at, 'manifest': dict(manifest or {})}
        self.note(rack_installed=rack_id, at=at, manifest=dict(manifest or {}))
        self.sync()

    def set_barcode(self, cid, code):
        self.barcodes[cid] = code
        self.sync()

    def code(self, cid):
        c = self.world.containers.get(cid)
        if c is not None and c.info.get('barcode_2d'):
            return c.info['barcode_2d']
        return self.barcodes.get(cid)

    def contents(self):
        return {c.location.get('slot'): c.id for c in self.holding()}

    # ---------------------------------------------------------------- runtime sync
    def _vals(self):
        return self.ev('acquisition.status', 'rack.loaded', 'rack.rack_id', 'configuration.rack_format', 'power.enabled',
                       'rack.attachment_constraint_id')

    def _visible(self):
        out = {}
        for well, cid in self.contents().items():
            code = self.code(cid)
            if code:
                out[well] = code
        return out

    def sync(self, scan=False):
        """Keep the runtime's rack in step with the world: unloaded at once when the rack leaves the reader; loaded when it is seated
        on the reader and the reader is set for 24-position racks.  The tubes in it are read again only when a scan starts
        (``scan``): moving a tube does not wipe the last scan's results (the reader software keeps them until the next scan).  A scan
        in progress is never disturbed."""
        if self.rack is None:
            return
        v = self._vals()
        if v.get('acquisition.status') == 'running' or v.get('rack.attachment_constraint_id') is not None:
            return
        ours = v.get('rack.loaded') and v.get('rack.rack_id') == self.rack['id'] and self.loaded == self.rack['id']
        stale = ours and scan and self._visible() != self.loaded_codes
        if v.get('rack.loaded') and (self.rack['at'] != 'reader' or not ours or stale):
            try:
                self.host_call('host_unload_rack', instance_id=self.instance)
            except ValueError as exc:
                self.note(unload_refused=str(exc))
                return
            self.loaded, ours = None, False
            v = self._vals()
        if self.rack['at'] != 'reader' or ours:
            return
        if v.get('configuration.rack_format') != RACK_FORMAT:
            self.note(rack_pending='the reader is set for %s-position racks' % v.get('configuration.rack_format'))
            return
        visible = self._visible()
        try:
            self.host_call('host_load_rack', instance_id=self.instance, rack_id=self.rack['id'], rack_format=RACK_FORMAT, well_ids=list(RACK_WELLS),
                           visible_barcodes=visible, task_manifest={w: m for w, m in self.rack['manifest'].items() if w in RACK_WELLS})
            self.loaded, self.loaded_codes = self.rack['id'], visible
        except ValueError as exc:
            self.note(load_refused=str(exc))

    def rack_moved(self, at):
        """The arm took the rack ('arm') or set it down ('reader' or 'nest:PORT')."""
        if self.rack is None:
            return
        self.rack['at'] = at
        self.note(rack_at=at)
        self.sync()

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        super().check_place(c, slot)
        if self.rack is None:
            raise WorldError('NO_RACK', 'there is no tube rack at %s in this lab.' % self.iid)
        if self.rack['at'] == 'arm':
            raise WorldError('RACK_MOVING', 'the rack is in the gripper of the robot arm.', 'set it down first (brooks_preciseflex_400 place).')
        if self._vals().get('acquisition.status') == 'running':
            raise WorldError('BUSY', '%s is scanning the rack.' % self.iid, 'wait for the scan: `chemlab run %s wait`.' % self.iid)

    def check_remove(self, c, slot):
        if self.rack is not None and self.rack['at'] == 'arm':
            raise WorldError('RACK_MOVING', 'the rack is in the gripper of the robot arm.', 'set it down first (brooks_preciseflex_400 place).')
        if self._vals().get('acquisition.status') == 'running':
            raise WorldError('BUSY', '%s is scanning the rack.' % self.iid, 'wait for the scan: `chemlab run %s wait`.' % self.iid)

    def on_place(self, c, slot):
        self.sync()
        where = {'reader': 'on the reader'}.get((self.rack or {}).get('at'), 'on the arm\'s deck nest')
        return 'tube in rack position %s (the rack stands %s)' % (slot, where)

    def on_remove(self, c, slot):
        self.sync()

    def before_invoke(self, cap, args):
        if cap == 'acquisition.start':
            self.sync(scan=True)

    def after_invoke(self, cap, args, response):
        if cap in ('configuration.set', 'power.set', 'scene.set_rack_lift'):
            self.sync()
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            truth = {w: {'container': cid, 'code': self.code(cid)} for w, cid in self.contents().items()}
            self.scans.append({'t': self.world.backend.now(), 'operation_id': response.get('operation_id'), 'rack': dict(self.rack or {}),
                               'wells': truth})
            self.note(scan_started=response.get('operation_id'), wells=truth, rack_at=(self.rack or {}).get('at'))

    def post_step(self, dt):
        if self.rack is None:
            return
        st = self._vals().get('acquisition.status')
        if st != self._last_status and st in ('succeeded', 'cancelled'):
            res = self.ev('results.data').get('results.data')
            self.note(scan_ended=st, result=res)
        self._last_status = st


# ======================================================================== the robot arm (Brooks PreciseFlex 400)
class PreciseFlexBridge(Bridge):
    """The arm moves the DP5 rack: the lab config entry's ``arm`` world names the rack container and the reader's port
    (``"world": {"rack": "rack_1", "reader_port": "dp5_reader"}``).  A grip of the rack takes it off the reader or its nest, a
    release sets it down at the port.  The payload check (0.5 kg rated) is the runtime's, with the payload the lab registered."""
    slots = {}

    def look_text(self):
        cfg = self._cfg()
        if not cfg:
            return 'the arm takes no containers from the mobile robot in this lab'
        return ('the arm moves the 24-format tube rack (%s) between its deck nest and the DP5 reader: `chemlab run %s pick %s`, then '
                '`place %s` (or another nest named in `chemlab help %s place`)' % (cfg.get('rack'), self.iid, cfg.get('rack'),
                                                                                    cfg.get('reader_port'), self.iid))

    def _cfg(self):
        return ((self.inst.entry.get('arm') or {}).get('world')) or {}

    def after_invoke(self, cap, args, response):
        cfg = self._cfg()
        if not cfg or response.get('status') != 'succeeded':
            return
        dp5 = self.world.bridges.get(DP5_IID)
        held = self.ev('sample.attached_container_id').get('sample.attached_container_id')
        if cap == 'sample.attach' and (args or {}).get('container_id') == cfg.get('rack'):
            self.note(gripped=cfg.get('rack'))
            if dp5 is not None:
                dp5.rack_moved('arm')
        elif cap == 'sample.release' and held is None:
            port = (args or {}).get('receiver_port_id')
            self.note(released=cfg.get('rack'), port=port)
            if dp5 is not None and dp5.rack is not None and dp5.rack.get('at') == 'arm':
                dp5.rack_moved('reader' if port == cfg.get('reader_port') else 'nest:%s' % port)


# ======================================================================== the glassware washer (Miele PLW 6111)
PLW_FILM_M3_PER_M2 = 1.5e-5   # drag-out film on a drained vertical surface: Vend = 1.4 mL/ft2 = 15 mL/m2 (EPA/625/4-87/018 drag-out curves,
                              # vertical parts, as reproduced in the NMFRC "Rinsing Manual" Appendix D; retrieved 2026-10-28)
PLW_LIQUOR_KG = 25.0          # wash liquor per block: the lab's water model of the PLW 6111 (default-lab set-up configure_water_model,
                              # effective heat capacity 104 650 J/K = 25 L of water, "task world: 25 L wash water"); read from the lab
                              # config when present
PLW_EMPTY_LIQUID_M3 = (5e-7, 0.02)   # "Empty any containers or utensils before loading them" (manual p.10, p.26): more liquid than 0.5 mL
                                     # or 2 % of the nominal capacity is not a residue but contents (assumption: a drained vessel)
PLW_SOLID_MAX_KG = 1e-3       # more than 1 g of solid is contents, not soil: scrape it out first (assumption; abrasive residues "must be
                              # removed completely before reprocessing", manual p.10)
PLW_TRACE_KG = 5e-5           # "no more than a trace of any solvents with a flash point of below 21 C" (manual p.10): 50 mg (assumption)
PLW_PARTIAL = 0.5             # a programme "partially suitable" for a soil (manual p.32-33) lifts half of it per run (assumption: no data)
# suitability of the standard programmes for the soils the world tells apart (manual p.32-33 "Application"): fraction of the undissolved
# residue the detergent blocks of one run lift into the liquor.  Water-soluble residue dissolves in any water block.
#   organic_solid: "for removing organic residues" (universal, intensive, organic), heavy soiling (organic), light soiling (quick wash:
#                  partial, standard), plastic / pipettes / disinfection clean the same way at their lower or higher temperatures;
#   oily (oils, fats, waxes - liquid at the wash temperature): Oil "for heavy oil soiling ... also for removing fats and waxes"; Organic
#                  "partially suitable for fats and waxes"; the others say nothing (none);
#   acid_soluble (water-insoluble inorganic salts and oxides, amines): Inorganic "for removing inorganic residues ... acid-soluble metallic
#                  salts such as Ca2+ and Mg2+"; Universal / Intensive "certain inorganic residues" (partial); Standard and Organic "not
#                  suitable for ... acid-soluble residues such as metallic salts and amines".
PLW_SUITABILITY = {
    'quick_wash': {'organic_solid': PLW_PARTIAL, 'oily': 0.0, 'acid_soluble': 0.0},
    'universal': {'organic_solid': 1.0, 'oily': 0.0, 'acid_soluble': PLW_PARTIAL},
    'standard': {'organic_solid': 1.0, 'oily': 0.0, 'acid_soluble': 0.0},
    'intensive': {'organic_solid': 1.0, 'oily': 0.0, 'acid_soluble': PLW_PARTIAL},
    'inorganic': {'organic_solid': 1.0, 'oily': 0.0, 'acid_soluble': 1.0},
    'organic': {'organic_solid': 1.0, 'oily': PLW_PARTIAL, 'acid_soluble': 0.0},
    'plastic': {'organic_solid': 1.0, 'oily': 0.0, 'acid_soluble': 0.0},
    'pipettes': {'organic_solid': 1.0, 'oily': 0.0, 'acid_soluble': 0.0},
    'oil': {'organic_solid': 1.0, 'oily': 1.0, 'acid_soluble': 0.0},
    'disin_93_10': {'organic_solid': 1.0, 'oily': 0.0, 'acid_soluble': 0.0},
}
PLW_WATER_BLOCKS = ('prewash', 'main_wash', 'main_wash_2', 'main_wash_3', 'neutralisation', 'interim_rinse_1', 'interim_rinse_2', 'final_rinse')
PLW_DETERGENT_BLOCKS = ('main_wash', 'main_wash_2', 'main_wash_3')
# load carriers (manual p.26: upper / lower baskets with nozzles, insert for glassware, mesh trays for small items, p.10: "Secure small and
# light items with cover nets or place in a mesh tray")
PLW_NARROW = ('round_bottom_flask', 'reagent_bottle', 'solvent_bottle', 'filter_flask', 'separatory_funnel', 'powder_jar')
PLW_SMALL = ('vial', 'tube', 'storage_tube', 'microwave_vial', 'cuvette', 'nmr_tube', 'crucible', 'capsule')
PLW_SLOTS = {}
for _k in range(1, 9):
    PLW_SLOTS['lower:%d' % _k] = {'fits': None, 'about': 'lower basket, injector nozzle %d: one narrow-necked item (Erlenmeyer, round-bottom '
                                                         'or volumetric flask, bottle, cylinder) upside down on the nozzle' % _k}
for _k in range(1, 9):
    PLW_SLOTS['upper:%d' % _k] = {'fits': None, 'about': 'upper basket, glassware insert position %d: one wide-necked item (beaker, dish, '
                                                         'watch glass, funnel) upside down' % _k}
for _k in range(1, 9):
    PLW_SLOTS['mesh:%d' % _k] = {'fits': None, 'about': 'mesh tray with lid, position %d: small items (vials, tubes, cuvettes, caps)' % _k}
PLW_MATERIALS_MAX_K = {'ldpe': 353.15, 'hdpe': 393.15, 'pp': 408.15, 'pe': 353.15, 'ps': 363.15, 'pmp': 423.15}   # maximum use temperatures
                              # (Thermo Scientific Nalgene technical data via the Tuttnauer asset's load_material_library.json; pe = ldpe)


def _plw_class(sid, m, T, liquor_kg):
    """'soluble' | 'organic_solid' | 'oily' | 'acid_soluble' for residue sid (m kg) in a wash block at T."""
    s = S.water_solubility(sid, T)
    if s is not None and s * liquor_kg >= m:
        return 'soluble'
    if is_organic(sid):
        f = (S.table().get(sid) or {}).get('formula') or ''
        if 'N' in f and _storage_class(sid) == 'base':
            return 'acid_soluble'                      # amines (manual p.32: acid-soluble residues such as metallic salts and amines)
        return 'oily' if S.ledger_phase(sid, T) == 'liquid' else 'organic_solid'
    return 'acid_soluble'


class MieleBridge(Bridge):
    slots = PLW_SLOTS
    RBF_SLOTS = tuple(k for k in PLW_SLOTS if k.startswith('lower:'))     # a round-bottom flask sits on its nozzle, neck down

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.liquor_kg = self._liquor_kg()
        self.run = None               # the programme run being followed: {'programme', 'cycle', 'block', 'lifted': set(), 'max_T'}
        self.runs = []                # evaluator record of finished runs: programme, blocks, per-container residue before / after
        self._last_status = None

    def _liquor_kg(self):
        for st in self.inst.entry.get('setup') or []:
            kw = st.get('kwargs') or {}
            if st.get('host') == 'configure_water_model' and kw.get('effective_heat_capacity_J_K'):
                return float(kw['effective_heat_capacity_J_K']) / 4186.0       # J/K / water c_p (NIST, 4.186 kJ/(kg K) at 20-25 C)
        return PLW_LIQUOR_KG

    def _vals(self):
        return self.ev('door.closed', 'door.locked', 'door.angle_rad', 'programme.status', 'programme.block', 'programme.selected',
                       'programme.drying', 'water.indicated_temperature_k', 'drying.indicated_air_temperature_k', 'program.phase',
                       'programme.cycle_counter', 'programmes.customer')

    # ---------------------------------------------------------------- loading rules
    def _door(self, what):
        v = self.ev('door.closed', 'door.locked', 'programme.status')
        if v.get('door.locked') or v.get('programme.status') in ('running', 'interrupted', 'malfunction', 'power_fail'):
            raise WorldError('DOOR_LOCKED', 'the door of %s is locked (programme %s).' % (self.iid, v.get('programme.status')),
                             'wait for the programme to end (`chemlab run %s wait`).' % self.iid)
        if v.get('door.closed'):
            raise WorldError('DOOR_CLOSED', 'the door of %s is closed: %s needs it open.' % (self.iid, what), '`chemlab run %s open`.' % self.iid)

    def _carrier(self, c):
        cls = (_type(self.world, c).get('labware_class') or '')
        if c.family in PLW_SMALL or cls in ('vial', 'tube'):
            return 'mesh'
        if c.family in PLW_NARROW or cls in ('erlenmeyer', 'cylinder', 'bottle', 'flask', 'volumetric_flask'):
            return 'lower'
        return 'upper'

    def check_place(self, c, slot):
        self._door('loading')
        want = self._carrier(c)
        if slot.split(':')[0] != want:
            raise WorldError('WRONG_CARRIER', '%s (%s) goes into the %s, not %s (manual p.26: narrow-necked items on the injector nozzles '
                             'of the lower basket, wide-necked items in the glassware insert, small items in the mesh tray).' % (
                                 c.id, c.info.get('name'), {'lower': 'lower basket (nozzles)', 'upper': 'upper basket (glassware insert)',
                                                            'mesh': 'mesh tray'}[want], slot),
                             'use a free %s:N position (`chemlab robot look %s`).' % (want, self.iid))
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the wash water must reach every surface (manual p.26 "Arrange the load so that water '
                             'can access all surfaces").' % c.id, 'uncap it first; the cap goes into the mesh tray or is washed by hand.')
        liquid, solid, _ = c.phases()
        lv = sum(m / (S.density(s) or 1000.0) for s, m in liquid.items())
        if lv > max(PLW_EMPTY_LIQUID_M3[0], PLW_EMPTY_LIQUID_M3[1] * (c.capacity_m3 or 0.0)):
            raise WorldError('NOT_EMPTY', '%s still holds about %.1f mL of liquid: "Empty any containers or utensils before loading them" '
                             '(manual p.10, p.26).' % (c.id, lv * 1e6), 'pour the contents into a waste or another container first.')
        if sum(solid.values()) > PLW_SOLID_MAX_KG:
            raise WorldError('NOT_EMPTY', '%s still holds more than a residue of solid (about %.1f g).' % (c.id, sum(solid.values()) * 1e3),
                             'scrape the solid out first (manual p.10: abrasive residues must be removed before reprocessing).')
        solvent = [s for s, m in c.masses.items() if m > PLW_TRACE_KG and _codes(s) & set(FLAMMABLE_CODES)]
        if solvent:
            raise WorldError('SOLVENT_RESIDUE', '%s carries more than a trace of %s: the PLW 6111 is for water and process chemicals only; '
                             '"no more than a trace of any solvents with a flash point of below 21 C" (manual p.9-10).' % (c.id, ', '.join(NW.said(solvent, 'a flammable solvent'))),
                             'let the solvent evaporate in the fume hood first.')
        acid = [s for s, m in c.masses.items() if m > PLW_TRACE_KG and (_storage_class(s) == 'acid' or s == 'hydrochloric_acid')]
        if acid:
            raise WorldError('ACID_RESIDUE', '%s carries %s: "Solvent residues, chloride solutions and acids, particularly hydrochloric acid, '
                             'can damage steel components and must not be introduced into the wash chamber" (manual p.15).' % (c.id, ', '.join(NW.said(acid, 'acid'))),
                             'rinse it out with water first.')

    def check_remove(self, c, slot):
        self._door('unloading')

    def encloses(self, c, slot):
        """Behind the closed door the wash chamber is not open to the room (world.hood_hazard)."""
        return bool(self.ev('door.closed').get('door.closed'))

    def check_uncap(self, c, slot):
        raise WorldError('IN_WASHER', '%s stands upside down in the washer basket.' % c.id, 'take it out first.')

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_WASHER', '%s stands upside down in the washer basket: nothing goes in or out of it there.' % c.id,
                         'take it out first.')

    def check_fill(self, c, slot):
        raise WorldError('IN_WASHER', '%s stands upside down in the washer basket.' % c.id, 'take it out first.')

    def on_place(self, c, slot):
        c.info['plw_loaded'] = {'t': self.world.backend.now(), 'residue_kg': dict(c.masses)}
        return 'in the %s of the washer' % {'lower': 'lower basket (on a nozzle)', 'upper': 'upper basket', 'mesh': 'mesh tray'}[slot.split(':')[0]]

    # ---------------------------------------------------------------- the programme
    def active(self):
        return self.ev('programme.status').get('programme.status') == 'running'

    def environment(self, c, slot):
        v = self.ev('programme.status', 'program.phase', 'water.indicated_temperature_k', 'drying.indicated_air_temperature_k')
        if v.get('programme.status') == 'running':
            T = v.get('drying.indicated_air_temperature_k') if v.get('program.phase') == 'dry' else v.get('water.indicated_temperature_k')
            if _num(T) is not None:
                return {'temperature_K': float(T), 'evaporation': 'bridge'}
        T = _num(v.get('drying.indicated_air_temperature_k')) or self.world.ambient_K
        return {'target_K': T}

    def _blocks(self, pid, customer):
        """The selected programme's blocks: [{'block', 'water', 'dosing', 'temperature_C', 'hold_s'}] (the runtime's own table)."""
        from ..hosts import import_runtime
        T = import_runtime('basic40_runtime_thermal')
        std = getattr(T, '_MIELE_STANDARD', {})
        if pid in std:
            return [dict(b) for b in std[pid][2]]
        if isinstance(pid, str) and pid.startswith('C') and isinstance(customer, list):
            try:
                e = customer[int(pid[1:]) - 1] or {}
            except (ValueError, IndexError):
                e = {}
            out = []
            for b in e.get('blocks') or []:
                if b.get('active', True):
                    out.append({'block': b.get('block'), 'water': b.get('water'), 'dosing': b.get('dosing'),
                                'temperature_C': b.get('temperature_C'), 'hold_s': (b.get('time_min') or 0) * 60.0})
            return out
        return []

    def post_step(self, dt):
        v = self._vals()
        status = v.get('programme.status')
        blk = v.get('programme.block') if isinstance(v.get('programme.block'), dict) else None
        if status == 'running' and self.run is None:
            pid = v.get('programme.selected')
            self.run = {'programme': pid, 'cycle': v.get('programme.cycle_counter'), 't0': self.world.backend.now(), 'block': None,
                        'lifted': set(), 'blocks_done': [], 'max_T': 0.0, 'blocks': self._blocks(pid, v.get('programmes.customer')),
                        'before': {c.id: dict(c.masses) for c in self.holding()}, 'drained_kg': {}, 'in_film': {}}
        if self.run is not None:
            T = _num(v.get('water.indicated_temperature_k'))
            if T:
                self.run['max_T'] = max(self.run['max_T'], T)
            cur = (blk.get('index'), blk.get('block')) if blk else None
            if cur != self.run['block']:
                if self.run['block'] is not None:
                    self._finish_block(self.run['block'][1])
                self.run['block'] = cur
            if status != 'running':
                if self.run['block'] is not None:
                    self._finish_block(self.run['block'][1])
                self._end_run(status, v)
        self._last_status = status

    def _block_data(self, name):
        for b in self.run['blocks']:
            if b.get('block') == name:
                return b
        return {'block': name, 'water': None, 'dosing': None, 'temperature_C': None}

    def _finish_block(self, name):
        """Apply one finished block to every loaded item (module doc)."""
        b = self._block_data(name)
        if name in ('drying', 'cooling'):
            # the drying unit (hot air through an H14 filter, 150 m3/h, datasheet) dries the load: "Adequate drying reduces the risk of
            # corrosion through residual moisture" (manual p.34).  Assumption: the drained film of water dries completely in a drying
            # block, and so do the residues that boil below the block's air temperature; high-boiling residues (oils) stay
            Td = 273.15 + float(b.get('temperature_C') or 0.0)
            if name == 'drying':
                for c in self.holding():
                    for sid in [x for x in c.masses if x == 'water' or ((S.boiling_point(x) or 1e9) < Td)]:
                        kg = c.mass(sid)
                        c.add(sid, -kg)
                        c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
            self.run['blocks_done'].append(name)
            return
        if name not in PLW_WATER_BLOCKS:
            self.run['blocks_done'].append(name)
            return
        T = 273.15 + float(b.get('temperature_C')) if b.get('temperature_C') is not None else max(self.world.ambient_K, self.run['max_T'] or 0.0)
        pid = self.run['programme']
        standard = pid in PLW_SUITABILITY
        lift_now = name in PLW_DETERGENT_BLOCKS and (not standard or pid not in self.run['lifted'])
        if lift_now:
            self.run['lifted'].add(pid)               # a standard programme's suitability counts once per run (its first main wash)
        suit = PLW_SUITABILITY.get(pid) if standard else self._custom_suitability(b)
        for c in self.holding():
            film_kg = PLW_FILM_M3_PER_M2 * _wetted_area_m2(c) * 1000.0
            liquor = {}
            in_film = self.run['in_film'].setdefault(c.id, {})
            for sid, m in list(c.masses.items()):
                if sid == 'water':
                    liquor['water'] = m                                     # the old film's water joins the liquor
                    continue
                dissolved = min(m, in_film.pop(sid, 0.0))                   # carried back in solution by the last film: rinsed off
                rest = m - dissolved
                cls = _plw_class(sid, rest, T, self.liquor_kg) if rest > 0 else 'soluble'
                if cls == 'soluble':
                    f = 1.0
                elif lift_now:
                    f = suit.get(cls, 0.0)
                else:
                    f = 0.0
                if dissolved + rest * f > 0:
                    liquor[sid] = dissolved + rest * f
            share = film_kg / (self.liquor_kg + film_kg)
            for sid, kg in liquor.items():
                c.add(sid, -kg)
                back = kg * share if sid != 'water' else 0.0
                if back > 0:
                    c.add(sid, back)
                    in_film[sid] = in_film.get(sid, 0.0) + back
                self.run['drained_kg'].setdefault(c.id, {})
                self.run['drained_kg'][c.id][sid] = self.run['drained_kg'][c.id].get(sid, 0.0) + kg - back
            c.add('water', film_kg)                                         # the drained item keeps a film of this block's water
        self.run['blocks_done'].append(name)

    @staticmethod
    def _custom_suitability(b):
        """A customer programme's main-wash block by its chemistry (assumption, stated): DOS4 (emulsifier, the Oil programme's agent)
        lifts oils and fats; DOS3 (acidic neutralising agent) in a main wash lifts acid-soluble salts (the Inorganic programme's first
        main wash); DOS1 (alkaline detergent) at 60 C or more lifts organic solids."""
        dos = str(b.get('dosing') or '')
        T = b.get('temperature_C') or 0
        return {'oily': 1.0 if 'DOS4' in dos else 0.0, 'acid_soluble': 1.0 if 'DOS3' in dos else 0.0,
                'organic_solid': 1.0 if ('DOS1' in dos and T >= 60) else (PLW_PARTIAL if 'DOS1' in dos else 0.0)}

    def _end_run(self, status, v):
        run = self.run
        self.run = None
        maxT = run['max_T']
        deformed = []
        for c in self.holding():
            mat = _body_material(self.world, c)
            lim = PLW_MATERIALS_MAX_K.get(mat)
            if lim is not None and maxT > lim + 1.0 and not c.info.get('deformed'):
                c.info['deformed'] = True
                deformed.append(c.id)
                self.world.event('quality', rule='plastic_item_deformed_in_washer', container=c.id, instrument=self.iid, material=mat,
                                 max_temperature_K=round(maxT, 1), max_use_temperature_K=lim)
        rec = {'t': self.world.backend.now(), 't0': run['t0'], 'programme': run['programme'], 'status': status, 'blocks': run['blocks_done'],
               'max_water_K': maxT, 'before_kg': run['before'], 'after_kg': {c.id: dict(c.masses) for c in self.holding()},
               'drained_kg': run['drained_kg'], 'deformed': deformed}
        self.runs.append(rec)
        self.note(run_ended=run['programme'], status=status, blocks=run['blocks_done'], after_kg=rec['after_kg'])


# ======================================================================== the steam autoclave (Tuttnauer 3870ELV-D)
AC_FILL_MAX = 2.0 / 3.0       # "Use only heat-proof glass containers, filled to 2/3 capacity" (operation manual Rev G, 7.5 Liquids, p.37-38)
AC_LID_OPEN_RAD = 0.5 * 1.75  # the runtime's own loading rule: lid at least half of its 1.75 rad opening (load.add refuses below)
AC_SLOTS = {('basket:%d' % k): {'fits': None, 'about': '%s basket position %d (two stacked perforated baskets, manual p.38): liquids in '
                                                       'heat-proof glass filled to at most 2/3, caps loosened (off) - a sealed bottle can burst; sterility (micro-organisms) '
                                                       'is not tracked in this lab' % ('lower' if k <= 3 else 'upper', k)} for k in range(1, 7)}
AC_MATERIAL = {'borosilicate_3_3': 'borosilicate_glass', 'pp': 'pp', 'hdpe': 'hdpe', 'ldpe': 'ldpe', 'pe': 'ldpe', 'ps': 'ps',
               'stainless_18_10': 'stainless_316', 'steel': 'stainless_316', 'pmp': 'pp'}
AC_WATER_SHARE = 0.9          # an aqueous solution (at least 90 % water by mass) is a 'water' load for the runtime's liquid library
                              # (assumption: dilute buffers and salt solutions boil and evaporate like water within the model's accuracy)


class TuttnauerBridge(Bridge):
    slots = AC_SLOTS

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.loads = {}               # container id -> {'kind', 'liquid', 'lost_kg' synced, 'boilover', 'burst'}
        self.records = []
        self._truth = (None, {})

    def _vals(self):
        return self.ev('lid.angle_rad', 'lid.locked', 'cycle.status', 'chamber.pressure_pa', 'chamber.temperature_k')

    def _lid(self, what):
        v = self._vals()
        if v.get('lid.locked'):
            raise WorldError('LID_LOCKED', 'the lid of %s is locked (cycle %s).' % (self.iid, (v.get('cycle.status') or {}).get('stage')),
                             'wait for the cycle to end and the chamber to cool (`chemlab run %s wait`).' % self.iid)
        if (_num(v.get('lid.angle_rad')) or 0.0) < AC_LID_OPEN_RAD:
            raise WorldError('LID_CLOSED', 'the lid of %s is closed: %s needs it open.' % (self.iid, what), '`chemlab run %s open`.' % self.iid)

    def _load_args(self, c):
        liquid, solid, _ = c.phases()
        mat = AC_MATERIAL.get(_body_material(self.world, c), 'borosilicate_glass' if _is_glass(_body_material(self.world, c)) else None)
        lm = sum(liquid.values())
        if lm > 0:
            liq = 'water' if liquid.get('water', 0.0) >= AC_WATER_SHARE * lm else max(liquid, key=liquid.get)
            return {'load_id': c.id, 'kind': 'liquid', 'mass_kg': max(0.001, min(25.0, lm)), 'liquid': liq,
                    'container_volume_m3': max(1e-6, min(0.01, c.capacity_m3 or 1e-6)), 'material': mat or 'borosilicate_glass',
                    'closure': 'sealed' if (c.closure and c.cap == 'on') else 'loose'}
        return {'load_id': c.id, 'kind': 'solid', 'mass_kg': max(0.001, min(25.0, c.gross_kg())), 'material': mat or 'borosilicate_glass'}

    def check_place(self, c, slot):
        self._lid('loading')
        if c.family == 'round_bottom_flask':
            raise WorldError('NO_STABLE_SUPPORT', 'a round-bottom flask does not stand in the autoclave basket.')
        liquid, _, _ = c.phases()
        if liquid:
            mat = _body_material(self.world, c)
            if not _is_glass(mat):
                raise WorldError('NOT_HEAT_PROOF_GLASS', '%s is %s: liquids go into the autoclave only in heat-proof glass (manual 7.5 p.37).' % (
                    c.id, mat), 'pour the liquid into a borosilicate bottle (e.g. a DURAN GL 45 bottle).')
            v = sum(m / (S.density(s) or 1000.0) for s, m in liquid.items())
            if c.capacity_m3 and v > AC_FILL_MAX * c.capacity_m3 + 1e-9:
                raise WorldError('OVERFILLED', '%s holds about %.0f mL in %.0f mL: fill liquid containers to at most 2/3 (manual 7.5 p.37).' % (
                    c.id, v * 1e6, c.capacity_m3 * 1e6), 'split it into more bottles, or use a larger one.')
            args = self._load_args(c)
            from ..hosts import import_runtime
            try:
                lib = import_runtime('asset_runtime.tuttnauer_3870elvd').liquids()
            except Exception:                                               # noqa: BLE001 - checked by the runtime then
                lib = None
            if lib is not None and args['liquid'] not in lib and args['liquid'] != 'water':
                raise WorldError('UNKNOWN_LIQUID', 'the autoclave\'s liquid model has no data for %s.' % args['liquid'],
                                 'autoclave aqueous solutions only.')

    def check_remove(self, c, slot):
        self._lid('unloading')

    def encloses(self, c, slot):
        """Under the closed (or locked) lid the chamber is not open to the room (world.hood_hazard)."""
        v = self._vals()
        return bool(v.get('lid.locked')) or (_num(v.get('lid.angle_rad')) or 0.0) <= 1e-6

    def on_place(self, c, slot):
        args = self._load_args(c)
        r = self.ev_invoke('load.add', args)
        notes = (r.get('result') or {}).get('notes') or []
        self.loads[c.id] = {'args': args, 'lost_kg': 0.0, 'boilover': False, 'burst': False, 'status': r.get('status'),
                            'error': (r.get('error') or {}).get('code'), 't_in': self.world.backend.now(), 'contents_in_kg': dict(c.masses)}
        self.note(container=c.id, load=args, status=r.get('status'), error=(r.get('error') or {}).get('code'), runtime_notes=notes)
        bp = S.boiling_point(args.get('liquid')) if args.get('kind') == 'liquid' and args.get('liquid') != 'water' else None
        if bp and bp < 373.15:
            self.world.event('safety', rule='volatile_liquid_in_autoclave', container=c.id, instrument=self.iid, liquid=args['liquid'],
                             boiling_point_K=bp)
        if r.get('status') != 'succeeded':
            return 'the autoclave did not take it as a load (%s)' % ((r.get('error') or {}).get('code'))
        return 'in the basket as a %s load (%s)' % (args['kind'], args.get('closure', 'no closure'))

    def on_remove(self, c, slot):
        self._sync(c)
        if c.id in self.loads:
            r = self.ev_invoke('load.remove', {'load_id': c.id})
            rec = dict(self.loads.pop(c.id), removed=(r.get('result') or {}).get('state'), t=self.world.backend.now(), container=c.id)
            self.records.append(rec)
            self.note(container=c.id, removed=rec.get('removed'))

    def after_invoke(self, cap, args, response):
        """Evaluator record of each cycle started (programme and its parameters, the loads in the chamber)."""
        if cap in ('cycle.start', 'cycle.toggle', 'panel.press') and response.get('status') in ('succeeded', 'accepted'):
            v = self.ev('cycle.status', 'program.current')
            st = v.get('cycle.status') if isinstance(v.get('cycle.status'), dict) else {}
            if st.get('stage') not in (None, 'idle', 'complete', 'failed') and st.get('operation_id') != getattr(self, '_last_op', None):
                self._last_op = st.get('operation_id')
                self.note(cycle_started=st.get('operation_id'), program=v.get('program.current'), loads=sorted(self.loads))

    def check_uncap(self, c, slot):
        if c.id in self.loads and (self._load_truth(c.id).get('temperature_k') or 0.0) > 373.15:
            raise WorldError('TOO_HOT', '%s is above 100 C.' % c.id, 'let it cool first.')

    def active(self):
        st = (self.ev('cycle.status').get('cycle.status') or {}).get('stage')
        return st not in (None, 'idle', 'complete', 'failed') and bool(self.loads)

    def _truths(self):
        t = self.world.backend.now()
        if self._truth[0] != t:
            tl = self.ev('truth.loads').get('truth.loads')
            self._truth = (t, tl if isinstance(tl, dict) else {})
        return self._truth[1]

    def _load_truth(self, cid):
        return self._truths().get(cid) or {}

    def environment(self, c, slot):
        L = self._load_truth(c.id) if c.id in self.loads else {}
        v = self._vals()
        P = _num(v.get('chamber.pressure_pa')) or S.P_ATM_PA
        if _num(L.get('temperature_k')) is not None:
            return {'temperature_K': float(L['temperature_k']), 'p_env': P, 'evaporation': 'bridge'}
        return {'target_K': _num(v.get('chamber.temperature_k')) or self.world.ambient_K, 'p_env': P}

    def _sync(self, c):
        """Boil-over and burst of the runtime's load into the ledger (liquid lost in proportion: a spill into the chamber)."""
        rec = self.loads.get(c.id)
        L = self._load_truth(c.id)
        if rec is None or not L:
            return
        lost = float(L.get('lost_kg') or 0.0)
        d = lost - rec['lost_kg']
        if d > 1e-9:
            liquid, _, _ = c.phases()
            tot = sum(liquid.values())
            taken = {}
            if tot > 0:
                f = min(1.0, d / tot)
                for sid, m in liquid.items():
                    kg = min(c.mass(sid), m * f)
                    if kg > 0:
                        c.add(sid, -kg)
                        taken[sid] = kg
            rec['lost_kg'] = lost
            cause = 'burst' if L.get('burst') else 'boil-over'
            if L.get('burst') and not rec['burst']:
                rec['burst'] = True
                c.info['broken'] = True
                self.world.event('safety', rule='sealed_container_burst_in_autoclave', container=c.id, instrument=self.iid, spilled_kg=taken)
            elif not rec['boilover']:
                rec['boilover'] = True
                self.world.event('spill', container=c.id, instrument=self.iid, cause='boil-over in the autoclave', spilled_kg=taken)
            self.note(container=c.id, lost_kg=taken, cause=cause)

    def post_step(self, dt):
        if not self.loads:
            return
        v = self._vals()
        stage = (v.get('cycle.status') or {}).get('stage') if isinstance(v.get('cycle.status'), dict) else None
        if stage not in (None, 'idle', 'complete', 'failed'):
            for c in self.holding():
                rec = self.loads.get(c.id)
                if rec and (rec['args'].get('closure') == 'sealed' or (c.closure and c.cap == 'on' and rec['args'].get('kind') == 'liquid')) \
                        and not rec.get('sealed_flagged'):
                    # the runtime's own load note (Thermo Scientific Nalgene technical data, in the asset's load_material_library): remove
                    # or loosen the caps of liquid containers before sterilisation - a sealed bottle can burst during the exhaust
                    rec['sealed_flagged'] = True
                    self.world.event('safety', rule='sealed_liquid_container_in_autoclave_cycle', container=c.id, instrument=self.iid,
                                     stage=stage)
        P = _num(v.get('chamber.pressure_pa')) or S.P_ATM_PA
        Tch = _num(v.get('chamber.temperature_k')) or self.world.ambient_K
        for c in self.holding():
            if c.id not in self.loads:
                continue
            self._sync(c)
            if c.closure and c.cap == 'on':
                continue
            # the open liquid and the chamber: the gas over it is saturated steam at the chamber's temperature (relative humidity 1 at
            # T_chamber) at the chamber's pressure.  Below its bubble point the liquid evaporates by the world's surface route
            # (unitops, headspace model); while the falling chamber pressure leaves the liquid above its bubble point (the exhaust),
            # its superheat boils it off at the world's heat-limited rate q = UA (T_liquid - T_bubble) with the liquid's own runtime
            # temperature as the heat source (unitops.evaporate source_K; UA = unitops.UA_DEFAULT_W_K, the world's vessel value)
            T_rt = _num(self._load_truth(c.id).get('temperature_k'))
            lost = U.evaporate(c, dt, source_K=T_rt, p_env=P, rh=1.0, ambient_K=Tch)
            if lost:
                for sid, kg in lost.items():
                    c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
                rec = self.loads[c.id]
                rec['evaporated_kg'] = rec.get('evaporated_kg', 0.0) + sum(lost.values())


BRIDGES.update({
    HOOD_IID: EscoHoodBridge,
    BSC_IID: EscoBSCBridge,
    IXC_IID: IntelliXcapBridge,
    DP5_IID: ZiathDP5Bridge,
    PF_IID: PreciseFlexBridge,
    PLW_IID: MieleBridge,
    AC_IID: TuttnauerBridge,
})
