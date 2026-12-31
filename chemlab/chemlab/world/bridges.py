"""Bridges: one per instrument that takes containers, coupling the material world and the instrument runtime both ways.

A bridge declares the instrument's container slots (``slots``) and answers four kinds of question:

* may a container go in / come out / be filled here now (``check_place``, ``check_remove``, ``check_fill``; raise WorldError);
* what happens when it does (``on_place``, ``on_remove``, ``on_fill``): the trusted host tells the runtime, with the runtime's
  own host methods or evaluator capabilities (a balance load, a GC vial registered as a template sample ...);
* what the instrument does to a container standing in it (``environment``): the temperature it imposes or the heat source it
  is, stirring, the pressure above the liquid, light and current;
* hooks around the agent's own calls (``before_invoke`` / ``after_invoke``) and around each clock step (``pre_step`` /
  ``post_step``), for processes that move matter (a dose, an injection, a distillation).

The runtimes are not changed: every coupling goes through calls the runtime already offers to its trusted host.  Where an
instrument cannot represent what is in a container (a species without a fingerprint, a mixture where it takes one compound)
the bridge says what it did in the note the agent reads and records the rest for the evaluator.
"""
import json

from .. import additions
from . import substances as S
from . import written as NW
from .world import WorldError


def _num(v, default=None):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default


class Bridge:
    slots = {}                      # slot -> {'fits': (catalog families/fits) or None, 'about': text}
    RBF_SLOTS = ()                  # slots a round-bottom flask stands in (it rolls over anywhere else)
    PASSIVE_SLOTS = ()              # slots whose container needs no fine clock while it just stands there (e.g. a fixed reservoir)

    def __init__(self, world, iid):
        self.world, self.iid = world, iid
        self.inst = world.backend.instruments[iid]
        self.notes = []             # what the bridge did, for the evaluator
        self.versions = {}          # container id -> registration counter (runtimes want a new sample id each time)
        self.registrations = {}     # container id -> sample ids registered for it, oldest first (analysis bridges)
        self.current = {}           # container id -> the sample id of its latest registration attempt (None: nothing registered)
        self.retired = {}           # sample id -> the runtime's registry entry of a superseded registration (evaluator only)

    # ---------------------------------------------------------------- runtime access (trusted host side)
    @property
    def host(self):
        self.inst.host.flush()
        return self.inst.host.host

    def host_call(self, method, **kw):
        return self.world.backend.host_call(self.iid, method, **kw)

    def ev(self, *slots):
        r = self.world.backend.evaluator_read(self.iid, list(slots) if slots else None)
        return {k: (o.get('value') if isinstance(o, dict) else o) for k, o in (r.get('observations') or {}).items()}

    def reading_key(self):
        """The key of a runtime reading this bridge keeps: (lab time, the instrument's revision).  The time alone is not enough: a
        command can reach the instrument while the clock stands still (a sash, door, lid or valve moved, then read again at the same
        lab time; a replayed door command), and the reading kept from before it is stale (LabBackend.revision)."""
        b = self.world.backend
        rev = getattr(b, 'revision', None)
        return (b.now(), rev(self.iid) if callable(rev) else None)

    def request_id(self, cap):
        """A fresh request id for one trusted-host call of this bridge."""
        self._ev_seq = getattr(self, '_ev_seq', 0) + 1
        return 'world-%s-%s-%d' % (self.iid, cap, self._ev_seq)

    def ev_invoke(self, cap, args):
        # a fresh request id per call: the runtimes treat a repeated id with other arguments as a conflicting retry
        # (REQUEST_CONFLICT) - the id used to be the note count, which a bridge that writes no note on success repeats
        return self.world.backend.evaluator_invoke(self.iid, cap, args, self.request_id(cap))

    def sample_id(self, c):
        """A new sample id for container c each time it is registered again (c.id, then c.id-2, ...)."""
        n = self.versions.get(c.id, 0) + 1
        self.versions[c.id] = n
        return c.id if n == 1 else '%s-%d' % (c.id, n)

    # ---------------------------------------------------------------- superseded registrations 
    def registered(self, c, sid):
        """Book a registration attempt for container c: sid is the runtime's new sample id, None when nothing in c could be
        registered (its contents changed all the same).  Every older registration of c is superseded from now on."""
        self.current[c.id] = sid
        if sid:
            self.registrations.setdefault(c.id, []).append(sid)
        self.retire_stale()

    def _registry(self):
        """([the runtime's sample tables {sample id: entry}], the loaded sample id) of an analysis runtime, or None."""
        return None

    def retire_stale(self):
        """Take superseded registrations out of the runtime's sample tables: a container registered again (a vial filled again,
        put back after a pour) is known by its newest id only, so a load or insert of an older id is refused by the runtime itself
        ("Unknown sample_id") instead of silently measuring what the container held before (`load vial_2ml_1` ran the
        first contents of a vial registered again as vial_2ml_1-2).  A registration still loaded stays until it is unloaded; it
        goes at the next registration or load.  The entries move to ``retired`` (the evaluator's record of what was measured)."""
        reg = self._registry()
        if reg is None:
            return []
        tables, loaded = reg
        out = []
        lock = getattr(self.inst.host.host, '_lock', None)
        for cid, sids in self.registrations.items():
            for sid in sids:
                if sid == self.current.get(cid) or sid == loaded or sid in self.retired or sid not in tables[0]:
                    continue
                if lock is not None:
                    with lock:
                        entries = [t.pop(sid, None) for t in tables]
                else:
                    entries = [t.pop(sid, None) for t in tables]
                self.retired[sid] = entries[0] if len(entries) == 1 else entries
                out.append(sid)
        if out:
            self.note(retired=out, superseded_by={cid: self.current.get(cid) for cid, sids in self.registrations.items() if set(sids) & set(out)})
        return out

    def note(self, **kw):
        kw['t'] = self.world.backend.now()
        self.notes.append(kw)
        self.world.backend.journal_mark_t = kw['t']     # world/ledger.py journal: a record a checker may read the vessels at

    # ---------------------------------------------------------------- the questions (defaults: a passive holder)
    def check_place(self, c, slot):
        fits = (self.slots.get(slot) or {}).get('fits')
        if fits and not ({c.family} | set(c.fits)) & set(fits):
            raise WorldError('DOES_NOT_FIT', '%s (%s) does not fit %s:%s, which takes %s.' % (c.id, c.info.get('name'), self.iid, slot,
                                                                                         ', '.join(fits)))

    def check_remove(self, c, slot):
        return None

    def check_fill(self, c, slot):
        return None

    def check_uncap(self, c, slot):
        """May container c be opened where it stands in this instrument (raise WorldError to refuse)."""
        return None

    def check_fill_from(self, c, slot, src):
        """May container c here be filled from container src (pour / pipette; e.g. only water into a water reservoir)."""
        return None

    def check_reach(self, c, slot, verb):
        """Can the robot reach container c where it stands in this instrument for ``verb`` (uncap, recap, pipette, scrape):
        a closed lid, a running programme or a sealed cavity says no (raise WorldError)."""
        return None

    def on_place(self, c, slot):
        return ''

    def on_remove(self, c, slot):
        return None

    def on_fill(self, c, slot):
        return None

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K}

    def before_invoke(self, cap, args):
        return None

    def after_invoke(self, cap, args, response):
        return None

    def after_read(self, values):
        """The agent read these state slots ({slot: value}) - a reading it obtained (audit2 12-02); default: nothing to note."""
        return None

    def pre_step(self, dt):
        return None

    def post_step(self, dt):
        return None

    def active(self):
        return False

    def holding(self, slot=None):
        return [c for c in self.world.containers.values()
                if c.location.get('instrument') == self.iid and (slot is None or c.location.get('slot') == slot)]


# ======================================================================== analysis instruments
def _need_open(c, iid, what):
    if c.closure and c.cap == 'on':
        raise WorldError('CAPPED', '%s is capped: %s cannot take %s from it.' % (c.id, iid, what),
                         '`chemlab robot uncap %s` first (it must stand: put it down, uncap, pick it up again).' % c.id)


def _liquid_or_all(c):
    liquid, solid, _ = c.phases()
    return liquid if liquid else dict(c.masses)


class GC8890BBridge(Bridge):
    """Agilent 8890B: the vial in the sample position becomes a template sample (spectral-library ids -> kg, the runtime's
    ``register_template_sample``); species the library has no fingerprint for are left out (no FID peak), as are those the
    detector does not see.  The agent loads it with ``sample.load --sample_id <id>``.  A capped 2 mL vial is fine: its screw cap
    carries a septum the injection needle goes through (Agilent screw-top vials with PTFE/silicone septum caps)."""
    slots = {'vial': {'fits': ('vial', 'gc_vial', 'agilent_vial_2ml', 'autosampler_vial'), 'about': 'sample vial position (2 mL screw vial)'}}

    # L6 gas lines (live lab inventory only): the four gases at the back of the GC (manual p.54) from the lab's lines.  Regulators at
    # 80 psi g (assumption: within the manual's "maximum source pressure must not exceed 100 psi"; the 8890 site-preparation guide
    # with the required pressures is not in our manual set); an inlet needs 90 % of it (world/gas.py INLET_MIN_FRACTION).
    GAS_INLET_PA = 80 * 6894.757
    GAS_PORTS = (('carrier', 'he', ('column', 'split_vent', 'septum_purge')), ('hydrogen', 'h2', ('hydrogen',)),
                 ('air', 'air', ('air',)), ('makeup', 'n2', ('makeup',)))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.feeds = []
        from . import gas as G
        if not getattr(G.network(world), 'live', None):
            return
        for gas, medium, keys in self.GAS_PORTS:
            if gas == 'makeup':
                mk = str((getattr(self.host, '_device', None) or {}).get('settings', {}).get('detector.makeup_gas') or 'N2')
                medium = {'N2': 'n2', 'He': 'he', 'ArMe': 'ar'}.get(mk, 'n2')
            f = G.InletFeed(self, medium, '%s_port' % gas, self.GAS_INLET_PA, rate=(lambda keys=keys: self._gas_mol_s(keys)),
                            on_dry=(lambda gas=gas: self._supply(gas, False)), on_back=(lambda gas=gas: self._supply(gas, True)))
            if f.line is not None:
                f.open_for_setup()
                self.feeds.append(f)

    def _gas_mol_s(self, keys):
        """What the GC flows now of one gas: the process's true flows (NTP m3/s, the EPC reference 25 C / 1 atm) -> mol/s."""
        from . import gas as G
        proc = getattr(self.host, '_process', None)
        if proc is None:
            return 0.0
        fl = proc.flows()
        return sum(float(fl.get(k) or 0.0) for k in keys) * G.NTP_MOL_M3

    def _supply(self, gas, on):
        """What the GC finds at its back-panel inlet (trusted host set_gas_supply, p.54)."""
        try:
            self.host_call('set_gas_supply', **{gas: bool(on)})
        except Exception as exc:                                                # noqa: BLE001
            self.note(gas_supply_error=str(exc))

    def pre_step(self, dt):
        for f in self.feeds:
            f.step(dt)

    def _templates(self):
        from ..hosts import import_runtime
        return import_runtime('basic40_templates.agilent_gc8890b')

    BASIS_M3 = 1e-6               # the template injects a fixed fraction of the registered contents: register them per 1 mL of the
                                  # vial's liquid, so peak areas follow concentration, not how full the vial is (a fixed injection volume)
    LID_OPEN_RAD = 1.0471975511965976     # the runtime's own loading convention: lid at least pi/3

    def _lid_open(self):
        return (_num(self.ev('lid.angle_rad').get('lid.angle_rad')) or 0.0) >= self.LID_OPEN_RAD - 1e-9

    def check_place(self, c, slot):
        if 'vial' not in c.type_id:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 2 mL GC vial, not %s.' % (self.iid, slot, c.info.get('name')),
                             'pour or pipette a little of the sample into a clean vial_2ml_* first.')
        if not self._lid_open():
            raise WorldError('LID_CLOSED', 'the sampling lid of %s is closed.' % self.iid,
                             'open it first: `chemlab call %s lid.set_angle --angle_rad 1.1`.' % self.iid)

    def check_remove(self, c, slot):
        if not self._lid_open():
            raise WorldError('LID_CLOSED', 'the sampling lid of %s is closed.' % self.iid,
                             'open it first: `chemlab call %s lid.set_angle --angle_rad 1.1`.' % self.iid)

    def on_remove(self, c, slot):
        if self.ev('sample.loaded').get('sample.loaded'):                   # the vial leaves: the runtime's virtual slot empties too
            from ..labbackend import OPERATOR
            r = self.world.backend._invoke_raw(self.inst, OPERATOR, 'sample.unload', {}, self.request_id('unload'))
            self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))

    def register(self, c):
        T = self._templates()
        comp, left_out = {}, []
        pool = _liquid_or_all(c)
        vol = sum(m / (S.density(sid) or 1000.0) for sid, m in pool.items())
        scale = self.BASIS_M3 / vol if vol > 0 else 1.0
        for sid, kg in sorted(((k, m * scale) for k, m in pool.items()), key=lambda kv: -kv[1]):
            cid = T.common.resolve_compound_id(sid)
            if cid is None or T.fingerprint(cid, 'nonpolar') is None or kg <= 0:
                left_out.append(sid)
                continue
            if len(comp) >= T.MAX_SPECIES:
                left_out.append(sid)
                continue
            comp[cid] = min(kg, T.MAX_VIAL_MASS_KG)
        if not comp:
            self.note(container=c.id, registered=None, left_out=left_out)
            self.registered(c, None)
            return None, 'nothing in %s gives a GC-FID peak' % c.id
        sid = self.sample_id(c)
        self.host_call('register_template_sample', sample_id=sid, composition_kg=comp, truth={'container': c.id})
        self.note(container=c.id, registered=sid, composition_kg=comp, left_out=left_out, basis_m3=self.BASIS_M3)
        self.registered(c, sid)
        return sid, 'the GC knows this vial as sample %s (`chemlab call %s sample.load --sample_id %s`)' % (sid, self.iid, sid)

    def _registry(self):
        ev = self.ev('sample.loaded', 'sample.id')
        return [self.inst.host.host._samples], (ev.get('sample.id') if ev.get('sample.loaded') else None)

    # ---------------------------------------------------------------- the run record (evaluator only)
    # The runtime keeps only its last run (gc.last_run) and no method with it.  For the evaluator's measurement record
    # (labtasks.common.measurements) the bridge notes, at every agent run.start, the set points and Active Method parts the
    # template chromatogram is computed from, and - before a load or start can replace it - the previous run's gc.last_run.
    def before_invoke(self, cap, args):
        if cap in ('sample.load', 'sample.unload', 'run.start'):
            self._note_last_run()
        if cap == 'sample.load':
            self.retire_stale()

    def after_invoke(self, cap, args, response):
        if cap == 'run.start' and response.get('status') in ('succeeded', 'accepted'):
            ev = self.ev('sample.loaded', 'sample.id', 'thermal.oven.setpoint_k', 'thermal.inlet.setpoint_k', 'thermal.fid.setpoint_k')
            rt = self.inst.host.host
            method = {'oven_K': _num(ev.get('thermal.oven.setpoint_k')), 'inlet_K': _num(ev.get('thermal.inlet.setpoint_k')),
                      'fid_K': _num(ev.get('thermal.fid.setpoint_k'))}
            for key, fn in (('oven_program', '_template_oven_program'), ('inlet', '_template_inlet')):
                try:
                    method[key] = getattr(rt, fn)() if hasattr(rt, fn) else None
                except Exception:                                           # noqa: BLE001 - the record then lacks it
                    method[key] = None
            self.note(run_started=ev.get('sample.id') if ev.get('sample.loaded') else None, method=method,
                      run_length_s=_num((response.get('result') or {}).get('run_length_s')))

    def last_run(self):
        """gc.last_run without its trace (None before the first run)."""
        lr = self.ev('gc.last_run').get('gc.last_run')
        return {k: v for k, v in lr.items() if k != 'trace'} if isinstance(lr, dict) else None

    def _note_last_run(self):
        lr = self.last_run()
        if lr is None:
            return
        key = (lr.get('start'), lr.get('sample_id'), lr.get('elapsed_s'), lr.get('aborted'))
        if key != getattr(self, '_last_run_key', None):
            self._last_run_key = key
            self.note(run_ended=lr.get('sample_id'), last_run=lr)

    def on_place(self, c, slot):
        return self.register(c)[1]

    def on_fill(self, c, slot):
        self.register(c)


class Spinsolve80Bridge(Bridge):
    """Magritek Spinsolve 80: an NMR tube in the probe becomes a template sample (amount in mol per library compound, up to 8,
    largest first; the runtime's ``register_template_sample``)."""
    slots = {'probe': {'fits': ('nmr_tube',), 'about': 'sample position (5 mm NMR tube)'}}

    def check_place(self, c, slot):
        if 'nmr_tube' not in c.type_id:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 5 mm NMR tube, not %s.' % (self.iid, slot, c.info.get('name')),
                             'pipette about 0.6 mL of the sample into a clean nmr_tube_* first.')

    def _library(self):
        p = S.REACTIONS_DIR / 'magritek_spinsolve80_nmr_library' / 'templates.json'
        return {r['substance_id'] for r in json.loads(p.read_text(encoding='utf-8'))['templates']}

    def register(self, c):
        lib = self._library()
        comp, left_out = [], []
        for sid, kg in sorted(_liquid_or_all(c).items(), key=lambda kv: -kv[1] / S.molar_mass(kv[0])):
            mol = kg / S.molar_mass(sid)
            if sid not in lib or len(comp) >= 8 or mol <= 0:
                left_out.append(sid)
                continue
            comp.append({'substance_id': sid, 'amount_mol': min(mol, 1.0)})
        if not comp:
            self.note(container=c.id, registered=None, left_out=left_out)
            self.registered(c, None)
            return 'nothing in %s is in the NMR library' % c.id
        sid = self.sample_id(c)
        iid = self.inst.entry.get('instance_id') or self.iid
        self.host_call('register_template_sample', instance_id=iid, sample_id=sid, composition=comp)
        self.note(container=c.id, registered=sid, composition=comp, left_out=left_out)
        self.registered(c, sid)
        return 'the NMR knows this tube as sample %s (`chemlab call %s sample.insert --sample_id %s`)' % (sid, self.iid, sid)

    def _registry(self):
        inst = self.inst.host.host._instances.get(self.inst.entry.get('instance_id') or self.iid)
        if inst is None:
            return None
        return [inst['samples']] + ([inst['template_samples']] if 'template_samples' in inst else []), inst.get('sample_id')

    def before_invoke(self, cap, args):
        if cap == 'sample.insert':
            self.retire_stale()

    def on_place(self, c, slot):
        return self.register(c)

    def on_fill(self, c, slot):
        self.register(c)


class MP70Bridge(Bridge):
    """METTLER TOLEDO MP70: a container of solid put on the sample stage has a capillary filled from it (about 3 mg of its solid)
    into the first free channel - the runtime's evaluator ``sample.configure`` (its capillary insert).  One compound per
    capillary: the main solid species; everything else in the solid (and liquid left in it) counts as impurity (purity =
    mass fraction of the main species), which the runtime turns into a lower, broader melt."""
    slots = {'sample': {'fits': None, 'about': 'stage where the capillaries are filled from a container of dry solid'}}
    ALIASES = {'aspirin': 'acetylsalicylic_acid'}
    CAPILLARY_KG = 3e-6

    def check_place(self, c, slot):
        _need_open(c, self.iid, 'solid for a capillary')

    # ---------------------------------------------------------------- what stands in each channel (envfix 12-03f)
    def _filled(self):
        """{channel 0-3: container id} of the capillaries this bridge filled that are still in the furnace (kept from now on; for a
        world saved before, rebuilt once from the notes: fills, less the channels emptied since)."""
        own = self.__dict__.get('filled')
        if own is None:
            own = {}
            for n in self.notes:
                if 'channel' in n and 'args' in n:
                    own[n['channel']] = n.get('container')
                for ch in n.get('unloaded_channels') or []:
                    own.pop(ch, None)
                if 'agent_unload' in n:
                    own.pop(n['agent_unload'], None)
            self.filled = own
        return own

    def _check_standard(self):
        """{channel 0-3: substance id} of the capillaries the default lab's set-up puts in (its check standard: the set-up steps
        tagged "default": "standard")."""
        out = {}
        for st in self.inst.entry.get('setup') or []:
            a = st.get('arguments')
            if st.get('capability') == 'sample.configure' and st.get('default') == 'standard' and isinstance(a, dict):
                out[a.get('channel')] = a.get('substance_id')
        return out

    def channel_contents(self):
        """[(channel 0-3, kind, text)] of the furnace now: 'own' - a capillary filled from a world container ("capillary filled from
        <id>"), 'lab' - a capillary the lab put in (the default lab's check standard: "the lab's benzoic acid check standard"),
        'empty'.  The lab's capillaries are real and are measured with every run; they are named so that a reading of their channel is
        not taken for a sample's (before, nothing told the two apart: `robot look` showed the stage free, `status` said 'capillaries
        yes' and a run with nothing filled gave the standard's clear points on channels 1 and 2)."""
        try:
            smp = {int(ch): s for ch, s in (getattr(self.host, 'samples', None) or {}).items()}
        except (TypeError, ValueError):
            smp = {}
        own, std = self._filled(), self._check_standard()
        out = []
        for ch in range(4):
            s = smp.get(ch)
            if s is None:
                out.append((ch, 'empty', 'empty'))
            elif own.get(ch):
                out.append((ch, 'own', 'capillary filled from %s' % own[ch]))
            elif std.get(ch) and std[ch] == (s or {}).get('substance_id'):
                out.append((ch, 'lab', 'the lab\'s %s check standard' % str(std[ch]).replace('_', ' ')))
            else:
                out.append((ch, 'lab', 'a capillary the lab put in'))
        return out

    def _channels_line(self):
        return 'capillaries in the furnace - ' + '; '.join('channel %d: %s' % (ch + 1, text) for ch, _, text in self.channel_contents())

    def look_extra(self):
        return [self._channels_line()]

    def status_extra(self):
        """A line for the class `status` (compile/classes/property_meter.py)."""
        return [self._channels_line()]

    def result_detail(self, channel):
        """What the capillary of a result's channel (0-3) is, for the class `result` / `measure --wait` lines."""
        return next((text for ch, _, text in self.channel_contents() if ch == channel), None)

    def requirement_detail(self, slot):
        """`measure` with no capillary loaded (sample.loaded_count 0): the fact from the world ((message, fix); None: the mapping's text)."""
        if slot != 'sample.loaded_count' or any(kind != 'empty' for _, kind, _ in self.channel_contents()):
            return None
        return 'no capillary is in the furnace of %s: its four channels are empty.' % self.iid, 'see `chemlab robot look %s`.' % self.iid

    def after_invoke(self, cap, args, response):
        if cap == 'sample.unload' and response.get('status') == 'succeeded' and isinstance((args or {}).get('channel'), int):
            self._filled().pop(args['channel'], None)                       # the agent took that capillary out

    def _unload_measured(self):
        """Capillaries that went through a run are single-use (the runtime marks every loaded one 'used' at analysis start and
        refuses a new start while one is loaded): the operator takes them out - melted or not, e.g. the default lab's benzoic
        acid check capillaries after a run that ended below 122 C - before filling new ones (furnace at most 50 C, the
        runtime's rule)."""
        ev = self.ev()
        if (_num(ev.get('thermal.indicated_temperature_k')) or 0.0) > 323.15:
            return []
        try:
            used = {int(ch) for ch, smp in (getattr(self.host, 'samples', None) or {}).items() if (smp or {}).get('used')}
        except (TypeError, ValueError):
            used = set()
        out = []
        for ch in range(4):
            if ch in used or ev.get('channel_%d.onset_k' % ch) is not None or ev.get('channel_%d.clear_k' % ch) is not None:
                r = self.ev_invoke('sample.unload', {'channel': ch})
                if r.get('status') == 'succeeded':
                    out.append(ch)
                    self._filled().pop(ch, None)
        if out:                                 # what the capillaries showed goes with them into the record
            self.note(unloaded_channels=out, results={ch: self._channel_result(ev, ch) for ch in out})
        return out

    @staticmethod
    def _channel_result(ev, ch):
        return {k: _num(ev.get('channel_%d.%s' % (ch, k))) for k in ('onset_k', 'clear_k')}

    def before_invoke(self, cap, args):
        """The agent takes a capillary out: its result goes into the record first (labtasks.common.measurements)."""
        if cap == 'sample.unload' and isinstance((args or {}).get('channel'), int):
            ch = args['channel']
            res = self._channel_result(self.ev('channel_%d.onset_k' % ch, 'channel_%d.clear_k' % ch), ch)
            if any(v is not None for v in res.values()):
                self.note(agent_unload=ch, results={ch: res})

    def on_place(self, c, slot):
        liquid, solid, _ = c.phases()
        if not solid:
            return 'no solid in %s: nothing to fill a capillary with' % c.id
        out = self._unload_measured()
        swapped = (' (the lab operator first took out the used capillaries of channel%s %s)' % (
            's' if len(out) > 1 else '', ', '.join(str(ch + 1) for ch in out))) if out else ''
        main = max(solid, key=solid.get)
        tot = sum(solid.values()) + sum(liquid.values())
        purity = max(0.5, min(1.0, solid[main] / tot))
        busy = set()
        for k, v in self.ev().items():
            if k.startswith('channel_') and k.endswith('.loaded') and v:
                busy.add(int(k.split('_')[1].split('.')[0]))
        r = None
        for ch in range(4):
            if ch in busy:
                continue
            args = {'channel': ch, 'substance_id': self.ALIASES.get(main, main), 'mass_kg': min(self.CAPILLARY_KG, solid[main]),
                    'purity': round(purity, 4), 'particle_size_m': 5e-5, 'decomposition_onset_k': None, 'decomposition_source': ''}
            r = self.ev_invoke('sample.configure', args)
            if r.get('status') == 'succeeded':
                c.take_mass(main, args['mass_kg'])
                self._filled()[ch] = c.id
                self.note(container=c.id, channel=ch, args=args)
                return 'filled a capillary from %s into channel %d%s (`chemlab run %s result --channel %d`)' % (c.id, ch + 1, swapped, self.iid, ch + 1)
            msg = ((r.get('error') or {}).get('message') or '')
            if 'occupied' not in msg:
                break
        self.note(container=c.id, refused=r)
        return 'could not fill a capillary: %s' % (NW.why(((r or {}).get('error') or {}).get('message')) or 'all channels are occupied')


class FTIR4700Bridge(Bridge):
    """JASCO FT/IR-4700 with ATR: a drop or a few mg of the container's main component (the runtime takes one compound per
    sample: ``register_template_sample``); minor components are not seen.  Round 5 (request R2): a pressed KBr disc
    in its 13 mm pellet holder goes into the transmission slide mount (``pellet``); what the disc gives is world/powder.pellet_ir
    (main substance, peak absorbance from the loading and thickness; unusable discs give no spectrum).  ``atr_available`` = False
    (set by a task: the ATR accessory is out for service) makes the ATR refuse, so a disc is the only way in."""
    slots = {'atr': {'fits': None, 'about': 'ATR crystal: a drop of liquid or a little solid is taken from the container'},
             'pellet': {'fits': ('pellet_holder',), 'about': 'transmission slide mount (standard 3 in x 2 in) of the sample '
                                                              'compartment: a pressed KBr disc in its 13 mm pellet holder'}}
    atr_available = True
    LID_LOAD_RAD = 1.0471975511965976   # pi/3: the runtime's own clearance for sample.load / unload and accessory changes

    def _lid_check(self, what):
        """Both slots are inside the sample compartment, under its lid (lid.angle_rad, 0 = closed; the runtime refuses sample.load
        and sample.unload under 60 deg).  fix-5 11-07: before this, a place / pick went through the closed lid (identify_solid_1 #8)."""
        import os
        if os.environ.get('CHEMLAB_JASCO_LID', '1') != '1':           # a switch (default on)
            return
        if (_num(self.ev('lid.angle_rad').get('lid.angle_rad')) or 0.0) < self.LID_LOAD_RAD - 1e-9:
            raise WorldError('LID_CLOSED', 'the sample compartment lid of %s is closed: %s.' % (self.iid, what),
                             'open it first: `chemlab run %s open lid`.' % self.iid)

    def check_remove(self, c, slot):
        self._lid_check('%s is inside it' % c.id)
        super().check_remove(c, slot)

    def check_reach(self, c, slot, verb):
        self._lid_check('%s is inside it' % c.id)
        super().check_reach(c, slot, verb)

    def check_place(self, c, slot):
        self._lid_check('nothing can be put into the compartment')
        if slot == 'pellet':
            from . import powder as W
            if c.family != 'pellet_holder' or not W.specimen(c):
                raise WorldError('DOES_NOT_FIT', '%s:pellet takes a pressed disc in a 13 mm pellet holder (Specac GS03410).' % self.iid,
                                 'press a KBr disc and `chemlab robot extract DIE --to HOLDER` it.')
            return
        if not self.atr_available:
            raise WorldError('ATR_UNAVAILABLE', 'the ATR accessory of %s is out for service today.' % self.iid,
                             'measure a pressed KBr disc in the transmission mount (%s:pellet).' % self.iid)
        _need_open(c, self.iid, 'a drop or a few mg')

    def on_place(self, c, slot):
        if slot == 'pellet':
            return self._on_place_pellet(c)
        liquid, solid, _ = c.phases()
        pool = solid or liquid
        if not pool:
            return '%s is empty' % c.id
        main = max(pool, key=pool.get)
        sid = self.sample_id(c)
        try:
            self.host_call('register_template_sample', sample_id=sid, substance_id=main, phase='solid' if solid else 'liquid')
        except Exception as exc:                                            # noqa: BLE001 - not in the IR library
            self.note(container=c.id, refused=str(exc), main=main)
            self.registered(c, None)
            return 'the IR library has no spectrum for what is in %s' % c.id
        self.note(container=c.id, registered=sid, main=main)
        self.registered(c, sid)
        return 'a drop of %s is on the ATR crystal as sample %s (`chemlab call %s sample.load --sample_id %s`)' % (c.id, sid, self.iid, sid)

    def _on_place_pellet(self, c):
        from . import powder as W
        ir = W.pellet_ir(c)
        if not ir or not ir.get('usable') or not ir.get('substance_id'):
            self.note(container=c.id, registered=None, pellet=ir)
            self.registered(c, None)
            return 'the disc in %s gives no usable spectrum (%s)' % (c.id, (ir or {}).get('note') or 'no disc')
        sid = self.sample_id(c)
        try:
            self.host_call('register_template_sample', sample_id=sid, substance_id=ir['substance_id'], phase='solid',
                           peak_absorbance=ir['peak_absorbance'])
        except Exception as exc:                                            # noqa: BLE001 - not in the IR library
            self.note(container=c.id, refused=str(exc), main=ir['substance_id'])
            self.registered(c, None)
            return 'the IR library has no spectrum for what is in the disc in %s' % c.id
        self.note(container=c.id, registered=sid, pellet=ir)
        self.registered(c, sid)
        return 'the disc in %s is in the beam as sample %s (`chemlab call %s sample.load --sample_id %s`)%s' % (
            c.id, sid, self.iid, sid, ('; ' + ir['note']) if ir.get('note') else '')

    def _registry(self):
        ev = self.ev('sample.loaded', 'sample.id')
        return [self.inst.host.host._samples], (ev.get('sample.id') if ev.get('sample.loaded') else None)

    def before_invoke(self, cap, args):
        if cap == 'sample.load':
            self.retire_stale()


BRIDGES = {
    'agilent_gc8890b': GC8890BBridge,
    'magritek_spinsolve80': Spinsolve80Bridge,
    'mt_mp70': MP70Bridge,
    'jasco_ftir4700': FTIR4700Bridge,
}


PLUGIN_ERRORS = {}                  # module name -> the import error of a bridges_*.py module that was skipped

# request R1 of agent gas): robot verbs that world modules add (gas lines: connect, disconnect, valve, ...).  A module
# registers them on import with register_robot_verbs; generic.py dispatches `chemlab robot VERB ...` to them and lists their help.
ROBOT_PLUGIN_VERBS = {}             # verb -> fn(world, robot, verb, pos, opts) -> reply text (raise WorldError to refuse)
ROBOT_PLUGIN_HELP = []              # help lines (already formatted like generic.ROBOT_HELP's)
ROBOT_PLUGIN_READONLY = set()       # verbs that only report: no lab time, no request-log entry, the text as it is
ROBOT_PLUGIN_RAW = {}               #: verb -> the module's own function; ROBOT_PLUGIN_VERBS holds it wrapped by
                                    # executor.plugin_verb (the function itself runs when the world has no physical executor)


def register_robot_verbs(verbs, help_lines=(), read_only=()):
    from .executor import plugin_verb
    for verb, fn in dict(verbs).items():
        if ROBOT_PLUGIN_RAW.get(verb, fn) is not fn:
            raise ValueError('robot verb %r is registered twice' % verb)
        ROBOT_PLUGIN_RAW[verb] = fn
        ROBOT_PLUGIN_VERBS[verb] = fn if verb in read_only else plugin_verb(verb, fn)
    for line in help_lines:
        if line not in ROBOT_PLUGIN_HELP:
            ROBOT_PLUGIN_HELP.append(line)
    ROBOT_PLUGIN_READONLY.update(read_only)


def load_plugins():
    """Import process_bridges and every world/bridges_*.py module: each registers its classes into BRIDGES on import.

    A module that fails to import is skipped with one warning on stderr and kept in PLUGIN_ERRORS (many bridge modules
    are written in parallel; one broken file must not take down every lab).  tests_world checks that PLUGIN_ERRORS stays empty."""
    import importlib
    import pkgutil
    import sys
    from . import process_bridges                                            # noqa: F401 - the reactor / work-up bridges
    from .. import world as pkg
    for m in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
        if m.name.startswith('bridges_') and m.name not in PLUGIN_ERRORS:
            try:
                importlib.import_module('%s.%s' % (pkg.__name__, m.name))
            except Exception as exc:                                        # noqa: BLE001
                PLUGIN_ERRORS[m.name] = '%s: %s' % (type(exc).__name__, exc)
                print('chemlab.world: skipped bridge module %s (%s)' % (m.name, PLUGIN_ERRORS[m.name]), file=sys.stderr)
    for iid, own in additions.instruments().items():                        # the instruments of your additions
        if own['bridge'] and iid not in BRIDGES:
            mod, _, cls = own['bridge'].partition(':')
            BRIDGES[iid] = getattr(importlib.import_module(mod), cls)


def make_bridges(world):
    load_plugins()
    out = {}
    for iid in getattr(world.backend, 'instruments', {}):
        cls = BRIDGES.get(iid)
        if cls is not None:
            out[iid] = cls(world, iid)
    return out
