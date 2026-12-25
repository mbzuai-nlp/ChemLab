"""Gas analysis on the gas lines of the material world: the analyzers take the gas that is really in the
line they are connected to (world/gas.py, agent gas's network) and their runtimes measure it.

* ``eco_ncld822`` ECO PHYSICS nCLD 822 M chemiluminescence NO/NOx analyzer: sample port ``eco_ncld822:sample_in``; while it is
  powered and tubed to a line its internal pump draws the brochure's 1.0 l/min (critical restrictors: flow ~ inlet pressure, as the
  runtime's own model) from that line; the gas at the port (composition, pressure, temperature) is the runtime's host sample
  (evaluator ``inlet.connect``).  Brochure (CS/references/manuals/eco_ncld822/datasheet__ncld822m_brochure.pdf p.2): sample flow
  1.0 l/min, input pressure 600-1200 mbar abs., flow diagram inlet filter -> restrictors -> chambers -> ozone scrubber -> vacuum
  pump (exhaust into the room at the station: the fume hood).
* ``vaisala_dmt152`` Vaisala DRYCAP DMT152 in its DMT242SC2 flow-through sampling cell (user guide M210865EN-K section 4.6.2
  p.21: Swagelok 1/4 in. inlet and outlet; 4.5 p.20-21 'Flow ... 1-2 l/min is enough', 'flush the sampling lines with dry gas'):
  ports ``vaisala_dmt152:cell_in`` / ``cell_out`` (one node); the cell gas (water mole fraction, pressure, temperature, carrier) is
  the runtime's process gas (evaluator ``process.set``).
* ``inficon_ul1000fab`` INFICON UL1000 Fab helium leak detector (operating manual iina70en1-14).  Sniffer mode (SL200 sniffer
  line): the agent puts the sniffer tip at a gas fitting (``sniffer.position --target PORT``); helium really leaking there
  (world/gas.py leaks of the connection at that port) is what the runtime's sniffer sees (the sniffed object is declared by the
  trusted host with the fitting's actual helium leak rate).  Vacuum mode: the line tubed to ``inficon_ul1000fab:inlet`` is the
  runtime's part (its leaking fittings as helium standard leak rates); the line follows the runtime's inlet pressure, the spray gun
  on a fitting also sprays the world fitting (gas.py v1.3 set_spray).
* ``markes_unityxr`` Markes UNITY-xr thermal desorber: an uncapped Tenax TA tube (labware.markes_tenax_ta_tube_ss) in its tube
  position is the runtime's sample; the cold-trap packet goes to the Agilent 8890B as template sample ``td-<tube>``; pumped
  sampling of a gas line onto a tube at the place ``td_sampling:S1`` (ports ``td_sampling:inlet`` / ``outlet``) with the TDTS20
  retention volumes the runtime itself uses.
* ``stanford_rga100`` SRS RGA100 on the two-stage pressure-reducing inlet of SRS's own design (RGA manual Appendix B, Fig. 4:
  capillary + bypass diaphragm pump + aperture to the RGA; the same inlet as SRS's UGA: catalog 'Universal Gas Analyzer
  Specifications': inlet flow 1 to 10 ml/min at atmospheric pressure, RGA operating pressure 5e-6 Torr, sample inlet 1 mbar to 1
  bar on a 1/8 in. fitting): port ``stanford_rga100:inlet``; at every ``scan.start`` the chamber holds the line gas reduced to
  5e-6 Torr per atmosphere of inlet pressure (a pure gas is booked as a calibration standard, a mixture as a sample, a capped
  inlet as a blank: the runtime's ``sample.load``).

Stated assumptions are next to each constant.  What the world cannot hand an instrument (a species the runtime has no data for)
is left out and recorded in the bridge notes (evaluator).
"""
import math

from . import substances as S
from .bridges import Bridge, BRIDGES, _num
from .world import WorldError

R = 8.314462618
P_ATM = 101325.0


def _G():
    from . import gas as G                       # agent gas's module; imported lazily so this module always imports
    return G


def _frac(d):
    t = sum(v for v in d.values() if v > 0)
    return {k: v / t for k, v in d.items() if v > 0} if t > 0 else {}


def _changed(new, old, rel, abs_):
    """True when composition dict new differs from old by more than rel (relative) or abs_ (absolute) in any species."""
    if old is None:
        return True
    for k in set(new) | set(old):
        a, b = new.get(k, 0.0), old.get(k, 0.0)
        if abs(a - b) > max(rel * max(abs(a), abs(b)), abs_):
            return True
    return False


class GasLineBridge(Bridge):
    """An instrument whose sample is the gas in a line of world/gas.py: declares its ports, steps the network, reads it."""
    PORTS = ()                       # (port id, dict of add_port keywords)
    JOINS = ()                       # (a, b, key)
    VOLUMES = ()                     # (port id, extra volume m3)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._gas_error = None
        self._ports_made = False
        self.net()

    def net(self):
        """The lab's gas network with this instrument's ports on it (None if world/gas.py is not available)."""
        try:
            G = _G()
            net = G.network(self.world)
        except Exception as exc:                                            # noqa: BLE001 - no gas lines in this lab
            if self._gas_error is None:
                self._gas_error = '%s: %s' % (type(exc).__name__, exc)
                self.note(gas_unavailable=self._gas_error)
            return None
        if not self._ports_made:
            for pid, kw in self.PORTS:
                net.add_port(pid, **kw)
            for a, b, key in self.JOINS:
                net.join(a, b, key)
            for pid, v in self.VOLUMES:
                net.add_volume(pid, v)
            self._ports_made = True
        return net

    def stream(self, pid):
        net = self.net()
        if net is None:
            return None
        try:
            return net.stream(pid)
        except Exception as exc:                                            # noqa: BLE001
            self.note(stream_error='%s: %s' % (type(exc).__name__, exc), port=pid)
            return None

    def tick(self, dt):
        net = self.net()
        if net is not None:
            net.tick(dt)
        return net

    def rt(self):
        """The runtime object, its clock brought up to the lab's (the host applies deferred steps lazily)."""
        self.inst.host.flush()
        return self.inst.host.host

    LOOK = ()                        # manual-grounded hints for `chemlab robot look INST` (no answers)

    def look_extra(self):
        """`chemlab robot look INST`: the instrument's gas ports, the tubing on each, and how it is used on a line."""
        net = self.net()
        out = []
        if net is not None and self.PORTS:
            out.append('  gas ports (chemlab robot connect A B; chemlab robot lines):')
            for pid, _ in self.PORTS:
                c = net.connection_at(pid)
                to = (c.b if c.a == pid else c.a) if c else None
                out.append('  %-30s %-30s %s' % (pid, ('-> ' + to) if to else '(free)', net.ports[pid].about))
        return out + ['  ' + x for x in self.LOOK]


# ======================================================================== ECO PHYSICS nCLD 822 M
NCLD = 'eco_ncld822'
NCLD_PORT = 'eco_ncld822:sample_in'
NCLD_Q_NOM_M3_S = 1.0e-3 / 60.0       # 1.0 l/min (brochure p.2), at 101325 Pa / 298.15 K as the runtime takes it (its stated assumption)
NCLD_T_REF = 298.15
NCLD_REL, NCLD_ABS = 2e-3, 2e-8        # push the line gas again when a fraction moves by 0.2 % (or 0.02 ppm): about the zero noise
NCLD_P_REL = 2e-3


class NCLD822Bridge(GasLineBridge):
    """nCLD 822 M on a gas line: the gas at eco_ncld822:sample_in is the analyzer's sample; its pump draws 1.0 l/min of it."""
    PORTS = ((NCLD_PORT, dict(about='nCLD 822 M sample gas inlet (1/4 in. fitting, inlet filter): the analyzer pump draws 1.0 l/min '
                                    'through critical restrictors (flow follows the inlet pressure); feed 600-1200 mbar abs. - from a '
                                    'pressurised line through a tee with an excess vent; tubing off: it draws room air (brochure p.2); '
                                    'inlet.connect_standard puts a calibration cylinder on the inlet instead, inlet.disconnect takes it off '
                                    'again (back to this tubing)',
                              kind='port')),)

    LOOK = ('dual-chamber CLD with metal converter and cooled PMT: measure or calibrate only when status.phase is ready (brochure p.2)',
            'four freely selectable ranges 5-5000 ppm (range.configure / range.select): over range is flagged, not switched',
            'calibration: calibration.zero on zero gas, then calibration.configure with the span cylinder\'s certificate value and '
            'calibration.span on that cylinder (both average over window_s)',
            'NO2 = NOx - NO (converter channel); readings are wet-basis mole fractions of the gas that arrives')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.pushed = None               # (composition, p, T) last handed to the runtime
        self.manual = None               # (runtime inlet.source, world signature) while the agent's own inlet choice holds
        self.drawing = False
        self.dropped = set()
        self._configure_plant()

    def _configure_plant(self):
        w = self.world
        args = dict(ambient_temperature_k=min(333.15, max(253.15, w.ambient_K)), ambient_pressure_pa=P_ATM,
                    ambient_relative_humidity=min(1.0, max(0.0, float(getattr(w, 'ambient_rh', 0.5) or 0.0))))
        r = self.ev_invoke('plant.configure', args)
        self.note(plant=args, status=r.get('status'))

    def _known(self):
        try:
            from ..hosts import import_runtime
            m = import_runtime('asset_runtime.eco_ncld822')
            return set(m.N_ATOMS) | set(m.quench_coefficients()) | {'oxygen', 'nitrogen', 'water', 'ozone', 'carbon_dioxide', 'carbon_monoxide',
                                                                    'methane', 'sulfur_dioxide', 'hydrogen_sulfide', 'argon', 'hydrogen'}
        except Exception:                                                   # noqa: BLE001
            return {'nitric_oxide', 'nitrogen_dioxide', 'oxygen', 'nitrogen', 'water', 'carbon_dioxide', 'argon', 'hydrogen'}

    def _sig(self, s):
        net = self.net()
        conn = net.connection_at(NCLD_PORT) if net is not None else None
        return (bool(s and s['connected']), s['node'] if s else None, conn.id if conn else None)

    def _rate(self, net, dt):
        """mol/s the analyzer pump draws: 1.0 l/min at 101325 Pa scaled with the inlet pressure (critical restrictors)."""
        rt = self.rt()
        if not getattr(rt, 'powered', False):
            return 0.0
        p = net.pressure(NCLD_PORT)
        return NCLD_Q_NOM_M3_S * p / (R * NCLD_T_REF)

    def _draw(self, on):
        net = self.net()
        if net is None or on == self.drawing:
            return
        if on:
            net.add_draw(NCLD_PORT, self._rate, exhaust=None, key='eco_ncld822:pump')
        else:
            net.remove_draw('eco_ncld822:pump')
        self.drawing = on
        self.note(pump_draw=on)

    def active(self):
        """Fine clock steps while the powered analyzer draws from a line (or is about to: tubing on its inlet)."""
        if not getattr(self.rt(), 'powered', False):
            return False
        net = self.net()
        return self.drawing or bool(net is not None and self.manual is None and net.connected(NCLD_PORT))

    def hold_inlet(self, source):
        """The analyzer's own calibration-gas inlet is in use (the agent's inlet.connect_standard, or a task set-up doing the same as
        the trusted host): the world line at the port is not sampled until inlet.disconnect or a tubing change at the port."""
        s = self.stream(NCLD_PORT)
        self.manual = (source, self._sig(s))
        self._draw(False)
        self.pushed = None
        self.note(agent_inlet=source, world_line_not_sampled=bool(s and s['connected']))

    def release_inlet(self):
        """Back to the world line (or room air when no tubing is on the port)."""
        self.manual = None
        self.pushed = None
        self.note(agent_inlet='world line')
        self.sync()

    def after_invoke(self, cap, args, response):
        if (response or {}).get('status') not in ('succeeded', 'accepted'):
            return
        if cap == 'inlet.connect_standard':
            self.hold_inlet((response.get('result') or {}).get('source'))
        elif cap == 'inlet.disconnect':                 # the calibration gas comes off: the analyzer samples its tubing again
            self.release_inlet()

    def post_step(self, dt):
        self.tick(dt)
        self.sync()

    def sync(self):
        s = self.stream(NCLD_PORT)
        if s is None:
            return
        sig = self._sig(s)
        if self.manual is not None:
            if self.manual[1] == sig:
                return                                                       # the agent's calibration gas / room air holds
            self.manual = None
        rt = self.rt()
        if not s['connected']:
            self._draw(False)
            if getattr(rt, 'source', None) != 'ambient_air':
                r = self.ev_invoke('inlet.disconnect', {})
                self.note(inlet='room air (tubing off)', status=r.get('status'))
            self.pushed = None
            return
        self._draw(True)
        known = self._known()
        y = {}
        for sid, v in s['y'].items():
            if v <= 1e-12:
                continue
            if sid in known:
                y[sid] = v
            elif sid not in self.dropped:
                self.dropped.add(sid)
                self.note(left_out=sid, why='not in the nCLD runtime species set: taken as balance nitrogen (no quench data)')
        comp = {k: v for k, v in y.items() if k != 'nitrogen'}
        p = min(3.0e5, max(1.0e4, s['p_pa']))
        T = min(773.15, max(253.15, s['T_K']))
        old = self.pushed
        if getattr(rt, 'source', None) == 'sample' and old is not None and not _changed(comp, old[0], NCLD_REL, NCLD_ABS) \
                and abs(p - old[1]) <= NCLD_P_REL * old[1]:
            return
        tot = sum(comp.values())
        if tot > 1.0:
            comp = {k: v / tot for k, v in comp.items()}
        r = self.ev_invoke('inlet.connect', {'composition': comp, 'pressure_pa': p, 'temperature_k': T, 'label': 'world:%s' % s['node']})
        self.pushed = (comp, p, T)
        self.note(pushed=dict(comp), p_pa=p, T_K=T, node=s['node'], line_p_pa=s['p_pa'], status=r.get('status'),
                  error=(r.get('error') or {}).get('code'))

    def inlet_truth(self, t=None):
        """The pushes (evaluator): [(t, composition, p)] of what the analyzer's inlet held, oldest first."""
        return [(n['t'], n['pushed'], n['p_pa']) for n in self.notes if 'pushed' in n and (t is None or n['t'] <= t)]


# ======================================================================== Vaisala DMT152 in a DMT242SC2 sampling cell
DMT = 'vaisala_dmt152'
DMT_IN, DMT_OUT = 'vaisala_dmt152:cell_in', 'vaisala_dmt152:cell_out'
DMT_CELL_V_M3 = 5e-6                 # assumption: free gas volume of the DMT242SC2 cell around the probe (~5 mL; no figure published)
DMT_REL, DMT_ABS_UMOL = 5e-3, 0.005  # push again when the water content moves by 0.5 % or 0.005 umol/mol
DMT_P_REL = 2e-3


class DMT152Bridge(GasLineBridge):
    """DMT152 in its flow-through sampling cell: the cell gas is the transmitter's process gas."""
    PORTS = ((DMT_IN, dict(about='DMT242SC2 sampling cell inlet of the DMT152 (Swagelok 1/4 in.; user guide 4.6.2): the probe sits in '
                                 'the flowing gas; 1-2 l/min through the cell is enough (4.5), flush the lines with dry gas first',
                           kind='port')),
             (DMT_OUT, dict(about='DMT242SC2 sampling cell outlet (Swagelok 1/4 in.): to a vent / the hood exhaust or on down the line',
                            kind='port')))
    JOINS = ((DMT_IN, DMT_OUT, 'vaisala_dmt152:cell'),)
    VOLUMES = ((DMT_IN, DMT_CELL_V_M3),)

    LOOK = ('take the yellow transport cap off before the probe goes into its sampling cell (installation.set; user guide 4)',
            'power-up: self-diagnostics and sensor purge freeze the output for about 10 min (user guide 3.1.2)',
            'response at +20 C, 1 bar: wet -> dry 63 % in 0.5 min but 90 % in 7.5 min; dry -> wet 5 s (data sheet)',
            'the dew point follows the cell pressure; ppm needs PRES = the pressure at the sensor (settings.configure)')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.pushed = None
        self._configure_plant()

    def _configure_plant(self):
        rt = self.rt()
        w = self.world
        seed = getattr(rt, 'seed', 1) if getattr(rt, 'plant', None) is not None else 1
        args = dict(ambient_k=min(323.15, max(263.15, w.ambient_K)), ambient_rh=min(1.0, max(0.0, float(getattr(w, 'ambient_rh', 0.4) or 0.0))),
                    pressure_pa=P_ATM, calibration_age_s=0.0, noise_seed=int(seed))
        r = self.ev_invoke('plant.configure', args)
        self.note(plant=args, status=r.get('status'), error=(r.get('error') or {}).get('code'))

    def _gas_ids(self):
        try:
            from ..hosts import import_runtime
            return set(import_runtime('asset_runtime.vaisala_dmt152').gases())
        except Exception:                                                   # noqa: BLE001
            return {'nitrogen', 'air', 'argon', 'helium', 'oxygen'}

    def carrier(self, y):
        """The runtime's gas id for a dry composition: air for N2/O2 mixtures with >= 15 % O2, else the main species."""
        dry = {k: v for k, v in y.items() if k != 'water'}
        if not dry:
            return 'nitrogen'
        if dry.get('oxygen', 0.0) >= 0.15 and dry.get('nitrogen', 0.0) >= 0.5:
            return 'air'
        main = max(dry, key=dry.get)
        return main if main in self._gas_ids() else 'nitrogen'

    def active(self):
        """Fine clock steps while gas moves in the lab and the cell is on a line (the flow elements are other bridges')."""
        net = self.net()
        return bool(net is not None and (net.connected(DMT_IN) or net.connected(DMT_OUT)) and net.active())

    def post_step(self, dt):
        self.tick(dt)
        self.sync()

    def sync(self):
        s = self.stream(DMT_IN)
        if s is None or getattr(self.rt(), 'plant', None) is None:
            return
        net = self.net()
        try:
            srcs = sorted(pid for pid in net.nodes()[s['node']]['ports'] if pid in net.sources)
        except Exception:                                                   # noqa: BLE001
            srcs = []
        if srcs != getattr(self, '_srcs', None):                          # which gas sources feed the cell (evaluator record)
            self._srcs = srcs
            self.note(cell_sources=srcs, node=s['node'])
        y = s['y']
        yw = max(0.0, min(0.5, y.get('water', 0.0)))
        w_umol = yw / (1.0 - yw) * 1e6                    # the runtime's water_umol_mol is mol water per mol of dry gas (x = w / (1 + w))
        p = min(6.0e6, max(1000.0, s['p_pa']))
        T = min(373.15, max(223.15, s['T_K']))
        gas = self.carrier(y)
        old = self.pushed
        if old is not None and gas == old[0] and abs(w_umol - old[1]) <= max(DMT_REL * old[1], DMT_ABS_UMOL) \
                and abs(p - old[2]) <= DMT_P_REL * old[2] and abs(T - old[3]) < 0.2:
            return
        args = {'gas': gas, 'water_umol_mol': min(50000.0, w_umol), 'pressure_pa': p, 'temperature_k': T}
        r = self.ev_invoke('process.set', args)
        if (r.get('error') or {}).get('code') == 'CONDENSING':     # liquid water in the cell: the gas holds at most saturation
            try:
                from ..hosts import import_runtime
                m = import_runtime('asset_runtime.vaisala_dmt152')
                x = m.mole_fraction(T - 0.05, p)
                args['water_umol_mol'] = min(50000.0, x / (1.0 - x) * 1e6)
                r = self.ev_invoke('process.set', args)
            except Exception:                                               # noqa: BLE001
                pass
        self.pushed = (gas, w_umol, p, T)
        self.note(pushed=args, node=s['node'], sources=self._srcs, y_water=yw, status=r.get('status'), error=(r.get('error') or {}).get('code'))

    def cell_truth(self, t=None):
        """[(t, process args)] pushed to the transmitter (evaluator), oldest first."""
        return [(n['t'], n['pushed']) for n in self.notes if 'pushed' in n and (t is None or n['t'] <= t)]


# ======================================================================== INFICON UL1000 Fab: sniffer mode and vacuum mode on the gas lines
UL = 'inficon_ul1000fab'
UL_PART = 'world_gas_line'
UL_PORT = 'inficon_ul1000fab:inlet'
UL_REL = 0.02                        # declare the sniffed fitting again when its helium leak rate moves by 2 %
UL_P_REF = 1e5                       # helium standard leak rate: helium at 1 bar into vacuum (the runtime's definition)
UL_GROSS_PA_M3_S = 50.0              # a line still fed by an open regulator: about its choked flow (Cv 0.06 at 2 bar, ~0.02 mol/s) as a leak


class UL1000Bridge(GasLineBridge):
    """UL1000 Fab on the gas lines.  Sniffer mode: helium leaking at the fitting the sniffer tip is at (a gas port id) is what it
    sniffs.  Vacuum mode: a line tubed to its inlet flange is the part under test (volume, wetted surface and the leaking fittings
    of that node, each as a helium standard leak rate); the runtime evacuates it (the line's pressure follows the runtime's inlet
    pressure) and the helium spray gun on a fitting (spray.set --target PORT) also puts helium around that fitting in the world."""
    PORTS = ((UL_PORT, dict(about='UL1000 Fab DN25 KF inlet flange with a KF25 - 1/8 in. tube adapter: the line under test in vacuum mode '
                                  '(vent the inlet before you change what is on it); blank flange when no tubing is on it',
                            kind='port', open_end=False)),)
    LOOK = ('sniffer method (operating manual: sniff mode): the part is filled with helium above atmospheric pressure and its joints are '
            'sniffed; the SL200 sniffer line goes on the vented inlet (part.disconnect, sniffer.connect), settings mode sniff, START',
            'tip position: sniffer.position --target <gas port id of the fitting> --distance_m <tip distance>; the reading includes the '
            'helium of the room air drawn in by the sniffer',
            'vacuum method: the line tubed to the inlet flange is the part (it must not be fed by an open cylinder); START evacuates and '
            'measures; spray.set --target <gas port id of a fitting> --on true sprays helium on it')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.target, self.distance = None, None
        self.declared = None             # (target, helium leak rate Pa m3/s) declared to the runtime (sniffer)
        self.vac_sig = None              # signature of the world line declared as the vacuum-mode part
        self.sprayed = {}                # fitting -> connection id with the world spray set

    def _rt_sniff(self):
        rt = self.rt()
        return bool(getattr(rt, 'sniffer', False)), getattr(rt, 'sniff_part', None)

    def helium_at(self, pid):
        """Helium leaking OUT at gas fitting pid now: (mol/s, Pa m3/s at the lab temperature) from the leaking connections ending there."""
        net = self.net()
        if net is None or pid not in net.ports:
            return 0.0, 0.0
        mol = 0.0
        for lk in net.leaks():
            if lk.get('at') == pid:
                mol += max(0.0, float((lk.get('rate_mol_s') or {}).get('helium', 0.0)))
        return mol, mol * R * self.world.ambient_K

    def after_invoke(self, cap, args, response):
        ok = (response or {}).get('status') in ('succeeded', 'accepted')
        if cap == 'sniffer.position' and ok:
            self.target, self.distance = (args or {}).get('target'), _num((args or {}).get('distance_m'), 1.0)
            mol, q = self.helium_at(self.target)
            net = self.net()
            port = net is not None and self.target in net.ports
            # 2026-11-24 (end-state class): the line's pressure and helium fraction at the sniffed fitting at this moment - the state of
            # the manifold the leak test saw (a checker reads it there, not the line at the end of the day, vented or closed by then)
            self.note(sniffed=self.target, distance_m=self.distance, helium_mol_s=mol, helium_pa_m3_s=q,
                      world_port=bool(port), mode=self.rt().settings.get('mode'), state=getattr(self.rt(), 'state', None),
                      p_pa=net.pressure(self.target) if port else None,
                      y_helium=net.composition(self.target).get('helium', 0.0) if port else None)
            self.sync(force=True)
        elif cap == 'sniffer.connect' and ok and not (args or {}).get('connected'):
            self.target, self.declared = None, None
        elif cap in ('part.connect', 'part.disconnect') and ok:
            self.note(agent_part=cap, args={k: v for k, v in (args or {}).items() if k != 'leaks'})
            if cap == 'part.connect':
                self.vac_sig = None
        elif cap == 'spray.set' and ok:
            self._world_spray((args or {}).get('target'), bool((args or {}).get('on')))

    def post_step(self, dt):
        self.tick(dt)
        self.sync()
        self.vacuum_sync()

    def active(self):
        if bool(self.target) and self._rt_sniff()[0]:
            return True
        rt = self.rt()
        return self.vac_sig is not None and getattr(rt, 'state', None) in ('evacuation', 'measure', 'calibration', 'vent')

    # ---------------------------------------------------------------- sniffer mode
    def sync(self, force=False):
        sniffer, part = self._rt_sniff()
        if not sniffer or not self.target:
            return
        if part is not None and part.get('part_id') != UL_PART:
            return                                                           # the agent declared its own sniffed object: leave it
        mol, q = self.helium_at(self.target)
        old = self.declared
        if not force and old is not None and old[0] == self.target and abs(q - old[1]) <= UL_REL * max(old[1], 1e-30) and \
                (q > 0) == (old[1] > 0):
            return
        if part is not None:
            self.ev_invoke('part.disconnect', {})
        leaks = [{'leak_id': self.target, 'helium_leak_rate_pa_m3_s': min(100.0, q), 'kind': 'channel'}] if q > 0 else []
        net = self.net()
        V = 1e-3
        try:
            V = max(1e-6, net.stream(self.target)['V_m3']) if net is not None and self.target in net.ports else 1e-3
        except Exception:                                                   # noqa: BLE001
            pass
        r = self.ev_invoke('part.connect', {'part_id': UL_PART, 'volume_m3': min(10.0, V), 'surface_area_m2': 0.01,
                                            'material': 'stainless_unbaked', 'leaks': leaks, 'helium_fill_pa': 1e5})
        # releasing the sniffed object clears the runtime's tip position: put the tip back where the agent holds it
        self.ev_invoke('sniffer.position', {'target': self.target, 'distance_m': float(self.distance if self.distance is not None else 0.0)})
        self.declared = (self.target, q)
        self.note(declared=self.target, helium_pa_m3_s=q, status=r.get('status'), error=(r.get('error') or {}).get('code'))

    # ---------------------------------------------------------------- vacuum mode
    def world_part(self):
        """The line on the inlet flange as the runtime's part: (signature, part arguments) or (None, None) when nothing is tubed on."""
        net = self.net()
        if net is None or not net.connected(UL_PORT):
            return None, None
        st = net.stream(UL_PORT)
        node = net.nodes()[st['node']]
        G = _G()
        area = 0.0
        for cid in node['conns']:
            area += math.pi * G.TUBE_ID_M * net.connections[cid].length_m
        leaks = []
        for cid in node['conns']:
            c = net.connections[cid]
            if c.leak > 0 and len(leaks) < 12 and len(c.leak_at) <= 40:
                leaks.append({'leak_id': c.leak_at, 'helium_leak_rate_pa_m3_s': min(100.0, c.leak * UL_P_REF * R * self.world.ambient_K),
                              'kind': 'channel'})
        if st['pinned'] == 'source':                                       # an open regulator feeds the line: it cannot be evacuated
            src = next((p for p in node['ports'] if p in net.sources), 'source')
            leaks.append({'leak_id': src[:40], 'helium_leak_rate_pa_m3_s': UL_GROSS_PA_M3_S, 'kind': 'channel'})
        args = {'part_id': UL_PART, 'volume_m3': min(10.0, max(1e-7, st['V_m3'])), 'surface_area_m2': min(200.0, max(1e-4, area)),
                'material': 'stainless_unbaked', 'leaks': leaks}
        sig = (st['node'], tuple(sorted(node['conns'])), tuple((l['leak_id'], round(l['helium_leak_rate_pa_m3_s'], 18)) for l in leaks))
        return sig, args

    def vacuum_sync(self):
        rt = self.rt()
        if getattr(rt, 'plant', None) is None or getattr(rt, 'sniffer', False):
            return
        sig, args = self.world_part()
        part = getattr(rt, 'part', None)
        if sig is None:
            if self.vac_sig is not None and part is not None and part.get('part_id') == UL_PART and rt._vented_inlet():
                r = self.ev_invoke('part.disconnect', {})
                self.note(vacuum_part=None, status=r.get('status'))
                self.vac_sig = None
            return
        if sig != self.vac_sig:
            if not rt._vented_inlet():
                if not getattr(self, '_unvented_noted', False):
                    self._unvented_noted = True
                    self.note(vacuum_part_waiting='the inlet is not vented: the line is declared when it is')
                return
            if part is not None:                                            # the previous part (the default lab's test chamber, an old line)
                self.ev_invoke('part.disconnect', {})
            r = self.ev_invoke('part.connect', args)
            self._unvented_noted = False
            self.vac_sig = sig if r.get('status') == 'succeeded' else None
            self.note(vacuum_part=args, status=r.get('status'), error=(r.get('error') or {}).get('code'))
            return
        # the line's gas follows the runtime's inlet pressure (the runtime pumps it; venting lets room air back in)
        p1 = getattr(rt, 'p1', None)
        net = self.net()
        if p1 is None or net is None:
            return
        st = net.stream(UL_PORT)
        n_have = sum(st['n_mol'].values())
        n_want = max(0.0, p1) * st['V_m3'] / (R * st['T_K'])
        if n_have > n_want * 1.001 + 1e-12:
            got = net.take(UL_PORT, n_have - n_want)
            for k, v in got.items():
                self._pumped[k] = self._pumped.get(k, 0.0) + v
        elif n_have < n_want * 0.999 - 1e-12 and st['pinned'] is None:
            air = _G().humid_air(self.world.ambient_K, getattr(self.world, 'ambient_rh', 0.4))
            net.put(UL_PORT, {k: v * (n_want - n_have) for k, v in air.items()})

    @property
    def _pumped(self):
        if not hasattr(self, '_pumped_mol'):
            self._pumped_mol = {}
        return self._pumped_mol

    def _world_spray(self, target, on):
        net = self.net()
        if net is None or not target or target not in net.ports or net.connection_at(target) is None:
            return
        frac = 0.5
        try:
            from ..hosts import import_runtime
            frac = float(import_runtime('asset_runtime.inficon_ul1000fab').ENG['spray_he_fraction'])
        except Exception:                                                   # noqa: BLE001
            pass
        air = _G().humid_air(self.world.ambient_K, getattr(self.world, 'ambient_rh', 0.4))
        comp = {k: v * (1.0 - frac) for k, v in air.items()}
        comp['helium'] = comp.get('helium', 0.0) + frac
        net.set_spray(target, comp if on else None)
        self.note(sprayed=target, on=on, state=getattr(self.rt(), 'state', None), range=getattr(self.rt(), 'range', None))


# ======================================================================== SRS RGA100 on the SRS two-stage pressure-reducing inlet
RGA = 'stanford_rga100'
RGA_PORT = 'stanford_rga100:inlet'
TORR = 101325.0 / 760.0
RGA_P_PER_ATM = 5e-6 * TORR          # RGA chamber pressure per atmosphere at the inlet: the UGA inlet's operating pressure 5e-6 Torr at
                                     # atmospheric sampling (SRS UGA catalog spec page); linear in the inlet pressure and without mass
                                     # discrimination (assumption: capillary in viscous flow, aperture and pumping both molecular so the
                                     # 1/sqrt(M) factors cancel)
RGA_FLOW_M3_S = 5e-6 / 60.0          # inlet (capillary + bypass) flow 5 ml/min at 1 atm: middle of the catalog's 1-10 ml/min (assumption),
                                     # scaled with the inlet pressure
RGA_PURE = 0.9999                    # a gas of at least 99.99 % one species is booked as a calibration standard of it


class RGA100Bridge(GasLineBridge):
    """RGA100 on its pressure-reducing inlet: at scan.start the chamber is loaded with the inlet gas (sample.load)."""
    PORTS = ((RGA_PORT, dict(about='RGA100 pressure-reducing sample inlet (1/8 in. fitting; capillary + bypass pump + aperture, SRS RGA '
                                   'manual Appendix B Fig. 4; SRS UGA: 1e-4 mbar to several bar): it draws a few ml/min; the RGA sees about '
                                   '5e-6 Torr per atmosphere at the inlet; a pure gas is recorded as a calibration standard, a mixture '
                                   'as a sample; with no tubing the inlet valve stays shut (a blank)',
                             kind='port', open_end=False)),)

    LOOK = ('two-stage pressure-reducing inlet (RGA manual Appendix B Fig. 4; SRS UGA inlet): about 5e-6 Torr at the RGA per atmosphere '
            'at the inlet; above about 2 bar abs. the Faraday cup leaves its linear range',
            'the inlet gas is admitted at every scan.start: a pure gas is recorded as a calibration standard of it, a mixture as a sample, '
            'a capped inlet (no tubing) as a blank',
            'a calibration curve needs a blank and at least three standard scans of the species at different pressures (calibration.fit)')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.loaded = None
        self.drawing = False
        self._library_ids = None

    def _lib(self):
        if self._library_ids is None:
            rt = self.rt()
            self._library_ids = {k for k, v in (getattr(rt, 'templates', None) or {}).items()
                                 if v.get('ei') and v.get('physical_input_eligible') is not False}
        return self._library_ids

    def _rate(self, net, dt):
        if not getattr(self.rt(), 'powered', False):
            return 0.0
        p = net.pressure(RGA_PORT)
        return RGA_FLOW_M3_S * p / (R * self.world.ambient_K)

    def _draw(self, on):
        net = self.net()
        if net is None or on == self.drawing:
            return
        if on:
            net.add_draw(RGA_PORT, self._rate, exhaust=None, key='stanford_rga100:bypass')
        else:
            net.remove_draw('stanford_rga100:bypass')
        self.drawing = on

    def active(self):
        if not getattr(self.rt(), 'powered', False):
            return False
        net = self.net()
        return self.drawing or bool(net is not None and net.connected(RGA_PORT))

    def post_step(self, dt):
        self.tick(dt)
        s = self.stream(RGA_PORT)
        self._draw(bool(s and s['connected']))

    def chamber_charge(self):
        """(kind, components [{'species_id', 'amount_mol'}], standard species, detail) the inlet puts in the chamber now."""
        s = self.stream(RGA_PORT)
        plant = getattr(self.rt(), 'plant', None) or {}
        V, T = plant.get('chamber_volume_m3', 1e-3), plant.get('temperature_k', 298.15)
        if s is None or not s['connected']:
            return 'blank', [], None, {'inlet': 'capped'}
        p_ch = RGA_P_PER_ATM * s['p_pa'] / P_ATM
        lib = self._lib()
        comps, left = [], []
        for sid, y in sorted(s['y'].items(), key=lambda kv: -kv[1]):
            if y <= 1e-9:
                continue
            if sid not in lib:
                left.append(sid)
                continue
            comps.append({'species_id': sid, 'amount_mol': p_ch * y * V / (R * T)})
        net = self.net()
        try:
            srcs = sorted(pid for pid in net.nodes()[s['node']]['ports'] if pid in net.sources)
        except Exception:                                                   # noqa: BLE001
            srcs = []
        detail = {'inlet_p_pa': s['p_pa'], 'chamber_p_pa': p_ch, 'y': dict(s['y']), 'node': s['node'], 'sources': srcs, 'left_out': left}
        if not comps:
            return 'blank', [], None, dict(detail, why='nothing the RGA library knows')
        main = max(s['y'], key=s['y'].get)
        if s['y'][main] >= RGA_PURE and main in lib:
            n = sum(c['amount_mol'] for c in comps)
            return 'standard', [{'species_id': main, 'amount_mol': n}], main, detail
        return 'sample', comps, None, detail

    def before_invoke(self, cap, args):
        if cap != 'scan.start':
            return
        rt = self.rt()
        if getattr(rt, 'plant', None) is None or getattr(rt, 'phase', None) == 'running':
            return
        kind, comps, std, detail = self.chamber_charge()
        key = (kind, std, tuple((c['species_id'], round(c['amount_mol'], 22)) for c in comps))
        if key == self.loaded:
            return
        fil = bool(getattr(rt, 'filament', False))
        if fil:
            self.ev_invoke('filament.set', {'enabled': False})
        r = self.ev_invoke('sample.load', {'label': 'world inlet', 'kind': kind, 'components': comps, 'standard_species_id': std,
                                           'accept_unknown_ei_conditions': True})
        if fil:
            self.ev_invoke('filament.set', {'enabled': True})
        if r.get('status') == 'succeeded':
            self.loaded = key
        self.note(loaded=kind, standard=std, components=comps, detail=detail, status=r.get('status'),
                  error=(r.get('error') or {}).get('code'))

    def after_invoke(self, cap, args, response):
        if cap == 'scan.start' and (response or {}).get('status') in ('succeeded', 'accepted'):
            self.note(scan=(response.get('result') or {}).get('operation_id'), charge=self.loaded[0] if self.loaded else None)


BRIDGES.update({NCLD: NCLD822Bridge, DMT: DMT152Bridge, UL: UL1000Bridge, RGA: RGA100Bridge})


# ======================================================================== Markes UNITY-xr thermal desorber + pumped tube sampling
UNITY = 'markes_unityxr'
GC = 'agilent_gc8890b'
TUBE_FAMILY = 'sorbent_tube'
TD_RACK, TD_SAMPLING = 'td_tube_rack', 'td_sampling'
TD_IN, TD_OUT = 'td_sampling:inlet', 'td_sampling:outlet'
TD_BED_KG = 2e-4                      # 200 mg Tenax TA (TDTS20 table basis, the runtime library's conditions)
TD_HADS_J_MOL = 60000.0               # assumption: adsorption enthalpy handed to the runtime for every analyte (its contract example uses
                                      # 55-65 kJ/mol; it only sets how fast the hot tube / trap releases - complete at 250-300 C for any value
                                      # above ~40 kJ/mol); the 20 C sampling uses the TDTS20 retention volumes alone
TD_T_REF, TD_P_REF = 293.15, 101325.0 # TDTS20 retention volumes are litres of gas at 20 C (sampled volume taken at 1 atm, assumption)
# Kozeny-Carman permeability of the 60 mm Tenax TA bed (5 mm bore): particle 0.36 mm (35/60 mesh, assumption), porosity 0.4
# (assumption, random packing of spheres), nitrogen viscosity 1.76e-5 Pa s (NIST WebBook at 293 K) -> about 0.8 kPa at 100 ml/min
TD_BED_L, TD_BED_R, TD_DP, TD_EPS, TD_MU = 0.060, 0.0025, 0.36e-3, 0.4, 1.76e-5
TD_K_M3_S_PA = math.pi * TD_BED_R ** 2 * TD_EPS ** 3 * TD_DP ** 2 / (150.0 * TD_MU * TD_BED_L * (1 - TD_EPS) ** 2)
TD_ALIASES = {'butyl_acetate': 'tenax_n_butyl_acetate'}

try:                                                                         # the tube tray and the sampling unions (round 5 self-service places)
    from . import layout as _L
    _L.register_place(TD_RACK, 'analysis', ['R%d' % k for k in range(1, 13)],
                      'thermal-desorption tube tray at the UNITY-xr: capped Markes Tenax TA tubes (C1-CAXX-5003) stand here')
    _L.register_place(TD_SAMPLING, 'fume_hood', ['S1'],
                      'pumped-sampling position: an uncapped sorbent tube held in the line by two Swagelok SS-400-6-2 reducing unions '
                      '(1/4 in. tube to 1/8 in.); gas ports td_sampling:inlet (to the grooved end) and td_sampling:outlet')
except Exception:                                                            # noqa: BLE001 - places are a convenience; the module must import
    pass


def tenax_id(sid, lib):
    """The runtime's Tenax TA library id of a world substance (None if it has no enabled TDTS20 record)."""
    k = TD_ALIASES.get(sid, 'tenax_' + sid)
    r = lib.get(k)
    return k if r and r.get('kinetics_enabled') else None


def sorbed(c):
    """{world sid: mol} adsorbed on a sorbent tube's bed (kept out of the ledger: adsorbed analytes are not a free liquid that
    the world would evaporate from an open tube)."""
    return c.info.setdefault('sorbed_mol', {})


class UnityXRBridge(Bridge):
    """UNITY-xr: an uncapped sorbent tube in its tube position is the runtime's sample (sample.load / unload); what the trap sends
    to the GC is registered with the Agilent 8890B as a template sample (sample id td-<tube>[-n]); the GC-ready handshake follows
    the 8890B's state.  Also owns the pumped-sampling position td_sampling:S1 (gas ports td_sampling:inlet / outlet)."""
    PASSIVE_SLOTS = ('tube',)            # a tube waiting in the position needs no fine clock (active() covers a running desorption)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.loaded = None               # tube id whose analytes the runtime holds
        self.phantom_retired = False
        self.handoffs = 0
        self.gc_samples = []             # (t, sample id, tube, composition kg)
        self._seen_stage = None
        self._gc_absent_noted = False
        self._net = None
        self._lib = None
        r = self.ev_invoke('gc.ready', {'ready': False})          # the default set-up says ready; in a world lab the 8890B decides
        self.note(gc_ready_reset=r.get('status'))
        self._sampler()

    @property
    def slots(self):
        last = ('; the last desorption reached the GC as sample %s' % self.gc_samples[-1][1]) if self.gc_samples else ''
        return {'tube': {'fits': (TUBE_FAMILY, 'td_tube_3_5in'),
                         'about': 'sample tube position (top lid up, sample lever open; uncapped tube, grooved end to the rear; '
                                  'manual 3.1.3-3.1.4); what the trap desorbs goes to the 8890B as sample td-<tube id>%s' % last}}

    def rt(self):
        self.inst.host.flush()
        return self.inst.host.host

    def encloses(self, c, slot):
        return True                      # the tube is sealed into the flow path by the O-rings (manual 3.1.3)

    def look_extra(self):
        out = ['  pumped sampling: an uncapped tube at td_sampling:S1 (fume hood) sits between the gas ports td_sampling:inlet (grooved '
               'end) and td_sampling:outlet; the flow through it is what the flow controller or pump after it takes',
               '  the GC-ready signal comes from the Agilent 8890B (power on, oven at its set point, no run): the trap fires into the GC '
               'only then; the desorbed packet is the 8890B sample td-<tube id> (td-<tube id>-2 for a second desorption)']
        if self._net is not None:
            for pid in (TD_IN, TD_OUT):
                c = self._net.connection_at(pid)
                to = (c.b if c.a == pid else c.a) if c else None
                out.append('  %-30s %s' % (pid, ('-> ' + to) if to else '(free)'))
        return out

    def library(self):
        if self._lib is None:
            self._lib = (self.rt().library or {}).get('substances') or {}
        return self._lib

    # ---------------------------------------------------------------- pumped sampling at td_sampling:S1
    def _sampler(self):
        try:
            net = _G().network(self.world)
        except Exception as exc:                                            # noqa: BLE001
            self.note(gas_unavailable='%s: %s' % (type(exc).__name__, exc))
            return
        net.add_port(TD_IN, about='sampling union, grooved (inlet) end of the tube at td_sampling:S1 (1/8 in.; plugged without a tube)',
                     kind='port', station='fume_hood', open_end=False)
        net.add_port(TD_OUT, about='sampling union, outlet end of the tube at td_sampling:S1 (1/8 in.): to the flow controller / pump',
                     kind='port', station='fume_hood', open_end=False)
        net.add_flow('td_sampling', self._sample_flow)
        self._net = net

    def sampling_tube(self):
        c = self.world.occupant({'place': TD_SAMPLING, 'position': 'S1'})
        if c is None or c.family != TUBE_FAMILY or (c.closure and c.cap == 'on'):
            return None
        return c

    def _sample_flow(self, net, dt):
        """Gas through the tube's bed: Darcy flow (Kozeny-Carman bed permeability) from the inlet node to the outlet node; the bed
        takes up what the TDTS20 table retains and lets the rest elute (n_bed x (1 - exp(-V / Vr)) per step, V = gas volume at
        20 C)."""
        c = self.sampling_tube()
        if c is None:
            return []
        si, so = net.stream(TD_IN), net.stream(TD_OUT)
        dp = si['p_pa'] - so['p_pa']
        if dp <= 0:
            return []
        p_mean = 0.5 * (si['p_pa'] + so['p_pa'])
        n = TD_K_M3_S_PA * dp * dt * p_mean / (R * si['T_K'])
        if so['pinned'] != 'vent':
            # a closed or controlled outlet node (a flow controller / pump draws from it): refill it at most to the inlet pressure; the
            # downstream element then takes its flow out of it (explicit steps: a downstream flow above the node's content per step is
            # capped by it - ~0.3 l/min with the tube bore + 1 m of 1/8 in. tubing at 2 bar; sampling flows are 10-200 ml/min)
            n = min(n, dp * so['V_m3'] / (R * so['T_K']))
        if n <= 0:
            return []
        parcel = net.take(TD_IN, n)
        if not parcel:
            return []
        try:                                                                # evaluator record: which line fed the tube, how much
            srcs = [pid for pid in net.nodes()[si['node']]['ports'] if pid in net.sources]
        except Exception:                                                   # noqa: BLE001
            srcs = []
        rec = c.info.setdefault('sampled_from', {})
        key = ','.join(sorted(srcs)) or 'no source'
        rec[key] = rec.get(key, 0.0) + sum(parcel.values())
        got = c.info.setdefault('sampled_mol', {})
        for sid, m in parcel.items():
            got[sid] = got.get(sid, 0.0) + m
        lib = self.library()
        bed = sorbed(c)
        v = sum(parcel.values()) * R * TD_T_REF / TD_P_REF
        for sid in list(parcel):
            if tenax_id(sid, lib):
                bed[sid] = bed.get(sid, 0.0) + parcel.pop(sid)
        for sid in list(bed):
            k = tenax_id(sid, lib)
            vr = float(lib[k]['retention_volume_m3']) if k else 0.0
            out = bed[sid] * (1.0 - math.exp(-v / vr)) if vr > 0 else bed[sid]
            if out > 0:
                bed[sid] -= out
                parcel[sid] = parcel.get(sid, 0.0) + out
            if bed[sid] <= 1e-30:
                bed.pop(sid)
        net.put(TD_OUT, parcel)
        c.info['sampled_m3_20c'] = c.info.get('sampled_m3_20c', 0.0) + v
        return []

    # ---------------------------------------------------------------- the tube position
    def _state(self):
        rt = self.rt()
        return dict(lid=rt.lid, lever=rt.sample_lever, T=rt.T[0], phase=rt.phase, sample=rt.sample, amb=(rt.plant or {}).get('ambient_k', 293.15))

    def check_place(self, c, slot):
        if c.family != TUBE_FAMILY:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 3.5 in. x 1/4 in. sorbent tube, not %s.' % (self.iid, slot, c.info.get('name')))
        s = self._state()
        if s['lid'] < 0.12 or s['lever'] < 0.8:
            raise WorldError('LID_CLOSED', 'open the top lid and the sample lever of %s first (manual 3.1.3).' % self.iid,
                             '`chemlab call %s lid.set --lift_m 0.18` then `chemlab call %s sample_lever.set --angle_rad 1.0`.' % (self.iid, self.iid))
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s still has its brass storage caps on.' % c.id, '`chemlab robot uncap %s` (both caps come off).' % c.id)
        if s['phase'] == 'running':
            raise WorldError('BUSY', '%s is running.' % self.iid)
        if s['T'] > s['amb'] + 5.0:
            raise WorldError('HOT', 'the tube oven of %s is still hot (%.0f C).' % (self.iid, s['T'] - 273.15), 'wait for it to cool.')
        if s['sample'] is not None and self.loaded is None:                 # the previous user's tube (default set-up): the operator takes it out
            r = self.ev_invoke('sample.unload', {})
            self.phantom_retired = True
            self.note(retired_default_sample=(s['sample'] or {}).get('sample_id'), status=r.get('status'))

    def on_place(self, c, slot):
        lib = self.library()
        bed = sorbed(c)
        liquid, solid, _ = c.phases()
        species, left = [], []
        for sid, mol in sorted(bed.items(), key=lambda kv: -kv[1]):
            k = tenax_id(sid, lib)
            kg = mol * S.molar_mass(sid)
            if k is None or kg < 1e-15:
                left.append(sid)
                continue
            species.append({'substance_id': k, 'mass_kg': min(kg, 1e-3), 'adsorption_enthalpy_j_mol': TD_HADS_J_MOL})
        for sid, kg in sorted(c.masses.items()):                            # liquid spiked onto the tube (e.g. a standard): desorbs too
            k = tenax_id(sid, lib)
            if k is None or kg < 1e-15 or any(x['substance_id'] == k for x in species):
                continue
            species.append({'substance_id': k, 'mass_kg': min(kg, 1e-3), 'adsorption_enthalpy_j_mol': TD_HADS_J_MOL})
        blank = not species                  # runtime 1.0.1: an empty tube loads - a tube blank or a new tube to condition
        n = self.versions.get(c.id, 0) + 1
        self.versions[c.id] = n
        r = self.ev_invoke('sample.load', {'sample_id': 'world:%s-%d' % (c.id, n), 'sorbent_mass_kg': TD_BED_KG, 'species': species,
                                           'accept_temperature_extrapolation': True})
        if r.get('status') != 'succeeded':
            self.note(container=c.id, load_refused=(r.get('error') or {}).get('code'), species=species)
            return 'the UNITY-xr did not take the tube (%s)' % ((r.get('error') or {}).get('code'))
        for x in species:                                                   # the analytes are now in the runtime's tube pool
            sid = next((s for s in list(bed) + list(c.masses) if tenax_id(s, lib) == x['substance_id']), None)
            if sid in bed:
                bed.pop(sid)
            elif sid in c.masses:
                c.add(sid, -c.mass(sid))
        self.loaded = c.id
        self.note(container=c.id, loaded=species, left_out=left, blank=blank)
        return 'tube %s sealed in the flow path of %s (lower the lid and close the lever before you start)' % (c.id, self.iid)

    def check_remove(self, c, slot):
        s = self._state()
        if s['lid'] < 0.12 or s['lever'] < 0.8:
            raise WorldError('LID_CLOSED', 'open the top lid and the sample lever of %s to take the tube out.' % self.iid)
        if s['phase'] == 'running':
            raise WorldError('BUSY', '%s is running.' % self.iid)
        if s['T'] > 323.15:
            raise WorldError('HOT', 'the tube is still hot (%.0f C): wait until the tube oven is below 50 C.' % (s['T'] - 273.15))

    def on_remove(self, c, slot):
        if self.loaded != c.id:
            return
        r = self.ev_invoke('sample.unload', {})
        back = {}
        lib = self.library()
        rev = {}
        for sid in list(sorbed(c)) + [s[len('tenax_'):] for s in lib]:
            k = tenax_id(sid, lib)
            if k:
                rev.setdefault(k, sid)
        for p in ((r.get('result') or {}).get('species') or []):
            sid = rev.get(p['substance_id'])
            if sid and S.known(sid) and p['mass_kg'] > 0:
                mol = p['mass_kg'] / S.molar_mass(sid)
                sorbed(c)[sid] = sorbed(c).get(sid, 0.0) + mol
                back[sid] = mol
        self.loaded = None
        self.note(container=c.id, unloaded=back, status=r.get('status'))

    # ---------------------------------------------------------------- GC handshake and hand-off
    def _gc_ready(self):
        b = self.world.backend
        if GC not in getattr(b, 'instruments', {}):
            if not self._gc_absent_noted:
                self._gc_absent_noted = True
                self.note(gc_absent='no Agilent 8890B in this lab: the UNITY-xr waits for its GC-ready signal')
            return False
        ev = b.evaluator_read(GC, ['power.enabled', 'thermal.oven.indicated_k', 'thermal.oven.setpoint_k', 'gc.run'])
        o = {k: (v.get('value') if isinstance(v, dict) else v) for k, v in (ev.get('observations') or {}).items()}
        run = o.get('gc.run')
        running = isinstance(run, dict) and run.get('state') in ('running', 'run', 'pre_run')
        ind, sp = _num(o.get('thermal.oven.indicated_k')), _num(o.get('thermal.oven.setpoint_k'))
        return bool(o.get('power.enabled')) and ind is not None and sp is not None and abs(ind - sp) <= 1.0 and not running

    def _handoff(self):
        r = self.ev_invoke('products.collect', {})
        packet = (r.get('result') or {}).get('species') or []
        comp, left = {}, []
        from ..hosts import import_runtime
        T = import_runtime('basic40_templates.agilent_gc8890b')
        for p in packet:
            sid = p['substance_id'][len('tenax_'):] if p['substance_id'].startswith('tenax_') else p['substance_id']
            sid = next((s for s, k in TD_ALIASES.items() if k == p['substance_id']), sid)
            cid = T.common.resolve_compound_id(sid)
            if cid is None or T.fingerprint(cid, 'nonpolar') is None or p['mass_kg'] <= 0:
                left.append(sid)
                continue
            comp[cid] = comp.get(cid, 0.0) + min(p['mass_kg'], T.MAX_VIAL_MASS_KG)
        tube = self.loaded or 'tube'
        if not comp or GC not in self.world.backend.instruments:
            self.note(handoff=None, packet=packet, left_out=left)
            return
        n = sum(1 for g in self.gc_samples if g[2] == tube) + 1
        sid = 'td-%s' % tube if n == 1 else 'td-%s-%d' % (tube, n)
        try:
            self.world.backend.host_call(GC, 'register_template_sample', sample_id=sid, composition_kg=comp, injection_fraction=1.0,
                                         truth={'container': tube, 'from': self.iid})
        except Exception as exc:                                            # noqa: BLE001
            self.note(handoff_refused=str(exc), composition_kg=comp)
            return
        self.gc_samples.append((self.world.backend.now(), sid, tube, comp))
        self.note(handoff=sid, container=tube, composition_kg=comp, left_out=left)

    def active(self):
        rt = self.rt()
        return rt.phase == 'running' or self.sampling_tube() is not None

    def post_step(self, dt):
        if self._net is not None:
            self._net.tick(dt)
        rt = self.rt()
        stage = rt.stage if rt.phase == 'running' else rt.phase
        if rt.phase == 'running' and rt.stage == 'wait_gc' and not rt.gc_ready and self._gc_ready():
            r = self.ev_invoke('gc.ready', {'ready': True})
            self.note(gc_ready=True, status=r.get('status'))
        if self._seen_stage == 'secondary' and stage != 'secondary':        # the trap has fired into the GC
            self._handoff()
        self._seen_stage = stage


BRIDGES[UNITY] = UnityXRBridge
