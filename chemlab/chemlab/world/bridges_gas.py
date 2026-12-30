"""Gas supply and control on the lab's gas lines: the bridges of the PEAK Precision Hydrogen generator, the
Alicat MC mass-flow controller, the Bronkhorst CEM W-202A evaporator-mixer, the Bronkhorst EL-PRESS P-702CV back-pressure
controller and the VICI EUTA-2SD6MWE stream selector, on the network of world/gas.py (api: notes round5/api/gas.md).

Each instrument's gas ports join the network; every lab step the bridge reads what its runtime did over the step (the runtime is
the truth for its own flow / valve) and moves that gas between the nodes, then gives the runtime the line conditions for the next
step through its trusted-host entry points:

* Alicat MC (1 SLPM, Rev6): ``host_set_boundary`` (inlet / outlet node pressures, lab temperature; no_flow when the inlet is not
  above the outlet) and ``host_set_line_gas`` (the gas really in the inlet line: a wrong ``gas.select`` gives a wrong reading, the
  runtime's NIST-property k-factor, manual p.18 Gas Select); the true standard flow ``truth.standard_flow_m3_s`` at the device's
  reference conditions moves inlet -> outlet (never filling the outlet above the inlet pressure).
* PEAK Precision Hydrogen Trace 500: a pinned source at its line pressure while it is running (cycle.start opens the delivery
  valve); what the lines draw is declared to the runtime as its consumer demand (evaluator ``consumer.set``, sccm at the
  datasheet's 273.15 K / 1.01 bar), so its production, water use and pressure control follow the real draw.  Its gas carries the
  runtime's dryer dew point (water) and its oxygen.
* P-702CV: the runtime owns its upstream volume and valve; the bridge declares the inflow into its inlet node and the outlet
  node's pressure (``set_boundary``) and moves the runtime's integrated outflow inlet -> outlet.
* VICI EUTA-2SD6MWE (SD = dead-end stream selector, 6 positions, 1/16 in. ports): the selected inlet port k is joined to the
  common outlet while the valve is in position k; the other inlets are dead-ended (plugged ports; VICI SD dead-end selector:
  unselected streams are blocked, product page); while it moves, every stream is blocked.
* CEM W-202A: carrier gas from its gas_in node, liquid from the bottle in its liquid slot, vapour + carrier into its outlet node
  (see CEMWBridge).
"""
import math

from . import gas as G
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, _num
from .world import WorldError

R = S.R_J_MOL_K
P_ATM = S.P_ATM_PA
PEAK_LINE_V_M3 = 10.0 * G.TUBE_AREA_M2   # the generator's fixed line: 10 m of 1/8 in. tubing (assumption, as the cylinder lines)
PEAK_SCCM_MOL_S = 101000.0 / (R * 273.15) * 1e-6 / 60.0   # 1 sccm in mol/s at the datasheet reference (273.15 K, 1.01 bar),
                                                          # as the runtime (scripts/asset_runtime/peak_precisionhydrogen.SCCM)


def _iid(bridge):
    return bridge.inst.entry.get('instance_id') or getattr(bridge.inst.host, 'instance_id', None) or bridge.iid


class GasBridge(Bridge):
    """Base: the bridge joins the network on creation and steps it after every world step."""
    slots = {}
    PASSIVE_SLOTS = ()

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.net = G.network(world)
        self.setup_ports()

    def setup_ports(self):
        return None

    def station(self):
        from . import layout as L
        return L.station_of_instrument(self.iid)

    def port(self, name, about, **kw):
        kw.setdefault('station', self.station())
        return self.net.add_port('%s:%s' % (self.iid, name), about=about, **kw)

    LOOK = ()                           # manual-grounded hints for `chemlab robot look INST` (no answers)

    def post_step(self, dt):
        self.net.tick(dt)

    def look_extra(self):
        """Lines for `chemlab robot look INST`: its gas ports, what tubing is on each, and how the instrument is used on a line."""
        out = ['  gas ports (chemlab robot connect A B; chemlab robot lines):']
        for pid, p in sorted(self.net.ports.items()):
            if p.owner != self.iid:
                continue
            c = self.net.connection_at(pid)
            to = (c.b if c.a == pid else c.a) if c else None
            out.append('  %-34s %-30s %s' % (pid, ('-> ' + to) if to else '(free)', p.about))
        out += ['  ' + x for x in self.LOOK]
        return out

    def active(self):
        return self.net.active() or self.flowing()

    def flowing(self):
        return False


# ======================================================================== Alicat MC
class AlicatMCBridge(GasBridge):
    """Alicat MC-1SLPM: inlet -> outlet, the true standard flow of the runtime."""
    LOOK = ('flows are standard flows at the device\'s reference conditions (gas.reference_*; 25 C, 1 atm as delivered); select the gas '
            'in the line (Gas Select, manual p.18) and tare at no flow (flow.zero; manual \'How to Tare\', Using Autotare p.13) before a set point; inlet 11.5-160 psia.',)
    INLET, OUTLET = 'inlet', 'outlet'

    def setup_ports(self):
        self.port(self.INLET, 'Alicat MC inlet (1/8 in. compression fitting; upstream gas, 11.5-160 psia)')
        self.port(self.OUTLET, 'Alicat MC outlet (1/8 in. compression fitting; controlled flow out)')
        self._stock_press_tool()
        self.pin, self.pout = '%s:%s' % (self.iid, self.INLET), '%s:%s' % (self.iid, self.OUTLET)
        self._line_gas = 'unset'
        self._connected = False
        self.net.add_flow('mfc:%s' % self.iid, self._flow)

    def _stock_press_tool(self):
        """the nylon probe for the soft keys lies at its bench spot in labs with this panel (layout.PRESS_TOOL)."""
        from . import layout as L_
        w = self.world
        if not getattr(L_, 'PRESS_TOOL', False) or 'press_tool_tray' not in w.places or 'press_probe_1' in w.containers:
            return
        tid = 'labware.menda_35618_nylon_probe'
        w.catalog().setdefault(tid, {'name_en': 'Menda 35618 nylon probe, 178 mm, O 6.35 mm, pencil point / screwdriver end', 'family': 'press_tool', 'labware_class': 'press_tool', 'fits': ['press_tool'],
                                     'size_m': [0.00635, 0.00635, 0.178], 'empty_mass_kg': 0.0058, 'total_mass_kg': 0.0058, 'franka_grasp_ok': True, 'stands_upright': False, 'closure': None,
                                     'interior': {}, 'maker': 'Menda (Desco Industries)', 'catalogue_no': '35618'})
        w.new_container('press_probe_1', tid, {'place': 'press_tool_tray', 'position': 'T1'}, label='nylon press probe for small panel keys')

    def _values(self):
        rt = self.inst.host.host
        self.inst.host.flush()
        inst = rt._instances.get(_iid(self))
        return dict(inst['values']) if inst else {}

    def _connect_runtime(self):
        if self._connected:
            return
        try:
            self.host_call('host_connect_ports', instance_id=_iid(self), upstream_node_id=self.pin, downstream_node_id=self.pout)
            self._connected = True
        except ValueError as exc:                       # flow running: the runtime keeps its old node names until stopped
            self.note(connect_ports_refused=str(exc))

    def line_gas(self, y):
        """The library gas id the runtime should take as physically in the line: dry air -> mix_air; a gas of >= 95 % -> it;
        else the main component (a mixture outside the library: recorded)."""
        dry = {k: v for k, v in y.items() if k != 'water'}
        tot = sum(dry.values())
        if tot <= 0:
            return None
        dry = {k: v / tot for k, v in dry.items()}
        if abs(dry.get('oxygen', 0.0) - 0.2095) < 0.01 and abs(dry.get('nitrogen', 0.0) - 0.7809) < 0.02:
            return 'mix_air'
        main = max(dry, key=dry.get)
        return main

    def _flow(self, net, dt):
        self._connect_runtime()
        v = self._values()
        q = _num(v.get('truth.standard_flow_m3_s')) or 0.0
        moves = []
        p_in, p_out = net.pressure(self.pin), net.pressure(self.pout)
        if q > 0:
            t_ref = _num(v.get('gas.reference_temperature_k')) or 298.15
            p_ref = _num(v.get('gas.reference_pressure_pa')) or P_ATM
            n = q * p_ref / (R * t_ref)
            moves.append({'src': self.pin, 'dst': self.pout, 'mol': n * dt, 'p_max': p_in, 'kind': 'mfc:%s' % self.iid})
        # the conditions for the next step.  no_flow: the inlet is not above the outlet, or the controller holds its valve shut
        # (set point and active set point 0 - the MC closes its valve at a zero set point, manual p.16 '0 Setpt'; this is also
        # what lets the autotare and gas selection run with pressure on the line, as on the bench)
        shut = (_num(v.get('flow.setpoint_m3_s')) or 0.0) <= 0 and (_num(v.get('flow.active_setpoint_m3_s')) or 0.0) <= 0 \
            and v.get('device.settings', {}).get('control_variable') != 'valve_drive'
        try:
            self.host_call('host_set_boundary', instance_id=_iid(self), upstream_pressure_Pa=max(p_in, 1.0),
                           downstream_pressure_Pa=max(p_out, 1.0), temperature_K=self.world.ambient_K, equilibrium=True,
                           no_flow=bool(p_in <= p_out + 1.0 or shut))
        except ValueError as exc:
            self.note(boundary_refused=str(exc))
        gas = self.line_gas(net.composition(self.pin))
        if gas != self._line_gas:
            try:
                self.host_call('host_set_line_gas', instance_id=_iid(self), gas_id=gas)
                self._line_gas = gas
                self.note(line_gas=gas)
            except ValueError as exc:
                self._line_gas = gas
                self.note(line_gas_refused=gas, error=str(exc))
        return moves

    def flowing(self):
        v = self._values()
        return bool(v.get('power.enabled')) and ((_num(v.get('flow.setpoint_m3_s')) or 0.0) > 0
                                                 or (_num(v.get('truth.standard_flow_m3_s')) or 0.0) > 0)


# ======================================================================== PEAK Precision Hydrogen
class PeakHydrogenBridge(GasBridge):
    """PEAK Precision Hydrogen Trace 500: H2 at its delivery pressure while running, the lines' draw is its consumer demand."""
    LOOK = ('hydrogen at its delivery pressure (set point up to 100 psi) once it runs (cycle.start); in standby the outlet is shut; '
            'its outlet line reaches every station.',)

    def setup_ports(self):
        self.pid = '%s:outlet' % self.iid
        self._truth = None
        self._truth_t = None
        self._drawn = 0.0
        self._demand_sccm = None
        self.net.add_source(self.pid, about='PEAK Precision Hydrogen outlet (1/8 in.; hydrogen up to 100 psi g; its fixed line reaches '
                            'every station)', pressure=self._pressure, composition={'hydrogen': 1.0}, on_supply=self._supplied,
                            station=self.station(), remote=True, volume_m3=PEAK_LINE_V_M3)
        src = self.net.sources[self.pid]
        src.composition = lambda net: self._composition()
        self.net.add_flow('peak:%s' % self.iid, self._flow)
        # the fixed line starts full of hydrogen at 1 atm (kept connected between uses: assumption, as the cylinder lines)
        self.net.ports[self.pid].n = {'hydrogen': P_ATM * PEAK_LINE_V_M3 / (R * self.world.ambient_K)}

    def truth(self):
        key = self.reading_key()                    # lab time + revision: a cycle.start / stop at the same lab time is seen at once
        if self._truth_t != key:
            self._truth = self.ev('truth.gas', 'state.current').get('truth.gas') or {}
            self._state = self.ev('state.current').get('state.current')
            self._truth_t = key
        return self._truth

    def _pressure(self, net):
        t = self.truth()
        if not t or not t.get('valve_open'):
            return None                                  # standby: delivery valve closed (the line is a dead end)
        return _num(t.get('line_pressure_abs_pa'))

    def _composition(self):
        """Hydrogen with the runtime's oxygen and the water of its dryer dew point (ppmv over ice, as the runtime reports)."""
        t = self.truth() or {}
        o2 = _num(t.get('o2_mol_frac')) or 0.0
        w = (_num(t.get('water_ppmv')) or 0.0) * 1e-6
        y = {'hydrogen': max(0.0, 1.0 - o2 - w)}
        if o2 > 0:
            y['oxygen'] = o2
        if w > 0:
            y['water'] = w
        return y

    def _supplied(self, net, parcel):
        self._drawn += sum(parcel.values())

    def _flow(self, net, dt):
        """Declare the last step's draw as the consumer demand for the next (sccm, min pressure 0: the lines take what comes)."""
        sccm = self._drawn / max(dt, 1e-9) / PEAK_SCCM_MOL_S
        self._drawn = 0.0
        sccm = min(sccm, 3000.0)
        old = self._demand_sccm
        if old is None or abs(sccm - old) > max(0.5, 0.02 * old):
            r = self.ev_invoke('consumer.set', {'demand_sccm': round(sccm, 3), 'min_pressure_pa': 0.0, 'external_leak_sccm_at_5bar': 0.0})
            if r.get('status') == 'succeeded':
                self._demand_sccm = sccm
        return []

    def flowing(self):
        return bool((self._demand_sccm or 0.0) > 0)


# ======================================================================== VICI stream selector
class ViciSelectorBridge(GasBridge):
    """VICI EUTA-2SD6MWE: inlet port k is joined to the common outlet while the valve stands in position k."""
    LOOK = ('dead-end stream selector: the inlet of the selected position flows to common, the other inlets are blocked; '
            'while the rotor moves every stream is blocked.',)
    N = 6

    def setup_ports(self):
        for k in range(1, self.N + 1):
            self.port('port_%d' % k, 'VICI selector inlet %d (1/16 in.; plugged when no tubing is on it)' % k, open_end=False)
            self.net.join('%s:port_%d' % (self.iid, k), '%s:common' % self.iid, 'vici:%s:%d' % (self.iid, k), open=False)
        self.port('common', 'VICI selector common outlet (1/16 in.): the selected stream comes out here')
        self._pos = None
        self.net.add_flow('vici:%s' % self.iid, self._flow)

    def position(self):
        ev = self.ev('valve.position', 'valve.in_position')
        pos = ev.get('valve.position')
        return int(pos) if ev.get('valve.in_position') and isinstance(pos, int) else None

    def _flow(self, net, dt):
        pos = self.position()
        if pos != self._pos:
            for k in range(1, self.N + 1):
                net.set_join('vici:%s:%d' % (self.iid, k), pos == k)
            self.note(position=pos)
            self._pos = pos
        return []


# ======================================================================== P-702CV back-pressure controller
class P702CVBridge(GasBridge):
    """Bronkhorst EL-PRESS P-702CV (5 bar g, N2): holds the pressure of its inlet node by venting through its valve."""
    LOOK = ('back-pressure controller: holds the pressure of what is connected to its inlet (0-5 bar g sensor; reads 10-500 kPa g) by '
            'letting gas out through its valve to the outlet.',)

    def setup_ports(self):
        self.pin = '%s:inlet' % self.iid
        self.pout = '%s:outlet' % self.iid
        self.port('inlet', 'P-702CV inlet (1/4 in. compression; the pressure it controls, upstream)')
        self.port('outlet', 'P-702CV outlet (1/4 in. compression; vented gas, to the hood exhaust or the next stage)')
        self._out_seen = None
        self._warned = False
        self.net.add_flow('bpr:%s' % self.iid, self._flow)
        self.net.add_after('bpr:%s' % self.iid, self._after)

    def _snap(self):
        return self.host_call('debug_snapshot')

    def _flow(self, net, dt):
        """What the runtime vented over the step (its integrated outflow) leaves the inlet node for the outlet node."""
        s = self._snap()['state']
        out_total = float(s.get('process.integrated_outflow_mol') or 0.0)
        moves = []
        if self._out_seen is not None and out_total > self._out_seen:
            moves.append({'src': self.pin, 'dst': self.pout, 'mol': out_total - self._out_seen, 'kind': 'bpr:%s' % self.iid})
        self._out_seen = out_total
        return moves

    def _after(self, net, dt):
        """The step ended: the runtime takes the inlet node as its upstream (volume and pressure: host_set_upstream, 1.3.2), the gas
        that flowed into it over this step as its inflow for the next, and the outlet node's pressure as its downstream."""
        key = net.node_of(self.pin)
        st = net.state(key)
        T_rt = float(self._snap()['configuration']['temperature_K'])
        v_eff = max(st['vt'] * T_rt, G.PORT_V_M3)            # the runtime's single temperature: the same moles at the same pressure
        inflow = sum((net._last_flow_in.get(key) or {}).values()) / max(dt, 1e-9)
        try:
            self.host_call('host_set_upstream', volume_m3=v_eff, absolute_pressure_Pa=max(0.0, st['p_pa']))
            self.host_call('set_boundary', inflow_mol_s=max(0.0, inflow), downstream_absolute_pressure_Pa=max(net.pressure(self.pout), 1.0))
        except (ValueError, AttributeError) as exc:
            if not self._warned:
                self._warned = True
                self.note(boundary_refused=str(exc))

    def flowing(self):
        s = self._snap()['state']
        return bool(s.get('power.enabled')) and (float(s.get('valve.opening') or 0.0) > 0 or float(s.get('process.inflow_mol_s') or 0.0) > 0)


# ======================================================================== CEM W-202A
class CEMWBridge(GasBridge):
    """Bronkhorst CEM W-202A (with its E-8000 readout and the upstream gas / liquid flow controllers the runtime stands in for).

    Carrier gas: from the node of its gas_in port (what gas and at what pressure is the line's; ``supply.connect_gas`` is kept in
    step with it).  Liquid: from the closed bottle in its liquid holder (manual 9.17.126E section 2.5.3 p.12: the CEM is fed from
    a pressurised container) - the bottle's liquid composition (mass fractions) is the runtime's liquid (trusted host
    ``host_connect_liquid``, runtime 1.0.2, on placing it: the device does not know what it is fed, so the agent sees only the
    composition it declares itself with ``supply.connect_liquid``, the FLUIDAT entry; older runtimes: evaluator
    ``supply.connect_liquid``); what the runtime feeds (its ledger ``fed_kg``) leaves the bottle.  With no bottle in the holder the
    runtime's own set-up feed is the default lab's DI-water vessel (consumable of the default world; recorded, no ledger).
    Out of the outlet: the carrier gas plus the vapour the runtime delivers (``delivered_kg``), its carried-over droplets and what
    it purges from the gas line; what condenses in the line stays in it (recorded).  The process pressure (outlet node) is the
    runtime's plant pressure."""
    slots = {'liquid': {'fits': ('bottle', 'gl45_bottle'), 'about': 'liquid feed holder: a closed GL45 bottle of the liquid to evaporate '
                        '(pressurised by the holder, manual 9.17.126E p.12)'}}
    PASSIVE_SLOTS = ('liquid',)
    LOOK = ('carrier gas in at gas_in, carrier + vapour out at outlet; the liquid from the closed bottle in its holder.  Start-up '
            '(manual 9.17.126E p.15): gas flow and heat exchanger first, bleed the mixing valve, then the liquid.',)
    GAS_IDS = ('air', 'argon', 'carbon_dioxide', 'helium', 'hydrogen', 'nitrogen', 'oxygen')

    def setup_ports(self):
        self.pin, self.pout = '%s:gas_in' % self.iid, '%s:outlet' % self.iid
        self.port('gas_in', 'CEM carrier-gas inlet (to the carrier-gas mass-flow controller; 1/4 in. compression)')
        self.port('outlet', 'CEM outlet: carrier gas with the evaporated liquid (1/4 in. compression)')
        self._led_seen = {}
        self._p_proc = None
        self._gas_decl = None
        self.default_feed_kg = {}
        self.history = []                   # [(t, fed kg, bled kg, vapour kg)] cumulative, from the runtime's ledger (evaluator)
        self.net.add_flow('cem:%s' % self.iid, self._flow)

    def window_ledger(self, t0, t1):
        """Liquid the runtime fed, bled and turned into vapour (delivered or condensed downstream in its line) between lab times
        t0 and t1 (evaluator: labtasks)."""
        def at(t):
            v = (0.0, 0.0, 0.0, 0.0)
            for h in self.history:
                if h[0] <= t + 1e-9:
                    v = h
            return v
        a, b = at(t0), at(t1)
        return {'fed_kg': b[1] - a[1], 'bled_kg': b[2] - a[2], 'vapour_kg': b[3] - a[3]}

    @property
    def rt(self):
        self.inst.host.flush()
        return self.inst.host.host

    def _library(self):
        from ..hosts import import_runtime
        return import_runtime('asset_runtime.bronkhorst_cemw').liquids()

    def feed(self):
        h = self.holding('liquid')
        return h[0] if h else None

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if not (c.closure and c.cap == 'on'):
            raise WorldError('FEED_OPEN', '%s is open: the feed holder pressurises a closed bottle.' % c.id, '`chemlab robot recap %s` first.' % c.id)
        if (self.rt.sp.get('liquid') or 0.0) > 0:
            raise WorldError('LIQUID_FLOWING', '%s is feeding liquid: set its liquid flow to 0 before changing the feed bottle.' % self.iid,
                             '`chemlab call %s liquid.set_flow --setpoint_kg_s 0`' % self.iid)
        liquid, solid, _ = c.phases()
        lib = self._library()
        liq = {k: v for k, v in liquid.items() if not G.gas_species(k, c.temperature_K)}
        if not liq:
            raise WorldError('NO_LIQUID', '%s holds no liquid to evaporate.' % c.id)
        bad = sorted(k for k in liq if k not in lib)
        if bad or solid:
            raise WorldError('NOT_EVAPORABLE', 'the CEM twin evaporates only plain liquids of its vapour library; %s holds %s.' % (
                c.id, ', '.join(NW.said(bad + sorted(solid))) or 'solid'), 'use a bottle of a pure liquid or a liquid mixture without solids.')

    def check_remove(self, c, slot):
        if (self.rt.sp.get('liquid') or 0.0) > 0:
            raise WorldError('LIQUID_FLOWING', '%s is feeding liquid from %s.' % (self.iid, c.id),
                             'set the liquid flow to 0 first: `chemlab call %s liquid.set_flow --setpoint_kg_s 0`.' % self.iid)

    def on_place(self, c, slot):
        liquid, _, _ = c.phases()
        liq = {k: v for k, v in liquid.items() if not G.gas_species(k, c.temperature_K)}
        tot = sum(liq.values())
        comp = {k: v / tot for k, v in liq.items()}
        # the runtime wants mass fractions summing to 1 within 1e-6 and at most 8 liquids: the largest 8, renormalised
        top = dict(sorted(comp.items(), key=lambda kv: -kv[1])[:8])
        t = sum(top.values())
        top = {k: round(v / t, 12) for k, v in top.items()}
        drift = 1.0 - sum(top.values())
        k0 = max(top, key=top.get)
        top[k0] += drift
        p = ((self.rt.liq_supply or {}).get('p')) or 3.0e5
        if hasattr(self.rt, 'host_connect_liquid'):          # runtime 1.0.2: the device does not know the bottle's liquid
            try:
                self.host_call('host_connect_liquid', composition=top, pressure_pa=p)
                r = {'status': 'succeeded'}
            except Exception as exc:                          # noqa: BLE001 - recorded
                r = {'status': 'rejected', 'error': {'code': str(exc)}}
        else:
            r = self.ev_invoke('supply.connect_liquid', {'composition': top, 'pressure_pa': p})
        self.note(container=c.id, connect_liquid=top, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        return ('feed bottle %s in the liquid holder of %s (bleed the mixing valve before use: manual p.15; the CEM does not know what '
                'liquid it is fed - enter it with supply.connect_liquid, the FLUIDAT entry)' % (c.id, self.iid))

    def gas_id(self, y):
        dry = {k: v for k, v in y.items() if k != 'water'}
        tot = sum(dry.values())
        if tot <= 0:
            return None
        dry = {k: v / tot for k, v in dry.items()}
        if abs(dry.get('oxygen', 0.0) - 0.2095) < 0.01 and abs(dry.get('nitrogen', 0.0) - 0.7809) < 0.02:
            return 'air'
        main = max(dry, key=dry.get)
        return main if main in self.GAS_IDS else None

    def _declare_gas(self, net):
        st = net.stream(self.pin)
        gas = self.gas_id(st['y']) or 'nitrogen'
        p = st['p_pa']
        decl = (gas, round(p, -2))
        if decl == self._gas_decl:
            return
        rt = self.rt
        if hasattr(rt, 'host_set_supply'):
            self.host_call('host_set_supply', gas=gas, gas_pressure_pa=p)
            self._gas_decl = decl
        elif (rt.sp.get('gas') or 0.0) <= 0:
            r = self.ev_invoke('supply.connect_gas', {'gas': gas, 'pressure_pa': min(p, 2.0e7)})
            if r.get('status') == 'succeeded':
                self._gas_decl = decl
        # else: flowing - the runtime keeps the pressure declared when the flow started (runtime has no host_set_supply)

    def _flow(self, net, dt):
        rt = self.rt
        moves = []
        # 1. what the runtime did over the step: carrier gas, vapour, droplets, line purge
        led = {s: dict(d) for s, d in (rt.led or {}).items()}
        delta = {}
        for s, d in led.items():
            old = self._led_seen.get(s, {})
            delta[s] = {k: d.get(k, 0.0) - old.get(k, 0.0) for k in d}
        self._led_seen = led
        tot = {k: sum(max(0.0, d.get(k, 0.0)) for d in delta.values()) for k in ('fed_kg', 'bled_kg')}
        tot['vapour_kg'] = sum(max(0.0, d.get('delivered_kg', 0.0)) + max(0.0, d.get('condensed_in_line_kg', 0.0)) for d in delta.values())
        if any(v > 0 for v in tot.values()):                 # cumulative record for the evaluator (window_ledger)
            last = self.history[-1] if self.history else (0.0, 0.0, 0.0, 0.0)
            self.history.append((self.world.backend.now(), last[1] + tot['fed_kg'], last[2] + tot['bled_kg'], last[3] + tot['vapour_kg']))
        n_gas = float((rt.out or {}).get('n_gas') or 0.0)
        if n_gas > 0:
            moves.append({'src': self.pin, 'dst': self.pout, 'mol': n_gas * dt, 'kind': 'cem_carrier:%s' % self.iid,
                          'p_floor': net.pressure(self.pout)})
        out = {}
        fed = {}
        for s, d in delta.items():
            kg = max(0.0, d.get('delivered_kg', 0.0)) + max(0.0, d.get('carried_over_kg', 0.0)) + max(0.0, d.get('purged_from_gas_line_kg', 0.0))
            if kg > 0 and S.known(s):
                out[s] = kg / S.molar_mass(s)
            if d.get('fed_kg', 0.0) > 0:
                fed[s] = d['fed_kg']
        if out:
            moves.append({'src': None, 'dst': self.pout, 'species': out, 'kind': 'cem_vapour:%s' % self.iid})
        if fed:
            c = self.feed()
            if c is None:
                for s, kg in fed.items():
                    self.default_feed_kg[s] = self.default_feed_kg.get(s, 0.0) + kg
            else:
                short = {}
                for s, kg in fed.items():
                    got = min(kg, c.mass(s))
                    if got > 0:
                        c.add(s, -got)
                    if kg - got > 1e-12:
                        short[s] = kg - got
                if short:
                    self.note(feed_short_kg=short, container=c.id)
        # 2. the conditions for the next step
        p_out = net.pressure(self.pout)
        if self._p_proc is None or abs(p_out - self._p_proc) > 0.01 * self._p_proc:
            pl = rt.plant or {}
            if pl:
                r = self.ev_invoke('plant.configure', {'ambient_k': pl['ambient_k'], 'process_pressure_pa': max(1.0e3, min(p_out, 1.0e7)),
                                                       'line_temperature_k': pl['line_temperature_k'], 'noise_seed': rt.seed})
                if r.get('status') == 'succeeded':
                    self._p_proc = p_out
        self._declare_gas(net)
        return moves

    def flowing(self):
        rt = self.rt
        return bool(rt.powered) and ((rt.sp.get('gas') or 0.0) > 0 or (rt.sp.get('liquid') or 0.0) > 0 or (rt.q_gas or 0.0) > 0)


BRIDGES.update({
    'bronkhorst_cemw': CEMWBridge,
    'alicat_mc_1slpm_rev6': AlicatMCBridge,
    'peak_precisionhydrogen': PeakHydrogenBridge,
    'vici_euta_2sd6mwe': ViciSelectorBridge,
    'bronkhorst_p702cv_5bar_gauge_n2': P702CVBridge,
})

# the gas-line robot verbs (connect, disconnect, valve, regulator, lines: world/gas.py), registered with the plugin hook
from . import bridges as _B                                                # noqa: E402
_B.register_robot_verbs(G.ROBOT_VERBS, G.ROBOT_HELP, read_only=('lines',))
