"""The Inert PureLab HE glovebox in the generic lab: the trusted host side (the world around the box).

The glovebox twin is boundary-driven by design: it never invents the antechamber pressure or the box sensor readings; a trusted
host must supply them.  This scene plays that host, after every clock step:

* the antechamber pressure: a lumped model of the box's own vacuum pump and the inert-gas refill (evacuating: exponential decay
  towards the pump's ``ultimate_pa`` with ``evac_tau_s``; backfilling: exponential rise to ambient with
  ``refill_tau_s``; an open outer door: ambient), given to the runtime as a fresh external boundary sample (source running, gas
  ready) at the current time, which is what its antechamber cycle consumes;
* the box sensors: the indicated box pressure follows the runtime's own box-pressure truth (its PLC keeps that in the working
  window), and the O2 / H2O readings are the values the task world declares (``o2_ppm``, ``h2o_ppm`` in the entry's "glovebox").

Engineering values (documented, not from the manual): evac_tau_s 15 s (69 L antechamber / 17 m3/h pump, datasheet 2024 p.2),
refill_tau_s 4 s, ultimate_pa 10 Pa (runtime 1.2.1 INERT_PURELAB_ANTECHAMBER_FLOOR_PA: the box's own 10 cfm rotary
vane pump, datasheet p.2 / manual 9.1.4; ultimate not documented - a comparable glovebox pump, MBraun UNIlab dual-stage 12 m3/h, reaches
< 3e-2 mbar, UNIlab datasheet p.2; the factory Auto Evacuate SP is 1.0 mbar, manual Fig. 23 p.33.  It was 200 Pa, the floor of a shared
lab line, so the panel's AUTO sequence never reached its 1 mbar set point).  Attached in a lab config entry:
"scene": "chemlab.compile.scenes.glovebox:GloveboxScene".  Nothing here is reachable from the sandbox.
"""
import math

AMBIENT_PA = 101325.0
EVIDENCE = 'chemlab generic-lab glovebox scene (task world): lumped antechamber model and declared box sensors'


class GloveboxScene:
    def __init__(self, backend, inst):
        self.backend, self.inst = backend, inst
        self.host = inst.host
        self.rt = inst.host.host                                   # InertPureLabHost (trusted host API)
        self.iid = inst.host.instance_id
        cfg = dict(inst.entry.get('glovebox') or {})
        self.evac_tau = float(cfg.get('evac_tau_s', 15.0))
        self.refill_tau = float(cfg.get('refill_tau_s', 4.0))
        self.ultimate = float(cfg.get('ultimate_pa', 10.0))         # the box pump's antechamber floor (runtime 1.2.1 refuses < 10 Pa)
        self.o2 = float(cfg.get('o2_ppm', 0.8)) * 1e-6
        self.h2o = float(cfg.get('h2o_ppm', 0.5)) * 1e-6
        self.ante_p = AMBIENT_PA
        self.rt.connect_vacuum_source(self.iid, cfg.get('vacuum_source', 'lab_vacuum_line'))
        self.rt.configure_cycle_boundaries(self.iid, evacuation_pressure_pa=float(cfg.get('evacuation_pa', 300.0)),
                                           backfill_pressure_pa=float(cfg.get('backfill_pa', 95000.0)), evidence=EVIDENCE)
        self.rt.set_process_truth(self.iid, {'pressure.box_gauge_pa': float(cfg.get('box_gauge_pa', 800.0)),
                                             'atmosphere.oxygen_truth_mole_fraction': self.o2,
                                             'atmosphere.water_truth_mole_fraction': self.h2o}, evidence=EVIDENCE)
        self._orig_advance = self.host.advance
        self.host.advance = self._advance
        self._publish()

    def _state(self):
        return self.rt._instances[self.iid].state

    ANALYZER_MAX = 1e-3       # the integrated O2 (EOS-2) and moisture analyzers read 0-1000 ppm (PureLab HE datasheet 2024 p.2)

    def set_atmosphere(self, o2_mole_fraction=None, h2o_mole_fraction=None):
        """the box atmosphere the material world computes (antechamber
        openings, the purifier) replaces the declared readings from now on: the runtime's truth gets the value, the analyzers show it
        up to the top of their 0-1000 ppm range."""
        if o2_mole_fraction is not None:
            self.o2 = max(0.0, min(1.0, float(o2_mole_fraction)))
        if h2o_mole_fraction is not None:
            self.h2o = max(0.0, min(1.0, float(h2o_mole_fraction)))
        self.rt.set_process_truth(self.iid, {'atmosphere.oxygen_truth_mole_fraction': self.o2,
                                             'atmosphere.water_truth_mole_fraction': self.h2o}, evidence=EVIDENCE)
        self._publish()

    def _publish(self):
        s = self._state()
        self.rt.set_external_boundary(self.iid, pressure_pa=max(self.ante_p, self.ultimate), source_running=True, gas_supply_ready=True,
                                      evidence=EVIDENCE)
        obs = {'atmosphere.oxygen_mole_fraction': min(self.o2, self.ANALYZER_MAX), 'atmosphere.water_mole_fraction': min(self.h2o, self.ANALYZER_MAX),
               'antechamber.indicated_pressure_pa': round(max(self.ante_p, self.ultimate), 1)}
        if s.get('pressure.box_gauge_pa') is not None:
            obs['pressure.indicated_gauge_pa'] = round(float(s['pressure.box_gauge_pa']), 1)
        self.rt.set_observations(self.iid, obs, evidence=EVIDENCE)

    def _advance(self, dt):
        self._orig_advance(dt)
        s = self._state()
        phase = s.get('antechamber.phase')
        if s.get('antechamber.outer_door_open'):
            self.ante_p = AMBIENT_PA
        elif s.get('antechamber.cycle_active') and phase == 'evacuating':
            self.ante_p = self.ultimate + (self.ante_p - self.ultimate) * math.exp(-dt / self.evac_tau)
        elif s.get('antechamber.cycle_active') and phase == 'backfilling':
            self.ante_p = AMBIENT_PA - (AMBIENT_PA - self.ante_p) * math.exp(-dt / self.refill_tau)
        self._publish()
