"""DMA 5002 actual protocol, physical evolution, provenance and conservation."""
import copy
import json
import math
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'skills/chemistry-lab-assets/scripts'))
from asset_runtime import antonpaar_dma5002 as rt
from asset_tool import lint_schema,validate_value
class AntonpaarDma5002Tests(unittest.TestCase):
    def setUp(self):
        self.h=rt.AntonpaarDma5002Runtime(); self.agent=self.h.session()
        self.h.register_principal('evaluator',visibility='evaluator'); self.ev=self.h.session('evaluator')
    def ready(self,bubbles=0,contamination=0):
        self.h.invoke('power.set',enabled=True)
        self.h.invoke('sample.configure',substance_id='ethanol',volume_m3=1e-6,bubble_fraction=bubbles,contamination_fraction=contamination)
    def start(self,cap='acquisition.start',args=None):
        return self.agent.invoke(instance_id=self.h.instance_id,capability_id=cap,arguments=args or {},request_id=str(self.h._operation_count)+'start')
    def test_real_templates(self):
        self.assertGreaterEqual(len(self.h.templates),50)
        for sid,t in self.h.templates.items():
            self.assertEqual(t['evidence'],'measured_literature'); self.assertEqual(t['unit'],'kg/m^3')
            self.assertIsNotNone(t['temperature_k']); self.assertIsNone(t['thermal_expansion_per_k'])
            if sid=='water': continue                                        # reference formulation (CIPM / IAPWS-95), test_water_reference_template
            self.assertTrue(t['source'].startswith('https://pubchem.ncbi.nlm.nih.gov/')); self.assertIsNone(t['pressure_pa'])
        self.assertEqual(self.h.templates['ethanol']['value'],789.3)
    def test_water_reference_template(self):
        """Water (fix 2026-10-19): CIPM formula 0-40 °C / IAPWS-95 above at 101.325 kPa, liquid, melting point 273.15 K; the runtime follows
        its 1 K table, so 20 °C water reads the CIPM value and the measurement is reference data, not the synthetic expansion."""
        w=self.h.templates['water']
        self.assertTrue(w['runtime_eligible']); self.assertEqual((w['phase'],w['melting_point_k']),('liquid',273.15))
        self.assertEqual((w['value'],w['temperature_k'],w['pressure_pa']),(997.047,298.15,101325.0))
        self.assertEqual(w['source'],'https://doi.org/10.1088/0026-1394/38/4/3'); self.assertIn('IAPWS-95',w['source_name'])
        self.assertEqual([r['raw_value'] for r in w['superseded_records']][0],'0.9950 g/cu cm at 25 °C')
        for tc in (0.,4.,15.5,20.,25.,37.,40.):
            self.assertAlmostEqual(rt.template_density(w,tc+273.15),rt.water_density(tc,'CIPM / IAPWS'),delta=.002)
        self.assertAlmostEqual(rt.template_density(w,333.15),983.1958,places=4)               # IAPWS-95 at 60 °C
        self.h.invoke('power.set',enabled=True); self.h.step(300)
        self.h.invoke('sample.configure',substance_id='water',volume_m3=1e-6,bubble_fraction=0,contamination_fraction=0)
        self.assertAlmostEqual(self.h.cell_kg,998.2067e-6,places=12)
        self.start(); self.h.step(30); r=self.h.invoke('density.measure')
        self.assertEqual((r['phase'],r['evidence'],r['density_kg_m3']),('succeeded','derived',998.205))
    def test_setpoints_and_reads_do_not_advance(self):
        t=self.h.temperature_k; self.h.invoke('power.set',enabled=True)   # fix: set points need the instrument switched on
        self.h.invoke('thermal.set_temperature',temperature_k=303.15)
        self.assertEqual(t,self.h.temperature_k); self.assertEqual(self.h.time_s,0)
        self.h.step(5)
        self.assertGreater(self.h.temperature_k,t); self.assertLess(self.h.temperature_k,303.15)
        before=copy.deepcopy(self.h.__dict__)
        for _ in range(3): self.agent.read(instance_id=self.h.instance_id); self.agent.describe(instance_id=self.h.instance_id); self.h.invoke('density.measure')
        self.assertEqual(before,self.h.__dict__)
    def test_atomic_reject(self):
        for cap,args in [('acquisition.start',{}),('power.set',{'enabled':1}),('thermal.set_temperature',{'temperature_k':math.nan}),
            ('thermal.set_temperature',{'temperature_k':374}),('method.configure',{'mode':'brix'}),('cleaning.start',{'volume_m3':1e-5}),
            ('power.set',{'enabled':True,'visibility':'evaluator'}),('calibration.check',{'reference_density_kg_m3':789.3,'reference_temperature_k':293.15})]:
            before=copy.deepcopy(self.h.__dict__)
            with self.assertRaises(rt.ActionRejected): self.h.invoke(cap,**args)
            self.assertEqual(before,self.h.__dict__)
        for dt in [0,-1,True,math.nan,math.inf]:
            before=copy.deepcopy(self.h.__dict__)
            with self.assertRaises(ValueError): self.h.step(dt)
            self.assertEqual(before,self.h.__dict__)
    def test_completed_reference_measurement(self):
        self.ready(); r=self.start(); self.assertEqual(r['status'],'accepted'); self.assertEqual(self.agent.poll(r['operation_id'])['status'],'running')
        self.assertIsNone(self.h.invoke('density.measure')['density_kg_m3']); self.h.step(35)
        r=self.h.invoke('density.measure'); self.assertEqual(r['phase'],'succeeded'); self.assertAlmostEqual(r['density_kg_m3'],789.3)
        self.assertEqual(r['evidence'],'derived'); self.assertEqual(self.h.elapsed_s,30); self.assertEqual(self.h.time_s,35)
        self.assertAlmostEqual(self.h.invoke('calibration.check',reference_density_kg_m3=789.3,reference_temperature_k=293.15)['deviation_kg_m3'],0)
    def test_temperature_interlock_and_synthetic_response(self):
        self.ready(); self.h.invoke('thermal.set_temperature',temperature_k=303.15)
        with self.assertRaises(rt.ActionRejected): self.h.invoke('acquisition.start')
        self.h.step(180); self.start(); self.h.step(30)
        r=self.h.invoke('density.measure'); self.assertEqual(r['evidence'],'synthetic'); self.assertLess(r['density_kg_m3'],789.3)
    def test_bubble_and_contamination_response(self):
        self.ready(.02,.01); self.start(); self.h.step(30); r=self.h.invoke('density.measure')
        self.assertTrue(r['bubble_warning']); self.assertEqual(r['quality'],'suspect'); self.assertLess(r['density_kg_m3'],789.3)
    def test_cancel_preserves_partial_cleaning_and_recover(self):
        self.ready(); r=self.start('cleaning.start',{'volume_m3':1e-5}); self.h.step(10)
        self.assertGreater(self.h.waste_kg,0); before=self.h.debug_snapshot()
        self.assertEqual(self.agent.cancel(r['operation_id'],'cancel')['status'],'cancelled'); self.h.step(15)
        self.assertEqual(before['state']['sample.cell_kg'],self.h.cell_kg)
        self.start('cleaning.start',{'volume_m3':1e-5}); self.h.step(80)
        self.assertEqual(self.h.cell_kg,0); self.assertEqual(self.h.cleaner_remaining_kg,0)
        self.assertAlmostEqual(self.h.input_kg,self.h.waste_kg,places=14); self.assertAlmostEqual(self.h.cleaner_input_kg,self.h.cleaner_waste_kg,places=14)
        self.h.invoke('sample.configure',substance_id='ethyl_acetate',volume_m3=1e-6,bubble_fraction=0,contamination_fraction=0)
        self.assertAlmostEqual(self.h.input_kg,self.h.cell_kg+self.h.waste_kg,places=14)
    def test_cleaning_conservation_at_every_step(self):
        self.ready(); self.start('cleaning.start',{'volume_m3':1e-5})
        for dt in [1,3,7,15,100]:
            self.h.step(dt)
            self.assertAlmostEqual(self.h.input_kg,self.h.cell_kg+self.h.waste_kg,places=14)
            self.assertAlmostEqual(self.h.cleaner_input_kg,self.h.cleaner_remaining_kg+self.h.cleaner_waste_kg,places=14)
        self.assertEqual(self.h.phase,'succeeded'); self.assertFalse(self.h.read()['fill.detected'])
    def test_principal_instance_truth_isolation_and_retry(self):
        self.ready(); other=rt.AntonpaarDma5002Runtime('other'); before=copy.deepcopy(other.__dict__)
        r=self.start(); self.h.step(3); self.assertEqual(before,other.__dict__)
        desc=self.agent.describe(instance_id=self.h.instance_id)
        self.assertNotIn('sample.configure',desc['capabilities']); self.assertNotIn('sample.cell_kg',desc['state_slots'])
        with self.assertRaises(rt.ActionRejected): self.agent.read(instance_id=self.h.instance_id,state_ids=['sample.cell_kg'])
        with self.assertRaises(TypeError): self.agent.read(instance_id=self.h.instance_id,visibility='evaluator')
        self.h.register_principal('other'); other_session=self.h.session('other')
        with self.assertRaises(rt.ActionRejected): other_session.poll(r['operation_id'])
        self.assertNotIn('ethanol',json.dumps(self.agent.read(instance_id=self.h.instance_id)))
        kw=dict(instance_id=self.h.instance_id,capability_id='power.set',arguments={'enabled':False},request_id='off')
        r=self.agent.invoke(**kw); revision=self.h.revision; self.assertEqual(r,self.agent.invoke(**kw)); self.assertEqual(self.h.revision,revision)
        kw['arguments']={'enabled':True}; self.assertEqual(self.agent.invoke(**kw)['error']['code'],'REQUEST_CONFLICT')
    def test_running_and_phase_interlocks(self):
        self.ready(); self.start()
        for cap,args in [('thermal.set_temperature',{'temperature_k':303.15}),('cleaning.start',{'volume_m3':1e-5}),('method.configure',{'mode':'density'})]:
            before=copy.deepcopy(self.h.__dict__)
            with self.assertRaises(rt.ActionRejected): self.h.invoke(cap,**args)
            self.assertEqual(before,self.h.__dict__)
        self.h.invoke('power.set',enabled=False); self.h.step(50); self.assertEqual(self.h.phase,'cancelled')
    def test_all_actual_schemas(self):
        meta=rt.export_antonpaar_dma5002_contract_metadata()
        for cap in meta['capabilities'].values():
            self.assertEqual(lint_schema(cap['input_schema'],'input'),[]); self.assertEqual(lint_schema(cap['output_schema'],'output'),[])
        self.ready(); self.start(); self.h.step(30)
        cases=[('density.measure',{}),('calibration.check',{'reference_density_kg_m3':789.3,'reference_temperature_k':293.15}),
          ('power.set',{'enabled':True}),('thermal.set_temperature',{'temperature_k':293.15}),('method.configure',{'mode':'density'}),
          ('cleaning.start',{'volume_m3':1e-5}),('acquisition.stop',{})]
        for cap,args in cases:
            result=self.h.invoke(cap,**args); self.assertEqual(validate_value(result,meta['capabilities'][cap]['output_schema']),[])
        for key,value in self.h.read('evaluator').items(): self.assertEqual(validate_value(value,meta['state_slots'][key]['value_schema']),[])
    def test_fix_round_b_refusals_name_the_cause(self):
        """PRECONDITION_FAILED keeps its code (no finer code is declared); the message names the cause."""
        n=[0]
        def why(cap='acquisition.start',**args):
            n[0]+=1; r=self.agent.invoke(instance_id=self.h.instance_id,capability_id=cap,arguments=args,request_id='pm5_%d'%n[0])
            self.assertEqual(r['error']['code'],'PRECONDITION_FAILED',r); return r['error']['message']
        self.assertIn('switched off',why()); self.assertIn('switched off',why('cleaning.start',volume_m3=1e-5))
        self.h.invoke('power.set',enabled=True)
        self.assertIn('not filled',why()); self.assertIn('no measurement result',why('calibration.check',reference_density_kg_m3=789.3,reference_temperature_k=293.15))
        self.ready(); self.h.invoke('thermal.set_temperature',temperature_k=303.15)
        self.assertIn('has not reached the set point',why())
        self.assertGreaterEqual(tuple(map(int,rt.ASSET_VERSION.split('.'))),(1,2,2))   # fix bump (1.2.3: fix)

class FixRoundFPower(unittest.TestCase):
    """chemlab fix (2026-10-26): the set points need the instrument switched on (contract precondition power.enabled, added
    with the manual locator); switched off they are refused with PRECONDITION_FAILED and the set point is unchanged."""
    def test_set_points_refused_while_switched_off(self):
        import json as _json
        from pathlib import Path as _Path
        try:
            from asset_runtime.antonpaar_dma5002 import AntonpaarDma5002Runtime as _Rt, ActionRejected as _Rej, export_antonpaar_dma5002_contract_metadata as _export
        except ImportError:                                               # (tests run with the project root on the path)
            from scripts.asset_runtime.antonpaar_dma5002 import AntonpaarDma5002Runtime as _Rt, ActionRejected as _Rej, export_antonpaar_dma5002_contract_metadata as _export
        _c = _json.loads((_Path(__file__).resolve().parents[1] / 'assets/expansion_batch03/t4_measure/antonpaar_dma5002/asset.contract.json').read_text())
        _m = _export()                                                    # the runtime export (the contract copies its preconditions)
        h = _Rt()
        if h.powered:
            h.invoke('power.set', enabled=False)
        for cap in ['thermal.set_temperature']:
            self.assertIn('power.enabled', [s for p in _m['capabilities'][cap]['preconditions'] for s in p['state_ids']], cap)
            ex = _c['capabilities'][cap]['example_arguments']
            ex = ex[0] if isinstance(ex, list) else ex
            before = h.read('evaluator') if callable(getattr(h, 'read', None)) else None
            with self.assertRaises(_Rej) as e:
                h.invoke(cap, **ex)
            self.assertEqual(str(e.exception), 'PRECONDITION_FAILED', cap)
            if before is not None:
                self.assertEqual(before, h.read('evaluator'), cap)


if __name__=='__main__': unittest.main()


class FixRoundJMixture(unittest.TestCase):
    """chemlab fix (2026-10-27, J1): the trusted host fills the U-tube with a mixture (load_mixture) instead of writing records into
    the density library; ethanol-water follows the OIML R 22 formula (excess volume of mixing), other mixtures ideal volume additivity."""
    def setUp(self):
        self.h=rt.AntonpaarDma5002Runtime(); self.h.invoke('power.set',enabled=True)
    def measure(self,tk=293.15):
        self.h.invoke('thermal.set_temperature',temperature_k=tk)
        for _ in range(400):
            if abs(self.h.temperature_k-tk)<=1e-4: break
            self.h.step(1.)
        self.h.invoke('acquisition.start')
        for _ in range(40): self.h.step(1.)
        return self.h.result
    def test_oiml_r22_reference_points(self):
        """R 22 Table I values: p 50 %/-20 C 943.76, 80 %/30 C 834.65, 100 %/40 C 771.93 kg/m3; pure ethanol 20 C 789.24 (errata)."""
        for p,t,want in ((.5,-20.,943.76),(.8,30.,834.65),(1.,40.,771.93),(1.,20.,789.24),(0.,20.,998.20)):
            self.assertAlmostEqual(rt.ethanol_water_density(p,t),want,delta=0.006)
    def test_ethanol_water_reads_the_oiml_density(self):
        n=len(self.h.templates)
        out=self.h.load_mixture({'ethanol':8e-4,'water':2e-4},1.5e-6)
        self.assertEqual(out['model'],'oiml_r22_ethanol_water'); self.assertEqual(len(self.h.templates),n)
        r=self.measure(293.15)
        self.assertLess(abs(r['density_kg_m3']-843.386),0.006); self.assertEqual(r['evidence'],'derived')
        ideal=1./(.8/789.3+.2/998.2063)                                   # about 823.8 kg/m3: what ideal additivity would read
        self.assertGreater(r['density_kg_m3']-ideal,19.)
        r=self.measure(303.15)
        self.assertLess(abs(r['density_kg_m3']-rt.ethanol_water_density(.8,30.)),0.006)
    def test_other_mixtures_ideal_and_foreign_density(self):
        out=self.h.load_mixture({'toluene':1e-3,'ethyl_acetate':1e-3},1.5e-6)
        self.assertEqual(out['model'],'ideal_volume_additivity')
        T=self.h.templates; want=2e-3/(1e-3/rt.template_density(T['toluene'],293.15)+1e-3/rt.template_density(T['ethyl_acetate'],293.15))
        self.assertLess(abs(self.measure()['density_kg_m3']-want),0.006)
        self.h.invoke('cleaning.start',volume_m3=1e-5)
        for _ in range(70): self.h.step(1.)
        with self.assertRaises(rt.ActionRejected) as e: self.h.load_mixture({'sucrose':1e-4,'water':9e-4},1.5e-6)
        self.assertIn('foreign_densities_kg_m3',e.exception.detail)
        self.h.load_mixture({'sucrose':1e-4,'water':9e-4},1.5e-6,foreign_densities_kg_m3={'sucrose':1587.})
        self.assertLess(abs(self.measure()['density_kg_m3']-1e-3/(1e-4/1587.+9e-4/rt.template_density(T['water'],293.15))),0.006)
    def test_preconditions_as_sample_configure(self):
        self.h.invoke('sample.configure',substance_id='ethanol',volume_m3=1e-6,bubble_fraction=0.,contamination_fraction=0.)
        with self.assertRaises(rt.ActionRejected) as e: self.h.load_mixture({'ethanol':8e-4,'water':2e-4},1.5e-6)
        self.assertEqual(str(e.exception),'PRECONDITION_FAILED'); self.assertIn('holds sample',e.exception.detail)
        self.h.invoke('power.set',enabled=False)
        with self.assertRaises(rt.ActionRejected): self.h.load_mixture({'ethanol':8e-4,'water':2e-4},1.5e-6)
