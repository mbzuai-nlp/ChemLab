import copy,json,math,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'skills/chemistry-lab-assets/scripts'))
from asset_runtime.aqualab_4te import Aqualab4teRuntime,CAPS,SLOTS,ActionRejected,export_aqualab_4te_contract_metadata
import asset_tool
def configure(h,sid='sodium_chloride',**kw):
    row=h.templates[sid];index=min(range(len(row['records'])),key=lambda i:abs(row['records'][i]['temperature_k']-298.15))
    a=dict(CAPS['sample.configure'][6],substance_id=sid,record_index=index);a.update(kw)
    h.invoke('lid.set_angle',angle_rad=math.pi/2);h.invoke('sample.configure',**a)
def ready(h,sid='sodium_chloride',**kw):
    h.invoke('power.set',enabled=True);configure(h,sid,**kw)
    h.invoke('thermal.set_temperature',temperature_k=round((h.sample['reference']['temperature_k']-273.15)*10)/10+273.15)
    h.invoke('lid.set_angle',angle_rad=0.);h.invoke('latch.set_angle',angle_rad=math.pi/2)
def ledger(h):
    return h.water_input+h.ambient_in-(h.sample_water+h.vapor+h.water_removed+h.ambient_out)
class Test4TE(unittest.TestCase):
    def test_setpoint_and_reads_pure(self):
        h=Aqualab4teRuntime();h.invoke('power.set',enabled=True);h.invoke('thermal.set_temperature',temperature_k=303.15)   # fix: switched on first;self.assertEqual(h.block_k,298.15)
        old=copy.deepcopy(h.__dict__);h.read();h.describe();h.session().read(instance_id=h.instance_id);h.invoke('water_activity.measure');self.assertEqual(old,h.__dict__)
    def test_rejection_atomic(self):
        h=Aqualab4teRuntime()
        for cap,args in [('acquisition.start',{}),('sample.configure',CAPS['sample.configure'][6]),('thermal.set_temperature',{'temperature_k':298.16}),('thermal.set_temperature',{'temperature_k':True}),('thermal.set_temperature',{'temperature_k':float('nan')}),('isotherm.configure',dict(CAPS['isotherm.configure'][6],points=[{'water_activity':.5,'moisture_dry_basis':.1}]*2))]:
            old=copy.deepcopy(h.__dict__)
            with self.assertRaises(ActionRejected):h.invoke(cap,**args)
            self.assertEqual(old,h.__dict__)
    def test_lid_lock_interlock(self):
        h=Aqualab4teRuntime();ready(h)
        with self.assertRaises(ActionRejected):h.invoke('lid.set_angle',angle_rad=1.5)
        h.invoke('acquisition.start');h.step(15);h.invoke('latch.set_angle',angle_rad=0.);self.assertEqual(h.phase,'cancelled');h.invoke('lid.set_angle',angle_rad=1.5)
        with self.assertRaises(ActionRejected):h.invoke('latch.set_angle',angle_rad=1.5)
    def test_water_and_total_mass_ledger(self):
        h=Aqualab4teRuntime();ready(h);h.invoke('acquisition.start');h.step(400);self.assertAlmostEqual(ledger(h),0.,14)
        h.invoke('latch.set_angle',angle_rad=0.);h.invoke('lid.set_angle',angle_rad=1.5);h.step(20);h.invoke('sample.unload');h.step(20)
        self.assertAlmostEqual(ledger(h),0.,14);self.assertAlmostEqual(h.input_kg+h.ambient_in,h.removed_kg+h.vapor+h.ambient_out,14)
    def test_equilibrium_warmup_and_resolution(self):
        h=Aqualab4teRuntime();ready(h);h.invoke('acquisition.start');h.step(600);self.assertEqual(h.phase,'succeeded');r=h.invoke('water_activity.measure')
        self.assertTrue(r['equilibrated']);self.assertLess(abs(r['water_activity']-h.sample['reference']['value']),.003);self.assertEqual(r['quality'],'warmup_incomplete');self.assertIsNone(r['moisture_dry_basis'])
        h.step(300);self.assertTrue(h.read()['warmup.ready']);self.assertEqual(h.invoke('water_activity.measure')['quality'],'estimated')
    def test_continuous_and_cancel_residual(self):
        h=Aqualab4teRuntime();ready(h);h.invoke('method.configure',**dict(CAPS['method.configure'][6],mode='continuous'));h.invoke('acquisition.start');h.step(400)
        self.assertTrue(h.stable);self.assertEqual(h.phase,'running');h.invoke('acquisition.stop');v=h.vapor;h.step(10);self.assertEqual(h.phase,'cancelled');self.assertNotEqual(v,h.vapor);self.assertAlmostEqual(ledger(h),0.,14)
    def test_calibration_and_isotherm(self):
        h=Aqualab4teRuntime();ready(h);h.invoke('calibration.configure',offset_aw=.001,source='synthetic test');h.invoke('isotherm.configure',**dict(CAPS['isotherm.configure'][6],matrix_id='salt'));h.step(900);h.invoke('acquisition.start');h.step(600)
        r=h.invoke('calibration.verify',reference_aw=h.sample['reference']['value']);self.assertTrue(r['within_vendor_tolerance']);m=h.invoke('water_activity.measure');self.assertIsNotNone(m['moisture_dry_basis']);self.assertEqual(m['moisture_evidence'],'user_supplied_isotherm')
        h.invoke('isotherm.configure',**CAPS['isotherm.configure'][6]);self.assertIsNone(h.invoke('water_activity.measure')['moisture_dry_basis']);h.invoke('power.set',enabled=False)
        with self.assertRaises(ActionRejected):h.invoke('calibration.verify',reference_aw=.9)
    def test_volatile_is_flagged_not_compensated(self):
        h=Aqualab4teRuntime();ready(h,volatile_interference=True);h.step(900);h.invoke('acquisition.start');h.step(600);self.assertEqual(h.invoke('water_activity.measure')['quality'],'suspect_volatile')
    def test_mode_limits_and_invalid_dt(self):
        h=Aqualab4teRuntime()
        for args in [dict(CAPS['method.configure'][6],mode='custom'),dict(CAPS['method.configure'][6],mode='low_emitting',stability_delta=.02),dict(CAPS['method.configure'][6],consecutive_readings=1.2)]:
            with self.assertRaises(ActionRejected):h.invoke('method.configure',**args)
        for dt in [0,-1,True,float('inf'),float('nan')]:
            with self.assertRaises(ValueError):h.step(dt)
    def test_async_identity_permissions_retry(self):
        h=Aqualab4teRuntime();ready(h);s=h.session();h.register_principal('other','agent');h.register_principal('eval','evaluator')
        a=dict(instance_id=h.instance_id,capability_id='acquisition.start',arguments={},request_id='one');r=s.invoke(**a);self.assertEqual(r['status'],'accepted');self.assertEqual(s.invoke(**a),r);h.step(20)
        self.assertEqual(s.poll(r['operation_id'])['status'],'running')
        with self.assertRaises(ActionRejected):h.session('other').poll(r['operation_id'])
        self.assertEqual(s.cancel(r['operation_id'],'two')['status'],'cancelled');self.assertEqual(s.invoke(**dict(a,capability_id='acquisition.stop'))['status'],'rejected')
        self.assertNotIn('water.sample_kg',s.read(instance_id=h.instance_id)['observations']);self.assertNotIn('sample.configure',s.describe(instance_id=h.instance_id)['capabilities'])
        with self.assertRaises(ActionRejected):s.read(instance_id=h.instance_id,state_ids=['water.sample_kg'])
        self.assertEqual(s.invoke(instance_id=h.instance_id,capability_id='sample.configure',arguments=CAPS['sample.configure'][6],request_id='private')['status'],'rejected')
    def test_instance_isolation(self):
        a=Aqualab4teRuntime('a');b=Aqualab4teRuntime('b');old=copy.deepcopy(b.__dict__);ready(a);a.invoke('acquisition.start');a.step(350);self.assertEqual(old,b.__dict__)
    def test_quarantine_and_off_reference(self):
        h=Aqualab4teRuntime()
        for sid,r in h.templates.items():
            if not r['runtime_eligible']:
                with self.assertRaises(ActionRejected):configure(h,sid)
        h=Aqualab4teRuntime();ready(h);h.invoke('thermal.set_temperature',temperature_k=318.15)
        with self.assertRaises(ActionRejected):h.invoke('acquisition.start')
    def test_every_capability_and_schema(self):
        h=Aqualab4teRuntime();seen=set()
        def call(cap,**args):
            result=h.invoke(cap,**args);self.assertEqual(asset_tool.validate_value(result,CAPS[cap][1]),[],cap);seen.add(cap)
        for cap in ['power.set','thermal.set_temperature','lid.set_angle','sample.configure','method.configure','calibration.configure','isotherm.configure']:call(cap,**CAPS[cap][6])
        call('lid.set_angle',angle_rad=0.);call('latch.set_angle',angle_rad=math.pi/2);h.step(900);call('acquisition.start');h.step(900);call('water_activity.measure');call('calibration.verify',reference_aw=.92);call('acquisition.stop');call('latch.set_angle',angle_rad=0.);call('lid.set_angle',angle_rad=1.5);call('sample.unload')
        self.assertEqual(seen,set(CAPS))
        for k,v in h.read('evaluator').items():self.assertEqual(asset_tool.validate_value(v,SLOTS[k][0]),[],k)
        for c in export_aqualab_4te_contract_metadata()['capabilities'].values():self.assertEqual(asset_tool.lint_schema(c['input_schema']),[]);self.assertEqual(asset_tool.lint_schema(c['output_schema']),[])
class FixRoundB(unittest.TestCase):
    """chemlab finding (2026-10-22)."""
    def test_sample_example_reads_the_cited_template_value(self):
        h=Aqualab4teRuntime();ex=CAPS['sample.configure'][6];row=h.templates[ex['substance_id']]
        rec=row['records'][ex['record_index']]
        self.assertEqual((rec['value'],rec['composition']['value']),(row['value'],row['composition']['value']))   # the template's headline point (0.9002)
        h.invoke('power.set',enabled=True);h.invoke('lid.set_angle',angle_rad=math.pi/2);h.invoke('sample.configure',**ex)
        h.invoke('thermal.set_temperature',temperature_k=298.15);h.invoke('lid.set_angle',angle_rad=0.);h.invoke('latch.set_angle',angle_rad=math.pi/2)
        h.invoke('acquisition.start');h.step(600)
        self.assertAlmostEqual(h.invoke('water_activity.measure')['water_activity'],row['value'],delta=.003)
    def test_start_refusal_names_the_cause(self):
        h=Aqualab4teRuntime()
        h.invoke('power.set',enabled=True)
        with self.assertRaises(ActionRejected) as e:h.invoke('acquisition.start')
        self.assertEqual(str(e.exception),'PRECONDITION_FAILED');self.assertIn('no sample cup',e.exception.detail)

class FixRoundH(unittest.TestCase):
    """chemlab fix (2026-10-27): the stored equilibrium criteria of method.configure are readable state."""
    def test_method_criteria_are_readable(self):
        h=Aqualab4teRuntime()
        v=h._values()
        self.assertEqual((v['method.stability_delta'],v['method.consecutive_readings'],v['method.temperature_tolerance_k']),(.0005,1,.5))
        h.invoke('power.set',enabled=True)
        h.invoke('method.configure',mode='custom',stability_delta=.001,temperature_tolerance_k=.2,consecutive_readings=3)
        v=h._values()
        self.assertEqual((v['method.mode'],v['method.stability_delta'],v['method.consecutive_readings'],v['method.temperature_tolerance_k']),('custom',.001,3,.2))
        meta=export_aqualab_4te_contract_metadata()
        for sid in ('method.stability_delta','method.consecutive_readings','method.temperature_tolerance_k'):
            self.assertEqual(meta['state_slots'][sid]['visibility'],'agent')
            self.assertEqual(asset_tool.validate_value(v[sid],meta['state_slots'][sid]['value_schema']),[])


class FixRoundFPower(unittest.TestCase):
    """chemlab fix (2026-10-26): the set points need the instrument switched on (contract precondition power.enabled, added
    with the manual locator); switched off they are refused with PRECONDITION_FAILED and the set point is unchanged."""
    def test_set_points_refused_while_switched_off(self):
        import json as _json
        from pathlib import Path as _Path
        try:
            from asset_runtime.aqualab_4te import Aqualab4teRuntime as _Rt, ActionRejected as _Rej, export_aqualab_4te_contract_metadata as _export
        except ImportError:                                               # (tests run with the project root on the path)
            from scripts.asset_runtime.aqualab_4te import Aqualab4teRuntime as _Rt, ActionRejected as _Rej, export_aqualab_4te_contract_metadata as _export
        _c = _json.loads((_Path(__file__).resolve().parents[1] / 'assets/expansion_batch04/t4_measure/aqualab_4te/asset.contract.json').read_text())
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



class Round5WorldSample(unittest.TestCase):
    """Material world (2026-10-28, 1.3.4): host_load_world_sample - a cup of the host's material model with its own (T, aw) points; the
    reading follows the world aw at the block temperature, the start check uses the data's temperature span (+-1 K), the library path is
    unchanged."""
    def _world(self,pts=((298.15,.9500),(308.15,.9530)),**kw):
        h=Aqualab4teRuntime();h.invoke('power.set',enabled=True);h.invoke('lid.set_angle',angle_rad=math.pi/2)
        a=dict(mass_kg=.004,water_mass_fraction=.9,aw_points=pts,label='glycerol_water',evidence='test');a.update(kw)
        h.host_load_world_sample(**a);return h
    def _close(self,h,t_c):
        h.invoke('thermal.set_temperature',temperature_k=273.15+t_c);h.invoke('lid.set_angle',angle_rad=0.);h.invoke('latch.set_angle',angle_rad=math.pi/2)
    def test_world_reading_follows_world_aw(self):
        h=self._world();self._close(h,25.);h.invoke('acquisition.start');h.step(900)
        r=h.invoke('water_activity.measure');self.assertTrue(r['equilibrated']);self.assertLess(abs(r['water_activity']-.9500),.002)
        self.assertAlmostEqual(ledger(h),0.,14)
    def test_world_interpolates_in_temperature(self):
        h=self._world();self._close(h,30.);h.invoke('acquisition.start');h.step(900)
        self.assertLess(abs(h.invoke('water_activity.measure')['water_activity']-.9515),.002)
    def test_world_start_refused_outside_the_data_span(self):
        h=self._world();self._close(h,40.)
        with self.assertRaises(ActionRejected) as e:h.invoke('acquisition.start')
        self.assertEqual(str(e.exception),'PRECONDITION_FAILED');self.assertIn('outside the temperatures',e.exception.detail)
    def test_world_preconditions_and_atomic(self):
        h=Aqualab4teRuntime();old=copy.deepcopy(h.__dict__)
        with self.assertRaises(ActionRejected):h.host_load_world_sample(.004,.9,[(298.15,.95)])          # lid closed
        self.assertEqual(old,h.__dict__)
        h.invoke('lid.set_angle',angle_rad=math.pi/2);old=copy.deepcopy(h.__dict__)
        for bad in ([],[(298.15,1.2)],[(298.15,0.)]):
            with self.assertRaises(ActionRejected):h.host_load_world_sample(.004,.9,bad)
            self.assertEqual(old,h.__dict__)
        h.host_load_world_sample(.004,.9,[(298.15,.95)])
        with self.assertRaises(ActionRejected):h.host_load_world_sample(.004,.9,[(298.15,.95)])          # a cup is in already
        h.invoke('sample.unload');self.assertIsNone(h.sample)
    def test_library_path_unchanged(self):
        h=Aqualab4teRuntime();ready(h);self.assertNotIn('aw_points',h.sample);h.invoke('acquisition.start');h.step(600)
        self.assertLess(abs(h.invoke('water_activity.measure')['water_activity']-h.sample['reference']['value']),.003)


if __name__=='__main__':unittest.main()
