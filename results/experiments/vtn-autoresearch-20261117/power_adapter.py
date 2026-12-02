"""Isolated 40–80 W series-source experiment over the immutable N2 engine."""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
os.environ['PYTHONHASHSEED']='6301'
import argparse,copy,csv,difflib,hashlib,importlib.util,inspect,json,platform,sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import scipy

HERE=Path(__file__).resolve().parent
LOCAL_BASE=HERE.parents[2]/'.local/output/vtn-v3-analysis-20261115/n2-reproducibility'
BASE=Path(os.environ.get('CVTL_POWER_BASE',str(HERE/'base' if (HERE/'base').exists() else LOCAL_BASE))).resolve()
sys.path.insert(0,str(BASE/'project'))
from tools.virtual_experiment.vtn_campaign import compact,laws,n1,post_models
from tools.virtual_experiment.vtn_v3 import dynamics,run,windows

adapter_path=HERE/'snodgrass_adapter.py'
if not adapter_path.exists():adapter_path=HERE.parents[2]/'.local/experiments/vtn-snodgrass-20261116/run_series.py'
_spec=importlib.util.spec_from_file_location('published_vtn_adapter',adapter_path)
published=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=published;_spec.loader.exec_module(published)
CAPS=(40.,50.,60.,70.,80.)
HORIZON=36*3600
SELECT_PORT=dynamics.select_port
BASE_PROFILE=copy.deepcopy(run.PROFILE)
LAST_TRANSFORM={}

def readrows(p):
    with p.open() as f:return list(csv.DictReader(f))
def save_json(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    run.pilot.json_file(p,value)

@dataclass(frozen=True)
class SeriesSource:
    cap_w:float
    total_r_ohm:float=80.
    voltage_limit_per_channel_v:float=40.
    current_limit_a:float=1.
    def limit(self,request):
        if not np.isfinite(request):raise ValueError('Nonfinite requested power')
        maximum=min(self.cap_w,(2*self.voltage_limit_per_channel_v)**2/self.total_r_ohm,
                    self.current_limit_a**2*self.total_r_ohm)
        return min(max(0.,float(request)),maximum)
    def channels(self,power):
        power=np.asarray(power)
        if np.any(power < -1e-12):raise ValueError('Negative resistor heating')
        current=np.sqrt(np.maximum(power,0.)/self.total_r_ohm)
        voltage=current*self.total_r_ohm/2
        return {'channel_a_voltage_v':voltage,'channel_b_voltage_v':-voltage,
                'channel_a_current_a':current,'channel_b_current_a':-current,
                'force_pair_current_a':current,'total_heater_voltage_v':2*voltage}

class SeriesObservation(post_models.ObservationModel):
    """Hold old O0 error multipliers fixed; change actual electrical R to series80ohm."""
    def fill(self,obs,temperature,electrical,missing,solution,model,heater,indices):
        super().fill(obs,temperature,electrical,missing,solution,model,heater,indices)
        voltage=np.sqrt(heater*80.)*electrical[indices,0]
        current=np.sqrt(heater/80.)*electrical[indices,1]
        voltage[missing[indices]]=np.nan;current[missing[indices]]=np.nan
        obs['voltage_v'][indices]=voltage;obs['current_a'][indices]=current
    def metadata(self):
        return dict(super().metadata(),sense='aggregate_of_two_series_kelvin_heater_drops',
                    resistance_endpoints_ohm=[80.,80.],electrical_topology='two_series_voltage_SMUs',
                    channel_noise_correlation='shared aggregate O0 multipliers, deliberate fixed metrology for power-effect comparison',
                    lead_losses_in_forward_model=False)

def resolve(law,*,refined=False):
    if law['law_id']=='S14-10kg':return published.resolve(law,refined=refined)
    if law['law_id']=='F174-equal-energy':
        copper=post_models.resolve_law(copper_row(),refined=refined)
        energy=float(np.interp(300,copper.temperature_k,copper.enthalpy_j)-np.interp(4,copper.temperature_k,copper.enthalpy_j))
        copyrow=dict(law,energy_300_to_4_j=energy)
        candidate=post_models.resolve_law(copyrow,refined=refined)
        integral=float(np.interp(300,candidate.temperature_k,candidate.enthalpy_j)-np.interp(4,candidate.temperature_k,candidate.enthalpy_j))
        if abs(integral-energy)>1e-6:raise ValueError('Equal-energy condition failed')
        return candidate
    return post_models.resolve_law(law,refined=refined)

def copper_row():
    return next(r for r in readrows(BASE/'inputs/vtn-v3-local-laws.csv') if r['law_id']=='U1-base')

def controller_port(obs,tick,law,last_id):
    if isinstance(law,published.SnodgrassLaw):return SELECT_PORT(obs,tick,law.sample_rule,last_id)
    return SELECT_PORT(obs,tick,law,last_id)

def engine(source,*,legacy=False,stop_tail=True):
    """Guarded, recorded functional copy: never edit the archived module or globals."""
    global LAST_TRANSFORM
    old=inspect.getsource(dynamics.simulate);new=old
    replacements=[('def simulate(', 'def isolated_simulate(')]
    if not legacy:
        replacements += [
          ('        clipped = pilot.applied_heater(request, 30.)\n        limited = pilot.heater_command(request, previous)\n        heater = limited',
           '        clipped = SOURCE.limit(request)\n        limited = clipped\n        heater = limited'),
          ('                  | (NEGATIVE if request < 0. else 0) | (CEILING if request > 30. else 0)\n                  | (SLEW if abs(clipped - previous) > 4. else 0))',
           '                  | (NEGATIVE if request < 0. else 0) | (CEILING if request > clipped + 1e-12 else 0))')]
    if stop_tail:
        replacements += [('    transitions = last = 0','    transitions = last = 0\n    first_four_tick = None'),
          ('        if len(history) == history.maxlen:',
           '        if first_four_tick is None and truth["stage2_k"][j] <= 4.:\n            first_four_tick = end\n        if first_four_tick is not None and end >= first_four_tick + 24.:\n            terminal_reason = "target4_tail"\n            break\n\n        if len(history) == history.maxlen:')]
    for before,after in replacements:
        if new.count(before)!=1:raise ValueError('Unexpected source block: '+before[:70])
        new=new.replace(before,after,1)
    namespace=dict(dynamics.__dict__,SOURCE=source,select_port=controller_port)
    exec(compile(new,str(HERE/'generated_engine.py'),'exec'),namespace)
    LAST_TRANSFORM={'base_simulate_sha256':hashlib.sha256(old.encode()).hexdigest(),
        'generated_simulate_sha256':hashlib.sha256(new.encode()).hexdigest(),'replacement_count':len(replacements),
        'diff':''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='immutableN2.simulate',tofile='isolated.simulate'))}
    return namespace['isolated_simulate']

def simulate(calibration,scenario,law,seed,*,horizon_s,refined=False):
    source=SeriesSource(float(scenario['source_cap_w']))
    fun=engine(source)
    obs,cmd,truth,summary=fun(calibration,scenario,law,seed,horizon_s=horizon_s,refined=refined,
        model_factory=post_models.PostForwardModel,observation_model=SeriesObservation('O0'),
        stop_at_plateau=False,max_horizon_s=HORIZON,
        numerical_settings=(.5,1e-9,1e-11) if refined else (1.,1e-8,1e-10))
    cmd.update(source.channels(cmd['applied_w']))
    for key,value in source.channels(truth['true_heater_w']).items():truth[key]=value
    # Aggregate existing observation fields preserve the nominal estimator API.
    obs['channel_a_voltage_v']=obs['voltage_v']/2;obs['channel_b_voltage_v']=-obs['voltage_v']/2
    obs['channel_a_current_a']=obs['current_a'].copy();obs['channel_b_current_a']=-obs['current_a']
    summary['electrical_topology']='two_series_voltage_SMUs'
    summary['power_sweep_source']={'cap_w':source.cap_w,'step_cap_w':None,'total_R_ohm':80.,
        'channel_V_limit':40.,'channel_I_limit':1.,'lead_loss_forward_W':0.,'source_type':'nominal_Keithley2604B_DC_boundary',
        'heater_pair':'hypothetical 2x40ohm, >=50W each; not purchased','control_uses_truth':False}
    summary['engine_transformation']=LAST_TRANSFORM
    return obs,cmd,truth,summary

def design():
    copper=copper_row()
    custom=next(r for r in readrows(BASE/'vtn-v3-functional-laws.csv') if r['law_id']=='F174')
    equal=dict(custom,law_id='F174-equal-energy',energy_300_to_4_j=803369.3895976635)
    s14={'law_id':'S14-10kg','virtual_mass_kg':10.,'baseline':copper,'tail_policy':'natural'}
    laws_=[copper,custom,equal,s14]
    physics=[r for r in readrows(BASE/'N2.csv') if r['scenario_id'] in ('N2-S000','N2-S003')]
    if [r['scenario_id'] for r in physics]!=['N2-S000','N2-S003']:raise ValueError('Physical cases changed')
    jobs=[]
    for row in physics:
        for cap in CAPS:
            for law in laws_:
                scenario=dict(row,physics_id=row['scenario_id'],scenario_id=row['scenario_id']+'-M0-O0-nominal',model='M0',observation='O0',structure='nominal',source_cap_w=cap)
                jobs.append({'run_id':f'P{int(cap)}-{row["scenario_id"]}-{law["law_id"]}-6301-base','law':law,'scenario_private':scenario,'seed':6301,'refined':False,'plot':False})
        scenario=dict(row,physics_id=row['scenario_id'],scenario_id=row['scenario_id']+'-M0-O0-nominal',model='M0',observation='O0',structure='nominal',source_cap_w=80.)
        jobs.append({'run_id':f'P80-{row["scenario_id"]}-free-6301-base','law':{'law_id':'F','tail_policy':'natural'},'scenario_private':scenario,'seed':6301,'refined':False,'plot':False})
    for law,cap in [('U1-base',80),('F174-equal-energy',80),('S14-10kg',80),('F174',40)]:
        base=next(j for j in jobs if j['scenario_private']['physics_id']=='N2-S003' and j['law']['law_id']==law and j['scenario_private']['source_cap_w']==cap)
        jobs.append(dict(base,run_id=base['run_id'].replace('-base','-fine'),refined=True))
    assert len(jobs)==46 and len({j['run_id'] for j in jobs})==46
    return jobs

def execute(output,calibration,calibration_sha,job,horizon,series_sha):
    run.PROFILE=copy.deepcopy(BASE_PROFILE)
    run.PROFILE.update(power_cap_w=float(job['scenario_private']['source_cap_w']),step_cap_w=None,
        electrical_topology='two_series_voltage_SMUs',tail_policy='first_true4K_plus24s_or36h',
        source_voltage_limit_per_channel_v=40.,source_current_limit_a=1.)
    run.PROFILE['electrical_error']['heat_resistance_ohm_at_4_300_k']=[80.,80.]
    return run.archive_run(output,calibration,calibration_sha,job,horizon,series_sha,
        resolve=resolve,simulate_run=simulate,window_writer=compact.write_windows,selection_metrics=n1.metrics_for_selection)

def audit_runs(output):
    manifest=json.loads((output/'series-manifest.json').read_text());rows=[]
    for job in manifest['jobs']:
        p=output/'runs'/job['run_id'];summary=run.read_json(p/'summary.json')
        with np.load(p/'commands.npz') as z:c={k:z[k] for k in z.files}
        cap=float(job['scenario_private']['source_cap_w']);power=c['applied_w']
        channelpower=c['channel_a_voltage_v']*c['channel_a_current_a']+c['channel_b_voltage_v']*c['channel_b_current_a']
        tests={'nonnegative':bool(np.all(power>=0)), 'cap':bool(np.all(power<=cap+1e-10)),
               'voltage':bool(np.all(abs(c['channel_a_voltage_v'])<=40+1e-10) and np.all(abs(c['channel_b_voltage_v'])<=40+1e-10)),
               'current':bool(np.all(abs(c['channel_a_current_a'])<=1+1e-12)),
               'energy_mapping':bool(np.allclose(channelpower,power,rtol=0,atol=1e-10)),
               'no_slew_rule':bool(np.allclose(power,np.clip(c['request_w'],0,cap),rtol=0,atol=1e-12)),
               'no_slew_bits':bool(np.all((c['reason_bits']&dynamics.SLEW)==0)),
               'metadata':summary['power_sweep_source']['step_cap_w'] is None and summary['electrical_topology']=='two_series_voltage_SMUs'}
        if summary['target4_reached'] and manifest['stage']!='smoke':tests['tail24']=summary['stop_time_s']-summary['crossings_s']['4']>=24-1e-8
        row={'run_id':job['run_id'],'passed':all(tests.values()),'tests':tests,'peak_power_w':float(power.max()),
             'max_step_w':float(np.max(abs(np.diff(np.r_[0.,power])))),'energy_residual_max_j':float(max(abs(v) for v in summary['energy_check_j']))}
        if not row['passed']:raise ValueError(row)
        rows.append(row)
    result={'passed':all(r['passed'] for r in rows),'runs':rows,'manifest_sha256':run.digest(output/'series-manifest.json')}
    save_json(output/'source-audit.json',result);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('smoke','main','audit'));ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=64);args=ap.parse_args()
    if args.stage=='audit':audit_runs(args.output);return 0
    if not 1<=args.workers<=64:raise ValueError('Worker bound')
    jobs=design();horizon=HORIZON
    if args.stage=='smoke':
        jobs=[j for j in jobs if not j['refined'] and j['law']['law_id'] in ('U1-base','S14-10kg') and j['scenario_private']['physics_id']=='N2-S003' and j['scenario_private']['source_cap_w']==80]
        horizon=120
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True);(output/'runs').mkdir(exist_ok=True)
    calfile=BASE/'inputs/calibration.json';cal=run.read_json(calfile)
    manifest={'schema':'cvtl-isolated-power-sweep-1','stage':args.stage,'profile':'test_only','hardware_enabled':False,
      'jobs':jobs,'horizon_s':horizon,'source_setup':{'nominal_series_heater_r_ohm':80,'per_channel_V':40,'per_channel_A':1,'slew_limit':None,'lead_losses':0},
      'identity':{'script_sha256':run.digest(Path(__file__)),'protocol_sha256':run.digest(HERE/'PROTOCOL.md'),
        'adapter_sha256':run.digest(adapter_path),'base_dynamics_sha256':run.digest(Path(dynamics.__file__)),
        'calibration_sha256':run.digest(calfile),'N2_sha256':run.digest(BASE/'N2.csv'),
        'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'hostname':platform.node()}}
    series_sha=run.lock_manifest(output,manifest)
    code=run.run_queue(output,jobs,cal,run.digest(calfile),horizon,series_sha,args.workers,run.GIB,
                       execute=execute,publish=n1.publish)
    if code==0:audit_runs(output)
    return code

if __name__=='__main__':raise SystemExit(main())
