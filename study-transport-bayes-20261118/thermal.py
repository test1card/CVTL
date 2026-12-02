"""New causal control hooks around the immutable archived numerical plant."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import hashlib,inspect,json,sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'frozen/base/project'))
from tools.virtual_experiment.vtn_v3 import dynamics as d
from tools.virtual_experiment.vtn_campaign import post_models
pilot=d.pilot
CAL=json.loads((HERE/'frozen/base/inputs/calibration.json').read_text())

def nominal_prior():
    mat=d._material();storage=pilot.continued_storage(mat,CAL['mass_kg']['stage2'],CAL['stage2_extra_capacity_j_k'])
    grid=mat.grid_k
    return {'profile':'test_only','owner_source':'approved existing project estimates, not real bench calibration',
      'temperature_K':grid.tolist(),'Cf_J_K':(.972*mat.specific_heat_capacity(grid)).tolist(),
      'C2_J_K':(CAL['mass_kg']['stage2']*storage.specific_heat_capacity(grid)).tolist(),
      'C1_J_K':(CAL['mass_kg']['stage1']*mat.specific_heat_capacity(grid)).tolist(),
      'Hf_J':(.972*mat.specific_enthalpy(grid)).tolist(),
      'H2_J':(CAL['mass_kg']['stage2']*storage.specific_enthalpy(grid)).tolist(),
      'H1_J':(CAL['mass_kg']['stage1']*mat.specific_enthalpy(grid)).tolist(),
      'G_W_K':[float(mat.conductance(float(t))) for t in grid],
      'capacity_scale_sd':.2/np.sqrt(12),'log_contact_sd':np.log(2)/np.sqrt(3),
      'capacity_prior_original':'uniform multiplier[0.9,1.1]; bounded logistic-normal moment approximation',
      'contact_prior_original':'loguniform[0.5,2]','Af_max_m2':1.09e-4,
      'Af_prior_original':'uniform[0,1.09e-4]m2; bounded logistic-normal moment approximation',
      'stage2_area_m2':.000435,'A2_mean':1.,'A2_variance':1/3,
      'A2_prior_original':'uniform[0,2], externally marginalized independent gauge',
      'initial_temperature_sd_K':.02,'temperature_white_sd_K':.002,
      'temperature_aperture_s':.1,'electrical_relative_white_sd':.00070710678,
      'net_prior_mean_W':20.,'net_prior_sd_W':50.,
      'net_process_relative':.8,'net_process_time_s':3600.,
      'model_temperature_diffusion_K2_s':1e-8,'prediction_step_s':1.,
      'approximation':'augmented Gaussian unscented filter; ranges are human prior, not hidden scenario inputs'}

def build_banks():
    banks={}
    for name,seed,count in [('dev',20261118,4),('qualification',20261119,2),('fresh',20261120,8)]:
        rng=np.random.default_rng(seed);rows=[]
        for j in range(count):
            phi={'physics_id':f'{name}-{j:02d}','scenario_id':f'{name}-{j:02d}',
                 'Gc_factor':float(np.exp(rng.uniform(np.log(.5),np.log(2)))),
                 'Hf_scale':float(rng.uniform(.9,1.1)),'H2_scale':float(rng.uniform(.9,1.1)),
                 'A1_factor':float(rng.uniform(0,2)),'A2_factor':float(rng.uniform(0,2)),
                 'Af_m2':float(rng.uniform(0,1.09e-4)),'structure':'nominal','observation':'O0'}
            for model in (['M0'] if name=='dev' else ['M0','M1']):
                for rep in range(2):
                    rows.append({'case_id':f'{name}-{j:02d}-{model}-{rep}',
                      'scenario':dict(phi,model=model,scenario_id=f'{name}-{j:02d}-{model}'),
                      'seed':seed*10+rep,'refined':False})
        banks[name]=rows
    return banks

class Observation:
    apertures=(pilot.APERTURE_S,pilot.IV_APERTURE_S)
    def frame(self,seed,horizon_s):return d.observation_frame(seed,horizon_s)
    def fill(self,obs,temperature,electrical,missing,solution,model,heater,indices):
        pilot.fill_observations(obs,temperature,electrical,missing,solution,model,heater,indices)
        v=np.sqrt(heater*200)*electrical[indices,0];i=np.sqrt(heater/200)*electrical[indices,1]
        obs['voltage_v'][indices]=np.where(missing[indices],np.nan,v)
        obs['current_a'][indices]=np.where(missing[indices],np.nan,i)
    def metadata(self):
        return {'id':'O0-series200','electrical_topology':'series200ohm','voltage_max_V':72.,
                'power_max_W':25.92,'slew_W_s':2.,'zero_power_noise':'deterministic zero in this synthetic model'}

def simulation_engine(manager):
    src=inspect.getsource(d.simulate)
    original='''        request, rate, rate_error = ((model.bridge(virtual_k, port), np.nan, np.nan) if law.active
                                     else law.feedback(obs, start, port))'''
    replacement='''        bridge_request = model.bridge(virtual_k, port) if law.active else 0.
        request, rate, rate_error = manager.command(obs, start, port, bridge_request)'''
    assert src.count(original)==1
    src=src.replace(original,replacement)
    src=src.replace('clipped = pilot.applied_heater(request, 30.)','clipped = min(25.92, max(0., request))')
    src=src.replace('limited = pilot.heater_command(request, previous)','limited = float(np.clip(clipped, max(0., previous-4.), min(25.92, previous+4.)))')
    src=src.replace('(CEILING if request > 30. else 0)','(CEILING if request > 25.92 else 0)')
    anchor='''        previous, last = heater, j
'''
    assert src.count(anchor)==1
    src=src.replace(anchor,anchor+'''        manager.after_tick(obs, end, heater)
        if manager.stop:
            terminal_reason = "observed_steady"
            break
''')
    namespace=dict(vars(d),manager=manager)
    exec(compile(src,'<reviewed-new-control-hooks>','exec'),namespace)
    return namespace['simulate'],hashlib.sha256(src.encode()).hexdigest()

def run_case(case,config,prior,horizon_s=48*3600):
    from controllers import Manager
    manager=Manager(prior,config)
    law=d.resolve_law({'law_id':'U1-base','tail_policy':'natural','reference_mass_kg':10.,
                       'reference_G293_w_k':1.,'modifier':'none'})
    engine,engine_hash=simulation_engine(manager)
    obs,cmd,truth,summary=engine(CAL,case['scenario'],law,case['seed'],
        horizon_s=horizon_s,max_horizon_s=48*3600,model_factory=post_models.PostForwardModel,
        observation_model=Observation(),stop_at_plateau=False,
        numerical_settings=(.5,1e-9,1e-11) if case.get('refined') else (1.,1e-8,1e-10))
    truth['heater_w']=truth['true_heater_w'].copy()
    summary.update(case_id=case['case_id'],physics_id=case['scenario']['physics_id'],seed=case['seed'],
         model=case['scenario']['model'],zero_time_s=manager.zero_time,observer_steady=manager.steady,
         controller_config=config,engine_hash=engine_hash,bayes_checkpoint=manager.estimator.checkpoint(),
         test_only=True,truth_used_for_stop=False)
    estimates={k:np.asarray([row[k] for row in manager.log]) for k in manager.log[0]}
    return obs,cmd,truth,summary,estimates
