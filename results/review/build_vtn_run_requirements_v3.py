"""Generate proposed full-route requirements inputs, never dispatch simulations.

The numbered v3 files supersede the earlier v2 NIGHT proposal for a 300->4K
study. The v2 files are preserved. Primary tail policy is natural; OFF after4K
is an explicitly separate diagnostic, not silently applied to every run.
"""
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
os.environ['MPLBACKEND']='Agg'
sys.dont_write_bytecode=True

import numpy as np
from scipy.stats import qmc

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'tools/virtual_experiment/coupled_cooldown'))
from mass_steady import EqualContacts


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def savecsv(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    files={
        'contract':OUT/'vtn-run-requirements-v3.json',
        'local_laws':OUT/'vtn-v3-local-laws.csv',
        'functional_laws':OUT/'vtn-v3-functional-laws.csv',
        'local_physics':OUT/'vtn-v3-local-physics.csv',
        'wide_physics':OUT/'vtn-v3-wide-physics.csv',
    }
    for p in files.values():
        if p.exists():raise FileExistsError(p)
    intervals=[(150,300),(50,150),(30,50),(20,30),(10,20),(6,10),(4,6)]
    nodes=[300,150,50,30,20,10,6,4]
    local=[]
    for name,m,g in [('U0',1,1),('U1',10,1),('U2',10,20)]:
        base=dict(base_id=name,reference_mass_kg=m,reference_G293_w_k=g,
                  modifier='none',observed_T2_low_k=None,observed_T2_high_k=None,
                  bridge_multiplier=1,energy_transfer_fraction=0,capacity_target='none',tail_policy='natural')
        local.append(dict(law_id=name+'-base',**base))
        for lo,hi in intervals:
            for multiplier in [.5,2]:
                r=dict(base,modifier='local_bridge_bump',observed_T2_low_k=lo,observed_T2_high_k=hi,
                       bridge_multiplier=multiplier)
                local.append(dict(law_id=f'{name}-G{multiplier:g}-{hi}-{lo}',**r))
        for target in ['mid','cold']:
            r=dict(base,modifier='constant_energy_capacity_mix',energy_transfer_fraction=.03,capacity_target=target)
            local.append(dict(law_id=f'{name}-C-{target}',**r))
    assert len(local)==51 and len({r['law_id'] for r in local})==51

    copper=EqualContacts()
    grid=np.geomspace(4,300,20001)
    cp=np.asarray(copper.specific_heat_capacity(grid))
    wc=1/(1+(grid/10)**8);ww=1/(1+(30/grid)**8);wm=1-wc-ww
    w=np.vstack([ww,wm,wc]);assert np.all(w>0)
    z=np.trapezoid(w*cp,grid,axis=1)
    samples=qmc.Sobol(d=11,scramble=True,seed=614001).random_base2(8)
    laws=[]
    for i,s in enumerate(samples):
        energy=10**(4+2*s[0]);fc=.6*s[1];fm=(1-fc)*(.1+.8*s[2]);fw=1-fc-fm
        fractions=np.array([fw,fm,fc]);capacity=energy*np.sum(fractions[:,None]*w*cp/z[:,None],axis=0)
        assert np.all(capacity>0) and math.isclose(np.trapezoid(capacity,grid),energy,rel_tol=1e-12)
        row=dict(law_id=f'F{i:03d}',energy_300_to_4_j=energy,fraction_warm=fw,fraction_mid=fm,fraction_cold=fc,
                 gain_interp='linear_logG_log_observed_T2',tail_policy='natural')
        for temp,v in zip(nodes,s[3:]):row[f'G293_at_T2_{temp}K_w_k']=.05*(2000**v)
        laws.append(row)
    assert len(laws)==256

    local_points=[('N',0,0,0)]
    for axis,name in enumerate(['C','A1','A2']):
        for sign in [-1,1]:
            v=[0,0,0];v[axis]=sign;local_points.append((name+('minus' if sign<0 else 'plus'),*v))
    local_points += [(f'J{i:02d}',*xyz) for i,xyz in enumerate(itertools.product([-1,1],repeat=3),1)]
    phys=[]
    for name,c,a,b in local_points:
        phys.append(dict(scenario_id=name,Gc_factor=1.5**c,A1_factor=1+.25*a,A2_factor=1+.25*b,
                         H2_scale=1,Hf_scale=1,Af_m2=0,screen_model='none',contact_shape='nominal'))
    assert len(phys)==15
    coded=np.array([[math.log(r['Gc_factor'])/math.log(1.5),(r['A1_factor']-1)/.25,
                     (r['A2_factor']-1)/.25] for r in phys])
    X=np.c_[np.ones(15),coded,coded[:,0]*coded[:,1],coded[:,0]*coded[:,2],coded[:,1]*coded[:,2],np.prod(coded,axis=1)]
    assert np.linalg.matrix_rank(X)==8
    wide=[]
    for stage,seed,power in [('N2',614002,6),('N3',614003,5),('HOLDOUT',614004,6)]:
        sample=qmc.Sobol(6,scramble=True,seed=seed).random_base2(power)
        for i,v in enumerate(sample):
            wide.append(dict(stage=stage,scenario_id=f'{stage}-S{i:03d}',Gc_factor=.5*4**v[0],
                             A1_factor=2*v[1],A2_factor=2*v[2],H2_scale=.9+.2*v[3],Hf_scale=.9+.2*v[4],
                             Af_m2=1.09e-4*v[5],contact_shape='nominal',screen_model='none'))
    assert len(wide)==160 and len({(r['stage'],r['scenario_id']) for r in wide})==160

    stages=[
        dict(id='PREFLIGHT',laws=4,physics=2,seeds=1,models=1,numerics=2,max_trajectories=16),
        dict(id='MECHANISM',laws=51,physics=15,seeds=2,models=1,numerics=1,max_trajectories=1530),
        dict(id='N1',laws=288,physics=15,seeds=2,models=1,numerics=1,max_trajectories=8640),
        dict(id='N2',laws=72,physics=64,seeds=4,models=2,numerics=1,max_trajectories=36864),
        dict(id='N3',laws=136,physics=32,seeds=4,models=2,numerics=1,max_trajectories=34816),
        dict(id='DOBS',laws=16,physics=4,seeds=2,models=1,numerics=1,observation_profiles=5,max_trajectories=640),
        dict(id='DSTRUCT',laws=16,physics=4,seeds=2,models=5,numerics=1,max_trajectories=640),
        dict(id='HOLDOUT',laws=16,physics=64,seeds=8,models=2,numerics=1,max_trajectories=16384),
        dict(id='NUMERIC',max_trajectories=256),
    ]
    for s in stages[:-1]:
        assert s['max_trajectories']==math.prod(s.get(k,1) for k in ('laws','physics','seeds','models','numerics','observation_profiles'))
    total=sum(s['max_trajectories'] for s in stages);assert total==99786
    contract={
      'contract_version':'3.0','status':'draft_for_physics_and_GRACE_approval','execution_authorized':False,
      'purpose':'True and instrument-reconstructed Q2 along complete300K to4K trajectory; robust temperature-law design',
      'primary_domain_k':[4,300],'start_all_nodes_k':300,'no_temperature_bin_selection':True,
      'fixture_mass_kg':.972,'initial_horizon_s':43200,'continuation_segment_s':43200,
      'analysis_cuts_s':[9000,43200],'comparison_windows_s':[6,12,24],'primary_window_s':12,
      'window_stride_s':.4,'temperature_sample_period_s':.4,'controller_tick_s':2,
      'power_cap_w':30,'command_increment_cap_w':4,'default_tail_policy':'natural',
      'plateau':{'duration_s':600,'abs_slope_k_min':.001,'range_k':.010,'abs_mean_balance_w':.005,
                 'physical_nodes':['stage1','stage2','fixture'],'full_nodes':'all active,including vtn and hidden',
                 'diagnostic_slope_mode':'linear regression of trueT over common600s; not instantaneous derivative'},
      'functions':{
        'capacity':'Cv=E*sum_b f_b*w_b(Tv)*cpCu(Tv)/Z_b; Z_b=integral4..300 w_b*cpCu dT; ww=1/(1+(30/Tv)^8),wc=1/(1+(Tv/10)^8),wm=1-ww-wc',
        'enthalpy':'Hv(Tv)=integral2.8..Tv Cv(T)dT,positive Cv,monotone inversion. H300-H4=E. No state reset on gain changes',
        'bridge':'qv=G293(T2_observed_held)/G0(293)*integralTf_observed_held..Tv G0(u)du',
        'capacity_energy_j_range':[1e4,1e6],'cold_fraction_range':[0,.6],
        'gain_knots_T2_k':nodes,'gain_range_w_k':[.05,100],
        'interpolation':'piecewise linear(logG,logT2); constant endpoint gain between2.8and4; out-of-domain observed sample never silently clamped',
        'virtual_integration':'continuous dHv/dt=-qv with last delivered port values held. Request sampled only at ticks; separate continuous-flow and held-request ledgers',
        'local_bridge_modifier':'exp(log(f)*b(logT2)),f=.5or2; b=0outside interval,1on middle80%,cosine ramps on outer10%',
        'local_capacity_modifier':'Cnew=.97Cbase+.03Ebase*w_target*cpCu/Z_target; targetmid/cold; energy preserved',
      },
      'stages':stages,'maximum_initial_trajectories':total,'budget_excludes':'continuation segments,new optional physics approval blocks and retries',
      'first_nominal_mechanism_runs':102,'first_nominal_global_runs':576,
      'seeds':{'MECHANISM_N1':[6201,6202],'N2':[6301,6302,6303,6304],
               'N3':[6401,6402,6403,6404],'HOLDOUT':list(range(6501,6509)),'DOBS_DSTRUCT':[6601,6602]},
      'scenario_physics':'true factors are evaluator-private; common fixed theta_hat remains estimator/controller input',
      'observation_profiles':['O0','ideal','temperature_scales_div4','timing_improved','electrical_scales_div4'],
      'DSTRUCT_models':['contact_cold_half','contact_cold_double','Cadd_plus20pct','stage1_stage2_radiation','warm_map_secant30_50'],
      'D_scenarios':[
          {'id':'D0','Gc_factor':1,'A1_factor':1,'A2_factor':1},
          {'id':'D1','Gc_factor':2/3,'A1_factor':1,'A2_factor':1},
          {'id':'D2','Gc_factor':1,'A1_factor':1,'A2_factor':1.25},
          {'id':'D3','Gc_factor':1.5,'A1_factor':1.25,'A2_factor':.75}],
      'primary_metric':'true-vs-observed window curve at own interval; observed and true temperature coordinates retained',
      'ranking':'nondominated sorting on missing_temperature_extent,paired temperature-weighted errors,temperature span,time4K and heater energy; deterministic crowding and law_hash ties; see prose for missingness and complete-block rules',
      'numerical_acceptance':{'window_Q2_abs_change_w':.0005,'state_temperature_change_k':.0001,
                              'crossing_time_change_s':2,'analytic_energy_relative':1e-6,
                              'float_quantization_Q2_budget_w':.00005,
                              'solver':'Radau or validated equivalent; command/observation/aperture event boundaries split explicitly'},
      'immutable_paths_required':['config.snapshot.json','law.json','theta_estimator.json','provenance.json',
                                  'observations.npz','commands.npz','controller.npz',
                                  'truth-private/states.npz','truth-private/window_reference.npz','truth-private/theta_true.json',
                                  'derived/windows-estimated.npz','derived/windows-comparison.npz',
                                  'events.ndjson','summary.json','checksums.sha256'],
      'observation_contract':{'long_arrays':'one row per actual channel acquisition,explicit channel+sample_id and missing rows',
                              'fields':['sample_id','channel_id','quantity','value','unit','measurement_start_s','measurement_end_s',
                                        'read_start_s','read_end_s','delivery_s','valid','reason_code'],
                              'energy':'two declared branches or explicit lumped-source approximation; never pretend one equivalent UI pair is two branch measurements'},
      'window_fields':[
          'window_id','begin_s','end_s','duration_s','delivery_s','quality_valid','quality_reason_bits',
          'Q2_est_w','qc_est_w','Q2_lower_w','Q2_upper_w','qc_lower_w','qc_upper_w',
          'heater_observed_energy_j','delta_Hstage2_est_j','delta_Hfixture_est_j','fixture_bg_est_energy_j','stage2_delta_bg_est_energy_j',
          'stage1_observed_mean_k','stage2_observed_mean_k','fixture_observed_mean_k',
          'stage1_observed_min_k','stage1_observed_max_k','stage2_observed_min_k','stage2_observed_max_k','fixture_observed_min_k','fixture_observed_max_k',
          'stage1_true_mean_k','stage2_true_mean_k','fixture_true_mean_k',
          'stage1_true_min_k','stage1_true_max_k','stage2_true_min_k','stage2_true_max_k','fixture_true_min_k','fixture_true_max_k',
          'Q2_true_window_w','qc_true_window_w','true_heater_energy_j','true_stage2_delta_bg_energy_j','true_fixture_bg_energy_j',
          'virtual_mean_k','virtual_energy_begin_j','virtual_energy_end_j',
          'original_map_fraction','map_extension_codes','inside_material_domain','command_transition_count',
          'temperature_aperture_valid','electrical_aperture_valid','max_temperature_age_s','max_electrical_age_s',
          'error_Q2_w','error_qc_w','temperature_coordinate_error_k'],
      'public_private_separation':'estimated window schema contains only estimated/observed fields; comparison table joins truth after estimate hash sealed',
      'json_missing':'null plus reason only for undefined values; never NaN/Infinity/placeholder. NPZ NaN requires valid mask and reason.',
      'supersedes_proposals':['vtn-night-v2-plan.json','vtn-night-v2-local-ablations.csv','vtn-night-v2-functional-laws.csv'],
      'changes_from_v2':['full-route explicit300->4','split300->50at150','51instead45mechanistic laws','8instead6gainknots,11-Dglobaldesign',
                         'natural primary tail;OFF diagnostic only','separate observation and structural stress blocks','observedX mandatory'],
      'verification_scope':'design schema,energy normalization,positivity and counts only; no physics run or server benchmark performed',
      'script_sha256':sha(Path(__file__)),
    }
    savecsv(files['local_laws'],local);savecsv(files['functional_laws'],laws)
    savecsv(files['local_physics'],phys);savecsv(files['wide_physics'],wide)
    contract['generated_files_sha256']={p.name:sha(p) for k,p in files.items() if k!='contract'}
    contract['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'AGENTS.md',ROOT/'TZ.md',ROOT/'GOAL.md',
                ROOT/'.local/GRACE-VTN-METHOD-AUDIT/public/fixed/calibration.json',
                ROOT/'tools/virtual_experiment/coupled_cooldown/protocol_pilot.py',ROOT/'data/materials/nist.csv']}
    with files['contract'].open('x') as f:json.dump(contract,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'maximum_initial_trajectories':total,'mechanistic_laws':len(local),'functional_laws':len(laws),
                     'gain_knots':nodes,'local_physics':len(phys),'wide_physics':len(wide),
                     'local_factorial_rank':int(np.linalg.matrix_rank(X)),'files':[str(p) for p in files.values()]},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
