"""Iteration-2 algebraic P0/A. No simulation, fitting, or actuator interface."""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
import traceback
import numpy as np
sys.dont_write_bytecode=True

GRID=np.geomspace(300.,4.,3201)
DURATIONS=(2,4,6,8,12,24,48,96,192,384)
SETTINGS={'status':'diagnostic','owner_approval':None,'scope':'window_selection_only',
          'gamma_D':1.05,'durations_s':list(DURATIONS),'max_gap_s':.8,
          'min_distinct_samples':3,'profile_population':'8 development copper runs',
          'profile_common_count':8,'metric_version':'iter2-observed-span-v1'}
VARIANTS=('nominal','parameter_Hf','parameter_H2_colocated','parameter_Bf',
          'parameter_B2','parameters_joint_colocated','state_Hf','state_H2_total',
          'flux_Bf','flux_B2','states_flux_joint','states_flux_energy_joint')
W=None;CAL=None;COPPER=None;STORAGE=None;SOURCE=None

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def js(p):return json.loads(Path(p).read_text())

def atomic_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial')
    with tmp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)

def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def save_arrays(p,a):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**a);f.flush();os.fsync(f.fileno())
    tmp.replace(p)

def write_csv(p,rows):
    if not rows:raise ValueError('Empty report')
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(p)

def initialize(source):
    global W,CAL,COPPER,STORAGE,SOURCE
    SOURCE=Path(source).resolve()
    sys.path.insert(0,str(SOURCE/'base/project'))
    from tools.virtual_experiment.vtn_v3 import windows
    W=windows;CAL=js(SOURCE/'base/inputs/calibration.json')
    if CAL['profile']!='test_only':raise ValueError('Only offline test_only calibration')
    COPPER=W.pilot.EqualContacts()
    STORAGE=W.pilot.continued_storage(COPPER,CAL['mass_kg']['stage2'],CAL['stage2_extra_capacity_j_k'])

def traces(obs):
    t=W._grid(obs['time_s'])
    result={node:W._Trace.from_samples(t,obs[node+'_k'],obs['temperature_delivery_s'],obs[node+'_valid']) for node in W.NODES}
    u,i=obs['voltage_v'],obs['current_a']
    result['electrical']=W._Trace.from_samples(t,u*i,obs['iv_delivery_s'],obs['iv_valid']&(u>=0)&(i>=0))
    return t,result

def estimate_one(t,tr,seconds):
    ticks=round(seconds/.4)
    end=np.arange(ticks,len(t),dtype=np.int64);begin=t[end-ticks];stop=t[end]
    measured={node:tr[node].stats(begin,stop,thermal=(node!='stage1')) for node in W.NODES}
    stats={node:a[0] for node,a in measured.items()}
    electrical,er=tr['electrical'].stats(begin,stop)
    reason=np.bitwise_or.reduce([a[1] for a in measured.values()]).astype(np.uint16)|(er.astype(np.uint16)<<4)
    balance=W._balances(stats,electrical,COPPER,STORAGE,CAL,begin,stop)
    bad=~np.isfinite(balance['delta_Hstage2_est_j'])|~np.isfinite(balance['delta_Hfixture_est_j'])
    reason[(reason&15==0)&bad]|=256
    valid=(reason==0)&np.isfinite(balance['Q2_est_w'])
    out={'end_tick':end,'duration_tick':np.full(len(end),ticks,np.int32),'begin_s':begin,'end_s':stop,
         'duration_s':stop-begin,'quality_valid':valid,'quality_reason_bits':reason,
         'coordinate_K':stats['stage2']['mean'],'span_K':stats['stage2']['max']-stats['stage2']['min'],
         'observed_min_K':stats['stage2']['min'],'observed_max_K':stats['stage2']['max'],
         'fixture_radiation_unit_J':stats['fixture']['radiation']}
    for k in ['Q2_est_w','heater_observed_energy_j','delta_Hstage2_est_j','delta_Hfixture_est_j','stage2_delta_bg_est_energy_j','fixture_bg_est_energy_j']:
        out[k]=np.where(valid,balance[k],np.nan) if k=='Q2_est_w' else balance[k]
    return out

def curve_map(x,t,valid,lower,upper,values,*,maxgap=12.):
    """Read-only port of night.py:112-135 with explicit observed or legacy bounds."""
    valid=np.asarray(valid,bool)&np.isfinite(x)&np.isfinite(values).all(axis=0)
    bad=np.cumsum(~valid);last=None;lowest=float('inf')
    out=np.full((len(values),len(GRID)),np.nan);span=np.full(len(GRID),np.nan)
    for j in range(len(x)):
        if not valid[j] or x[j]>=lowest:continue
        if last is not None:
            old=last
            if t[j]-t[old]<=maxgap+1e-8 and bad[j]==bad[old]:
                a=np.searchsorted(-GRID,-x[old],side='left')
                b=np.searchsorted(-GRID,-x[j],side='right')
                if b>a:
                    for v in range(len(values)):
                        out[v,a:b]=np.interp(GRID[a:b],[x[j],x[old]],[values[v,j],values[v,old]])
                    span[a:b]=np.max(upper[old:j+1])-np.min(lower[old:j+1])
        last=j;lowest=x[j]
    return out,span

def truth_curve(truth):
    rt=truth['stage2_k'];record=np.minimum.accumulate(rt)
    ids=np.r_[True,np.diff(record)<0]
    tm=np.interp(GRID,rt[ids][::-1],truth['time_s'][ids][::-1],left=np.nan,right=np.nan)
    return np.interp(tm,truth['time_s'],truth['cooling_w'])

def profile_at(profile,x):
    # Both bracket grid nodes must be supported; never bridge missing grid cells.
    gx=profile['temperature_K'][::-1];gy=profile['Dref_K'][::-1]
    hi=np.searchsorted(gx,x,side='left');lo=np.maximum(hi-1,0);hi=np.minimum(hi,len(gx)-1)
    inside=(x>=gx[0])&(x<=gx[-1])&np.isfinite(gy[lo])&np.isfinite(gy[hi])
    val=np.interp(x,gx,np.nan_to_num(gy,nan=0.))
    return np.where(inside,val,np.nan)

def select_windows(obs,profile,base=None):
    t,tr=traces(obs);chosen=None
    for seconds in DURATIONS:
        tab=base if seconds==12 and base is not None else estimate_one(t,tr,seconds)
        if chosen is None:
            chosen={k:np.full(len(t),False if v.dtype==bool else 0 if np.issubdtype(v.dtype,np.integer) else np.nan,dtype=v.dtype) for k,v in tab.items()}
        width=profile_at(profile,tab['coordinate_K'])
        valid=tab['quality_valid']&np.isfinite(width)&(tab['span_K']<=SETTINGS['gamma_D']*width)
        pos=tab['end_tick'][valid]
        for k,v in tab.items():chosen[k][pos]=v[valid]
    chosen['end_tick']=np.arange(len(t),dtype=np.int64)
    chosen['end_s']=t.copy()
    chosen['quality_valid'] &= chosen['duration_tick']>0
    return chosen

def expected_files(folder):
    records={}
    for line in (folder/'checksums.sha256').read_text().splitlines():
        h,rel=line.split(maxsplit=1);records[rel.lstrip('*')]=h
    return records

def load_checked(folder,rel,record):
    p=folder/rel;before=sha(p)
    expected=expected_files(folder).get(rel)
    if expected and before!=expected:raise ValueError('Source checksum mismatch '+rel)
    record[rel]={'sha256':before,'size_bytes':p.stat().st_size}
    return arrays(p) if p.suffix=='.npz' else js(p)

def reference_parity(base,folder,record):
    support=load_checked(folder,'derived/coordinate-support.npz',record)
    if len(base['Q2_est_w'])!=len(support['Q_est_W']):raise ValueError('Reference length')
    expected_valid=support['quality_valid']
    assert np.array_equal(base['quality_valid'],expected_valid),'reference mask'
    delta=np.max(np.abs(base['Q2_est_w'][expected_valid]-support['Q_est_W'][expected_valid]),initial=0.)
    if delta>1e-9:raise ValueError(f'reference Q delta {delta}')
    return support,float(delta)

def inventory(source,out):
    rows=[]
    for group,sub in [('development','runs'),('confirmation','confirmation/runs')]:
        for p in sorted((source/'campaign'/sub).glob('*/summary.json')):
            ss=js(p);folder=p.parent
            needed=['observations.npz','theta_estimator.json','checksums.sha256','derived/coordinate-support.npz','derived/eQ-curve.npz','truth-private/states.npz','truth-private/theta_true.json']
            missing=[f for f in needed if not (folder/f).is_file()]
            rows.append({'run_id':folder.name,'relative_path':str(folder.relative_to(source)),
                         'group':group,'program':folder.name.split('-N2-',1)[0] if group=='development' else folder.name.split('-NIGHT-TEST-',1)[0],
                         'physics':ss['theta_true_id'],'seed':ss['seed'],'refined':bool(ss['refined']),
                         'ready':not missing,'missing':missing,'summary_sha256':sha(p)})
    atomic_json(out/'input_manifest.json',{'status':'inventory_in_progress','runs':rows})
    if len(rows)!=536:raise ValueError(f'Expected 536 archives; found {len(rows)}')
    if any(not r['ready'] for r in rows):raise ValueError('Missing inputs; see archive inventory')
    code={str(p.relative_to(source)):sha(p) for p in [source/'night.py',source/'ideal_adapter.py',source/'base/inputs/calibration.json',source/'source-hashes.json']}
    if code['night.py']!='d2cd42bf5d28a0011bd4b2f68e25120618499bc4078fb7dfbb214cbd4135fbf9':raise ValueError('Unreviewed night reference')
    for rel,h in js(source/'source-hashes.json').items():
        # Old payload has a flat mapping of relative sources, not scientific data.
        if isinstance(h,str) and len(h)==64:
            if not (source/rel).is_file() or sha(source/rel)!=h:raise ValueError('Frozen source changed or missing '+rel)
    manifest={'status':'diagnostic','source_root':str(source),'runs':rows,'source_code_sha256':code,'data_role':'development_for_iteration2'}
    atomic_json(out/'input_manifest.json',manifest)
    atomic_json(out/'metric-contract.json',{'settings':SETTINGS,'estimate':'(E_UI+Bf+B2-Hf-H2)/L',
       'total_true_H2':'Delta(stage2_enthalpy_j)+Delta(hidden_enthalpy_j) when hidden exists',
       'fixture_radiation_unit_J':'J/m^2; multiply by area in m^2',
       'parameter_oracle_residual_W':'q(state/flux oracle)-q(parameter at observed state); includes observation/state uncertainty, not parameter estimation error',
       'reference_metric':'legacy eQ observed coordinate vs true first passage',
       'new_metric':'same eQ truth convention; observed union span, varying trailing windows',
       'delayed_stages':['B1','B2','search','A.3'],'physics_acceptance':False})
    atomic_json(out/'access-contract.json',{'nominal_inputs':['observations','frozen calibration'],
       'selection_truth_access':False,'oracle_variants':list(VARIANTS),
       'state_variants':['state_Hf','state_H2_total'],
       'flux_oracle_variants':['flux_Bf','flux_B2'],
       'joint_state_flux_variants':['states_flux_joint','states_flux_energy_joint'],
       'parameter_variants':['parameter_Hf','parameter_H2_colocated','parameter_Bf','parameter_B2','parameters_joint_colocated'],
       'parameter_oracle_meaning':'true coefficients at noisy observed states; not exact realised enthalpy or flux',
       'flux_oracle_meaning':'integrated true flux ledger; uses true thermal history and can be close to parameter-only correction if thermal-state error is small',
       'parameter_H2_colocated':'true H2 multiplier on nominal total co-located storage; not hidden-state identification',
       'target_Q_access':'external scoring only','contact_effect':'zero by construction of total boundary',
       'unused_parameters':['Gc_factor (cancels in total boundary)','A1_factor (not directly in this energy boundary)']})
    write_csv(out/'source-ledger.csv',[{'parameter':k,'source':v,'status':'frozen_nominal'} for k,v in [
       ('fixture_mass','FIXTURE_KG=0.972 in frozen windows.pilot'),('H2','continued_storage and calibration.mass_kg.stage2'),
       ('B2','calibration.cases.loaded.stage2_area_m2'),('Bf','nominal zero in frozen windows._balances'),('reference','root night.py:112-135 pure read-only port')]])
    return manifest

def freeze_profile(source,out,rows):
    path=out/'resolution-profile.npz'
    if path.exists():return arrays(path)
    curves=[];ids=[]
    for row in rows:
        if row['group']!='development' or row['program']!='copper':continue
        obs=arrays(source/row['relative_path']/'observations.npz');t,tr=traces(obs);a=estimate_one(t,tr,12)
        p,_=curve_map(a['coordinate_K'],a['end_s'],a['quality_valid'],a['observed_min_K'],a['observed_max_K'],a['span_K'][None,:])
        curves.append(p[0]);ids.append(row['run_id'])
    if len(ids)!=8:raise ValueError('Profile requires all 8 development copper runs')
    stack=np.array(curves);valid=np.isfinite(stack).all(axis=0);d=np.full(len(GRID),np.nan)
    d[valid]=np.median(stack[:,valid],axis=0)
    profile={'temperature_K':GRID,'Dref_K':d,'support':valid,'count':np.isfinite(stack).sum(axis=0),
             'source_runs':np.asarray(ids),'settings_json':np.asarray(json.dumps(SETTINGS,sort_keys=True))}
    save_arrays(path,profile)
    return profile

def oracle_values(chosen,tr,theta):
    """Only explicit diagnostics get true nuisance parameters and state ledgers."""
    e=chosen['end_tick'];a=e-chosen['duration_tick'];L=chosen['duration_s']
    a=np.maximum(a,0)
    def difference(k):return tr[k][e]-tr[k][a]
    eh=chosen['heater_observed_energy_j'];hf=chosen['delta_Hfixture_est_j'];h2=chosen['delta_Hstage2_est_j']
    bf=chosen['fixture_bg_est_energy_j'];b2=chosen['stage2_delta_bg_est_energy_j']
    phf=hf*float(theta.get('Hf_scale',1.));ph2=h2*float(theta.get('H2_scale',1.))
    pbf=chosen['fixture_radiation_unit_J']*float(theta.get('Af_m2',0.));pb2=b2*float(theta.get('A2_factor',1.))
    shf=difference('fixture_enthalpy_j');sh2=difference('stage2_enthalpy_j')
    if 'hidden_enthalpy_j' in tr:sh2=sh2+difference('hidden_enthalpy_j')
    sbf=difference('fixture_radiation_energy_j');sb2=difference('stage2_radiation_energy_j');seh=difference('heater_energy_j')
    with np.errstate(divide='ignore',invalid='ignore'):
        q=np.asarray([(eh+bf+b2-hf-h2)/L,(eh+bf+b2-phf-h2)/L,
          (eh+bf+b2-hf-ph2)/L,(eh+pbf+b2-hf-h2)/L,(eh+bf+pb2-hf-h2)/L,
          (eh+pbf+pb2-phf-ph2)/L,(eh+bf+b2-shf-h2)/L,(eh+bf+b2-hf-sh2)/L,
          (eh+sbf+b2-hf-h2)/L,(eh+bf+sb2-hf-h2)/L,
          (eh+sbf+sb2-shf-sh2)/L,(seh+sbf+sb2-shf-sh2)/L])
        true=difference('cooling_energy_j')/L
    return q,true

def process(job):
    source,out,row=job;source=Path(source);out=Path(out);folder=source/row['relative_path']
    final=out/'runs'/row['run_id'];summarypath=final/'summary.json'
    config_hash=sha(out/'job-manifest.json')
    if summarypath.exists():
        done=js(summarypath)
        if done['config_sha256']!=config_hash:raise ValueError('Resume configuration changed')
        return done
    started=time.monotonic();cpu0=time.process_time();record={}
    if hasattr(os,'sched_getaffinity') and not set(os.sched_getaffinity(0))<=set(range(90)):
        raise RuntimeError('Worker outside authorised CPU set')
    config=load_checked(folder,'config.snapshot.json',record)
    if config['calibration_sha256']!=sha(source/'base/inputs/calibration.json'):
        raise ValueError('Run calibration differs from frozen source')
    obs=load_checked(folder,'observations.npz',record)
    t,tr=traces(obs);base=estimate_one(t,tr,12)
    profile=arrays(out/'resolution-profile.npz')
    chosen=select_windows(obs,profile,base)
    # Seal all observation-only calculations BEFORE opening truth.
    final.mkdir(parents=True,exist_ok=True)
    seal_payload={k:v for k,v in chosen.items()}
    save_arrays(final/'estimate-selected.npz',seal_payload)
    atomic_json(final/'estimate-seal.json',{'observations_sha256':record['observations.npz']['sha256'],
       'selected_sha256':sha(final/'estimate-selected.npz'),'truth_opened':False,'config_sha256':config_hash})
    support,delta=reference_parity(base,folder,record)
    truth=load_checked(folder,'truth-private/states.npz',record)
    theta=load_checked(folder,'truth-private/theta_true.json',record)
    stored=load_checked(folder,'derived/eQ-curve.npz',record)
    legacy,legspan=curve_map(support['T2_observed_K'],support['time_mid_s'],support['quality_valid'],
                            support['true_min_K'],support['true_max_K'],support['Q_est_W'][None,:])
    truthq=truth_curve(truth)
    with np.errstate(divide='ignore',invalid='ignore'):
        legacyerr=100*(legacy[0]-truthq)/truthq
    legacyvalid=np.isfinite(legacyerr)&np.isfinite(legspan)
    assert np.array_equal(legacyvalid,stored['valid']),'legacy curve support mismatch'
    pdiff=float(np.max(abs(legacyerr[legacyvalid]-stored['error_percent'][legacyvalid]),initial=0))
    if pdiff>1e-7:raise ValueError(f'legacy curve percent delta {pdiff}')
    q,truewindow=oracle_values(chosen,truth,theta)
    valid=chosen['quality_valid']
    mapped,span=curve_map(chosen['coordinate_K'],chosen['end_s'],valid,
        chosen['observed_min_K'],chosen['observed_max_K'],q)
    refobs,refspan=curve_map(base['coordinate_K'],base['end_s'],base['quality_valid'],
        base['observed_min_K'],base['observed_max_K'],base['Q2_est_w'][None,:])
    with np.errstate(divide='ignore',invalid='ignore'):
        percent=np.where(truthq>0,100*(mapped-truthq)/truthq,np.nan)
        refpercent=np.where(truthq>0,100*(refobs[0]-truthq)/truthq,np.nan)
    closure=float(np.max(abs(q[-1,valid]-truewindow[valid]),initial=0))
    if closure>1e-4:raise ValueError(f'energy closure window {closure} W')
    save_arrays(final/'metrics.npz',{'temperature_K':GRID,'variants':np.asarray(VARIANTS),'estimate_W':mapped,
        'truth_W':truthq,'error_percent':percent,'error_W':mapped-truthq,'span_K':span,
        'reference_error_percent':refpercent,'reference_span_K':refspan,
        'selected_end_s':chosen['end_s'],'selected_duration_s':chosen['duration_s'],
        'selected_valid':valid,'window_error_W':q-truewindow,'window_truth_W':truewindow,
        'parameter_oracle_residual_W':np.asarray([q[6]-q[1],q[7]-q[2],q[8]-q[3],q[9]-q[4]]),
        'parameter_oracle_residual_labels':np.asarray(['Hf_state_minus_parameter','H2_total_state_minus_colocated_parameter','Bf_flux_minus_parameter','B2_flux_minus_parameter'])})
    for rel,info in record.items():
        if sha(folder/rel)!=info['sha256']:raise ValueError('Source changed '+rel)
    summary={**row,'config_sha256':config_hash,'status':'diagnostic','completion':'complete',
        'reference_max_delta_W':delta,'reference_max_delta_pp':pdiff,'energy_closure_max_W':closure,
        'selected_windows':int(valid.sum()),'selected_grid_support':int(np.isfinite(percent[0]).sum()),
        'legacy_grid_support':int(legacyvalid.sum()),'cpu_s':time.process_time()-cpu0,
        'wall_s':time.monotonic()-started,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1024 if sys.platform!='darwin' else 1),
        'contact_effect':'zero_by_construction','sources':record,
        'metrics_sha256':sha(final/'metrics.npz'),'estimate_sha256':sha(final/'estimate-selected.npz')}
    atomic_json(summarypath,summary)
    return summary

def collect_results(out,rows):
    summaries=[js(out/'runs'/r['run_id']/'summary.json') for r in rows]
    reports=[];case_effects=[];curves={};groupkeys=sorted({(r['group'],r['program'],r['refined']) for r in rows})
    for group,program,refined in groupkeys:
        take=[r for r in rows if (r['group'],r['program'],r['refined'])==(group,program,refined)]
        errs=[];spans=[];reference=[]
        for r in take:
            a=arrays(out/'runs'/r['run_id']/'metrics.npz');errs.append(a['error_percent']);spans.append(a['span_K']);reference.append(a['reference_error_percent'])
            for j,name in enumerate(VARIANTS):
                common=np.isfinite(a['error_percent'][j])&np.isfinite(a['reference_error_percent'])&np.isfinite(a['error_percent'][0])
                def p95(v):return float(np.quantile(abs(v[common]),.95)) if common.any() else None
                q95=p95(a['error_percent'][j]);b95=p95(a['reference_error_percent']);n95=p95(a['error_percent'][0])
                case_effects.append({'run_id':r['run_id'],'physics':r['physics'],'seed':r['seed'],'group':group,
                   'program':program,'refined':refined,'variant':name,'common_grid_points':int(common.sum()),
                   'p95_abs_percent':q95,'reference_p95_abs_percent':b95,'selected_nominal_p95_abs_percent':n95,
                   'difference_vs_reference_pp':q95-b95 if q95 is not None else None,
                   'knowledge_difference_vs_selected_nominal_pp':q95-n95 if q95 is not None else None})
        stack=np.asarray(errs);reference=np.asarray(reference)
        support=np.isfinite(stack).all(axis=(0,1))&np.isfinite(reference).all(axis=0)
        nom_rms=np.sqrt(np.mean(stack[:,0,support]**2,axis=0))
        for j,name in enumerate(VARIANTS):
            rms=np.full(len(GRID),np.nan);base_rms=rms.copy()
            rms[support]=np.sqrt(np.mean(stack[:,j,support]**2,axis=0))
            base_rms[support]=np.sqrt(np.mean(reference[:,support]**2,axis=0))
            key=f'{group}__{program}__{int(refined)}__{name}'
            curves[key+'__rms_percent']=rms;curves[key+'__baseline_rms_percent']=base_rms
            reports.append({'group':group,'program':program,'refined':refined,'variant':name,
              'cases':len(take),'common_grid_points':int(support.sum()),
              'max_RMS_percent':float(rms[support].max()) if support.any() else None,
              'max_baseline_RMS_percent':float(base_rms[support].max()) if support.any() else None,
              'median_paired_RMS_difference_pp':float(np.median(rms[support]-base_rms[support])) if support.any() else None,
              'median_knowledge_RMS_difference_pp':float(np.median(rms[support]-nom_rms)) if support.any() else None})
    curves['temperature_K']=GRID
    save_arrays(out/'analysis/local-curves.npz',curves)
    write_csv(out/'analysis/paired-effects.csv',reports)
    write_csv(out/'analysis/paired-case-effects.csv',case_effects)
    cpu=sum(r['cpu_s'] for r in summaries)
    report=['# Итерация 2: диагностическая обработка P0/А','',
      '**Статус: diagnostic; это не новый оптимальный закон и не подтверждение физического допуска.**','',
      f'Обработано {len(summaries)} траекторий; суммарная измеренная работа workers {cpu/3600:.3f} CPU·ч.',
      'Глобальный профиль температурной ширины получен только из восьми dev-записей медного контроля.',
      'Окна выбраны без истины; точные подстановки разделены на параметры и state/flux oracle.',
      'Все исходные файлы перечитаны для проверки неизменности. Контакт сокращается по построению.',
      '', '| Выборка | Программа | Вариант | Случаи | Общие точки | Max RMS, % |', '|---|---|---|---:|---:|---:|']
    for r in reports:
        if r['variant'] in ('nominal','parameters_joint_colocated','states_flux_joint'):
            val='нет общей поддержки' if r['max_RMS_percent'] is None else f"{r['max_RMS_percent']:.4f}"
            report.append(f"| {r['group']} | {r['program']} | {r['variant']} | {r['cases']} | {r['common_grid_points']} | {val} |")
    report+=['','Ни одна точка, отсутствующая по наблюдаемому профилю/разрыву, не заполнена истиной. Общая поддержка может быть существенно уже запрошенного диапазона; полные per-run маски сохранены.','',
      'Масштабный parameter_H2_colocated не решает скрытую динамику M1: там он проверяет только знание общего масштаба при исходной со-локализованной модели. State-oracle — верхняя диагностическая граница ценности знания состояний, не доступная реальному алгоритму.',
      'Все parameter-ветви используют истинные коэффициенты при наблюдаемых шумных температурах, поэтому не являются точными реализациями энтальпии/притока. Разности с соответствующими state/flux-oracle сохранены в parameter_oracle_residual_W. При малой температурной ошибке flux и parameter коррекции могут почти совпасть; это не независимые складываемые доли ошибки.',
      'Gc_factor и A1_factor не входят напрямую в выбранную суммарную границу. Отрицательные/нулевые истинные мощности не имеют публикуемого относительного процента и сохраняются в абсолютных ошибках/масках.',
      '', 'Историческая eQ-конвенция сравнивает опубликованную наблюдаемую координату с истинной мощностью при той же температуре на собственном первом прохождении. Это не восстановление полной поверхности Q2(T1,T2).',
      '', 'Следующий этап — анализ локальных данных и квалификация байесовского правдоподобия Б1. Сводные максимумы не заменяют полные кривые.']
    (out/'analysis/RESULTS.md').write_text('\n'.join(report)+'\n')
    return summaries

def verify(out):
    manifest=js(out/'job-manifest.json');rows=manifest['runs'];checks=[]
    inputs=js(out/'input_manifest.json')
    assert sha(out/'resolution-profile.npz')==manifest['resolution_profile_sha256']
    for row in rows:
        folder=out/'runs'/row['run_id'];ss=js(folder/'summary.json')
        assert ss['completion']=='complete'
        assert sha(folder/'metrics.npz')==ss['metrics_sha256']
        assert sha(folder/'estimate-selected.npz')==ss['estimate_sha256']
        assert ss['reference_max_delta_W']<=1e-9 and ss['reference_max_delta_pp']<=1e-7
        for rel,info in ss['sources'].items():
            assert sha(Path(inputs['source_root'])/row['relative_path']/rel)==info['sha256'],'Source archive changed'
        checks.append(row['run_id'])
    for rel,h in inputs['source_code_sha256'].items():
        assert sha(Path(inputs['source_root'])/rel)==h,'Source code changed after processing'
    result={'status':'diagnostic','verification_passed':True,'completion':'complete',
            'runs':len(checks),'config_sha256':sha(out/'job-manifest.json'),
            'scope':'source preservation, replay parity, diagnostic oracle closure and output hashes; no hardware or Bayesian coverage claim'}
    atomic_json(out/'verification.json',result)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=16);p.add_argument('--mode',choices=['pilot','main','verify'],default='main')
    args=p.parse_args();source=Path(args.source).resolve();out=Path(args.output).resolve()
    if out==source or source in out.parents:raise ValueError('Output may not be inside source archive')
    out.mkdir(parents=True,exist_ok=True)
    initialize(source)
    if args.mode=='verify':print(json.dumps(verify(out)));return
    start=time.monotonic()
    manifestpath=out/'input_manifest.json'
    manifest=js(manifestpath) if manifestpath.exists() else inventory(source,out)
    rows=manifest['runs'];codehash=sha(Path(__file__))
    freeze_profile(source,out,rows)
    jobpath=out/'job-manifest.json'
    payload={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    job={'settings':SETTINGS,'runs':rows,'code_sha256':codehash,'payload_sha256':payload,
         'resolution_profile_sha256':sha(out/'resolution-profile.npz'),'source_code_sha256':manifest['source_code_sha256']}
    if jobpath.exists():
        if js(jobpath)!=job:raise ValueError('Refuse resume with different code/config')
    else:atomic_json(jobpath,job)
    if not (out/'observation_schema.json').exists():
        first=arrays(source/rows[0]['relative_path']/'observations.npz')
        atomic_json(out/'observation_schema.json',{'fields':{k:{'dtype':str(v.dtype),'shape':['n_samples']} for k,v in first.items()},
          'cadence_s':.4,'time_semantics':'aperture end; delivery separate','truth_fields':False})
    if args.mode=='pilot':
        wanted=[('development','copper',False),('development','adaptive-5',False),('confirmation','copper',False),('confirmation','adaptive-5',False)]
        selected=[]
        for g,pr,f in wanted:
            candidates=[r for r in rows if (r['group'],r['program'],r['refined'])==(g,pr,f)]
            if g=='confirmation':candidates=[r for r in candidates if '-M1-' in r['physics']]
            if candidates:selected.append(candidates[0])
        if len(selected)<4:raise ValueError('Pilot lacks M0/M1/control/adaptive coverage')
    else:
        if not (out/'pilot-metrics.json').exists() or not js(out/'pilot-metrics.json')['passed']:raise ValueError('Pilot required before main')
        selected=rows
    completed=[];failed={}
    workers=min(args.workers,90)
    if workers<1:raise ValueError('Invalid worker count')
    atomic_json(out/'status.json',{'state':'running','mode':args.mode,'total':len(selected),'completed':0,'failed':{}})
    with cf.ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(str(source),)) as pool:
        futures={pool.submit(process,(str(source),str(out),r)):r for r in selected}
        for future in cf.as_completed(futures):
            row=futures[future]
            try:completed.append(future.result())
            except Exception:failed[row['run_id']]=traceback.format_exc()
            atomic_json(out/'status.json',{'state':'running','mode':args.mode,'total':len(selected),
              'completed':len(completed),'failed':failed,'elapsed_wall_s':time.monotonic()-start})
            if failed:
                for f in futures:f.cancel()
                break
    if failed:
        atomic_json(out/'status.json',{'state':'failed','mode':args.mode,'completed':len(completed),'failed':failed})
        raise RuntimeError('Worker failed; partial outputs preserved')
    if args.mode=='pilot':
        receipt={'passed':True,'runs':len(completed),'elapsed_wall_s':time.monotonic()-start,
            'max_run_wall_s':max(r['wall_s'] for r in completed),'median_run_wall_s':float(np.median([r['wall_s'] for r in completed])),
            'max_worker_rss_bytes':max(r['peak_rss_bytes'] for r in completed),'cpu_s':sum(r['cpu_s'] for r in completed),
            'run_metrics':completed,'remaining_main_runs':len(rows)-len(completed)}
        atomic_json(out/'pilot-metrics.json',receipt)
    else:
        collect_results(out,rows);verify(out)
    atomic_json(out/'status.json',{'state':'finished','mode':args.mode,'completion':'complete','completed':len(completed),
        'total':len(selected),'failed':{},'elapsed_wall_s':time.monotonic()-start})
    print(json.dumps({'mode':args.mode,'completed':len(completed),'wall_s':time.monotonic()-start}))

if __name__=='__main__':main()
