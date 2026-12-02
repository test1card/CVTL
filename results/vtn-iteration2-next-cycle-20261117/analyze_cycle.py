"""Descriptive paired analysis of completed P0/A, not a new controller search."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,csv,hashlib,sys,warnings
import numpy as np

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'vtn-iteration2-execution-20261117/summary-delivery/output'
PROGRAMS=['copper','fixed_shape','derivative-1','rate-5','adaptive-5']
LABELS=['Виртуальная медь 10 кг','Новая фиксированная теплоёмкость','Фильтрованный производный закон','Постоянный темп','Адаптивный бюджетный темп']
REGIONS=[('full',4.,300.),('warm',50.,300.),('middle',10.,50.),('cold',4.,10.),('cold_end',4.,4.2)]
SEED=20261117

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def json_safe(x):
 if isinstance(x,dict):return {k:json_safe(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [json_safe(v) for v in x]
 if isinstance(x,np.ndarray):return json_safe(x.tolist())
 if isinstance(x,np.generic):return json_safe(x.item())
 if isinstance(x,float) and not np.isfinite(x):return None
 return x

def load():
 parts=[];meta=[];hashes={}
 for folder in sorted((HERE/'inputs').glob('batch-*')):
  manifest=json.loads((folder/'manifest.json').read_text())
  for rel,m in manifest.items():
   assert sha(folder/rel)==m['sha256'];hashes[str((folder/rel).relative_to(HERE))]=m['sha256']
  with np.load(folder/'confirmation-curves.npz',allow_pickle=False) as z:parts.append({k:z[k] for k in z.files})
  meta+=json.loads((folder/'case-metadata.json').read_text())
 a={k:parts[0][k] if k in ('temperature_K','variants') else np.concatenate([p[k] for p in parts]) for k in parts[0]}
 assert len(meta)==320 and len(set(a['run_ids']))==320
 assert all(m['run_id']==rid for m,rid in zip(meta,a['run_ids']))
 assert all(m['group']=='confirmation' and not m['refined'] for m in meta)
 assert {m['seed'] for m in meta}=={9501,9502,9503,9504}
 return a,meta,hashes

def ci_pair(effect,meta):
 physics=sorted({m['theta']['physics_id'] for m in meta})
 values=np.array([np.mean([effect[i] for i,m in enumerate(meta) if m['theta']['physics_id']==pid]) for pid in physics])
 rng=np.random.default_rng(SEED)
 draws=np.median(values[rng.integers(0,len(values),(9999,len(values)))],axis=1)
 seeds=sorted({m['seed'] for m in meta})
 byseed=[float(np.median([effect[i] for i,m in enumerate(meta) if m['seed']==s])) for s in seeds]
 return {'median_physics_mean_effect_pp':float(np.median(values)),
         'ci_low_pp':float(np.quantile(draws,.025)),'ci_high_pp':float(np.quantile(draws,.975)),
         'improved_physics':int((values<0).sum()),'n_physics':len(physics),
         'seed_effect_min_pp':min(byseed),'seed_effect_max_pp':max(byseed)}

def main():
 out=HERE/'analysis'
 if out.exists():raise FileExistsError(out)
 out.mkdir()
 a,meta,hashes=load();T=a['temperature_K'];variants=a['variants'].tolist()
 groups={p:np.array([i for i,m in enumerate(meta) if m['program']==p]) for p in PROGRAMS}
 assert all(len(ii)==64 for ii in groups.values())
 support=[];effects=[];sensitivity=[];models=[];summary={};curves={};all_common=np.ones(len(T),bool)
 old=np.load(PRIOR/'analysis/local-curves.npz',allow_pickle=False)
 for p,ii in groups.items():
  e=a['error_percent'][ii];ref=a['reference_error_percent'][ii];ms=[meta[i] for i in ii]
  valid=np.isfinite(e[:,0]);refvalid=np.isfinite(ref)
  common=np.isfinite(e).all(axis=(0,1))&refvalid.all(axis=0);all_common &= common
  curveRMS=np.full((len(variants),len(T)),np.nan);curveRMS[:,common]=np.sqrt(np.mean(e[:,:,common]**2,axis=0))
  refRMS=np.full(len(T),np.nan);refRMS[common]=np.sqrt(np.mean(ref[:,common]**2,axis=0))
  stored=old['confirmation__'+p+'__0__nominal__rms_percent']
  np.testing.assert_allclose(curveRMS[0],stored,rtol=1e-13,atol=1e-13,equal_nan=True)
  curves[p+'__support_fraction']=valid.mean(axis=0)
  curves[p+'__RMS_percent']=curveRMS;curves[p+'__reference_RMS_percent']=refRMS
  # Available-case curves are not a common-population estimator; always output n beside them.
  count=valid.sum(axis=0)
  curves[p+'__n_cases']=count
  times=np.array([m['original_summary']['crossings_s'].get('4',np.nan) for m in ms])/3600
  counts=valid.sum(axis=1)
  summary[p]={'n_cases':64,'n_physics':16,'median_time4_h':float(np.nanmedian(times)),
      'common_grid_points':int(common.sum()),'median_case_grid_points':float(np.median(counts)),
      'min_case_grid_points':int(counts.min()),'max_case_grid_points':int(counts.max()),
      'grid_points_below_half_cases':int((count<32).sum()),'grid_points_at_least95pct_cases':int((count>=61).sum()),
      'full_grid_points':len(T),'common_low_K':float(T[common].min()),'common_high_K':float(T[common].max())}
  for region,lo,hi in REGIONS:
   regionmask=(T>=lo)&(T<=hi);cm=common&regionmask
   casefrac=valid[:,regionmask].mean(axis=1)
   support.append({'program':p,'region':region,'points':int(regionmask.sum()),'all_cases_points':int(cm.sum()),
      'median_case_support_fraction':float(np.median(casefrac)),'min_case_support_fraction':float(casefrac.min()),
      'reference_all_cases_points':int((refvalid.all(axis=0)&regionmask).sum()),
      'mean_support_fraction':float(casefrac.mean())})
   if not cm.any():continue
   scores=np.sqrt(np.mean(e[:,:,cm]**2,axis=2));refscore=np.sqrt(np.mean(ref[:,cm]**2,axis=1))
   for j,v in enumerate(variants):
    base=refscore if v=='nominal' else scores[:,0]
    diff=scores[:,j]-base
    effects.append({'program':p,'region':region,'variant':v,'comparison':'new_processing_vs_12s' if v=='nominal' else 'oracle_vs_new_nominal',
       'points':int(cm.sum()),'region_grid_fraction':float(cm.sum()/regionmask.sum()),
       'median_case_loggrid_RMS_percent':float(np.median(scores[:,j])),
       'median_case_baseline_RMS_percent':float(np.median(base)),**ci_pair(diff,ms)})
   # Counterfactual proportional reduction in existing coefficient error; NOT a posterior or estimator.
   for kind,delta in [('B2_only',e[:,variants.index('parameter_B2')]-e[:,0]),
                       ('all_coefficients',e[:,variants.index('parameters_joint_colocated')]-e[:,0])]:
    for f in [0.,.25,.5,.75,.9,1.]:
     new=e[:,0]+f*delta
     if f==0:np.testing.assert_allclose(new,e[:,0],equal_nan=True)
     if f==1:np.testing.assert_allclose(new,e[:,variants.index('parameter_B2' if kind=='B2_only' else 'parameters_joint_colocated')],atol=1e-12,equal_nan=True)
     rms=np.sqrt(np.mean(new[:,cm]**2,axis=0))
     sensitivity.append({'program':p,'region':region,'correction':kind,'fraction_of_actual_coefficient_error_removed':f,
        'points':int(cm.sum()),'max_population_RMS_percent':float(rms.max()),
        'median_population_RMS_percent':float(np.median(rms))})
   for model in ['M0','M1']:
    pick=np.array([m['theta']['model']==model for m in ms])
    for v in ['nominal','parameter_H2_colocated','parameter_B2','parameters_joint_colocated','states_flux_joint']:
     j=variants.index(v)
     models.append({'program':p,'region':region,'model':model,'n_physics':8,
        'variant':v,'points':int(cm.sum()),'median_case_RMS_percent':float(np.median(scores[pick,j]))})
  # Exact slope of the linear radiation-factor oracle in this synthetic model.
  afactor=np.array([float(m['theta']['A2_factor'])-1. for m in ms])
  assert (abs(afactor)>1e-8).all()
  sb=(e[:,variants.index('parameter_B2')]-e[:,0])*a['truth_W'][ii]/100/afactor[:,None]
  cold=common&(T<=4.2)
  summary[p]['B2_sensitivity_median_W_per_factor_cold']=float(np.median(sb[:,cold]))
  summary[p]['B2_sensitivity_range_W_per_factor_cold']=[float(np.min(sb[:,cold])),float(np.max(sb[:,cold]))]
 old.close()
 write_csv(out/'support.csv',support);write_csv(out/'paired-effects.csv',effects)
 write_csv(out/'partial-knowledge-sensitivity.csv',sensitivity);write_csv(out/'structure-strata.csv',models)
 curves['temperature_K']=T;curves['variants']=a['variants'];curves['all_programs_common']=all_common
 np.savez_compressed(out/'curves.npz',**curves)
 common_table=[]
 for p,ii in groups.items():
  for region,lo,hi in REGIONS:
   mask=all_common&(T>=lo)&(T<=hi)
   if not mask.any():continue
   e=a['error_percent'][ii];ref=a['reference_error_percent'][ii]
   for v in ['reference','nominal','parameter_B2','parameters_joint_colocated','states_flux_joint']:
    data=ref[:,mask] if v=='reference' else e[:,variants.index(v),:][:,mask]
    common_table.append({'program':p,'region':region,'variant':v,'points':int(mask.sum()),
      'max_population_RMS_percent':float(np.sqrt(np.mean(data**2,axis=0)).max()),
      'median_case_RMS_percent':float(np.median(np.sqrt(np.mean(data**2,axis=1))))})
 write_csv(out/'common-support-comparison.csv',common_table)
 report={'population':{'runs':320,'programs':PROGRAMS,'physics':16,'replicates_per_physics':4,'M0':8,'M1':8},
   'scope':'post-hoc fixed-window diagnostic; previous confirmation reused as development, no new holdout claim',
   'support_summary':summary,'bootstrap':{'draws':9999,'seed':SEED,'unit':'physics after mean over four fixed seeds',
      'method':'percentile on median paired physics effect','interpretation':'conditional on common fixed instrument seeds; descriptive'},
   'all_programs_common_grid_points':int(all_common.sum()),'input_sha256':hashes,'script_sha256':sha(Path(__file__)),
   'checks':['320 unique metadata-aligned records','64cases perprogram','old RMS arrays independently reproduced',
      'f=0 reproduces nominal; f=1 reproduces oracle','paired comparisons on common fixed temperature mask']}
 (out/'analysis.json').write_text(json.dumps(json_safe(report),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 print(json.dumps(summary,ensure_ascii=False,indent=2))
 print('PAIRED FULL/COLD')
 for r in effects:
  if r['region'] in ['full','cold_end'] and r['variant'] in ['nominal','parameter_B2','parameters_joint_colocated']:
   print(json.dumps(r,ensure_ascii=False))

if __name__=='__main__':main()
