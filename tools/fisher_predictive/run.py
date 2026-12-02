"""One bounded U1/U4 qualification and paired predictive validation package."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,concurrent.futures as cf,csv,hashlib,json,resource,sys,time,traceback
import numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fisher_identifiability'))
from information import analyze,whiten,posterior_covariance
from model import DYNAMIC,NAMES
from inference import functional,fit,predict_fixed,future_N

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def safe(v):
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    if isinstance(v,np.ndarray):return safe(v.tolist())
    if isinstance(v,np.generic):return safe(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial')
    with tmp.open('w') as f:json.dump(safe(v),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    tmp.replace(p)
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**v)
    tmp.replace(p)
def table(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:write(p.with_suffix('.not-run.json'),{'reason':'no valid rows'});return
    names=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rows)
def model_for(inputs):
    from sensitivity import VariationalModel
    return VariationalModel(inputs,next(a for a in inputs['anchors'] if a['regime']=='T5'))

def qualify(inputs,out,deadline):
    m=model_for(inputs);rows=[];calls=0;runtime=[]
    for design in [d for d in m.designs() if d['id'] in ['U1','U4']]:
        start=time.monotonic();base,J,meta=m.forward(m.x,design);calls+=1
        refined,Jfine,fmeta=m.forward(m.x,design,refined=True);calls+=1
        runtime+=[meta['wall_s'],fmeta['wall_s']]
        A=whiten(J,m.row_time,source_time=m.anchor['source_time_s'])*m.scales
        Af=whiten(Jfine,m.row_time,source_time=m.anchor['source_time_s'])*m.scales
        E=Af-A;colerr=np.linalg.norm(E,axis=0)/np.maximum(1e-6,np.linalg.norm(Af,axis=0))
        norm=max(1.,np.linalg.norm(Af,2));nulls={}
        for name,v in m.nulls(design).items():nulls[name]=float(np.linalg.norm(A@(v/m.scales))/(norm*np.linalg.norm(v/m.scales)))
        finite={}
        for multiplier in [1e-2,1e-3,1e-4]:
            FD=np.zeros_like(J);FD[::2,9]=1;FD[1::2,10]=1
            for j in DYNAMIC:
                if time.time()>deadline-120:raise TimeoutError('Qualification reached absolute deadline')
                step=multiplier*m.scales[j];xp=m.x.copy();xm=m.x.copy();xp[j]+=step;xm[j]-=step
                yp,_,_=m.forward(xp,design,with_sensitivity=False,refined=True)
                ym,_,_=m.forward(xm,design,with_sensitivity=False,refined=True);calls+=2
                FD[:,j]=(yp-ym)/(2*step)
            WFD=whiten(FD,m.row_time,source_time=m.anchor['source_time_s'])*m.scales
            finite[str(multiplier)]={'global_relative':float(np.linalg.norm(WFD-Af,2)/max(1.,np.linalg.norm(Af,2))),
              'column_relative':(np.linalg.norm(WFD-Af,axis=0)/np.maximum(1e-6,np.linalg.norm(Af,axis=0))).tolist()}
            save(out/'qualification'/design['id']/('FD-'+str(multiplier)+'.npz'),{'J':FD})
        fixedgrad=functional(m,m.x,m.Tr)[1]
        matrix_targets={'N_fixed_state_W':fixedgrad['N'],'Q_id_fixed_state_W':fixedgrad['Q_id'],'Q_fixed_state_W':fixedgrad['Q_total']}
        info,arrays=analyze(J,Jfine,m.row_time,m.scales,m.K,matrix_targets,source_time=m.anchor['source_time_s'],nulls=m.nulls(design))
        save(out/'qualification'/design['id']/'information.npz',arrays)
        save(out/'qualification'/design['id']/'sensitivities.npz',{'mean':base,'J':J,'refined_mean':refined,'refined_J':Jfine,'time_s':m.row_time})
        targetrows=predict_fixed(m,m.x,arrays['Kpost'])
        table(out/'qualification'/design['id']/'fixed-state-targets.csv',targetrows)
        prefix_rows=[]
        for delivered in np.unique(m.row_delivery):
            take=m.row_delivery<=delivered
            WJ=whiten(J[take],m.row_time[take],source_time=m.anchor['source_time_s'])
            cov,_=posterior_covariance(WJ.T@WJ,m.K)
            for T in [4.9,5.,5.1]:
                _,grads=functional(m,m.x,T)
                for name,c in grads.items():prefix_rows.append({'available_at_s':float(delivered),'temperature_K':T,
                   'functional':name,'sd_W':float(np.sqrt(max(0.,c@cov@c))),
                   'meaning':'prior-assisted local covariance at observed packet time, not realised estimation error'})
        table(out/'qualification'/design['id']/'packet-uncertainty.csv',prefix_rows)
        threshold_rows=[]
        for T in [4.9,5.,5.1]:
            for name in ['N','Q_id','Q_total']:
                for threshold in [.05,.02,.01]:
                    hits=[r['available_at_s'] for r in prefix_rows if r['temperature_K']==T and r['functional']==name and r['sd_W']<=threshold]
                    threshold_rows.append({'temperature_K':T,'functional':name,'threshold_sd_W':threshold,
                       'first_available_s':min(hits) if hits else None,
                       'status':'predicted_reached' if hits else 'not_reached_within_observations'})
        table(out/'qualification'/design['id']/'time-to-target.csv',threshold_rows)
        # Independent sensitivity integration and FD at the larger physical step
        # must agree; all FD steps remain visible, including roundoff failure.
        passed=bool(meta['local_domain_ok'] and fmeta['local_domain_ok'] and abs(base-refined).max()<=1e-6
                    and np.all(colerr<=.01) and max(nulls.values())<=1e-8
                    and finite['0.01']['global_relative']<=.01
                    and np.all(np.asarray(finite['0.01']['column_relative'])<=.01))
        row={'design':design['id'],'passed':passed,'model_calls':calls-(rows[-1]['cumulative_calls'] if rows else 0),
             'cumulative_calls':calls,'max_mean_solver_change_K':float(abs(base-refined).max()),
             'variational_column_relative_changes':colerr,'null_relative_residuals':nulls,'finite_difference_comparison':finite,
             'matrix_summary':info,'fixed_state_predictions':targetrows,'meta':meta,'wall_s':time.monotonic()-start}
        write(out/'qualification'/design['id']/'checks.json',row);rows.append(row)
    record={'status':'passed' if all(r['passed'] for r in rows) else 'failed','designs':rows,'model_calls':calls,
      'largest_variational_solve_wall_s':max(runtime),'scope':'new joint-state-sensitivity qualification, not old filter, no coverage claim'}
    write(out/'qualification.json',record);return record

def noise_for(model,case):
    rng=np.random.default_rng(case['noise_seed']);values=rng.normal(0,model.inputs['white_sd_K'],len(model.row_time))
    ramp=np.minimum((model.row_time+model.anchor['source_time_s'])/9000.,1.)
    return values+case['drift_amplitude_K']*ramp

def truth_vector(model,case):
    p=case['parameters']
    return np.array([p['af'],p['a2'],p['log_G'],p['bf_W'],p['n0_W'],p['nT_W'],p['h_W'],p['T20_K'],p['Tf0_K'],p['bias_T2_K'],p['bias_Tf_K'],p['gain_P']])

def validate_one(arguments):
    inputs,case,code,output,deadline=arguments;out=Path(output)/case['case_id']/code
    if (out/'result.json').exists():raise FileExistsError('Validation task already evaluated')
    m=model_for(inputs);design=next(d for d in m.designs() if d['id']==code);truth=truth_vector(m,case);start=time.monotonic();calls=0
    try:
        if time.time()>deadline-120:raise TimeoutError('No new inference after deadline')
        mean,_,true_meta=m.forward(truth,design,with_sensitivity=False,quadratic_truth_W=case['quadratic_truth_W'],future_s=10.)
        calls+=1
        if not true_meta['local_domain_ok']:raise RuntimeError('Truth outside declared local domain; not resampled')
        observed=mean+noise_for(m,case)
        estimation=fit(m,design,observed,deadline,max_calls=30);calls+=estimation['model_calls']
        out.mkdir(parents=True,exist_ok=True)
        save(out/'observations.npz',{'mean_truth':mean,'observed':observed,'row_time_s':m.row_time,'row_available_s':m.row_delivery})
        if estimation['status']!='converged':
            result={'status':estimation['status'],'fit':estimation}
        else:
            x=estimation['parameters'];C=estimation['covariance'];predictions=estimation['predictions'];pred=[]
            for row in predictions:
                values,_=functional(m,truth,row['temperature_K'],case['quadratic_truth_W'])
                value=values[row['functional']]
                pred.append({**row,'truth_W':value,'error_W':row['estimate_W']-value,'covered':row['q025_W']<=value<=row['q975_W'],
                    'three_state_band_point_covered':row['three_state_lower_W']<=value<=row['three_state_upper_W']})
            _,_,fmeta=m.forward(x,design,future_s=10.);calls+=1
            forecast=future_N(m,x,C,fmeta)
            yy,zz=true_meta['future_state_K'];r=(yy-m.Tr)/m.sT;phi=(m.env**4-zz**4)/(m.env**4-m.Tr**4)
            actual=truth[4]+truth[5]*r+truth[3]*(1-phi)+case['quadratic_truth_W']*r*r
            forecast.update(truth_N_W=float(actual),error_W=forecast['estimate_N_W']-actual,
              covered=forecast['q025_W']<=actual<=forecast['q975_W'])
            result={'status':'complete','fit':estimation,'predictions':pred,'future10s':forecast,'true_metadata':true_meta,
              'three_state_simultaneous_covered':{name:all(p['three_state_band_point_covered'] for p in pred if p['functional']==name) for name in ['N','Q_id','Q_total']}}
        result.update(case_id=case['case_id'],stratum=case['stratum'],design=code,model_calls=calls,wall_s=time.monotonic()-start,
          worker_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),truth_disclosed_to_estimator=False)
    except Exception:
        result={'case_id':case['case_id'],'stratum':case['stratum'],'design':code,'status':'failed','model_calls':calls,
          'error':traceback.format_exc(),'wall_s':time.monotonic()-start,'worker_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)}
    write(out/'result.json',result);return result

def profiles(inputs,out,deadline):
    rows=[];calls=0;m=model_for(inputs)
    for code in ['U1','U4']:
        design=next(d for d in m.designs() if d['id']==code);observed,_,_=m.forward(m.x,design);calls+=1
        seed=m.x.copy()
        # Center, then adjacent values on either side. Each signed branch starts
        # at the central solution to avoid a long jump through the scan.
        for offset in [0.,-.01,-.025,-.05,.01,.025,.05]:
            if time.time()>deadline-120:
                write(out/'profiles/status.json',{'completion':'partial','calls':calls,'reason':'deadline'});table(out/'profiles/N0-profile.csv',rows);return calls
            if offset==.01:seed=m.x.copy()
            result=fit(m,design,observed,deadline,max_calls=60,fixed_n0=m.x[4]+offset,start=seed);calls+=result['model_calls']
            if result['status']=='converged':seed=result['parameters'].copy()
            rows.append({'design':code,'fixed_N0_W':m.x[4]+offset,'offset_W':offset,'status':result['status'],
              'penalized_negative_loglikelihood':result['objective'],'calls':result['model_calls'],
              'branch':'external calibration of offsets/gain; no thermal-prior penalty',
              'data_basis':'noise-free central expected temperatures, not realised random observations',
              'delta_chi2_meaning':'likelihood geometry diagnostic; no sampling calibration or chi-square confidence claim'})
            write(out/'profiles'/f'{code}-{offset:+.3f}.json',result)
    table(out/'profiles/N0-profile.csv',rows)
    write(out/'profiles/status.json',{'completion':'complete' if all(r['status']=='converged' for r in rows) else 'partial','calls':calls,'converged':sum(r['status']=='converged' for r in rows),'fits':len(rows)})
    return calls

def summarize_validation(out,rows):
    flat=[];summary=[]
    for row in rows:
        for p in row.get('predictions',[]):flat.append({'case_id':row['case_id'],'stratum':row['stratum'],'design':row['design'],**p})
    table(out/'validation/predictions.csv',flat)
    for stratum in ['matched_structure','quadratic_N_misspecification']:
        for code in ['U1','U4']:
            tasks=[r for r in rows if r['stratum']==stratum and r['design']==code]
            for temp in [4.9,5.,5.1]:
                for functional_name in ['N','Q_id','Q_total']:
                    values=[p for r in tasks for p in r.get('predictions',[]) if p['temperature_K']==temp and p['functional']==functional_name]
                    summary.append({'stratum':stratum,'design':code,'temperature_K':temp,'functional':functional_name,
                      'tasks':len(tasks),'valid_estimates':len(values),'failed_tasks':len(tasks)-len(values),
                      'RMSE_W':float(np.sqrt(np.mean([p['error_W']**2 for p in values]))) if values else None,
                      'mean_bias_W':float(np.mean([p['error_W'] for p in values])) if values else None,
                      'conditional_coverage':float(np.mean([p['covered'] for p in values])) if values else None,
                      'coverage_including_failures_as_not_covered':sum(p['covered'] for p in values)/len(tasks) if tasks else None,
                      'mean_interval_width_W':float(np.mean([p['q975_W']-p['q025_W'] for p in values])) if values else None,
                      'scope':'small paired diagnostic population, no 95% coverage guarantee or coverage-based ranking'})
    table(out/'validation/summary.csv',summary)
    table(out/'validation/three-state-coverage.csv',[{'case_id':r['case_id'],'stratum':r['stratum'],'design':r['design'],
       **r['three_state_simultaneous_covered']} for r in rows if 'three_state_simultaneous_covered' in r])
    table(out/'validation/future10s.csv',[{'case_id':r['case_id'],'stratum':r['stratum'],'design':r['design'],**{k:v for k,v in r['future10s'].items() if k!='gradient_total'}} for r in rows if 'future10s' in r])
    return summary

def verify(out):
    manifest=json.loads((out/'source-hashes.json').read_text())
    for rel,h in manifest['modules'].items():
        path=Path(__file__).parent/rel
        assert sha(path)==h,rel
    assert sha(out/'inputs.json')==manifest['inputs_sha256']
    assert sha(out/'bank.json')==manifest['bank_sha256']
    for rel,h in manifest['dependencies'].items():assert sha(Path(__file__).parent/rel)==h,rel
    status=json.loads((out/'status.json').read_text());q=json.loads((out/'qualification.json').read_text())
    rows=[json.loads(p.read_text()) for p in (out/'validation').glob('*/*/result.json')]
    ids=[(r['case_id'],r['design']) for r in rows];assert len(ids)==len(set(ids))
    math_pass=q['status']=='passed'
    if math_pass and status['validation_tasks']==64:
        assert len(rows)==64
        for row in rows:
            if row['status']=='complete':
                fitr=row['fit'];assert np.linalg.eigvalsh(np.asarray(fitr['covariance'])).min()>-1e-10
                assert abs(fitr['gauge_prior_variance_W2']-fitr['gauge_posterior_variance_W2'])<1e-12
                assert len(row['predictions'])==9 and not row['truth_disclosed_to_estimator']
    assert status['model_calls']<=4000
    result={'integrity_passed':True,'math_qualified':math_pass,'completion':status['completion'],
      'validation_tasks':len(rows),'valid_estimates':sum(r['status']=='complete' for r in rows),
      'source_unchanged':True,'scope':'local conditional model and explicit prior, no real-stand/global guarantee'}
    write(out/'verification.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['execute','verify-final','verify-math'])
    p.add_argument('--inputs');p.add_argument('--bank');p.add_argument('--output',default='.local/output/vtn-fisher-predictive-20261123/server-output')
    p.add_argument('--workers',type=int,default=16);p.add_argument('--deadline',type=float,default=0)
    p.add_argument('--no-wall-timeout',action='store_true',help='explicit owner override; retain finite model-call budgets')
    args=p.parse_args();out=Path(args.output)
    if args.action.startswith('verify'):print(json.dumps(verify(out)));return
    if not args.no_wall_timeout and args.deadline<=time.time():raise TimeoutError('Absolute deadline expired')
    deadline=float('inf') if args.no_wall_timeout else min(args.deadline,time.time()+4500);out.mkdir(parents=True,exist_ok=True)
    inputs=json.loads(Path(args.inputs).read_text());bank=json.loads(Path(args.bank).read_text())
    write(out/'inputs.json',inputs);write(out/'bank.json',bank)
    parent=Path(__file__).parent
    source={'modules':{p.name:sha(p) for p in parent.glob('*.py') if not p.name.startswith('._')},
      'dependencies':{'../fisher_identifiability/'+p.name:sha(p) for p in (parent.parent/'fisher_identifiability').glob('*.py') if not p.name.startswith('._')},
      'inputs_sha256':sha(args.inputs),'bank_sha256':sha(args.bank)}
    write(out/'source-hashes.json',source);start=time.monotonic();calls=0;rows=[];completion='partial'
    try:
        pilot_end=deadline if args.no_wall_timeout else min(deadline,time.time()+600)
        q=qualify(inputs,out,pilot_end);calls+=q['model_calls']
        if q['status']!='passed':raise RuntimeError('Sensitivity qualification failed; later stages not run')
        # Four complete inference tasks (two cases, both signals) measure cost.
        tasks=[(inputs,c,code,str(out/'validation'),deadline) for c in bank['cases'] for code in ['U1','U4']]
        pilot=[]
        for task in tasks[:4]:
            pilot.append(validate_one((*task[:-1],pilot_end)))
        rows.extend(pilot);calls+=sum(r['model_calls'] for r in pilot)
        largest=max(r['wall_s']/max(1,r['model_calls']) for r in pilot)
        rss=max(r['worker_RSS_bytes'] for r in pilot)
        resources=json.loads((out/'resource-contract.json').read_text())
        workers=max(1,min(args.workers,32,int(resources['RAM_limit_GiB']*1024**3*.8//max(1.5*rss,256*1024**2))))
        forecast=2*largest*((60*32)/workers+840/2)+120
        write(out/'pilot-report.json',{'tasks':4,'passed':all(r['status']=='complete' for r in pilot),
             'max_RSS_bytes':rss,'workers':workers,'max_model_cost_s':largest,'forecast_remaining_wall_s':forecast})
        if not all(r['status']=='complete' for r in pilot):raise RuntimeError('Inference pilot did not converge')
        if time.time()+forecast>deadline-120:raise RuntimeError('Measured remaining budget insufficient')
        write(out/'status.json',{'state':'validation','completed':4,'total':64,'model_calls':calls,'deadline':deadline})
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(validate_one,t) for t in tasks[4:]]
            for future in cf.as_completed(futures):
                row=future.result();rows.append(row);calls+=row['model_calls']
                write(out/'status.json',{'state':'validation','completed':len(rows),'total':64,'model_calls':calls,'deadline':deadline})
        calls+=profiles(inputs,out,deadline)
        summarize_validation(out,rows)
        prof=json.loads((out/'profiles/status.json').read_text())
        completion='complete' if len(rows)==64 and all(r['status']=='complete' for r in rows) and prof['completion']=='complete' else 'partial'
    except Exception:write(out/'error.json',{'error':traceback.format_exc(),'calls_finished':calls})
    if not (out/'qualification.json').exists():write(out/'qualification.json',{'status':'failed','reason':'stage interrupted'})
    if rows:summarize_validation(out,rows)
    status={'state':'finished','completion':completion,'model_calls':calls,'validation_tasks':len(rows),
       'valid_estimates':sum(r['status']=='complete' for r in rows),'wall_s':time.monotonic()-start,'deadline':deadline}
    write(out/'status.json',status)
    text=['# U1/U4: квалификация чувствительностей и прогноз N','',f'Статус: {completion}; задачиоценивания {len(rows)}/64;вызовы {calls}/4000.',
      'Историческая сухая300Кconditionalмодель. N/Q_id/Q_totalразделены;hприоритетнеобучаетсятемпературой.',
      'Точноеfixedstateпредсказание4.9/5/5.1отдельноотдинамического10спрогноза. 32истинысобщимшумомпопаре,matched16/stress16,нетформальной95%гарантии.',
      'Всеисключения/неконвергенциисохранены. Непрошедшиечисленныепроверкинепозволяютобъявитьпробуоптимальной.',
      'Смотретьqualification/*/checks.json,profiles/status.json,validation/summary.csvиfuture10s.csv. Серверныйreceiptпроверяетсяотдельно.']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n');print(json.dumps(verify(out)))
if __name__=='__main__':main()
