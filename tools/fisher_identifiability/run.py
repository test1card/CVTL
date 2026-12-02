"""Bounded diagnostic execution: public inputs, direct-model Fisher information."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,concurrent.futures as cf,csv,hashlib,json,resource,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from model import Model,DYNAMIC,NAMES,DomainError

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def safe(v):
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    if isinstance(v,np.ndarray):return safe(v.tolist())
    if isinstance(v,np.generic):return safe(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    with tmp.open('w') as f:json.dump(safe(v),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    tmp.replace(p)
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**v)
    tmp.replace(p)
def table(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:write(p.with_suffix('.not_run.json'),{'reason':'no completed rows'});return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def guard(deadline):
    if time.time()>deadline-120:raise TimeoutError('No new forward solve in final120s')

def analyze_information(J,Jother,model,design,mask=None):
    from information import analyze
    take=np.ones(J.shape[0],bool) if mask is None else mask
    # API implemented independently by the matrix-component author.
    return analyze(J[take],Jother[take],model.row_time[take],model.scales,model.K,
        model.targets(),source_time=model.anchor['source_time_s'],
        zero_input=max(design['power_W'])==0.,nulls=model.nulls(design))

def one_condition(args):
    inputs,anchor,design,out,deadline=args;out=Path(out);m=Model(inputs,anchor)
    started=time.monotonic();calls=0;stats=[];files={};status='completed'
    def forward(x,refined=False):
        nonlocal calls
        guard(deadline);calls+=1
        y,s=m.forward(x,design,refined=refined);stats.append(s);return y,s
    try:
        if not design['admissible']:raise DomainError(design['invalid_reason'])
        base,nom=forward(m.x)
        if not nom['local_domain_ok']:raise DomainError('nominal excursion exceeds declared local-temperature envelope')
        Js=[]
        for factor in [1.,.5]:
            J=np.zeros((len(base),12));J[::2,9]=1.;J[1::2,10]=1.
            for j in DYNAMIC:
                step=factor*1e-3*m.scales[j]
                xp=m.x.copy();xm=m.x.copy();xp[j]+=step;xm[j]-=step
                yp,_=forward(xp);ym,_=forward(xm);J[:,j]=(yp-ym)/(2*step)
            Js.append(J)
        info,arrays=analyze_information(Js[1],Js[0],m,design)
        # Prefix covariance must be re-marginalized, not summed across overlapping histories.
        timeline=[]
        for when in np.arange(10.,m.horizon+1e-8,10.):
            take=m.row_delivery<=when
            if not take.any():continue
            prefix,_=analyze_information(Js[1],Js[0],m,design,take)
            timeline.append({'available_at_s':float(when),'target_statistics':prefix['targets']})
        first={}
        for name in m.targets():
            floor=m.scales[6] if name.startswith('Q') else 0.
            events=[r['available_at_s'] for r in timeline if r['target_statistics'][name]['sd_after']<=.05]
            first[name]={'threshold_standard_sd_W':.05,'first_time_s':min(events) if events else None,
              'status':'unattainable_external_prior' if floor>.05 else 'reached_local_prediction' if events else 'not_reached',
              'independent_external_floor_sd_W':floor}
        save(out/'sensitivities.npz',{'J_fine':Js[1],'J_coarse':Js[0],'mean':base,'row_time_s':m.row_time,
           'row_available_s':m.row_delivery,'parameter_names':np.asarray(NAMES),'scales':m.scales,'prior_covariance':m.K})
        save(out/'information.npz',arrays)
        write(out/'prefix-information.json',timeline)
        result={'regime':anchor['regime'],'design':design['id'],'status':status,'calls':calls,
          'anchor':anchor,'input_design':design,'nominal':nom,'information':info,'time_to_target':first,
          'wall_s':time.monotonic()-started,'sum_forward_wall_s':sum(r['wall_s'] for r in stats),
          'max_forward_wall_s':max(r['wall_s'] for r in stats),'worker_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          'conditional_on_T1_history':True,'branch':'historical_dry_synthetic','qualification_kind':'local_mean_information_not_coverage',
          'numerical_checks':'step-size convergence recorded; solver refinement separately in pilot'}
    except Exception as e:
        result={'regime':anchor['regime'],'design':design['id'],'status':'outside_model_domain' if isinstance(e,DomainError) else 'failed',
          'reason':str(e),'traceback':traceback.format_exc(),'calls':calls,'wall_s':time.monotonic()-started,
          'sum_forward_wall_s':sum(r['wall_s'] for r in stats),'max_forward_wall_s':max([r['wall_s'] for r in stats],default=0.)}
    write(out/'summary.json',result);return result

def pilot(inputs,output,deadline):
    from information import whiten
    anchor=max(inputs['anchors'],key=lambda a:a['G_W_K']/a['Cf_J_K']);m=Model(inputs,anchor)
    design=m.designs()[2];calls=0;durations=[];columns={};started=time.monotonic()
    base,s=m.forward(m.x,design);durations.append(s['wall_s']);calls+=1
    if not s['local_domain_ok']:raise DomainError('Pilot source/anchor outside local domain')
    for j in [0,2,4]:
        for factor in [1.,.5]:
            step=1e-3*m.scales[j]*factor;results=[]
            for sign in [-1,1]:
                guard(deadline);x=m.x.copy();x[j]+=sign*step;y,s=m.forward(x,design);calls+=1;durations.append(s['wall_s']);results.append(y)
            columns[(j,factor)]=(results[1]-results[0])/(2*step)
    relative={};absolute={}
    for j in [0,2,4]:
        a=whiten(columns[j,1.]*m.scales[j],m.row_time,source_time=anchor['source_time_s'])
        b=whiten(columns[j,.5]*m.scales[j],m.row_time,source_time=anchor['source_time_s'])
        absolute[NAMES[j]]=float(np.linalg.norm(a-b))
        relative[NAMES[j]]=absolute[NAMES[j]]/max(1e-6,float(np.linalg.norm(b)))
    # One solver-refinement check is charged to the validation reserve, not a
    # hidden free call. The original13calls remain the finite-difference pilot.
    guard(deadline);refined,refined_stats=m.forward(m.x,design,refined=True);calls+=1
    solver_difference=float(abs(refined-base).max());durations.append(refined_stats['wall_s'])
    result={'status':'passed' if all(v<=.01 for v in relative.values()) and solver_difference<=1e-6 else 'failed','forward_calls':calls,
      'finite_difference_pilot_calls':13,'solver_refinement_charged_to_validation_calls':1,
      'solver_max_mean_temperature_change_K':solver_difference,'solver_change_threshold_K':1e-6,
      'regime':anchor['regime'],'design':design['id'],'relative_column_changes':relative,
      'absolute_whitened_scaled_column_changes':absolute,'pilot_selection':'maximum nominal G/Cf, stiffest contact relaxation',
      'pilot_tau_c_s':m.tau,'pilot_stiffness_per_s':anchor['G_W_K']/anchor['Cf_J_K'],
      'max_solve_wall_s':max(durations),'sum_solve_wall_s':sum(durations),'wall_s':time.monotonic()-started,
      'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
      'projected_remaining_wall_s_16':2*max(durations)*(555+24+560)/16+120,
      'serial_profile_critical_path_est_s':2*max(durations)*20,
      'cost_scope':'same-host measured worst selected pilot; other regimes remain checkpointed, not proven equal cost'}
    write(output/'pilot-report.json',result);return result

def validate_nonlinear(inputs,output,rows,deadline,call_allowance):
    from information import whiten
    completed=[r for r in rows if r['status']=='completed' and r['information'].get('numerical_convergence')]
    options=[r for r in completed if r['design']=='U1']
    if not options:
        write(output/'validation/not_run.json',{'reason':'no numerically qualified U1 condition'});return 0
    # Predeclared deterministic rule: coolest qualified U1 with a qualified probe;
    # otherwise coolest qualified U1. Never use process completion order.
    has_probe=lambda r:any(q['regime']==r['regime'] and q['design'] in ['U2','U3','U4'] for q in completed)
    options.sort(key=lambda r:(not has_probe(r),r['anchor']['Tr_K'],r['regime']))
    chosen=options[0];same=[r for r in completed if r['regime']==chosen['regime'] and r['design'] in ['U2','U3','U4']]
    if same:chosenrows=[chosen,min(same,key=lambda r:r['information']['targets']['N_fixed_state_W']['sd_after'])]
    else:chosenrows=[chosen]
    write(output/'validation/validation-choice.json',{'rule':'coolest qualified U1 with qualified probe, fallback coolest U1',
       'conditions':[[r['regime'],r['design']] for r in chosenrows]})
    directions=[];profiles=[];calls=0
    for rec in chosenrows:
        anchor=next(a for a in inputs['anchors'] if a['regime']==rec['regime']);m=Model(inputs,anchor);design=rec['input_design']
        with np.load(output/'cases'/rec['regime']/rec['design']/'sensitivities.npz') as z:J=z['J_fine'];base=z['mean']
        WJ=whiten(J*m.scales,m.row_time,source_time=anchor['source_time_s'])
        _,s,V=np.linalg.svd(WJ,full_matrices=False)
        resolved=np.flatnonzero(s>max(1e-6,rec['information']['eta_spectral']*10))
        if not len(resolved):continue
        for label,index in [('strong',0),('weak_nonzero',int(resolved[-1]))]:
            v=V[index];F=WJ.T@WJ
            for amount in [-2.,-1.,-.5,.5,1.,2.]:
                if calls>=call_allowance:break
                x=m.x+m.scales*v*amount
                try:
                    guard(deadline);y,st=m.forward(x,design);calls+=1
                    r=whiten(y-base,m.row_time,source_time=anchor['source_time_s'])
                    directions.append({'regime':rec['regime'],'design':design['id'],'direction':label,'amount':amount,
                       'KL_fixed_covariance':float(r@r/2),'KL_quadratic':float(amount*amount*(v@F@v)/2),'status':'computed'})
                except DomainError as e:
                    calls+=1;directions.append({'regime':rec['regime'],'design':design['id'],'direction':label,'amount':amount,'status':'outside_model_domain','reason':str(e)})
            lo,hi=m.bounds();zlo=(lo-m.x)/m.scales;zhi=(hi-m.x)/m.scales
            for amount in [-2.,-1.,-.5,0.,.5,1.,2.]:
                count=[0];best=[None];bestvalue=[float('inf')]
                def objective(z):
                    nonlocal calls
                    guard(deadline)
                    if count[0]>=20 or calls>=call_allowance:raise TimeoutError('Profile objective-call budget exhausted')
                    count[0]+=1;calls+=1
                    try:y,_=m.forward(m.x+m.scales*z,design)
                    except DomainError:return 1e100
                    residual=whiten(y-base,m.row_time,source_time=anchor['source_time_s']);value=float(residual@residual/2)
                    if value<bestvalue[0]:bestvalue[0]=value;best[0]=z.copy()
                    return value
                initial=v*amount
                if np.any(initial<zlo) or np.any(initial>zhi):
                    profiles.append({'regime':rec['regime'],'design':design['id'],'direction':label,'amount':amount,'status':'initial_outside_bounds','calls':0});continue
                try:
                    fit=minimize(objective,initial,method='SLSQP',bounds=list(zip(zlo,zhi)),
                       constraints=[{'type':'eq','fun':lambda z:float(v@z-amount)}],options={'maxiter':10,'ftol':1e-8})
                    status='converged' if fit.success and abs(v@fit.x-amount)<=1e-6 else 'not_converged'
                except TimeoutError:status='not_converged_budget'
                profiles.append({'regime':rec['regime'],'design':design['id'],'direction':label,'amount':amount,
                    'status':status,'calls':count[0],'best_KL':bestvalue[0] if np.isfinite(bestvalue[0]) else None})
                if time.time()>deadline-120 or calls>=call_allowance:break
    table(output/'validation/directions.csv',directions);table(output/'validation/profiles.csv',profiles)
    write(output/'validation/optimizer-status.json',{'calls':calls,'profiles_completed':len(profiles),
      'converged_profiles':sum(r['status']=='converged' for r in profiles),'direction_rows':len(directions),
      'completion':'complete' if len(profiles)==28 and all(r['status'] in ['converged','initial_outside_bounds'] for r in profiles) else 'partial',
      'scope':'bounded expected-mean fixed-covariance profiles; no confidence interval from unfinished fits'})
    return calls

def verify(out):
    rows=[json.loads(p.read_text()) for p in (out/'cases').glob('*/*/summary.json')]
    required=['inputs.json','prior.json','anchors.csv','designs.json','observation-model.json','parameter-scales.json','resource-contract.json','preflight-check.json','pilot-report.json','status.json','source-hashes.json','RESULTS.md']
    for name in required:assert (out/name).is_file(),name
    status=json.loads((out/'status.json').read_text())
    assert status['forward_calls']<=1152
    source=json.loads((out/'source-hashes.json').read_text())
    for name,h in source['modules'].items():assert sha(Path(__file__).parent/name)==h,name
    assert sha(out/'inputs.json')==source['inputs_sha256'],'Delivered inputs differ'
    for row in rows:
        folder=out/'cases'/row['regime']/row['design'];assert (folder/'summary.json').is_file()
        if row['status']=='completed':
            for name in ['sensitivities.npz','information.npz','prefix-information.json']:assert (folder/name).is_file()
    pilot_status=json.loads((out/'pilot-report.json').read_text())['status']=='passed'
    main_complete=len(rows)==15 and not any(r['status']=='failed' for r in rows)
    if rows:
        for name in ['identifiability-map.csv','input-comparison.csv']:assert (out/name).is_file()
    if not (out/'validation/optimizer-status.json').exists():
        assert (out/'validation/not_run.json').is_file()
        validation_complete=False
    else:
        validation_complete=json.loads((out/'validation/optimizer-status.json').read_text())['completion']=='complete'
        for name in ['directions','profiles']:
            assert (out/'validation'/(name+'.csv')).is_file() or (out/'validation'/(name+'.not_run.json')).is_file()
    result={'status':'diagnostic','source_unchanged':True,'completed_conditions':sum(r['status']=='completed' for r in rows),
       'total_conditions':len(rows),'completion':status['completion'],'forward_calls':status['forward_calls'],
       'integrity_passed':True,'pilot_passed':pilot_status,'main_complete':main_complete,'validation_complete':validation_complete,
       'verification_passed':pilot_status and main_complete and validation_complete,
       'scope':'separate integrity/accounting/completion, not real-system accuracy or posterior coverage'}
    write(out/'verification.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['execute','verify']);p.add_argument('--inputs');p.add_argument('--output',default='fisher-output')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--deadline',type=float,default=0.)
    args=p.parse_args();out=Path(args.output).resolve()
    if args.action=='verify':print(json.dumps(verify(out)));return
    deadline=min(args.deadline,time.time()+4500)
    if deadline<=time.time():raise TimeoutError('Absolute deadline already expired')
    if (out/'pilot-report.json').exists():raise FileExistsError('Existing experiment preserved')
    out.mkdir(parents=True,exist_ok=True);started=time.monotonic();inputs=json.loads(Path(args.inputs).read_text())
    write(out/'inputs.json',inputs);write(out/'prior.json',{'kind':'diagnostic_project_prior_moments','source':inputs['source'],'source_sha256':inputs['prior_source_sha256']})
    table(out/'anchors.csv',inputs['anchors'])
    write(out/'observation-model.json',{k:inputs[k] for k in ['white_sd_K','drift_sd_K','drift_ramp_s','bias_common_sd_K','bias_channel_sd_K','gain_sd','information_kind','known_input_except_common_gain']})
    conditions=[];scales={}
    for anchor in inputs['anchors']:
        model=Model(inputs,anchor);scales[anchor['regime']]={'names':NAMES,'scales':model.scales,'prior_covariance':model.K}
        conditions.extend((anchor,d) for d in model.designs())
    write(out/'designs.json',[{'regime':a['regime'],**d} for a,d in conditions]);write(out/'parameter-scales.json',scales)
    source={'modules':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
            'inputs_sha256':sha(args.inputs)}
    write(out/'source-hashes.json',source)
    rows=[];calls=0
    try:
        startpilot=time.monotonic();report=pilot(inputs,out,min(deadline,time.time()+600));calls+=report['forward_calls']
        if time.monotonic()-startpilot>600 or report['status']!='passed':raise RuntimeError('Pilot numerical/resource gate failed')
        resource_contract=json.loads((out/'resource-contract.json').read_text())
        memory_budget=resource_contract['RAM_limit_GiB']*1024**3
        measured_worker_need=max(report['peak_RSS_bytes']*1.5,128*1024**2)
        workers=max(1,min(args.workers,16,int(.8*memory_budget//measured_worker_need)))
        forecast=2*report['max_solve_wall_s']*(555+24+560)/workers+120
        write(out/'pilot-budget.json',{'forecast_s':forecast,'remaining_s':deadline-time.time(),'workers':workers,
            'pilot_measured_RSS_bytes':report['peak_RSS_bytes'],'worker_RSS_margin_factor':1.5,'RAM_limit_GiB':resource_contract['RAM_limit_GiB']})
        if forecast>deadline-time.time()-120:raise RuntimeError('Remaining projected work exceeds fixed budget')
        maindeadline=min(deadline,time.time()+3000)
        write(out/'status.json',{'state':'main','completed':0,'total':15,'forward_calls':calls,'deadline':deadline})
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            pending={pool.submit(one_condition,(inputs,a,d,str(out/'cases'/a['regime']/d['id']),maindeadline)) for a,d in conditions}
            for future in cf.as_completed(pending):
                row=future.result();rows.append(row);calls+=row['calls']
                write(out/'status.json',{'state':'main','completed':len(rows),'total':15,'forward_calls':calls,'deadline':deadline})
        calls+=validate_nonlinear(inputs,out,rows,min(deadline,time.time()+900),min(584,1152-calls))
        completion='complete' if len(rows)==15 and not any(r['status']=='failed' for r in rows) else 'partial'
    except Exception:
        completion='partial';write(out/'error.json',{'error':traceback.format_exc(),'calls':calls})
        if not (out/'pilot-report.json').exists():write(out/'pilot-report.json',{'status':'failed','reason':'pilot interrupted before complete report','forward_calls_lower_bound':calls})
    rows.sort(key=lambda r:(-next(a['Tr_K'] for a in inputs['anchors'] if a['regime']==r['regime']),r['design']))
    if not (out/'validation/optimizer-status.json').exists() and not (out/'validation/not_run.json').exists():
        write(out/'validation/not_run.json',{'reason':'earlier gate or budget did not permit validation'})
    if not (out/'validation/optimizer-status.json').exists():completion='partial'
    if (out/'validation/optimizer-status.json').exists() and json.loads((out/'validation/optimizer-status.json').read_text())['completion']!='complete':
        completion='partial'
    summaries=[]
    for row in rows:
        info=row.get('information',{})
        summaries.append({'regime':row['regime'],'design':row['design'],'status':row['status'],'reason':row.get('reason'),
          'numerical_convergence':info.get('numerical_convergence'),'rank_resolved':info.get('rank',{}).get('resolved_rank'),
          'calls':row['calls'],'uN_W':info.get('targets',{}).get('N_fixed_state_W',{}).get('sd_after'),
          'uQ_W':info.get('targets',{}).get('Q_fixed_state_W',{}).get('sd_after'),
          'wall_s':row['wall_s']})
    table(out/'identifiability-map.csv',summaries);table(out/'input-comparison.csv',summaries)
    text=['# Fisher: локальная информация диагностической модели','',
      '**Не стендовая калибровка и не доказательство глобальной идентифицируемости.**','',
      'Исторический сухой synthetic branch300K. LN2-ветвь не считалась без геометрии.',
      f'Статус выполнения: {completion}. Условий {len(rows)}/15, прямых вызовов {calls}/1152.',
      f'Общее walltime {time.monotonic()-started:.3f}с. Последовательностьpilot/main/validationсохранена.',
      'Точность Q зависит от независимого внешнего prior; при5/30Кегоsd≈115мВт. Численныйрангнеравендостижимойстендовойточности.',
      '', '| Режим | Воздействие | Статус | Ранг | uN,Вт | uQ,Вт |','|---|---|---|---:|---:|---:|']
    for r in summaries:text.append(f"| {r['regime']} | {r['design']} | {r['status']} | {r['rank_resolved']} | {r['uN_W']} | {r['uQ_W']} |")
    text+=['','Читать отдельные numerical_checks/спектры/направления в cases; неподдержанныйиз-заexcursionсигналневыдаётсязаотсутствиеинформациипри любомвоздействии.',
       'Prior n0/nT имеет консервативную проектную, не метрологически калиброванную ширину. T1conditional. Covariance firstterm conditionalonknowninputexceptgain.']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n')
    write(out/'status.json',{'state':'finished','completion':completion,'completed':len(rows),'total':15,'forward_calls':calls,
       'elapsed_wall_s':time.monotonic()-started,'deadline':deadline})
    result=verify(out);print(json.dumps(result))
if __name__=='__main__':main()
