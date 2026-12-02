"""Independent numerical qualification of a frozen dev incumbent; no tuning."""
from pathlib import Path
import argparse,concurrent.futures as cf,copy,hashlib,json,os,sys,time
import numpy as np
def one(args):
    code,case,config,output=args;sys.path.insert(0,str(code))
    import thermal,evaluate
    from qualify import safe
    start=time.monotonic();out=Path(output)/case['case_id'];out.mkdir(parents=True,exist_ok=False)
    prior=json.loads((code/'prior.json').read_text());fineprior=copy.deepcopy(prior);fineprior['prediction_step_s']=.5
    _,_,tr,ss,est=thermal.run_case(case,config,prior)
    coarse=evaluate.evaluate_case(est,tr,ss,include_curves=False)
    for name,value in [('coarse-estimates',est)]:np.savez_compressed(out/(name+'.npz'),**value)
    (out/'coarse-summary.json').write_text(json.dumps(safe(ss),ensure_ascii=False,indent=2)+'\n')
    grid=evaluate.T_GRID_K.copy()
    try:
        evaluate.T_GRID_K=np.geomspace(300.,4.,6401)
        dense=evaluate.evaluate_case(est,tr,ss,include_curves=False)
    finally:evaluate.T_GRID_K=grid
    _,_,ft,fs,fe=thermal.run_case(dict(case,refined=True),config,fineprior)
    fine=evaluate.evaluate_case(fe,ft,fs,include_curves=False)
    common=est['time_s'][est['time_s']<=fe['time_s'][-1]]
    diff=est['q_mean_W'][:len(common)]-np.interp(common,fe['time_s'],fe['q_mean_W'])
    maxdiff=float(abs(diff).max()) if len(diff) else None
    valid_scores=coarse['A_cool'] is not None and dense['A_cool'] is not None
    griddiff=float(abs(coarse['A_cool']-dense['A_cool'])/max(abs(coarse['A_cool']),1e-12)) if valid_scores else None
    horizon_ok=bool(est['time_s'][0]==0. and fe['time_s'][0]==0. and fs['stop_time_s']>=ss['stop_time_s'])
    result={'case_id':case['case_id'],'coarse_status':coarse['status'],'fine_status':fine['status'],
       'coarse_A':coarse['A'],'fine_A':fine['A'],'coarse_A_cool':coarse['A_cool'],'fine_A_cool':fine['A_cool'],
       'grid_relative_difference':griddiff,'max_time_aligned_Q_change_W':maxdiff,
       'grid_pass':griddiff is not None and griddiff<=.02,
       'prediction_and_ODE_pass':maxdiff is not None and maxdiff<=.005 and horizon_ok,
       'full_horizon_check':horizon_ok,'full_horizon_rule':'both start at0, refined observed stop no earlier than coarse (conservative no-truncation guard)',
       'coarse_stop_s':ss['stop_time_s'],'fine_stop_s':fs['stop_time_s'],'wall_s':time.monotonic()-start}
    for n,v in [('coarse-estimates',est),('fine-estimates',fe)]:np.savez_compressed(out/(n+'.npz'),**v)
    for n,v in [('coarse-summary',ss),('fine-summary',fs),('comparison',result)]:
        (out/(n+'.json')).write_text(json.dumps(safe(v),ensure_ascii=False,indent=2)+'\n')
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--code',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();code=Path(a.code).resolve();out=Path(a.output).resolve()
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    manifest=json.loads((code/'source-hashes.json').read_text())
    for name,h in manifest.items():assert hashlib.sha256((code/name).read_bytes()).hexdigest()==h,name
    config=json.loads((code/'native-best-controller.json').read_text())
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if config_hash!='deb77fe42aac2af2c16aa617d2036539b69920044398665210b8ffa144358212':
        raise ValueError('Config does not match fixed native-tau-004 incumbent')
    cases=json.loads((code/'banks/dev.json').read_text())[::2]
    with cf.ProcessPoolExecutor(max_workers=min(4,a.workers)) as pool:
        rows=list(pool.map(one,[(code,c,config,out) for c in cases]))
    record={'status':'passed' if all(r['grid_pass'] and r['prediction_and_ODE_pass'] and r['coarse_status']=='complete' and r['fine_status']=='complete' for r in rows) else 'not_qualified',
       'cases':rows,'config':config,'scope':'frozen coefficients, predictiondt1to0.5 and ODEtolerance refinement; grid3201to6401; no claimed global optimum',
       'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'fixed_config_canonical_sha256':config_hash}
    (out/'refinement.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n');print(json.dumps(record,indent=2))
if __name__=='__main__':main()
