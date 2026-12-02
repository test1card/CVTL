"""One candidate per study run, shared prior/evaluator; durable per-case checkpoints."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse,concurrent.futures as cf,hashlib,json,resource,sys,time,traceback
from pathlib import Path
import numpy as np
from thermal import run_case
from qualify import safe
HERE=Path(__file__).resolve().parent
METRIC='joint_time_accuracy_ratio'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    with tmp.open('w') as f:json.dump(safe(v),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def save_npz(p,v):
    p=Path(p);tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**v)
    tmp.replace(p)
def frozen_identity():
    files=list(HERE.glob('*.py'))+[HERE/'prior.json',HERE/'protocol.json']+list((HERE/'banks').glob('*.json'))
    return {str(p.relative_to(HERE)):sha(p) for p in files}

def case_worker(arguments):
    from evaluate import evaluate_case
    case,config,prior,output,identity=arguments;out=Path(output)/case['case_id']
    path=out/'metrics.json';signature=digest({'case':case,'config':config,'prior':prior,'code':identity})
    if path.exists():
        result=read(path)
        if result['signature']!=signature:raise ValueError('Checkpoint does not match exact frozen inputs')
        return result
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic();cpu=time.process_time()
    try:
        obs,commands,truth,summary,estimates=run_case(case,config,prior)
        result=evaluate_case(estimates,truth,summary)
        curves=result.pop('curves',{})
        save_npz(out/'observations.npz',obs);save_npz(out/'commands.npz',commands)
        save_npz(out/'estimates.npz',estimates)
        # Truth is kept in a separately named scoring file, never passed to estimator.
        save_npz(out/'truth-scoring.npz',truth)
        if curves:save_npz(out/'scored-curves.npz',curves)
        atomic(out/'summary.json',summary)
        result.update(case_id=case['case_id'],physics_id=case['scenario']['physics_id'],model=case['scenario']['model'],seed=case['seed'])
        result['output_hashes']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='metrics.json' and not p.name.endswith('.partial')}
    except Exception:
        result={'status':'invalid','case_id':case['case_id'],'error':traceback.format_exc(),
          'physics_id':case['scenario']['physics_id'],'model':case['scenario']['model'],'seed':case['seed']}
    result.update(signature=signature,cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-start,
      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    atomic(path,result);return result

def update_pareto(candidate):
    path=HERE/'pareto.json';archive=read(path) if path.exists() else {'all_complete':[],'front':[]}
    if candidate.get('status')!='complete':return
    entry={k:candidate[k] for k in ('candidate_id','config','t_median_s','A_cooldown','A_start','A_tail','A','joint_time_accuracy_ratio')}
    archive['all_complete']=[e for e in archive['all_complete'] if e['candidate_id']!=entry['candidate_id']]+[entry]
    keys=('t_median_s','A_cooldown','A_start','A_tail')
    archive['front']=[v for v in archive['all_complete'] if not any(all(w[k]<=v[k] for k in keys) and any(w[k]<v[k] for k in keys) for w in archive['all_complete'])]
    atomic(path,archive)

def verify(mode):
    base=read(HERE/'baseline.json');assert base['status']=='complete' and base['A']>0 and base['t_median_s']>0
    identity=frozen_identity();assert base['source_hashes']==identity
    runs=list((HERE/'runs').glob('*/metrics.json'));assert runs
    for path in runs:
        result=read(path)
        assert result['prior_sha256']==sha(HERE/'prior.json')
        assert result['source_hashes']==identity
        for case in result['case_results']:
            directory=path.parent/'cases'/case['case_id']
            for name,h in case.get('output_hashes',{}).items():assert sha(directory/name)==h
    if mode=='verify-final':
        front=read(HERE/'pareto.json');assert front['front']
        op=read(HERE/'optimality-assessment.json')
        assert op['global_optimality_certificate'] is False and op['completion'] in ('complete','partial')
    print(json.dumps({'verification_passed':True,'mode':mode,'runs':len(runs),'scope':'file consistency; not global optimality'}))

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['candidate','confirm','qualify','verify','verify-search','verify-final'],default='candidate')
    p.add_argument('--config',default=str(HERE/'configs/baseline.json'));p.add_argument('--config-json')
    p.add_argument('--output');p.add_argument('--candidate-id');p.add_argument('--workers',type=int,default=8)
    p.add_argument('--baseline-file',help='fresh confirmation reference; never used to tune dev')
    p.add_argument('--untracked',action='store_true',help='qualification or explicitly declared fallback only')
    args=p.parse_args()
    if args.mode.startswith('verify'):verify(args.mode);return
    expected=read(HERE/'source-hashes.json')
    for name,h in expected.items():
        if sha(HERE/name)!=h:raise ValueError('Frozen source differs: '+name)
    from evaluate import aggregate_cases
    config=json.loads(args.config_json) if args.config_json else read(args.config)
    if args.mode=='confirm':
        if not args.untracked:raise ValueError('Fresh confirmation is not a comparable study optimization run')
        if config.get('role')!='baseline' and not args.baseline_file:
            raise ValueError('Fresh candidate requires its same-fresh-bank baseline file')
    prior=read(HERE/'prior.json');identity=frozen_identity()
    candidate=args.candidate_id or digest(config)[:12]
    if not all(c.isalnum() or c in '-_' for c in candidate):raise ValueError('Unsafe candidate id')
    out=Path(args.output) if args.output else HERE/'runs'/candidate
    if (out/'metrics.json').exists():raise FileExistsError('One execution per completed candidate')
    out.mkdir(parents=True,exist_ok=True)
    bank='qualification' if args.mode=='qualify' else 'fresh' if args.mode=='confirm' else 'dev'
    cases=read(HERE/'banks'/f'{bank}.json')
    if args.mode=='qualify':
        # Qualification explicitly includes the largest A1 of the available qualification bank.
        maxphi=max(cases,key=lambda r:r['scenario']['A1_factor'])['scenario']['physics_id']
        cases=[r for r in cases if r['scenario']['physics_id']==maxphi and r['seed']==cases[0]['seed']]
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()
    workers=max(1,min(args.workers,len(cases),available,90))
    track=None
    if not args.untracked:
        import openscience_track as track
        track.init(config=config)
    baseline=read(args.baseline_file) if args.baseline_file else read(HERE/'baseline.json') if (HERE/'baseline.json').exists() else None
    if baseline is not None and baseline['source_hashes']!=identity:
        raise ValueError('Cannot compare candidates with changed estimator, metric, bank or prior code')
    if config.get('role')!='baseline' and baseline is None and args.mode!='qualify':raise ValueError('Valid baseline required')
    start=time.monotonic();results=[]
    atomic(out/'config.json',{'candidate_id':candidate,'config':config,'prior_sha256':sha(HERE/'prior.json'),'source_hashes':identity,'bank':bank})
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(case_worker,(case,config,prior,str(out/'cases'),identity)):case for case in cases}
        for future in cf.as_completed(futures):
            result=future.result();results.append(result)
            atomic(out/'status.json',{'state':'running','finished':len(results),'total':len(cases),'elapsed_s':time.monotonic()-start,
               'failed':sum(r.get('status')!='complete' for r in results)})
            if track:track.log({'cases_done':len(results),'case_failures':sum(r.get('status')!='complete' for r in results)},step=len(results))
    if args.mode=='confirm':
        if config.get('role')!='baseline' and baseline.get('bank')!='fresh':raise ValueError('Cannot compare fresh to development baseline')
        by_model={}
        for model in ('M0','M1'):
            subset=[r for r in results if r['model']==model]
            base_model=None if config.get('role')=='baseline' else baseline['by_model'][model]
            if base_model is not None:
                expected_ids={c['case_id'] for c in baseline['case_results'] if c['model']==model}
                if expected_ids!={r['case_id'] for r in subset}:raise ValueError('Fresh paired population mismatch')
            by_model[model]=aggregate_cases(subset,base_model,n_expected=16)
        aggregated={'status':'complete' if all(v['status']=='complete' for v in by_model.values()) else 'invalid',
                    'by_model':by_model,'comparison':'same fresh bank; M0/M1 separately','not_study_ranking':True}
    else:
        aggregated=aggregate_cases(results,baseline if config.get('role')!='baseline' else None,n_expected=len(cases))
    aggregated.update(candidate_id=candidate,config=config,bank=bank,prior_sha256=sha(HERE/'prior.json'),
       source_hashes=identity,case_results=results,wall_s=time.monotonic()-start,
       worker_cpu_s=sum(r['cpu_s'] for r in results),max_worker_rss_bytes=max(r['peak_rss_bytes'] for r in results),
       study_id='stu_1eb89a9bc001zpIGVI0cGzgImK',native_tracking=not args.untracked)
    atomic(out/'metrics.json',aggregated)
    if args.mode=='candidate' and config.get('role')=='baseline' and aggregated['status']=='complete':
        if (HERE/'baseline.json').exists():raise FileExistsError('Baseline cannot be overwritten')
        atomic(HERE/'baseline.json',aggregated)
    if args.mode=='candidate':update_pareto(aggregated)
    atomic(out/'status.json',{'state':'finished','status':aggregated['status'],'finished':len(results),'total':len(cases),'elapsed_s':time.monotonic()-start})
    if track:
        score=float(aggregated[METRIC]);track.log({METRIC:score,'A':aggregated.get('A',0.),'time_s':aggregated.get('t_median_s',0.)},step=len(cases)+1)
        track.summary[METRIC]=score;track.summary['result_status']=aggregated['status'];track.finish()
    print(json.dumps(safe({k:v for k,v in aggregated.items() if k not in ('case_results','source_hashes')}),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
