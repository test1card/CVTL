"""Native result ledger from delivered immutable metrics, not SDK reconstruction."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    transport=ROOT/'study-transport-bayes-20261118'
    paths=sorted((transport/'runs').glob('native-*/metrics.json'))
    recovered=HERE/'native-deliveries/native-posterior-001/runs/native-posterior-001/metrics.json'
    if recovered.exists():paths.append(recovered)
    cases={}
    for path in paths:
        d=json.loads(path.read_text())
        if d.get('bank')!='dev':continue
        key=d['candidate_id']
        if key in cases:assert cases[key][1]==d,'Conflicting same run';continue
        cases[key]=(path,d)
    baseline=json.loads((transport/'baseline.json').read_text())
    assert baseline['status']=='complete'
    rows=[];valid=[]
    for key,(path,d) in cases.items():
        assert d['prior_sha256']==baseline['prior_sha256'] and d['source_hashes']==baseline['source_hashes']
        row={'candidate_id':key,'family':d['config']['controller'],'probe':d['config'].get('probe',False),
             'status':d['status'],'valid_cases':d['n_valid'],'total_cases':d['n_expected'],
             'joint':d['joint_time_accuracy_ratio'] if d['status']=='complete' else None,
             'time_s':d['t_median_s'],'A_cool':d['A_cool'],'A_start':d['A_start'],'A_tail':d['A_tail'],'A':d['A'],
             'wall_s':d['wall_s'],'worker_cpu_s':d['worker_cpu_s'],'metrics_sha256':sha(path)}
        rows.append(row)
        if d['status']=='complete':valid.append((path,d))
    best=min(valid,key=lambda v:(v[1]['joint_time_accuracy_ratio'],v[1]['A'],v[1]['t_median_s']))
    keys=['t_median_s','A_cool','A_start','A_tail']
    front=[d['candidate_id'] for _,d in valid if not any(all(v[k]<=d[k] for k in keys) and any(v[k]<d[k] for k in keys) for _,v in valid)]
    out=HERE/'native-results';out.mkdir(exist_ok=True)
    with (out/'native-results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    b=best[1]
    report={'native_scientific_candidates':len(rows),'valid_candidates':len(valid),
       'failed_candidates':len(rows)-len(valid),'best_candidate':b['candidate_id'],'best_config':b['config'],
       'best_joint':b['joint_time_accuracy_ratio'],'baseline_joint':1.,
       'model_time_h_baseline':baseline['t_median_s']/3600,'model_time_h_best':b['t_median_s']/3600,
       'time_reduction_percent':100*(1-b['t_median_s']/baseline['t_median_s']),
       'cooldown_RMS_reduction_percent':100*(1-b['A_cool']/baseline['A_cool']),
       'joint_improvement_percent':100*(1-b['joint_time_accuracy_ratio']),
       'pareto_candidate_ids':front,'baseline_prior_sha256':baseline['prior_sha256'],
       'meanings':'A mixed absolute-relative scale max(abs(Qtrue),0.1W), not universal percent; dev bank reused, no global certificate',
       'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p,_ in cases.values()},'script_sha256':sha(__file__)}
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'best-controller.json').write_text(json.dumps(b['config'],indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_hashes'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
