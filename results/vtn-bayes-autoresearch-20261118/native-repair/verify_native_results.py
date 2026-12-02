"""Final analysis of delivered native metrics; leaves the scientific code intact."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).resolve().parents[1]/'native-results'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    summary=json.loads((OUT/'summary.json').read_text());data={}
    for rel,h in summary['source_hashes'].items():
        p=ROOT/rel;assert sha(p)==h,rel
        v=json.loads(p.read_text());data[v['candidate_id']]=v
    base=data['native-baseline-sdk2'];best=data[summary['best_candidate']]
    assert len(data)==12 and sum(v['status']=='complete' for v in data.values())==10
    assert base['n_valid']==best['n_valid']==8
    b={r['case_id']:r for r in base['case_results']};c={r['case_id']:r for r in best['case_results']}
    assert set(b)==set(c) and len(b)==8
    for v in data.values():
        assert v['prior_sha256']==base['prior_sha256'] and v['source_hashes']==base['source_hashes']
        if v['status']=='complete':
            assert all(r['status']=='complete' and r['steady']['passed'] for r in v['case_results'])
            expected=max(v['t_median_s']/base['t_median_s'],v['A']/base['A'])
            assert abs(expected-v['joint_time_accuracy_ratio'])<1e-12
    physics=sorted({r['physics_id'] for r in b.values()});assert len(physics)==4
    contrasts=[];rng=np.random.default_rng(20261118)
    for metric in ['t_case_s','A_cool','A_start','A_tail']:
        d=np.array([np.mean([c[k][metric]-b[k][metric] for k in b if b[k]['physics_id']==phi]) for phi in physics])
        draws=d[rng.integers(0,4,(9999,4))].mean(axis=1)
        contrasts.append({'metric':metric,'mean_difference_best_minus_baseline':float(d.mean()),
          'ci95_percentile':[float(v) for v in np.quantile(draws,[.025,.975])],
          'improved_physics':int((d<0).sum()),'n_physics':4,
          'scope':'post-selection descriptive development contrast; four clusters/two shared seeds, not independent confirmation'})
    result={'verification_passed':True,'completion':'partial','native_candidates':12,'valid_candidates':10,'paired_cases':8,
      'joint_recomputed':True,'source_hashes_verified':len(summary['source_hashes']),
      'worker_cpu_h':sum(d['worker_cpu_s'] for d in data.values())/3600,
      'total_scientific_wall_s':sum(d['wall_s'] for d in data.values()),
      'paired_descriptive_contrasts':contrasts,'numerical_refinement':'not_completed',
      'fresh_native_confirmation':'SSH operation timed out before scientific execution, no artifacts',
      'global_optimality_certificate':False,'no_further_improvement_proved':False,
      'study_metric_floor':'tail phase gauge-dominated; A is mixed scale not universal relative percentage',
      'script_sha256':sha(__file__)}
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
