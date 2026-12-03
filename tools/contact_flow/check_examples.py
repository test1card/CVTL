"""Sealed-checker entry: attach the closed-form oracle after estimator publication."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('package');p.add_argument('--label',default='v2');a=p.parse_args();root=Path(a.package);truth=json.loads((root/'checker-private/truth.json').read_text());rows=[];summaries=[]
    for ident,directory in [('analytic','regression'),('bench','bench-regression'),('analytic','gaussian-regression')]:
        before=sha(root/directory/'windows.json');actual=json.loads((root/directory/'windows.json').read_text());expected=truth['cases'][ident]['windows'];errors=[]
        for row in actual:
            want=expected[row['window_id']];assert row['status']=='conditional_estimate'
            for key in ['E_h_J','E_B_J','delta_H_object_J','qc_W','T2_min_K','T2_mean_K','T2_max_K','Tf_mean_K','T1_mean_K']:
                assert abs(row[key]-want[key])<1e-9,(ident,key,row[key],want[key])
            error=row['qc_W']-want['qc_W'];errors.append(error)
            rows.append({'case':directory,'window_id':row['window_id'],'qc_true_W':want['qc_W'],'error_W':error,
               'covered':row['lower_W']<=want['qc_W']<=row['upper_W'],
               'contained_with_1e_9_W_arithmetic_tolerance':row['lower_W']-1e-9<=want['qc_W']<=row['upper_W']+1e-9})
        assert before==sha(root/directory/'windows.json')
        selected=[v for v in rows if v['case']==directory];summaries.append({'case':directory,'windows':len(actual),'max_abs_error_W':float(max(abs(e) for e in errors)),
            'RMSE_W':float(np.sqrt(np.mean(np.asarray(errors)**2))),'raw_interval_containment_count':sum(v['covered'] for v in selected),
            'arithmetic_tolerance_containment_count':sum(v['contained_with_1e_9_W_arithmetic_tolerance'] for v in selected),
            'containment_meaning':'model-conditional probability interval only for gaussian-regression; zero-width deterministic results have floating-point endpoint roundoff',
            'estimator_output_sha256':before})
    missing=json.loads((root/'missing-regression/windows.json').read_text());unknown=json.loads((root/'unknown-regression/windows.json').read_text())
    assert sum(r['qc_W'] is None for r in missing)==8
    assert all(r['qc_W'] is None and 'unknown_object_background' in r['reasons'] and r['measurable_combination_W'] is not None for r in unknown)
    with (root/f'checker-private/analytic-window-check-{a.label}.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'status':'passed','cases':summaries,'missing_invalid_windows':8,'unknown_background_invalid_windows':len(unknown),
       'independent_samples':'two closed-form synthetic fixtures, not14independentassemblies','oracle_is_not_estimator_input':True,
       'truth_sha256':sha(root/'checker-private/truth.json'),'checker_sha256':sha(__file__)}
    (root/f'checker-private/verification-{a.label}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
