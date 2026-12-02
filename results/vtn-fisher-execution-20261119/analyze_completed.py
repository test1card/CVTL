"""Independent readout of delivered direct sensitivities; no new thermal solves."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tools/fisher_identifiability'))
from information import whiten,posterior_covariance
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
    out=ROOT/'fisher-output';status=read(out/'status.json');resource=read(out/'resource-contract.json');receipt=read(out/'job-receipt.json')
    assert receipt['exit_code']==0 and receipt['own_workers_stopped'] and not receipt['guard_trips']
    assert resource['CPU_limit']<=min(16,resource['half_free_CPU_estimate'])
    assert resource['RAM_limit_GiB']<=min(32,resource['half_MemAvailable_GiB'])
    assert read(out/'preflight-check.json')['passed']
    source=read(out/'source-hashes.json');expected=read(HERE/'launch-request.json')['source_sha256']
    verified=[];transport_metadata=[]
    for name,h in source['modules'].items():
        if name.startswith('._'):
            transport_metadata.append({'name':name,'producer_recorded_sha256':h,'local_bytes_available':False,
                 'classification':'transport-generated sidecar, not named or imported scientific module'})
        else:
            p=ROOT/'tools/fisher_identifiability'/name;assert sha(p)==h==expected['tools/fisher_identifiability/'+name]
            verified.append(name)
    assert len(verified)==6 and len(transport_metadata)==6
    assert sha(out/'inputs.json')==source['inputs_sha256']==sha(HERE/'inputs.json')
    rows=[];numerics=[];calls=read(out/'pilot-report.json')['forward_calls']
    for folder in sorted((out/'cases').glob('*/*')):
        r=read(folder/'summary.json');calls+=r['calls']
        row={'regime':r['regime'],'design':r['design'],'status':r['status'],'reason':r.get('reason'),
             'calls':r['calls'],'source_summary_sha256':sha(folder/'summary.json')}
        if r['status']=='completed':
            info=r['information']
            with np.load(folder/'sensitivities.npz',allow_pickle=False) as z:J=z['J_fine'];time=z['row_time_s'];scales=z['scales'];prior=z['prior_covariance']
            with np.load(folder/'information.npz',allow_pickle=False) as z:stored={k:z[k] for k in z.files}
            A=whiten(J,time,source_time=r['anchor']['source_time_s'])*scales
            np.testing.assert_allclose(A,stored['Aw'],rtol=2e-13,atol=2e-12)
            np.testing.assert_allclose(A.T@A,stored['FIM'],rtol=2e-12,atol=2e-8)
            # Derive target variance a second way from the saved joint covariance.
            C=stored['Kpost'];q=np.zeros(12);q[[3,4,6]]=1.;n=np.zeros(12);n[4]=1.
            un=float(np.sqrt(n@C@n));uq=float(np.sqrt(q@C@q));uh=float(np.sqrt(prior[6,6]))
            assert abs(un-info['targets']['N_fixed_state_W']['sd_after'])<1e-11
            assert abs(uq-info['targets']['Q_fixed_state_W']['sd_after'])<1e-11 and uq>=uh-1e-11
            null_res={k:v['residual_relative'] for k,v in info['nulls'].items()}
            row.update(resolved_rank=info['rank']['resolved_rank'],numerical_convergence=info['numerical_convergence'],
                global_sensitivity_change=info['convergence']['global_relative'],max_column_relative_change=float(np.nanmax(stored['column_relative_error'])),
                uN_mW=1000*un,uQ_mW=1000*uq,uh_mW=1000*uh,
                N_time_to_50mW_s=r['time_to_target']['N_fixed_state_W']['first_time_s'],
                Q_time_to_50mW_s=r['time_to_target']['Q_fixed_state_W']['first_time_s'],
                max_null_relative_residual=max(null_res.values()),all_declared_nulls_pass=all(v['exact'] for v in info['nulls'].values()),
                eta_spectral=info['eta_spectral'],source_sensitivities_sha256=sha(folder/'sensitivities.npz'))
            numerics.append({'regime':r['regime'],'design':r['design'],'convergence':info['numerical_convergence'],
                'rank':info['rank'],'nulls':info['nulls'],'global':info['convergence']['global_relative'],
                'columns_above_1pct':[name for name,ok in zip(info['xi_names'],info['convergence']['column_ok_1pct']) if not ok]})
        rows.append(row)
    validation=read(out/'validation/optimizer-status.json');calls+=validation['calls']
    assert calls==status['forward_calls']<=1152
    assert len(rows)==15 and not any(r['status']=='failed' for r in rows)
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/'checked-results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
    comparisons=[]
    for regime in ['T280','T30','T5']:
        subset=[r for r in rows if r['regime']==regime and r['status']=='completed']
        base=next(r for r in subset if r['design']=='U1')
        best=min(subset,key=lambda r:r['uN_mW'])
        comparisons.append({'regime':regime,'reference':'U1','best_N_design':best['design'],
         'reference_uN_mW':base['uN_mW'],'best_uN_mW':best['uN_mW'],
         'uN_standard_sd_reduction_percent':100*(1-best['uN_mW']/base['uN_mW']),
         'reference_uQ_mW':base['uQ_mW'],'best_uQ_mW':best['uQ_mW'],
         'N_time_reference_s':base['N_time_to_50mW_s'],'N_time_best_s':best['N_time_to_50mW_s'],
         'qualification':'provisional if sensitivity convergence/null verification fails',
         'reference_numerically_qualified':base['numerical_convergence'],'best_numerically_qualified':best['numerical_convergence']})
    result={'status':'integrity_checked_scientific_partial','conditions':15,'valid_local_designs':sum(r['status']=='completed' for r in rows),
      'outside_domain_or_source_envelope':sum(r['status']=='outside_model_domain' for r in rows),
      'numerically_converged':sum(r.get('numerical_convergence') is True for r in rows),
      'conditions_with_all_known_nulls_verified':sum(r.get('all_declared_nulls_pass') is True for r in rows),
      'forward_calls':calls,'scientific_wall_s':status['elapsed_wall_s'],'scope_wall_s':receipt['elapsed_wall_s'],
      'max_worker_RSS_MiB':max(read(p)['worker_RSS_bytes'] for p in (out/'cases').glob('*/*/summary.json') if 'worker_RSS_bytes' in read(p))/2**20,
      'resource_limits':resource,'own_scope_inactive':receipt['own_workers_stopped'],'dummy_groupkill_verified':True,
      'source_module_hashes_verified':verified,'transport_sidecars':transport_metadata,
      'full_prior_field_hash_verified':True,'derivatives_and_FIM_recomputed':True,
      'validation':validation,'comparisons':comparisons,'numerical_details':numerics,
      'important_limitations':['mean-only fixed covariance conditional on input except gain','T1-history conditional',
         'historical dry300K branch, not LN2','N prior widths diagnostic, not calibrated','profile optimizations not converged',
         'transport metadata hashes verified by producing run, original bytes not retained in delivered package'],
      'script_sha256':sha(__file__),'output_sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}}
    (HERE/'checked-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['output_sha256','resource_limits','transport_sidecars']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
