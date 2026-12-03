"""Compare each law's own window errors on shared temperature support.

Two error tapes on one assembly are not independent physical replications.
Scenario containment is reported separately from probability coverage.
"""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
BINS=np.array([4.,6.,10.,20.,30.,50.,100.,150.,200.,250.,300.])
LABELS={'F':'Свободное охлаждение','U1-base':'Медная виртуальная тепловая нагрузка'}
def inside_bin(T,i):return T is not None and BINS[i]<=T and (T<BINS[i+1] or i==len(BINS)-2 and T<=BINS[i+1])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(p,rows):
    if not rows:return
    with p.open('x',newline='') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('pilot');p.add_argument('--output',required=True);a=p.parse_args();root=Path(a.pilot);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    summary=json.loads((root/'summary.json').read_text());merged=[];case_rows=[];sources={}
    for case in summary['cases']:
        path=root/'runs'/case['id'];record=json.loads((path/'case.json').read_text()) if (path/'case.json').exists() else case
        seed=int(case['id'].split('-')[2]);law='F' if case['id'].endswith('-F') else 'U1-base'
        window_file=path/'public-analysis/windows.json';oracle_file=path/'truth-private/window-comparison.csv'
        valid_count=0;total=0
        if window_file.exists() and oracle_file.exists():
            sources[str(window_file.relative_to(root))]=sha(window_file);sources[str(oracle_file.relative_to(root))]=sha(oracle_file)
            oracle={v['window_id']:v for v in csv.DictReader(oracle_file.open())}
            for window in json.loads(window_file.read_text()):
                ref=oracle[window['window_id']];qref=float(ref['qc_true_W']) if ref['qc_true_W'] else None
                r={k:window.get(k) for k in ['window_id','a_s','b_s','L_s','available_at_s','T2_min_K','T2_mean_K','T2_max_K','Tf_mean_K','T1_mean_K','E_h_J','E_B_J','delta_H_object_J','qc_W','lower_W','upper_W','status','saturation','origin_kind']}
                r.update(case_id=case['id'],seed=seed,law_id=law,law_name=LABELS[law],qc_true_W=qref,
                    error_W=window['qc_W']-qref if window['qc_W'] is not None and qref is not None else None,
                    reasons=';'.join(window['reasons']),interval_kind=window['uncertainty_method'],
                    temperature_width_K=window.get('T2_max_K',0)-window.get('T2_min_K',0) if window.get('T2_max_K') is not None and window.get('T2_min_K') is not None else None)
                total+=1;valid_count+=r['error_W'] is not None;merged.append(r)
        case_rows.append({'case_id':case['id'],'seed':seed,'law_name':LABELS[law],'status':case['status'],
            'scientific_valid':bool(record.get('flags',{}).get('scientific_valid',False)),
            'target4_reached':bool(record.get('flags',{}).get('target4_reached',False)),
            'steady':bool(record.get('flags',{}).get('steady',False)),
            'stop_time_s':record.get('stop_time_s'),'wall_s':record.get('wall_s'),
            'peak_RSS_bytes':record.get('peak_rss_bytes'),'bytes':record.get('bytes'),
            'windows_all_lengths':total,'valid_with_reference':valid_count,'invalid_or_no_reference':total-valid_count})
    requested={c['id'] for c in summary['cases']};support={}
    for i in range(len(BINS)-1):
        subset=[r for r in merged if r['L_s']==12 and r['error_W'] is not None and inside_bin(r['T2_mean_K'],i)]
        support[i]={r['case_id'] for r in subset}
    common=[i for i,ids in support.items() if ids==requested and len(requested)==4];bins=[]
    for case in case_rows:
        for i in range(len(BINS)-1):
            selected=[r for r in merged if r['case_id']==case['case_id'] and r['L_s']==12 and r['error_W'] is not None and inside_bin(r['T2_mean_K'],i)]
            error=np.array([r['error_W'] for r in selected]);width=[r['upper_W']-r['lower_W'] for r in selected]
            bins.append({'case_id':case['case_id'],'law_name':case['law_name'],'seed':case['seed'],
               'T2_low_K':BINS[i],'T2_high_K':BINS[i+1],'common_support_all_four':i in common,'valid_windows':len(selected),
               'RMSE_mW':float(np.sqrt(np.mean(error**2))*1000) if len(error) else None,
               'mean_signed_error_mW':float(error.mean()*1000) if len(error) else None,
               'p95_absolute_error_mW':float(np.quantile(abs(error),.95)*1000) if len(error) else None,
               'mean_scenario_width_mW':float(np.mean(width)*1000) if width else None,
               'scenario_containment':sum(r['lower_W']<=r['qc_true_W']<=r['upper_W'] for r in selected)/len(selected) if selected else None,
               'median_temperature_width_K':float(np.median([r['temperature_width_K'] for r in selected])) if selected else None})
    # Strict shared support: a point is present only if all four public window
    # tables contain a valid12s interval covering it. No bridging across gaps.
    grid=np.geomspace(4.,300.,401);mapped=[];common_nodes=[]
    for T in grid:
        chosen=[]
        for case in case_rows:
            eligible=[r for r in merged if r['case_id']==case['case_id'] and r['L_s']==12 and r['qc_W'] is not None
                and r['T2_min_K'] is not None and r['T2_max_K'] is not None and r['T2_min_K']<=T<=r['T2_max_K']]
            if not eligible:break
            # Only measured temperatures/quality choose the window, never truth.
            chosen.append(min(eligible,key=lambda r:(r['temperature_width_K'],abs(r['T2_mean_K']-T),r['window_id'])))
        if len(chosen)==4:
            common_nodes.append(float(T))
            for r in chosen:mapped.append({'T2_grid_K':float(T),**r})
    table(out/'windows-with-reference.csv',merged);table(out/'case-summary.csv',case_rows);table(out/'temperature-bin-comparison.csv',bins)
    table(out/'common-grid-comparison.csv',mapped)
    result={'planned':summary['planned'],'completed':summary['completed'],'unusable':summary['unusable'],'scientific_valid':summary['scientific_valid'],
       'physical_assemblies':1,'paired_error_tapes':2,'common_temperature_bins_K':[[float(BINS[i]),float(BINS[i+1])] for i in common],
       'estimation_rows':len(merged),'cases':case_rows,'input_sha256':sources,'script_sha256':sha(__file__),
       'temperature_grid_nodes':401,'strict_common_grid_nodes':len(common_nodes),'strict_common_T2_grid_K':common_nodes,
       'strict_selection':'valid12s measured interval covers node; minimum temperature width, then distance to measured mean, then window_id; no truth-based choice or interpolation',
       'strict_target':'own window-average flux error, not instantaneous flux at grid node; temperature width remains attached',
       'interpretation':'descriptive own-error comparison on shared bins; overlapping windows are not independent experiments; no coverage guarantee or threshold-based success claim',
       'next_law_for_first_trial':'owner selects free cooling or a simple qualified law; this four-case diagnostic does not authorize a new controller'}
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
