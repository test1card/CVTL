"""Measured qualification cases before baseline; writes beside prior results."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,json,time,resource,traceback,hashlib
import numpy as np
from thermal import run_case
HERE=Path(__file__).resolve().parent
def safe(x):
    if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [safe(v) for v in x]
    if isinstance(x,np.ndarray):return safe(x.tolist())
    if isinstance(x,np.generic):return safe(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seconds',type=int,default=120)
    p.add_argument('--case-index',type=int,default=0);p.add_argument('--controller',default='copper')
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    prior=json.loads((HERE/'prior.json').read_text());case=json.loads((HERE/'banks/qualification.json').read_text())[a.case_index]
    config={'controller':a.controller,'probe':False};start=time.monotonic();cpu=time.process_time()
    try:
        obs,cmd,truth,summary,est=run_case(case,config,prior,horizon_s=a.seconds)
        for name,data in [('observations',obs),('commands',cmd),('truth',truth),('estimates',est)]:
            np.savez_compressed(out/(name+'.npz'),**data)
        (out/'summary.json').write_text(json.dumps(safe(summary),ensure_ascii=False,indent=2)+'\n')
        result={'status':'completed','seconds_requested':a.seconds,'case_id':case['case_id'],
          'stop_time_s':summary['stop_time_s'],'terminal_reason':summary['terminal_reason'],
          'mean_error_W':float(np.mean(est['q_mean_W']-np.interp(est['time_s'],truth['time_s'],truth['cooling_w']))),
          'q_mean_final_W':float(est['q_mean_W'][-1]),'q_sd_final_W':float(est['q_sd_W'][-1]),
          'truth_q_final_W':float(truth['cooling_w'][-1]),'final_temperature':summary['final_k'],
          'posterior_updates':int(est['updates'][-1])}
    except Exception:
        result={'status':'failed','error':traceback.format_exc()}
    result.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,
       peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'qualification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['status']=='failed':raise SystemExit(1)
if __name__=='__main__':main()
