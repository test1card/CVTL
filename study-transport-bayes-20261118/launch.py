"""Native study command: constrain its child on the already-authorized SSH host.

No fallback dispatch, no host configuration or compute-history modification.
Invoked remotely by study.start; a foreground scope preserves tracking environment.
"""
from pathlib import Path
import argparse,json,math,os,shutil,subprocess,sys,threading,time,hashlib
HERE=Path(__file__).resolve().parent

def readcpu():
    values=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(values),values[3]
def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidate',required=True)
    args,rest=parser.parse_known_args();rest=rest[1:] if rest and rest[0]=='--' else rest
    if not all(c.isalnum() or c in '-_' for c in args.candidate):raise ValueError('Invalid candidate id')
    if not Path('/proc/stat').exists():raise RuntimeError('SSH Linux target required')
    before=readcpu();time.sleep(2);after=readcpu()
    n=len(os.sched_getaffinity(0));idle=n*(after[1]-before[1])/max(1,after[0]-before[0])
    cpu=int(min(90,max(0,min(idle,n-os.getloadavg()[0]))//2))
    mem={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines()) if k=='MemAvailable'}
    memory=int(min(108,mem['MemAvailable']//(2*1024**3)))
    if cpu<1 or memory<2:raise RuntimeError('Less than one CPU or 2 GiB within half-free allocation')
    if shutil.disk_usage(HERE).free<20*1024**3:raise RuntimeError('Insufficient free output space')
    workers=max(1,min(cpu,int(.8*memory),8))
    # Strip supplied worker count; the measured envelope owns it.
    if '--workers' in rest:
        i=rest.index('--workers');requested=int(rest[i+1]);rest=rest[:i]+rest[i+2:];workers=min(workers,requested)
    stamp=hashlib.sha256((str(HERE)+args.candidate+str(time.time_ns())).encode()).hexdigest()[:10]
    unit='cvtl-bayes-'+stamp+'.scope';affinity=f'0-{cpu-1}' if cpu>1 else '0'
    command=['systemd-run','--user','--scope','--quiet','--unit='+unit,'--slice=cvtl-iteration2.slice',
      '--property=MemoryMax='+str(memory)+'G','--property=MemoryHigh='+str(max(1,int(memory*.9)))+'G',
      '--property=MemorySwapMax=0','--property=RuntimeMaxSec=5400',
      'taskset','-c',affinity,sys.executable,str(HERE/'train.py'),*rest,'--workers',str(workers)]
    env=dict(os.environ)
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
    env['PYTHONDONTWRITEBYTECODE']='1';env['CUDA_VISIBLE_DEVICES']=''
    output=HERE/'dispatch'/args.candidate
    receipt={'plane':'native_study_command','candidate':args.candidate,'unit':unit,
       'started_utc_epoch':time.time(),'cpu_affinity':affinity,'workers':workers,
       'memory_max_GiB':memory,'cpu_half_free_before_cap':min(idle,n-os.getloadavg()[0])/2,
       'memory_available_bytes':mem['MemAvailable'],'completion':'running','resource_limits_not_exclusive':True}
    atomic(output/'job-receipt.json',receipt)
    start=time.monotonic();finished=threading.Event();guard_errors=[]
    def monitor():
        while not finished.wait(300):
            used=sum(p.stat().st_size for p in (HERE/'runs').rglob('*') if p.is_file()) if (HERE/'runs').exists() else 0
            free=shutil.disk_usage(HERE).free
            record={'elapsed_s':time.monotonic()-start,'output_bytes':used,'free_bytes':free,'unit':unit}
            atomic(output/'monitor.json',record)
            if used>100*1024**3 or free<20*1024**3 or record['elapsed_s']>5400:
                guard_errors.append(record)
                subprocess.run(['systemctl','--user','stop',unit],timeout=30,check=False)
                break
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    p=subprocess.run(command,cwd=HERE,env=env,timeout=5450)
    finished.set();thread.join(timeout=2)
    receipt.update(completion='complete' if p.returncode==0 and not guard_errors else 'partial',
                   exit_code=p.returncode,elapsed_s=time.monotonic()-start,guard_errors=guard_errors)
    atomic(output/'job-receipt.json',receipt)
    raise SystemExit(p.returncode if not guard_errors else 2)
if __name__=='__main__':main()
