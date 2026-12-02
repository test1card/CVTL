"""One native, absolute-deadline Fisher job with kernel limits and kill proof."""
from pathlib import Path
import argparse,json,os,shutil,signal,subprocess,sys,threading,time,hashlib

def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def cpu():
    v=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]));return sum(v),v[3]
def active(pid):
    p=Path('/proc')/str(pid)/'stat'
    return p.exists() and p.read_text().split()[2] not in ('Z','X')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--inputs',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--bank',required=True);parser.add_argument('--deadline',type=float,default=0.)
    parser.add_argument('--no-wall-timeout',action='store_true',help='explicit owner override; finite work/resource guards still enforced')
    args=parser.parse_args()
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    if not args.no_wall_timeout and args.deadline<=time.time():raise TimeoutError('Expired immutable launch deadline')
    # Native recovery must use the same absolute input deadline, never now+75m.
    deadline=None if args.no_wall_timeout else min(args.deadline,time.time()+4500)
    a=cpu();time.sleep(2);b=cpu();n=len(os.sched_getaffinity(0));load=os.getloadavg()[0]
    idle=n*(b[1]-a[1])/max(1,b[0]-a[0]);free=max(0,min(idle,n-load))
    mem={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines()) if k=='MemAvailable'}
    cores=int(min(32,free//2));ram=int(min(64,mem['MemAvailable']//(2*1024**3)))
    if cores<1 or ram<2:raise RuntimeError('No permitted half-free allocation')
    if shutil.disk_usage(out).free<20*1024**3:raise RuntimeError('Disk floor')
    workers=min(cores,max(1,int((ram-1)/.75)))
    affinity=','.join(map(str,sorted(os.sched_getaffinity(0))[:cores]))
    ident=hashlib.sha256((str(out)+str(deadline)).encode()).hexdigest()[:10]
    unit='cvtl-fisher-predictive-'+ident
    resource={'status':'diagnostic','absolute_deadline_epoch':deadline,'CPU_limit':cores,'RAM_limit_GiB':ram,'workers':workers,
       'half_free_CPU_estimate':free/2,'half_MemAvailable_GiB':mem['MemAvailable']/2**31,
       'CPU_affinity':affinity,'threads_per_worker':1,'GPU_count':0,'max_new_output_GiB':4,
       'recover_after_deadline':False,'restart_policy':'no','unit':unit+'.scope','grant_basis':'user32CPU64GiBandno more than half measured free',
       'wall_timeout_enabled':not args.no_wall_timeout,'owner_removed_wall_timeout':args.no_wall_timeout,
       'finite_work_cap_model_calls':4000}
    write(out/'resource-contract.json',resource)
    # A real timeout proof: a3s service must kill both its parent and spawned child.
    probe=out/'dummy-proof.json';dummy=unit+'-killtest.service'
    code="import os,json,subprocess,time;from pathlib import Path;child=subprocess.Popen(['/usr/bin/sleep','60']); group=Path('/proc/self/cgroup').read_text().strip(); path=Path('/sys/fs/cgroup')/group.split(':',2)[2].lstrip('/'); rec={'parent_pid':os.getpid(),'child_pid':child.pid,'child_affinity':sorted(os.sched_getaffinity(child.pid)),'parent_affinity':sorted(os.sched_getaffinity(0)),'cgroup':group,'memory_max':(path/'memory.max').read_text().strip()}; Path("+repr(str(probe))+").write_text(json.dumps(rec));time.sleep(60)"
    unrelated=subprocess.Popen(['/usr/bin/sleep','20'])
    try:
        cmd=['systemd-run','--user','--quiet','--wait','--unit='+dummy,'--slice=cvtl-iteration2.slice',
           '--property=RuntimeMaxSec=3','--property=TimeoutStopSec=2','--property=KillMode=control-group',
           '--property=CPUAffinity='+affinity,'--property=MemoryMax='+str(ram)+'G','--property=MemorySwapMax=0',sys.executable,'-c',code]
        test=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
        proof=json.loads(probe.read_text());unrelated_alive=unrelated.poll() is None
        proof.update(timeout_exit_code=test.returncode,parent_stopped=not active(proof['parent_pid']),
             child_stopped=not active(proof['child_pid']),unrelated_control_alive=unrelated_alive)
        proof['passed']=proof['parent_stopped'] and proof['child_stopped'] and unrelated_alive and test.returncode!=0
        assert proof['passed'],'Kernel timeout/group-kill did not pass'
        assert len(proof['child_affinity'])<=cores and proof['parent_affinity']==proof['child_affinity']
        assert int(proof['memory_max'])<=ram*1024**3
        write(out/'preflight-check.json',proof)
    finally:
        unrelated.terminate();unrelated.wait(timeout=5)
        subprocess.run(['systemctl','--user','reset-failed',dummy],capture_output=True,timeout=10,check=False)
    env=dict(os.environ)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[key]='1'
    env['PYTHONDONTWRITEBYTECODE']='1';env['CUDA_VISIBLE_DEVICES']=''
    remaining=max(1,int(deadline-time.time())) if deadline is not None else None
    command=['systemd-run','--user','--scope','--quiet','--unit='+unit,'--slice=cvtl-iteration2.slice',
       '--property=MemoryMax='+str(ram)+'G','--property=MemoryHigh='+str(max(1,int(ram*.85)))+'G','--property=MemorySwapMax=0',
        '--property=TimeoutStopSec=5','taskset','-c',affinity,
       sys.executable,str(Path(__file__).with_name('run.py')),'execute','--inputs',str(Path(args.inputs).resolve()),
        '--bank',str(Path(args.bank).resolve()),'--output',str(out),'--workers',str(workers)]
    if deadline is not None:
        command.insert(command.index('taskset'),'--property=RuntimeMaxSec='+str(remaining))
        command+=['--deadline',str(deadline)]
    else:
        command.insert(command.index('taskset'),'--property=RuntimeMaxSec=infinity')
        command+=['--no-wall-timeout']
    complete=threading.Event();trips=[]
    def monitor():
        while not complete.wait(30):
            used=sum(p.stat().st_size for p in out.rglob('*') if p.is_file());free=shutil.disk_usage(out).free
            event={'time_epoch':time.time(),'output_bytes':used,'free_bytes':free}
            write(out/'monitor.json',event)
            if (deadline is not None and event['time_epoch']>=deadline) or used>4*1024**3 or free<20*1024**3:
                trips.append(event);subprocess.run(['systemctl','--user','stop',unit+'.scope'],capture_output=True,timeout=20);break
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    started=time.monotonic();receipt={'state':'running','resource':resource,'command':command,'preflight_passed':True}
    write(out/'job-receipt.json',receipt)
    try:
        p=subprocess.run(command,env=env,timeout=max(1,deadline-time.time()+5) if deadline is not None else None);exit_code=p.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(['systemctl','--user','stop',unit+'.scope'],capture_output=True,timeout=20);exit_code=124
    finally:complete.set();thread.join(timeout=2)
    state=subprocess.run(['systemctl','--user','show',unit+'.scope','--property=ActiveState,ControlGroup'],capture_output=True,text=True,timeout=15).stdout
    receipt.update(state='finished',exit_code=exit_code,elapsed_wall_s=time.monotonic()-started,guard_trips=trips,final_unit_properties=state,
          own_workers_stopped='ActiveState=active' not in state,automatic_restart=False)
    write(out/'job-receipt.json',receipt)
    if exit_code or trips:raise SystemExit(exit_code or 2)
if __name__=='__main__':main()
