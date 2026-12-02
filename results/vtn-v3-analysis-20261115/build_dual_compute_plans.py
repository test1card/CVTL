"""Two proposed compute plans, exact conditional acceptance bounds, observed cost base.

No new experiments or test cases are drawn. All reported counts and resource
summaries come from this end-to-end script. Existing plans and results remain.
"""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta,binom

OUT=Path(__file__).parent


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(n,k):
    alpha=.025/k
    possible=np.arange(n)
    lowers=beta.ppf(alpha,n-possible,possible+1)
    failures=int(possible[lowers>=.95].max())
    wins=next(w for w in range(1,n+1) if float(beta.ppf(alpha,w,n-w+1))>.5)
    # Independent binomial-tail inversion verifies both integer boundaries.
    assert binom.sf(n-failures-1,n,.95)<=alpha
    assert binom.sf(n-failures-2,n,.95)>alpha
    assert binom.sf(wins-1,n,.5)<=alpha and binom.sf(wins-2,n,.5)>alpha
    p98=float(binom.cdf(failures,n,.02));p99=float(binom.cdf(failures,n,.01))
    win60=float(binom.sf(wins-1,n,.60))
    return dict(regimes=k,independent_cases_per_regime=n,reliability_target=.95,
                familywise_alpha=.05,alpha_reliability=.025,alpha_utility=.025,alpha_per_claim=alpha,
                maximum_failures_per_regime=failures,minimum_useful_wins_per_regime=wins,
                confidence_lower_at_fail_boundary=float(lowers[failures]),
                confidence_lower_one_extra_failure=float(lowers[failures+1]),
                winprob_lower_at_boundary=float(beta.ppf(alpha,wins,n-wins+1)),
                per_regime_power_if_true98pct=p98,joint_regime_power_lower_if_true98pct=max(0,1-k*(1-p98)),
                joint_regime_power_lower_if_true99pct=max(0,1-k*(1-p99)),
                per_regime_utility_power_if_true60pct=win60,
                joint_utility_power_lower_if_true60pct=max(0,1-k*(1-win60)),
                meaning='Exact one-sided Clopper-Pearson bounds withBonferroni overK reliability andK utilityclaims; oneprimaryA andoneB frozenbeforetest; iidcompletecase withinregime,pairedarms',
                power_assumptions='98% qualitysuccess and60% usefulwins are planningalternatives,not estimatesfrompilot',
                no_claim='No real-hardware probability without validatedphysicaldistribution; no forallcontinuousbox guarantee')


def phase(id,description,arms,regimes,points,seeds,numerics=1):
    return dict(phase=id,purpose=description,arms=arms,regimes=regimes,physical_cases=points,
                observation_seeds=seeds,numerical_modes=numerics,
                trajectories=arms*regimes*points*seeds*numerics)


def main():
    paths=[OUT/'dual-compute-plans.json',OUT/'serv2-max-phases.csv',OUT/'omarchy-pc-phases.csv']
    if any(p.exists() for p in paths):raise FileExistsError('Use a new design version')
    server=[
        phase('S0','Numerical,causal,map,andexportqualification',4,6,1,1,2),
        dict(phase='S1',purpose='Saturation192 +tail96 +control112 +numeric16',arms=None,regimes=None,
             physical_cases=None,observation_seeds=None,numerical_modes=None,trajectories=416),
        phase('S2','2W-onlytuning:4fixed +4PI +4observer',12,4,32,2),
        phase('S3','Frozen transfer diagnostic atall12regimes',6,12,16,2),
        phase('S4','Deterministic physical/structural stress',6,12,16,1),
        phase('S5','96cases,fixedpower/closedloop,base/refined',1,96,2,1,2),
        phase('S6','Closed final comparison',6,12,1280,1),
    ]
    pc=[
        phase('L0','2Wnominal/hardphysics,M0/M1,3controls,base/refined',3,2,2,1,2),
        phase('L1','10causalvariants,3physics,2models,2seeds',10,2,3,2),
        phase('L2','2WshapeA:8controls/gainoptions,12physics,M0/M1',8,2,12,2),
        phase('L3','FrozenA,B,reference across3capacities andM0/M1',3,6,8,2),
        phase('L4','ShapeB deterministic stress,4controls,3capacities,M0/M1',4,6,16,1),
        phase('L5','24cases,fixedpower/closedloop,base/refined',1,24,2,1,2),
        phase('L6','ClosedA/B only,shapeA,3capacities,M0/M1',2,6,896,1),
    ]
    assert [p['trajectories'] for p in server]==[48,416,3072,2304,1152,384,92160]
    assert [p['trajectories'] for p in pc]==[24,120,384,288,384,96,10752]
    for phases in [server,pc]:
        c=0
        for p in phases:
            c+=p['trajectories'];p['cumulative_trajectories']=c
    assert server[-1]['cumulative_trajectories']==99536
    assert pc[-1]['cumulative_trajectories']==12048
    for path,rows in [(paths[1],server),(paths[2],pc)]:
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    snapshot=OUT/'published-snapshot.json.gz'
    source=json.loads(gzip.decompress(snapshot.read_bytes()))
    resource={}
    for name in ['MECHANISM_N','MECHANISM_X','N1_SCREEN','N2']:
        ss=source['series'][name]['summaries']
        measured=[s['data']['resources'] for s in ss if s['data'].get('resources')]
        assert len(measured)==len(ss)
        r=dict(n=len(measured),outcomes={})
        for field in ['cpu_s','wall_s','peak_rss_bytes','export_bytes']:
            v=np.array([p[field] for p in measured],dtype=float)
            r[field]=dict(mean=float(v.mean()),p50=float(np.median(v)),p90=float(np.quantile(v,.9)),max=float(v.max()),sum=float(v.sum()))
        for outcome in ['steady','horizon']:
            rr=[s['data']['resources'] for s in ss if s['data']['terminal_reason']==outcome]
            if rr:r['outcomes'][outcome]=dict(n=len(rr),mean_cpu_s=float(np.mean([x['cpu_s'] for x in rr])),
                                              median_cpu_s=float(np.median([x['cpu_s'] for x in rr])),
                                              mean_export_bytes=float(np.mean([x['export_bytes'] for x in rr])))
        resource[name]=r
    cost=[]
    for name,phases,workers in [('serv2',server,[64,128,256]),('omarchy',pc,[8,10,12])]:
        for nworker in workers:
            for mean_s in [120.,600.,resource['N2']['cpu_s']['mean']]:
                row=dict(plan=name,workers=nworker,reference_cpu_s_per_run=mean_s,
                         baseline='archivedN2mean' if mean_s==resource['N2']['cpu_s']['mean'] else 'hypothetical',
                         full_ideal_hours=phases[-1]['cumulative_trajectories']*mean_s/(nworker*3600),
                         first_two_phases_ideal_hours=phases[1]['cumulative_trajectories']*mean_s/(nworker*3600),
                         pre_final_ideal_hours=phases[-2]['cumulative_trajectories']*mean_s/(nworker*3600))
                cost.append(row)
    storage=[]
    for name,phases in [('serv2',server),('omarchy',pc)]:
        for mib in [40.,100.]:
            n=phases[-1]['cumulative_trajectories']
            storage.append(dict(plan=name,assumed_MiB_per_run=mib,raw_TiB=n*mib/2**20,
                                with30pct_workspace_TiB=n*mib*1.3/2**20,
                                not_a_measured_prediction=True))
    maxstat=stats(1280,12);pcstat=stats(896,6)
    assert maxstat['maximum_failures_per_regime']==42 and pcstat['maximum_failures_per_regime']==28
    assert maxstat['minimum_useful_wins_per_regime']==692 and pcstat['minimum_useful_wins_per_regime']==488
    common=dict(
      primary='local truevsinstrumentQ2 onwhole300to4K,thenphysical/fullstationarity; no cells',
      start_k=300,first_target_k=4,horizon_h=36,fixture_mass_kg=.972,
      heater_max_w=30,command_period_s=2,command_max_change_w=4,
      observation_period_s=.4,window_lengths_s=[6,12,24],primary_window_s=12,
      measurement_and_truth='Publicobservations+theta_hat only; truewindowintegrals andmidpointinstantQprivate; observedtemperatureX andtruecoordinatebothsaved',
      local_true_parameter_domain={'Gc_factor':'loguniform[2/3,1.5]','A1_factor':'uniform[.75,1.25]','A2_factor':'uniform[.75,1.25]',
           'H1_factor':'uniform[.9,1.1]','H2_factor':'uniform[.9,1.1]','Hf_factor':'uniform[.9,1.1]',
           'Af_m2':'uniform[0,1.09e-4]'},
      nuisance_distribution='Conditionalsyntheticbenchmark,notrealphysicalprior. Independentphysicalcoordinates; explicitcommon/individualsensorbias anddrift. iidnewtheta+noiseforeachfinalcase',
      target_classes_w=[1.5,2.,2.5],reference={'T1_k':60,'T2_k':4,'cooling_definition':'Q2 relativebackground;anchor mustbe inside originalsupport beforequalification'},
      shape_A='Q2=(classW/Q2ref(60,4))*Q2ref(T1,T2),Q1unchanged; syntheticcontrolledfamily',
      shape_B='Q2A*exp(beta_w*tanh(log(T2/4)/log10)+beta_c*tanh((T1-60)/40));Q1=g1Q1ref. beta_w~U[-ln1.3,ln1.3],beta_c~U[-ln1.15,ln1.15],g1~logU[.85,1.15]. Requiresphysical/numericalqualification,notrealheadmap',
      memory_models={'M0':'currenteffectiveheatstorage','M1':'10%additionalcoldstorage at hidden node,exchange10s'},
      numerical='samebase/refined currentN2 solver/tablequalification:0.1mK,0.5mW,2s. Same criteria onbothmachines. Never lowerprecision toincreasecount',
      success=dict(status='proposedengineeringcontract,ownerapprovalbeforetuning',
         local_tolerance='max(.20W,.05abs(Qtrue_mid))',strict_005w='secondarydiagnostic,notprimaryguarantee',
         reporting_ranges_k=[[150,300],[50,150],[30,50],[20,30],[10,20],[6,10],[4.2,6],[4,4.2]],
         per_range='>=95%firstpassagevalidKmeasure within tolerance,maxerror<=2*tolerance; no oraclewindowselection',
         resolution_knot_T_k=[300,150,50,30,20,10,6,4.2,4],resolution_delta_k=[2,2,1,.5,.25,.15,.15,.1,.1],
         resolution='linearlogT tolerancefunction;P95 actualT2span<=delta,P95 coordinateerror<=delta/4',
         gaps='startgap<=1K; extraunestimatedtemperature<=.1K,below30K<=.05K; separatepermanentgaps',
         time4_h=12,physical_plateau_h=14,full_plateau_h=36,
         power='same30W/4Wpertick; violationsandnonrecoverednumericsfail',
         success_unit='wholecaseconjunction; oneBernoulliperfulltrajectory,notperwindow'),
      usefulness=dict(primary_comparator='best simplereligiblemethod frozenbeforetransfer',
         rule='Aqualitypasses AND (Bscientificfailure OR timebranch OR accuracybranch);tiescountasnonwins',
         timebranch='time4A<=.8B,allzoneP95normalizederrors<=B+.05,physicaltimeA<=1.1B,energyto4A<=1.1B',
         accuracybranch='worstzoneP95normalizederrorA<=.8B,nozoneincreases>.05,time4/physicaltime/energyA<=1.1B',
         zeroBenergy='relativeenergybound isliteral,no posthocpositiveallowance'),
      final_rules='oneprimaryalgorithmA andonecomparatorB frozenbeforetransfer; alltestIIDcaseslocked; no re-tuning,success-peeking,or posthocwinner amongsecondaryarms',
      missing='horizon/map/domain/solverfailure=scientificfailure. Infrastructureinterruption replayssameID;unresolvedrecordsblockcompleteverdict',
      data='rawT/UI,commands,states,truthintegrals,all6/12/24s windowsorsignature-verifiedlosslessreplay; preservebadwindows andalltemperatures; no preview-onlyarchive',
      no_gpu_assumption='CurrentSciPyRadau path isCPU. GPUrewrite isnewnumericalbackend requiringindependentFP64/oracle/convergencequalification',
      current_snapshot='15Nov2026~02:08MSK; resourcecosts fromoriginalserver,notbenchmarkof9900X andnotcurrentfreecapacity',
    )
    plans={
      'serv2':dict(trajectory_max=99536,pre_final=7376,final=92160,phases=server,statistics=maxstat,
         primary_shape_families=['A','B'],regime_count=12,final_compared_algorithms=6,
         S2_arms=['F','T24','VTN_fixed','Pcal','PI_k.5_tau10','PI_k.5_tau20','PI_k1_tau10','PI_k1_tau20',
                  'ObsPI_k.5_tau10','ObsPI_k.5_tau20','ObsPI_k1_tau10','ObsPI_k1_tau20'],
         final_arms=['F','T24','VTN_fixed','Pcal','PI_selected','ObserverPI_selected'],
         resources=dict(workers='admittedbymeasuredRSS/RAM/IO;64->128->256ifactualthroughputimproves',
                        numerical_threads=1,disk_reserve_gib=30,benchmark_required=True),
         training='2Wonly,bothmaps+bothmemory;32spacefillingphysicsx2seed. Mapqualification doesnot tunecontroller onextremecapacities',
         S1_parts=dict(saturation=192,tail=96,adaptation=112,numeric=16)),
      'omarchy':dict(trajectory_max=12048,pre_final=1296,final=10752,phases=pc,statistics=pcstat,
         primary_shape_families=['A'],stress_only_shape_families=['B'],regime_count=6,final_compared_algorithms=2,
         hardware_user=dict(cpu='Ryzen9 9900X',ram='64GB DDR5',gpu='RTX5070Ti',os='LinuxOmarchy'),
         cpu_official=dict(physical_cores=12,logical_threads=24,url='https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-9-9900x.html'),
         resources=dict(initial_workers=8,default_target_workers=10,maximum_workers_after_benchmark=12,
                        numerical_threads=1,os_reserve_gib=16,worker_memory_budget_gib=42,disk_reserve_gib=30,
                        process_admission='min(cpuworkerlimit,floor(min(42GiB,MemAvailable-16GiB)/(1.3*maxobservedworkerRSS)))',
                        gpu_required=False,free_disk_unknown=True),
         L0='F,U1,prototypeObserver; nominal/hardphysics; M0/M1; two numerics;2WshapeA',
         L1_arms=['T24','U1','F174','U1_G2_150_50','U1_deliveredenergy30','F174_deliveredenergy30',
                  'U1_cap60','F174_cap60','U1_post4off','F174_post4off'],
         L1_physics=[{'Gc':1,'A1':1,'A2':1},{'Gc':2/3,'A1':1,'A2':1},{'Gc':1,'A1':1,'A2':1.25}],
         L2_arms=['T24','U1','F174','Pcal_from_training_VTN','PI_k.5_tau20','PI_k1_tau20','ObsPI_k.5_tau20','ObsPI_k1_tau20'],
         L2_scope='2WshapeA,M0/M1,12spacefillingphysics,2noise seeds',
         L3='A,B,referenceVTN; ifduplicate chooseFthenT24;threeuniquealgorithms;shapeA3capacitiesM0M1,8newphysics,2seeds',
         L4='A,B,F,VTNreference; ifduplicate useT24thenPcal; fouruniquealgorithms. shapeB3capacitiesM0M1,16namedstresses,one seed',
         L5='4trainingcases ineach6capacity/memoryregimes:2shapeA,2shapeB; fixedpowerandclosedloop,base/refined=>96',
         final_design='A/Bfrozen2Wtraining;896independentphysical+noise cases per6shapeAregimes,not64casesx14seeds',
         claim_limit='No population reliability claim overmapshapeB; ifBstressesfail fulluniversalitynotestablished even ifL6passes'),
    }
    report=dict(version='dual-1',status='draft_not_approved_not_dispatched',common=common,plans=plans,
                measured_archive_resources=resource,cost_scenarios=cost,storage_scenarios=storage,
                wall_time_model='T=N*meanCPUreference/(workers*hardware_speed_ratio*effective_utilization);speedratio/utilization unmeasuredhere. Usepreflightperlaw/durationstrata',
                experiment_policy='Chooseoneplan beforeclosedtest. IfPCfrozenversion subsequently testedonserver,never retrainusingPCtest; disjointfinalcases,predeclaredfamilycorrection. SafestmaxconfirmationusesfreshnewFINAL',
                retention='Previousraw preserved; derivatives discardedonlyafter byte-exactor declarednumericallyverified recovery; immutableoriginalseals never silentlyreplaced',
                source_sha256={snapshot.name:digest(snapshot),'build_confirmation_plan.py':digest(OUT/'build_confirmation_plan.py')},
                script_sha256=digest(Path(__file__)),phase_sha256={p.name:digest(p) for p in paths[1:]})
    with paths[0].open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'server':dict(total=99536,pre_final=7376,stats=maxstat),'pc':dict(total=12048,pre_final=1296,stats=pcstat),
                    'archive_N2_resources':resource['N2'],'storage_scenarios':storage,
                    'cost_examples':[r for r in cost if r['workers'] in [10,128] and r['baseline']=='hypothetical']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
