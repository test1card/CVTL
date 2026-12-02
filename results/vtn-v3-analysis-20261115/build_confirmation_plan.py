"""Pre-register conditional cross-head simulation validation and exact sample sizes.

Outputs a plan and phase budget, not controller code or results. Calibration
and control files remain untouched; no HOLDOUT points or trajectories are opened.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta,binom

OUT=Path(__file__).parent


def lower(success,n,alpha):
    return 0. if success==0 else float(beta.ppf(alpha,success,n-success+1))


def allowed_failures(n,p0,alpha):
    # Binomial inversion independent of beta quantile check below.
    passed=[f for f in range(n) if binom.sf(n-f-1,n,p0)<=alpha]
    return max(passed) if passed else -1


def main():
    output=OUT/'serv2-confirmation-plan.json'
    csvpath=OUT/'serv2-confirmation-phases.csv'
    if output.exists() or csvpath.exists():raise FileExistsError('Final plan exists')
    phases=[
        dict(phase='P0',purpose='maps,causality,numerical,export qualification',arms=4,regimes=6,cases=1,repeats=2,max_trajectories=48),
        dict(phase='P1',purpose='saturation,tail,adaptive mechanism; includes16numerical',arms=None,regimes=None,cases=None,repeats=None,max_trajectories=416),
        dict(phase='P2',purpose='tune only2W class',arms=8,regimes=4,cases=48,repeats=2,max_trajectories=3072),
        dict(phase='P3',purpose='frozen diagnostic transfer before costly confirmation',arms=6,regimes=12,cases=16,repeats=2,max_trajectories=2304),
        dict(phase='STRESS',purpose='far corners and structural falsification; deterministic not binomial',arms=6,regimes=12,cases=16,repeats=1,max_trajectories=1152),
        dict(phase='NUM',purpose='96decisive cases x2numerics xfixedpower/closedloop',arms=1,regimes=96,cases=2,repeats=2,max_trajectories=384),
        dict(phase='FINAL',purpose='closed conditional reliability and paired utility',arms=6,regimes=12,cases=1280,repeats=1,max_trajectories=92160),
    ]
    for p in phases:
        if p['arms'] is not None:assert p['arms']*p['regimes']*p['cases']*p['repeats']==p['max_trajectories']
    assert phases[1]['max_trajectories']==192+96+112+16
    total=sum(p['max_trajectories'] for p in phases);assert total==99536
    n=1280;K=12;p0=.95
    family_alpha=.05;alpha_reliability=.025;alpha_utility=.025
    a=alpha_reliability/K
    f=allowed_failures(n,p0,a)
    assert f==42 and lower(n-f,n,a)>=p0 and lower(n-f-1,n,a)<p0
    minimal_wins=next(w for w in range(1,n+1) if binom.sf(w-1,n,.5)<=alpha_utility/K)
    assert minimal_wins==692 and lower(minimal_wins,n,alpha_utility/K)>.5
    sensitivity=[]
    for nn in [128,256,384,512,768,1024,1280,1536]:
        allowed=allowed_failures(nn,p0,a)
        power=0 if allowed<0 else float(binom.cdf(allowed,nn,.02))
        sensitivity.append(dict(n_per_regime=nn,max_failures=allowed,
                 one_regime_power_if_true_success98pct=power,
                 all12_regimes_power_union_lower_bound=max(0,1-K*(1-power)),
                 closed_trajectories_sixarms=nn*K*6))
    draws=1280
    # Tail bound is exact with iid Bernoulli experiments in each regime, not
    # assumed independence across different classes or six paired controllers.
    power98=float(binom.cdf(f,n,.02))
    benefit60=float(binom.sf(minimal_wins-1,n,.60))
    benefit55=float(binom.sf(minimal_wins-1,n,.55))
    zero_fail_n95=math.ceil(math.log(a)/math.log(.95))
    zero_fail_n99=math.ceil(math.log(a)/math.log(.99))
    regimes=[dict(regime_id=f'C{str(capacity).replace(".","p")}-{shape}-{memory}',capacity_anchor_w=capacity,
                  map_family=shape,storage_model=memory)
             for capacity in [1.5,2.,2.5] for shape in ['shape_A','shape_B'] for memory in ['M0','M1']]
    test= dict(
        independent_draws_per_regime=n,regimes=K,closed_algorithms=6,closed_trajectories=n*K*6,
        one_primary_algorithm='Chosen once on2Wtraining; frozen beforeP3; not bestonFINAL',
        one_primary_comparator='Strongest simpler eligible algorithm chosen on2Wtraining, frozenbeforeP3',
        familywise_alpha=family_alpha,reliability_family_alpha=alpha_reliability,utility_family_alpha=alpha_utility,
        alpha_each_claim=a,reliability_target=p0,
        lower_bound_method='one-sided exact Clopper-Pearson: beta.ppf(alpha_i,successes,failures+1)',
        maximum_failed_complete_experiments_per_regime=f,
        lower_bound_at_boundary=lower(n-f,n,a),lower_bound_one_extra_failure=lower(n-f-1,n,a),
        zero_failure_required_n95=zero_fail_n95,zero_failure_required_n99=zero_fail_n99,
        joint_confidence='at least95% for combined24predeclared claims byunionbound; no independence acrossregimes required',
        planning_power={'assumption_success_probability':.98,'not_empirically_estimated':True,
                        'per_regime':power98,'all12_union_lower_bound':max(0,1-K*(1-power98))},
        practical_utility={'null_win_probability':.5,'minimum_useful_wins':minimal_wins,
                  'lower_bound_at_boundary':lower(minimal_wins,n,alpha_utility/K),
                  'power_if_true_win60pct':benefit60,'all12_power_lower_bound_at60pct':max(0,1-K*(1-benefit60)),
                  'power_if_true_win55pct':benefit55,
                  'important':'These are design power assumptions, not power computed from the observed v3 winners'},
        sample_sensitivity=sensitivity)
    report={
      'status':'draft_not_approved_or_dispatched','version':'confirm-1',
      'primary_goal':'whole300to4K local true-vs-instrument characteristic plus declaredtime/resolution, no cellselection',
      'maximum_new_initial_trajectories':total,'not_included':'currentcampaignremainingruns,additionalcalibrationruns,continuationsegments,infrastructureretries',
      'phases':phases,'regimes':regimes,'statistical_design':test,
      'six_algorithms':['F','T24','VTN_fixed','Pcal_from_VTN_fixed','PI_speed_selected','observer_PI_selected'],
      'VTN_fixed':'Freeze one fromU1 or completedtrainingv3 beforeP2; ifv3incomplete useU1 and label notglobaloptimum',
      'primary_algorithm_selection':'Choose one eligible method amongsix on2Wtraining only; prioritise whole-routequality then declaredtime/energy. Freezeexactsource/gains/modelbeforeanyP3 extreme-capacityresult. Otherfiveare secondary,notfallbackconfirmatorywinners',
      'P2_variants':{'PI_speed':{'kappa':[.5,1.],'tau_multiplier':[10,20]},
                     'observer_PI':{'kappa':[.5,1.],'tau_multiplier':[10,20]},
                     'gain_definition':'Kp=kappa*Cnom_sum(T),Ki=Kp/tauI; tauI=max(30s,tau_multiplier*(data_age+nominal_contact_tau)); samevtarget/filter; validategainstabilitybeforeP2',
                     'observer':'common nominalC, causalnetpowerestimate, explicitage and prediction; no classlabel,truemap or trueC'},
      'training':{'capacity_w':2.,'scenarios':'48spacefillingP2,notindependentbinomialreplicates','seeds_per_physics':2,
                  'P3':'16newspacefillingpointsatall12regimes,2seeds; diagnosticstopallowed,no refit if claimingzero-shotcapacitytransfer',
                  'N2existing':'read onlycompleteblocks; no alteration of existingN3/HOLDOUT'},
      'FINAL_draws':{'scheme':'IID independent theta+observation draw percase,PCG64,one freshphysicalvector percase; common acrosssixarms and optional acrossregimes forpairedclassdifferences',
          'seed_generation':'independent fromallv3andP0-P3;newrootseed committedbeforealgorithmfreeze;samplerheldbyevaluator; no FINAL case generated oropened duringthis planningturn',
          'local_physical_domain':{'Gc_scale':'loguniform[2/3,1.5]','A1_scale':'uniform[.75,1.25]','A2_scale':'uniform[.75,1.25]',
             'H1_scale':'uniform[.9,1.1]','H2_scale':'uniform[.9,1.1]','Hf_scale':'uniform[.9,1.1]',
             'Af_m2':'uniform[0,1.09e-4]'},
          'shape_B_parameters':{'warm_beta':'uniform[-ln1.3,+ln1.3]','cross_beta':'uniform[-ln1.15,+ln1.15]','Q1_factor':'loguniform[.85,1.15]'},
          'correlation':'primarybenchmark inputs independent exceptsharedsensorbiasanddrift; this is an explicit syntheticbenchmark,not fittedphysicalprior',
          'observations':'sameapprovedO0measurementmodel; common/channelerrorsredrawnpercase, fixedthroughtherun; no samephysicalcase counted againasnewcase'},
      'deterministic_stress':{
          'sixaxis_cases':'Gc=.5or2;A1=0or2;A2=0or2,othercenter',
          'eightcorners':'allGc.5/2,A1zero/2,A2zero/2; H2,Hf alternate.9/1.1 bycornerparity;Afzero or1.09e-4',
          'twoextra':'(1)Gc coldshapehalf below20K,smoothreturnby40K,andA12=.01m2conservativeinternalradiation;(2)Cadd*1.20,commonTdrift20mKby150min,readnoise4mK; otherfactorsnominal',
          'criterion':'falsification at namedcases,not binomialconfidence or proofbetweenpoints'},
      'acceptance_defaults':{
          'status':'proposedengineeringtargets requirephysicsownerbefore FINAL',
          'per_window_tolerance':'max(.20W,.05*abs(trueQ2_mid))',
          'strict_secondary':'absolute .05W below30K, descriptive unless independently powered withallocatedalpha',
          'regional_ranges_k':[[150,300],[50,150],[30,50],[20,30],[10,20],[6,10],[4.2,6],[4,4.2]],
          'quality_event':'inEVERYrange >=95%first-passagevalidtemperaturemeasure hasnormalizedlocalabs_error<=1; maximum<=2; startupandgapsaccounted, no oraclefilter',
          'resolution_knots_k':[300,150,50,30,20,10,6,4.2,4],
          'resolution_values_k':[2,2,1,.5,.25,.15,.15,.1,.1],
          'resolution_event':'P95 truewindowT2span<=continuousdeltaT(T); P95obs-truecoordinateabs<=deltaT(T)/4; scientificfullwindowsfixed12s',
          'coverage_event':'reachtrue4K; initialstartgap<=1K; totalextraunmeasuredtemperature<=.1K andbelow30K<=.05K; no disconnectedgap silentlybridged',
          'time4_max_h':12,'physical_plateau_max_h':14,'full_stationarity_max_h':36,
          'natural_tail':'samefull-statecriterion; no resetofvirtualenergy or artificialnode deletion. TailOFF diagnosticdoesnot redefineprimaryevent',
          'failures':'quality/time/horizon/map/solver/modeldomainfailurecountsasfailure; pureinfrastructureinterrupt resumes samecase; unresolvedrowblockscompleteverdict',
          'condition':'theentireconjunctionisONEBernoullisuccesspertrajectory,notseparateeightzoneprobabilities'},
      'utility_event':{
          'primary_comparator':'frozenB chosenbeforeFINAL',
          'rule':'Apassesquality and (Bfails scientifically OR either timebranch or accuracybranch). Tiesnotwins',
          'timebranch':'Apointwise-normalizederrorP95ineachzone<=B+.05, time4A<=.8time4B,physicalplateauA<=1.10physicalplateauB,heaterenergyto4A<=1.10B',
          'accuracybranch':'max_z normalizederrorP95_A<=.8*max_z normalizederrorP95_B; nozoneincreasesover.05normalized;time4A<=1.10B,physicalplateauA<=1.10B,energyto4A<=1.10B',
          'zeroenergy':'ifBenergy=0 this strictrelativeconstraintrequiresAenergy=0; declarecomparativeutilitynotmet ratherthanaddadhoctolerance',
          'interpretation':'useful-winprobability>50% in everyregime,notdominancefor100%ofsetups'},
      'maps':{'reference':'common supportedT1*,T2=4K,andQrelativevsabsoluteconventionfixedatP0. CandidateT1*=60K subjecttoexistingmap supportcheck',
          'shape_A':'currentcoupledmap withcoldQ2anchor multiplier, Q1unchanged; solelysyntheticcapacitycontrol',
          'shape_B':'Q2B=Q2A*exp(beta_w*tanh(ln(T2/4)/ln10)+beta_c*tanh((T1-60)/40));Q1B=g1*Q1ref;sameanchoratT1=60,T2=4. Beta_w,beta_c,g1 varyIIDasperFINAL_draws. Positivefactorspreservenonnegativitybutcoupledmapmonotonicityandnumericsneedqualificationbeforeuse',
          'qualification':'offlinegridcheckofsupport,finitevalues,anchor,positiveheatcapacity,correctmaporientation/uniqueinversewhereused; documentexclusionsbeforeFINALsampler. NoexcludehardFINALtrajectoryposthoc',
          'capability_gap':'controllerobserver, newclassmapwrapper andnewexecutorare notimplementedbythisplanningfile'},
      'numerics':{'cases':96,'definition':'8 cases ineach12regimes,selectedonlybeforeFINAL frombaselineplusstressandworsttrainingcomparisons',
                  'runs_per_case':4,'modes':['fixedrecordedpower','closedloop'],'settings':['base','refined'],
                  'thresholds':'currentqualification0.1mKtemperature,.5mWQ2,2scrossing; localinstantoracleandobservedcoordinateadded',
                  'extension':'ifqualificationfails refinebefore FINAL; donotloosenthreshold'},
      'sequential_rule':'completeP0,P1,P2; freeze; P3+STRESS+NUM mayabortnegative/unsafeuninformativecampaign; no probabilityclaimfromstoppedpartialFINAL. No success-basedearlystop orposthocresample',
      'bounds':'statistics conditionalon declared generators andsamplingdistribution. No guarantee forallcontinuousparameterbox orforrealunmodelledhead. Realstandvalidationseparate',
      'compute_examples':{'cores_assumed':256,'eight_hour_capacity_cpu_h':2048,
          'required_mean_cpu_s_for99536_in8h':256*8*3600/total,
          'ideal_hours_if120_cpu_s_perrun':total*120/256/3600,
          'ideal_hours_if600_cpu_s_perrun':total*600/256/3600,
          'not_benchmark':True,'memory_storage_io':'must be measured, currentserverstateunknown'},
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with csvpath.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(phases[0]));writer.writeheader();writer.writerows(phases)
    report['phase_csv_sha256']=hashlib.sha256(csvpath.read_bytes()).hexdigest()
    with output.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'total':total,'phase_budget':phases,'n_per_regime':n,'failure_limit':test['maximum_failed_complete_experiments_per_regime'],
          'confidence':test['joint_confidence'],'power_if_true98':test['planning_power'],
          'usefulwins':test['practical_utility'],'compute':report['compute_examples']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
