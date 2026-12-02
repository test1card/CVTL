"""Analytic/linear checks of the review specification, no server or thermal run."""
from pathlib import Path
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent

def main():
    checks=[]
    t=np.arange(0.,11.);X=np.c_[np.ones(len(t)),3*t,t]
    E=np.r_[0.,np.cumsum(np.r_[np.full(5,3.),np.full(5,5.)])]
    X2=np.c_[np.ones(len(t)),E,t]
    assert np.linalg.matrix_rank(X)==2 and np.linalg.matrix_rank(X2)==3
    checks.append('constant-power exact reference rank2; two-level reference rank3')
    rng=np.random.default_rng(20261119);J=rng.normal(size=(40,7));J[:,-1]=0.
    Z=rng.normal(size=(40,3));K=np.diag([.3,.2,.1]);R=np.eye(40)*.02
    S=R+Z@K@Z.T
    marginal=J.T@np.linalg.solve(S,J)
    full=np.block([[J.T@np.linalg.solve(R,J),J.T@np.linalg.solve(R,Z)],
                   [Z.T@np.linalg.solve(R,J),Z.T@np.linalg.solve(R,Z)+np.linalg.inv(K)]])
    schur=full[:7,:7]-full[:7,7:]@np.linalg.solve(full[7:,7:],full[7:,:7])
    np.testing.assert_allclose(marginal,schur,rtol=1e-12,atol=1e-11)
    assert np.all(marginal[-1,:]==0)
    checks.append('low-rank correlated-noise marginalization equals nuisance Schur complement; gauge information zero')
    A=rng.normal(size=(7,7));K0=A@A.T+np.eye(7)*.1;L=np.linalg.cholesky(K0)
    C=np.linalg.inv(np.linalg.inv(K0)+marginal)
    C2=L@np.linalg.solve(np.eye(7)+L.T@marginal@L,L.T)
    np.testing.assert_allclose(C,C2,rtol=1e-12,atol=1e-12)
    assert np.all(np.linalg.eigvalsh(K0-C)>-1e-10)
    checks.append('prior whitening identity and nonnegative local covariance reduction')
    # Independent gauge cannot be replaced by the zero of a Moore-Penrose inverse.
    F=np.array([[4.,-4.],[-4.,4.]])
    w,v=np.linalg.eigh(F);g=np.array([1.,0.]);null=v[:,np.argmin(w)]
    assert abs(null@g)>.5 and abs(w.min())<1e-12
    checks.append('absolute target overlaps unobservable common Q/B direction; pseudoinverse is not finite error certificate')
    prior=np.diag([.04,.09]);dataI=np.diag([100.,0.]);C=np.linalg.inv(np.linalg.inv(prior)+dataI)
    assert abs(C[1,1]-.09)<1e-12
    correlated=np.array([[1.,.8],[.8,1.]])
    posterior=correlated-np.outer(correlated[:,0],correlated[0,:])/(correlated[0,0]+.01)
    cprior=correlated[1,1]-correlated[1,0]**2/correlated[0,0]
    cpost=posterior[1,1]-posterior[1,0]**2/posterior[0,0]
    assert abs(cprior-cpost)<1e-12
    checks.append('independent gauge variance retained; correlated marginal can shrink without conditional gauge information')
    h1,h2=3.,5.;G=2.;N=1.;P=4.;bf=.2;Tf,T2=12.,10.
    a=G*(1/h1+1/h2);forcing=P/h1+bf*(1/h1+1/h2)+N/h2
    D=(Tf-T2)*np.exp(-a*2)+forcing/a*(-np.expm1(-a*2))
    energy=h1*Tf+h2*T2+(P-N)*2
    T2new=(energy-h1*D)/(h1+h2);Tfnew=T2new+D
    assert abs(h1*Tfnew+h2*T2new-(h1*Tf+h2*T2)-(P-N)*2)<1e-12
    checks.append('two-node N parameterization conserves total energy and contact time constant')
    qdot=N+bf+.3
    for shift in [-.5,.1,1.]:
        assert abs((qdot+shift)-(.3+shift)-qdot+.3)<1e-12
    checks.append('common Q/B shift leaves physical net balance invariant')
    # Unknown absolute heater scale admits a second thermal scaling symmetry.
    cf,c2,G,bf,N,power=3.,5.,2.,.2,1.,4.
    delta=12.-10.
    velocities=np.array([(power+bf-G*delta)/cf,(G*delta-bf-N)/c2])
    for kappa in [.9,1.1]:
        other=np.array([(kappa*power+kappa*bf-kappa*G*delta)/(kappa*cf),
                        (kappa*G*delta-kappa*bf-kappa*N)/(kappa*c2)])
        np.testing.assert_allclose(velocities,other,rtol=1e-14,atol=1e-14)
    checks.append('joint thermal/absolute-power scaling symmetry when electrical gain is unknown')
    Tr=30.;T2=29.;n0=2.;nT=.3;bf=.02;B20=.1;h=.04;scale=max(1.,.1*Tr)
    Q=[]
    for Tf in [28.,30.,33.]:
        phi=(300**4-Tf**4)/(300**4-Tr**4)
        N=n0+nT*(T2-Tr)/scale+bf*(1-phi)
        Q.append(N+bf*phi+B20+h)
    np.testing.assert_allclose(Q,Q[0],rtol=0,atol=1e-14)
    checks.append('temperature-dependent fixture heat load changes N but does not spuriously change conditional head Q2 at fixed T2')
    # Perturbed adaptive command must not be regenerated in a replay derivative.
    counts={'thermal_parameters_with_nonzero_dynamics':6,'initial_conditions':2,'electrical_gain':1,
        'analytic_columns_sensor_offsets':2,'analytic_zero_gauge_column':1}
    p=len(['Cf','C2','G','Bf','N0','N1','T20','Tf0','gP'])
    per=1+4*p
    budget={'parameters_total':12,'finite_difference_columns':p,'solves_per_condition_two_step_sizes':per,
      'regimes':3,'designs':5,'main_conditions':15,'main_forward_solves':15*per,
      'pilot_forward_solves':13,'nonlinear_direction_checks':24,
      'profile_fits_max':28,'objective_calls_per_profile_max':20,'profile_forward_calls_max':560,
      'total_forward_calls_upper_before_optional_qualification':13+15*per+24+560,
      'max_cpu_threads':16,'global_wall_seconds':4500,'theoretical_CPU_h_ceiling':16*4500/3600,
      'pilot_wall_seconds':600,'main_wall_seconds_max':3000,'validation_wall_seconds_max':900,
      'pilot_max_cpu_threads':8,'pilot_memory_GiB':16,
      'all_memory_GiB':32,'all_new_disk_GiB':2,'GPU_count':0,
      'illustrative_20s_per_solve_CPU_h':(13+15*per+24+560)*20/3600,
      'illustrative_20s_per_solve_parallel16_minutes':(13+15*per+24+560)*20/16/60,
      'illustrative_20s_per_solve_parallel8_minutes_comparison':(13+15*per+24+560)*20/8/60}
    assert budget['main_forward_solves']==555 and budget['total_forward_calls_upper_before_optional_qualification']==1152
    assert sum(budget[k] for k in ['pilot_wall_seconds','main_wall_seconds_max','validation_wall_seconds_max'])==budget['global_wall_seconds']
    result={'status':'passed','checks':checks,'call_budget':budget,
      'scope':'analytic contract tests and arithmetic only; no forward-model runtime or identifiability result measured',
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out=HERE/'math-contract-checks-16cpu.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
