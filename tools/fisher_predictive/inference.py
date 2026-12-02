"""Small nonlinear inverse problem; physical and gauge information stay distinct."""
from pathlib import Path
import sys,time
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fisher_identifiability'))
from information import whiten,posterior_covariance
from model import DomainError

class BudgetError(RuntimeError):pass

def functional(model,x,temperature,quadratic_truth_W=0.):
    """Fixed T2=Tf; Q_id has no direct fixture-temperature dependence."""
    delta=(temperature-model.Tr)/model.sT;phi=(model.env**4-temperature**4)/(model.env**4-model.Tr**4)
    gauge_shape=(300**4-temperature**4)/(300**4-model.Tr**4)
    N=x[4]+x[5]*delta+x[3]*(1-phi)+quadratic_truth_W*delta**2
    qid=x[4]+x[3]+x[5]*delta+quadratic_truth_W*delta**2
    grads={}
    for name in ['N','Q_id','Q_total']:
        c=np.zeros(12);c[4]=1.;c[5]=delta;c[3]=(1-phi) if name=='N' else 1.
        if name=='Q_total':c[6]=gauge_shape
        grads[name]=c
    return {'N':float(N),'Q_id':float(qid),'Q_total':float(qid+model.anchor['B2_nom_W']*gauge_shape+x[6]*gauge_shape)},grads

def predict_fixed(model,x,cov):
    rows=[]
    for temperature in [4.9,5.,5.1]:
        values,grads=functional(model,x,temperature)
        for name,value in values.items():
            c=grads[name];sd=float(np.sqrt(max(0,c@cov@c)))
            rows.append({'temperature_K':temperature,'functional':name,'estimate_W':value,
              'sd_W':sd,'q025_W':value-1.95996398454*sd,'q975_W':value+1.95996398454*sd,
              'meaning':'fixed-state local Gaussian prediction; total gauge not learned from temperatures'})
    # One joint Gaussian approximation, not independently sampled temperatures.
    # This is a band for the three declared states, not the continuous curve.
    rng=np.random.default_rng(20261123)
    for name in ['N','Q_id','Q_total']:
        selected=[r for r in rows if r['functional']==name]
        C=np.array([functional(model,x,r['temperature_K'])[1][name] for r in selected])
        S=(C@cov@C.T);S=(S+S.T)/2
        w,v=np.linalg.eigh(S)
        if w.min()<-1e-10:raise FloatingPointError('Functional covariance indefinite')
        draws=rng.normal(size=(4096,3))@(v*np.sqrt(np.maximum(w,0))).T
        scales=np.sqrt(np.maximum(np.diag(S),1e-24))
        factor=float(np.quantile(np.max(abs(draws)/scales,axis=1),.95))
        for row in selected:
            row.update(three_state_band_factor=factor,
              three_state_lower_W=row['estimate_W']-factor*row['sd_W'],
              three_state_upper_W=row['estimate_W']+factor*row['sd_W'],
              band_scope='joint Gaussian Monte-Carlo 95% approximation on exactly three fixed states; not calibrated real coverage')
    return rows

def future_N(model,x,cov,meta):
    y,z=np.asarray(meta['future_state_K']);S=np.asarray(meta['future_state_J_physical'])
    delta=(y-model.Tr)/model.sT;phi=(model.env**4-z**4)/(model.env**4-model.Tr**4)
    value=x[4]+x[5]*delta+x[3]*(1-phi)
    direct=np.zeros(12);direct[4]=1;direct[5]=delta;direct[3]=1-phi
    stategrad=np.array([x[5]/model.sT,x[3]*4*z**3/(model.env**4-model.Tr**4)])
    gradient=direct+stategrad@S
    sd=float(np.sqrt(max(0.,gradient@cov@gradient)))
    return {'time_s':model.horizon+10,'estimate_N_W':float(value),'sd_N_W':sd,
            'q025_W':float(value-1.95996398454*sd),'q975_W':float(value+1.95996398454*sd),
            'T2_K':float(y),'Tf_K':float(z),'gradient_total':gradient,
            'meaning':'state+parameter local prediction along known future P0, no unmodelled-process guarantee'}

def fit(model,design,observed,deadline,max_calls=30,fixed_n0=None,start=None):
    """MAP or externally calibration-assisted likelihood profile, same data once."""
    observed=np.asarray(observed);x0=model.x;D=model.scales
    active=[i for i in range(12) if i!=6 and (fixed_n0 is None or i!=4)]
    lo,hi=model.bounds();lo[7:9]=np.maximum(lo[7:9],x0[7:9]-.1);hi[7:9]=np.minimum(hi[7:9],x0[7:9]+.1)
    lower=(lo[active]-x0[active])/D[active];upper=(hi[active]-x0[active])/D[active]
    initial=(np.asarray(start if start is not None else x0)[active]-x0[active])/D[active]
    initial=np.minimum(np.maximum(initial,lower+1e-10),upper-1e-10)
    if fixed_n0 is None:
        regularization=np.linalg.solve(np.linalg.cholesky(model.K),np.eye(12))
        regkind='proper joint Gaussian-prior MAP (moment approximation)'
    else:
        ids=[9,10,11];block=model.K[np.ix_(ids,ids)]
        regularization=np.zeros((3,12));regularization[:,ids]=np.linalg.solve(np.linalg.cholesky(block),np.eye(3))
        regkind='temperature-offset and electrical-gain external calibration only; not data-only'
    calls=0;cache={};began=time.monotonic()
    def compute(z):
        nonlocal calls,cache
        if 'z' in cache and np.array_equal(z,cache['z']):return cache
        if time.time()>deadline-120 or calls>=max_calls:raise BudgetError('finite solve/time budget')
        calls+=1;x=x0.copy();x[active]=x0[active]+D[active]*z
        if fixed_n0 is not None:x[4]=fixed_n0
        try:
            mean,J,meta=model.forward(x,design)
            if not meta['local_domain_ok']:raise DomainError('fit prediction outside local temperature envelope')
            r=whiten(mean-observed,model.row_time,source_time=model.anchor['source_time_s'])
            Jw=whiten(J,model.row_time,source_time=model.anchor['source_time_s'])
            residual=np.r_[r,regularization@(x-x0)]
            jac=np.vstack([Jw[:,active]*D[active],regularization[:,active]*D[active]])
            cache={'z':z.copy(),'x':x,'mean':mean,'J':J,'meta':meta,'residual':residual,'jac':jac,'valid':True}
        except DomainError as e:
            cache={'z':z.copy(),'x':x,'residual':np.r_[np.full(len(observed),1e6),regularization@(x-x0)],
              'jac':np.vstack([np.zeros((len(observed),len(active))),regularization[:,active]*D[active]]),
              'valid':False,'error':str(e)}
        return cache
    try:
        answer=least_squares(lambda z:compute(z)['residual'],initial,jac=lambda z:compute(z)['jac'],
           bounds=(lower,upper),max_nfev=max_calls,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        final=compute(answer.x);success=bool(answer.success and final['valid'])
        status='converged' if success else 'not_converged'
        optimizer={'success':answer.success,'status':int(answer.status),'message':answer.message,
            'nfev':answer.nfev,'njev':answer.njev,'optimality':float(answer.optimality),
            'active_bound_coordinates':[int(active[j]) for j,v in enumerate(answer.active_mask) if v!=0],
            'covariance_limitation':'unconstrained local Gaussian curvature; active physical bounds may invalidate nominal interval interpretation'}
    except BudgetError as e:
        final=cache;status='not_converged_budget';optimizer={'success':False,'message':str(e)}
    except Exception as e:
        final=cache;status='failed';optimizer={'success':False,'message':type(e).__name__+': '+str(e)}
    result={'status':status,'model_calls':calls,'wall_s':time.monotonic()-began,'optimizer':optimizer,'regularization':regkind,
      'fixed_n0_W':fixed_n0,'active_coordinates':active,'parameters':final.get('x'),
      'objective':float(final['residual']@final['residual']/2) if final.get('residual') is not None else None}
    if final.get('valid'):
        Jw=whiten(final['J'],model.row_time,source_time=model.anchor['source_time_s'])
        result['temperature_chi2']=float(whiten(final['mean']-observed,model.row_time,source_time=model.anchor['source_time_s'])@whiten(final['mean']-observed,model.row_time,source_time=model.anchor['source_time_s']))
        if fixed_n0 is None:
            cov,_=posterior_covariance(Jw.T@Jw,model.K)
            result.update(covariance=cov,predictions=predict_fixed(model,final['x'],cov),
              slope_prior_variance_W2=float(model.K[5,5]),slope_posterior_variance_W2=float(cov[5,5]),
              gauge_prior_variance_W2=float(model.K[6,6]),gauge_posterior_variance_W2=float(cov[6,6]))
        result['mean_observations']=final['mean'];result['J']=final['J']
    return result
