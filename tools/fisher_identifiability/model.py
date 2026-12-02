"""Direct two-temperature model and fixed, recorded excitation histories.

No UKF, true cooling map, hardware or adaptive controller is imported.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

NAMES=['af','a2','log_G','Bf_W','N0_W','NT_W','h_W','T20_K','Tf0_K','bias_T2_K','bias_Tf_K','gain_P']
DYNAMIC=[0,1,2,3,4,5,7,8,11]
SIGMA=5.670374419e-8

class DomainError(RuntimeError):pass

class Model:
    def __init__(self,inputs,anchor):
        self.inputs=inputs;self.anchor=anchor
        self.grid=np.asarray(inputs['temperature_K'])
        self.cf=PchipInterpolator(self.grid,inputs['Cf_J_K'],extrapolate=False)
        self.c2=PchipInterpolator(self.grid,inputs['C2_J_K'],extrapolate=False)
        self.gg=PchipInterpolator(self.grid,inputs['G_W_K'],extrapolate=False)
        self.x=np.array([0.,0.,0.,anchor['Bf_W'],anchor['N0_W'],anchor['NT_W'],0.,anchor['T2_initial_K'],anchor['Tf_initial_K'],0.,0.,0.])
        self.scales=np.array([.2/np.sqrt(12),.2/np.sqrt(12),np.log(2)/np.sqrt(3),
          max(anchor['Bf_W']/np.sqrt(3),1e-6),anchor['uN0_W'],anchor['uNT_W'],
          anchor['B2_nom_W']/np.sqrt(3),.02,.02,np.hypot(.005,.009),np.hypot(.005,.009),inputs['gain_sd']])
        self.K=np.diag(self.scales**2);self.K[9,10]=self.K[10,9]=.005**2
        self.Tr=anchor['Tr_K'];self.sT=max(1.,.1*self.Tr);self.env=anchor['T_env_f_K']
        self.tau=anchor['Cf_J_K']*anchor['C2_J_K']/(anchor['G_W_K']*(anchor['Cf_J_K']+anchor['C2_J_K']))
        self.horizon=float(2*np.ceil(min(600,max(60,10*self.tau))/2))
        self.measurement_end=np.arange(.4,self.horizon+1e-8,.4)
        valid=(np.arange(1,len(self.measurement_end)+1)%97)!=0
        self.measurement_end=self.measurement_end[valid]
        self.delivery=self.measurement_end+np.where((np.arange(1,round(self.horizon/.4)+1)[valid]%20)==0,.373,.207)
        self.row_time=np.repeat(self.measurement_end,2)
        self.row_delivery=np.repeat(self.delivery,2)

    def designs(self):
        P0=self.anchor['P0_W'];dt=2.;t=np.arange(0,self.horizon+1e-8,dt)
        dwell=max(2.,min(2*np.ceil(max(2.,self.tau)/2),2*np.floor(self.horizon/20)))
        amp=min(1.,.1*max(P0,1.))
        out=[]
        for code in range(5):
            amplitude=min(amp,25.92-P0) if code==2 else min(amp,P0,25.92-P0)
            desired=np.full(len(t),P0 if code else 0.)
            if code==2:desired[(t>=2*dwell)&(t<3*dwell)]+=amplitude
            if code==3:
                desired[(t>=2*dwell)&(t<3*dwell)]+=amplitude
                desired[(t>=3*dwell)&(t<4*dwell)]-=amplitude
            if code==4:
                for j,sign in enumerate([1,-1,-1,1,1,-1,1,-1]):
                    desired[(t>=(j+1)*dwell)&(t<(j+2)*dwell)]+=sign*amplitude
            realised=np.zeros_like(desired);realised[0]=desired[0]
            for j in range(1,len(t)):realised[j]=np.clip(desired[j],max(0.,realised[j-1]-4),min(25.92,realised[j-1]+4))
            out.append({'id':f'U{code}','time_s':t.tolist(),'power_W':realised.tolist(),
                'horizon_s':self.horizon,'amplitude_W':float(amplitude),'dwell_s':float(dwell),
                'admissible':bool(code<2 or amplitude>1e-12),
                'invalid_reason':None if code<2 or amplitude>1e-12 else 'no_source_headroom_for_declared_signal',
                'energy_J':float(np.trapezoid(realised,t)),
                'actuator_interpolation':'linear slew between fixed realised 2s knots; identical for all perturbations'})
        return out

    def bounds(self):
        lo=np.full(12,-np.inf);hi=-lo
        lo[:3]=[-.1,-.1,-np.log(2)];hi[:3]=[.1,.1,np.log(2)]
        lo[3]=0.;hi[3]=2*self.anchor['Bf_W']
        lo[7:9]=self.grid[0];hi[7:9]=self.grid[-1]
        lo[11]=-.05;hi[11]=.05
        return lo,hi

    def forward(self,xi,design,refined=False):
        start=time.monotonic();xi=np.asarray(xi,float);low,high=self.bounds()
        if not np.isfinite(xi).all() or np.any(xi<low) or np.any(xi>high):raise DomainError('Parameter outside declared domain')
        Tr=self.Tr;sT=self.sT;env=self.env;den=env**4-Tr**4
        if abs(den)<1e-8:raise DomainError('Undefined normalized radiation form')
        def rhs(t,T):
            T2,Tf=T;cf=(1+xi[0])*float(self.cf(Tf));c2=(1+xi[1])*float(self.c2(T2))
            G=np.exp(xi[2])*float(self.gg((T2+Tf)/2))
            if not np.isfinite([cf,c2,G]).all() or min(cf,c2,G)<=0:raise DomainError('Thermal property domain')
            phi=(env**4-Tf**4)/den;Bf=xi[3]*phi
            N=xi[4]+xi[5]*(T2-Tr)/sT+xi[3]*(1-phi)
            P=(1+xi[11])*np.interp(t,design['time_s'],design['power_W'])
            contact=G*(Tf-T2)
            return [(contact-Bf-N)/c2,(P+Bf-contact)/cf]
        # All direct solves use tighter settings than the old UKF model.
        solution=solve_ivp(rhs,[0,self.horizon],xi[7:9],method='Radau',dense_output=True,
            max_step=.5 if refined else 1.,rtol=2e-10 if refined else 1e-9,atol=2e-11 if refined else 1e-10)
        if not solution.success:raise DomainError(solution.message)
        # Same trailing100ms aperture in mean and in every sensitivity calculation.
        offsets=np.array([.1127016653792583,.5,.8872983346207417]);weights=np.array([5/18,8/18,5/18])
        locations=self.measurement_end[:,None]-.1+.1*offsets
        values=solution.sol(locations.ravel()).reshape(2,len(self.measurement_end),3)
        means=values@weights;means=means.T+xi[9:11]
        if not np.isfinite(means).all():raise DomainError('Nonfinite temperature prediction')
        excursion=float(np.max(abs(solution.y-xi[7:9,None])))
        return means.ravel(),{'wall_s':time.monotonic()-start,'nfev':solution.nfev,
            'excursion_K':excursion,'local_domain_ok':excursion<=min(10.,.1*Tr),
            'minimum_temperature_K':float(solution.y.min()),'maximum_temperature_K':float(solution.y.max())}

    def nulls(self,design):
        x=self.x;scale=np.array([1+x[0],1+x[1],1.,x[3],x[4],x[5],0.,0.,0.,0.,0.,1+x[11]])
        h=np.eye(12)[6];out={'common_Q_B_gauge':h,'thermal_and_power_scale':scale}
        if max(abs(np.asarray(design['power_W'])))==0:out['unused_electrical_gain']=np.eye(12)[11]
        return out

    def targets(self):
        N=np.eye(12)[4];Q=N+np.eye(12)[3]+np.eye(12)[6]
        return {'N_fixed_state_W':N,'Q_fixed_state_W':Q}
