"""Approximate Bayesian thermal state-space filter, observation inputs only.

No cooling map or true scenario is imported. B2 is an independent external gauge
prior and cannot be learned from this likelihood. Uniform coefficient priors are
represented by stated Gaussian moments; this approximation is qualified separately.
"""
import numpy as np

SIGMA=5.670374419e-8
STATE=('T2','Tf','N','Cf_bounded_latent','C2_bounded_latent','G_bounded_latent','Af_bounded_latent','bias_T2','bias_Tf','drift','power_gain')

def logistic(x):return 1/(1+np.exp(-np.clip(x,-40,40)))

def psd(matrix):
    m=(matrix+matrix.T)*.5
    try:
        np.linalg.cholesky(m)
        return m
    except np.linalg.LinAlgError:
        w,v=np.linalg.eigh(m)
        return (v*np.maximum(w,1e-12))@v.T

def sigma_points(mean,cov,alpha=.5):
    n=len(mean);scale=alpha*alpha*n
    c=np.linalg.cholesky(psd(cov)*scale)
    points=np.vstack([mean,mean+c.T,mean-c.T])
    wm=np.full(2*n+1,1/(2*scale));wm[0]=1-n/scale
    wc=wm.copy();wc[0]+=1-alpha*alpha+2
    return points,wm,wc

def gaussian_update(mean,cov,points,wm,wc,ypoints,y,R):
    ym=wm@ypoints;dy=ypoints-ym;dx=points-mean
    S=psd((dy.T*wc)@dy+R);cross=(dx.T*wc)@dy
    L=np.linalg.cholesky(S);innovation=y-ym
    whiten=np.linalg.solve(L,innovation)
    gain=np.linalg.solve(S,cross.T).T
    updated=mean+gain@innovation
    posterior=psd(cov-gain@S@gain.T)
    loglik=-.5*(whiten@whiten+2*np.log(np.diag(L)).sum()+len(y)*np.log(2*np.pi))
    return updated,posterior,float(loglik),float(whiten@whiten),S

class BayesEstimator:
    def __init__(self,prior):
        self.prior=prior;self.grid=np.asarray(prior['temperature_K'])
        self.tables={k:np.asarray(prior[k]) for k in ('Cf_J_K','C2_J_K','G_W_K')}
        self.x=np.array([300.,300.,prior['net_prior_mean_W'],0.,0.,0.,0.,0.,0.,0.,0.])
        variances=[prior['initial_temperature_sd_K']**2]*2+[prior['net_prior_sd_W']**2]
        # A logit of an exact uniform has variance pi²/3. A Gaussian with these
        # moments is the declared logistic-normal approximation; support is exact.
        variances += [np.pi**2/3]*2
        variances += [np.pi**2/3,np.pi**2/3,
                      .005**2+.009**2,.005**2+.009**2,.005**2/3,2*.0025**2/3]
        self.P=np.diag(variances);self.P[7,8]=self.P[8,7]=.005**2
        self.t=0.;self.last_packet=-1;self.last_t1=300.;self.last_power=0.
        self.loglik=0.;self.innovation_chi2=0.;self.updates=0;self.warnings=0
        self.prediction_step=float(prior.get('prediction_step_s',1.))

    def properties(self,X):
        X=np.atleast_2d(X)
        cf=np.interp(X[:,1],self.grid,self.tables['Cf_J_K'])*(.9+.2*logistic(X[:,3]))
        c2=np.interp(X[:,0],self.grid,self.tables['C2_J_K'])*(.9+.2*logistic(X[:,4]))
        g=np.interp((X[:,0]+X[:,1])/2,self.grid,self.tables['G_W_K'])*np.exp(np.log(.5)+np.log(4)*logistic(X[:,5]))
        bf=SIGMA*self.prior['Af_max_m2']*logistic(X[:,6])*(300**4-X[:,1]**4)
        return cf,c2,g,bf

    def transition(self,X,dt,power):
        """Exact frozen-coefficient two-node map, substepped for C(T)/G(T)."""
        out=np.atleast_2d(X).copy()
        if dt<=0:return out
        steps=max(1,int(np.ceil(dt/self.prediction_step)));h=dt/steps
        for _ in range(steps):
            cf,c2,g,bf=self.properties(out)
            p=power/(1+np.clip(out[:,10],-.05,.05));net=out[:,2]
            total=cf+c2;energy=cf*out[:,1]+c2*out[:,0]+(p-net)*h
            rate=g*(1/cf+1/c2)
            forcing=p/cf+bf*(1/cf+1/c2)+net/c2
            fade=np.exp(-rate*h);one=-np.expm1(-rate*h)
            diff=(out[:,1]-out[:,0])*fade+forcing/rate*one
            out[:,0]=(energy-cf*diff)/total;out[:,1]=out[:,0]+diff
        return out

    def predict(self,end,power):
        if end<self.t-1e-8:raise ValueError('Backward prediction requires replay')
        dt=end-self.t
        if dt<=1e-10:return
        points,wm,wc=sigma_points(self.x,self.P)
        propagated=self.transition(points,dt,power)
        mean=wm@propagated;dx=propagated-mean;cov=(dx.T*wc)@dx
        tempmove=abs(mean[0]-self.x[0])/max(abs(self.x[0]),4.)
        scale=self.prior['net_process_relative']*max(1.,abs(self.x[2]))
        cov[2,2]+=scale**2*(tempmove+dt/self.prior['net_process_time_s'])
        # Small explicit thermal-model discrepancy, not extra instrument samples.
        cov[0,0]+=self.prior['model_temperature_diffusion_K2_s']*dt
        cov[1,1]+=self.prior['model_temperature_diffusion_K2_s']*dt
        # White U/I uncertainty enters as input uncertainty, not another thermal datum.
        sd_power=abs(power)*self.prior['electrical_relative_white_sd']
        if sd_power:
            response=(self.transition(self.x,dt,power+sd_power)-self.transition(self.x,dt,power))[0]
            cov+=np.outer(response,response)
        self.x,self.P,self.t=mean,psd(cov),end

    def observe(self,packet_id,measurement_end,available_at,t1,t2,tf,power):
        if available_at+1e-9<measurement_end:raise ValueError('Measurement cannot arrive before acquisition')
        if packet_id<=self.last_packet:return False
        if not np.isfinite([t1,t2,tf,power]).all() or power<0:return False
        aperture=min(self.prior['temperature_aperture_s'],max(0.,measurement_end))
        start=measurement_end-aperture
        if start<self.t-1e-8:raise ValueError('Overlapping retained apertures need a different joint likelihood')
        self.predict(start,power)
        points,wm,wc=sigma_points(self.x,self.P)
        nodes=np.array([.1127016653792583,.5,.8872983346207417]);weights=np.array([5/18,8/18,5/18])
        yp=np.zeros((len(points),2))
        for node,weight in zip(nodes,weights):
            loc=self.transition(points,aperture*node,power)
            yp+=weight*(loc[:,:2]+loc[:,7:9]+loc[:,9,None]*min((start+aperture*node)/9000.,1.))
        endpoints=self.transition(points,aperture,power)
        mean=wm@endpoints;dx=endpoints-mean;cov=psd((dx.T*wc)@dx)
        R=np.eye(2)*self.prior['temperature_white_sd_K']**2
        mean,cov,ll,chi,_=gaussian_update(mean,cov,endpoints,wm,wc,yp,np.array([t2,tf]),R)
        if not np.isfinite(mean).all():raise FloatingPointError('Nonfinite posterior')
        # Broad failure guards; no projection to true coefficient or temperature.
        if np.any(abs(mean[3:7])>35) or abs(mean[10])>.05:
            raise FloatingPointError('Posterior left admitted approximation domain')
        self.x,self.P,self.t=mean,cov,measurement_end
        self.last_packet=int(packet_id);self.last_t1=t1;self.last_power=power
        self.loglik+=ll;self.innovation_chi2=chi;self.updates+=1
        return True

    def summary(self,now,power=None):
        power=self.last_power if power is None else power
        points,wm,wc=sigma_points(self.x,self.P)
        points=self.transition(points,max(0.,now-self.t),power)
        cf,c2,g,bf=self.properties(points)
        bunit=SIGMA*self.prior['stage2_area_m2']*(300**4-points[:,0]**4)
        q=points[:,2]+bf+bunit*self.prior['A2_mean']
        qm=float(wm@q);qv=float(wc@((q-qm)**2))
        # Independent gauge prior is analytically marginalized, never assimilated.
        gauge=float(np.maximum(wm@(bunit*bunit),0)*self.prior['A2_variance'])
        qsd=float(np.sqrt(max(qv+gauge,1e-18)))
        mean=wm@points
        def stats(v):
            m=float(wm@v);return m,float(np.sqrt(max(wc@((v-m)**2),0.)))
        cf_m,cf_s=stats(cf);c2_m,c2_s=stats(c2);g_m,g_s=stats(g)
        n_m,n_s=stats(points[:,2]);bf_m,bf_s=stats(bf)
        v2=(mean[2]+bf_m-g_m*(mean[1]-mean[0]))/c2_m
        vf=(g_m*(mean[1]-mean[0])-power-bf_m)/cf_m
        return {'time_s':float(now),'measurement_time_s':self.t,'t1_K':self.last_t1,
          't2_K':float(mean[0]),'tf_K':float(mean[1]),'q_mean_W':qm,'q_sd_W':qsd,
          'q_q025_W':qm-1.95996398454*qsd,'q_q975_W':qm+1.95996398454*qsd,
          'n_mean_W':n_m,'n_sd_W':n_s,'Cf_J_K':cf_m,'Cf_sd_J_K':cf_s,
          'C2_J_K':c2_m,'C2_sd_J_K':c2_s,'G_W_K':g_m,'G_sd_W_K':g_s,
          'Bf_mean_W':bf_m,'Bf_sd_W':bf_s,'B2_mean_W':float(wm@bunit)*self.prior['A2_mean'],'gauge_variance_W2':gauge,
          'v2_K_s':float(v2),'vf_K_s':float(vf),'log_likelihood':self.loglik,
          'innovation_chi2':self.innovation_chi2,'updates':self.updates,
          'source_code':int(self.updates>0),'valid':True}

    def checkpoint(self):
        return {'state_names':STATE,'x':self.x.tolist(),'cov':self.P.tolist(),'time_s':self.t,
                'last_packet':self.last_packet,'last_power':self.last_power,'updates':self.updates,
                'likelihood_logsum':self.loglik,'prior_gauge_variance':self.prior['A2_variance']}
