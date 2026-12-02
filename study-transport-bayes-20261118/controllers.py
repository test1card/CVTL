"""Causal policy and observed-only terminal protocol shared by every candidate."""
from collections import deque
import math
import numpy as np
from bayes import BayesEstimator

class Manager:
    def __init__(self,prior,config):
        self.prior=prior;self.config=config;self.estimator=BayesEstimator(prior)
        self.previous=0.;self.tail=False;self.zero_time=None;self.stop=False;self.steady=None
        self.last_probe=-1e20;self.probe_end=None;self.probe_amp=0.;self.probes=[]
        self.bin_end=0.;self.bins=deque(maxlen=120);self.cool_since=None
        self.log=[self.estimator.summary(0.)];self.last_ingest=0.

    def power_for_bucket(self,obs,tick,query_time):
        bucket=max(0,int(math.floor((query_time+1e-7)/2)))
        lo=np.searchsorted(obs['time_s'],2*bucket+1e-7)
        hi=np.searchsorted(obs['time_s'],min(tick,2*bucket+2)+1e-8)
        ts=obs['time_s'][lo:hi]
        ok=(obs['iv_delivery_s'][lo:hi]<=tick)&np.isfinite(obs['voltage_v'][lo:hi])&np.isfinite(obs['current_a'][lo:hi])
        if not ok.any():return self.estimator.last_power
        power=obs['voltage_v'][lo:hi][ok]*obs['current_a'][lo:hi][ok]
        return float(np.mean(power))

    def ingest(self,obs,tick):
        hi=min(len(obs['time_s']),round(tick/.4)+1)
        lo=max(0,hi-12)
        good=(obs['temperature_delivery_s'][lo:hi]<=tick)&np.isfinite(obs['stage1_k'][lo:hi])&np.isfinite(obs['stage2_k'][lo:hi])&np.isfinite(obs['fixture_k'][lo:hi])
        ids=np.flatnonzero(good)+lo
        if not len(ids):return
        idx=int(ids[-1])
        if idx<=self.estimator.last_packet:return
        end=float(obs['time_s'][idx]);start=end-min(.1,end)
        # Deliberate 2-s thinning: each retained temperature packet is assimilated once.
        # Integrate intervening electrical steps using available U/I in each bucket,
        # never use true_heater_w or the exact applied command as an observation.
        boundaries=np.arange(2*(math.floor(self.estimator.t/2)+1),start-1e-9,2.)
        for edge in boundaries:
            power=self.power_for_bucket(obs,tick,self.estimator.t+1e-6)
            self.estimator.predict(float(edge),power)
        power=self.power_for_bucket(obs,tick,max(0.,start))
        self.estimator.observe(idx,end,tick,float(obs['stage1_k'][idx]),float(obs['stage2_k'][idx]),float(obs['fixture_k'][idx]),power)
        self.last_ingest=tick

    def command(self,obs,tick,port,bridge_request):
        self.ingest(obs,tick)
        estimate=self.estimator.summary(tick)
        if self.tail:return 0.,estimate['v2_K_s'],0.
        if self.config['controller']=='copper':return float(bridge_request),estimate['v2_K_s'],0.
        if self.estimator.updates<5:return 0.,estimate['v2_K_s'],0.
        knobs=self.config.get('parameters',{})
        vnodes=np.asarray(knobs.get('rate_nodes_K_s',[.002,.006,.025,.04]))
        temp=max(2.8,min(300.,estimate['t2_K']))
        speed=float(np.exp(np.interp(np.log(temp),np.log([4.,10.,50.,300.]),np.log(vnodes))))
        if self.config['controller']=='posterior_rate':
            capacity_sd=math.hypot(estimate['Cf_sd_J_K'],estimate['C2_sd_J_K'])
            budget=float(knobs.get('risk_fraction',.02))*max(abs(estimate['q_mean_W']),.1)
            speed=min(speed,max(1e-5,budget/max(capacity_sd,1e-8)))
        capacity=estimate['Cf_J_K']+estimate['C2_J_K']
        ff=estimate['n_mean_W']-capacity*speed
        gain=float(knobs.get('feedback_gain',.2))
        target=max(0.,.7*self.previous+.3*ff+gain*capacity*(estimate['v2_K_s']-speed))
        if self.config.get('probe'):
            # A disclosed local Gaussian information proxy, not exact nonlinear EIG.
            uncertainty=math.hypot(estimate['Cf_sd_J_K'],estimate['C2_sd_J_K'])/max(capacity,1e-9)
            amplitude=float(knobs.get('probe_fraction',.1))*max(self.previous,2.)
            duration=30.;noise=.002*math.sqrt(2)
            signal=amplitude*duration/max(capacity,1e-9)
            information=.5*math.log1p((signal*uncertainty/noise)**2)
            if tick-self.last_probe>=1800 and temp>10 and uncertainty>.025 and information>1.:
                self.last_probe=tick;self.probe_end=tick+2*duration
                self.probe_amp=min(amplitude,max(0.,25.92-self.previous))
                self.probes.append({'time_s':tick,'amplitude_W':self.probe_amp,'duration_s':2*duration,'information_proxy_nats':information})
            if self.probe_end is not None and tick<self.probe_end:
                target=max(0.,target+self.probe_amp*(1 if tick<self.probe_end-duration else -1))
        tau=float(knobs.get('power_tau_s',30.))
        request=self.previous+(1-math.exp(-2/tau))*(target-self.previous)
        return max(0.,request),estimate['v2_K_s'],estimate['v2_K_s']-speed

    def after_tick(self,obs,tick,heater):
        self.previous=float(heater)
        self.ingest(obs,tick)
        self.log.append(self.estimator.summary(tick))
        hi=min(len(obs['time_s']),round(tick/.4)+1)
        lo=max(0,hi-80);tt=obs['time_s'][lo:hi]
        good=(obs['temperature_delivery_s'][lo:hi]<=tick)&np.isfinite(obs['stage2_k'][lo:hi])
        ts=tt[good];ys=obs['stage2_k'][lo:hi][good]
        if not self.tail and len(ts)>2:
            keep=ts>=ts[-1]-30.-1e-8
            if ts[keep][-1]-ts[keep][0]>=29.6 and np.max(np.diff(ts[keep]))<=.8+1e-8 and np.all(ys[keep]<=4.2):
                self.tail=True
        if self.tail and self.zero_time is None and heater==0.:self.zero_time=float(tick)
        if tick-self.bin_end<10.-1e-8:return
        self.bin_end=tick
        lo=np.searchsorted(obs['time_s'],tick-10.,side='left')
        eligible=(obs['temperature_delivery_s'][lo:hi]<=tick)
        values=np.column_stack([obs[node+'_k'][lo:hi] for node in ('stage1','stage2','fixture')])
        eligible &= np.isfinite(values).all(axis=1)
        if eligible.sum()<20:
            self.bins.clear();return
        self.bins.append((tick,values[eligible].mean(axis=0)))
        if self.zero_time is None or tick-self.zero_time<1200 or len(self.bins)<120:return
        if self.bins[0][0]<self.zero_time+10-1e-8:return
        values=np.stack([row[1] for row in self.bins]);records=[]
        for v in (values[:60],values[60:]):
            x=np.arange(60)*10/60;x-=x.mean()
            slope=x@v/(x@x);span=np.ptp(v,axis=0)
            hfirst=np.array([np.interp(v[0,j],self.prior['temperature_K'],self.prior[key]) for j,key in enumerate(['H1_J','H2_J','Hf_J'])])
            hlast=np.array([np.interp(v[-1,j],self.prior['temperature_K'],self.prior[key]) for j,key in enumerate(['H1_J','H2_J','Hf_J'])])
            residual=float(np.abs(hlast-hfirst).sum()/590.)
            passed=bool(np.all(abs(slope)<=.001)&np.all(span<=.01)&(residual<=.005))
            records.append({'slope_K_min':slope.tolist(),'span_K':span.tolist(),'storage_residual_W':residual,'passed':passed})
        if all(r['passed'] for r in records):
            self.stop=True;self.steady={'begin_s':tick-1200,'end_s':tick,'blocks':records,'observations_only':True}
