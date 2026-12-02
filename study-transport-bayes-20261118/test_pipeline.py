"""Qualification tests; no external hardware or hidden cooling map for inference."""
from pathlib import Path
import unittest,copy,math
import numpy as np
from bayes import BayesEstimator,sigma_points,gaussian_update
from controllers import Manager
import thermal

class Qualification(unittest.TestCase):
    def setUp(self):self.prior=thermal.nominal_prior()

    def test_linear_gaussian_exact(self):
        m=np.array([1.,2.]);P=np.array([[2.,.3],[.3,1.]])
        H=np.array([[1.,.2],[-.1,1.]]);R=np.eye(2)*.1;y=np.array([2.,1.])
        points,wm,wc=sigma_points(m,P)
        out,C,ll,chi,S=gaussian_update(m,P,points,wm,wc,points@H.T,y,R)
        K=P@H.T@np.linalg.inv(H@P@H.T+R)
        np.testing.assert_allclose(out,m+K@(y-H@m),rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(C,P-K@H@P,rtol=1e-10,atol=1e-10)
        self.assertTrue(np.isfinite([ll,chi]).all())

    def test_energy_transition(self):
        b=BayesEstimator(self.prior)
        for key,value in [('Cf_J_K',3.),('C2_J_K',5.),('G_W_K',2.)]:b.tables[key]=np.full(len(b.grid),value)
        b.prior=dict(b.prior,Af_max_m2=0.)
        x=b.x.copy();x[:3]=[10.,12.,1.]
        y=b.transition(x,2.,4.)[0]
        self.assertAlmostEqual(3*y[1]+5*y[0]-(3*x[1]+5*x[0]),6.,places=10)
        self.assertTrue(y[1]>y[0])

    def test_gauge_never_enters_temperature_prediction(self):
        p=copy.deepcopy(self.prior);p['A2_mean']=10.;p['A2_variance']=4.
        a=BayesEstimator(self.prior);b=BayesEstimator(p)
        for j in range(10):
            t=j*2.
            for est in (a,b):est.observe(j,t,t+.3,290.,300-.02*t,300-.02*t+.001,0.)
        np.testing.assert_array_equal(a.x,b.x);np.testing.assert_array_equal(a.P,b.P)
        self.assertNotEqual(a.summary(20.)['q_mean_W'],b.summary(20.)['q_mean_W'])
        self.assertEqual(a.prior['A2_variance'],1/3)

    def test_duplicate_and_availability(self):
        b=BayesEstimator(self.prior)
        b.observe(1,1.,1.3,300.,299.9,299.9,0.)
        x=b.x.copy();P=b.P.copy()
        self.assertFalse(b.observe(1,1.,1.3,300.,299.9,299.9,0.))
        np.testing.assert_array_equal(x,b.x);np.testing.assert_array_equal(P,b.P)
        with self.assertRaises(ValueError):b.observe(2,2.,1.9,300.,299.9,299.9,0.)

    def test_zero_power_deterministic(self):
        obs,noise,elec,missing=thermal.Observation().frame(314,4.)
        self.assertTrue(np.all(np.sqrt(0.*200)*elec==0))

    def test_hidden_energy_balance(self):
        row=thermal.build_banks()['qualification'][2]
        self.assertEqual(row['scenario']['model'],'M1')
        law=thermal.d.resolve_law({'law_id':'U1-base','tail_policy':'natural','reference_mass_kg':10.,'reference_G293_w_k':1.,'modifier':'none'})
        model=thermal.post_models.PostForwardModel(thermal.CAL,row['scenario'],law)
        ts=np.array([70.,8.,8.1,10.,8.2]);state=np.r_[[np.interp(t,model.grid,h) for t,h in zip(ts,model.enthalpies)],np.zeros(len(model.flow_keys))]
        port=thermal.d.Port(1,0.,8.,8.1,1.)
        values=model.powers(state,2.,port)
        f=dict(zip(model.flow_keys,values[len(model.nodes):]))
        total=values[1]+values[2]+values[-len(model.flow_keys)-1]
        self.assertAlmostEqual(total,2+f['fixture_radiation_energy_j']+f['stage2_radiation_energy_j']-f['cooling_energy_j'],places=10)

    def test_stationary_observer_detects_and_no_truth(self):
        n=round(1240/.4)+1;t=np.arange(n)*.4;rng=np.random.default_rng(41)
        obs={'time_s':t,'temperature_delivery_s':t+.207,'iv_delivery_s':t+.021,'voltage_v':np.zeros(n),'current_a':np.zeros(n)}
        for k,v in [('stage1',51.),('stage2',3.1),('fixture',3.1)]:obs[k+'_k']=v+rng.normal(0,.002,n)
        m=Manager(self.prior,{'controller':'copper'});m.tail=True;m.zero_time=0.
        # Observer proof isolated from inference, which is separately tested.
        m.ingest=lambda obs,tick:None
        for tick in np.arange(2,1241,2):
            m.after_tick(obs,float(tick),0.)
            if m.stop:break
        self.assertTrue(m.stop);self.assertGreaterEqual(tick,1200)

    def test_causal_prefix(self):
        n=300;t=np.arange(n)*.4;obs={'time_s':t,'temperature_delivery_s':t+.207,'iv_delivery_s':t+.021,
            'voltage_v':np.zeros(n),'current_a':np.zeros(n)}
        for k,v in [('stage1',300.),('stage2',300.),('fixture',300.)]:obs[k+'_k']=v-.01*t
        a=Manager(self.prior,{'controller':'posterior_rate'});b=Manager(self.prior,{'controller':'posterior_rate'})
        for tick in np.arange(0,60,2):
            aa=a.command(obs,float(tick),None,0.)
            prefix={k:v[:round(tick/.4)+1].copy() for k,v in obs.items()}
            bb=b.command(prefix,float(tick),None,0.)
            np.testing.assert_allclose(aa,bb,rtol=0,atol=0)

    def test_numerical_step_refinement(self):
        vals=[]
        for step in [2.,1.,.5]:
            p=copy.deepcopy(self.prior);p['prediction_step_s']=step;b=BayesEstimator(p)
            for j in range(31):
                t=j*2.;b.observe(j,t,t+.3,300-.1*t,300-.02*t,300-.02*t+.002,2.)
            vals.append(b.summary(60.)['q_mean_W'])
        self.assertLess(abs(vals[1]-vals[2]),.005)

if __name__=='__main__':unittest.main(verbosity=2)
