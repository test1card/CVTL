"""Additional contract tests of target gradients, prior separation and bank design."""
from pathlib import Path
import json,sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/fisher_identifiability'))
from model import Model
from inference import functional,predict_fixed,future_N

def input_path():
    p=ROOT/'.local/output/vtn-fisher-execution-20261119/inputs.json'
    return p if p.exists() else Path(__file__).with_name('inputs.json')

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs=json.loads(input_path().read_text());cls.m=Model(cls.inputs,next(a for a in cls.inputs['anchors'] if a['regime']=='T5'))
    def test_fixed_target_gradients(self):
        m=self.m;x=m.x.copy()
        for T in [4.9,5.,5.1]:
            values,g=functional(m,x,T)
            for j in [3,4,5,6]:
                h=m.scales[j]*1e-4;xp=x.copy();xm=x.copy();xp[j]+=h;xm[j]-=h
                plus,_=functional(m,xp,T);minus,_=functional(m,xm,T)
                for name in values:self.assertAlmostEqual((plus[name]-minus[name])/(2*h),g[name][j],places=7)
    def test_gauge_added_once(self):
        m=self.m;x=m.x.copy();a,_=functional(m,x,5.);x[6]+=.01;b,_=functional(m,x,5.)
        self.assertAlmostEqual(a['Q_total'],m.x[4]+m.x[3]+m.anchor['B2_nom_W'])
        self.assertAlmostEqual(b['Q_total']-a['Q_total'],.01)
        self.assertEqual(a['N'],b['N']);self.assertEqual(a['Q_id'],b['Q_id'])
    def test_neighbors_are_not_e4_target(self):
        m=self.m;a=predict_fixed(m,m.x,m.K)
        n=[r for r in a if r['functional']=='N']
        self.assertGreater(n[0]['sd_W'],n[1]['sd_W']);self.assertGreater(n[2]['sd_W'],n[1]['sd_W'])
    def test_quadratic_truth_not_inferred_parameter(self):
        m=self.m;a,_=functional(m,m.x,5.1);b,g=functional(m,m.x,5.1,.1)
        self.assertAlmostEqual(b['N']-a['N'],.001)
        self.assertEqual(len(g['N']),12)
    def test_dynamic_gradient_contains_state_uncertainty(self):
        m=self.m;x=m.x.copy();S=np.zeros((2,12));S[0,4]=.5
        meta={'future_state_K':[4.9,4.9],'future_state_J_physical':S}
        result=future_N(m,x,m.K,meta)
        self.assertAlmostEqual(result['gradient_total'][4],1+.5*x[5])
    def test_same_noise_for_pair(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location('predictive_executor_test',Path(__file__).with_name('run.py'))
        run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
        case={'noise_seed':123,'drift_amplitude_K':.001}
        np.testing.assert_array_equal(run.noise_for(self.m,case),run.noise_for(self.m,case))
    def test_bank_is_fixed_and_not_resampled(self):
        path=ROOT/'.local/output/vtn-fisher-predictive-20261123/validation-bank.json'
        if not path.exists():path=Path(__file__).with_name('validation-bank.json')
        bank=json.loads(path.read_text());self.assertEqual(len(bank['cases']),32)
        self.assertEqual(sum(c['quadratic_truth_W']!=0 for c in bank['cases']),16)
        self.assertEqual(len({c['case_id'] for c in bank['cases']}),32)
        self.assertFalse(bank['estimator_receives_truth'])

if __name__=='__main__':
    import test_sensitivity
    suite=unittest.TestLoader().loadTestsFromTestCase(Contracts)
    suite.addTests(unittest.TestLoader().loadTestsFromModule(test_sensitivity))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
