"""Analytic and perturbed direct-model checks. No server or hardware access."""
from pathlib import Path
import json,unittest
import tempfile
import numpy as np
from model import Model
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).resolve().parents[2]/'.local/output/vtn-fisher-execution-20261119/inputs.json'
        if not path.exists():
            path=Path(__file__).with_name('inputs.json')
        if not path.exists():path=Path('fisher-inputs.json')
        cls.inputs=json.loads(path.read_text())
    def test_exact_gauge(self):
        m=Model(self.inputs,self.inputs['anchors'][2]);d=m.designs()[1]
        y,_=m.forward(m.x,d);x=m.x.copy();x[6]+=.02;other,_=m.forward(x,d)
        np.testing.assert_array_equal(y,other)
    def test_scale_symmetry(self):
        m=Model(self.inputs,self.inputs['anchors'][2]);d=m.designs()[1]
        y,_=m.forward(m.x,d);x=m.x.copy();k=1.02
        x[0]=k*(1+x[0])-1;x[1]=k*(1+x[1])-1;x[2]+=np.log(k)
        x[3:6]*=k;x[11]=k*(1+x[11])-1
        other,_=m.forward(x,d);np.testing.assert_allclose(y,other,atol=1e-8,rtol=0)
    def test_bias_columns(self):
        m=Model(self.inputs,self.inputs['anchors'][2]);d=m.designs()[1]
        y,_=m.forward(m.x,d);x=m.x.copy();x[9]+=.01;other,_=m.forward(x,d)
        np.testing.assert_allclose(other[::2]-y[::2],.01,atol=1e-12)
        np.testing.assert_array_equal(other[1::2],y[1::2])
    def test_input_fixed_and_clipped(self):
        for a in self.inputs['anchors']:
            m=Model(self.inputs,a)
            for d in m.designs():
                p=np.array(d['power_W']);t=np.array(d['time_s'])
                self.assertTrue((p>=0).all() and (p<=25.92).all())
                self.assertTrue((abs(np.diff(p))<=2*np.diff(t)+1e-10).all())
    def test_no_parameter_clipping(self):
        from model import DomainError
        m=Model(self.inputs,self.inputs['anchors'][2]);x=m.x.copy();x[0]=.11
        with self.assertRaises(DomainError):m.forward(x,m.designs()[1])
    def test_full_horizon_aperture(self):
        m=Model(self.inputs,self.inputs['anchors'][2]);d=m.designs()[1];y,s=m.forward(m.x,d)
        self.assertEqual(len(y),2*len(m.measurement_end));self.assertTrue(np.isfinite(y).all())
        self.assertTrue((m.row_delivery>=m.row_time).all())
        self.assertGreaterEqual(m.measurement_end[0],.1)
    def test_failed_pilot_cannot_verify_complete(self):
        import run as runner
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            for name in ['inputs.json','prior.json','designs.json','observation-model.json','parameter-scales.json','resource-contract.json','preflight-check.json']:
                runner.write(out/name,{})
            runner.write(out/'pilot-report.json',{'status':'failed'})
            runner.write(out/'source-hashes.json',{'modules':{},'inputs_sha256':runner.sha(out/'inputs.json')})
            runner.write(out/'status.json',{'completion':'partial','forward_calls':13})
            runner.write(out/'validation/not_run.json',{'reason':'failed pilot'})
            (out/'anchors.csv').write_text('regime\n')
            (out/'RESULTS.md').write_text('Partial, pilot failed\n')
            result=runner.verify(out)
            self.assertTrue(result['integrity_passed']);self.assertFalse(result['verification_passed'])
            self.assertFalse(result['main_complete']);self.assertFalse(result['pilot_passed'])
if __name__=='__main__':unittest.main(verbosity=2)
