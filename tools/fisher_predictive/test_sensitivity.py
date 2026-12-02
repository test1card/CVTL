"""Bounded analytic and sensitivity checks for tools/fisher_predictive/sensitivity.py.

Direct evidence only: analytic f_x/f_xi vs point finite differences, the aperture
mean vs the frozen model, the variational Jacobian vs central differences of that
mean, the S/scales gauge, sensor-offset and h columns, the frozen analytic nulls,
initial-memory decay, the 10 s future state and its gradient, and solver
refinement.  No server, no 64-case validation, no campaign.

Run as a script to write the receipt (29 solve_ivp calls):
    python tools/fisher_predictive/test_sensitivity.py
-> .local/output/vtn-fisher-predictive-20261123/sensitivity-tests.json
"""
import hashlib, json, sys, unittest
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'.local/output/vtn-fisher-predictive-20261123'
sys.path.insert(0, str(HERE))
from sensitivity import VariationalModel, load_inputs, DomainError  # noqa: E402
from model import Model  # noqa: E402

ORDER = ['af','a2','log_G','bf_W','n0_W','nT_W','h_W','T20_K','Tf0_K','bias_T2_K','bias_Tf_K','gain_P']
COLS, STEPS = (7, 11), (1e-2, 1e-3, 1e-4)
U = 2.5714380568462247  # last design power, pure point test only


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def null_residual(J, scales, design, model):
    """Frozen analytic null vectors in scaled coordinates, unwhitened identity."""
    out = {}
    for name, v in model.nulls(design).items():
        A, w = J*scales, v/scales
        out[name] = float(np.linalg.norm(A@w)/(max(1., np.linalg.norm(A, 2))*np.linalg.norm(w)))
    return out


class SensitivityTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.inputs = load_inputs()
        cls.anchor = next(a for a in cls.inputs['anchors'] if a['regime'] == 'T5')
        cls.m = VariationalModel(cls.inputs, cls.anchor)
        cls.xi, cls.U1, cls.U4 = cls.m.x.copy(), cls.m.designs()[1], cls.m.designs()[4]
        cls.receipt = {'checks': {}}
        cls.mean, cls.J, cls.meta = cls.m.forward(cls.xi, cls.U1)
        cls.old, cls.old_meta = Model.forward(cls.m, cls.xi, cls.U1)
        cls.mean4, cls.J4, cls.meta4 = cls.m.forward(cls.xi, cls.U4)
        cls.old4 = Model.forward(cls.m, cls.xi, cls.U4)[0]
        cls.ref, cls.refJ, cls.ref_meta = cls.m.forward(cls.xi, cls.U1, refined=True)
        cls.fut, cls.futJ, cls.fut_meta = cls.m.forward(cls.xi, cls.U1, future_s=10.)
        cls.solves = (cls.meta['n_segments'] + cls.meta4['n_segments']
                      + cls.ref_meta['n_segments'] + cls.fut_meta['n_segments'] + 2)
        cls.fd, cls.fd_meta = {}, {}
        for j in COLS:
            for h in STEPS:
                xa, xb = cls.xi.copy(), cls.xi.copy()
                xa[j] += h
                xb[j] -= h
                ya, ja, ma = cls.m.forward(xa, cls.U1, with_sensitivity=False)
                cls.fd[(j, h)] = (ya - cls.m.forward(xb, cls.U1, with_sensitivity=False)[0])/(2.*h)
                cls.fd_meta[(j, h)], cls.none_J = ma, ja
                cls.solves += 2
        cls.fut_fd = {}
        for eps in (-1e-4, 1e-4):
            x = cls.xi.copy()
            x[11] += eps
            cls.fut_fd[eps] = cls.m.forward(x, cls.U1, with_sensitivity=False,
                                            future_s=10.)[2]['future_state_K']
            cls.solves += 1

    def test_01_analytic_jacobians_against_point_fd(self):
        rec = {}
        for y, z in ((5., 5.), (4.9, 5.05)):
            fx, fxi = self.m.fx_fxi(self.xi, y, z, u=U)

            def rates(x, yy=y, zz=z):
                return np.array(self.m._eval(x, yy, zz, U, 0., False))

            h, e = 1e-5, {'fx': 0., 'fxi': 0.}
            for j in range(2):
                up = (y + h, z) if j == 0 else (y, z + h)
                dn = (y - h, z) if j == 0 else (y, z - h)
                fd = (rates(self.xi, *up) - rates(self.xi, *dn))/(2.*h)
                e['fx'] = max(e['fx'], np.abs(fd - fx[:, j]).max()/np.abs(fx[:, j]).max())
            for j in range(12):
                d = np.zeros(12)
                d[j] = 1e-5*max(self.m.scales[j], 1e-3)
                fd = (rates(self.xi + d) - rates(self.xi - d))/(2.*d[j])
                den = np.abs(fxi[:, j]).max()
                e['fxi'] = max(e['fxi'], np.abs(fd - fxi[:, j]).max()/den if den else abs(fd).max())
            self.assertLess(e['fx'], 1e-6)
            self.assertLess(e['fxi'], 1e-6)
            rec[f'state_{y}_{z}'] = e
        np.testing.assert_array_equal(self.m.fx_fxi(self.xi)[1][:, 6], 0.)
        np.testing.assert_array_equal(self.m.fx_fxi(self.xi)[1][:, 9:11], 0.)
        self.receipt['checks']['analytic_vs_point_fd'] = rec

    def test_02_mean_matches_frozen_model(self):
        self.assertEqual(self.mean.shape, (2*len(self.m.measurement_end),))
        e1, e4 = float(np.abs(self.mean - self.old).max()), float(np.abs(self.mean4 - self.old4).max())
        ex = abs(self.meta['excursion_K'] - self.old_meta['excursion_K'])
        for value in (e1, e4, ex):
            self.assertLess(value, 1e-6)
        self.assertTrue(self.meta['local_domain_ok'])
        self.receipt['checks']['mean_vs_frozen'] = {
            'U1_K': e1, 'U4_K': e4, 'excursion_K': ex, 'tolerance_K': 1e-6,
            'excursion_value_K': self.meta['excursion_K'], 'nfev_U1': self.meta['nfev'],
            'nfev_U4': self.meta4['nfev'], 'segments': [self.meta['n_segments'], self.meta4['n_segments']],
            'aperture_s': .1, 'gauss_weights': [5/18, 8/18, 5/18],
            'wall_s': [self.meta['wall_s'], self.meta4['wall_s'], self.ref_meta['wall_s']]}

    def test_03_variational_jacobian_against_central_fd(self):
        rec = {}
        for j in COLS:
            cmax = float(np.abs(self.J[:, j]).max())
            for h in STEPS:
                err = float(np.abs(self.fd[(j, h)] - self.J[:, j]).max())
                self.assertLess(err/cmax, 1e-4, f'column {j} step {h}')
                rec[f'c{j}_h{h}'] = {'abs_err': err, 'rel_to_colmax': err/cmax}
        self.assertIsNone(self.none_J)
        self.assertIsNone(self.fd_meta[(7, 1e-3)]['final_state_J_physical'])
        self.receipt['checks']['variational_vs_central_fd'] = {
            'columns': list(COLS), 'steps': list(STEPS), 'tolerance_rel': 1e-4,
            'colmax': {str(j): float(np.abs(self.J[:, j]).max()) for j in COLS}, **rec}

    def test_04_scale_gauge_offset_h_column_and_nulls(self):
        for J in (self.J, self.J4):
            n = len(J)//2
            np.testing.assert_array_equal(J[0::2, 9], np.ones(n))
            np.testing.assert_array_equal(J[1::2, 10], np.ones(n))
            np.testing.assert_array_equal(J[1::2, 9], 0.)
            np.testing.assert_array_equal(J[0::2, 10], 0.)
            np.testing.assert_array_equal(J[:, 6], 0.)
            self.assertLess(float(np.abs(J[:, 8]).max()), 1e-2)
        nulls = {name: null_residual(J, self.m.scales, d, self.m)
                 for name, J, d in (('U1', self.J, self.U1), ('U4', self.J4, self.U4))}
        for row in nulls.values():
            for value in row.values():
                self.assertLess(value, 1e-8)
        self.receipt['checks']['gauge_offset_and_nulls'] = {
            'bias_rows_exact_one': True, 'h_column_exact_zero': True, 'scales': self.m.scales.tolist(),
            'col3_max': float(np.abs(self.J[:, 3]).max()), 'col11_max': float(np.abs(self.J[:, 11]).max()),
            'null_residuals': nulls, 'null_tolerance': 1e-8,
            'note': 'scales 3 and 11 are far from 1, so check 03 fixes the S/scales gauge'}

    def test_05_initial_memory_and_final_state(self):
        fJ = self.meta['final_state_J_physical']
        self.assertEqual(fJ.shape, (2, 12))
        self.assertEqual(np.shape(self.meta['final_state_K']), (2,))
        j7, j8 = float(np.abs(self.J[:, 7]).min()), float(np.abs(self.J[:, 8]).max())
        self.assertGreater(j7, .5)
        self.assertLess(j8, 1e-2)
        trail = float(max(abs(fJ[0, 7] - self.J[-2, 7]), abs(fJ[1, 7] - self.J[-1, 7])))
        self.assertLess(trail, .01*float(np.abs(self.J[:, 7]).max()))
        self.receipt['checks']['initial_memory'] = {
            'T20_min_abs_J': j7, 'Tf0_max_abs_J': j8, 'final_vs_last_row': trail,
            'final_state_K': self.meta['final_state_K'].tolist(), 'final_state_J_physical': fJ.tolist(),
            'note': 'Tf0 is the ultra-small fast-mode column (tau~16 ms << 100 ms aperture);'
                    ' the 12 coordinates are not forced identifiable'}

    def test_06_future_extension_and_gradient(self):
        self.assertLess(float(np.abs(self.fut - self.mean).max()), 1e-9)
        self.assertEqual(self.fut_meta['n_meas'], self.meta['n_meas'])
        fs, fj = self.fut_meta['future_state_K'], self.fut_meta['future_state_J_physical']
        self.assertEqual((np.shape(fs), np.shape(fj)), ((2,), (2, 12)))
        fd = (self.fut_fd[1e-4] - self.fut_fd[-1e-4])/2e-4
        err = float(np.abs(fd - fj[:, 11]).max())
        self.assertLess(err/max(float(np.abs(fj[:, 11]).max()), 1e-12), 1e-4)
        move = float(np.abs(fj - self.meta['final_state_J_physical']).max())
        self.assertGreater(move, 1e-3)
        self.assertGreater(float(np.abs(fs - self.meta['final_state_K']).max()), 0.)
        self.assertEqual(self.fut_meta['future_endpoint_kind'],
                         'physical_state_memory_not_learned_parameter')
        self.receipt['checks']['future_extension'] = {
            'future_state_K': fs.tolist(), 'future_state_J_gP': fj[:, 11].tolist(),
            'gP_fd': fd.tolist(), 'gP_abs_err': err, 'rows_shift_K': float(np.abs(self.fut - self.mean).max()),
            'change_from_60s_Jacobian': move, 'excursion_K': self.fut_meta['excursion_K']}

    def test_07_solver_refinement_converged(self):
        e = float(np.abs(self.ref - self.mean).max())
        cj = float(np.abs(self.refJ - self.J).max()/np.abs(self.J).max())
        self.assertLess(e, 1e-6)
        self.assertLess(cj, 1e-4)
        self.receipt['checks']['solver_refinement'] = {
            'mean_K': e, 'J_rel': cj, 'nfev_default': self.meta['nfev'], 'nfev_refined': self.ref_meta['nfev']}

    def test_08_domain_and_frozen_truth_population(self):
        with self.assertRaises(DomainError):
            self.m.forward(self.xi + .11*np.eye(12)[0], self.U1)
        _, hi = self.m.bounds()
        self.assertAlmostEqual(hi[3], 2.*self.anchor['Bf_W'])
        x = self.xi.copy()
        x[3] = 2.
        self.m._check(x)  # truth-stress bf envelope, never an estimated coordinate
        bank_path = OUT/'validation-bank.json'
        if not bank_path.is_file():
            bank_path = Path(__file__).with_name('validation-bank.json')
        bank = json.loads(bank_path.read_text())['cases']
        for case in bank:
            self.m._check(np.array([case['parameters'][k] for k in ORDER]))
        self.receipt['checks']['domain'] = {
            'estimator_bf_upper_W': float(hi[3]), 'forward_bf_upper_W': 2.,
            'bank_cases_admissible': len(bank),
            'bank_strata': sorted({c['stratum'] for c in bank}),
            'quadratic_truth_W_values': sorted({c['quadratic_truth_W'] for c in bank})}


def main():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(SensitivityTests))
    rec = SensitivityTests.receipt
    rec.update({
        'status': 'pass' if result.wasSuccessful() else 'fail', 'tests_run': result.testsRun,
        'failures': [str(t) for t, _ in result.failures + result.errors],
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'sources_sha256': {
            'tools/fisher_predictive/sensitivity.py': sha(HERE/'sensitivity.py'),
            'tools/fisher_predictive/test_sensitivity.py': sha(Path(__file__).resolve()),
            'tools/fisher_identifiability/model.py': sha(HERE.parent/'fisher_identifiability/model.py'),
            'tools/fisher_identifiability/inputs.json': sha(HERE.parent/'fisher_identifiability/inputs.json')},
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__,
                        'scipy': __import__('scipy').__version__},
        'solve_ivp_calls': SensitivityTests.solves,
        'scope': 'bounded direct checks at the T5 anchor, U1/U4, 60 s + 10 s future;'
                 ' no 64-case validation, campaign, server or hardware',
        'estimator_receives_truth': False, 'quadratic_truth_is_estimated_parameter': False,
        'future_endpoint_is_learned_parameter': False})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'sensitivity-tests.json').write_text(json.dumps(rec, indent=2, default=float) + '\n')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
