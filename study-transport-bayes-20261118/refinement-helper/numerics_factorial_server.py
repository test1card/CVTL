"""Diagnostic numerics factorial around the frozen native-tau-004 incumbent.

Per dev physics (banks/dev.json[::2]) this runs four *new* legs -- (plant coarse,
Bayes step 0.5), (plant fine, step 1), (plant fine, step 0.25), (plant fine,
step 0.125) -- beside the two already-delivered legs (coarse, 1) and (fine, 0.5),
which are read from ``--reference-dir`` (staged cycle2-numerical-refinement).
The two axes are separated: ``plant`` is the frozen ``case['refined']`` numerics
switch (max_step/rtol/atol for the plant ODE), the Bayes step is
``prior['prediction_step_s']`` on a deep copy of the frozen prior.  No tuning, no
ranking, no re-qualification: thresholds stay at 0.005 W / 2 % and are only
*reported*.  The frozen study code is imported read-only from ``--code``.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, sys, time, traceback
from pathlib import Path
for _thread in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread]='1'
import numpy as np

FIXED_CONFIG_SHA256 = 'deb77fe42aac2af2c16aa617d2036539b69920044398665210b8ffa144358212'
EXPECTED_MANIFEST_SHA256 = 'dea854067fc7500024a80ab7c3c953152f2c835619091cfb7ca577290b31eea6'
PLANT = {'coarse': (1., 1e-8, 1e-10), 'fine': (.5, 1e-9, 1e-11)}  # thermal.run_case numerical_settings
NEW_LEGS = (('coarse', .5), ('fine', 1.), ('fine', .25), ('fine', .125))
REFERENCE_LEGS = {'coarse': ('coarse', 1.), 'fine': ('fine', .5)}
REFERENCE_MANIFESTS = ('refinement.json', 'numerical-analysis.json')
START_S, TAIL_S, TAIL_STEP_S, OBS_STEP_S = 60., 1200., 10., .4
Q_LIMIT_W, GRID_LIMIT = .005, .02


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def safe(x):
    if isinstance(x, dict):
        return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return safe(x.tolist())
    if isinstance(x, np.generic):
        return safe(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def check_config(config):
    if canonical_hash(config) != FIXED_CONFIG_SHA256:
        raise ValueError('config does not match fixed native-tau-004 incumbent %s' % FIXED_CONFIG_SHA256)


def manifest_digest(code):
    """Measured digest of the frozen 96-file payload; reports mismatching names instead of raising."""
    code, man = Path(code), Path(code) / 'source-hashes.json'
    if not man.exists():
        return {'error': 'missing source-hashes.json'}
    hashes = json.loads(man.read_text())
    bad = [n for n, d in hashes.items() if not (code / n).exists() or sha256(code / n) != d]
    return {'manifest_sha256': sha256(man), 'files': len(hashes), 'digest': canonical_hash(hashes), 'mismatched': bad}


def verify_sources(code):
    """Hard gate: abort before any run if the payload is not the qualified one."""
    m = manifest_digest(code)
    if m.get('error'):
        raise FileNotFoundError('%s/%s' % (code, m['error']))
    if m['mismatched']:
        raise ValueError('frozen source mismatch: %s' % m['mismatched'][:5])
    if m['manifest_sha256'] != EXPECTED_MANIFEST_SHA256:
        raise ValueError('scientific manifest is not the reviewed frozen version')
    return {k: m[k] for k in ('manifest_sha256', 'files', 'digest')}


def leg_name(plant, bstep):
    return '%s-bs%g' % (plant, bstep)


def task_matrix(case_ids):
    return [{'case_id': c, 'plant': p, 'prediction_step_s': b, 'leg': leg_name(p, b)}
            for c in case_ids for p, b in NEW_LEGS]


def phase_windows(end_s):
    """start = 0..60 s at 0.4 s, tail = last 1200 s at 10 s, transition = the 2 s grid between."""
    g = {'start': np.arange(0., min(START_S, end_s) + 1e-9, OBS_STEP_S),
         'whole': np.arange(0., end_s + 1e-9, 2.)}
    ts = max(START_S, end_s - TAIL_S)
    if ts < end_s - 1e-9:
        g['transition'] = np.arange(START_S, ts + 1e-9, 2.)
        g['tail'] = np.arange(ts, end_s + 1e-9, TAIL_STEP_S)
        g['tail_2s'] = np.arange(ts, end_s + 1e-9, 2.)   # compatible with the delivered numerical-analysis tail
    else:
        g['transition'] = g['tail'] = g['tail_2s'] = g['whole']
    return g


def _stat(d):
    if not d.size:
        return {'n': 0, 'max_abs_W': None, 'rms_W': None, 'bias_W': None,
                'max_signed_a_minus_b_W': None, 'max_signed_b_minus_a_W': None}
    return {'n': int(d.size), 'max_abs_W': float(np.max(np.abs(d))),
            'rms_W': float(np.sqrt(np.mean(d * d))), 'bias_W': float(np.mean(d)),
            'max_signed_a_minus_b_W': float(np.max(d)), 'max_signed_b_minus_a_W': float(-np.min(d))}


def _finite(t, q):
    t, q = np.asarray(t, float), np.asarray(q, float)
    ok = np.isfinite(t) & np.isfinite(q)
    if not ok.any():
        return None
    t, q = t[ok], q[ok]
    i = int(np.searchsorted(t, 0.))
    return t[i:], q[i:]


def diff_stats(t_a, q_a, t_b, q_b):
    """Symmetric Q-mean difference on the finite common measure window from t = 0."""
    a, b = _finite(t_a, q_a), _finite(t_b, q_b)
    if a is None or b is None:
        return {'available': False, 'reason': 'no finite samples'}
    if a[0].size < 2 or b[0].size < 2:
        return {'available': False, 'reason': 'fewer than two finite samples at t>=0'}
    if a[0][0] > 1e-9 or b[0][0] > 1e-9:
        return {'available': False, 'reason': 'series does not start at t=0'}
    end = float(min(a[0][-1], b[0][-1]))
    if not end > 0.:
        return {'available': False, 'reason': 'no positive common measure time'}
    out = {'available': True, 't_begin_s': 0., 't_end_s': end,
           'beyond_common_a_s': float(max(0., a[0][-1] - end)),
           'beyond_common_b_s': float(max(0., b[0][-1] - end)), 'phase': {}}
    for name, grid in phase_windows(end).items():
        out['phase'][name] = _stat(np.interp(grid, a[0], a[1]) - np.interp(grid, b[0], b[1])) if grid.size else _stat(np.array([]))
    out.update(n_common=out['phase']['whole']['n'], max_abs_W=out['phase']['whole']['max_abs_W'],
               rms_W=out['phase']['whole']['rms_W'],
               band_exceeded_at_0p005W=bool(out['phase']['whole']['max_abs_W'] is not None
                                            and out['phase']['whole']['max_abs_W'] > Q_LIMIT_W))
    return out


def grid_relative_change(a_cool_ref, a_cool_dense):
    if a_cool_ref is None or a_cool_dense is None:
        return None
    return float(abs(a_cool_ref - a_cool_dense) / max(abs(a_cool_ref), 1e-12))


def axis_between(a, b):
    axes = []
    if a.get('plant') != b.get('plant'):
        axes.append('plant_numerics')
    if a.get('prediction_step_s') != b.get('prediction_step_s'):
        axes.append('prediction_step')
    return '+'.join(axes) if axes else 'identical'


def _terminal_ok(t):
    return bool(t.get('terminal_reason') == 'observed_steady' and t.get('valid'))


def compare_pair(a, b):
    d = diff_stats(a['t'], a['q'], b['t'], b['q'])
    ta, tb = a.get('terminal') or {}, b.get('terminal') or {}
    sa, sb = ta.get('stop_time_s'), tb.get('stop_time_s')
    return {'a': a['name'], 'b': b['name'], 'axis': axis_between(a, b), 'q_mean': d,
            'terminal': {'a': ta, 'b': tb,
                         'stop_delta_s': None if sa is None or sb is None else float(sa - sb),
                         'horizon_truncated': bool(d.get('available') and (d.get('beyond_common_a_s') or d.get('beyond_common_b_s'))),
                         'both_observed_steady_valid': _terminal_ok(ta) and _terminal_ok(tb),
                         'not_observed_steady': [n for n, t in ((a['name'], ta), (b['name'], tb)) if not _terminal_ok(t)],
                         'rule': 'an earlier terminal stop is reported, not scored as solver failure; only terminal_reason != observed_steady '
                                 'or an invalid scorer makes a leg a real failure'},
            'diagnostic_only': True}


def load_reference(ref_dir, case_ids):
    """Read the staged delivered legs; verify declared hashes and the plant label. Never fabricates truth."""
    if not ref_dir:
        return {'status': 'absent', 'reason': '--reference-dir not supplied; reference legs (coarse,1) and (fine,.5) not compared',
                'legs': {}}, {}
    ref = Path(ref_dir)
    declared, manifests = {}, {}
    for name in REFERENCE_MANIFESTS:   # refinement.json carries the delivered scorer, numerical-analysis.json the file hashes
        p = ref / name
        if not p.exists():
            continue
        manifests[name] = sha256(p)
        for c in json.loads(p.read_text()).get('cases', []):
            d = declared.setdefault(c.get('case_id'), {'hashes': {}, 'hash_origin': {}, 'scorer': {}})
            for k, v in (c.get('input_hashes') or {}).items():
                d['hashes'].setdefault(k, v)
                d['hash_origin'].setdefault(k, name)
            for k in ('coarse_status', 'fine_status', 'coarse_A', 'fine_A', 'coarse_A_cool', 'fine_A_cool',
                      'grid_relative_difference', 'coarse_stop_s', 'fine_stop_s', 'max_time_aligned_Q_change_W'):
                if c.get(k) is not None:
                    d['scorer'].setdefault(k, c[k])
    rec, arrays = {}, {}
    for cid in case_ids:
        rec[cid] = {}
        for key, (plant, bstep) in REFERENCE_LEGS.items():
            est_p, sum_p = ref / cid / ('%s-estimates.npz' % key), ref / cid / ('%s-summary.json' % key)
            e = {'key': key, 'plant': plant, 'prediction_step_s': bstep, 'status': 'missing',
                 'prediction_step_source': 'delivered refinement scope (dt 1 s -> 0.5 s); the Bayes step is not recorded in the summary'}
            if est_p.exists() and sum_p.exists():
                d = declared.get(cid) or {}
                hashes = d.get('hashes') or {}
                hest = sha256(est_p)
                e['files'] = {'estimates': {'path': '%s/%s' % (cid, est_p.name), 'sha256': hest,
                                            'provenance': 'matches_declared_hash' if hashes.get(est_p.name) == hest
                                            else ('hash_mismatch' if hashes else 'not_declared'),
                                            'declared_in': (d.get('hash_origin') or {}).get(est_p.name)},
                              'summary': {'path': '%s/%s' % (cid, sum_p.name), 'sha256': sha256(sum_p),
                                          'provenance': 'matches_declared_hash' if (hashes.get(sum_p.name) == sha256(sum_p))
                                          else 'not_declared', 'declared_in': (d.get('hash_origin') or {}).get(sum_p.name)}}
                s = json.loads(sum_p.read_text()); num = s.get('numerics') or {}
                stop_s = s.get('stop_time_s')
                expect = PLANT[plant]
                label_ok = all(abs(float(num.get(k, -1.)) - v) < 1e-12 for k, v in
                               (('max_step_s', expect[0]), ('rtol', expect[1]), ('atol', expect[2])))
                z = np.load(est_p, allow_pickle=False)
                t, q = np.asarray(z['time_s'], float), np.asarray(z['q_mean_W'], float)
                e.update(plant_label_structurally_verified=label_ok, declared_numerics=num,
                         terminal_reason=s.get('terminal_reason'), stop_time_s=stop_s,
                         declared_scorer=d.get('scorer') or {},
                         n_samples=int(t.size), t_first_s=float(t[0]), t_last_s=float(t[-1]),
                         last_sample_matches_stop=bool(stop_s is not None and abs(t[-1] - stop_s) <= 2. + 1e-9))
                if e['files']['estimates']['provenance'] == 'hash_mismatch':
                    e['status'] = 'hash_mismatch'
                elif hashes.get(sum_p.name) is not None and hashes[sum_p.name]!=sha256(sum_p):
                    e['status'] = 'summary_hash_mismatch'
                elif not label_ok:
                    e['status'] = 'plant_label_mismatch'
                elif not (abs(t[0]) <= 1e-9 and np.all(np.diff(t) > 0) and np.all(np.isfinite(q))):
                    e['status'] = 'array_invalid'
                else:
                    e['status'] = 'verified'
                    arrays[(cid, 'ref:' + key)] = (t, q)
            rec[cid][key] = e
    ok = sum(1 for c in rec.values() for e in c.values() if e['status'] == 'verified')
    total = len(case_ids) * len(REFERENCE_LEGS)
    prov = [f['estimates']['provenance'] for c in rec.values() for e in c.values() if (f := (e.get('files') or {})).get('estimates')]
    return {'status': 'verified' if ok == total else ('partial' if ok else 'unusable'), 'dir': str(ref),
            'legs_verified': ok, 'legs_expected': total, 'manifests': manifests,
            'estimate_hash_verified_legs': prov.count('matches_declared_hash'),
            'estimate_hash_mismatch_legs': prov.count('hash_mismatch'),
            'estimate_hash_undeclared_legs': prov.count('not_declared'),
            'legs': rec}, arrays


def endpoint_diagnostics(error,temperature):
    error=np.asarray(error,float);temperature=np.asarray(temperature,float)
    if not len(error) or not np.isfinite(error).all():return None
    squares=error*error;total=float(squares.sum())
    trap=getattr(np,'trapezoid',None) or np.trapz
    integration=float(abs(trap(squares,x=np.log(temperature)))/np.log(300./4.))
    return {'first_point_signed_mixed_error':float(error[0]),
       'first_point_squared_mass_fraction':float(squares[0]/total) if total>0 else 0.,
       'logT_trapezoidal_RMS_secondary':float(np.sqrt(integration)),
       'scope':'quadrature/endpoint sensitivity only; no change to frozen primary discrete RMS'}

def _score(evaluate, est, truth, summary, n):
    saved = evaluate.T_GRID_K
    try:
        evaluate.T_GRID_K = np.geomspace(300., 4., n)
        r = evaluate.evaluate_case(est, truth, summary, include_curves=True)
    finally:
        evaluate.T_GRID_K = saved
    return {'grid_points': n, 'status': r['status'], 'valid': bool(r['valid']), 'A': r.get('A'),
            'A_cool': r.get('A_cool'), 'A_start': r.get('A_start'), 'A_tail': r.get('A_tail'),
            'terminal_reason': r.get('terminal_reason'), 'stop_time_s': r.get('stop_time_s'),
            'zero_time_s': r.get('zero_time_s'), 't_case_s': r.get('t_case_s'), 'time_4k_s': r.get('time_4k_s'),
            'steady_status': (r.get('steady') or {}).get('status'),
            'reasons': [x.get('code') for x in (r.get('reasons') or [])],
            'endpoint_diagnostics':endpoint_diagnostics(r['curves']['e_cool'],r['curves']['T_grid_K']) if r.get('curves') else None}


def peak_rss():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1]) * 1024, 'proc_self_status_VmHWM'
    except OSError:
        pass
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(v * (1024 if sys.platform.startswith('linux') else 1)), 'getrusage_ru_maxrss'


def _run_leg(task):
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    code, out = Path(task['code']), Path(task['output'])
    d = out / task['case_id'] / task['leg']
    d.mkdir(parents=True, exist_ok=True)
    rec = {'schema': 'numerics_factorial/leg/1', 'case_id': task['case_id'], 'leg': task['leg'],
           'plant': task['plant'], 'prediction_step_s': task['prediction_step_s'],
           'numerics_settings': list(PLANT[task['plant']]), 'status': 'failed', 'error': None}
    before = manifest_digest(code)
    start = time.monotonic()
    try:
        if str(code) not in sys.path[:1]:
            sys.path.insert(0, str(code))
        import thermal, evaluate
        prior = json.loads(Path(task['prior_path']).read_text())
        rec['prior_sha256'] = task['prior_sha256']
        rec['prior_prediction_step_frozen_s'] = float(prior.get('prediction_step_s', 1.))
        prior['prediction_step_s'] = float(task['prediction_step_s'])
        rec['prior_change'] = ['prediction_step_s'] if prior['prediction_step_s'] != rec['prior_prediction_step_frozen_s'] else []
        case = dict(task['case'])
        case['refined'] = task['plant'] == 'fine'
        obs, cmd, truth, summary, est = thermal.run_case(case, task['config'], prior)
        np.savez_compressed(d / 'estimates.npz', **est)
        (d / 'summary.json').write_text(json.dumps(safe(summary), ensure_ascii=False, indent=2) + '\n')
        rec['scorers'] = {str(n): _score(evaluate, est, truth, summary, n) for n in (3201, 6401, 12801)}
        rec['grid_relative_change'] = grid_relative_change(rec['scorers']['3201'].get('A_cool'), rec['scorers']['6401'].get('A_cool'))
        rec.update(stop_time_s=summary.get('stop_time_s'), terminal_reason=summary.get('terminal_reason'),
                   zero_time_s=summary.get('zero_time_s'), observer_steady=summary.get('observer_steady'),
                   engine_hash=summary.get('engine_hash'), n_samples=int(est['time_s'].size),
                   bayes_updates=int(est['updates'][-1]) if 'updates' in est else None,
                   estimates_sha256=sha256(d / 'estimates.npz'), summary_sha256=sha256(d / 'summary.json'))
        rec['status'] = 'complete'
    except Exception:
        rec['error'] = traceback.format_exc()[-4000:]
    rec['wall_s'] = time.monotonic() - start
    after = manifest_digest(code)
    rec['source'] = {'before': before, 'after': after, 'unchanged': before == after}
    rec['peak_rss_bytes'], rec['peak_rss_source'] = peak_rss()
    (d / 'provenance.json').write_text(json.dumps(safe(rec), ensure_ascii=False, indent=2) + '\n')
    return safe(rec)


def _terminal_of(rec, scorer):
    return {'status': scorer.get('status'), 'valid': scorer.get('valid'), 'terminal_reason': rec.get('terminal_reason'),
            'stop_time_s': rec.get('stop_time_s'), 'zero_time_s': rec.get('zero_time_s'),
            'steady_status': scorer.get('steady_status'), 'reasons': scorer.get('reasons')}


def compare_case(out, cid, records, ref, ref_arrays):
    src = []
    for key in REFERENCE_LEGS:
        a = ref_arrays.get((cid, 'ref:' + key))
        if a is not None:
            e = ref['legs'][cid][key]
            src.append({'name': 'ref:' + key, 'origin': 'reference', 'plant': e['plant'],
                        'prediction_step_s': e['prediction_step_s'], 't': a[0], 'q': a[1],
                         'terminal': {'status': 'reference', 'valid': e.get('declared_scorer',{}).get(key+'_status')=='complete', 'terminal_reason': e.get('terminal_reason'),
                                     'stop_time_s': e.get('stop_time_s'), 'zero_time_s': None, 'steady_status': None,
                                     'reasons': ['reference leg: scorer not recomputed (no truth staged)']}})
    summary_table = []
    for rec in sorted((r for r in records if r['case_id'] == cid), key=lambda r: r['leg']):
        p = out / cid / rec['leg'] / 'estimates.npz'
        if p.exists():
            z = np.load(p, allow_pickle=False)
            src.append({'name': rec['leg'], 'origin': 'run', 'plant': rec['plant'],
                        'prediction_step_s': rec['prediction_step_s'],
                        't': np.asarray(z['time_s'], float), 'q': np.asarray(z['q_mean_W'], float),
                        'terminal': _terminal_of(rec, (rec.get('scorers') or {}).get('3201') or {})})
        sc = rec.get('scorers') or {}
        summary_table.append({'case_id': cid, 'leg': rec['leg'], 'origin': 'run', 'plant': rec['plant'],
                              'prediction_step_s': rec['prediction_step_s'], 'status': rec['status'],
                              'terminal_reason': rec.get('terminal_reason'), 'stop_time_s': rec.get('stop_time_s'),
                              'A_3201': (sc.get('3201') or {}).get('A'), 'A_cool_3201': (sc.get('3201') or {}).get('A_cool'),
                               'A_cool_6401': (sc.get('6401') or {}).get('A_cool'),
                               'A_cool_12801': (sc.get('12801') or {}).get('A_cool'),
                               'endpoint_diagnostics_3201': (sc.get('3201') or {}).get('endpoint_diagnostics'),
                               'endpoint_diagnostics_6401': (sc.get('6401') or {}).get('endpoint_diagnostics'),
                               'endpoint_diagnostics_12801': (sc.get('12801') or {}).get('endpoint_diagnostics'),
                              'scorer_valid_3201': (sc.get('3201') or {}).get('valid'),
                              'grid_relative_change': rec.get('grid_relative_change'),
                              'grid_within_0p02': (None if rec.get('grid_relative_change') is None
                                                   else bool(rec['grid_relative_change'] <= GRID_LIMIT)),
                              'wall_s': rec.get('wall_s'), 'peak_rss_bytes': rec.get('peak_rss_bytes'),
                              'error': (rec.get('error') or '')[:400] or None})
    for key in REFERENCE_LEGS:
        e = (ref.get('legs') or {}).get(cid, {}).get(key) or {}
        dsc = e.get('declared_scorer') or {}
        summary_table.append({'case_id': cid, 'leg': 'ref:' + key, 'origin': 'reference', 'plant': e.get('plant'),
                              'prediction_step_s': e.get('prediction_step_s'), 'status': e.get('status'),
                              'terminal_reason': e.get('terminal_reason'), 'stop_time_s': e.get('stop_time_s'),
                              'declared_A_cool': dsc.get('coarse_A_cool' if key == 'coarse' else 'fine_A_cool'),
                              'declared_grid_relative_difference': dsc.get('grid_relative_difference'),
                              'reference_provenance': (e.get('files') or {}).get('estimates', {}).get('provenance')})
    pairs = [compare_pair(src[i], src[j]) for i in range(len(src)) for j in range(i + 1, len(src))]
    planned = [leg_name(p, b) for p, b in NEW_LEGS] + ['ref:' + k for k in REFERENCE_LEGS]
    doc = {'schema': 'numerics_factorial/case/1', 'case_id': cid, 'diagnostic_only': True,
           'legs_planned': planned, 'legs_compared': [s['name'] for s in src],
           'legs_without_estimates': [n for n in planned if n not in [s['name'] for s in src]],
           'leg_summary': summary_table, 'pairs': pairs,
           'limits_reported_not_applied': {'max_abs_Q_change_W': Q_LIMIT_W, 'grid_relative_change': GRID_LIMIT},
           'note': 'finite common measure window from t=0; phases start 0-60 s, transition 2 s, tail last 1200 s; '
                   'both terminals reported and a shorter valid stop is not a solver failure'}
    (out / cid / 'comparison.json').write_text(json.dumps(safe(doc), ensure_ascii=False, indent=2) + '\n')
    return doc


def main():
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser(description='Diagnostic numerics factorial: plant numerics x Bayes prediction step; no tuning.')
    ap.add_argument('--code', required=True, help='verified persistent study root (frozen thermal/bayes/evaluate/banks/prior)')
    ap.add_argument('--output', required=True, help='new result directory (must not exist)')
    ap.add_argument('--reference-dir', default=None, help='staged cycle2-numerical-refinement (4 cases x coarse/fine)')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    code, out = Path(a.code).resolve(), Path(a.output).resolve()
    if out.exists():
        raise FileExistsError(out)
    sources_before = verify_sources(code)
    cfg_path = code / 'native-best-controller.json'
    if not cfg_path.exists():
        raise FileNotFoundError('%s: expected the frozen incumbent config beside the study root' % cfg_path)
    config = json.loads(cfg_path.read_text())
    check_config(config)
    cases = json.loads((code / 'banks/dev.json').read_text())[::2]
    prior_path = code / 'prior.json'
    out.mkdir(parents=True)
    tasks = []
    for c in cases:
        for p, b in NEW_LEGS:  # most expensive leg first balances the pool
            tasks.append({'code': str(code), 'output': str(out), 'case_id': c['case_id'], 'case': c,
                          'plant': p, 'prediction_step_s': b, 'leg': leg_name(p, b), 'config': config,
                          'prior_path': str(prior_path), 'prior_sha256': sha256(prior_path)})
    tasks.sort(key=lambda t: t['prediction_step_s'])   # smallest Bayes step costs most CPU: start it first
    (out / 'legs.json').write_text(json.dumps({
        'schema': 'numerics_factorial/plan/1', 'cases': [c['case_id'] for c in cases],
        'new_legs': [leg_name(p, b) for p, b in NEW_LEGS],
        'reference_legs': {k: {'plant': v[0], 'prediction_step_s': v[1]} for k, v in REFERENCE_LEGS.items()},
        'tasks': [{k: v for k, v in t.items() if k in ('case_id', 'leg', 'plant', 'prediction_step_s')} for t in tasks],
        'plant_axis': 'frozen case[refined]: numerical_settings (max_step, rtol, atol) = %s' % (PLANT,),
        'bayes_axis': "prior['prediction_step_s'] on a deep copy of prior.json; no other prior field changes"},
        ensure_ascii=False, indent=2) + '\n')
    records = []
    try:
        pool = cf.ProcessPoolExecutor(max_workers=max(1, min(4, a.workers)), max_tasks_per_child=1)
        rss_scope = 'per leg: one process per task (max_tasks_per_child=1)'
    except TypeError:
        pool = cf.ProcessPoolExecutor(max_workers=max(1, min(4, a.workers)))
        rss_scope = 'worker processes reused: peak_rss is a high-water mark across the legs a worker ran'
    with pool as ex:
        futures = {ex.submit(_run_leg, t): t for t in tasks}
        for f in cf.as_completed(futures):
            try:
                records.append(f.result())
            except Exception:
                records.append({'case_id': futures[f]['case_id'], 'leg': futures[f]['leg'], 'status': 'failed',
                                'error': traceback.format_exc()[-4000:], 'plant': futures[f]['plant'],
                                'prediction_step_s': futures[f]['prediction_step_s']})
    ref, ref_arrays = load_reference(a.reference_dir, [c['case_id'] for c in cases])
    docs = [compare_case(out, c['case_id'], records, ref, ref_arrays) for c in cases]
    sources_after = verify_sources(code)
    done = [r for r in records if r.get('status') == 'complete']
    status = 'complete' if len(done) == len(tasks) and sources_before == sources_after else ('failed' if not done else 'partial')
    record = {'schema': 'numerics_factorial/1', 'status': status,
              'counts': {'legs_planned': len(tasks), 'legs_complete': len(done),
                         'legs_failed': len(tasks) - len(done),
                         'reference_legs_verified': ref.get('legs_verified'), 'reference_legs_expected': ref.get('legs_expected')},
              'config': config, 'config_canonical_sha256': canonical_hash(config),
              'config_file_sha256': sha256(code / 'native-best-controller.json'),
              'fixed_config_expected': FIXED_CONFIG_SHA256,
              'source': {'before': sources_before, 'after': sources_after, 'unchanged': sources_before == sources_after},
              'reference': ref, 'cases': {d['case_id']: {'comparison': str(out / d['case_id'] / 'comparison.json'),
                                                         'legs_compared': d['legs_compared']} for d in docs},
              'leg_summary': [row for d in docs for row in d['leg_summary']],
              'contrasts_single_factor': [dict(case_id=d['case_id'], a=p['a'], b=p['b'], axis=p['axis'],
                                               max_abs_W=p['q_mean'].get('max_abs_W'), rms_W=p['q_mean'].get('rms_W'),
                                               t_end_s=p['q_mean'].get('t_end_s'),
                                               band_exceeded_at_0p005W=p['q_mean'].get('band_exceeded_at_0p005W'))
                                          for d in docs for p in d['pairs'] if p['axis'] in ('plant_numerics', 'prediction_step')],
              'legs_without_estimates': {d['case_id']: d['legs_without_estimates'] for d in docs},
              'limits_reported_not_applied': {'max_abs_Q_change_W': Q_LIMIT_W, 'grid_relative_change': GRID_LIMIT,
                                              'note': 'thresholds kept as frozen; no relaxation and no new scoring'},
              'worker_processes': rss_scope,
              'scope': 'diagnostic attribution of the delivered cycle2 numerical failure: plant ODE numerics vs Bayes prediction step; '
                       'no policy, plant-kind, prior or stop-rule change; no ranking and no qualification verdict',
              'script_sha256': sha256(__file__)}
    (out / 'factorial.json').write_text(json.dumps(safe(record), ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(safe({k: record[k] for k in ('status', 'counts', 'source', 'config_canonical_sha256')}), indent=2))
    if status == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
