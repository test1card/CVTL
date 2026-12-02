"""Diagnostic: separate modeled cold background mismatch from achieved curve errors."""
from pathlib import Path
import hashlib,json
import numpy as np

HERE=Path(__file__).resolve().parent
SNAP=HERE/'snapshot/campaign'
SIGMA=5.670374419e-8
AREA_NOMINAL=.000435
LABELS={'copper':'Виртуальная медь 10 кг','fixed_shape':'Новая фиксированная C','derivative-1':'Фильтрованный производный',
        'rate-5':'Постоянный темп','adaptive-5':'Адаптивный темп'}
def main():
    manifest=json.loads((SNAP/'experiment-manifest.json').read_text());phys={r['scenario_id']:r for r in manifest['test_cases']}
    reports=[];cases=[]
    for program in LABELS:
        actual=[];floor=[];physical_rows=[]
        for name,p in phys.items():
            model=p['forced_model'];values=[]
            # Limit T2≈Tf≈4.1 K: E_f estimator central0, actual Af>0;
            # area2_nominal minus true area2 enters estimate-error with positive sign.
            rad=SIGMA*(300**4-4.1**4)
            expected=(AREA_NOMINAL*(1-float(p['A2_factor']))-float(p['Af_m2']))*rad
            for seed in [9501,9502,9503,9504]:
                f=SNAP/'confirmation/runs'/f'{program}-{name}-{seed}-base/derived/eQ-curve.npz'
                with np.load(f,allow_pickle=False) as a:
                    take=a['valid']&(a['temperature_K']>=4)&(a['temperature_K']<4.2)
                    values.append(float(np.mean(a['error_W'][take])))
            measured=float(np.mean(values));actual.append(measured);floor.append(expected)
            physical_rows.append({'program':program,'physics':name,'mean_signed_curve_error_4to4p2_W':measured,
                                  'asymptotic_background_estimation_error_W':expected,'remaining_after_background_W':measured-expected})
        measured=np.array(actual);predicted=np.array(floor);remaining=measured-predicted
        cases+=physical_rows
        reports.append({'program':program,'name':LABELS[program],
            'physical_mean_error_RMS_W':float(np.sqrt(np.mean(measured**2))),
            'background_prediction_RMS_W':float(np.sqrt(np.mean(predicted**2))),
            'remaining_RMS_W':float(np.sqrt(np.mean(remaining**2))),
            'correlation_error_with_background':float(np.corrcoef(measured,predicted)[0,1]),
            'remaining_abs_max_W':float(abs(remaining).max())})
    record={'scope':'Diagnostic using true scenario parameters after completion; these are NOT controller inputs and NOT a new fitted correction for deployment',
       'formula':'(area2_nominal*(1-A2_factor)-Af_m2)*sigma*(300^4-4.1^4)',
       'approximation':'Cold T2≈Tf≈4.1K; compares signed physical-scenario mean curve errors, not the P95 absolute metrics; hidden dynamics, calibration and coordinate error remain in residual',
       'programs':reports,'cases':cases,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'manifest_sha256':hashlib.sha256((SNAP/'experiment-manifest.json').read_bytes()).hexdigest()}
    with (HERE/'analysis/background-floor.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({'programs':reports,'largest_physics_mismatches':sorted([r for r in cases if r['program']=='adaptive-5'],key=lambda r:abs(r['asymptotic_background_estimation_error_W']),reverse=True)[:3]},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
