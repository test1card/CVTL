"""Freeze public prior, independent banks and diagnostic study contract before baseline."""
from pathlib import Path
import json,hashlib
import thermal
HERE=Path(__file__).resolve().parent
def write(path,obj):
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def main():
    write(HERE/'prior.json',thermal.nominal_prior())
    for bank,rows in thermal.build_banks().items():write(HERE/'banks'/f'{bank}.json',rows)
    protocol={'status':'diagnostic','hardware_enabled':False,'metric':'joint_time_accuracy_ratio',
      'definition':'max(median_time_to_observed_steady/baseline, max(Acool,Astart,Atail)/baseline_A)',
      'error_scale':'max(abs(Q_true),0.1 W), mixed absolute-relative, not pure percentage',
      'grid_points':3201,'refinement_grid_points':6401,'startup_s':60,'tail_s':1200,
      'power_limit_W':25.92,'slew_W_s':2.,'resistance_ohm':200.,'tick_s':2.,'observation_step_s':.4,
      'model_horizon_s':48*3600,'terminal_load_W':0.,'terminal_trigger_K':4.2,
      'terminal_trigger_hold_s':30.,'terminal_block_s':600.,'terminal_blocks':2,
      'terminal_slope_K_min':.001,'terminal_span_K':.01,'terminal_storage_W':.005,
      'truth_access':'external evaluation only; controller never receives physical scenario',
      'bayes':'augmented unscented Gaussian approximation, fixed common model',
      'gauge':'independent A2 prior analytically marginalized, never updated by temperatures',
      'prior_approximation':'coefficient priors converted to Gaussian moments, stated limits tested separately',
      'max_hours':12,'max_candidates':80,'candidate_timeout_min':90,'reserve_fraction_min':.2,
      'baseline_family':'virtual copper 10kg with original contact bridge and new common terminal protocol'}
    write(HERE/'protocol.json',protocol)
    configs={'baseline':{'controller':'copper','role':'baseline','probe':False},
      'rate':{'controller':'smooth_rate_profile','probe':False},
      'posterior':{'controller':'posterior_rate','probe':False},
      'probe':{'controller':'posterior_rate','probe':True}}
    for name,cfg in configs.items():write(HERE/'configs'/f'{name}.json',cfg)
    print(json.dumps({'prior':'frozen','bank_cases':{k:len(v) for k,v in thermal.build_banks().items()},'protocol':protocol},indent=2))
if __name__=='__main__':main()
