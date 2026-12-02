"""Relay a finished, on-disk evaluation through the public tracking SDK.

No calculation or adjustment of the scientific metric. This extra final emission
is explicit because some nested-scope executions lost the train process's final
tracking message although their immutable results were delivered successfully.
"""
from pathlib import Path
import argparse,hashlib,json,math

def main():
    p=argparse.ArgumentParser();p.add_argument('metrics');p.add_argument('--receipt',required=True);args=p.parse_args()
    path=Path(args.metrics);raw=path.read_bytes();m=json.loads(raw)
    if m['bank']!='dev' or m['n_cases']!=8:raise ValueError('Only completed development evaluation')
    value=m['joint_time_accuracy_ratio']
    if not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('No finished scientific/feasibility metric')
    import openscience_track as track
    track.init(config=m['config'])
    payload={'joint_time_accuracy_ratio':value,'cases_done':m['n_cases'],'case_failures':m['n_failed']}
    for key in ['A','A_cool','A_start','A_tail','t_median_s']:
        if isinstance(m.get(key),(int,float)) and math.isfinite(m[key]):payload[key]=m[key]
    track.log(payload,step=10)
    for key,v in payload.items():track.summary[key]=v
    track.summary['metric_source']='completed immutable metrics.json final relay'
    track.finish()
    receipt={'source_sha256':hashlib.sha256(raw).hexdigest(),'value':value,'status':m['status'],
             'metric_modified':False,'purpose':'explicit final tracking delivery, not rerun or synthetic metric'}
    Path(args.receipt).write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))
if __name__=='__main__':main()
