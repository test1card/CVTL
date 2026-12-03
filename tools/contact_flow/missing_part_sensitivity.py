"""Scenario-only effect of omitting one gram of an isothermal metal part.

No unknown actual mass or material is filled in. This is a per-gram coefficient
for the owner's inventory, not a bound on the real assembly.
"""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('--catalog',required=True);p.add_argument('--output',required=True);a=p.parse_args();source=Path(a.catalog);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    curves={}
    with source.open() as f:
        for row in csv.reader(line for line in f if not line.startswith('#')):
            if row[1]=='cp' and row[0] in ['ofhc_rrr100','al6061_t6','ss304']:curves[row[0]]=row
    nodes,weights=np.polynomial.legendre.leggauss(32);rows=[]
    for material,row in curves.items():
        co=np.array(row[5:],float)
        for upper in [5.,10.,30.,100.,300.]:
            lower=upper-1.
            if lower<float(row[2]) or upper>float(row[3]):continue
            T=(lower+upper)/2+(upper-lower)*nodes/2
            cp=10**np.polynomial.polynomial.polyval(np.log10(T),co)
            deltaH=-.001*(upper-lower)*(weights@cp)/2
            rows.append({'material_scenario':material,'Tf_start_K':upper,'Tf_end_K':lower,'mass_normalization_g':1.,'window_s':12.,
              'delta_H_part_J':float(deltaH),'qc_est_minus_true_if_part_omitted_mW':float(1000*deltaH/12),
              'scale_rule':'multiply by actual omitted mass in grams; sign is low bias during cooling',
              'status':'test_only_material_scenario_not_a_real_assembly_bound','catalog_fit_error_note':row[4]})
    with (out/'per-gram-budget.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'receipt.json').write_text(json.dumps({'rows':len(rows),'catalog_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
       'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'conditional per-gram material sensitivity; no actual omitted mass assumed'},indent=2)+'\n')
    print(json.dumps({'rows':len(rows),'output':str(out)}))
if __name__=='__main__':main()
