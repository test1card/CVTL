"""Plot recorded 12s window estimates and independent checker truth, no smoothing."""
from pathlib import Path
import argparse,csv,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from figstyle import PALETTE,BASELINE,use_style,save
def main():
    p=argparse.ArgumentParser();p.add_argument('windows');p.add_argument('--truth',help='checker-only window CSV with window_id,qc_true_W');p.add_argument('--output',required=True);a=p.parse_args()
    rows=[r for r in csv.DictReader(Path(a.windows).open()) if float(r['L_s'])==12]
    truth={r['window_id']:float(r['qc_true_W']) for r in csv.DictReader(Path(a.truth).open())} if a.truth else {}
    if not rows:raise ValueError('No12-second windows')
    def vector(key):return np.array([float(r[key]) if r.get(key) not in ['',None] else np.nan for r in rows])
    temp=vector('T2_mean_K');q=vector('qc_W');lower=vector('lower_W');upper=vector('upper_W');known=np.array([truth.get(r['window_id'],np.nan) for r in rows]);time=(vector('a_s')+vector('b_s'))/2
    use_style();fig,axes=plt.subplots(4,1,figsize=(6.75,8.1),layout='constrained',sharex=True)
    axes[0].plot(temp,q,color=PALETTE['blue'],label='Восстановленный поток')
    if np.isfinite(known).any():axes[0].plot(temp,known,color=BASELINE,ls='--',label='Интеграл истины, то же окно')
    axes[0].fill_between(temp,lower,upper,color=PALETTE['blue'],alpha=.18,label='Условный интервал / сценарный диапазон')
    axes[0].set_ylabel('Поток, Вт');axes[0].legend(fontsize=7,loc='best')
    axes[1].plot(temp,1000*(q-known),color=PALETTE['red']);axes[1].axhline(0,color=BASELINE,lw=.6);axes[1].set_ylabel('Ошибка, мВт')
    axes[2].plot(temp,vector('T2_max_K')-vector('T2_min_K'),color=PALETTE['orange']);axes[2].set_ylabel('Ширина $T_2$, К')
    axes[3].plot(temp,vector('T1_mean_K'),color=PALETTE['purple'],label='$T_1$')
    axes[3].set_ylabel('$T_1$, К');axes[3].set_xlabel('Средняя температура второй ступени $T_2$, К')
    t_axis=axes[3].twinx();t_axis.plot(temp,time,color=BASELINE,ls=':',label='Время');t_axis.set_ylabel('Время, с')
    bad=~np.isfinite(q);sat=np.array([r.get('saturation') in ['True','true','1'] for r in rows]);
    for axis,letter in zip(axes,'abcd'):
        axis.text(.01,.94,'('+letter+')',transform=axis.transAxes,ha='left',va='top',fontweight='bold')
        if bad.any():axis.plot(temp[bad],np.zeros(bad.sum()),'x',color=PALETTE['red'],ms=3,transform=axis.get_xaxis_transform())
        if sat.any():axis.plot(temp[sat],np.full(sat.sum(),.02),'|',color=PALETTE['orange'],ms=4,transform=axis.get_xaxis_transform())
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True);save(fig,str(output));fig.savefig(str(output)+'-preview.png',dpi=75);plt.close(fig)
    info={'windows_input_sha256':hashlib.sha256(Path(a.windows).read_bytes()).hexdigest(),'truth_input_sha256':hashlib.sha256(Path(a.truth).read_bytes()).hexdigest() if a.truth else None,
       'window_count':len(rows),'not_determined':int(bad.sum()),'saturated':int(sat.sum()),'smoothing':'none','seeds':'one recorded run; no independent-build population claim',
       'preview_width_px':506,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    Path(str(output)+'-provenance.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n');print(json.dumps(info,ensure_ascii=False))
if __name__=='__main__':main()
