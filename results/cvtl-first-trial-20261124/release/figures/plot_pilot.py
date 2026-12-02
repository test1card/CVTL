"""Observed trajectories and strict common-support errors; no smoothing/bridging."""
from pathlib import Path
import argparse,csv,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from figstyle import PALETTE,BASELINE,use_style,save
NAMES={'F':'Свободное охлаждение','U1-base':'Медная виртуальная\nтепловая нагрузка'}
def vector(rows,key):return np.array([float(r[key]) if r.get(key) not in ['',None] else np.nan for r in rows])
def decorate(ax):
    ax.set_xscale('log');ax.set_xticks([4,10,30,100,300]);ax.set_xticklabels(['4','10','30','100','300']);ax.grid(alpha=.15)
def main():
    p=argparse.ArgumentParser();p.add_argument('comparison');p.add_argument('--output',required=True);a=p.parse_args();root=Path(a.comparison);out=Path(a.output);out.mkdir(exist_ok=True)
    rows=[r for r in csv.DictReader((root/'windows-with-reference.csv').open()) if float(r['L_s'])==12]
    use_style();fig,axes=plt.subplots(4,2,figsize=(6.75,8.6),layout='constrained',sharex=True,sharey='row')
    for col,law in enumerate(['F','U1-base']):
        axes[0,col].text(.5,1.02,NAMES[law],transform=axes[0,col].transAxes,ha='center',va='bottom',fontsize=8)
        for seed,color in [(202611241,PALETTE['blue']),(202611242,PALETTE['orange'])]:
            rs=sorted([r for r in rows if r['law_id']==law and int(r['seed'])==seed],key=lambda r:float(r['b_s']))
            T=vector(rs,'T2_mean_K');q=vector(rs,'qc_W');ref=vector(rs,'qc_true_W');width=vector(rs,'temperature_width_K')
            axes[0,col].plot(T,ref,color=BASELINE,ls=':',lw=.7)
            axes[0,col].plot(T,q,color=color,lw=.8,label='Приборная запись '+str(seed%10))
            axes[0,col].fill_between(T,vector(rs,'lower_W'),vector(rs,'upper_W'),color=color,alpha=.1)
            axes[1,col].plot(T,1000*(q-ref),color=color,lw=.8)
            axes[2,col].plot(T,width,color=color,lw=.8)
            axes[3,col].plot(T,vector(rs,'T1_mean_K'),color=color,lw=.8)
            saturated=np.array([r.get('saturation') in ['True','true','1'] for r in rs]);valid=np.isfinite(T)
            if saturated.any():axes[0,col].plot(T[saturated],np.full(saturated.sum(),.02),'|',ms=3,color=color,transform=axes[0,col].get_xaxis_transform())
            if seed==202611241:
                twin=axes[3,col].twinx();twin.plot(T,(vector(rs,'a_s')+vector(rs,'b_s'))/7200,color=BASELINE,ls='--',lw=.7)
                twin.set_ylabel('Время, ч');twin.set_ylim(0,6.5)
        axes[0,col].legend(fontsize=6,loc='upper left');axes[1,col].axhline(0,color=BASELINE,lw=.5)
        axes[3,col].set_xlabel('Средняя $T_2$ окна, К')
    for i,label in enumerate(['Поток, Вт','Ошибка, мВт','Ширина $T_2$, К','$T_1$, К']):axes[i,0].set_ylabel(label)
    for i,axis in enumerate(axes.ravel()):
        decorate(axis);axis.text(.97,.93,'('+chr(97+i)+')',transform=axis.transAxes,ha='right',va='top',fontweight='bold')
    save(fig,str(out/'pilot-trajectories'));fig.savefig(out/'pilot-trajectories-preview.png',dpi=72);plt.close(fig)
    common=list(csv.DictReader((root/'common-grid-comparison.csv').open()));grid=np.geomspace(4,300,401)
    fig,axes=plt.subplots(2,1,figsize=(6.75,4.7),layout='constrained',sharex=True)
    for law,color in [('F',PALETTE['blue']),('U1-base',PALETTE['orange'])]:
        for seed,style in [(202611241,'-'),(202611242,'--')]:
            selected={round(float(r['T2_grid_K']),10):r for r in common if r['law_id']==law and int(r['seed'])==seed}
            error=np.array([float(selected[round(T,10)]['error_W'])*1000 if round(T,10) in selected else np.nan for T in grid])
            span=np.array([float(selected[round(T,10)]['temperature_width_K']) if round(T,10) in selected else np.nan for T in grid])
            axes[0].plot(grid,error,style,color=color,lw=.8,label=NAMES[law].replace('\n',' ')+', запись '+str(seed%10))
            axes[1].plot(grid,span,style,color=color,lw=.8)
    axes[0].set_ylabel('Ошибка окна, мВт');axes[0].axhline(0,color=BASELINE,lw=.5);axes[0].legend(fontsize=7,loc='lower left')
    axes[1].set_ylabel('Ширина $T_2$, К');axes[1].set_xlabel('Узел общей поддержки $T_2^*$, К')
    for i,ax in enumerate(axes):decorate(ax);ax.text(.97,.92,'('+chr(97+i)+')',transform=ax.transAxes,ha='right',va='top',fontweight='bold')
    save(fig,str(out/'pilot-common-support'));fig.savefig(out/'pilot-common-support-preview.png',dpi=90);plt.close(fig)
    (out/'pilot-figure-provenance.json').write_text(json.dumps({'input_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['windows-with-reference.csv','common-grid-comparison.csv']},
       'smoothing':'none','gap_policy':'NaN at missing common grid nodes; no interpolation','physical_assemblies':1,'error_tapes':2,
       'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
