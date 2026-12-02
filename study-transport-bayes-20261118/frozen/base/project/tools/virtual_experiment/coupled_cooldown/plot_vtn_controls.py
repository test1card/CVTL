"""Render the reviewed VTN control-setting and paired-effect figures.

Outputs:
  vtn-controls-main.{pdf,svg,png}: 35 settings, four aligned metric columns.
  vtn-controls-paired.{pdf,svg,png}: paired changes and temperature-zone audit.
  vtn-visual-settings.csv, vtn-visual-pairs.csv, vtn-visual-pair-zones.csv,
  vtn-visual-runs.csv and vtn-visual-summary.json: values and denominators.

MAE weights cells equally within each run, then runs equally. Paired error
contrasts use intersections within each paired case, then equal pair weights.
Intervals are empirical linear P10/P50/P90, never confidence intervals.
The script reads local snapshots and writes figures and tables to the chosen output.
"""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

WIDE = 6.75
PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "purple": "#CC79A7"}
MASS=[1,2,10,30,100]
BRIDGE=[1,5,20,50,100]
PROTOCOLS=['F','T06','T24','R06','R24','V1G1','V1G80','V5G40','V10G1','V10G80']
ZONES=[('30–20',20,30,5),('20–10',10,20,10),('10–6',6,10,8),
       ('6–4.2',4.2,6,9),('4.2–4',4,4.2,2)]
CONTRASTS=[
    ('Свободное → T06','F','T06','CORNER'),
    ('T06 → T24','T06','T24','CORNER'),
    ('R06 → R24','R06','R24','CORNER'),
    ('2 → 10 кг; G=1','V2G1','V10G1','WIDE_CORNER'),
    ('10 → 30 кг; G=5','V10G5','V30G5','WIDE_CORNER'),
    ('G: 1 → 5; 10 кг','V10G1','V10G5','WIDE_CORNER'),
    ('G: 1 → 20; 10 кг','V10G1','V10G20','WIDE_CORNER'),
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    def reject(x): raise ValueError(f'Non-standard JSON: {x}')
    return json.loads(p.read_text(),parse_constant=reject)


def quantile(x):
    return np.quantile(x,[.1,.5,.9],method='linear').tolist() if len(x) else [None]*3


def finite_mean(x):
    return float(np.mean(x)) if len(x) else None


def case(r):
    f=r['factors']
    return (int(f['seed']),float(f['Gc_factor']),float(f['A1_factor']),float(f['A2_factor']),
            f.get('generator','nominal'),f.get('observations','O0'))


def corner(r):
    f=r['factors']
    return tuple(float(f[k]) for k in ('Gc_factor','A1_factor','A2_factor'))


def error_mean(r,key='error_w',absolute=True):
    values=[p[key] for p in r['points']]
    return 1000*finite_mean([abs(v) if absolute else v for v in values]) if values else None


def csv_write(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(inputs, output):
    data = {key: load(path) for key, path in inputs.items()}
    manifests={}; records={}; counts=defaultdict(Counter)
    for job_id,job in data['index']['jobs'].items():
        for r in job['manifest']['runs']:
            key=(r['stage'],r['run_id'])
            assert key not in manifests
            manifests[key]=(job_id,r)
        for r in job['rows']:
            key=(r['stage'],r['run_id'])
            assert key in manifests and key not in records
            records[key]=r
            counts[r['stage']][r['status']]+=1
    raw=[*data['wide']['rows'],*[r for r in data['error']['rows'] if r['stage']=='CORNER']]
    if len(raw) != 1240:
        raise ValueError('Нужны полные блоки WIDE_CORNER (600) и CORNER (640)')
    grouped=defaultdict(list)
    runs=[]
    for r in raw:
        key=(r['stage'],r['factors']['run_id'])
        rec = records[key]
        source = manifests[key][1]
        for field in ("seed", "Gc_factor", "A1_factor", "A2_factor"):
            if float(r["factors"][field]) != float(source[field]):
                raise ValueError(f"Расхождение параметра {field} для {key}")
        if r["factors"]["protocol_id"] != source["protocol_id"]:
            raise ValueError(f"Расхождение протокола для {key}")
        if r["status"] != rec["status"] or abs(r["stop_s"] - rec["stop_time_s"]) >= 1e-6:
            raise ValueError(f"Расхождение исхода для {key}")
        assert r['stop_s']<=43200+1e-6
        assert len({p['cell'] for p in r['points']})==len(r['points'])
        for p in r['points']:
            assert abs(p['end_s']-p['begin_s']-24)<1e-6
            assert 4<=p['lower_k']<30
            assert p['end_s']<=r['stop_s']+1e-6
            assert math.isclose(p['q_est_w']-p['q_true_w'],p['error_w'],abs_tol=1e-10)
            assert all(math.isfinite(p[k]) for k in ('error_w','error_with_known_A2_w'))
        if 'coverage' in r: assert r['coverage']==rec['cold_confirmed']
        r['index']=rec
        grouped[(r['stage'],r['factors']['protocol_id'])].append(r)
        runs.append(dict(stage=r['stage'],run_id=key[1],protocol_id=r['factors']['protocol_id'],
                         seed=case(r)[0],Gc_factor=case(r)[1],A1_factor=case(r)[2],A2_factor=case(r)[3],
                         status=r['status'],stop_h=r['stop_s']/3600,n_cells_diagnostic=len(r['points']),
                         mae_mw=error_mean(r),bias_mw=error_mean(r,absolute=False),
                         known_A2_mae_mw=error_mean(r,'error_with_known_A2_w'),
                         confirmed_end=rec['cold_confirmed'],confirmed_150min=rec['cold_confirmed_cut']))
    setting_order=[('WIDE_CORNER',f'V{m}G{g}') for g in BRIDGE for m in MASS]
    setting_order += [('CORNER',p) for p in PROTOCOLS]
    summaries=[]; settings_csv=[]
    for key in setting_order:
        rows=grouped[key]
        n=24 if key[0]=='WIDE_CORNER' else 64
        assert len(rows)==n and len({case(r) for r in rows})==n
        corners=Counter(corner(r) for r in rows)
        assert len(corners)==8 and set(corners.values())=={n//8}
        steady=[r for r in rows if r['status']=='steady']
        windows=[r for r in rows if r['points']]
        sr=[r for r in steady if r['points']]
        s=dict(stage=key[0],protocol=key[1],N=n,n_windows=len(windows),n_steady=len(steady),
               n_steady_windows=len(sr),states=dict(Counter(r['status'] for r in rows)),
               mae_all_mw=quantile([error_mean(r) for r in windows]),
               bias_all_mw=quantile([error_mean(r,absolute=False) for r in windows]),
               known_A2_all_mw=quantile([error_mean(r,'error_with_known_A2_w') for r in windows]),
               mae_steady_mw=quantile([error_mean(r) for r in sr]),
               cells_all=quantile([r['index']['cold_confirmed'] for r in rows]),
               cells_150min_all=quantile([r['index']['cold_confirmed_cut'] for r in rows]),
               cells_steady=quantile([r['index']['cold_confirmed'] for r in steady]),
               time_steady_h=quantile([r['stop_s']/3600 for r in steady]),
               diagnostic_cells=quantile([len(r['points']) for r in windows]),
               steady_corner_counts={str(c):v for c,v in sorted(Counter(corner(r) for r in steady).items())})
        if key[0]=='WIDE_CORNER':
            f=rows[0]['factors'];s['mass']=int(f['m_virtual_kg']);s['bridge']=int(f['G293_w_k'])
        s['zone_coverage']={}
        for name,lo,hi,total in ZONES:
            vs=[next(z['confirmed'] for z in r['index']['cold_zones'] if z['zone']==name) for r in rows]
            s['zone_coverage'][name]=dict(total=total,counts=quantile(vs))
        summaries.append(s)
        flat={k:s[k] for k in ['stage','protocol','N','n_windows','n_steady','n_steady_windows']}
        flat.update({f'status_{k}':s['states'].get(k,0) for k in ['steady','horizon','map_boundary']})
        for field in ['mae_all_mw','bias_all_mw','known_A2_all_mw','mae_steady_mw','cells_all',
                      'cells_150min_all','cells_steady','time_steady_h','diagnostic_cells']:
            flat.update({f'{field}_{q}':v for q,v in zip(['p10','p50','p90'],s[field])})
        settings_csv.append(flat)

    pair_summaries=[];pair_rows=[];zone_rows=[]
    for label,low,high,stage in CONTRASTS:
        aa={case(r):r for r in grouped[(stage,low)]}
        bb={case(r):r for r in grouped[(stage,high)]}
        assert aa.keys()==bb.keys()
        records_pair=[];zone_pairs=defaultdict(list);n_both=0
        all_case_cells=[]
        for cid in sorted(aa):
            a,b=aa[cid],bb[cid]
            all_case_cells.append(b['index']['cold_confirmed']-a['index']['cold_confirmed'])
            if not(a['status']=='steady' and b['status']=='steady'):continue
            n_both+=1
            ap={p['cell']:p for p in a['points']};bp={p['cell']:p for p in b['points']}
            common=sorted(ap.keys()&bp.keys())
            if not common:continue
            row=dict(contrast=label,stage=stage,low=low,high=high,seed=cid[0],
                     Gc_factor=cid[1],A1_factor=cid[2],A2_factor=cid[3],n_common_cells=len(common),
                     delta_mae_mw=1000*float(np.mean([abs(bp[c]['error_w'])-abs(ap[c]['error_w']) for c in common])),
                     delta_bias_mw=1000*float(np.mean([bp[c]['error_w']-ap[c]['error_w'] for c in common])),
                     delta_cells=b['index']['cold_confirmed']-a['index']['cold_confirmed'],
                     delta_time_h=(b['stop_s']-a['stop_s'])/3600)
            records_pair.append(row);pair_rows.append(row)
            for name,lo,hi,total in ZONES:
                cc=[c for c in common if lo<=ap[c]['lower_k']<hi]
                if cc:
                    zone_pairs[name].append(dict(n_cells=len(cc),
                        delta_mae_mw=1000*float(np.mean([abs(bp[c]['error_w'])-abs(ap[c]['error_w']) for c in cc])),
                        delta_bias_mw=1000*float(np.mean([bp[c]['error_w']-ap[c]['error_w'] for c in cc]))))
        s=dict(label=label,stage=stage,low=low,high=high,N=len(aa),n_both_steady=n_both,
               n_common=len(records_pair),pairs=records_pair,
               all_case_delta_cells=quantile(all_case_cells))
        for metric in ('delta_mae_mw','delta_bias_mw','delta_cells','delta_time_h','n_common_cells'):
            s[metric]=quantile([r[metric] for r in records_pair])
        s['zones']={}
        for name,lo,hi,total in ZONES:
            zs=zone_pairs[name]
            z=dict(zone=name,n_pairs=len(zs),total_pairs=len(aa),zone_cells=total,
                   common_cells_per_pair=quantile([x['n_cells'] for x in zs]),
                   delta_mae_mw=quantile([x['delta_mae_mw'] for x in zs]),
                   delta_bias_mw=quantile([x['delta_bias_mw'] for x in zs]))
            s['zones'][name]=z
            zr=dict(contrast=label,zone=name,n_pairs=len(zs),total_pairs=len(aa),zone_cells=total)
            for metric in ('delta_mae_mw','delta_bias_mw','common_cells_per_pair'):
                zr.update({f'{metric}_{q}':v for q,v in zip(('p10','p50','p90'),z[metric])})
            zone_rows.append(zr)
        pair_summaries.append(s)
    report=dict(captured=data['index']['captured'],source_capture={k:data[k]['captured'] for k in ['wide','error']},
                planned=len(manifests),finished=len(records),states_by_stage={k:dict(v) for k,v in counts.items()},
                estimands={'main_error':'all available 24s diagnostic windows before original stop<=12h; run-equal MAE; not conditioned on steady',
                           'main_coverage':'colored interval: confirmed count at original stop, including horizon and model exits; gray diamond: median at150min or earlier stop. Both use allN, lower achieved result for early model exits',
                           'main_time':'steady-only P10/P50/P90; horizon markers are lower bounds, never events',
                           'paired':'both steady, common diagnostic cells per pair; delta coverage and time use same eligible pairs',
                           'quantiles':'NumPy method=linear, empirical P10/P50/P90, no probability calibration',
                           'missing':'null/empty CSV numeric values are unavailable statistics, not zero'},
                settings=summaries,contrasts=pair_summaries,
                provenance={key: {"path": str(path), "sha256": sha(path)}
                            for key, path in inputs.items()})
    report["script_sha256"] = sha(Path(__file__))
    csv_write(output / "vtn-visual-settings.csv", settings_csv)
    csv_write(output / "vtn-visual-pairs.csv", pair_rows,
              fields=("contrast", "stage", "low", "high", "seed", "Gc_factor", "A1_factor",
                      "A2_factor", "n_common_cells", "delta_mae_mw", "delta_bias_mw",
                      "delta_cells", "delta_time_h"))
    csv_write(output / "vtn-visual-pair-zones.csv", zone_rows)
    csv_write(output / "vtn-visual-runs.csv", runs)
    return report


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 7, "savefig.dpi": 200,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.linewidth": .6, "axes.grid": True, "axes.grid.axis": "x",
        "axes.axisbelow": True, "grid.color": "#D9D9D9", "grid.linewidth": .4,
        "legend.frameon": False, "legend.handlelength": 1.4,
    })


def color(protocol):
    if protocol=='F':return '#777777'
    if protocol.startswith('T'):return PALETTE['orange']
    if protocol.startswith('R'):return PALETTE['purple']
    return PALETTE['blue']


def interval(ax,y,q,c,marker='o',size=3.4):
    lo,med,hi=q
    if med is None:return
    if hi!=lo:
        ax.plot([lo,hi],[y,y],color=c,lw=1.15,zorder=2)
        ax.plot([lo,hi],[y,y],linestyle='none',marker='|',color=c,ms=3,zorder=2)
    ax.plot(med,y,marker=marker,color=c,ms=size,linestyle='none',zorder=3)


def save_figure(fig, output, name):
    paths = []
    for ext in ("pdf", "svg", "png"):
        path = output / f"{name}.{ext}"
        fig.savefig(path)
        paths.append(str(path))
    plt.close(fig)
    return paths


def main_figure(report, output):
    ss=report['settings']
    ys=[];cursor=0
    for i,s in enumerate(ss):
        if i in (5,10,15,20):cursor+=.55
        if i==25:cursor+=1.2
        ys.append(cursor);cursor+=1
    y=np.array(ys)
    fig,axs=plt.subplots(1,4,figsize=(WIDE,10.2),sharey=True,
                          gridspec_kw={'width_ratios':[1.45,1.05,1.05,1.35]})
    fig.subplots_adjust(left=.195,right=.995,bottom=.13,top=.875,wspace=.14)
    for ax in axs:
        ax.set_ylim(y[-1]+.8,-1.5)
        ax.set_yticks(y)
        ax.grid(axis='y',visible=False);ax.grid(axis='x',alpha=.65)
        ax.tick_params(axis='y',length=0)
        ax.spines[['left','top','right']].set_visible(False)
        for i in (5,10,15,20,25):ax.axhline((y[i-1]+y[i])/2,color='#dddddd',lw=.5)
    labels=[]
    for s in ss:
        labels.append(f"{s['mass']} кг · G={s['bridge']}" if s['stage']=='WIDE_CORNER' else s['protocol'])
    axs[0].set_yticklabels(labels)
    axs[0].set_ylabel('Настройка управления',labelpad=6)
    error_intervals = [v for row in ss for v in row["mae_all_mw"] if v is not None]
    error_lo = min(error_intervals, default=0.)
    error_hi = max(error_intervals, default=200.)
    error_span = max(20., error_hi - error_lo)
    error_right = error_hi + .45 * error_span
    axs[0].set_xlim(max(0., error_lo - .14 * error_span), error_right)
    axs[0].locator_params(axis="x", nbins=4)
    axs[0].set_xlabel('Диагностическая MAE, мВт')
    axs[1].set_xlim(-1,35);axs[1].set_xticks([0,17,34]);axs[1].set_xlabel('Ячейки, из 34')
    axs[2].set_xlim(0,12.8);axs[2].set_xticks([0,4,8,12]);axs[2].set_xlabel('Время стационара, ч')
    axs[2].axvline(12,color='#777777',ls=':',lw=.7)
    axs[3].set_xlim(0,1.48);axs[3].set_xticks([0,.5,1],['0','50','100']);axs[3].set_xlabel('Исходы, % всех N')
    headings=['(a) Ошибка до\nостановки','(b) Покрытие: срез\nи остановка','(c) Время\nстационаров','(d) Исходы всех\nназначенных прогонов']
    for ax,label in zip(axs,headings):
        ax.text(0,1.018,label,transform=ax.transAxes,fontsize=7,fontweight='bold',ha='left')
    for yy,s in zip(y,ss):
        c=color(s['protocol'])
        if s['n_windows']:
            interval(axs[0],yy,s['mae_all_mw'],c)
        else:
            axs[0].text((error_lo+error_hi)/2,yy,'нет окон',ha='center',va='center',fontsize=6.5,color='#777777')
        axs[0].text(error_right-.04*error_span,yy,f"{s['n_windows']}/{s['N']}",ha='right',va='center',fontsize=5.8,color='#555555')
        interval(axs[1],yy-.08,s['cells_all'],c)
        axs[1].plot(s['cells_150min_all'][1],yy+.18,marker='D',mfc='white',mec='#777777',
                    ms=2.5,linestyle='none',zorder=4)
        if s['n_steady']:
            interval(axs[2],yy,s['time_steady_h'],c)
        else:
            axs[2].text(5.7,yy,'—',ha='center',va='center',fontsize=8,color='#777777')
        if s['states'].get('horizon',0):
            axs[2].plot(12,yy,marker='>',mfc='white',mec=PALETTE['orange'],ms=3.7,linestyle='none')
        left=0
        for status,cc,hatch in [('steady',PALETTE['green'],None),('horizon',PALETTE['orange'],'///'),
                                ('map_boundary','#909090','xx')]:
            frac=s['states'].get(status,0)/s['N']
            if frac:axs[3].barh(yy,frac,left=left,height=.56,color=cc,edgecolor='white',linewidth=.35,hatch=hatch)
            left+=frac
        assert abs(left-1)<1e-12
        axs[3].text(1.47,yy,f"{s['n_steady']}/{s['N']}",ha='right',va='center',fontsize=5.8)
    fig.text(.195,.968,'Настройка должна давать и данные, и завершённый опыт',fontweight='bold',fontsize=10)
    fig.text(.195,.944,'30–4 К · исходная опора карты · исходные остановки не позже 12 ч',fontsize=7.5)
    fig.text(.195,.925,"25 настроек × 24 прогона и 10 протоколов × 64. Срез " +
             report["captured"][:16].replace("T", " ") + " МСК", fontsize=7)
    fig.text(.011,.903,'m, кг · G293, Вт/К',fontsize=7,fontweight='bold')
    handles=[Patch(facecolor=PALETTE['green'],label='стационар ≤12 ч'),
             Patch(facecolor=PALETTE['orange'],hatch='///',label='предел 12 ч'),
             Patch(facecolor='#909090',hatch='xx',label='граница карты'),
             Line2D([],[],marker='D',mfc='white',mec='#777777',ls='none',ms=3,label='срез 150 мин')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.57,.078),ncol=4,fontsize=6)
    fig.text(.195,.062,'Точка — медиана. Отрезок — эмпирический разброс P10–P90 по сценариям.',fontsize=6.5)
    fig.text(.195,.047,'В (a) прогоны с окнами / N. В (d) стационары / N. Треугольник — предел 12 ч.',fontsize=6.5)
    fig.text(.195,.032,'Ромб — медиана к 150 мин. F — свободно, T — профиль, R — регулятор темпа.',fontsize=6.5)
    fig.text(.195,.017,'V — ВТН. В коде V10G1: 10 кг, виртуальный мост 1 Вт/К при 293 К.',fontsize=6.5)
    return save_figure(fig, output, 'vtn-controls-main')


def paired_figure(report, output):
    comparisons=report['contrasts']
    fig=plt.figure(figsize=(WIDE,8.05))
    gs=fig.add_gridspec(2,4,left=.285,right=.99,bottom=.15,top=.87,
                        height_ratios=[3.2,1.8],hspace=.68,wspace=.23)
    axes=[fig.add_subplot(gs[0,0])]
    axes.extend(fig.add_subplot(gs[0,i],sharey=axes[0]) for i in range(1,4))
    metrics=['delta_mae_mw','delta_bias_mw','delta_cells','delta_time_h']
    names=['ΔMAE, мВт','Δсмещение, мВт','Δячейки','Δвремя, ч']
    rng=np.random.default_rng(613)
    for j,(ax,metric,name) in enumerate(zip(axes,metrics,names)):
        ax.axvline(0,color='#777777',lw=.8)
        ax.grid(axis='y',visible=False);ax.grid(axis='x',alpha=.5)
        ax.set_ylim(len(comparisons)-.3,-.7);ax.set_yticks(range(len(comparisons)))
        ax.tick_params(axis='y',length=0)
        if j==0:
            ax.set_yticklabels([f"{s['label']}\n{s['n_common']}/{s['N']} пар" for s in comparisons],fontsize=6.5)
            ax.set_ylabel('Изменение настройки',labelpad=8)
        else:
            ax.tick_params(labelleft=False)
        ax.spines[['left','top','right']].set_visible(False)
        ax.set_xlabel(name,fontsize=7)
        vals=[r[metric] for s in comparisons for r in s['pairs']]
        bound=max(abs(min(vals,default=-1)),abs(max(vals,default=1)))
        if metric.endswith('mw'):
            lim=math.ceil(bound/10)*10; ticks=[-lim,0,lim]
        elif metric=='delta_cells':
            lim=max(2,math.ceil(bound/5)*5);ticks=[-lim,0,lim]
        else:
            lim=max(1,math.ceil(bound));ticks=[-lim,0,lim]
        ax.set_xlim(-lim*1.12,lim*1.12);ax.set_xticks(ticks)
        for yy,s in enumerate(comparisons):
            if not s['pairs']:
                ax.text(0,yy,'—',ha='center',va='center',color='#777777');continue
            v=[r[metric] for r in s['pairs']]
            jitter=rng.uniform(-.12,.12,len(v))
            ax.scatter(v,yy+jitter,s=7,color='#888888',alpha=.28,linewidths=0,zorder=1)
            interval(ax,yy,s[metric],PALETTE['blue'] if s['stage']=='WIDE_CORNER' else PALETTE['orange'],size=4)
        ax.text(0,1.04,f"({chr(97+j)})",transform=ax.transAxes,fontweight='bold',fontsize=8)
    hm=fig.add_subplot(gs[1,:])
    selected=[comparisons[i] for i in (1,3,6)]
    val=np.array([[s['zones'][z[0]]['delta_mae_mw'][1]
                   if s['zones'][z[0]]['n_pairs'] else np.nan for z in ZONES] for s in selected])
    finite = abs(val[np.isfinite(val)])
    vmax = max(10, math.ceil(finite.max(initial=0) / 10) * 10)
    cm=mpl.colormaps['RdBu_r'].copy();cm.set_bad('#eeeeee')
    image=hm.imshow(val,cmap=cm,vmin=-vmax,vmax=vmax,aspect='auto')
    hm.set_xticks(range(5),[z[0].replace('.',',') for z in ZONES],fontsize=7)
    hm.set_yticks(range(3),[s['label'] for s in selected],fontsize=6.5)
    hm.set_xlabel('Зона $T_2$, К');hm.grid(False);hm.tick_params(length=0)
    hm.spines[:].set_visible(False)
    hm.text(0,1.13,'(e) Медиана ΔMAE по зонам, мВт; n общих пар',transform=hm.transAxes,fontsize=7.5,fontweight='bold')
    for i,s in enumerate(selected):
        for j,z in enumerate(ZONES):
            item=s['zones'][z[0]]
            if item['n_pairs']:
                med=item['delta_mae_mw'][1]
                rgba=image.cmap(image.norm(med));luma=.299*rgba[0]+.587*rgba[1]+.114*rgba[2]
                cc='black' if luma>.6 else 'white'
                hm.text(j,i-.14,f'{med:+.1f}'.replace('.',','),ha='center',va='center',fontsize=8,color=cc)
                hm.text(j,i+.19,f"n={item['n_pairs']}",ha='center',va='center',fontsize=6,color=cc)
            else:hm.text(j,i,'нет пар',ha='center',va='center',fontsize=6.5,color='#777777')
    fig.text(.045,.966,'Изменение ошибки и его цена: строго парное сравнение',fontsize=10,fontweight='bold')
    fig.text(.045,.94,'Одинаковые физические условия и seed. Оба опыта достигли стационара.',fontsize=7.5)
    fig.text(.045,.92,'Δ = новая настройка − исходная. Ошибки: только общие диагностические ячейки.',fontsize=7.2)
    fig.text(.045,.898,"Во всех верхних колонках одни пары. Срез " +
             report["captured"][:16].replace("T", " ") + " МСК", fontsize=7)
    fig.text(.045,.099,'Цветная точка и отрезок: P50 и P10–P90; серые точки: отдельные парные эффекты.',fontsize=6.7)
    fig.text(.045,.078,'Меньше ΔMAE, Δвремени — лучше; больше Δячеек — лучше. Δсмещения показывает знак.',fontsize=6.7)
    fig.text(.045,.057,'Эффект условен на завершение обоих опытов. n в зональной панели может быть меньше.',fontsize=6.7)
    fig.text(.045,.036,'Зональные P10–P90 и число общих ячеек сохранены в vtn-visual-pair-zones.csv.',fontsize=6.7)
    return save_figure(fig, output, 'vtn-controls-paired')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-index", type=Path, required=True)
    parser.add_argument("--wide-errors", type=Path, required=True)
    parser.add_argument("--protocol-errors", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inputs = {"index": args.run_index, "wide": args.wide_errors, "error": args.protocol_errors}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = aggregate(inputs, args.output_dir)
    style()
    report["figures"] = main_figure(report, args.output_dir) + paired_figure(report, args.output_dir)
    report["captions"] = {
        "main": "Диагностическая ошибка и покрытие до исходной остановки. Время только для "
                "достигших стационара. Каждый прогон имеет один вес. P10–P90 описывают "
                "эмпирический разброс проверенных сценариев. Блоки показаны раздельно.",
        "paired": "Одинаковые физические условия и реализация наблюдений. Ошибка на общих "
                  "ячейках, покрытие и время на тех же парах со стационаром обоих прогонов.",
    }
    with (args.output_dir / "vtn-visual-summary.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Настроек: {len(report['settings'])}. Контрастов: {len(report['contrasts'])}. {args.output_dir}")


if __name__ == "__main__":
    main()
