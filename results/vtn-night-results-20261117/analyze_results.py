"""End-to-end independent post-analysis of sealed night-search snapshots."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
import csv,hashlib,json,math,re
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
SNAP=HERE/'snapshot'
OUT=HERE/'analysis'
BANDS=[('300–150',150.,300.),('150–50',50.,150.),('50–30',30.,50.),('30–20',20.,30.),
       ('20–10',10.,20.),('10–6',6.,10.),('6–4,2',4.2,6.),('4,2–4',4.,4.2)]
LABELS={'copper':'Виртуальная медь 10 кг','fixed_shape':'Фиксированная новая теплоёмкость',
        'derivative-1':'Фильтрованный производный закон','rate-5':'Регулятор постоянного темпа',
        'adaptive-5':'Адаптивный бюджетный темп'}
COLORS={'copper':'#666666','fixed_shape':'#009E73','derivative-1':'#E69F00','rate-5':'#0072B2','adaptive-5':'#D55E00'}
SRC={}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def js(p):SRC[str(p.relative_to(HERE))]=sha(p);return json.loads(p.read_text())
def arr(p):
    SRC[str(p.relative_to(HERE))]=sha(p)
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def quant(v,q=.5):return float(np.quantile(np.asarray(v),q)) if len(v) else None
def csvwrite(path,rows):
    with path.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fmt(x,n=2):return '—' if x is None else f'{x:.{n}f}'.replace('.',',')
def bootstrap_median_diff(diff,seed=170117,n=9999):
    x=np.asarray(diff,float);rng=np.random.default_rng(seed)
    draws=np.median(x[rng.integers(0,len(x),(n,len(x)))],axis=1)
    return [float(np.quantile(draws,.025)),float(np.quantile(draws,.975))]

def main():
    OUT.mkdir(exist_ok=False)
    campaign=SNAP/'campaign';manifest=js(campaign/'experiment-manifest.json')
    finalists=js(campaign/'frozen-finalists.json')['configs'];programs=[c['id'] for c in finalists]
    conf=js(campaign/'confirmation-summary.json');qualification=js(campaign/'qualification.json')
    tests=js(SNAP/'tests.json');check_sources=[];summaries={};curves={};rawmetrics={};rows=[]
    for folder in sorted((campaign/'confirmation/runs').iterdir()):
        s=js(folder/'summary.json');program=s['run_id'].split('-NIGHT-TEST-',1)[0]
        key=(program,s['theta_true_id'],int(s['seed']),bool(s['refined']))
        summaries[key]=s;curves[key]=arr(folder/'derived/eQ-curve.npz')
        rawmetrics[key]=js(folder/'derived/eQ-metrics.json')
        audit=js(folder/'derived/source-audit.json');assert audit['passed'],folder.name
        assert all(s['ideal_source'][k] is None for k in ('power_cap_W','current_limit_A','voltage_limit_V','step_cap_W'))
        assert max(abs(v) for v in s['energy_check_j'])<1e-4
        check_sources.append({'run_id':s['run_id'],'passed':True,'source_audit':audit,'energy_residual_max_J':max(abs(v) for v in s['energy_check_j'])})
    physical=sorted({k[1] for k in summaries if not k[3]});seeds=sorted({k[2] for k in summaries if not k[3]})
    assert len(physical)==16 and len(seeds)==4
    assert len(summaries)==328
    support_issues=[]
    for pid in programs:
        for physics in physical:
            for seed in seeds:
                key=(pid,physics,seed,False);base=('copper',physics,seed,False)
                s=summaries[key];b=summaries[base];a=curves[key];ba=curves[base]
                assert np.array_equal(a['temperature_K'],ba['temperature_K'])
                temp=a['temperature_K'];assert np.all(np.diff(temp)<0)
                assert np.all(np.isfinite(a['error_percent'][a['valid']]))
                common=a['valid']&ba['valid'];globalcoverage=int(common.sum())/int(ba['valid'].sum())
                vals=[];span_ratios=[];supportok=True;missing=[]
                for band,lo,hi in BANDS:
                    bandmask=(temp>=lo)&(temp<hi if hi<300 else temp<=hi)
                    bm=bandmask&ba['valid'];m=bandmask&common
                    fraction=int(m.sum())/int(bm.sum()) if bm.any() else 0.
                    eligible=m.any() and fraction>=.95
                    if not eligible:supportok=False;missing.append(band)
                    r={'program':pid,'physics':physics,'seed':seed,'run_id':s['run_id'],'band':band,
                       'candidate_points':int(m.sum()),'baseline_points':int(bm.sum()),'coverage_ratio':fraction,
                       'p95_abs_percent':quant(abs(a['error_percent'][m]),.95),
                       'p95_abs_W':quant(abs(a['error_W'][m]),.95),
                       'p95_span_K':quant(a['resolution_K'][m],.95),
                       'baseline_p95_abs_percent':quant(abs(ba['error_percent'][m]),.95),
                       'baseline_p95_span_K':quant(ba['resolution_K'][m],.95)}
                    if m.any():
                        assert r['baseline_p95_span_K']>0
                        r['span_ratio']=r['p95_span_K']/r['baseline_p95_span_K']
                        r['error_ratio']=r['p95_abs_percent']/r['baseline_p95_abs_percent'] if r['baseline_p95_abs_percent'] else None
                        r['error_difference_pp']=r['p95_abs_percent']-r['baseline_p95_abs_percent']
                        vals.append(r['p95_abs_percent']);span_ratios.append(r['span_ratio'])
                    else:r.update(span_ratio=None,error_ratio=None,error_difference_pp=None)
                    rows.append(r)
                if not supportok or globalcoverage<.95:
                    uncovered=ba['valid']&~a['valid'];temps=temp[uncovered]
                    support_issues.append({'program':pid,'physics':physics,'seed':seed,'global_coverage_ratio':globalcoverage,
                        'missing_or_short_bands':missing,'unsupported_min_K':float(temps.min()) if len(temps) else None,
                        'unsupported_max_K':float(temps.max()) if len(temps) else None,
                        'unsupported_point_count':len(temps),'run_id':s['run_id']})
                target=bool(s['target4_reached']);t4=s['crossings_s']['4'];bt=b['crossings_s']['4']
                # Summary costs refer to actual saved stop (>=24s after4K), not identical timestamps.
                summary={'program':pid,'physics':physics,'seed':seed,'run_id':s['run_id'],
                    'target4':target,'status':s['terminal_reason'],'support_qualified':bool(supportok and globalcoverage>=.95),
                    'maximum_band_p95_percent':max(vals) if vals else None,'max_span_ratio':max(span_ratios) if span_ratios else None,
                    't4_h':t4/3600 if t4 is not None else None,'time_ratio':t4/bt if t4 is not None and bt else None,
                    'energy_to_stop_kJ':s['energy_counters_j']['heater_energy_j']/1000,
                    'energy_ratio':s['energy_counters_j']['heater_energy_j']/b['energy_counters_j']['heater_energy_j'],
                    'global_coverage_ratio':globalcoverage}
                summary['resolution_within5pct']=summary['max_span_ratio'] is not None and summary['max_span_ratio']<=1.05
                summary['time_within25pct']=summary['time_ratio'] is not None and summary['time_ratio']<=1.25
                summaries[key]['postanalysis']=summary
    metrics=[summaries[k]['postanalysis'] for k in summaries if not k[3]]
    reports=[]
    for pid in programs:
        rr=[r for r in metrics if r['program']==pid];valid=[r for r in rr if r['target4'] and r['support_qualified']]
        failed=len(rr)-len(valid);score=1e6+1000*failed if failed else quant([r['maximum_band_p95_percent'] for r in valid])
        declared=next(r for r in conf['reports'] if r['config']['id']==pid)
        assert abs(score-declared['local_error_score'])<1e-9,(pid,score,declared['local_error_score'])
        reports.append({'program':pid,'name':LABELS[pid],'cases':len(rr),'target4':sum(r['target4'] for r in rr),
           'support_qualified':len(valid),'declared_score':score,
           'success_score_median_percent':quant([r['maximum_band_p95_percent'] for r in valid]),
           'median_t4_h':quant([r['t4_h'] for r in rr]),'time_ratio_median':quant([r['time_ratio'] for r in rr]),
           'median_energy_to_stop_kJ':quant([r['energy_to_stop_kJ'] for r in rr]),'energy_ratio_median':quant([r['energy_ratio'] for r in rr]),
           'median_max_span_ratio':quant([r['max_span_ratio'] for r in rr]),'maximum_span_ratio':max(r['max_span_ratio'] for r in rr),
           'resolution_pass_cases':sum(r['resolution_within5pct'] for r in rr),
           'time_pass_cases':sum(r['time_within25pct'] for r in rr),
           'joint_support_time_resolution_pass_cases':sum(r['support_qualified'] and r['resolution_within5pct'] and r['time_within25pct'] for r in rr)})
    # Actual model-time allocation reveals where long trajectories spend time.
    timeallocation=[]
    bandendkeys=[('300–150',None,'150'),('150–50','150','50'),('50–30','50','30'),('30–20','30','20'),
                 ('20–10','20','10'),('10–6','10','6'),('6–4,2','6','4.2'),('4,2–4','4.2','4')]
    for pid in programs:
        for band,startkey,endkey in bandendkeys:
            vals=[];ratios=[]
            for phys in physical:
                for seed in seeds:
                    ss=summaries[(pid,phys,seed,False)];bb=summaries[('copper',phys,seed,False)]
                    begin=0 if startkey is None else ss['crossings_s'][startkey];end=ss['crossings_s'][endkey]
                    bbegin=0 if startkey is None else bb['crossings_s'][startkey];bend=bb['crossings_s'][endkey]
                    if begin is not None and end is not None:vals.append((end-begin)/3600)
                    if begin is not None and end is not None and bbegin is not None and bend is not None and bend>bbegin:ratios.append((end-begin)/(bend-bbegin))
            timeallocation.append({'program':pid,'band':band,'median_duration_h':quant(vals),'median_ratio_vs_copper':quant(ratios)})
    # Physical cases are outer blocks; seeds are paired technical realizations.
    bandstats=[]
    for pid in programs:
        for bi,(band,lo,hi) in enumerate(BANDS):
            rr=[r for r in rows if r['program']==pid and r['band']==band]
            delta=[];physicalwins=0
            for phys in physical:
                pp=[r for r in rr if r['physics']==phys and r['p95_abs_percent'] is not None]
                if len(pp)!=4:continue
                value=float(np.mean([r['error_difference_pp'] for r in pp]));delta.append(value)
                physicalwins+=value<0
            bandstats.append({'program':pid,'band':band,'median_case_p95_abs_percent':quant([r['p95_abs_percent'] for r in rr if r['p95_abs_percent'] is not None]),
                'median_case_p95_abs_W':quant([r['p95_abs_W'] for r in rr if r['p95_abs_W'] is not None]),
                'median_case_p95_span_K':quant([r['p95_span_K'] for r in rr if r['p95_span_K'] is not None]),
                'median_span_ratio':quant([r['span_ratio'] for r in rr if r['span_ratio'] is not None]),
                'median_paired_case_difference_pp':quant([r['error_difference_pp'] for r in rr if r['error_difference_pp'] is not None]),
                'physical_block_mean_difference_median_pp':quant(delta),
                'physical_block_bootstrap95_median_difference_pp':bootstrap_median_diff(delta,170117+bi) if pid!='copper' and delta else [0.,0.],
                'physical_blocks_mean_difference_below_zero':int(physicalwins),'physical_blocks':len(delta)})
    # Full curves on support common to all64 baseline cases and all64 candidate cases.
    curvesummary={};grid=next(iter(curves.values()))['temperature_K']
    for pid in programs:
        err=[];baseerr=[];resolution=[];baseres=[]
        allsupport=np.ones(len(grid),bool)
        for phys in physical:
            for seed in seeds:
                a=curves[(pid,phys,seed,False)];b=curves[('copper',phys,seed,False)]
                allsupport&=a['valid']&b['valid'];err.append(a['error_percent']);baseerr.append(b['error_percent'])
                resolution.append(a['resolution_K']);baseres.append(b['resolution_K'])
        errs=np.asarray(err);berrs=np.asarray(baseerr);res=np.asarray(resolution);bres=np.asarray(baseres)
        rms=np.full(len(grid),np.nan);brms=np.full(len(grid),np.nan)
        rms[allsupport]=np.sqrt(np.mean(errs[:,allsupport]**2,axis=0));brms[allsupport]=np.sqrt(np.mean(berrs[:,allsupport]**2,axis=0))
        selected=np.flatnonzero(allsupport);delta=rms-brms
        # Integrate only contiguous valid runs, never across support gaps.
        def integral(values):
            total=0.
            for chunk in np.split(selected,np.flatnonzero(np.diff(selected)>1)+1):
                if len(chunk)>1:total+=float(np.trapezoid(values[chunk][::-1]**2,np.log(grid[chunk][::-1])))
            return total
        normratio=math.sqrt(integral(rms)/integral(brms)) if len(selected) else None
        curvesummary[pid]={'common_grid_points':int(allsupport.sum()),'supported_lower_K':float(grid[allsupport].min()),
            'supported_upper_K':float(grid[allsupport].max()),'worst_RMS_difference_pp':float(np.max(delta[allsupport])),
            'best_RMS_difference_pp':float(np.min(delta[allsupport])),'RMS_norm_ratio':normratio,
            'fraction_common_points_improved':float(np.mean(delta[allsupport]<0)),
            'max_RMS_error_percent':float(np.max(rms[allsupport]))}
        def finite_median_columns(array):
            result=np.full(array.shape[1],np.nan);valid=np.isfinite(array).any(axis=0)
            result[valid]=np.nanmedian(array[:,valid],axis=0);return result
        np.savez_compressed(OUT/f'curve-summary-{pid}.npz',temperature_K=grid,supported=allsupport,RMS_error_percent=rms,
            baseline_RMS_error_percent=brms,median_resolution_K=finite_median_columns(res),baseline_median_resolution_K=finite_median_columns(bres))
    dev=[]
    for path in sorted((campaign/'ideas').glob('*.json')):
        r=js(path);dt=r['details']
        dev.append({'program':r['config']['id'],'kind':r['config']['kind'],'score':r['local_error_score'],'failed_cases':r['failed_cases'],
            'comparable':r['comparable_time_and_resolution'],'median_time_ratio':quant([x['time_ratio_vs_copper'] for x in dt if x.get('time_ratio_vs_copper') is not None]),
            'median_max_span_ratio':quant([x['max_span_ratio'] for x in dt if x.get('max_span_ratio') is not None]),'config':r['config']})
    csvwrite(OUT/'case-metrics.csv',metrics);csvwrite(OUT/'band-metrics.csv',rows);csvwrite(OUT/'program-summary.csv',reports)
    csvwrite(OUT/'band-summary.csv',[{k:v for k,v in r.items() if not isinstance(v,list)} for r in bandstats])
    result={'status':'completed_postanalysis','definition':'eQ in observed temperature coordinate; same12s observation-based energy balance',
       'confirmed_physics':16,'noise_seeds':4,'base_confirmation_runs':320,'refined_runs':8,
       'results':reports,'band_summary':bandstats,'support_issues':support_issues,'curve_comparisons':curvesummary,
       'development':dev,'time_allocation':timeallocation,'qualification_record':qualification,'source_checks':check_sources,
       'stats_interpretation':'Paired physical-block descriptive bootstrap;16outerblocks,4seeds each,9999percentile draws;no new confirmatory pvalue claims.',
       'all_development_nonbaseline_comparable_count':sum(r['comparable'] for r in dev if r['program']!='copper'),
       'sources_sha256':SRC,'script_sha256':sha(Path(__file__))}
    (OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('CONFIRMATION:')
    for r in reports:print(r)
    print('SUPPORT ISSUES:',support_issues)
    print('BANDS:')
    for band,_,_ in BANDS:
        print(band,[(r['program'],round(r['median_case_p95_abs_percent'],3),round(r['median_span_ratio'],2)) for r in bandstats if r['band']==band])
    print('CURVES:',curvesummary)
    print('DEVFEASIBLE',result['all_development_nonbaseline_comparable_count'])
    make_plots(result)
    write_report(result)

def make_plots(result):
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9.5,'axes.labelsize':9.5,
                         'xtick.labelsize':9.5,'ytick.labelsize':9.5,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':140})
    fig,axes=plt.subplots(2,1,figsize=(6.75,5.7));fig.subplots_adjust(left=.12,right=.98,top=.98,bottom=.25,hspace=.4)
    for pid in LABELS:
        a=np.load(OUT/f'curve-summary-{pid}.npz');x=a['temperature_K'];y=a['RMS_error_percent'];support=a['supported']
        for ax,cold in zip(axes,[False,True]):
            valid=support&(x<=30 if cold else x<=300);ids=np.flatnonzero(valid)
            for chunk in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):ax.plot(x[chunk],y[chunk],color=COLORS[pid],lw=1,label=LABELS[pid] if len(chunk) and chunk[0]==ids[0] else None)
            ax.set_xscale('log');ax.set_xlim(30 if cold else 300,4);ax.set_xticks([30,20,10,6,4] if cold else [300,150,50,20,10,4])
            ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter());ax.minorticks_off();ax.set_xlabel('Температурная координата характеристики, К');ax.set_ylabel(r'RMS погрешности $Q_2$, %');ax.grid(alpha=.25)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=9)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/('local-error-confirmation.'+ext))
    plt.close(fig)
    # Descriptive segment-wise display alongside resolution: same population, same estimator.
    fig,axes=plt.subplots(1,2,figsize=(6.75,3.9));fig.subplots_adjust(left=.10,right=.98,top=.97,bottom=.35,wspace=.35)
    for pid in LABELS:
        rr=[r for r in result['band_summary'] if r['program']==pid];x=np.arange(8)
        axes[0].plot(x,[r['median_case_p95_abs_percent'] for r in rr],'-o',ms=3,lw=1,color=COLORS[pid],label=LABELS[pid])
        axes[1].plot(x,[r['median_span_ratio'] for r in rr],'-o',ms=3,lw=1,color=COLORS[pid])
    for ax in axes:ax.set_xticks(np.arange(8),[r[0] for r in BANDS],rotation=55,ha='right',fontsize=8);ax.grid(alpha=.25);ax.set_xlabel('Температурный участок, К')
    axes[0].set_ylabel('Медиана P95 |eQ| по64случаям, %');axes[1].set_ylabel('Размах окна / размах медного контроля');axes[1].axhline(1.05,color='#333',ls='--',lw=.7)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=8.5)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/('error-resolution-tradeoff.'+ext))
    plt.close(fig)

def write_report(r):
    lines=['# Ночная серия: выбор траектории по погрешности, разрешению и цене','',
      '**Итог: общий победитель при сопоставимых условиях не найден.** На новых физических условиях наименьший формальный score среди полностью пригодных случаев имеет фиксированная новая форма теплоёмкости. Её небольшой выигрыш сопровождается ухудшением разрешения. Самый быстрый фильтрованный производный закон — отдельный кандидат по скорости. Адаптивный вариант требует исправления локальной поддержки и следующего сопоставления при равном разрешении.','',
      'Серия завершена:26программ×8данныхразработки=208,5замороженныхфиналистов×64новыхусловия=320,8уточнённых=536полных;6smoke отдельно. Полные сырые записи сохранены на сервере, отчёты и кривые доставлены локально. Новые тепловые прогоны при этом анализе не выполнялись.','',
      '## 1. Новые условия:16физик×4реализации ошибок','',
      '| Программа | Дошли4К | Поддержкаметрики | Score / диагностическийP95,% | До4К,ч | Энергия,кДж | Макс.размах/медь:медиана | Сопоставимывремя+разрешение+поддержка |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in r['results']:
        score=fmt(x['success_score_median_percent'])+(' (1отказподдержки)' if x['program']=='adaptive-5' else '')
        lines.append('| '+x['name']+' | '+str(x['target4'])+'/64 | '+str(x['support_qualified'])+'/64 | '+score+' | '+fmt(x['median_t4_h'])+' | '+fmt(x['median_energy_to_stop_kJ'],1)+' | '+fmt(x['median_max_span_ratio'])+' | '+str(x['joint_support_time_resolution_pass_cases'])+'/64 |')
    lines+=['','Score — медиана по случаям максимальногоиз8интервальныхP95модуляeQвпроцентах. Это выбранная ночная метрика, не гарантия максимальной ошибки всего графика. Энергия — к собственномуконцу записи не менее24с после4К. Для адаптивного варианта формальныйscore включает заранее установленныйfailure-rank; диагностическое число по63поддержаннымслучаям не выдаётся заравноправнуюпобеду.','',
      '## 2. Где именно погрешность меньше','',
      '| T,К | Медь10кг,% | НоваяC,% | Производныйфильтр,% | Постоянныйтемп,% | Адаптивныйтемп,% |','|---|---:|---:|---:|---:|---:|']
    for band,_,_ in BANDS:lines.append('| '+band+' | '+' | '.join(fmt(next(x for x in r['band_summary'] if x['program']==pid and x['band']==band)['median_case_p95_abs_percent']) for pid in LABELS)+' |')
    lines+=['','Каждое число — медиана64локальныхP95; адаптивная таблица сохраняет все реальные доступные данные, пробелы не заменены нулём. Различия показывают перераспределение ошибки между тёплой и холодной частями. ГрафикRMS по температуре: `local-error-confirmation.pdf`; разменразрешения: `error-resolution-tradeoff.pdf`.','',
      '## 3. Пробелы измерительной кривой','',json.dumps(r['support_issues'],ensure_ascii=False,indent=2),'',
      '## 4. Что проверено','',
      '- Пересчитан каждый сохранённый score из отдельныхкривых; точное совпадение соночнойсводкой.',
      '- Канальнаямодельидеальна,фактическаяP=max0request,noSLEW; аудит328проверочных/уточнённыхзаписей ибалансэнергии пройдены.',
      '- Численнаяпроверка8пар относительнотемпературнойeQпройдена в сохранённойквитанции;это неравно проверке каждогофиналиста по всем физикам.',
      '- Ниоднаиз25новыхпрограммнаразработке не удовлетворила одновременно заявленнымвремени/разрешению; финалистыклассов — диагностические,не заранее квалифицированныепобедители.',
      '- Парныедескриптивныеинтервалы посчитаныbootstrap9999повнешним16физикам послеусреднения4seed; отдельныеокнане рассматриваютсянезависимыми.','',
      '## 5. Практическое решение','',
      'Сохранить медь как сильный подтверждённый контроль. Для новойформы и производногофильтра выполнить обработку их сохранённыхнаблюдений при общей температурнойразрешающей функции — это сначала задача постобработки, не новаямассоваяочередь. Затем выбрать темп по общейценекачества: максимальнобыстро при заданномлокальномпределе, а не минимумодногочисла изсамогохолодногоконца.','',
      'Адаптивноеуправление:разделить времянаучастках,ограничиваемыхнеопределённостьюC,и на участкахфона/координатнойошибки. У текущейbudgetpolicyNslowсодержитнеточныйзапас,а локальнаяподдержкапровалиласьводномслучае. Прежде расширения/обучениясложноймодели исследовать этупричину по сохранённомуraw.','',
      'Воспроизведение: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python analyze_results.py`; выходпишетсявновуюпапкуanalysis и неперезаписываетпредыдущий. Числа/хэши: `analysis.json`;первичныетаблицы: `case-metrics.csv`, `band-metrics.csv`.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
