"""Recorded-channel calorimetry, public assembly passport, joint uncertainties.

The stage-2 temperature is an observed boundary, never an energy inventory.
No truth, cooling map, fitted contact or stage-2 heat capacity is read.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import argparse,csv,hashlib,itertools,json,math,platform,sys
from pathlib import Path
import numpy as np

class InputError(ValueError):pass
class NotDetermined(ValueError):pass
UNITS={'K','V','A','Pa','W'}
JKEYS={'schema_version','run_id','assembly_id','origin','snapshot','channels','records','commands'}
PKEYS={'schema_version','assembly_id','status','boundary','parts','branches','temperatures','background','field_correction','uncertainty','window_lengths_s','step_s','start_s','end_s'}
def private_check(value):
    if isinstance(value,dict):
        for k,v in value.items():
            if any(word in k.lower() for word in ('truth','private','qc_true','contact_energy')):raise InputError('private_or_truth_field:'+k)
            private_check(v)
    elif isinstance(value,list):
        for v in value:private_check(v)
def finite(v,name):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise InputError('nonfinite_or_nonnumeric:'+name)
    return float(v)
def validate(j,p):
    private_check(j);private_check(p)
    if set(j)-JKEYS or set(p)-PKEYS:raise InputError('unknown_top_level_fields')
    for d,keys in [(j,{'schema_version','run_id','assembly_id','origin','snapshot','channels','records'}),(p,PKEYS)]:
        if not keys<=set(d):raise InputError('missing_contract_fields:'+','.join(sorted(keys-set(d))))
        if d['schema_version']!=1:raise InputError('unsupported_schema_version')
    if j['assembly_id']!=p['assembly_id'] or p['boundary']!='object_to_stage2':raise InputError('assembly_or_boundary_mismatch')
    if j['origin']['kind'] not in ['test_only','external','cvtl']:raise InputError('origin_kind')
    if p['status'] not in ['test_only','owner_accepted','unconfirmed']:raise InputError('passport_status')
    if p['status']=='test_only' and j['origin']['kind']!='test_only':raise InputError('scenario_passport_cannot_authorize_physical_data')
    if j['origin']['kind']!='test_only' and p['field_correction']['status']=='test_only':raise InputError('scenario_field_correction_cannot_authorize_physical_data')
    for name,c in j['channels'].items():
        if not {'unit','location','reconstruction','max_gap_s','aperture_model'}<=c.keys():raise InputError('channel_metadata:'+name)
        if c['unit'] not in UNITS or c['reconstruction'] not in ['linear','previous']:raise InputError('unit_or_reconstruction:'+name)
        if finite(c['max_gap_s'],name)<=0:raise InputError('max_gap_nonpositive')
    previous={}
    for r in j['records']:
        if set(r)!={'channel','t_s','aperture_start_s','aperture_end_s','available_at_s','value','quality'}:raise InputError('record_fields')
        n=r['channel']
        if n not in j['channels']:raise InputError('unknown_channel:'+n)
        t,a,b,d=[finite(r[k],k) for k in ['t_s','aperture_start_s','aperture_end_s','available_at_s']]
        if not a<=t<=b<=d or t<=previous.get(n,-math.inf):raise InputError('invalid_or_duplicate_measurement_time:'+n)
        previous[n]=t
        if r['quality'] not in ['good','bad']:raise InputError('unknown_quality')
        if r['quality']=='good':finite(r['value'],n)
    if finite(p['step_s'],'step_s')<=0 or p['end_s']<=p['start_s']:raise InputError('window_grid')
    if any(finite(L,'window_length')<=0 for L in p['window_lengths_s']):raise InputError('window_length')
    if not p['parts'] or not p['branches']:raise InputError('empty_assembly_or_branch_inventory')
    ids=[];pairs=[]
    for branch in p['branches']:
        if branch['current_sign'] not in [-1,1] or branch['physical_boundary']!='heater_sense':raise InputError('heater_boundary_or_sign')
        pair=(branch['voltage_channel'],branch['current_channel']);pairs.append(pair);ids.append(branch['id'])
    if len(set(pairs))!=len(pairs) or len(set(ids))!=len(ids) or len({pair[0] for pair in pairs})!=len(pairs):raise InputError('duplicate_physical_electrical_branch')
    for part in p['parts']:
        if part.get('mass_kg') is not None and finite(part['mass_kg'],'mass_kg')<=0:raise InputError('nonpositive_mass')
        m=part.get('model')
        if m is None:continue  # physical unknown, diagnosed per window, never set to zero
        if m['kind'] not in ['constant_cp','cp_table','H_table']:raise InputError('enthalpy_model_kind')
        if m['kind']=='constant_cp':
            if finite(m['cp_J_kg_K'],'cp')<=0 or m['T_max_K']<=m['T_min_K']:raise InputError('cp_domain')
        else:
            T=np.asarray(m['T_K'],float);Y=np.asarray(m['cp_J_kg_K'] if m['kind']=='cp_table' else m['H_J_kg'],float)
            if len(T)<2 or T.shape!=Y.shape or not np.isfinite(T).all() or not np.isfinite(Y).all() or np.any(np.diff(T)<=0):raise InputError('enthalpy_table')
            if (m['kind']=='cp_table' and np.any(Y<=0)) or (m['kind']=='H_table' and np.any(np.diff(Y)<=0)):raise InputError('nonphysical_enthalpy_table')
    for name in ['Tf','T2','T1','screens']:
        if name not in p['temperatures']:raise InputError('temperature_map:'+name)
    temp_channels={p['temperatures'][k] for k in ['Tf','T2','T1']}|set(p['temperatures']['screens'])|{v['temperature_channel'] for v in p['parts']}
    electric_channels={v[k] for v in p['branches'] for k in ['voltage_channel','current_channel']}
    if temp_channels & electric_channels:raise InputError('temperature_electrical_role_collision')
    for name in temp_channels:
        if name in j['channels'] and j['channels'][name]['unit']!='K':raise InputError('temperature_unit:'+name)
    bg=p['background'];field=p['field_correction']
    if bg.get('status') not in ['known','unknown'] or field.get('status') not in ['validated','test_only','unknown']:raise InputError('background_or_field_status')
    for section in [bg,field]:
        if section.get('constant_W') is not None:finite(section['constant_W'],'correction_W')
    for term in bg.get('radiation',[]):
        if finite(term['coefficient_W_K4'],'radiation_coefficient')<0:raise InputError('negative_radiation_coefficient')
        if term['screen'] in electric_channels:raise InputError('screen_electrical_role_collision')
        if term['screen']==p['temperatures']['Tf']:raise InputError('screen_and_object_channel_collision')
    for term in bg.get('conduction',[]):
        if finite(term['conductance_W_K'],'conductance')<0:raise InputError('negative_conductance')
        if term['warm_channel'] in electric_channels:raise InputError('intercept_electrical_role_collision')
        if term['warm_channel']==p['temperatures']['Tf']:raise InputError('intercept_and_object_channel_collision')
    u=p['uncertainty'];pars=u.get('parameters',[])
    if u['kind'] not in ['unknown','scenario','gaussian']:raise InputError('uncertainty_kind')
    if len({v['name'] for v in pars})!=len(pars):raise InputError('duplicate_nuisance')
    targets=set()
    for par in pars:
        ts=par.get('targets',[par.get('target')]);
        for target in ts:
            if not isinstance(target,str) or target in targets:raise InputError('duplicate_or_missing_nuisance_target')
            targets.add(target);kind,ident=target.split(':',1) if ':' in target else (target,'')
            if kind in ['offset','gain']:
                if ident not in j['channels']:raise InputError('unknown_nuisance_channel:'+target)
            elif kind in ['mass','cp']:
                if ident not in [v['id'] for v in p['parts']]:raise InputError('unknown_nuisance_part:'+target)
            elif kind=='radiation':
                if not ident.isdigit() or int(ident)>=len(p['background'].get('radiation',[])):raise InputError('unknown_radiation_term:'+target)
            elif target not in ['background:constant','field:constant','duration']:raise InputError('unknown_nuisance_target:'+target)
        if u['kind']=='scenario' and finite(par['half_width'],'half_width')<0:raise InputError('negative_bound')
        if u['kind']=='gaussian' and finite(par['sd'],'sd')<0:raise InputError('negative_standard_uncertainty')
    if u['kind']=='gaussian':
        C=np.asarray(u.get('covariance',np.diag([v['sd']**2 for v in pars])),float)
        if C.shape!=(len(pars),len(pars)) or not np.isfinite(C).all() or not np.allclose(C,C.T,rtol=0,atol=1e-15):raise InputError('invalid_joint_covariance')
        if len(pars) and np.linalg.eigvalsh(C).min()<-1e-12*max(1.,np.max(abs(C))):raise InputError('non_PSD_covariance')
        if not np.allclose(np.diag(C),[v['sd']**2 for v in pars],rtol=1e-8,atol=1e-15):raise InputError('covariance_sd_mismatch')
        if not .0<u.get('coverage',.95)<1 or not 64<=u.get('samples',512)<=8192:raise InputError('MC_configuration')
    if u['kind']=='scenario' and len(pars)>8:raise InputError('scenario_dimension_exceeds_8')

def series(j,name,a,b,cutoff):
    if name not in j['channels']:raise NotDetermined('missing_channel:'+str(name))
    c=j['channels'][name]
    if c['aperture_model'] not in ['point','effective_midpoint']:raise NotDetermined('unknown_aperture:'+name)
    indexed=j.get('_series_index',{}).get(name)
    if indexed is not None:
        all_rows,all_times=indexed
        # Keep one bracketing record beyond either bound. It diagnoses an
        # overlong gap explicitly, rather than relabelling it as missing time.
        left=max(0,np.searchsorted(all_times,a-c['max_gap_s'],side='left')-1)
        right=min(len(all_rows),np.searchsorted(all_times,b+c['max_gap_s'],side='right')+1)
        allr=all_rows[left:right]
    else:allr=[r for r in j['records'] if r['channel']==name]
    if any(r['quality']!='good' and a<=r['t_s']<=b for r in allr):raise NotDetermined('bad_quality:'+name)
    r=[v for v in allr if v['quality']=='good' and v['available_at_s']<=cutoff]
    if not r:raise NotDetermined('not_delivered_or_missing:'+name)
    t=np.array([v['t_s'] for v in r]);lo=np.searchsorted(t,a,side='right')-1;hi=np.searchsorted(t,b,side='left')
    if lo<0 or hi>=len(t):raise NotDetermined('no_time_support_or_not_delivered:'+name)
    r=r[lo:hi+1];t=t[lo:hi+1]
    if len(t)>1 and np.max(np.diff(t))>c['max_gap_s']+1e-10:raise NotDetermined('measurement_gap:'+name)
    if c['aperture_model']=='point' and any(v['aperture_start_s']!=v['t_s'] or v['aperture_end_s']!=v['t_s'] for v in r):raise NotDetermined('aperture_not_point:'+name)
    if c['aperture_model']=='effective_midpoint' and not j['snapshot'].get('calibration',{}).get('aperture_assumption'):
        raise NotDetermined('unqualified_effective_aperture:'+name)
    if c['aperture_model']=='effective_midpoint' and j['origin']['kind']!='test_only':
        raise NotDetermined('finite_aperture_response_and_timing_not_validated:'+name)
    return t,np.array([v['value'] for v in r]),c['reconstruction'],max(v['available_at_s'] for v in r)

def enthalpy(model,T):
    T=np.asarray(T)
    if model['kind']=='constant_cp':
        if np.any(T<model['T_min_K']) or np.any(T>model['T_max_K']):raise NotDetermined('temperature_outside_cp_table')
        return model['cp_J_kg_K']*T
    grid=np.asarray(model['T_K']);Y=np.asarray(model['cp_J_kg_K'] if model['kind']=='cp_table' else model['H_J_kg'])
    if np.any(T<grid[0]) or np.any(T>grid[-1]):raise NotDetermined('temperature_outside_enthalpy_table')
    if model['kind']=='H_table':return np.interp(T,grid,Y)
    slope=np.diff(Y)/np.diff(grid);cumulative=np.r_[0.,np.cumsum((Y[:-1]+Y[1:])*np.diff(grid)/2)]
    i=np.clip(np.searchsorted(grid,T,side='right')-1,0,len(grid)-2);d=T-grid[i]
    return cumulative[i]+Y[i]*d+.5*slope[i]*d*d

def prepare(j,p,a,b,cutoff):
    names=set(p['temperatures'][k] for k in ['Tf','T2','T1'])|set(p['temperatures']['screens'])
    names|={v['temperature_channel'] for v in p['parts']}
    for v in p['branches']:names|={v['voltage_channel'],v['current_channel']}
    for v in p['background'].get('radiation',[]):names.add(v['screen'])
    for v in p['background'].get('conduction',[]):names.add(v['warm_channel'])
    data={};reasons=[]
    expected={p['temperatures'][k]:'K' for k in ['Tf','T2','T1']}
    expected.update({n:'K' for n in p['temperatures']['screens']})
    expected.update({v['temperature_channel']:'K' for v in p['parts']})
    expected.update({v['voltage_channel']:'V' for v in p['branches']});expected.update({v['current_channel']:'A' for v in p['branches']})
    for name in sorted(names):
        try:
            if name in j['channels'] and expected.get(name,'K')!=j['channels'][name]['unit']:raise NotDetermined('channel_unit_mismatch:'+name)
            data[name]=series(j,name,a,b,cutoff)
        except NotDetermined as e:reasons.append(str(e))
    knots=np.unique(np.concatenate([np.asarray([a,b]),*[d[0][(d[0]>a)&(d[0]<b)] for d in data.values()]]))
    # Three-node Gauss integrates products of linear U,I and fourth powers exactly.
    x,w=np.polynomial.legendre.leggauss(3);nodes=(knots[:-1,None]+knots[1:,None])/2+np.diff(knots)[:,None]*x/2
    weights=(np.diff(knots)[:,None]*np.broadcast_to(w,nodes.shape)/2).ravel();times=nodes.ravel()
    base={}
    for name,(t,v,interp,delivery) in data.items():
        target=np.r_[a,b,times]
        base[name]=np.interp(target,t,v) if interp=='linear' else v[np.clip(np.searchsorted(t,target,side='right')-1,0,len(t)-1)]
    return base,weights,reasons,max([d[3] for d in data.values()]+[b])

def evaluate(base,weights,p,L,theta):
    theta=np.atleast_2d(theta);n=len(theta);channels={k:np.broadcast_to(v,(n,len(v))).copy() for k,v in base.items()}
    extras={};pars=p['uncertainty'].get('parameters',[])
    for i,par in enumerate(pars):
        for target in par.get('targets',[par.get('target')]):
            if target.startswith('offset:'):channels[target.split(':',1)[1]]+=theta[:,i,None]
            elif target.startswith('gain:'):channels[target.split(':',1)[1]]*=1+theta[:,i,None]
            else:extras[target]=theta[:,i]
    def extra(k):return extras.get(k,np.zeros(n))
    eh=np.zeros(n);dh=np.zeros(n)
    for branch in p['branches']:
        U=channels[branch['voltage_channel']][:,2:];I=channels[branch['current_channel']][:,2:]
        power=U*I*branch['current_sign']
        if np.any(power < 0.):
            reason='nonphysical_joint_realization_heater_power:' if np.any(theta!=0.) else 'negative_dissipative_heater_power_check_polarity:'
            raise NotDetermined(reason+branch['id'])
        eh+=power@weights
    for part in p['parts']:
        if part.get('mass_kg') is None:raise NotDetermined('unknown_object_mass:'+part['id'])
        if part.get('model') is None:raise NotDetermined('unknown_object_enthalpy_model:'+part['id'])
        H=enthalpy(part['model'],channels[part['temperature_channel']][:,:2]);scale=part['mass_kg']*(1+extra('mass:'+part['id']))*(1+extra('cp:'+part['id']))
        if np.any(scale<=0):raise NotDetermined('nonphysical_joint_realization_mass_or_cp')
        dh+=scale*(H[:,1]-H[:,0])
    tf=channels[p['temperatures']['Tf']][:,2:];bg=p['background']
    center=bg.get('constant_W')
    if center is None and bg['status']=='known':raise NotDetermined('missing_known_background_center')
    # A zero is used only to expose the measurable Eh-dH combination. The EB
    # and absolute qc outputs remain null whenever the background is unknown.
    EB=((0. if center is None else center)+extra('background:constant'))*L
    for i,term in enumerate(bg.get('radiation',[])):
        coefficient=term['coefficient_W_K4']+extra('radiation:'+str(i))
        if np.any(coefficient<0):raise NotDetermined('nonphysical_joint_realization_radiation_coefficient')
        EB+=coefficient*((channels[term['screen']][:,2:]**4-tf**4)@weights)
    for term in bg.get('conduction',[]):EB+=term['conductance_W_K']*((channels[term['warm_channel']][:,2:]-tf)@weights)
    correction=p['field_correction'].get('constant_W')
    if correction is None and p['field_correction']['status'] in ['validated','test_only']:raise NotDetermined('missing_field_correction_center')
    dh+=((0. if correction is None else correction)+extra('field:constant'))*L
    duration=L+extra('duration')
    if np.any(duration<=0):raise NotDetermined('nonpositive_joint_realization_duration')
    return np.column_stack([eh,EB,dh,duration])

def analyze(journal,passport,mode='offline',latency_s=0.):
    j,p=journal,passport;validate(j,p)
    # Index once, without mutating the public input. Each window reads only its
    # bounded time neighbourhood, so a multi-hour journal is not scanned anew.
    grouped={name:[] for name in j['channels']}
    for record in j['records']:grouped[record['channel']].append(record)
    j={**j,'_series_index':{name:(records,np.asarray([r['t_s'] for r in records])) for name,records in grouped.items()}}
    if mode not in ['offline','online'] or latency_s<0:raise InputError('analysis_protocol')
    u=p['uncertainty'];pars=u.get('parameters',[]);d=len(pars);seed=u.get('seed',20261124)
    C=np.asarray(u.get('covariance',np.diag([v.get('sd',0.)**2 for v in pars])),float)
    if u['kind']=='gaussian' and d:draws=np.random.default_rng(seed).multivariate_normal(np.zeros(d),C,size=u.get('samples',512),check_valid='raise')
    elif u['kind']=='scenario' and d:draws=np.asarray(list(itertools.product(*[[-v['half_width'],v['half_width']] for v in pars])))
    else:draws=np.zeros((1,d))
    rows=[]
    for L in p['window_lengths_s']:
        for index,a in enumerate(np.arange(p['start_s'],p['end_s']-L+1e-9,p['step_s'])):
            b=float(a+L);a=float(a);cutoff=b+latency_s if mode=='online' else math.inf
            base,weights,reasons,available=prepare(j,p,a,b,cutoff);measurement_ok=not reasons
            row={'run_id':j['run_id'],'window_id':f'{L:g}s-{index:06d}','a_s':a,'b_s':b,'L_s':float(L),
              'available_at_s':available,'status':'not_determined','reasons':reasons,'origin_kind':j['origin']['kind'],
              'protocol':mode,'qc_W':None,'lower_W':None,'upper_W':None,'coverage':None,'uncertainty_method':None,
              'E_h_J':None,'E_B_J':None,'delta_H_object_J':None,'measurable_combination_W':None,
              'limitations':['Reconstruction is conditional on channel interpolation and aperture model.','No independent physical field/absolute watt reference is inferred from these temperatures.'],
              'saturation':any(c.get('saturated',False) and a<=c.get('t_s',-1)<=b for c in j.get('commands',[]))}
            for role in ['T2','Tf','T1']:
                name=p['temperatures'][role]
                if name in base:
                    v=base[name];row[role+'_mean_K']=float(v[2:]@weights/L)
                    if role=='T2':
                        t,y,interp,_=series(j,name,a,b,cutoff)
                        extrema=np.r_[v[:2],y[(t>=a)&(t<=b)]]
                        row.update(T2_min_K=float(extrema.min()),T2_max_K=float(extrema.max()))
            row['screen_conditions']={n:float(base[n][2:]@weights/L) for n in p['temperatures']['screens'] if n in base}
            if p['background']['status']!='known':reasons.append('unknown_object_background')
            if p['field_correction']['status'] not in ['validated','test_only']:reasons.append('unknown_transient_field_correction')
            if j['origin']['kind']!='test_only' and p['status']!='owner_accepted':reasons.append('assembly_passport_not_owner_accepted')
            if u['kind']=='unknown':reasons.append('unknown_uncertainty_model')
            if measurement_ok:
                try:
                    nominal=evaluate(base,weights,p,L,np.zeros((1,d)))[0];eh,eb,dh,duration=nominal
                    row.update(E_h_J=float(eh),E_B_J=float(eb) if p['background']['status']=='known' else None,
                      delta_H_object_J=float(dh) if p['field_correction']['status'] in ['validated','test_only'] else None,
                      delta_H_sensor_J=float(dh-(p['field_correction'].get('constant_W') or 0.)*L),
                      measurable_combination_W=float((eh-dh)/L) if p['field_correction']['status'] in ['validated','test_only'] else None)
                    if not reasons:
                        q=float((eh+eb-dh)/L);sample=evaluate(base,weights,p,L,draws);qs=(sample[:,0]+sample[:,1]-sample[:,2])/sample[:,3]
                        row.update(qc_W=q,status='conditional_estimate',uncertainty_method='joint_gaussian_MC' if u['kind']=='gaussian' else 'sampled_scenario_range')
                        grad=np.array([1.,1.,-1.,-q])/L;budget=[];B=[]
                        for k,par in enumerate(pars):
                            scale=par.get('sd',par.get('half_width',0.));step=scale*1e-3 if scale>0 else 1e-8
                            plus=np.zeros((1,d));plus[0,k]=step;minus=-plus
                            xp=evaluate(base,weights,p,L,plus)[0];xm=evaluate(base,weights,p,L,minus)[0];s=(xp-xm)/(2*step);B.append(s)
                            budget.append({'source':par['name'],'target':par.get('targets',[par.get('target')]),'change':scale,
                              'd_q_d_parameter':float(grad@s),'contribution_mW':float(1000*(grad@s)*scale),'provenance':par['source']})
                        row['budget']=budget
                        if u['kind']=='gaussian':
                            Sigma=np.asarray(B).T@C@np.asarray(B) if d else np.zeros((4,4));variance=float(grad@Sigma@grad)
                            alpha=(1-u.get('coverage',.95))/2;lower,upper=np.quantile(qs,[alpha,1-alpha])
                            row.update(lower_W=float(lower),upper_W=float(upper),coverage=u.get('coverage',.95),sigma_x=Sigma.tolist(),
                              u_GUM_W=math.sqrt(max(0.,variance)),u_MC_W=float(np.std(qs,ddof=1)) if len(qs)>1 else 0.,
                              covariance_cross_contribution_W2=float(variance-np.sum(grad**2*np.diag(Sigma))),
                              linearization_MC_u_difference_W=float(abs(math.sqrt(max(0.,variance))-(np.std(qs,ddof=1) if len(qs)>1 else 0.))))
                            row['coverage_meaning']='nominal supplied joint probability model, not observed coverage'
                            row['MC_expected_samples_per_tail']=len(qs)*alpha
                            if d==0:
                                row.update(coverage=1.,uncertainty_method='exact_conditional_inputs')
                            elif len(qs)*alpha<5:
                                row['coverage']=None
                                row['limitations'].append('Requested tail probability is not resolved by this MC sample count; interval endpoints are exploratory quantiles only.')
                            row['limitations'].append('Coverage is conditional on supplied joint Gaussian calibration model; finite MC quantiles are not a stand validation.')
                        else:
                            row.update(lower_W=float(min(qs.min(),q)),upper_W=float(max(qs.max(),q)))
                            row['limitations'].append('Scenario corner range is not a probability interval or certified global nonlinear enclosure.')
                except (NotDetermined,FloatingPointError,ValueError) as e:
                    reasons.append(str(e));row.update(status='not_determined',qc_W=None,lower_W=None,upper_W=None,coverage=None)
            rows.append(row)
    return {'windows':rows,'receipt':{'schema_version':1,'boundary':'object_to_stage2','formula':'(E_h_J+E_B_J-delta_H_object_J)/L_s',
       'mode':mode,'latency_s':latency_s,'origin':j['origin'],'assembly_id':p['assembly_id'],'rows':len(rows),
       'determined':sum(r['status']=='conditional_estimate' for r in rows),'not_determined':sum(r['status']=='not_determined' for r in rows),
       'uncertainty_seed':seed,'shared_nuisance_draws_for_all_windows':True,'uses_stage2_heat_capacity':False,
       'input_contract':'journal.schema.json/passport.schema.json + executable semantic validation',
       'software':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform()}}}

def write_outputs(out,result):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    for name,data in [('windows.json',result['windows']),('receipt.json',result['receipt'])]:
        tmp=out/(name+'.partial');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(out/name)
    rows=result['windows'];keys=list(dict.fromkeys(k for row in rows for k in row if k not in ['sigma_x','budget','limitations']))
    with (out/'windows.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:';'.join(row.get(k,[])) if k=='reasons' else json.dumps(row.get(k),ensure_ascii=False) if isinstance(row.get(k),(dict,list)) else row.get(k) for k in keys})
    with (out/'budget.csv').open('w',newline='') as f:
        names=['run_id','window_id','source','target','change','d_q_d_parameter','contribution_mW','provenance'];w=csv.DictWriter(f,fieldnames=names);w.writeheader()
        for row in rows:
            for item in row.get('budget',[]):w.writerow({'run_id':row['run_id'],'window_id':row['window_id'],**item})
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('journal');p.add_argument('passport');p.add_argument('--output',required=True);p.add_argument('--mode',choices=['offline','online'],default='offline');p.add_argument('--latency-s',type=float,default=0.)
    p.add_argument('--format',choices=['journal','rust','phase-b'],default='journal');p.add_argument('--mapping');p.add_argument('--ticks',help='Phase B CSV paired with the first metadata argument');a=p.parse_args()
    try:
        inputs={'passport':a.passport}
        if a.format=='journal':journal=json.loads(Path(a.journal).read_text());inputs['journal']=a.journal
        else:
            from tools.contact_flow.adapters import adapt_rust,adapt_phase_b
            if not a.mapping:raise InputError('raw_adapter_requires_public_mapping')
            mapping=a.mapping;inputs['mapping']=a.mapping  # adapter API accepts a file or inline JSON, not a parsed dict
            if a.format=='rust':journal=adapt_rust(a.journal,mapping);inputs['raw']=str(Path(a.journal)/'raw.ndjson.zst')
            else:
                if not a.ticks:raise InputError('phase_b_requires_ticks_csv')
                journal=adapt_phase_b(a.journal,a.ticks,mapping);inputs.update(meta=a.journal,ticks=a.ticks)
        passport=json.loads(Path(a.passport).read_text());result=analyze(journal,passport,a.mode,a.latency_s)
        result['receipt']['input_sha256']={n:hashlib.sha256(Path(v).read_bytes()).hexdigest() for n,v in inputs.items()}
        result['receipt']['source_format']=a.format
        result['receipt']['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();write_outputs(a.output,result)
        if a.format!='journal':(Path(a.output)/'normalized-journal.json').write_text(json.dumps(journal,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(json.dumps(result['receipt'],ensure_ascii=False));return 0
    except (InputError,ValueError,KeyError,TypeError,OSError) as e:
        dest=Path(a.output)
        if not dest.exists():
            dest.mkdir(parents=True);(dest/'receipt.json').write_text(json.dumps({'status':'input_error','reason':str(e)},ensure_ascii=False,allow_nan=False)+'\n')
        print(json.dumps({'status':'input_error','reason':str(e)},ensure_ascii=False),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
