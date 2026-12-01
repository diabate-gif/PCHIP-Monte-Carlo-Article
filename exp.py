"""Experiments & ressults requested script. Results saved in out/."""

import sys, time, json, pickle; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from scipy import stats
from pchipmc import *

al=load_altimetry('data/alti.csv'); ins_raw=load_insitu('data/insitu.csv')
VAL0,VAL1='2016-03-27','2022-04-20'
t0=al.index[0]; tn=(al.index-t0).days.values.astype(float)
grid=pd.date_range(al.index[0],al.index[-1]); tg=(grid-t0).days.values.astype(float)
sg=al.WSE_U.values; intervals=np.diff(tn).astype(int)
YEARS=list(range(2016,2023))
OUT={}

def calib(ins, test_years=None, method='pchip'):
    ex=test_years
    off,n=datum_offset(al,ins,exclude_years=ex)
    r=node_residuals(al,ins,off,exclude_years=ex).values
    pool=ContaminatedNormalNodeError(r)
    cal=ins if ex is None else ins[~ins.index.year.isin(ex)]
    yrs=sorted(set(cal.index.year))
    E=pseudo_gap_errors(ins,intervals,method,n_rep=200,years=yrs)
    return off,pool,GapErrorModel(E),E

def run(off,pool,gm,method='pchip',level=2,M=50000,seed=SEED):
    h=al.WATER_LEVEL.values-off
    if level==-1:   # deterministic, no MC
        f=make_interp(method,tn,h); m=f(tg); return dict(mean=m,lo=m,hi=m)
    return reconstruct(tn,h,sg,tg,M=M,method=method,gap_model=gm if level>=1 else None,
                       node_pool=pool if level>=2 else None,seed=seed)

def cv(ins, method='pchip', level=2, tag=''):
    """Leave-one-year-out cross-validation over the validation window."""
    val=ins[VAL0:VAL1]; pred=pd.DataFrame(index=val.index,columns=['mean','lo','hi'],dtype=float)
    per=[]
    for Y in YEARS:
        off,pool,gm,_=calib(ins,[Y],method)
        R=run(off,pool,gm,method,level)
        d=val[val.index.year==Y].index; ii=grid.get_indexer(d)
        pred.loc[d,'mean']=R['mean'][ii]; pred.loc[d,'lo']=R['lo'][ii]; pred.loc[d,'hi']=R['hi'][ii]
        m=metrics(val[d].values,R['mean'][ii],R['lo'][ii],R['hi'][ii]); m.update(year=Y,offset=off); per.append(m)
    tot=metrics(val.values,pred['mean'].values,pred['lo'].values,pred['hi'].values)
    return tot,pd.DataFrame(per),pred

t_all=time.time()
ins=ins_raw.copy()
# ---------------------------------------------------------------- in-sample reference (as in the article)
off,pool,gm,E=calib(ins)
OUT['insample']={'offset':off,'gap_model':[gm.a,gm.b,gm.c]}
val=ins[VAL0:VAL1]; vi=grid.get_indexer(val.index)
ins_res={}
for lev,name in [(-1,'PCHIP deterministic'),(0,'U0 formal only'),(1,'U1 formal+gap'),(2,'U2 formal+gap+node')]:
    R=run(off,pool,gm,'pchip',lev); ins_res[name]=metrics(val.values,R['mean'][vi],R['lo'][vi],R['hi'][vi])
    if lev==2: R_main=R
OUT['insample']['metrics']=ins_res
pickle.dump(R_main,open('out/R_main.pkl','wb'))
print('in-sample done')

# ---------------------------------------------------------------- M1: leave-one-year-out CV + block split
cvres={}; preds={}
for method,lev,name in [('pchip',-1,'PCHIP deterministic'),('linear',2,'Linear + MC (U2)'),('akima',2,'Akima + MC (U2)'),
                        ('pchip',0,'PCHIP + MC (U0)'),('pchip',1,'PCHIP + MC (U1)'),('pchip',2,'PCHIP + MC (U2)')]:
    tot,per,pred=cv(ins,method,lev); cvres[name]=dict(total=tot,per_year=per.to_dict('records')); preds[name]=pred
    print('CV',name,{k:round(float(v),4) for k,v in tot.items()})
OUT['cv']=cvres; pickle.dump(preds,open('out/cv_preds.pkl','wb'))
# block split: calibrate on in situ up to 2018-12-31, test 2019-01-01..2022-04-20
cal_years=[2015,2016,2017,2018]; test_years=[2019,2020,2021,2022]
off_b,pool_b,gm_b,_=calib(ins,test_years)
Rb=run(off_b,pool_b,gm_b,'pchip',2); vb=ins['2019-01-01':VAL1]; ib=grid.get_indexer(vb.index)
OUT['block_split']=dict(offset=off_b,metrics=metrics(vb.values,Rb['mean'][ib],Rb['lo'][ib],Rb['hi'][ib]))
print('block',OUT['block_split'])

# ---------------------------------------------------------------- M1: offset sensitivity and stability
sens=[]
for d in [-0.10,-0.05,0.0,0.05,0.10]:
    R=run(off+d,pool,gm,'pchip',2); m=metrics(val.values,R['mean'][vi],R['lo'][vi],R['hi'][vi]); m['offset']=off+d; sens.append(m)
for o in [0.0,0.152]:
    R=run(o,pool,gm,'pchip',2); m=metrics(val.values,R['mean'][vi],R['lo'][vi],R['hi'][vi]); m['offset']=o; sens.append(m)
OUT['offset_sensitivity']=sens
j=al.join(ins.rename('INS'),how='inner'); dd=(j.WATER_LEVEL-j.INS)
OUT['offset_by_year']={int(y):[float(np.median(g)),int(len(g))] for y,g in dd.groupby(dd.index.year)}
OUT['offset_by_mission_period']={'2015-2018':float(np.median(dd[:'2018-12-31'])),'2019-2022':float(np.median(dd['2019-01-01':]))}
print('sens done')

# ---------------------------------------------------------------- sensitivity: corrected in situ typos
ins_c=ins_raw.copy()
for dte in ['2021-09-01','2022-03-08']:
    k=ins_c.index.get_loc(pd.Timestamp(dte)); ins_c.iloc[k]=(ins_c.iloc[k-1]+ins_c.iloc[k+1])/2
tot_c,_,_=cv(ins_c,'pchip',2); OUT['cv_corrected_insitu']=tot_c
print('corrected',tot_c)

# ---------------------------------------------------------------- M2: significance of PCHIP vs linear (block bootstrap)
rng=np.random.default_rng(SEED)
def block_boot(stat_fn, n, B=2000, L=30):
    nb=int(np.ceil(n/L)); out=[]
    for _ in range(B):
        st=rng.integers(0,n-L+1,nb); idx=(st[:,None]+np.arange(L)).ravel()[:n]; out.append(stat_fn(idx))
    return np.array(out)
obs=val.values
eP=preds['PCHIP + MC (U2)']['mean'].values-obs; eL=preds['Linear + MC (U2)']['mean'].values-obs; eA=preds['Akima + MC (U2)']['mean'].values-obs
bs=block_boot(lambda i: np.abs(eL[i]).mean()-np.abs(eP[i]).mean(), len(obs))
bsA=block_boot(lambda i: np.abs(eA[i]).mean()-np.abs(eP[i]).mean(), len(obs))
OUT['mae_diff_linear_minus_pchip']=dict(est=float(np.abs(eL).mean()-np.abs(eP).mean()),ci=[float(x) for x in np.percentile(bs,[2.5,97.5])],p_one_sided=float(np.mean(bs<=0)))
OUT['mae_diff_akima_minus_pchip']=dict(est=float(np.abs(eA).mean()-np.abs(eP).mean()),ci=[float(x) for x in np.percentile(bsA,[2.5,97.5])],p_one_sided=float(np.mean(bsA<=0)))
pr=preds['PCHIP + MC (U2)']
def mstat(i):
    m=metrics(obs[i],pr['mean'].values[i],pr['lo'].values[i],pr['hi'].values[i]); return [m['MAE'],m['RMSE'],m['NSE'],m['PICP']]
bsm=block_boot(mstat,len(obs),B=1000)
OUT['metric_ci_cv_U2']={k:[float(x) for x in np.percentile(bsm[:,i],[2.5,97.5])] for i,k in enumerate(['MAE','RMSE','NSE','PICP'])}
print('boot done')

# ---------------------------------------------------------------- M4: variability preservation
rec=pd.Series(R_main['mean'],index=grid)
win=rec[VAL0:VAL1]
bs_sd=block_boot(lambda i: win.values[i].std(ddof=1)/obs[i].std(ddof=1)-1, len(obs))
samp=ins[VAL0:VAL1][ins[VAL0:VAL1].index.isin(al.index)]
OUT['variability']=dict(obs_sd=float(al.WATER_LEVEL.std()),obs_mean=float(al.WATER_LEVEL.mean()),
    rec_sd_full=float(rec.std(ddof=1)),rec_mean_full=float(rec.mean()),rec_sd_det_full=float(make_interp('pchip',tn,al.WATER_LEVEL.values)(tg).std(ddof=1)),
    insitu_daily_sd=float(obs.std(ddof=1)),rec_daily_sd_window=float(win.std(ddof=1)),
    sd_ratio_minus1=float(win.std(ddof=1)/obs.std(ddof=1)-1),sd_ratio_ci=[float(x) for x in np.percentile(bs_sd,[2.5,97.5])],
    insitu_sampled_at_dahiti_dates_sd=float(samp.std(ddof=1)),n_sampled=int(len(samp)),
    insitu_sampled_mean=float(samp.mean()),insitu_daily_mean=float(obs.mean()))
print('variab done')

# ---------------------------------------------------------------- M5: residual distribution
r=node_residuals(al,ins,off,VAL0,VAL1)
sw=stats.shapiro(r.values); mad=1.4826*np.median(np.abs(r-np.median(r)))
keep=np.abs(r-np.median(r))<=3*mad; sw2=stats.shapiro(r[keep].values)
z=(r/np.where(al.loc[r.index,'WSE_U']>0,al.loc[r.index,'WSE_U'],np.nan)).dropna()
OUT['residuals']=dict(n=int(len(r)),mean=float(r.mean()),median=float(r.median()),sd=float(r.std()),robust_sd=float(mad),
    skew=float(stats.skew(r)),kurt_excess=float(stats.kurtosis(r)),shapiro_W=float(sw.statistic),shapiro_p=float(sw.pvalue),
    n_outliers_3mad=int((~keep).sum()),shapiro_W_trim=float(sw2.statistic),shapiro_p_trim=float(sw2.pvalue),
    outliers=[[str(d.date()),float(v)] for d,v in r[~keep].items()],
    z_median_abs=float(np.median(np.abs(z))),frac_within_2sigma_formal=float(np.mean(np.abs(z)<=2)))
gp=GapErrorModel(E).pool; swg=stats.shapiro(np.random.default_rng(1).choice(gp,5000))
OUT['gap_pool']=dict(sd=float(gp.std()),kurt_excess=float(stats.kurtosis(gp)),shapiro_W_5000=float(swg.statistic),shapiro_p_5000=float(swg.pvalue))
pickle.dump(dict(r=r,E=E,gm=(gm.a,gm.b,gm.c)),open('out/resid.pkl','wb'))
print('resid done')

# ---------------------------------------------------------------- M6: extremes / failure cases (CV U2)
q95,q05=np.quantile(obs,[0.95,0.05]); hi_m=obs>=q95; lo_m=obs<=q05
m_hi=metrics(obs[hi_m],pr['mean'].values[hi_m],pr['lo'].values[hi_m],pr['hi'].values[hi_m])
m_lo=metrics(obs[lo_m],pr['mean'].values[lo_m],pr['lo'].values[lo_m],pr['hi'].values[lo_m])
ann=[]
for Y in range(2016,2022):
    s_obs=val[val.index.year==Y]; s_rec=pr['mean'][pr.index.year==Y]; s_lo=pr['lo'][pr.index.year==Y]; s_hi=pr['hi'][pr.index.year==Y]
    imx=s_obs.idxmax(); imn=s_obs.idxmin()
    ann.append(dict(year=Y,obs_max=float(s_obs.max()),rec_max=float(s_rec.max()),date_obs_max=str(imx.date()),date_rec_max=str(s_rec.idxmax().date()),
                    max_in_PI=bool(s_lo[imx]<=s_obs[imx]<=s_hi[imx]),
                    obs_min=float(s_obs.min()),rec_min=float(s_rec.min()),date_obs_min=str(imn.date()),date_rec_min=str(s_rec.idxmin().date()),
                    min_in_PI=bool(s_lo[imn]<=s_obs[imn]<=s_hi[imn])))
err=(pr['mean']-val); top=err.abs().sort_values(ascending=False)
# group largest errors into episodes
eps=[];used=set()
for d,v in top.items():
    if len(eps)>=6: break
    if any(abs((d-u).days)<=20 for u in used): continue
    used.add(d); dtn=al.index[al.index<=d].max(); dtx=al.index[al.index>=d].min()
    eps.append(dict(date=str(d.date()),error=float(err[d]),in_PI=bool(pr['lo'][d]<=val[d]<=pr['hi'][d]),
                    prev_node=str(dtn.date()),next_node=str(dtx.date()),gap_days=int((dtx-dtn).days)))
OUT['extremes']=dict(q95=float(q95),q05=float(q05),high=m_hi,low=m_lo,annual=ann,largest_error_episodes=eps)
print('extremes done')

# ---------------------------------------------------------------- Table 4: pseudo-gap benchmark (2-fold by years)
strata=[(3,15),(16,30),(31,45),(46,70)]
odd=[2015,2017,2019,2021]; even=[2016,2018,2020,2022]
bench={}
for meth in ['linear','spline','akima','pchip']:
    Es=[]
    for tr,te in [(odd,even),(even,odd)]:
        Etr=pseudo_gap_errors(ins,intervals,meth,n_rep=200,years=tr); Ete=pseudo_gap_errors(ins,intervals,meth,n_rep=200,years=te,seed=SEED+1)
        g=GapErrorModel(Etr); q=np.quantile(g.pool,[0.025,0.975]); sig=g.sigma(Ete.dt.values,Ete.s.values)
        Ete['cov']=(Ete.err>=sig*q[0])&(Ete.err<=sig*q[1]); Es.append(Ete)
    Ea=pd.concat(Es)
    row={}
    for a,b in strata:
        sel=(Ea.dt>=a)&(Ea.dt<=b); row[f'{a}-{b}']=dict(MAE=float(Ea.err[sel].abs().mean()),RMSE=float(np.sqrt((Ea.err[sel]**2).mean())),PICP=float(Ea['cov'][sel].mean()),n=int(sel.sum()))
    row['all']=dict(MAE=float(Ea.err.abs().mean()),RMSE=float(np.sqrt((Ea.err**2).mean())),PICP=float(Ea['cov'].mean()),n=int(len(Ea)))
    bench[meth]=row
OUT['pseudo_gap_benchmark']=bench
# variant with noisy nodes (altimetry-like node errors added to the in situ nodes)
cn=ContaminatedNormalNodeError(node_residuals(al,ins,off).values)
bench_n={}
for meth in ['linear','spline','akima','pchip']:
    En=pseudo_gap_errors(ins,intervals,meth,n_rep=200,node_noise=cn)
    row={}
    for a,b in strata:
        sel=(En.dt>=a)&(En.dt<=b); row[f'{a}-{b}']=dict(MAE=float(En.err[sel].abs().mean()),RMSE=float(np.sqrt((En.err[sel]**2).mean())),
            P99=float(np.quantile(En.err[sel].abs(),0.99)),n=int(sel.sum()))
    row['all']=dict(MAE=float(En.err.abs().mean()),RMSE=float(np.sqrt((En.err**2).mean())),P99=float(np.quantile(En.err.abs(),0.99)),n=int(len(En)))
    bench_n[meth]=row
OUT['pseudo_gap_benchmark_noisy_nodes']=bench_n
OUT['node_error_model']=dict(core=cn.core,p=cn.p,outlier_scale=cn.out)
print('bench done')

# ---------------------------------------------------------------- descriptive statistics (minor 14)
def desc(x):
    x=np.asarray(x); return dict(n=int(len(x)),mean=float(x.mean()),median=float(np.median(x)),sd=float(x.std(ddof=1)),
        q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75)),min=float(x.min()),max=float(x.max()),skew=float(stats.skew(x)),kurt=float(stats.kurtosis(x)))
OUT['descriptive']=dict(dahiti=desc(al.WATER_LEVEL.values),insitu_window=desc(obs),rec_window=desc(pr['mean'].values),
                        cv_errors=desc((pr['mean']-val).values),rec_full=desc(rec.values))
OUT['runtime_total_s']=time.time()-t_all
json.dump(OUT,open('out/results.json','w'),indent=1,default=float)
print('ALL DONE %.0fs'%(time.time()-t_all))

# ---------------------------------------------------------------- extra quantities for Tables 2-3 (final model, M = 50,000)
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
R=pickle.load(open('out/R_main.pkl','rb'))
hw=(R['hi']-R['lo'])/2
dtg=R['dt']; sg_=R['s']; nd=R['is_node']
mid=(~nd)&(np.abs(sg_-0.5)<=0.05)
bygap={}
for a,b in [(3,15),(16,30),(31,45),(46,70)]:
    sel=mid&(dtg>=a)&(dtg<=b); bygap[f'{a}-{b}']=float(hw[sel].mean()) if sel.any() else None
alh=al.WATER_LEVEL-off
OUT['table2']=dict(offset=off,obs_min=float(alh.min()),obs_max=float(alh.max()),obs_mean=float(alh.mean()),obs_sd=float(alh.std()),obs_var=float(alh.var()),
    rec_min=float(R['mean'].min()),rec_max=float(R['mean'].max()),rec_mean=float(R['mean'].mean()),rec_sd=float(R['mean'].std(ddof=1)),rec_var=float(R['mean'].var(ddof=1)),
    hw_nodes=float(hw[nd].mean()),hw_all_mean=float(hw.mean()),hw_min=float(hw.min()),hw_max=float(hw.max()),hw_mid_by_gap=bygap,
    n_wse0=int((al.WSE_U==0).sum()),max_interval=int(np.max(np.diff(tn))))
bins=np.linspace(180,192,61); p_,_=np.histogram(obs,bins,density=True); q_,_=np.histogram(pr['mean'].values,bins,density=True)
OUT['distances']=dict(wasserstein=float(wasserstein_distance(obs,pr['mean'].values)),jensen_shannon=float(jensenshannon(p_,q_)))
json.dump(OUT,open('out/results.json','w'),indent=1,default=float)
print('extra done')
