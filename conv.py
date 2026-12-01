import sys, time, json, pickle, platform; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from pchipmc import *
al=load_altimetry('data/alti.csv'); ins=load_insitu('data/insitu.csv')
t0=al.index[0]; tn=(al.index-t0).days.values.astype(float)
grid=pd.date_range(al.index[0],al.index[-1]); tg=(grid-t0).days.values.astype(float)
sg=al.WSE_U.values; intervals=np.diff(tn).astype(int)
off,_=datum_offset(al,ins); r=node_residuals(al,ins,off).values; pool=ContaminatedNormalNodeError(r)
gm=GapErrorModel(pseudo_gap_errors(ins,intervals,'pchip',n_rep=200))
h=al.WATER_LEVEL.values-off
OUT={}

# timing (setting)
tim=[]
for M in [1000,10000,50000,100000]:
    for lev in [0,2]:
        ts=[]
        for rep in range(3 if M<=10000 else 1):
            t=time.perf_counter(); reconstruct(tn,h,sg,tg,M=M,gap_model=gm if lev else None,node_pool=pool if lev else None,seed=rep); ts.append(time.perf_counter()-t)
        tim.append(dict(M=M,level=lev,time_s=float(np.median(ts))))
        print(tim[-1])
OUT['timing']=tim
OUT['hardware']=dict(cpu='Intel Xeon @ 2.30 GHz (2 vCPU)',ram_GB=7,python=platform.python_version(),numpy=np.__version__,
                     scipy=__import__('scipy').__version__)

# convergence table (as Table 1) for U0 and U2
conv={}
iw=np.argmax(reconstruct(tn,h,sg,tg,M=10000,gap_model=gm,node_pool=pool)['hi']-reconstruct(tn,h,sg,tg,M=10000,gap_model=gm,node_pool=pool)['lo'])
for lev in [0,2]:
    rows=[]
    for M in [100,250,500,1000,1500,2000,5000,10000,20000,50000,100000]:
        R=reconstruct(tn,h,sg,tg,M=M,gap_model=gm if lev else None,node_pool=pool if lev else None)
        rows.append(dict(M=M,mean=float(R['mean'].mean()),width=float((R['hi']-R['lo']).mean()),lo=float(R['lo'].mean()),hi=float(R['hi'].mean()),
                         lo_day=float(R['lo'][iw]),hi_day=float(R['hi'][iw])))
    conv[lev]=rows
OUT['convergence']=conv; OUT['widest_day']=str(grid[iw].date())

# JCGM 101 numerical tolerance check: 20 independent runs, per-day spread
for lev in [0,2]:
    for M in [10000,50000]:
        runs=[reconstruct(tn,h,sg,tg,M=M,gap_model=gm if lev else None,node_pool=pool if lev else None,seed=100+k) for k in range(20 if M==10000 else 8)]
        mu=np.array([x['mean'] for x in runs]); lo=np.array([x['lo'] for x in runs]); hi=np.array([x['hi'] for x in runs]); sd=np.array([x['std'] for x in runs])
        u=sd.mean(0)
        
        # delta per day from u with 2 significant digits: u = c*10^l, c two digits -> delta = 0.5*10^l
        l=np.floor(np.log10(np.maximum(u,1e-9)))-1; delta=0.5*10**l
        res={}
        for name,a in [('y',mu),('u',sd),('ylow',lo),('yhigh',hi)]:
            s=a.std(0,ddof=1); res[name]=dict(frac_ok=float(np.mean(2*s<=delta)),median_2s=float(np.median(2*s)),max_2s=float(np.max(2*s)))
        
        # same with delta fixed at 0.005 m (cm reporting) and 0.0005 m (mm reporting)
        l1=np.floor(np.log10(np.maximum(u,1e-9))); delta1=0.5*10**l1
        for name,a in [('ylow',lo),('yhigh',hi),('y',mu)]:
            res[name+'_frac_ok_ndig1']=float(np.mean(2*a.std(0,ddof=1)<=delta1))
        res['median_delta_1digit']=float(np.median(delta1))
        for dlt in [0.005,0.0005]:
            for name,a in [('ylow',lo),('yhigh',hi),('y',mu)]:
                res[f'{name}_frac_ok_delta{dlt}']=float(np.mean(2*a.std(0,ddof=1)<=dlt))
        res['median_delta_2digits']=float(np.median(delta))
        OUT[f'jcgm_level{lev}_M{M}']=res; print(lev,M,res)
json.dump(OUT,open('out/conv.json','w'),indent=1)
