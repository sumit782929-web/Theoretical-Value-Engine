import pandas as pd, numpy as np, glob, re
U='data/'; W=120; H=5
etf=set()
for f in glob.glob(U+'nse_raw_part*.csv'):
    for d in pd.read_csv(f,usecols=['symbol','isin'],dtype=str,chunksize=200000):
        etf|=set(d[d['isin'].str.startswith('INF',na=False)].symbol)
etf=set()
for f in glob.glob(U+'nse_raw_part*.csv'):
    for d in pd.read_csv(f,usecols=['symbol','isin'],dtype=str,chunksize=200000):
        etf|=set(d[d['isin'].str.startswith('INF',na=False)].symbol)
import pyarrow.parquet as pq
p=pq.read_table('clean/prices.parquet',columns=['date','id','symbol','ret','close','volume','turnover'],
    read_dictionary=['id','symbol']).to_pandas(self_destruct=True,split_blocks=True)
for c in ('id','symbol'): p[c]=p[c].astype('category')
for c in ('ret','close','volume','turnover'): p[c]=p[c].astype('float32')
p=p[~p.symbol.isin(etf)&~p.symbol.str.contains('BEES|ETF',regex=True)]
# universe: each year, the 500 most traded securities of the previous year
p['year']=p.date.dt.year
med=p.groupby(['year','id'],observed=True).turnover.median(); top={y+1:med[y].nlargest(500).index for y in med.index.levels[0]}
ids=sorted(set().union(*[set(v) for v in top.values()])); p=p[p.id.isin(ids)].copy(); p['id']=p.id.astype(str); p['symbol']=p.symbol.astype(str).copy(); p['id']=p.id.astype(str)
piv=lambda c:p.pivot(index='date',columns='id',values=c).astype('float32')
ret,vol,close=piv('ret'),piv('volume'),piv('close'); dates=ret.index
uni=pd.DataFrame(False,index=dates,columns=ret.columns); rank200=uni.copy()
for y,v in top.items():
    m=dates.year==y
    if m.any(): uni.loc[m,v]=True; rank200.loc[m,v[:200]]=True
ix=pd.read_csv('clean/nifty500_index.csv',parse_dates=['date']).set_index('date').close
mkt=ix.reindex(dates).ffill().pct_change(fill_method=None)
info=pd.read_csv(U+'ind_nifty500list.csv')
last=p.sort_values('date').groupby('id').symbol.last().astype(str)
ind=last.map(dict(zip(info.Symbol,info.Industry))).reindex(ret.columns)

# theoretical return: rolling regression on market and industry peers, past data only
psum={}; pcnt={}
r0=ret.where(uni)
for name,g in ind.dropna().groupby(ind.dropna()):
    psum[name]=r0[g.index].sum(axis=1); pcnt[name]=r0[g.index].count(axis=1)
def roll(a): 
    c=np.concatenate([np.zeros((1,)+a.shape[1:]),np.cumsum(a,axis=0)])
    out=np.full(a.shape,np.nan); out[W:]=c[W:-1]-c[:-W-1]; return out   # sums over t-W..t-1
gap=np.full(ret.shape,np.nan); expret=gap.copy()
m=mkt.to_numpy()
for j,s in enumerate(ret.columns):
    y=ret[s].to_numpy(); X=[np.ones(len(y)),m]; n=ind[s]
    if isinstance(n,str):
        own=r0[s]; k=pcnt[n]-own.notna()
        if k.median()>=4: X.append(((psum[n]-own.fillna(0))/k.where(k>0)).to_numpy())
    X=np.column_stack(X); ok=np.isfinite(X).all(1)&np.isfinite(y)
    Xz=np.where(ok[:,None],X,0); yz=np.where(ok,y,0)
    XX=roll(Xz[:,:,None]*Xz[:,None,:]); Xy=roll(Xz*yz[:,None]); yy=roll(yz*yz); cnt=roll(ok.astype(float))
    good=np.flatnonzero((cnt>=W*0.8)&ok)
    if not len(good): continue
    b=np.linalg.solve(XX[good],Xy[good][...,None])[...,0]
    var=(yy[good]-(b*Xy[good]).sum(1))/(cnt[good]-X.shape[1])
    e=(X[good]*b).sum(1); expret[good,j]=e
    gap[good,j]=(y[good]-e)/np.sqrt(np.maximum(var,1e-10))
gap=pd.DataFrame(gap,dates,ret.columns)

lr=np.log1p(ret); lv=np.log(vol.where(vol>0))
s=lambda n:lr.rolling(n,min_periods=int(n*.8)).sum()
price=lr.fillna(0).cumsum()
feats={'ret_1d':ret,'mom_5d':s(5),'mom_20d':s(20),'mom_60d':s(60),
 'dist_ma20':price-price.rolling(20).mean(),'dist_high60':price-price.rolling(60).max(),
 'vol_20d':ret.rolling(20,min_periods=16).std(),
 'vol_change':ret.rolling(5,min_periods=4).std()/ret.rolling(60,min_periods=48).std(),
 'volume_surge':lv-lv.rolling(20,min_periods=16).mean(),
 'volume_trend':lv.rolling(5,min_periods=4).mean()-lv.rolling(60,min_periods=48).mean(),
 'gap_1d':gap,'gap_5d':gap.rolling(5,min_periods=4).sum()}
fwd=lr.rolling(H,min_periods=H).sum().shift(-(H+1))       # enter at close t+1

def run(mask,label):
    fw=fwd.where(mask)
    rel=fw.sub(fw.mean(axis=1),axis=0)
    for n,g in ind.dropna().groupby(ind.dropna()):
        c=list(g.index); gm=fw[c].mean(axis=1).where(fw[c].count(axis=1)>=5)
        rel[c]=fw[c].sub(gm.fillna(fw.mean(axis=1)),axis=0)
    R={k:(v.where(mask).rank(axis=1,pct=True)-0.5).astype('float32') for k,v in feats.items()}
    Y=rel.rank(axis=1)
    IC={k:v.where(Y.notna()).rank(axis=1).corrwith(Y.where(v.notna()),axis=1) for k,v in R.items()}
    score=pd.DataFrame(np.nan,dates,ret.columns); picks={}
    for yr in range(2015,2027):
        tr=dates[(dates.year>=yr-4)&(dates.year<yr)][:-(H+2)]; te=dates[dates.year==yr]
        T={k:(lambda x:(x.mean()/x.std()*np.sqrt(len(x)),x.mean()))(IC[k].loc[tr].iloc[::H].dropna()) for k in R}
        kept={}
        samp=tr[::20]
        for k in sorted(T,key=lambda k:-abs(T[k][0])):
            if abs(T[k][0])<=2: break
            a=R[k].loc[samp].stack()
            if all(abs(a.corr(R[q].loc[samp].stack()))<0.7 for q in kept): kept[k]=np.sign(T[k][1])
        picks[yr]=kept
        if kept: score.loc[te]=sum(R[k].loc[te].fillna(0)*v for k,v in kept.items()).where(mask.loc[te])
    pct=score.rank(axis=1,pct=True,method='first')
    L=(pct>0.9).astype(float); S=(pct<=0.1).astype(float); A=mask.astype(float).where(score.notna(),0)
    norm=lambda w:w.div(w.sum(axis=1).replace(0,np.nan),axis=0).fillna(0)
    hold=lambda w:w.rolling(H,min_periods=1).mean().shift(2).fillna(0)
    ls=hold(0.5*(norm(L)-norm(S))); lo=hold(norm(L)); bench=hold(norm(A))
    rz=ret.fillna(0); te=dates[dates.year>=2015]
    out={}
    for name,w in [('long_short',ls),('long_minus_universe',lo-bench)]:
        g=(w*rz).sum(axis=1).loc[te]; to=w.diff().abs().sum(axis=1).loc[te]
        out[name]=(g,to)
    ic=score.rank(axis=1).corrwith(Y.where(score.notna()),axis=1).loc[te]
    print(f'\n=== {label} ===')
    tab=[]
    for yr in range(2015,2027):
        k=te.year==yr; row={'year':yr,'IC':ic[k].mean(),'n_signals':len(picks[yr])}
        for name,(g,to) in out.items():
            row[name+'_gross']=g[k].sum(); row[name+'_net25']=(g-to*0.0025)[k].sum()
        tab.append(row)
    tab=pd.DataFrame(tab); print(tab.to_string(index=False,float_format='%.3f')); tab.to_csv(f'output/results_{label}.csv',index=False)
    x=ic.iloc[::H].dropna(); print('mean IC',round(x.mean(),4),'t',round(x.mean()/x.std()*np.sqrt(len(x)),2))
    for name,(g,to) in out.items():
        for c in (0,0.001,0.0025):
            n=g-to*c; print(f'{name} cost {c:.2%}: yearly {n.mean()*252:+.1%} Sharpe {n.mean()/n.std()*np.sqrt(252):.2f}')
        print('  yearly turnover (x capital):',round(to.mean()*252,1))
    print('signal use:',pd.Series([k for v in picks.values() for k in v]).value_counts().to_dict())
    print('2026 picks:',{k:int(v) for k,v in picks[2026].items()})
    # does the theoretical gap work on its own?
    for g in ('gap_1d','gap_5d'):
        z=IC[g].loc[te].iloc[::H].dropna(); print(g,'IC',round(z.mean(),4),'t',round(z.mean()/z.std()*np.sqrt(len(z)),2))

run(uni,'top500'); run(rank200,'top200')
d=dates[-1]; j=len(dates)-1
prev=close.iloc[j-1]
o=pd.DataFrame({'symbol':last.reindex(ret.columns),'industry':ind,'close':close.iloc[j],
 'theoretical':prev*(1+pd.Series(expret[j],ret.columns)),'gap_z':gap.iloc[j]})[uni.iloc[j]].dropna(subset=['theoretical','close'])
o.sort_values('gap_z').to_csv('output/theoretical_prices.csv',index=False)
print('\ntheoretical prices',len(o),d.date())
