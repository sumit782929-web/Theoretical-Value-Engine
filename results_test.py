import pandas as pd, numpy as np, openpyxl, json
U='data/'; H=20
wb=openpyxl.load_workbook(U+'NIFTY500_COMPLETE_FINANCIAL_DATABASE.xlsx',read_only=True)
def sheet(n):
    it=wb[n].iter_rows(values_only=True); h=next(it); return h,it
h,it=sheet('Filing_Map'); first={}
for r in it:
    j=json.loads(r[4]); b=j.get('broadcast_iso') or j.get('dissemination_iso'); pe=j.get('period_end')
    if b and pe:
        k=(r[3],pd.Timestamp(pe),j.get('statement_basis')); b=pd.Timestamp(b)
        if k not in first or b<first[k]: first[k]=b
h,it=sheet('Final_Database_V5')
use=['company_symbol','quarter_end','reporting_basis','RevenueFromOperations','ProfitLossForPeriod','BasicEarningsLossPerShareFromContinuingOperations','latest_filing_timestamp']
f=pd.DataFrame([[r[h.index(c)] for c in use] for r in it],columns=['sym','qe','basis','rev','pat','eps','latest'])
f['known']=[first.get((a,pd.Timestamp(b),c)) for a,b,c in zip(f.sym,f.qe,f.basis)]
f['known']=pd.to_datetime(f.known).fillna(pd.to_datetime(f.latest))
print('quarters',len(f),'with announcement time',f.known.notna().sum())
n=f.groupby(['sym','basis']).size().unstack(fill_value=0)
pref={s:('Consolidated' if r.get('Consolidated',0)>=8 else 'Standalone') for s,r in n.iterrows()}
f=f[(f.basis==f.sym.map(pref))&f.known.notna()].copy()
f['q']=pd.PeriodIndex(f.qe,freq='Q')
rows=[]
for s,g in f.groupby('sym'):
    g=g.drop_duplicates('q').set_index('q').sort_index()
    g=g.reindex(pd.period_range(g.index.min(),g.index.max(),freq='Q'))
    pat,rev=g.pat.astype(float),g.rev.astype(float)
    d=pat-pat.shift(4)
    g['pat_yoy']=(d/pat.shift(4).abs()).clip(-3,3); g['rev_yoy']=(rev/rev.shift(4).abs()-1).clip(-1,3)
    g['surprise']=((d-d.shift().rolling(8,min_periods=4).mean())/d.shift().rolling(8,min_periods=4).std()).clip(-5,5)
    g['ttm']=pat.rolling(4).sum()
    g['shares']=(pat/g.eps.astype(float).where(g.eps.astype(float).abs()>0.5)).where(lambda x:x>0)
    g['shares']=g.shares.rolling(4,min_periods=1).median()
    rows.append(g.dropna(subset=['known']).assign(sym=s))
f=pd.concat(rows)

p=pd.read_parquet('clean/prices.parquet',columns=['date','id','symbol','ret','close','turnover'])
p['year']=p.date.dt.year
med=p.groupby(['year','id']).turnover.median(); top={y+1:med[y].nlargest(500).index for y in med.index.levels[0]}
info=pd.read_csv(U+'ind_nifty500list.csv')
p=p[p.symbol.isin(set(info.Symbol))&(p.year>=2017)]
symid=p.drop_duplicates('symbol',keep='last').set_index('symbol').id
p=p.drop_duplicates(['date','id'])
piv=lambda c:p.pivot(index='date',columns='id',values=c)
ret,raw=piv('ret'),piv('close'); dates=ret.index; cols=ret.columns
last=p.sort_values('date').groupby('id').symbol.last()
ind=last.map(dict(zip(info.Symbol,info.Industry))).reindex(cols)
uni=pd.DataFrame(False,index=dates,columns=cols)
for y,v in top.items():
    m=dates.year==y
    if m.any(): uni.loc[m,v.intersection(cols)]=True
ix=pd.read_csv('clean/nifty500_index.csv',parse_dates=['date']).set_index('date').close
mkt=ix.reindex(dates).ffill().pct_change(fill_method=None)
ar=ret.sub(mkt,axis=0); lr=np.log1p(ret); adj=np.exp(lr.fillna(0).cumsum())

names=['pat_yoy','rev_yoy','surprise','reaction','yield']
M={k:np.full(ret.shape,np.nan) for k in names}
for r in f.sort_values('known').itertuples():
    i=symid.get(r.sym)
    if i is None or i not in cols: continue
    j=cols.get_loc(i)
    d0=dates.searchsorted(r.known.normalize()+pd.Timedelta(days=0 if r.known.hour<15 else 1))
    k=d0+1                                   # usable at this close
    if k>=len(dates) or (dates[d0]-r.known.normalize()).days>7: continue
    end=min(k+100,len(dates))
    for name,v in [('pat_yoy',r.pat_yoy),('rev_yoy',r.rev_yoy),('surprise',r.surprise),('reaction',np.nansum(ar.iloc[d0:k+1,j]))]:
        M[name][k:end,j]=v
    a=adj.iloc[:,j].to_numpy(); px=raw.iat[k,j]
    if r.shares==r.shares and r.ttm==r.ttm and px==px:
        M['yield'][k:end,j]=r.ttm/(r.shares*px*a[k:end]/a[k])
F={k:pd.DataFrame(v,dates,cols).where(uni) for k,v in M.items()}
def neutral(x):
    out=x.rank(axis=1,pct=True)-0.5
    for n,g in ind.groupby(ind):
        c=list(g.index); out[c]=out[c].sub(out[c].mean(axis=1),axis=0)
    return out
R={k:neutral(v) for k,v in F.items()}
cnt=sum(v.notna().astype(int) for v in R.values())
score=(sum(v.fillna(0) for v in R.values())/cnt).where(cnt>=3)     # equal weights, signs fixed as positive
fwd=lr.rolling(H,min_periods=H).sum().shift(-(H+1))
start=pd.Timestamp('2019-01-01'); te=dates[dates>=start]; i0=len(dates)-len(te)
def icstat(s):
    x=s.where(fwd.notna()).rank(axis=1).corrwith(fwd.where(s.notna()).rank(axis=1),axis=1).loc[te].iloc[::H].dropna()
    return round(x.mean(),4),round(x.mean()/x.std()*np.sqrt(len(x)),2)
for k,v in R.items(): print(k,'IC,t',icstat(v))
print('combined IC,t',icstat(score))
pct=score.rank(axis=1,pct=True).to_numpy()
def book(x):
    W=np.zeros(x.shape)
    for off in range(H):
        held=np.zeros(x.shape[1],bool); w=held*0.0
        for t in range(i0+off,len(x)):
            if (t-i0-off)%H==0:
                v=x[t]; held=(v>0.9)|(held&(v>0.7)); w=held/max(held.sum(),1)
            W[t]+=w/H
    return pd.DataFrame(W,dates,cols).shift(2).fillna(0)
lo=book(pct); sh=book(1-pct+1/np.maximum(np.sum(~np.isnan(pct),1),1)[:,None])
A=uni.astype(float).where(score.notna(),0); bench=A.div(A.sum(axis=1).replace(0,np.nan),axis=0).fillna(0).shift(2).fillna(0)
tab=pd.DataFrame()
for name,w in [('long_short',0.5*(lo-sh)),('long_minus_universe',lo-bench)]:
    g=(w*ret.fillna(0)).sum(axis=1).loc[te]; to=w.diff().abs().sum(axis=1).loc[te]
    print(name,'turnover/yr',round(to.mean()*252,1))
    for c in (0,0.001,0.0025):
        x=g-to*c; y=x.groupby(x.index.year).sum(); r=x[x.index.year>=2023]
        print(f'  cost {c:.2%}: yearly {x.mean()*252:+.2%} Sharpe {x.mean()/x.std()*np.sqrt(252):.2f} 2023-26 {r.mean()*252:+.2%} ex-best2 {y.drop(y.nlargest(2).index).mean():+.2%} years+ {(y>0).sum()}/{len(y)}')
        if c==0.001: tab[name]=y
print(tab.round(3).to_string()); tab.to_csv('output/results_quarterly.csv')
z=pd.DataFrame({'symbol':last,'industry':ind,'score':score.iloc[-1],**{k:F[k].iloc[-1] for k in names}}).dropna(subset=['score'])
z.sort_values('score',ascending=False).to_csv('output/fundamental_ranks.csv',index=False); print('ranked',len(z))
