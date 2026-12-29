exec(open('ml_test.py').read().split("for name,z in pred.items():")[0])
import glob
s=pd.DataFrame(pred['boosted_trees'],dates,ret.columns)
def rankpct(x): return x.rank(axis=1,pct=True).to_numpy()
def inv(p): return 1-p+1/np.maximum(np.sum(~np.isnan(p),1),1)[:,None]
pct=rankpct(s); L=book(pct); S=book(inv(pct)); W_=0.5*(L-S)
m=mkt.loc[te].fillna(0)
def stats(w,label,start=None,c=0.001):
    g=(w*rz).sum(axis=1).loc[te]; to=w.diff().abs().sum(axis=1).loc[te]; n=g-to*c
    if start: n=n[n.index>=start]
    eq=(1+n).cumprod(); dd=eq/eq.cummax().clip(lower=1)-1; mo=(1+n).resample('ME').prod()-1; yr=(1+n).resample('YE').prod()-1
    under=(dd<0).astype(int); longest=under.groupby((under==0).cumsum()).sum().max()
    cagr=eq.iloc[-1]**(252/len(n))-1; mm=m.loc[n.index]
    d={'total %':(eq.iloc[-1]-1)*100,'CAGR %':cagr*100,'vol %':n.std()*252**.5*100,'Sharpe (rf=0)':n.mean()/n.std()*252**.5,
    'Sortino':n.mean()/np.sqrt((n.clip(upper=0)**2).mean())*252**.5,'max DD %':dd.min()*100,'max DD date':str(dd.idxmin().date()),'longest DD days':int(longest),
    'DD now %':dd.iloc[-1]*100,'Calmar':cagr/abs(dd.min()),'win days %':(n>0).mean()*100,'win months %':(mo>0).mean()*100,'win years':f'{(yr>0).sum()}/{len(yr)}',
    'profit factor':n[n>0].sum()/-n[n<0].sum(),'best day %':n.max()*100,'worst day %':n.min()*100,'best month %':mo.max()*100,'worst month %':mo.min()*100,
    'VaR95 day %':n.quantile(.05)*100,'CVaR95 day %':n[n<=n.quantile(.05)].mean()*100,'skew':n.skew(),'excess kurtosis':n.kurt(),
    'beta':n.cov(mm)/mm.var(),'corr Nifty500':n.corr(mm),'turnover x/yr':to.loc[n.index].mean()*252}
    print('\n##',label); [print(f' {k}: {v:.2f}' if isinstance(v,float) else f' {k}: {v}') for k,v in d.items()]
stats(W_,'all 2015-26, 10bp'); stats(W_,'2023-26, 10bp','2023-01-01')
# per trade: one staggered book per offset
rv=rz.to_numpy(); i0=len(dates)-len(te)
for side,x,sg in [('long',pct,1),('short',inv(pct),-1)]:
    tr=[];hd=[]
    for off in range(H):
        held=np.zeros(x.shape[1],bool); cum=np.ones(x.shape[1]); age=np.zeros(x.shape[1])
        for t in range(i0+off,len(x)-2,H):
            v=x[t]; new=(v>0.9)|(held&(v>0.7))
            out=held&~new
            tr+=list(sg*(cum[out]-1)-0.002); hd+=list(age[out])
            cum[~new|~held]=1; age[~new|~held]=0
            seg=rv[t+2:t+2+H]; cum[new]*=np.prod(1+seg[:,new],axis=0); age[new]+=len(seg); held=new
    a=np.array(tr)
    print(f'\n## {side} trades: n={len(a)} win {np.mean(a>0)*100:.1f}% avg {a.mean()*100:+.2f}% median {np.median(a)*100:+.2f}% avg win {a[a>0].mean()*100:.2f}% avg loss {a[a<0].mean()*100:.2f}% profit factor {a[a>0].sum()/-a[a<0].sum():.2f} hold days {np.mean(hd):.0f}')
A=uni.astype(float).where(s.notna(),0); bench=A.div(A.sum(axis=1).replace(0,np.nan),axis=0).fillna(0).shift(2).fillna(0)
stats(L-bench,'long leg minus universe'); stats(bench-S,'universe minus short leg')
# futures-eligible only, both sides
d=pd.concat([pd.read_parquet(f,columns=['date','type','sym']) for f in glob.glob('fo/*.parquet')])
d=d[d.type.isin(['FUTSTK','STF'])].drop_duplicates(['date','sym']).reset_index(drop=True)
E=pd.crosstab(d.date,d['sym'])>0
E=E.rename(columns={v:k for k,v in last.items()}); E=E.loc[:,~E.columns.duplicated()].reindex(index=dates,columns=ret.columns,fill_value=False).astype(bool)
pf=rankpct(s.where(E)); Wf=0.5*(book(pf)-book(inv(pf)))
print('\nfutures names per day',int(E.loc['2022':].sum(axis=1).median()))
for c in (0.0005,0.001,0.0025): stats(Wf,f'futures stocks only 2022-26, cost {c:.2%} (cash returns)','2022-02-01',c)
