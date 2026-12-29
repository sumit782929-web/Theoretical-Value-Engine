import pandas as pd, numpy as np, glob, re
from math import sqrt
U='data/'
d=pd.concat([pd.read_parquet(f) for f in glob.glob('fo/*.parquet')])
d['fut']=d.type.isin(['FUTSTK','FUTIDX','STF','IDF'])
d['stockfut']=d.type.isin(['FUTSTK','STF'])
# ---- stock futures: fair value = spot grown at the market-implied carry, less dividends
f=d[d.stockfut&(d.vol>0)].drop_duplicates(['date','sym','expiry'])
p=pd.read_parquet('clean/prices.parquet',columns=['date','symbol','close'])
p=p[p.date>='2021-12-01'].drop_duplicates(['date','symbol']).rename(columns={'symbol':'sym','close':'spot'})
f=f.merge(p,on=['date','sym']); f['T']=(f.expiry-f.date).dt.days/365; f=f[f['T']>0]
ca=pd.read_csv(U+'CF-CA-equities-01-01-2010-to-24-12-2026.csv'); ca.columns=[c.strip() for c in ca.columns]
ca['ex']=pd.to_datetime(ca['EX-DATE'],format='%d-%b-%Y')
ca=ca[ca.PURPOSE.str.contains('div',case=False)].drop_duplicates(['SYMBOL','ex','PURPOSE'])
ca['amt']=ca.PURPOSE.map(lambda t:sum(float(x) for x in re.findall(r'R[se]\.?\s*-?\s*(\d+(?:\.\d+)?)',t[t.lower().find('div'):],re.I)))
divs={s:list(zip(g.ex,g.amt)) for s,g in ca.groupby(ca.SYMBOL.str.strip())}
f['div']=[sum(a for x,a in divs.get(s,[]) if t<x<=e) for s,t,e in zip(f.sym,f.date,f.expiry)]
f['carry']=np.log((f.settle+f['div'])/f.spot)/f['T']
r=f[(f['div']==0)&(f['T']>10/365)&(f.carry.abs()<0.5)].groupby('date').carry.median()
f['r']=f.date.map(r); f['theo']=f.spot*np.exp(f.r*f['T'])-f['div']; f['gap']=f.settle/f.theo-1
f=f[f.gap.abs()<0.1].sort_values(['sym','expiry','date'])
g=f.groupby(['sym','expiry']); f['g1']=g.gap.shift(-1); f['g6']=g.gap.shift(-6)
print('STOCK FUTURES rows',len(f),f.date.min().date(),f.date.max().date())
print('median |gap| %.3f%%; share over 0.3%%: %.1f%%; over 0.5%%: %.1f%%'%(f.gap.abs().median()*100,(f.gap.abs()>.003).mean()*100,(f.gap.abs()>.005).mean()*100))
for th in (0.003,0.005,0.01):
    x=f[(f.gap.abs()>th)].dropna(subset=['g1','g6']); gain=-(np.sign(x.gap)*(x.g6-x.g1))
    print(f'  signal |gap|>{th:.1%}: n={len(x)} avg convergence entering next day, 5 days: {gain.mean():+.3%}')
last=f[f.date==f.date.max()]
last[['date','sym','expiry','spot','settle','theo','gap','div']].sort_values('gap').to_csv('output/futures_theoretical.csv',index=False)

# ---- Nifty options: Black-76 on the parity-implied forward with a fitted volatility curve
R=0.065
o=d[(~d.fut)&(d.sym=='NIFTY')&(d.vol>=100)&(d.close>1)].drop_duplicates(['date','expiry','strike','cp']).copy()
o['T']=(o.expiry-o.date).dt.days/365; o=o[(o['T']>=2/365)&(o['T']<=120/365)]
def N(x):
    t=1/(1+0.2316419*np.abs(x)); q=np.exp(-x*x/2)/np.sqrt(2*np.pi)*t*(0.31938153+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))))
    return np.where(x>0,1-q,q)
def black(F,K,T,v,call):
    d1=(np.log(F/K)+v*v*T/2)/(v*np.sqrt(T)); d2=d1-v*np.sqrt(T)
    return np.exp(-R*T)*np.where(call,F*N(d1)-K*N(d2),K*N(-d2)-F*N(-d1))
w=o.pivot_table(index=['date','expiry','strike'],columns='cp',values='close').dropna().reset_index()
w['diff']=w.CE-w.PE
w=w.loc[w.groupby(['date','expiry'])['diff'].apply(lambda s:s.abs().idxmin()).values]
w['F']=w.strike+w['diff']*np.exp(R*(w.expiry-w.date).dt.days/365)
o=o.merge(w[['date','expiry','F']],on=['date','expiry'])
o['k']=np.log(o.strike/o.F)/np.sqrt(o['T'])
o=o[((o.cp=='CE')&(o.strike>=o.F))|((o.cp=='PE')&(o.strike<o.F))]; o=o[o.k.abs()<0.6]
call=(o.cp=='CE').to_numpy(); F,K,T,P=[o[c].to_numpy(float) for c in ('F','strike','T','close')]
lo=np.full(len(o),0.01); hi=np.full(len(o),2.0)
for _ in range(40):
    m=(lo+hi)/2; up=black(F,K,T,m,call)<P; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
o['iv']=m; o=o[(o.iv>0.03)&(o.iv<1.5)]
def fit(g):
    if len(g)<8: return pd.Series(np.nan,index=g.index)
    c=np.polyfit(g.k,g.iv,2,w=np.sqrt(np.sqrt(g.vol))); return pd.Series(np.polyval(c,g.k),index=g.index)
o['fitiv']=pd.concat([fit(g) for _,g in o.groupby(['date','expiry'])])
o=o.dropna(subset=['fitiv']); o['res']=o.iv-o.fitiv
o['theo']=black(o.F.to_numpy(),o.strike.to_numpy(),o['T'].to_numpy(),o.fitiv.clip(lower=0.03).to_numpy(),(o.cp=='CE').to_numpy())
o=o.sort_values(['expiry','strike','cp','date']); g=o.groupby(['expiry','strike','cp']); o['res1']=g.res.shift(-1); o['res2']=g.res.shift(-2)
print('\nNIFTY OPTIONS rows',len(o),o.date.min().date(),o.date.max().date())
print('median |IV gap| %.2f vol points; median |price gap| %.2f%%'%(o.res.abs().median()*100,((o.close/o.theo-1).abs().median())*100))
x=o.dropna(subset=['res1','res2']); print('gap persistence next day (corr)',round(x.res.corr(x.res1),2))
for th in (0.005,0.01):
    y=x[x.res.abs()>th]; a=-(np.sign(y.res)*(y.res1-y.res)).mean(); b=-(np.sign(y.res)*(y.res2-y.res1)).mean()
    print(f'  |gap|>{th*100} pts n={len(y)} narrowing same-price entry {a*100:.2f} pts; entering next day {b*100:.2f} pts')
o[o.date==o.date.max()][['date','expiry','strike','cp','F','close','theo','iv','fitiv','vol']].to_csv('output/nifty_options_theoretical.csv',index=False)
print('latest',o.date.max().date())
