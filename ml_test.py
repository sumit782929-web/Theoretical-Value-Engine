import numpy as np, pandas as pd
src=open('walkforward_engine.py').read()
exec(src[:src.index("def run(mask")].replace("W=120; H=5","W=120; H=20"))
from sklearn.ensemble import HistGradientBoostingRegressor as GB
from sklearn.linear_model import Ridge
fw=fwd.where(uni); rel=fw.sub(fw.mean(axis=1),axis=0)
for n,g in ind.dropna().groupby(ind.dropna()):
    c=list(g.index); gm=fw[c].mean(axis=1).where(fw[c].count(axis=1)>=5); rel[c]=fw[c].sub(gm.fillna(fw.mean(axis=1)),axis=0)
Y=(rel.rank(axis=1,pct=True)-0.5).to_numpy('float32'); M=uni.to_numpy()
X=np.stack([(v.where(uni).rank(axis=1,pct=True)-0.5).to_numpy('float32') for v in feats.values()],axis=2)
pred={'ridge':np.full(Y.shape,np.nan),'boosted_trees':np.full(Y.shape,np.nan)}
for yr in range(2015,2027):
    tr=np.flatnonzero((dates.year>=yr-4)&(dates.year<yr))[:-(H+2)][::5]; te_=np.flatnonzero(dates.year==yr)
    m=M[tr]&np.isfinite(Y[tr]); A=np.nan_to_num(X[tr][m]); b=Y[tr][m]
    mt=M[te_]; B=np.nan_to_num(X[te_][mt])
    for name,mod in [('ridge',Ridge(alpha=100)),('boosted_trees',GB(max_depth=3,learning_rate=0.03,max_iter=150,min_samples_leaf=2000,early_stopping=False,random_state=0))]:
        z=pred[name][te_]; z[mt]=mod.fit(A,b).predict(B); pred[name][te_]=z
te=dates[dates.year>=2015]; i0=len(dates)-len(te); rz=ret.fillna(0)
def book(x):
    W_=np.zeros(x.shape,dtype='float32')
    for off in range(H):
        held=np.zeros(x.shape[1],bool); w=np.zeros(x.shape[1])
        for t in range(i0+off,len(x)):
            if (t-i0-off)%H==0:
                v=x[t]; held=(v>0.9)|(held&(v>0.7)); w=held/max(held.sum(),1)
            W_[t]+=w/H
    return pd.DataFrame(W_,dates,ret.columns).shift(2).fillna(0)
for name,z in pred.items():
    s=pd.DataFrame(z,dates,ret.columns); pct=s.rank(axis=1,pct=True).to_numpy()
    w=0.5*(book(pct)-book(1-pct+1/np.maximum(np.sum(~np.isnan(pct),1),1)[:,None]))
    ic=s.rank(axis=1).corrwith(rel.where(s.notna()).rank(axis=1),axis=1).loc[te].iloc[::H].dropna()
    g=(w*rz).sum(axis=1).loc[te]; to=w.diff().abs().sum(axis=1).loc[te]
    print(f'\n{name}: IC {ic.mean():.4f} t {ic.mean()/ic.std()*np.sqrt(len(ic)):.2f} turnover {to.mean()*252:.1f}')
    for c in (0,0.001,0.0025):
        n=g-to*c; y=n.groupby(n.index.year).sum(); r=n[n.index.year>=2023]
        print(f' cost {c:.2%}: yearly {n.mean()*252:+.2%} Sharpe {n.mean()/n.std()*np.sqrt(252):.2f} 2023-26 {r.mean()*252:+.2%} ex-best2 {y.drop(y.nlargest(2).index).mean():+.2%} years+ {(y>0).sum()}/12')
        if c==0.001: print(' ',{int(k):round(float(v),3) for k,v in y.items()})
