import numpy as np, pandas as pd, glob
s=open('derivatives_engine.py').read(); a=s.index("R=0.065")
d=pd.concat([pd.read_parquet(f) for f in glob.glob('fo/*.parquet')])
d['fut']=d.type.isin(['FUTSTK','FUTIDX','STF','IDF'])
exec(s[a:s.index("o=o.dropna(subset=['fitiv'])")])
o[['date','expiry','strike','cp','F','close','T','k','iv','vol']].to_parquet('clean/opt.parquet')
import numpy as np, pandas as pd, time
from scipy.optimize import least_squares
R=0.065
o=pd.read_parquet('clean/opt.parquet'); o=o[(o['T']>=5/365)&(o.k.abs()<0.45)]
x,w=np.polynomial.legendre.leggauss(96); U=(x+1)*100; WU=w*100          # integrate 0..200
def price_fwd(p,lnFK,T):
    """undiscounted call / F, Heston (Lewis formula)"""
    v0,kap,th,xi,rho=p
    u=U[None,:]-0.5j; Tm=T[:,None]
    b=kap-rho*xi*1j*u; d=np.sqrt(b*b+xi*xi*(u*u+1j*u)); g=(b-d)/(b+d); e=np.exp(-d*Tm)
    C=kap*th/xi**2*((b-d)*Tm-2*np.log((1-g*e)/(1-g))); D=(b-d)/xi**2*(1-e)/(1-g*e)
    phi=np.exp(C+D*v0)
    I=((np.exp(1j*U[None,:]*lnFK[:,None])*phi).real/(U**2+0.25))@WU
    return 1-np.exp(-lnFK/2)*I/np.pi
def arrays(g):
    F,K,T=g.F.to_numpy(float),g.strike.to_numpy(float),g['T'].to_numpy(float); call=(g.cp=='CE').to_numpy()
    iv=g.iv.to_numpy(float); d1=(np.log(F/K)+iv*iv*T/2)/(iv*np.sqrt(T))
    vega=F*np.exp(-R*T)*np.sqrt(T)*np.exp(-d1*d1/2)/np.sqrt(2*np.pi)
    return F,K,T,call,g.close.to_numpy(float),np.maximum(vega,F*0.01*np.sqrt(T))
def err(p,a):          # price error divided by vega = approximate IV error
    F,K,T,call,P,vega=a
    c=price_fwd(p,np.log(F/K),T)*F
    m=np.exp(-R*T)*np.where(call,c,c-(F-K))
    return (m-P)/vega
def quad(g):
    out={}
    for e,h in g.groupby('expiry'):
        if len(h)>=8: out[e]=np.polyfit(h.k,h.iv,2,w=np.sqrt(np.sqrt(h.vol)))
    return out
days=sorted(o.date.unique()); by={d:g for d,g in o.groupby('date')}
res=[]; p0=np.array([0.025,3,0.03,0.6,-0.5]); t0=time.time()
for i in range(0,len(days)-1,5):
    if time.time()-t0>260: break
    g,n=by[days[i]],by[days[i+1]]
    q=quad(g); g=g[g.expiry.isin(q)]; n=n[n.expiry.isin(q)&(n['T']>=5/365)]
    if len(g)<20 or len(n)<20: continue
    a=arrays(g)
    s=least_squares(err,p0,args=(a,),bounds=([0.002,0.1,0.002,0.05,-0.99],[0.5,15,0.3,3,0.5]),loss='soft_l1',f_scale=0.01,max_nfev=40)
    p0=s.x
    ei,en=err(s.x,a),err(s.x,arrays(n))
    qi=np.concatenate([np.polyval(q[e],h.k)-h.iv for e,h in g.groupby('expiry')])
    qn=np.concatenate([np.polyval(q[e],h.k)-h.iv for e,h in n.groupby('expiry')])
    med=lambda z:np.nanmedian(np.abs(z))*100
    res.append((days[i],med(ei),med(qi),med(en),med(qn),*s.x))
r=pd.DataFrame(res,columns=['date','h_fit','q_fit','h_next','q_next','v0','kappa','theta','xi','rho'])
r.to_csv('output/heston_results.csv',index=False)
print('dates',len(r),r.date.min().date(),r.date.max().date())
print(r[['h_fit','q_fit','h_next','q_next']].median().round(3).to_string())
print('share of dates Heston beats quadratic next day',round((r.h_next<r.q_next).mean(),2))
print(r[['v0','kappa','theta','xi','rho']].median().round(3).to_string())
