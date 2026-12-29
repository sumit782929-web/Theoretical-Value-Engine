import pandas as pd, numpy as np, glob, re
U='data/'
cols=['date','symbol','series','isin','close','volume','turnover']
raw=pd.concat([pd.read_csv(f,usecols=cols,low_memory=False) for f in sorted(glob.glob(U+'nse_raw_part*.csv'))])
new=pd.read_csv(U+'NSE_Bhavcopy_Oct_Dec_2026.csv',usecols=['TradDt','TckrSymb','SctySrs','ISIN','ClsPric','TtlTradgVol','TtlTrfVal'],low_memory=False)
new.columns=[{'TradDt':'date','TckrSymb':'symbol','SctySrs':'series','ISIN':'isin','ClsPric':'close','TtlTradgVol':'volume','TtlTrfVal':'turnover'}[c] for c in new.columns]
for d in (raw,new): d['date']=pd.to_datetime(d.date)
keep=['EQ','BE','BZ']; raw=raw[raw.series.isin(keep)]; new=new[new.series.isin(keep)]
m=raw.merge(new,on=['date','symbol','series'],suffixes=('','_n'))
print('overlap rows',len(m),'close mismatches',int(((m.close-m.close_n).abs()>0.01).sum()))
p=pd.concat([raw,new[new.date>raw.date.max()]])[cols]
p=p.sort_values('turnover').drop_duplicates(['date','symbol'],keep='last')

# link renamed symbols that share an ISIN
par={}
def find(x):
    while par.setdefault(x,x)!=x: par[x]=par[par[x]]; x=par[x]
    return x
for _,g in p.dropna(subset=['isin']).groupby('isin').symbol.unique().items():
    for s in g[1:]: par[find(s)]=find(g[0])
ids={s:find(s) for s in p.symbol.unique()}; p['id']=p.symbol.map(ids)
p=p.sort_values(['id','date','turnover']).drop_duplicates(['id','date'],keep='last').reset_index(drop=True)

ca=pd.read_csv(U+'CF-CA-equities-01-01-2010-to-24-12-2026.csv'); ca.columns=[c.strip() for c in ca.columns]
ca['ex']=pd.to_datetime(ca['EX-DATE'],format='%d-%b-%Y')
ca['symbol']=ca.SYMBOL.str.strip(); ca=ca.drop_duplicates(['symbol','ex','PURPOSE'])
ev={}   # (id, ex) -> list of (kind, data)
for r in ca.itertuples():
    t=r.PURPOSE.lower(); key=(ids.get(r.symbol),r.ex); out=[]
    if key[0] is None: continue
    s=re.search(r'split|splt|sub.?div|consolidat',t)
    if s:
        x=re.search(r'r[se]\.?\s*(\d+(?:\.\d+)?).*?to\s*r[se]\.?\s*(\d+(?:\.\d+)?)',t[s.start():])
        out.append(('f',float(x[2])/float(x[1]),'split') if x and float(x[1])>0 else ('unknown',None))
    if 'bonus' in t:
        x=re.search(r'bonus\D{0,20}?(\d+)\s*:\s*(\d+)',t)
        ok=x and not re.search(r'pref|debent|ncrps|ncd',t)
        out.append(('f',int(x[2])/(int(x[1])+int(x[2])),'bonus') if ok else ('unknown',None))
    if 'rights' in t:
        x=re.search(r'rights\D{0,20}?(\d+)\s*:\s*(\d+)(?:.*?prem\D{0,12}?(\d+(?:\.\d+)?))?',t)
        if x:
            fv=pd.to_numeric(r[5],errors='coerce')
            out.append(('r',(int(x[1]),int(x[2]),float(x[3] or 0)+(0 if pd.isna(fv) else fv))))
        else: out.append(('unknown',None))
    if re.search(r'demerg|arrangement|capital red|reduction of capital',t): out.append(('unknown',None))
    for o in out:
        if o not in ev.setdefault(key,[]): ev[key].append(o)

g=p.groupby('id'); p['prev']=g.close.shift(); p['pdate']=g.date.shift()
p['factor']=1.0; p['flag']=''
idx={k:(v.index.to_numpy(),v.date.to_numpy()) for k,v in p[['id','date']].groupby('id')}
for (i,ex),items in ev.items():
    rows,dates=idx[i]; j=np.searchsorted(dates,np.datetime64(ex))
    if j==0 or j>=len(rows): continue
    n=rows[j]
    for kind,v,*_ in items:
        if kind=='f': p.at[n,'factor']*=v
        elif kind=='r':
            a,b,price=v; c=p.at[n,'prev']
            if price<c: p.at[n,'factor']*=(b*c+a*price)/((a+b)*c)
        else: p.at[n,'flag']='demerger_or_unparsed'
p['ret']=p.close/(p.prev*p.factor)-1
p.loc[(p.flag=='')&((p.date-p.pdate).dt.days>15),'flag']='long_gap'
p.loc[(p.flag=='')&((p.ret>0.4)|(p.ret<-0.35)),'flag']='unexplained_jump'
p.loc[p.flag!='','ret']=np.nan
p[['date','id','symbol','series','close','factor','ret','volume','turnover','flag']].to_parquet('clean/prices.parquet',index=False)
p[p.flag=='unexplained_jump'].assign(move=lambda d:d.close/(d.prev*d.factor)-1)[['date','symbol','prev','close','factor','move']].to_csv('output/unexplained_jumps.csv',index=False)
print('rows',len(p),'securities',p.id.nunique(),p.date.min().date(),p.date.max().date(),'days',p.date.nunique())
print('adjusted events',int((p.factor!=1).sum()),p.flag.value_counts().to_dict())
n500=set(pd.read_csv(U+'ind_nifty500list.csv').Symbol)
q=p[p.symbol.isin(n500)]
print('N500 found',q.symbol.nunique(),'N500 unexplained',int((q.flag=='unexplained_jump').sum()))
for s,d in [('RELIANCE','2024-10-28'),('HDFCBANK','2019-09-19'),('TCS','2018-05-31')]:
    print(s,p[(p.symbol==s)&(p.date==d)][['close','factor','ret']].round(4).values.tolist())
print(ca.ex.dt.year.eq(2025).sum(), ca[ca.ex.dt.year==2025].ex.dt.month.value_counts().sort_index().tolist())

ix=pd.concat([pd.read_csv(f) for f in glob.glob(U+'NIFTY_500_Historical*.csv')])
ix.columns=[c.strip().lower() for c in ix.columns]
ix['date']=pd.to_datetime(ix.date,format='mixed',dayfirst=True)
ix.drop_duplicates('date').sort_values('date').to_csv('clean/nifty500_index.csv',index=False)
