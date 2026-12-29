import glob,os,time,csv
import pyarrow as pa, pyarrow.csv as pc, pyarrow.compute as c, pandas as pd
t0=time.time()
pairs=[('INSTRUMENT','FinInstrmTp','type'),('SYMBOL','TckrSymb','sym'),('EXPIRY_DT','XpryDt','expiry'),('STRIKE_PR','StrkPric','strike'),
 ('OPTION_TYP','OptnTp','cp'),('SETTLE_PR','SttlmPric','settle'),('CLOSE','ClsPric','close'),('CONTRACTS','TtlTradgVol','vol'),('TIMESTAMP','TradDt','date')]
files=sorted({os.path.basename(f)[:8]:f for f in sorted(glob.glob('data/part_*.csv'),reverse=True)}.items())
done=0
for key,f in files:
    out=f'fo/{key}.parquet'
    if os.path.exists(out): done+=1; continue
    head=next(csv.reader(open(f))); want=[x for p in pairs for x in p[:2] if x in head]
    rd=pc.open_csv(f,parse_options=pc.ParseOptions(invalid_row_handler=lambda r:'skip'),
        convert_options=pc.ConvertOptions(include_columns=want,column_types={x:pa.string() for x in want}),read_options=pc.ReadOptions(block_size=1<<23))
    keep=[]
    for b in rd:
        t=pa.Table.from_batches([b])
        col=lambda o,n: c.coalesce(*[c.if_else(c.equal(t[x],''),pa.scalar(None,pa.string()),t[x]) for x in (o,n) if x in t.column_names])
        typ=col('INSTRUMENT','FinInstrmTp'); sym=col('SYMBOL','TckrSymb')
        fut=c.is_in(typ,value_set=pa.array(['FUTSTK','FUTIDX','STF','IDF']))
        opt=c.and_(c.is_in(typ,value_set=pa.array(['OPTIDX','IDO'])),c.equal(sym,'NIFTY'))
        t2=pa.table({n:col(o,nw) for o,nw,n in pairs}).filter(c.or_(fut,opt))
        if t2.num_rows: keep.append(t2.to_pandas())
    d=pd.concat(keep) if keep else pd.DataFrame(columns=[p[2] for p in pairs])
    for k in ('strike','settle','close','vol'): d[k]=pd.to_numeric(d[k],errors='coerce')
    for k in ('date','expiry'): d[k]=pd.to_datetime(d[k],format='mixed')
    d=d[d.type.isin(['FUTSTK','FUTIDX','STF','IDF'])|(d.vol>0)]
    d.to_parquet(out,index=False); done+=1
print(done,'of',len(files))
