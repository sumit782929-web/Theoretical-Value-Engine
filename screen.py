"""python screen.py RELIANCE TCS   -> values for those stocks
python screen.py top            -> best and worst results scores"""
import sys, pandas as pd
a=pd.read_csv('output/theoretical_prices.csv'); b=pd.read_csv('output/fundamental_ranks.csv')
f=pd.read_csv('output/futures_theoretical.csv')
pd.set_option('display.width',120)
args=[x.upper() for x in sys.argv[1:]]
if not args: sys.exit(__doc__)
if args==['TOP']:
    c=b[['symbol','industry','score']].sort_values('score',ascending=False)
    print('TOP 15\n',c.head(15).to_string(index=False),'\n\nBOTTOM 15\n',c.tail(15).to_string(index=False))
else:
    for s in args:
        print('\n=====',s,'=====')
        for title,t in [('Price vs theoretical',a),('Quarterly results score',b),('Futures',f)]:
            x=t[t.symbol==s] if 'symbol' in t else t[t['sym']==s]
            print('--',title,'--'); print(x.to_string(index=False) if len(x) else 'no data')
