"""BR. Run the same analysis as AH and add matched timing contrasts."""
from supported_clock import *
import pandas as pd
from itertools import combinations
def compare():
    plan=designs()
    idx={(c.interval,c.name):i for i,c in enumerate(plan)}
    d=pd.read_csv(ROOT/'runs.csv')
    x=pd.read_csv(ROOT/'states.csv')
    rows=[]
    for a,b in combinations(GRID,2):
        for law in h.CASES:
            i,j=idx[a,law],idx[b,law]
            for when in hs.SPOT:
                record=hs.paired(x,d,i,j,when)
                if when=='4480' and record['joint']>0:assert abs(record['paired'])<1.e-12 and abs(record['se'])<1.e-12
                rows.append(dict(clock_a=a,clock_b=b,law=law,**record))
    pd.DataFrame(rows).to_csv(ROOT/'clocks.csv',index=False)
    eq=x[x.when=='4480'].groupby(['law','replicate']).x.std()
    assert np.nanmax(eq)<1.e-13
    print('clock pairs',len(rows),flush=True)
    vals=pd.read_csv(ROOT/'contrasts.csv')
    print(vals[vals.when=='last12'][['interval','test','kg_a','kg_b','paired','se']].round(4).to_string(index=False))
if __name__=='__main__':
    with scope():hs.score();compare()
