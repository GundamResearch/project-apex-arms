"""CO5 relaxation controls. One interval [60,80] and more sensitive bands;
try releasing excess squeeze separately from separation."""
from turn_escape import *
def survey(name,lo,hi,extra):
    d,p=np.meshgrid(np.arange(4.,20.01,.125),np.arange(245.,366.))
    a=assess_c(d,p,lo,extra=extra);b=assess_c(d,p,hi,extra=extra)
    keep=(a['peak']<1)&(b['peak']<1)
    y=pd.DataFrame(dict(d=d[keep],az=p[keep],deg=a['stop'][keep],peak=b['peak'][keep],
                        stress=np.maximum(a['peak'][keep],b['peak'][keep]),elbow=-b['t'][keep],eligible=True))
    if not len(y):print('none',name,lo,hi,extra);return
    r=[]
    for k in range(0,len(y),256):
        s=y.iloc[k:k+256]
        r.extend(np.maximum(*[assess_c(s.d.to_numpy(),s.az.to_numpy(),m,extra=extra,cert=True)['hull'] for m in (lo,hi)]))
    y['eligible']=np.array(r)<1.e-11
    if not y.eligible.any():print('no support',name,lo,hi,extra);return
    i,t=screen(y,M0,[.65,.84,1.],cap=.014)
    y.loc[i,'gap9']=t.min(1)
    y['kg0']=lo;y['kg1']=hi;y['extra']=extra
    print(name,lo,hi,extra,len(y),flush=True)
    y.to_csv(JG/(name+'.csv'),index=False)
    print(y.nlargest(3,'gap9')[['d','az','deg','stress','gap9']].round(5).to_string(index=False),flush=True)
if __name__=='__main__':
    for name,lo in zip(('g60','g61','g62','g63','g64'),range(60,65)):survey(name,lo,80,1.025)
    for name,lo,r in [('r1',60,1.001),('r2',61,1.001),('r3',62,1.001),('r4',64,1.001),('r5',62,1.0125),('r6',64,1.0125)]:survey(name,lo,80,r)
