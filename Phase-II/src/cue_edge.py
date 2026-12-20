"""CO5 fractional axis tests, with fixed registration."""
from turn_escape import *
def pilot(k,lo,hi,dx=.025,ps=.5):
    d,p=np.meshgrid(np.round(np.arange(5.5,8.00001,dx),5),np.arange(300,365,ps))
    keep=np.ones(d.shape,bool)
    q=assess_c(d,p,lo,extra=1.025);b=assess_c(d,p,hi,extra=1.025)
    keep=(q['peak']<1.)&(b['peak']<1.)
    x=pd.DataFrame(dict(d=d[keep],az=p[keep],deg=q['stop'][keep],peak=b['peak'][keep],elbow=-b['t'][keep],eligible=True))
    if not len(x):print('none',k,lo,hi);return
    for name,val in [('lo',lo),('hi',hi)]:
        weight=[]
        for i in range(0,len(x),512):
            c=x.iloc[i:i+512]
            r=assess_c(c.d.to_numpy(),c.az.to_numpy(),val,extra=1.025,cert=True)
            weight.extend(r['hull'])
        x[name]=weight
    x['eligible']=x[['lo','hi']].max(axis=1)<1e-11
    if not x.eligible.any():print(k,lo,hi,'no support');return
    i,a=screen(x,M0,[1.],cap=.012)
    x.loc[i,'gap_end']=a[:,0]
    x['m0']=lo;x['m1']=hi
    x['minimum']=np.minimum.reduce([188.999-x.elbow,60.-x.deg,x.gap_end-10])
    x.to_csv(JG/('edge_'+k+'.csv'),index=False)
    print(k,lo,hi,'pass',sum(x.minimum>0),len(x),x.nlargest(2,'minimum')[['d','az','deg','elbow','gap_end','minimum']].round(6).values,flush=True)
if __name__=='__main__':
    for k,l,r in [('a',67,79.8),('b',66.8,79.85),('c',66.8,79.95),('d',67.7,80),('e',67.625,80),('f',67.5,80),('g',67.375,80),('h',62.375,79.25),('i',62,79.125),('j',66.7,79.8),('k',67.25,79.9375),('l',67.125,79.9375)]:
        pilot(k,l,r)
