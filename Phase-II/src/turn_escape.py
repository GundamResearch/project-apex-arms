"""CO3. Diagnostic grid. A single failure can exclude this movement,
but a grid success only nominates an axis for full interval checks.
"""
from shoulder_gap import *
from rotation_menu import TO
from scipy.spatial import ConvexHull
M0=[-10.,0.,-4.513552]
def directions(lo,hi):
    D,P=np.meshgrid(np.arange(0,20.01,.25),np.arange(360))
    a=assess_c(D,P,lo,extra=1.025);b=assess_c(D,P,hi,extra=1.025)
    k=np.maximum(a['peak'],b['peak'])<1
    d,p=D[k],P[k]
    z=pd.DataFrame(dict(m0=lo,m1=hi,deg=a['stop'][k],start=b['stop'][k],d=d,az=p))
    scores=[]
    v=ref()[0][2];F=v[ConvexHull(v).vertices]-v[13278]
    A=np.stack([turnvector(i,j) for i,j in zip(d,p)])
    s=np.deg2rad(2.)
    for m in np.linspace(lo,hi,11):
        params=assess_c(d,p,m,extra=1.025)
        q=Rotation.from_rotvec(A*np.deg2rad(params['stop'])[:,None]).inv().apply([0,np.cos(s),-np.sin(s)])
        scores.append(np.stack([params['peak'],params['norm'],(q@F.T).max(1),np.abs(params['t']),params['extra']],1))
    z[['peak','moment','violate','elbow','unreachable']]=np.max(scores,0)
    eligible=(z.peak<1)&(z.moment<360)&(z.violate<1.e-11)&(z.unreachable==0)
    print(int(lo),len(z),eligible.sum(),flush=True)
    z['eligible']=eligible
    return z
def screen(d,x,frac,cap=.016):
    idx=np.where(d.eligible)[0]
    n=len(frac)
    vals=d.iloc[idx]
    W=np.stack([turnvector(i,j) for i,j in zip(vals.d,vals.az)])
    A=Rotation.from_rotvec((W[:,None,:]*np.deg2rad(vals.deg.to_numpy())[:,None,None]*np.array(frac)[None,:,None]).reshape(-1,3))
    T=np.zeros((len(A),3,4));T[:,:,:3]=A.as_matrix();T[:,:,3]=np.array(x)*1.e-3
    T[:,1,:]*=-1;T[:,1,3]-=2*ref()[1][0][1]
    t=perf_counter()
    g=gap(T,ceiling=cap)
    a=g[:,0].reshape(-1,n)*1.e3
    val=a.min(1)
    print('screen',x,len(g),(val>10.).sum(),round(val.max(),4),round(perf_counter()-t,2),flush=True)
    return idx,a
def run():
    d=pd.concat([directions(30.,72.9),directions(66.6,80.)],ignore_index=True)
    path=JG/'direction_grid.csv'
    with Meter() as meter:
        for name,pos in [('placed',M0),('rest',[0,0,0])]:
            meter.active=name
            f=[.4,.6,.75,.87,.94,1.]
            i,a=screen(d,pos,f,cap=.014)
            d.loc[i,[name+str(round(100*j)) for j in f]]=a
            d.loc[i,name]=a.min(1)
            d.to_csv(path,index=False)
            for m,row in d.iloc[i].groupby('m0'):
                print(m,row.nlargest(5,name)[['d','az','peak','elbow','deg',name]].round(4).to_string(index=False),flush=True)
    put(JG/'grid_run.json',dict(grids=2,meter=meter.stats(),eligible=len(i),frames=12*len(i),rows=len(d)))
if __name__=='__main__':run()
