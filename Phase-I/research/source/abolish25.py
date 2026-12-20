"""Exploratory absolute free-path screen, distinct from the relative witness in C22."""
from search22 import *
@lru_cache(None)
def rawpoints(j):
    sys.path.insert(0,str(ROOT/'src/extension'))
    import corridor_open as previous
    p,d=previous.points(REGIONS[j].title())
    return (p[:,0]+1j*p[:,1])*1000.
def reduce_points(j,res):
    w=rawpoints(j)
    _,idx=np.unique(np.round(xy(w)/res),axis=0,return_index=True)
    return w[idx]
def absolute(j,cap,start='C',res=2.,guard=2.,iters=210,kind=2,baseline=(5.,15.)):
    f=family(j,kind)
    if start=='C':
        from freeze23 import preferred
        fo,x0=readopt(preferred(j,1.20)['id'])
        x=transfer(fo,f,x0)
    elif start=='circle':x=f.initial('circle')
    else:x=f.initial()
    p=Challenge(f,baseline,n0=120,guard=guard,extent=cap-.002,radius=13.,wall=15.8,sep=5.7)
    p.W=reduce_points(j,res)
    rec,path=p.run(x,limit=iters)
    sec=f.curves(rec['x'])
    z=rawpoints(j)
    mind=1.e9
    for pair in sec:
        loop=pair[0]
        q=loop.grid(8192,0)[0]
        center=loop.c[len(loop.c)//2]-np.conj(loop.c[len(loop.c)//2+2])
        r=np.linalg.norm(xy(q-center),axis=1)
        ii=np.rint(np.angle(z-center)*len(q)/(2*np.pi)).astype(int)%len(q)
        dist=cKDTree(xy(q)).query(xy(z))[0]
        mind=min(mind,np.min(np.where(abs(z-center)>r[ii],dist,-dist)))
    return rec,path,mind
if __name__=='__main__':
    for j in REGIONS:
        for cap in (1.2,1.3):
            rec,path,margin=absolute(j,cap)
            print(j,cap,'rho, resid, guard',rec['rho'],rec['margin'],margin,rec['physical'],flush=True)
