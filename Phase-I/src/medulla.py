"""Distal profiles with connected components and lumina preserved. All training is from Stan."""
from common import *
import path_audit as pa
import robust as rb
import clearance as sc
from scipy.ndimage import label,binary_fill_holes as fill,distance_transform_edt as edt,binary_erosion
import itertools
import cupy as cp
from monitor import Meter
MD=RES/'medulla'
MD.mkdir(exist_ok=True)
ASPECT=np.unique(np.round(np.r_[np.arange(.69,1.461,.02),1.,.87,1.46],3))
WALL=.015
RESOLUTION=2
def lattice(k,rez=RESOLUTION):
    m,d=rb.source(k)
    m=np.repeat(np.repeat(m,rez,axis=0),rez,axis=1)
    g=fill(m);idx,n=label(g&~m)
    return m,g,[idx==j+1 for j in range(n)],d/rez
def mindelta(m1,m2):
    """Non-dominated dx,dy separations between two unions of closed unit cells."""
    x=np.argwhere(m1&~binary_erosion(m1)).astype('i4')
    y=np.argwhere(m2&~binary_erosion(m2)).astype('i4')
    delta=np.maximum(0,abs(x[:,None]-y)-1).reshape(-1,2)
    # Reduce the lower envelope of integer squared distances before anisotropic x/y scaling.
    floor=np.full(delta[:,0].max()+1,10000)
    np.minimum.at(floor,delta[:,0],delta[:,1])
    ids=np.where(floor<np.r_[10000,np.minimum.accumulate(floor)[:-1]])[0]
    return np.c_[floor[ids],ids]**2
def web(masks):
    return [mindelta(u,v) for u,v in itertools.combinations(masks,2)]
def distances(lower,ds):
    return np.column_stack([np.sqrt((ds**2@p.T).min(1)) for p in lower])
def space(k,mask):
    y,x=np.where(mask)
    pts=np.c_[x-x.mean(),y-y.mean()]
    return pts/np.sqrt(len(x))
def profiles(k):
    q,g,voids,ds=lattice(k)
    expected=[None,(2,2),(1,3)][k]
    assert (label(q)[1],len(voids))==expected
    refweb=distances(web([~g]+voids),np.array([[ds,ds]]))[0]
    limits=[None,[8,5],[2,9,5]][k]
    filled=fill(q)
    cache={}
    opts=[];B=[]
    for v in itertools.product(*[range(m+1) for m in limits]):
        void=[edt(~a)<=d for d,a in zip(v,voids)]
        mask=g&~np.logical_or.reduce(void)
        if (label(mask)[1],label(~mask)[1]-1)!=expected or not np.array_equal(fill(mask),filled):continue
        low=web([~g]+void)
        unit=space(k,mask)
        pitches=np.array([ASPECT**.5,ASPECT**-.5]).T/np.sqrt(len(unit))
        dmin=distances(low,pitches)
        for i,r in enumerate(ASPECT):
            dx,dy=pitches[i]
            mm=dmin[i]*np.sqrt(rb.AREAS[k])
            if not (mm+1e-12>=np.minimum(WALL/np.sqrt(rb.MAXS),refweb)).all():continue
            bound=np.max(np.where(mm>=refweb-1e-12,0.,(WALL/mm)**2))
            pts=unit*[np.sqrt(r),1/np.sqrt(r)]
            size=rb.breadth(pts,dx,dy)
            span=np.array(size)*np.sqrt(rb.AREAS[k])/(sc.LIMITS/1.30 if k==0 else np.array([rb.orig[k][key] for key in ['width','depth','corner_radius']]))
            lo=max(rb.MINS,bound)
            hi=min(rb.MAXS,(1.30/max(span))**2)
            if lo>hi+1.e-11:continue
            c=rb.coeff(pts,dx,dy)
            counts=int(mask.sum())
            opts.append(dict(k=k,index=len(opts),growth=list(v),aspect=r,pixels=counts,grid=RESOLUTION,low=lo,high=hi,
               wall_mm=mm*1000,orig_wall_mm=refweb*1000,span=span))
            B.append(c)
    return opts,B
def generate(k,v,rez=RESOLUTION):
    q,g,voids,ds=lattice(k,rez)
    mask=g&~np.logical_or.reduce([edt(~a)<=d for a,d in zip(voids,v)])
    assert label(mask)[1]==[1,2,1][k] and label(~mask)[1]==[2,3,4][k]
    return mask
def train(k,B):
    ker=cp.RawKernel((ROOT/'src/robust.cu').read_text('utf8'),'boundstress',options=('--std=c++17',))
    cloud=np.load(rb.RB/'clouds.npz')['nominal'+str(k)]
    L=cp.asarray(cloud*np.array([1./rb.AREAS[k],rb.AREAS[k]**-1.5,rb.AREAS[k]**-1.5])*1.e-6)
    buff=cp.empty((len(B),9),'f8')
    ker((len(B),),(128,),(L,np.int32(len(L)),cp.asarray(np.ascontiguousarray(np.vstack(B))),cp.asarray(np.cumsum([0]+list(map(len,B)),dtype='i4')),buff,np.float64(rb.SMULT[0]),np.float64(rb.SMULT[1]-rb.SMULT[0]),cp.asarray(rb.SMULT)))
    return buff.get()
clearfun=r"""
extern "C" __global__ void clear(const double*pts,int n,const double *e,int m,const double* param,double*out){
    int i=threadIdx.x,u=blockIdx.x;
    __shared__ double worst[3][128];
    const double sx=param[4*u],sy=param[4*u+1],cx=param[4*u+2],cy=param[4*u+3];
    double a=-100.,b=-100.,c=-100.;
    for(int j=i;j<n;j+=128){
        double x=pts[3*j],y=pts[3*j+1],base=pts[3*j+2];
        bool hit=false;
        double md=1e10;
        for(int k=0;k<m;k++){
           double px=(e[4*k]-cx)*sx-x,py=(e[4*k+1]-cy)*sy-y;
           double mx=e[4*k+2]*sx,my=e[4*k+3]*sy;
           if(my>0. && px>0. && py-my<=0 && py+my>0.)hit=!hit;
           double dx=fmax(0.,fabs(px)-mx),dy=fmax(0.,fabs(py)-my);
           md=fmin(md,dx*dx+dy*dy);
        }
        double dep=(hit?1.:-1.)*sqrt(md);
        if(base>.005)a=fmax(a,dep);
        if(base>0.)b=fmax(b,dep);else c=fmax(c,base+dep);
    }
    worst[0][i]=a;worst[1][i]=b;worst[2][i]=c;
    __syncthreads();
    for(int s=64;s;s>>=1){
        if(i<s)for(int j=0;j<3;j++)worst[j][i]=fmax(worst[j][i],worst[j][i+s]);
        __syncthreads();
    }
    if(i<3)out[3*u+i]=worst[i][0];
}
"""
def clearance(k,opts,z):
    """Scan all potentially limiting points. Exterior edges remain those of the native silhouette."""
    raw=np.load(pa.OUT/'Stan_crossings.npz')['data'].astype('f8')
    x=raw[(raw[:,0]<424)&(raw[:,2]%3==k)&(raw[:,10]>0)].copy()
    x[x[:,2]>=3,4]*=-1
    pts=x[:,[3,4,8]]
    pts=pts[np.linalg.norm(pts[:,:2],axis=1)<rb.orig[k]['corner_radius']*1.30+.012]
    a=cp.asarray(np.ascontiguousarray(pts))
    q,g,voids,ds=lattice(k)
    # Collapse adjacent collinear subpixel edges back into a native pixel interval.
    base=fill(rb.source(k)[0])
    mid,extent=pa.edges(base,np.ones(2)*RESOLUTION,np.zeros(2))
    edge=cp.asarray(np.ascontiguousarray(np.c_[mid,extent]))
    cache={};pars=[]
    for opt in opts:
        v=tuple(opt['growth'])
        if v not in cache:
            mask=generate(k,v)
            y,x=np.where(mask);cache[v]=(x.mean()+.5,y.mean()+.5)
        dx=np.sqrt(rb.AREAS[k]/opt['pixels'])
        r=np.sqrt(opt['aspect'])
        pars.append([dx*r,dx/r,*cache[v]])
    pars=np.array(pars)
    ker=cp.RawKernel(clearfun,'clear',options=('--std=c++17','--fmad=false'))
    ii,jj=np.where(z<1.e5)
    vv=pars[jj];vv[:,:2]*=np.sqrt(rb.COARSE[ii,None])
    out=np.full(z.shape+(3,),1.)
    for u in range(0,len(vv),2048):
        p=cp.asarray(np.ascontiguousarray(vv[u:u+2048]))
        w=cp.empty((len(p),3),'f8')
        ker((len(p),),(128,),(a,np.int32(len(a)),edge,np.int32(len(edge)),p,w))
        out[ii[u:u+len(p)],jj[u:u+len(p)]]=w.get()
    errors=[]
    for r in np.linspace(0,len(ii)-1,9,dtype=int):
        j=jj[r]
        mask=generate(k,opts[j]['growth'])
        dep=-pa.sd((mask,vv[r,:2],vv[r,2:]),pts[:,:2])
        orig=pts[:,2]
        cpu=np.array([dep[orig>.005].max(),dep[orig>0].max(),(dep+orig)[orig<=0].max() if any(orig<=0) else -100.])
        errors.append(abs(cpu-out[ii[r],j]).max())
    assert max(errors)<1.e-10,(k,max(errors))
    return out,dict(k=k,training_points=len(pts),n_cases=len(ii),n_profiles=len(opts),max_error_m=max(errors))
def main():
    t=time.perf_counter();stat=[]
    with Meter('medulla',.15) as met:
        for k in (1,2):
            met.stage='shape'+str(k)
            opts,B=profiles(k)
            print('shapes',k,len(B),time.perf_counter()-t,flush=True)
            writej(MD/f'shaft{k}.json',opts)
            L=train(k,B)
            lo=np.array([o['low'] for o in opts]);hi=np.array([o['high'] for o in opts])
            costs=[]
            for area in rb.COARSE:
                x=np.sqrt(area);j=np.clip(np.searchsorted(rb.SMULT,x)-1,0,7)
                a=(x-rb.SMULT[j])/(rb.SMULT[1+j]-rb.SMULT[j])
                z=(L[:,j]*(1-a)+L[:,j+1]*a)/x**3
                z[(lo>area+1e-10)|(hi<area-1e-10)]=1e8
                costs.append(z)
            cost=np.stack(costs)
            met.stage='path'+str(k)
            delta,s=clearance(k,opts,cost)
            stat.append(s)
            print(s,time.perf_counter()-t,flush=True)
            np.savez_compressed(MD/f'shaft{k}.npz',area=rb.COARSE,cost=cost,delta=delta)
            for mm in (3.,5.):
                ok=(delta[:,:,1]<=0.)&(delta[:,:,2]<=.001*mm)
                print('tolerance',mm,'feasible',ok.sum(),'peak',np.round(np.where(ok,cost,1e8).min(1)[::8],2),flush=True)
    meta=dict(time_s=time.perf_counter()-t,profiles=stat)
    writej(MD/'profiles.json',meta);checkpoint('medulla_profiles',**meta)
if __name__=='__main__':main()
