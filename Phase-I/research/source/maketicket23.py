"""Generate candidate barycentric triples. Trust is placed in the checker,
not this script or Qhull. The checker does not depend on NumPy or SciPy.
"""
import proof23 as p
from shape21 import *
from scipy.spatial import ConvexHull
import gzip
def propose(ref,query):
    a=np.asarray(ref,dtype=np.float64)/p.SNAP
    y=np.asarray(query,dtype=np.float64)/p.SNAP
    hull=ConvexHull(a)
    e=hull.equations
    use=e[:,2]>1.e-12
    planes=-e[use][:,[0,1,3]]/e[use,2,None]
    tri=hull.simplices[use]
    ans=[]
    for start in range(0,len(y),256):
        q=y[start:start+256]
        value=q[:,:2]@planes[:,:2].T+planes[:,2]
        top=np.argmin(value,axis=1)
        for j,i in enumerate(top):
            point=query[start+j]
            guess=tri[i].tolist()
            if not p.triangle(ref,point,guess):
                for z in np.argsort(value[j]):
                    guess=tri[z].tolist()
                    if p.triangle(ref,point,guess):break
                else:raise ArithmeticError(('no triple',start+j,point,float(value[j,i])))
            ans.append(guess)
    return ans
def make():
    spec,D,hashcode=p.read_contours(p.default_file())
    out=dict(sha256=hashcode,snap=p.SNAP,beta=p.BETA,N=p.NGRID,ref=p.NREF,factors=p.FACTORS,triples={})
    t=time.perf_counter()
    for region in ('thigh','shank'):
        a=p.model(spec['C_'+region],D,True,p.NGRID)
        pts,pads=p.controls(a,region)
        print(region,'pad',list(map(p.fmt,pads)),flush=True)
        p.check_error(max(pads))
        query=p.corners()+pts
        for b in ('S5','S15'):
            k=b+'_'+region
            ref=p.reference(p.model(spec[k],D))
            out['triples'][k]=propose(ref,query)
            print(k,len(query),'triangles',time.perf_counter()-t,flush=True)
    data=json.dumps(out,separators=(',',':'),sort_keys=True).encode('ascii')
    dst=OUT/'23_witnesses.json.gz'
    dst.write_bytes(gzip.compress(data,compresslevel=9,mtime=0))
    print('Saved',dst.name,dst.stat().st_size,sha(dst),flush=True)
    rows=p.verify()
    csvout('23_certificates.csv',rows)
if __name__=='__main__':make()
