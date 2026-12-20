"""V15. Equal-area sections under arbitrary axial plus planar bending.
All coordinates in metres, human interfaces in mm. The geometry is a stress mask.
"""
from plan12 import *
from scipy.ndimage import label,distance_transform_edt as dist,binary_fill_holes
from scipy.spatial import ConvexHull
import math
V=RES/'universal15'
PARTS=['Thigh','Shank','Tarsus']
def base_mask(b,part,side='Right'):
    f=RES/'gradient14/inputs'/f'N_P01_{b}'/'configuration.xml.gz'
    n=ET.fromstring(gzip.decompress(f.read_bytes())).find(f"JOINT[@ID='{side}Mid{part}Joint']")
    nx,ny=map(int,n.get('StressBitmapDimensions').split())
    pixels=np.array([float(z)for z in n.get('StressBitmapPixelSize').split()])
    cells=np.array([v=='1'for v in n.get('StressBitmap')if v in '01']).reshape(ny,nx)[::-1].copy()
    return cells,pixels
def profile(mask,p):
    y,x=np.nonzero(mask)
    a=np.asarray(p);v=np.column_stack([x-x.mean(),y-y.mean()])*a
    hull=v[ConvexHull(v).vertices]
    offsets=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*a*.5
    corners=(hull[:,None]+offsets).reshape(-1,2)
    corners=corners[ConvexHull(corners).vertices]
    count=len(v)
    def hull_stress(vertices,exact):
        phi=vertices[:,[1,0]]*[1,-1]
        cols=v[:,[1,0]]*[1,-1]
        A=cols.T@cols*float(np.prod(a))
        if exact:A+=np.diag(a[::-1]**2)*float(np.prod(a))*count/12
        return phi@np.linalg.inv(A)
    return [corners,hull_stress(hull,False),hull_stress(corners,True)]
def gauges(stencils):
    def f(x):
        h=ConvexHull(x).equations
        assert np.all(h[:,2]<0.)
        return -h[:,:2]/h[:,2,None]
    return [f(v)for v in stencils]
def stress(mask,p,refs):
    pol=profile(mask,p)
    return [np.max(h@v.T)for h,v in zip(refs,pol)]
def examine(part,r=2):
    S,px=base_mask('S',part)
    assert max(abs(px-.005))<1.e-14
    assert np.array_equal(base_mask('S',part,'Left')[0],S[::-1])
    counts=label(S)[1]
    filled=binary_fill_holes(S);hole,num=label(filled&~S)
    def crop(M):
        y,x=np.where(M);return M[y.min()-2:y.max()+3,x.min()-2:x.max()+3]
    M=crop(S);area=M.sum()*px.prod()
    g=gauges(profile(S,px))
    candidates=[];grids=[]
    m=M.repeat(r,axis=0).repeat(r,axis=1)
    full=binary_fill_holes(m)
    holes,num=label(full&~m)
    ds=[dist(holes!=i)for i in range(1,num+1)]
    sizes=np.array([(holes==i).sum()for i in range(1,num+1)])
    edges=np.pad(full,1)
    wall=dist(edges)[1:-1,1:-1]
    def append(A,step,src,var,thickness):
        if label(A)[1]!=counts:return
        if label(binary_fill_holes(A)&~A)[1]!=num:return
        if np.prod(step)*A.sum()>area+1.e-11:raise ValueError()
        extent,centres,solid=stress(A,step,g)
        if extent>1.2+1e-12:return
        i=len(grids)
        candidates.append(dict(part=part,variant=src,index=i,expand=extent,centres=centres,solid=solid,
                     worst=max(centres,solid),mm_wall=thickness,dx_mm=step[0]*1000,dy_mm=step[1]*1000,
                     occupied=int(A.sum()),cells=counts,cavities=num,area=area,parameters=var))
        grids.append((A,step))
    # The source mask at a coarser resolution gives an explicit fallback.
    append(M,px,'source','-',0.)
    bins=np.arange(0.,4.8*r,.5)
    if num==1:trials=[(u,)for u in bins]
    elif num==2:trials=list(itertools.product(bins,bins))
    else:
        values=bins[::2]
        trials=list(itertools.product(values,repeat=num))
    seen=set()
    for gap in trials:
        interior=np.zeros_like(m)
        for s,D in zip(gap,ds):interior|=(D<=s)
        A=full&~interior
        key=A.tobytes()
        if key in seen or A.sum()<m.sum()/(1.205**2):continue
        seen.add(key)
        k=np.sqrt(area/A.sum())
        # Conservative edge-to-edge lower bound from centre distances.
        thickness=(wall[interior].min()-np.sqrt(2))*k*1000.
        if thickness<15:continue
        append(A,np.repeat(k,2),'cavity',','.join(map(str,gap)),thickness)
    return candidates,grids
def run():
    for part in PARTS:
        v,s=examine(part)
        top=min(v,key=lambda q:q['worst'])
        print(part,len(v),top,flush=True)
if __name__=='__main__':run()