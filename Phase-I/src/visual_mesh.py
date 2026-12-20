"""Presentation LOD from the attributed research mesh, independent of all physical calculations.
Reconstruct component labels and a soft, baked directional exposure term. No textures required.
"""
from morph import *
from anatomy import obj
from zipfile import ZipFile
import re,fast_simplification
def categorize(part):
    k=part.split('_Untitled')[0]
    if 'caudal' in k or 'haemal' in k:return 3
    if 'cervical' in k or 'c_ribs' in k or 'atlas' in k:return 1
    if k in ['Upper_teeth','lower_teeth']:return 10 if k=='Upper_teeth' else 11
    if k in ('stan_mandible','stan_skull','palette'):return 9 if k=='stan_mandible' else 0
    return 2
def normals(V,F):
    p=V[F]
    n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    nn=np.zeros_like(V)
    for j in range(3):np.add.at(nn,F[:,j],n)
    return nn/np.maximum(np.linalg.norm(nn,axis=1)[:,None],1.e-10)
def exposure(V,F,n,steps=54):
    """Screen-space shadow maps from Fibonacci-distributed virtual skies.
    This affects only albedo in the presentation geometry."""
    hi=V.max(0);lo=V.min(0)
    p=V-(hi+lo)*.5;v=V[F];cent=v.mean(1)-(hi+lo)*.5
    cloud=np.concatenate([p,cent])
    dim=1080;factor=(dim-6)/np.linalg.norm(hi-lo)
    depth=np.zeros((dim,dim),np.float32)
    total=np.zeros(len(V));visible=total.copy()
    from scipy.ndimage import maximum_filter
    for i in range(steps):
        z=2.*(i+.5)/steps-1.;angle=2.399963229728653*i
        a=np.array([np.cos(angle)*np.sqrt(1.-z*z),np.sin(angle)*np.sqrt(1.-z*z),z])
        u=np.array([-np.sin(angle),np.cos(angle),0.]);w=np.cross(u,a)
        q=(cloud@np.stack([u,w,a]).astype('f4').T)
        xy=np.rint(q[:,:2]*factor+dim*.5).astype('i4');depth.fill(-1e3)
        np.maximum.at(depth,(xy[:,0],xy[:,1]),q[:,2])
        buf=maximum_filter(depth,3)
        local=buf[xy[:len(V),0],xy[:len(V),1]]-q[:len(V),2]
        c=np.maximum(0.,n@a)
        visible+=c*np.clip((.075-local)/.063,0.,1.)
        total+=c
    return (.40+.6*(visible/np.maximum(total,1.e-8))**.7).astype('f4')
def build():
    z=ZipFile(D/'GaitSym_Software_and_Files.zip')
    files={n.split('/')[-1]:n for n in z.namelist() if 'GaitSym Bones/' in n and n.endswith('.obj')}
    out={};stats=[];parts=[];cloud=[];ff=[];nn=[];last=0
    for b in GS.findall('BODY'):
        n=b.get('ID');body=ID[n]
        fn=b.get('GraphicFile');raw=z.read(files[fn])
        split=re.split(rb'^o ([^\n]*)\n',raw,flags=re.M)
        entries=list(zip(split[1::2],split[2::2])) if len(split)>1 else [(fn.encode(),raw)]
        org=0;start=0;sets=[];tags=[];faces=[]
        for k,block in entries:
            V,F=obj(block)
            if len(V)==0:continue
            name=k.decode().strip();F-=org;org+=len(V);assert F.min()>=0 and F.max()<len(V)
            tag=categorize(name) if body==0 else group(n)
            ratio=(.18 if tag==0 else .26 if tag in (9,10,11) else .084) if body==0 else .29
            target=min(len(F),max(180 if body==0 else 820,int(len(F)*ratio)))
            if target<len(F):v,f=fast_simplification.simplify(V,F,target_count=target,agg=6.)
            else:v,f=V,F
            parts.append(dict(body=n,name=name,first=start,nv=len(v),nf=len(f),group=tag))
            sets.append(v);tags.append(np.full(len(v),tag,'u1'));faces.append(f+start)
            start+=len(v)
        v=(np.vstack(sets)+nvec(b.get('Offset'))).astype('f4')
        f=np.vstack(faces).astype('i4');g=np.concatenate(tags)
        assert np.max(abs(v))<10. and np.isfinite(v).all()
        out[n+'_v']=v;out[n+'_f']=f;out[n+'_g']=g
        cloud.append(v+STATIC[body]);ff.append(f+last);nn.append(normals(v,f));last+=len(v)
        stats.append(dict(n=n,v=len(v),f=len(f),mass=float(b.get('Mass')),groups=np.unique(g)))
    merged=np.vstack(cloud).astype('f4')
    print('LOD',len(merged),sum(len(k) for k in ff),'xyzm',np.ptp(merged,axis=0),flush=True)
    ao=exposure(merged,np.vstack(ff),np.vstack(nn))
    cut=0
    for i,b in enumerate(BODY):
        out[b+'_ao']=ao[cut:cut+len(cloud[i])];cut+=len(cloud[i])
    p=W/'visual.npz'
    np.savez_compressed(p,**out)
    writej(IN/'visual.json',dict(bodies=stats,parts=parts,nv=len(merged),nf=sum(len(k) for k in ff),
                                  extent=np.ptp(merged,axis=0),reference='10.6084/m9.figshare.4700275.v1',method='quadric LOD and 54-view exposure'))
    print('AO',np.percentile(ao,[1,25,50,90,99]),p.stat().st_size,flush=True)
if __name__=='__main__':build()
