"""CO1 check using full unpruned planes and oriented edges."""
from joint_panel import *
def check_slow(x,d,b,answer):
    tri=b.tr.v;normals=b.flat
    delta=tri[:,0]-x
    den=normals@d
    t=np.divide(np.einsum('ij,ij->i',normals,delta),den,out=np.zeros(len(den)),where=den!=0.)
    mask=t>0.
    for k in range(3):
        i=np.nonzero(mask)[0]
        a=tri[i,k]
        edge=tri[i,(k+1)%3]-a
        w=x+t[i,None]*d-a
        mask[i]=np.einsum('ij,ij->i',normals[i],np.cross(edge,w))>=0.
    out=-1
    if mask.any():out=int(np.argmin(np.where(mask,t,np.inf)))
    assert out==answer[0],(out,answer,t[mask])
    if out<0:return 0.,0.
    j,dist,u,v=answer
    true=tri[out].T@[1-u-v,u,v]
    return abs(dist-t[out]),float(np.linalg.norm(x+t[out]*d-true))
def audit():
    rng=np.random.default_rng(170343)
    frames=[]
    for case in ('drift','approach','cone'):
        d,t=panel(case)
        frames.append(t[np.arange(120,len(t),121) if case=='approach' else rng.choice(len(d),size=120,replace=False)])
    t=np.concatenate(frames)
    records=[];tests=[];h,s=pair()
    collision=[]
    for dev in [False,True]:
        collision.append(contact(h.tr,s.tr,t,dev))
    np.testing.assert_array_equal(*collision)
    for f,b,u in [(h,s,t),(s,h,flip(t))]:
        for mode in ['smooth','flat']:
            # Repeat in both orders, including device input and output copies.
            for dev in [False,True]:rays(f,b,u[:2],mode,dev)
            seq=[]
            for dev in [False,True,True,False]:
                sync();k=perf_counter()
                a=rays(f,b,u,mode,dev)
                sync();seq.append(perf_counter()-k)
                if len(seq)==1:reference=a
                else:
                    np.testing.assert_array_equal(reference[:,:,0],a[:,:,0])
                    error=float(np.max(abs(reference-a)))
                    assert error<1e-9
                    if len(seq)==2:gpu_error=error
            meta=dict(emit=f.name,normal=mode,poses=len(u),rays=len(u)*len(f.sel),hits=int((a[:,:,0]>=0).sum()),
                    timing=seq,ratio=(seq[0]+seq[-1])/(seq[1]+seq[2]),error=gpu_error)
            print(meta,flush=True);records.append(meta)
            emit=f.starts(mode)
            for i in rng.choice(len(u),size=24,replace=False):
                cases=a[i,:,0]>=0.
                # Half of checked rays intentionally sampled from positives if present.
                idx=rng.choice(len(emit),16,replace=False)
                if cases.sum()>=16:idx=np.r_[idx,rng.choice(np.flatnonzero(cases),16,replace=False)]
                for j in idx:
                    x=u[i]@np.r_[emit[j,:3],1.]
                    vec=u[i,:,:3]@emit[j,3:]
                    dist,err=check_slow(x,vec,b,a[i,j])
                    tests.append(dict(emit=f.name,normal=mode,pose=i,face=j,hit=int(a[i,j,0]>=0),gap_error=dist,point_error=err))
    frame=pd.DataFrame(tests)
    print(frame.groupby(['emit','normal']).agg({'hit':['size','sum'],'gap_error':'max','point_error':'max'}))
    assert frame.gap_error.max()<1.e-9 and frame.point_error.max()<1.e-9
    dump(CO/'no_pruning.csv',tests)
    put(CO/'audit.json',dict(seed=170343,records=records,independent=len(tests),mesh_contact=len(t),contact_hits=int(sum(collision[0][:,0]>0)),maximum=float(frame.point_error.max())))
if __name__=='__main__':audit()
