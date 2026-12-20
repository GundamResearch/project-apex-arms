"""Independent checks in world coordinates, full tooth clouds, neck and arm guards."""
from mouth_panel import *
from occlusion_check import audit,xy,coords,clearance,sh
import volume as vol
from functools import lru_cache
def dental(a,Rt,centre,cloud,x):
    # Distance back to the surface along the ray from the ellipsoid centre.
    # This is not a bite depth, force, deformation or nearest distance.
    z=centre[:,None]+Rt[:,None]*(cloud[None,:,0]+1j*a[:,None]*cloud[None,:,2])
    y=cloud[None,:,1]*a[:,None]
    r=np.sqrt(z.real**2+z.imag**2+y*y)
    u=np.sqrt((z.real*x[:,7:8])**2+(z.imag*x[:,8:9])**2+y*y)
    return np.maximum((r*(x[:,4:5]/u-1.)).max(1),0.)
@lru_cache(maxsize=1)
def angular(name):return vol.angles(2.,(81,81,41),name)
def linkdist(x,a,b):
    # Two endpoints of each link relative to the target, projected into ellipsoid units.
    X=x[:,7];Z=x[:,8]
    u=a.real*X;v=a.imag*Z
    r=(b.real-a.real)*X;s=(b.imag-a.imag)*Z
    c=np.clip(-(u*r+v*s)/(r*r+s*s),0.,1.)
    return (np.hypot(u+c*r,v+c*s)-x[:,4])/np.maximum(1.,np.maximum(X,Z))
def physical(obj,x,y,p,q,labels,tag,h,lengths=None):
    # Detect other tooth penetrations, projected neck clearance and 3-D limb separation.
    name=vol.CONFIG[obj][0]
    turn=angular(name)[labels[:,4]]
    O=vol.geom(name)[0]
    _,joint=vol.pose(turn,1.,name,True)
    arm=np.where((labels[:,0]&1)==0,1.,1.35) if lengths is None else np.asarray(lengths)
    A=np.stack([np.zeros_like(joint['J'])]+[joint[k]-O for k in ('J','K','D')],axis=1)*arm[:,None,None]
    A[:,:,1]+=O[1]
    X=x[:,2]-1j*x[:,3]
    rel=A[:,:,0]+1j*A[:,:,2]-X[:,None]
    ma=y[:,8]+1j*y[:,9]
    h0=x[:,6];az=y[:,5]
    # Use the same dentition, with all archived vertices, not just the markers.
    rot=np.exp(1j*q)
    Rm=np.exp(1j*(q+az))
    up=np.array(OUTLINES['upper_xyz'])
    lo=BOTTOM.copy()
    pivot,tip,bone,angles=split(h)
    lo[:,[0,2]]-=pivot
    intrude_u=dental(h0,rot,ma,up,x)
    intrude_l=dental(h0,Rm,p,lo,x)
    initial_l=dental(h0,np.exp(1j*(q+angles[0])),p,lo,x)
    # The two projected cervical centre lines are tested against the elliptical silhouette.
    beta=np.linspace(-bs.BENDS[tag-1,1],bs.BENDS[tag-1,1],21)[y[:,2].astype(int)]
    vector=bs.D0+bs.D1*np.exp(1j*(bs.THETA+beta))
    base=xy(bs.Q[0])-X
    angle=np.angle(ma-base)-np.angle(vector)
    C=base+bs.D0*x[:,5]*np.exp(1j*angle)
    neck=np.minimum(linkdist(x,base,C),linkdist(x,C,ma))
    arm_curve=sh.linestrings(coords(rel))
    spine=sh.linestrings(coords(np.stack([base,C,ma],axis=1)))
    limb_spine=sh.distance(arm_curve,spine)-.062*np.sqrt(arm)
    # A sufficient projected separation bound. Enclose the ENTIRE sweep with a convex
    # hull of both endpoint polygons plus a curvature remainder, upper bone included.
    r=h0[:,None]
    a0=rot[:,None]*(UP[None,:,0]+1j*r*UP[None,:,1])+ma[:,None]
    m=bone[None,:,0]+1j*r*bone[None,:,1]
    l0=p[:,None]+(rot*np.exp(1j*angles[0]))[:,None]*m
    l1=p[:,None]+Rm[:,None]*m
    cloud=np.concatenate([a0,l0,l1],axis=1)
    box=sh.convex_hull(sh.multipoints(coords(cloud)))
    margin=np.maximum(1.,h0)*max(np.linalg.norm(bone,axis=1))*((az-angles[0])**2)/8.
    body=sh.distance(arm_curve,box)-.062*np.sqrt(arm)-margin
    # Pure transverse separation ignores x,z, safe when every part is lateral.
    width=.405*h0
    side=(-A[:,:,1]).min(1)-.062*np.sqrt(arm)-width
    return np.stack([intrude_u,intrude_l,initial_l,neck,limb_spine,body,side],axis=1)
FIELDS_BODY='upper_ray lower_ray open_ray neck_gap arm_neck arm_skull arm_side'.split()
def validate(x,guards,mode,pad,h):
    # Reconstruct the upper tooth with a 3R forward transform, then the lower.
    y=guards.copy()
    y[:,5]=0.
    error,q,t=audit(x,y,mode,pad,h)
    pos=y[:,0]==5
    if not pos.any():return error,0.,q,t
    pivot,tips,bone,angles=split(h)
    tip=tips[guards[pos,4].astype(int)];delta=guards[pos,5]
    rotation=t[pos]+delta;landing=x[pos]
    unit=np.exp(1j*rotation)
    offset=unit*(tip[:,0]+1j*tip[:,2]*landing[:,6])
    P=q[pos]+offset
    A=(P.real*landing[:,7])**2+(P.imag*landing[:,8])**2+(landing[:,6]*tip[:,1])**2
    normal_speed=2.*(-P.real*offset.imag*landing[:,7]**2+P.imag*offset.real*landing[:,8]**2)
    e=abs(A-landing[:,4]**2).max()
    assert e<1.e-9 and (normal_speed<=0.).all()
    n=np.arange(len(P))
    # Direct evaluation of each endpoint bony hull plus a sample through 18 further instants.
    tests=[(1.,n)]+[(r,n[::59]) for r in np.arange(1,19)/19.]
    for z,idx in tests:
        u=angles[0]+z*(delta[idx]-angles[0])
        a=t[pos][idx]+u
        l=landing[idx]
        path=q[pos][idx,None]+np.exp(1j*a)[:,None]*(bone[None,:,0]+1j*l[:,6:7]*bone[None,:,1])
        clearance(path,l,pad)
    return error,e,q,t
def protocol_file(f):
    rec=get(f.with_suffix('.json'));assert rec['sha']==sha(f) and rec['design']==sha(CS/'design.json')
    return rec
def digest(case,tag,x,ids,levels,g,mode,pad,h,event,do_phys):
    residual=low=0.
    body=[]
    for j in range(0,len(g),2048):
        y=g[j:j+2048]
        v=x[j:j+2048]
        a,b,p,q=validate(v,y,mode,pad,h)
        residual=max(residual,a);low=max(low,b)
        if do_phys and np.any(y[:,0]==5):
            pos=y[:,0]==5
            k=ids[j:j+2048][pos]
            z=[]
            for chunk in np.array_split(np.where(pos)[0],1+len(k)//240):
                z.append(physical(case,v[chunk],y[chunk],p[chunk],q[chunk],event[ids[j:j+2048][chunk]],mode,h))
            d=pd.DataFrame(np.vstack(z),columns=FIELDS_BODY)
            d['index']=k;d['case']=case;d['tag']=tag
            d['id']=np.array(SETTINGS)[event[k,0]//2];d['arm']=event[k,0]%2
            d['angle']=np.rad2deg(y[pos,5])
            body.append(d)
    out=dict(case=case,tag=tag,placements=len(levels),checked=len(g),mouth=residual,closing=low)
    for j,key in enumerate(TIERS):out[key]=int((levels>j).sum())
    return out,body
def run():
    summary=[];certificate=[];census=[];displace=[]
    for case in CASES:
        data=ledger(case)
        v=data['query'];e=data['labels']
        for tag,mode,pad,h in panels(case):
            f=CS/f'{case}__{tag}.npz'
            rec=protocol_file(f)
            with np.load(f) as z:
                g=z['guards'];ids=z['ids'];l=z['level']
            np.testing.assert_array_equal(l[ids],g[:,0])
            assert (l>=3).sum()==(g[:,0]>=3).sum()
            ix=np.arange(19,len(v),max(1,len(v)//256))[:256]
            test=trial(v[ix],mode,pad,h,False)
            np.testing.assert_array_equal(test[:,0],l[ix])
            row,physical_rows=digest(case,tag,v[ids],ids,l,g,mode,pad,h,e,tag in ('liberal','central','skin'))
            row.update(cpu=len(ix),seconds=rec['seconds'])
            summary.append(row)
            certificate.extend(physical_rows)
            for k in range(2*len(SETTINGS)):
                w=l[e[:,0]==k]
                rec=dict(case=case,tag=tag,id=SETTINGS[k//2],arm=k%2,placements=len(w))
                for j,key in enumerate(TIERS):rec[key]=int((w>j).sum())
                census.append(rec)
        print(case,'direct',flush=True)
        if case not in CASES0:continue
        for mode in [2,3]:
            f=CS/f'{case}_aim_{mode}.npz'
            rec=protocol_file(f)
            with np.load(f) as z:
                l=z['sites'];mask=z['eligible'];g=z['witness'];ids=z['original'];best=z['first']
            xx,m=rearrange(v[ids])
            np.testing.assert_array_equal(mask,m)
            y=xx[np.arange(len(best)),best]
            grade=l.max(1)
            assert (grade==g[:,0]).all()
            keep=grade>0
            row,physical_rows=digest(case,'aim'+str(mode),y[keep],ids[keep],grade,g[keep],mode,0.,DENSE,e,True)
            row.update(cpu=0,seconds=rec['seconds'])
            summary.append(row);certificate.extend(physical_rows)
            for k in range(2*len(SETTINGS)):
                a=l[e[ids,0]==k]
                r=dict(case=case,mode=mode,id=SETTINGS[k//2],arm=k%2,n=len(a),eligible=mask[e[ids,0]==k].sum())
                for j,key in enumerate(TIERS):
                    r['start_'+key]=int((a[:,0]>j).sum())
                    r['best_'+key]=int((a.max(1)>j).sum())
                displace.append(r)
    s=pd.DataFrame(summary)
    s.to_csv(CS/'verification.csv',index=False)
    pd.DataFrame(census).to_csv(CS/'census.csv',index=False)
    pd.DataFrame(displace).to_csv(CS/'reaim.csv',index=False)
    d=pd.concat(certificate,ignore_index=True)
    d.to_csv(CS/'clearance.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    print(s[['placements','checked','sweep','cpu']].sum().to_dict(),s[['mouth','closing']].max().to_dict())
    print(d.groupby(['case','tag'])[FIELDS_BODY].median().round(4).to_string())
if __name__=='__main__':run()
