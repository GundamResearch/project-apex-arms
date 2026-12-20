"""CP2d. Independent vectorized load pass for the intermediate lengths and angles."""
from fine_placements import *
import experience as xp0
from visibility import count
FP=FINE/'availability'
def listen(i,preview):
    if not preview:
        with np.load(FQ/f'r{i:04d}.npz',allow_pickle=False) as z:
            assert str(z['sha'])==sha(pack(i))
            return pd.DataFrame(z['values'],columns=z['columns'].tolist())
    g,_=read(i,sha(FQ/'plan.json'))
    g=g[g.pose_index==1].copy()
    g['axial_gap']=axis_gap(g)
    return g[g.axial_gap>1.e-4].copy()
def assess_load(g,mu,extra=False):
    # Resolve normal and tangential components using a friction angle.
    theta=np.deg2rad(g.tilt.to_numpy())
    z=.5*G0*g.kg.values
    y=1.025*z/np.tan(np.arctan(mu)-theta)
    normal=y*np.cos(theta)-z*np.sin(theta)
    friction=(z*np.cos(theta)+y*np.sin(theta))/normal
    assert normal.min()>0 and friction.max()<mu
    cols=lambda key:g[[key+str(k) for k in range(3)]].to_numpy()
    # The axial bone locus is implicit in CA even at zero flex and grip residuals.
    al=g.length.to_numpy()
    arm=al*(BASEM+np.sqrt(al)-1.)
    support=np.minimum(1.,al**.75)
    def moment(u,v,w):return y[:,None]*cols(u)+z[:,None]*cols(v)+arm[:,None]*cols(w)
    projected=moment('inward','up','gravity')
    own=arm[:,None]*cols('roof')
    effort=np.maximum(normal/650.,(np.maximum(abs(projected),own)/TO).max(1))
    full=np.linalg.norm(moment('Fy','Fz','G'),axis=1)
    side=np.maximum(effort,np.maximum(full,arm*g.own3.values)/TO[0])
    effort=effort/support;side=side/support
    if extra:return effort,side,projected,normal
    return effort,side
def contact_check(b,g):
    assert np.all(g.delta==b.step) and np.all(g.length==b.L)
    # Reconstruct actual endpoints, COM, axes and gravity from different arrays.
    ang=np.stack([turnvector(h,p) for p,h in zip(g.az,g.axis)])
    R=Rotation.from_rotvec(ang*np.deg2rad(g.stop.values[:,None])).as_matrix()
    T,J,U,C=forward(b,np.zeros(3));O=geom()[0]
    trans=T[0,2]
    idx=hand()[1][g.vid.to_numpy('i4')]
    raw=arm.bones()[2][0][idx]@trans[:,:3].T+trans[:,3]
    contact=O+np.einsum('ijk,ik->ij',R,raw-O)
    delta=np.c_[g.x,g.x*0.,g.z]-contact
    n=delta/np.c_[g.ratio,g.x*0.+1.,g.ratio]**2
    n/=np.linalg.norm(n,axis=1)[:,None]
    axes=(R@U[0].T).transpose(0,2,1).copy();axes[:,0]=-ang
    joints=(R@(J[0]-O).T).transpose(0,2,1)+O
    centers=(R@(C[0]-O).T).transpose(0,2,1)+O
    from anatomy import tensor,G0 as bodygene
    gene=bodygene.copy();gene[3]=np.log(b.L)
    mass=tensor(gene[None],True)
    am=mass['wt'][0,12:15].sum()/mass['r'][0]
    power=min(1.,mass['bone'][0]**1.5)
    assert abs(am-b.L*(BASEM+b.L**.5-1))<1.e-12 and abs(power-min(b.L**.75,1))<1.e-12
    wt=condition(b,kg=am)[4:]
    np.testing.assert_allclose(wt.sum(),am,rtol=2e-14)
    worst=0.
    for mu in (.8,1.,1.2):
        eff,full,tau,press=assess_load(g,mu,True)
        upward=g.kg.to_numpy()*G0/2.
        y=upward*1.025*(n[:,1]-mu*n[:,2])/(n[:,2]+mu*n[:,1])
        f=np.c_[y*0.,y,upward]
        normal=(n*f).sum(1)
        worst=max(worst,float(abs(normal-press).max()))
        for k in range(3):
            forced=np.cross(contact-joints[:,k],f)
            own=np.cross(centers[:,k:]-joints[:,k,None],wt[k:,None]*[0.,0.,G0]).sum(1)
            v=((forced+own)*axes[:,k]).sum(1)
            worst=max(worst,float(abs(v-tau[:,k]).max()))
            if not k:
                alt=np.maximum(eff,np.maximum(np.linalg.norm(forced+own,axis=1),g.own3*am)/(360.*power))
                assert abs(full-alt).max()<1.e-10
    assert worst<1.e-9
    return worst
def summaries(z,percent,delta,tilts,p,folder):
    u=z.reshape(5,2,3,5,len(percent),len(delta),len(tilts),3,20)
    w=u.transpose(0,1,2,3,7,4,5,8,6)
    rows=[]
    for i,j,k,l,r in product(*(range(n) for n in w.shape[:5])):
        v=w[i,j,k,l,r,:,:,2:8]
        rows.append(dict(rom=p['rom'][i],norm=j,mu=p['friction'][k],power=p['power'][l],shape=p['aspect'][r],**count(v)))
    dump(folder/'dimensions.csv',rows)
    def row(variation,g):
        return dict(variation=variation,**count(g))
    base=w[2,0,1,2,1]
    core=base[:,:,2:8]
    m=count(core)
    limits=[row('develop',core),row('all_mass',base)]
    for k in range(15):limits.append(row('lower_'+str(MASS_GRID[k]),base[:,:,k:k+6]))
    for j in [10,20,30,40,50,60,70]:
        limits.append(row('exchange_'+str(j),core[:,abs(np.array(delta))<=j]))
    for v in [100,110,120,130,140]:
        limits.append(row('scale90_'+str(v),core[np.asarray(percent)<=v]))
    for j in [0,8,12,16,20]:
        limits.append(row('tilt_'+str(j),core[...,abs(np.asarray(tilts))<=j]))
    if len(tilts)==41:
        for name,v in [('coarse_all',core[::2,::2,:,::4]),('body_only',core[:,:,:,::4]),
                  ('angles_only',core[::2,::2]),('interleaved',core[1::2,1::2,:,2::4]),
                  ('extreme_only',core[::20,::28])]:limits.append(row(name,v))
    dump(folder/'challenges.csv',limits)
    a=pd.DataFrame(rows)
    d=a.known_allocation-a.known_length
    out=dict(base=m,win=int((d>0).sum()),tie=int((d==0).sum()),loss=int((d<0).sum()),
          min=int(d.min()),max=int(d.max()),miss_length=int((a.need_length>0).sum()),miss_exchange=int((a.need_allocation>0).sum()))
    print(folder.name,out,flush=True)
    return out
def evaluate(g,phi,preview=False):
    p,x=xp0.tables()
    old=phi!=320 or preview
    percent=PERCENT if old else S;delta=DELTA if old else D;tilts=ANGLES if phi!=320 else H
    folder=FP/('check320' if preview and phi==320 else ('angle'+str(phi)))
    folder.mkdir(exist_ok=True,parents=True)
    g=g[g.az==phi].reset_index(drop=True)
    assert len(g)>0 and not g.duplicated(KEY).any()
    idx=np.searchsorted(percent,g.percent)*len(delta)+np.searchsorted(delta,g.delta)
    address=(idx,np.searchsorted(tilts,g.axis),np.searchsorted(ASPECTS,g.ratio),np.searchsorted(MASS_GRID,g.kg))
    assert np.array_equal(np.take(tilts,address[1]),g.axis.values)
    dims=tuple(x.shape[:4])+(len(percent)*len(delta),len(tilts),3,20)
    gate=[(g.pitch_margin.to_numpy()>0.)&(g.stop.to_numpy()<=rom) for rom in p['rom']]
    out=np.zeros(dims,'?');margin=1.;n=0
    for k,mu in enumerate(p['friction']):
        for j,eff in enumerate(assess_load(g,mu)):
            for l,power in enumerate(p['power']):
                ok=eff<=power
                margin=min(margin,abs(eff-power).min())
                for i,w in enumerate(gate):
                    out[i,j,k,l][address]=ok&w
                    n+=int((ok&w).sum())
    assert margin>1.e-10 and n==out.sum()
    for i in (0,1,3):assert (np.diff(out.astype('i1'),axis=i)*(-1 if i==1 else 1)>=0).all()
    if phi==320:
        prior=out[...,::4,:,:] if old else out.reshape(5,2,3,5,21,29,41,3,20)[:,:,:,:,::2,::2,::4].reshape(x.shape)
        np.testing.assert_array_equal(prior,x)
    core=summaries(out,percent,delta,tilts,p,folder)
    np.savez_compressed(folder/'panel.npz',feasible=out)
    put(folder/'metrics.json',dict(az=phi,percent=percent,delta=delta,tilts=tilts,schedules=out.size,
        placements=len(g),successful=n,minimum=margin,dimensions=core,sha=sha(folder/'panel.npz')))
    return core
def run(preview=False):
    t=perf_counter();rows=[];verify=[]
    assert get(FQ/'plan.json')==config()
    for i,s,d,j,b in profiles():
        if preview and j<0:continue
        g=listen(i,preview)
        assert (g['index']==i).all() and (g.delta==d).all() and (g.percent==s).all()
        sub=g.iloc[np.unique(np.linspace(0,len(g)-1,31,dtype=int))]
        verify.append(dict(index=i,length=b.L,points=len(sub),error=contact_check(b,sub)))
        rows.append(g)
        if len(rows)%60==0:print('rebuilt',len(rows),round(perf_counter()-t,1),flush=True)
    g=pd.concat(rows,ignore_index=True)
    a={str(phi):evaluate(g,phi,preview) for phi in (320,290,350)}
    if not preview:dump(FP/'reconstruct.csv',verify)
    print('all',max(r['error'] for r in verify),round(perf_counter()-t,2),flush=True)
    return a
if __name__=='__main__':run('preview' in sys.argv)
