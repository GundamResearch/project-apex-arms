"""BW2 score. Every cell. Unique contacts checked on an unrestricted 3D force solve."""
from matched_panel import *
from effort_validation import conic_effort
from effort_score import postcheck
import json
ITEM=['basis','shift']
BE=['score','row_in_batch','tangencies','adult','juvenile']
LAYERS=['pose','child','vid','other','fraction','sine','x','z']
FIELDS_KEY=['name','build','shape','mass_id','pose','child']
def extract(full=True):
    sig=sha(BW2/'design.json');d=design()
    assert get(BW2/'design.json')==json.loads(json.dumps(d))
    manifest=[];picks=[];profile=[]
    dims=[range(2),HINGES,MASS_GRID,list(CONDITIONS)]
    standard=pd.MultiIndex.from_product(dims,names=['core','motion','mass','setting']).to_frame(index=False)
    standard['mass_id']=np.tile(np.repeat(np.arange(len(MASS_GRID)),len(CONDITIONS)),len(HINGES)*2)
    keys=['name','build','shape']
    for name,b,s in product(ITEM,shifts(),SIZES):
        f=cell_path(name,b,s)
        if not full and not f.exists():continue
        meta=get(f.with_suffix('.json'))
        assert sha(f)==meta['sha'] and meta['design']==sig
        with np.load(f) as x:r=x['metric'];z=x['maxima']
        a=standard.copy()
        a[keys]=[name,b.key,s]
        a[BE]=r.reshape(-1,5)
        a['adult']=a.adult.astype('i4');a['juvenile']=a.juvenile.astype('i4')
        a['tangencies']=a.tangencies.astype('i4')
        m=a.score>0
        a['solved']=(a.adult>0).astype('i4')
        a['solved_335']=(a.juvenile>0).astype('i4')
        a['touched']=(a.tangencies>0).astype('i4')
        assert ((a.score>=1.)==(a.solved>0)).all()
        assert ((a.score>=S335)==(a.solved_335>0)).all()
        chosen=a.loc[m,keys+['mass','mass_id','setting','core','motion','score']].copy()
        chosen[LAYERS]=z.reshape(-1,len(LAYERS))[m]
        for k in LAYERS[:4]:chosen[k]=chosen[k].astype('i4')
        picks.append(chosen)
        manifest.append(a.drop(columns='row_in_batch'))
        profile.append(a.groupby(['core','motion','setting','name','build','shape'],sort=False).agg(
            max_inverse=('score','max'),tested=('score','size'),touched=('touched','sum'),successful=('solved','sum'),
            at335=('solved_335','sum'),total_sites=('tangencies','sum'),valid=('adult','sum')).reset_index())
    return (pd.concat(x,ignore_index=True) for x in [manifest,picks,profile])
def pickle_csv(df,name):
    df.to_csv(BW2/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0,compresslevel=4))
def piece(ang,b,shape,kg,left,right,x,s0):
    O,p,q,d,u,v,w,t=geom();f=geom()[4:7]
    # Independent matrix composition and full support along the contact normal.
    r0,r1,r2=[Rotation.from_rotvec(h*g).as_matrix() for h,g in zip(ang,f)]
    a,c=map(float,SIZES[shape]);sides=np.array([a,1.,c])
    R1=r0@r1;R2=R1@r2
    n,m,_=b.lengths
    J=O+r0@(n*p);K=J+R1@(m*q+b.delta)
    V=np.array([O,J,K]);axis0=np.stack([u,r0@v,R1@w])
    hv,i=hand()
    h,_,cl,nm=arm.bones()[2]
    part=h[i[left]]*(1.-x)+h[i[right]]*x
    assert 'claw' in nm[cl[i[left]]] and cl[i[left]]==cl[i[right]]
    assert ((left==right and x==0.) or (0.<x<1. and connected_edges()[left,right]==1))
    D=K+R2@(part-O-p-q)
    rad=(kg/(4*np.pi*a*c*950/3))**(1/3)
    co=-D[1]/rad
    assert abs(co*co+s0*s0-1.)<1.e-11
    centre=np.array([D[0],0.,D[2]+rad*c*s0])
    half=D-centre
    normal=sc.direction(-half/sides**2)
    assert abs(np.linalg.norm(half/sides)-rad)<1.e-11
    slack=float(np.max((h-part)@(R2.T@normal)))
    assert abs(slack)<1.e-11,(slack,ang,b,left,right,x)
    assert centre[0]-a*rad>1.20 and centre[0]+a*rad<3.65 and centre[2]-c*rad> -HIPS+.04 and centre[2]+c*rad<-.12
    masks=hull('narrow')
    gap=float(np.max(masks[:,:3]@centre+masks[:,3]-rad*np.linalg.norm(masks[:,:3]*sides,axis=1)))
    assert gap>.04-1.e-12
    tr=np.cross(axis0,D-V)
    com=b.com();pos=np.array([O+r0@(com[0]-O),J+R1@(com[1]-O-p+b.delta),K+R2@(com[2]-O-p-q)])
    gr=np.triu(np.einsum('ijk,ik->ij',np.cross(pos[None,:,:]-V[:,None,:],[0.,0.,G0]),axis0))
    return dict(phi=np.rad2deg(np.arcsin(s0)),x=centre[0],z=centre[2],b=rad,kg=kg,kg_335=335*kg/MASS,
        point_x=D[0],point_y=D[1],point_z=D[2],part=nm[cl[i[left]]],vertex=int(i[left]),endpoint=int(i[right]),
        fraction=x,thorax=gap,theta1=np.rad2deg(ang[0]),theta2=np.rad2deg(ang[1]),theta3=np.rad2deg(ang[2]),
        support_error=slack),(tr,gr,half,normal)
def independent(q):
    builds={b.key:b for b in shifts()}
    cols=FIELDS_KEY+['setting']
    t=perf_counter();check=[];geom_records=[]
    for name,g in q.groupby('name',sort=False):
        angles=geometry(name)[1];cache={}
        for row in g.drop_duplicates(cols).itertuples(index=False):
            key=tuple(getattr(row,k) for k in FIELDS_KEY)
            b=builds[row.build]
            if key not in cache:
                a,terms=piece(angles[row.pose],b,row.shape,row.mass,row.vid,row.other,row.fraction,row.sine)
                assert abs(row.x-a['x'])<1.e-11 and abs(row.z-a['z'])<1.e-11
                geom_records.append(dict(zip(FIELDS_KEY,key))|a)
                cache[key]=terms
            tr,gr,half,normal=cache[key]
            v=condition(b,**CONDITIONS[row.setting])
            w=gr@v[4:]
            limits=TO*v[2];cap=v[1]*v[3]
            s,F=conic_effort(tr,w,limits,v[0],cap,half,normal,row.mass,True)
            u=(F[0]+F[1]*[1.,-1.,1.])*.5
            tor=tr@u+w
            n=u@normal;r=np.linalg.norm(u-n*normal)-v[0]*n
            assert max(abs(u[0]),abs(u[2]*2-row.mass*G0),r)<.001
            check.append(dict(zip(FIELDS_KEY,key))|dict(setting=row.setting,reconstructed=1./s['required'],squeeze=u[1],
                per_hand=u[2],reaction=n,tor0=tor[0],tor1=tor[1],tor2=tor[2],g0=w[0],g1=w[1],g2=w[2],
                mass_arm=v[4:].sum(),residual=r)|s)
        print(name,len(cache),len(check),round(perf_counter()-t,2),flush=True)
    c=pd.DataFrame(check);d=pd.DataFrame(geom_records)
    y=q[cols+['score']].merge(c[cols+['reconstructed']],on=cols,how='left',validate='m:1')
    gap=max(abs(y.score-y.reconstructed)/np.maximum(1.,abs(y.score)))
    assert len(y)==len(q) and np.isfinite(y.reconstructed).all() and gap<1.e-6
    return c,d,dict(entries=len(q),contacts=len(d),equilibrium=len(c),max_error=gap,
        primal=c.solver_primal.max(),dual=c.solver_dual.max(),gap=c.solver_gap.max(),states=c.solved.value_counts().to_dict(),
        edge=int((d.vertex!=d.endpoint).sum()),support=abs(d.support_error).max(),solve_seconds=perf_counter()-t)
def surface_review(d):
    builds={b.key:b for b in shifts()}
    r=[];t=perf_counter()
    with Meter(.5) as log:
        for j,(name,a) in enumerate(d.groupby('build',sort=False)):
            log.active=name
            r.append(postcheck(a,builds[name]))
            if j%10==0:print(j,name,len(a),round(perf_counter()-t,2),flush=True)
    v=pd.concat(r,ignore_index=True)
    # Real edges are valid even when all their endpoints have positive gaps.
    assert v.axis_clear.min()>0. and v.self.max()==0 and abs(v.mesh_gap).max()<1.e-10
    assert len(v)==len(d)
    return v,dict(meter=log.stats(),mesh=abs(v.mesh_gap).max(),axial=v.axis_clear.min(),contacts=len(v),time=perf_counter()-t)
def summarize():
    t=perf_counter()
    z,p,r=extract()
    print('cells',len(z),'picked',len(p),'unique',p[FIELDS_KEY+['setting']].drop_duplicates().shape,round(perf_counter()-t,2),flush=True)
    for x,k in [(z,'scores'),(p,'selected'),(r,'sensitivity')]:pickle_csv(x,k)
    select=z.query("core==1 and setting=='budget'")
    select.to_csv(BW2/'profiles.csv',index=False)
    c,d,audit=independent(p)
    print(audit,flush=True)
    pickle_csv(c,'conic')
    quality,geo=surface_review(d)
    pickle_csv(quality,'postures')
    put(BW2/'qa.json',dict(cells=len(z),solution=audit,geometry=geo,wall=perf_counter()-t))
    print('mesh',geo['mesh'],geo['axial'],flush=True)
if __name__=='__main__':summarize()