"""BE. Independent tensor, allocation, contact interpolation and pressure checks."""
from moments import *
from reach_dense import arrays,sample
from scipy.stats import qmc
SEED=261908
def cohort(power):
    z=qmc.Sobol(NG,seed=SEED).random_base2(power)
    c=qmc.Sobol(NG,seed=SEED+1).random_base2(power-3)>.5
    a=np.vstack([G0,np.where(np.eye(NG),MIN,G0),np.where(np.eye(NG),MAX,G0),MIN,MAX,np.where(c,MIN,MAX),MIN+z*(MAX-MIN)])
    return a
def full_ref(g):
    v=[];eig=[];minwt=[]
    for j in range(0,len(g),2048):
        z=g[j:j+2048]
        q=tensor(z)
        a=tensor(z,True)
        mass_expected=M0*np.exp(z[:,0])
        err=np.max(abs(q['kg']-mass_expected)/mass_expected)
        assert err<2.e-14 and np.min(q['w'])>0
        mineig=np.linalg.eigvalsh(a['I']).min()
        assert mineig>0 and a['wt'].min()>0
        # Local residual tissue check under each independent allocation.
        x,h,leg,al,am,ar,ag,tc,tw,tk,tl,tr,tm,nl,nm,fe,ft,vi,ol,la,mem,pref,stay,ind,so=readgenes(z)
        head_res=H*a['mult'][:,0]-(120.87040791406045+150.)*np.exp(2*h)
        neck_res=N*a['mult'][:,1]-np.exp(nl+h)*(62.*np.exp(nm)+19.)
        body_res=T*a['mult'][:,2]-a['pc']-(1556.3774513049614-PECT+375.)*q['w']
        arm_res=A*a['mult'][:,4]-np.exp(al)*(4.*np.exp(am)+2.*a['bone'])
        tail_res=Y*a['mult'][:,3]*(1-a['tail_fraction'])*(1.-93./(Y-370.))
        left=np.min([head_res,neck_res,body_res,arm_res,tail_res])
        assert left>0 and a['body_remain'].min()>0
        residual=head_res+neck_res+body_res+arm_res+tail_res+(L1+L2+L3-825.-625.-28.-12.-154.-139.-64.-30.)*q['w']
        assert np.max(abs(residual*a['r']+q['muscle']+q['mineral']-q['kg']))<1e-8
        v.append(np.column_stack([q[k] for k in FIELDS]))
        eig.append(mineig);minwt.append(left)
    return np.vstack(v),dict(min_inertia_eigenvalue=min(eig),min_local_residual_refkg=min(minwt))
def diff(val,ref):
    assert np.isfinite(val).all() and val.shape==ref.shape
    dx=abs(val-ref)
    return dict(max_abs=float(dx.max()),mean_abs=np.mean(dx),p99=float(np.quantile(dx,.99)),
        scaled_max=float(np.max(dx/np.maximum(abs(ref),1.))),mse=np.mean(dx**2))
def check_hand(g):
    pairs=[]
    with np.load(OUT/'reach'/'basis_fine.npz') as z:assert z['rows'].shape==(41,33,101,73,3)
    rows=pd.read_csv(B/'median_tooth.csv')
    a=allocate(g)
    u=np.exp(g[:,1]-g[:,8]);v=a['s']*np.exp(g[:,7])
    req=18/v
    y=rows.pressure_from_medians.values
    answer=np.column_stack([y[None,:]*u[:,None]**2,
        rows.F_N.mean()*u**2/np.interp(req,rows.depth_mm,rows.area_mm2),
        1300*a['s']**2*np.minimum.reduce([np.exp(g[:,4]),np.exp(g[:,6]+.5*g[:,4]),a['bone']**1.5])])
    for fp32 in [False,True]:
        realtype=np.float32 if fp32 else np.float64
        c=source(('contact.h','contact_test.h'),fp32)
        l=cpu(c);l.sites.restype=None;l.crown.restype=None
        ck,gk=gpu(c,['sites','crown'])
        x=np.ascontiguousarray(g,dtype=realtype);y0=np.empty_like(answer,dtype=realtype)
        l.crown(ptr(x),ptr(y0),ct.c_int(len(g)))
        yg=cp.empty_like(cp.asarray(y0));gk(((len(g)+127)//128,),(128,),(cp.asarray(x),yg,np.int32(len(g))))
        for path,m in [('cpu',y0),('gpu',yg.get())]:
            pairs.append(dict(test='teeth_and_pull',task=path,bits=32 if fp32 else 64,n=len(g),positive=np.sum((req>=1)&(req<=37)),**diff(m,answer)))
        for name in ['basis','narrow','shift','inner']:
            d,z=arrays(name);n=SEED
            x=qmc.Sobol(5,seed=n).random_base2(16)
            x=x*[2.,1.6,2.,1.44,2.16]+[.5,.4,-.4,.04,0.]
            v=qmc.Sobol(5,seed=n+4).random_base2(15)
            L=.5+2*v[:,0]
            w=np.stack([L,.4+1.6*v[:,1],L*(.34+.26*v[:,2]),.400676+L*(.18+.165*v[:,3]),L*(.12+.42*v[:,4])],1)
            x=np.vstack([x,w,[1.,1.,.50,.69,.32],[1.5,1.,.75,.85,.47],[.51,.5,.4,.61,2.],[2.01,1.5,-.42,.195,.48]])
            target=sample(name,x)
            z0=np.ascontiguousarray(x,dtype=realtype)
            ans=np.empty(len(x),dtype=realtype);p=cp.empty_like(cp.asarray(ans))
            l.sites(ptr(z0),ptr(ans),ct.c_int(len(x)),ptr(d),ptr(z))
            ck(((len(x)+127)//128,),(128,),(cp.asarray(z0),p,np.int32(len(x)),cp.asarray(d),cp.asarray(z)))
            for path,y in [('cpu',ans),('gpu',p.get())]:
                pairs.append(dict(test=name,task=path,bits=32 if fp32 else 64,n=len(x),positive=(target>0.).sum(),**diff(y,target)))
    return pd.DataFrame(pairs)
def run():
    export()
    g=cohort(17)
    print('design',len(g),flush=True)
    t=perf_counter();ans,limits=full_ref(g);t=perf_counter()-t
    limits['tensor_s']=t
    limits['n']=len(g);limits['seed']=SEED
    df=pd.DataFrame(ans,columns=FIELDS)
    df['muscle_fraction']=df.muscle/df.kg
    df['mineral_fraction']=df.mineral/df.kg
    df.quantile([0,.001,.05,.5,.95,.999,1]).T.to_csv(B/'bounds.csv')
    print(df[['kg','w','muscle_fraction','mineral_fraction','cx','hip','yaw']].agg(['min','max']))
    pairs=[]
    for bits in (64,32):
        v,w,t=compile_test(g,bits==32)
        limits['timing_'+str(bits)]=t
        for path,y in [('cpu',v),('gpu',w)]:
            for j,k in enumerate(FIELDS):
                pairs.append(dict(test=k,task=path,bits=bits,n=len(g),**diff(y[:,j],ans[:,j])))
    p=pd.DataFrame(pairs);p.to_csv(B/'tensor_audit.csv',index=False)
    print(p.groupby(['bits','task']).scaled_max.max(),flush=True)
    b=check_hand(g[:16384]);b.to_csv(B/'contact_audit.csv',index=False)
    print(b.groupby(['bits','test']).scaled_max.max(),flush=True)
    put(B/'limits.json',limits)
    for y in [p,b]:
        assert y[y.bits==64].scaled_max.max()<1e-8
        assert y[y.bits==32].scaled_max.max()<3.e-4
if __name__=='__main__':run()