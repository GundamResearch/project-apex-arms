"""AC. Stress-test tissue allocations from published, disparate reconstructions.
Retain each source mass. In controlled comparisons use its shares normalized
to the same total, moment arms, within-part covariance and reference functions.
"""
from limb_budget import *
from types import FunctionType
from lxml import etree
from zipfile import ZipFile
import openpyxl,re
from mechanics import base_swing
VOLUME=RAW/'BRV-100-1829-s006.xlsx'
SOURCE=RAW/'BRV-100-1829-s002.docx'
FILE='PMC12407065.1'
ROUT=OUT/'reconstruction'
def provenance():
    with ZipFile(SOURCE) as f:
        root=etree.fromstring(f.read('word/document.xml'),parser=etree.XMLParser(resolve_entities=False,no_network=True))
    ns={'w':root.nsmap['w']}
    def get_text(v):return ''.join(k.text or '' for k in v.findall('.//w:t',ns)).strip()
    rows=[[get_text(c) for c in t.findall('w:tc',ns)] for t in root.findall('.//w:tr',ns)]
    parts=[r for r in rows if r[0]=='Tyrannosaurus']
    assert parts[0][2]=='AMNH 5027' and 'MOR 555' in parts[0][3] and len(parts[1])==7
    return [int(re.search(r'^\d+',q)[0]) for q in parts[1][1:]]
def stan_transfer():
    r=etree.parse(RAW/'PMC3192160.1.xml',parser=etree.XMLParser(resolve_entities=False,no_network=True))
    def tab(k):
        v=r.findall('.//table-wrap')[k-1]
        assert v.findtext('label')=='Table '+str(k)
        return [[''.join(x.itertext()).strip() for x in tr] for tr in v.findall('.//tr')[1:]]
    assert 'BHI 3033' in tab(1)[2][0] and 'Stan' in tab(1)[2][0]
    masses={(k,v,d):float(m) for k,v,d,m,*_ in tab(4)+tab(5)}
    result={};raw=[]
    foot=BASE[[9,10,19,20]].sum()/BASE[[9,10,11,19,20,21]].sum()
    for name,light,_,_,heavy,*_ in tab(6):
        if name=='Jane':continue
        for mode,pub in [('min',float(light)),('max',float(heavy))]:
            g=[(0,1),(2,),(3,),(4,),(12,13,14,22,23,24),(5,6,15,16),(7,8,17,18),(9,10,19,20),(11,21)]
            a=[masses[name,k,'all' if k in ('Head','Forelimb') else mode] for k in ['Head','Neck','Body','Tail','Forelimb','Thigh','Shank','Foot']]
            raw.append(dict(specimen=name,model=mode,reported=pub,sum_segments=sum(a),residual=sum(a)-pub,metatarsal_fraction=foot))
            for v,lab in ([(foot,''),(.40,'_met40'),(.85,'_met85')] if name=='Stan' else [(foot,'')]):
                B=np.empty(25)
                for ids,val in zip(g,[*a[:-1],v*a[-1],(1.-v)*a[-1]]):
                    B[list(ids)]=val*BASE[list(ids)]/BASE[list(ids)].sum()
                assert abs(B.sum()-sum(a))<1.e-8
                result[name+'_'+mode+lab]=(pub,B*M0/B.sum())
    return result,raw
@lru_cache(maxsize=1)
def catalogue():
    book=openpyxl.load_workbook(VOLUME,read_only=True,data_only=True)
    group=[(0,1),(2,),(3,),(4,),(12,22),(13,23),(14,24),(5,6,15,16),(7,8,17,18),(9,10,19,20),(11,21)]
    assert sorted([i for a in group for i in a])==list(range(25))
    total=list(book['Total body mass summaries'].values)
    def col(tab):
        i=tab[0].index('Tyrannosaurus')
        return [v[i] for v in tab]
    reported=col(total)[1:7]
    rounded=provenance()
    assert np.max(abs(np.array(rounded)-np.array(reported)))<.51
    catalog={'Sellers':(M0,BASE.copy())}
    for mode,suffix,k in [('allo','allo',0),('iso','iso',3)]:
        v=col(list(book['Hull volumes & expansions '+suffix].values))
        # Row 34 indicates minimum-hull metatarsal volume for the bird models.
        for name,idx in [('Pref',0),('NAS',1),('Bird',2)]:
            factor=reported[k+idx]
            rows=col(list(book['Segment Mass % '+name+' '+suffix.title()+' Models'].values))
            mass=np.array([rows[j-1]*factor for j in (2,3,4,5,6,7,8,10,11,12)])
            if name in ('Bird','Pref'):
                foot_axis=v[10]*2000.;toe=v[32]*2000.
            else:foot_axis=v[48]*2000.;toe=v[49]*2000.
            # Validate before transferring any toe allocation.
            assert abs(foot_axis+toe-mass[-1])<1.e-4,(name,suffix,foot_axis,toe,mass[-1])
            raw=np.r_[mass[:-1],foot_axis,toe]
            assert abs(raw.sum()/factor-1.)<1.e-6,(suffix,name,raw.sum(),factor)
            w=np.empty(25)
            for j,ids in enumerate(group):
                weights=BASE[list(ids)]
                w[list(ids)]=raw[j]*weights/weights.sum()
            w*=M0/w.sum()
            catalog[mode+'_'+name]=(factor,w)
    book.close()
    catalog.update(stan_transfer()[0])
    return catalog
def using_base(function,B):
    """Reuse the exact polynomial constructor with another read-only weight vector.
    Copy the function's namespace locally. The existing simulator is unchanged."""
    f=function.__wrapped__
    return FunctionType(f.__code__,dict(f.__globals__,BASE=B),f.__name__,f.__defaults__,f.__closure__)()
@lru_cache(maxsize=8)
def prepare_B(name):
    total,B=catalogue()[name]
    c=B@P0/M0
    y0=B@((P0[:,0]-c[0])**2+(P0[:,1]-c[1])**2+V0[:,0,0]+V0[:,1,1])
    j0=0.
    for side in ['Right','Left']:
        hip=seg(side,'Hip')
        for k,s in enumerate(TAG):
            if s.startswith(side) and any(t in s for t in ['Thigh','Shank','Tarsus','PesDigits']):
                j0+=B[k]*((P0[k,0]-hip[0])**2+(P0[k,2]-hip[2])**2+V0[k,0,0]+V0[k,2,2])
    Q=using_base(moments,B);T=using_base(thigh_only,B)
    if name=='Sellers':
        np.testing.assert_allclose([y0,j0,c[0]],[I0,base_swing(),C0[0]],atol=1.e-8,rtol=1.e-12)
    return total,B,c,y0,j0,Q,T
def describe_B(name):
    mass,B,c,y0,j0,_,_=prepare_B(name)
    return dict(reference=name,original_mass=mass,scaled_mass=B.sum(),thigh=B[THIGH].sum(),distal=B[DIST].sum(),
        toes=B[[11,21]].sum(),head=B[:2].sum(),trunk=B[3],tail=B[4],share_distal=B[DIST].sum()/M0,
        five_percent_tissue=B[DIST].sum()*(1.05**(5/3)-1),cm_x=c[0],cm_z=c[2],yaw=y0,swing=j0)
def constructed(a,t,b,name):
    if a.w.tail!=0. or b.proxy!='diagonal':raise ValueError('use centred or separate studies')
    q=charged(a,t,b)
    total,B,c,y0,j0,Q,T=prepare_B(name)
    v=q.m.table
    v[2:6]=[B[:2].sum(),B[2],a.w.balance/B[3:].sum(),(1.-a.w.balance)/B[3]]
    v[8:11]=[c[0],y0,j0]
    v[30]=B[DIST].sum()/B[3]
    v[36:204]=Q.ravel()
    k=204+2*a.n+a.m.G+9
    v[k]=B[DIST].sum()/B[THIGH].sum()
    v[k+3:k+31]=T
    return q
def full(w,name,y,b):
    """Second derivation, applying the affine map to each region explicitly."""
    total,B,c0,yaw0,swing0,*_=prepare_B(name)
    x,h,z=y.T;n=len(x);s=np.exp(x/3);mh=np.exp(2*h);mn=np.exp(h)
    d=np.exp(w.distal*x+z)
    loss=B[:2].sum()*(mh-1.)+B[2]*(mn-1.)
    w0=1.-loss*w.balance/B[3:].sum()
    wt=w0-loss*(1.-w.balance)/B[3]
    u=d**b.power-1.
    if not b.equal:raise ValueError
    v=np.where(abs(u)<=.25,u,np.sign(u)*(.25+.50*np.tanh(2.*(abs(u)-.25))))
    added=B[DIST].sum()*w0*v
    trunk=wt-(1.-b.thigh)*added/B[3]
    th=w0-b.thigh*added/B[THIGH].sum()
    di=w0*(1.+v)
    assert min(wt.min(),th.min(),trunk.min(),di.min())>0.
    alpha=np.ones(n)
    weight=np.zeros((n,len(B)))
    P=np.zeros((n,len(B),3));diag=np.zeros_like(P)
    sideaxis=np.array([1.,0.,0.]);zero=np.zeros(3)
    def reg(j,pivot,axis,long,mass,offset=0.):
        T=np.outer(axis,axis)
        A=long[:,None,None]*T+np.sqrt(mass/long)[:,None,None]*(np.eye(3)-T)
        weight[:,j]=B[j]*mass
        P[:,j]=pivot+(A@(P0[j]-pivot))+offset
        diag[:,j]=(A@V0[j]@A.swapaxes(1,2)).diagonal(axis1=1,axis2=2)
    for j in [0,1]:reg(j,np.array([3.74,0.,.05]),sideaxis,alpha,mh)
    for j,u0 in [(2,mn),(3,trunk),(4,w0)]:reg(j,zero,sideaxis,alpha,u0)
    for side in ('Right','Left'):
        hip,knee,ank,mtp=[seg(side,n) for n in ['Hip','Knee','Ankle','MTP']]
        for part,a,b1,length,share,offset in [('Thigh',hip,knee,alpha,th,zero),('Shank',knee,ank,d,di,zero),('Tarsus',ank,mtp,d,di,ank-knee)]:
            axis=(b1-a)/np.linalg.norm(b1-a)
            for suffix in ['Prox','Dist']:reg(INDEX[side+part+suffix],a,axis,length,share,(d-1.)[:,None]*offset)
        reg(INDEX[side+'PesDigits'],mtp,sideaxis,alpha,w0,(d-1.)[:,None]*(mtp-knee))
        for part in ['Arm','Forearm','Hand']:
            j=INDEX[side+part];reg(j,P0[j],sideaxis,alpha,w0)
    np.testing.assert_allclose(weight.sum(1),M0,rtol=0.,atol=2.e-10)
    assert weight.min()>0.
    cm=(weight[:,:,None]*P).sum(1)/M0
    yaw=(weight*((P[:,:,:2]-cm[:,None,:2])**2+diag[:,:,:2]).sum(2)).sum(1)
    swing=0.
    for side in ['Right','Left']:
        ids=[j for j,t in enumerate(TAG) if t.startswith(side) and any(k in t for k in ['Thigh','Shank','Tarsus','PesDigits'])]
        dx=P[:,ids]-seg(side,'Hip')
        swing=swing+(weight[:,ids]*((dx*dx+diag[:,ids])[:,:,[0,2]]).sum(2)).sum(1)
    L=1.-(d-1.)*(seg('Right','MTP')-seg('Right','Knee'))[2]/H0
    capacity=w0*(th/w0)**b.muscle
    turn=capacity*yaw0/yaw/s**2
    acc=capacity/(s*L);su=s*cm[:,0]/(c0[0]*w0*(th/w0)**b.load)
    bend=s*d**2.5/di**1.5
    return dict(bite_N=F0*s*s*mh,turn_rel=turn,acc_rel=acc,hip_m=s*H0*L,swing_rel=swing/swing0/L**2,
        cot_J_kg_m=90.284*(100*H0*L*s)**(-.77),support_rel=su,bend_rel=bend,torso_factor=trunk/wt,thigh_factor=th/w0,
        extra_kg=added*s**3,cm_x=s*cm[:,0],yaw=s**5*yaw,swing=s**5*swing)
def verify():
    w=BASELINE
    a=Factorization(basis(w,designs()['log']))
    t=.9*a.bounds('local').lower+.1*a.t
    out=[]
    rng=np.random.default_rng(3351231)
    for name in catalogue():
        for f in [0.,.5,1.]:
            b=Budget(5/3,thigh=f,trunk=1.)
            q=constructed(a,t,b,name)
            y=np.vstack([np.zeros(3),rng.uniform(*q.m.bounds.T,(512,3))])
            v=full(w,name,y,b)
            c=q.m.evaluate(y);u,r,s=response(w,*y.T,v)
            a0=s[:,None]*shifted(t,u[:,None]-a.a0)*shifted(a.s-t,r[:,None]-a.b0)
            m=np.column_stack([a0,v['turn_rel'],v['bend_rel'],v['support_rel'],v['hip_m'],v['torso_factor']*w.maxintake*np.exp(.9*y[:,0])])
            k=np.column_stack([c[:,:a.n],c[:,2*a.n+3:2*a.n+6],c[:,2*a.n+7],c[:,2*a.n+1]])
            er=abs(m/k-1.).max()
            assert er<1.e-11
            assert abs(c[0,:2*a.n+2]-a.reference[:2*a.n+2]).max()<1.e-12
            if name=='Sellers':
                np.testing.assert_allclose(c,benchmark(a,t,y,b),rtol=1.e-12,atol=1.e-12)
                np.testing.assert_allclose(c,charged(a,t,b).m.evaluate(y),rtol=1.e-12,atol=1.e-12)
            out.append(dict(reference=name,thigh=f,n=len(y),max_error=er))
    return out
def save():
    ROUT.mkdir(exist_ok=True)
    rows=[describe_B(k) for k in catalogue()]
    dump(ROUT/'template.csv',rows)
    dump(ROUT/'audit_hutchinson.csv',stan_transfer()[1])
    dump(ROUT/'regional.csv',[dict(reference=k,body=tag,reassigned_kg=v[j]) for k,(_,v) in catalogue().items() for j,tag in enumerate(TAG)])
    print(pd.DataFrame(rows)[['reference','original_mass','thigh','distal','toes','share_distal','five_percent_tissue','yaw']].round(4).to_string(index=False))
    checks=verify()
    print(max(q['max_error'] for q in checks));dump(ROUT/'verification.csv',checks)
if __name__=='__main__':save()