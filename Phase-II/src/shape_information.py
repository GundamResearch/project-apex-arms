"""Post hoc scope audit for X. Include variation in all three traits.
Bound continuous rectangular sets by interval evaluation of the anatomy.
This is a numerical enclosure check, not a machine-verified proof.
"""
from information_trial import *
from mechanics import BASE,P0,V0,JOINT,TAG,INDEX,M0,H0,I0,C0,seg
from math import ceil
import itertools
@dataclass
class Band:
    lo:object
    hi:object
    __array_priority__=1000
    def __post_init__(self):
        if np.any(self.lo>self.hi):raise ArithmeticError('interval')
    @classmethod
    def widen(cls,l,h):
        return cls(np.nextafter(l,-np.inf),np.nextafter(h,np.inf))
    def __neg__(self):return Band(-self.hi,-self.lo)
    def __add__(self,b):
        if isinstance(b,Band):return Band.widen(self.lo+b.lo,self.hi+b.hi)
        return Band.widen(self.lo+b,self.hi+b)
    def __sub__(self,b):return self+(-b)
    def __rsub__(self,b):return -self+b
    def __mul__(self,b):
        if isinstance(b,Band):
            v=[x*y for x in [self.lo,self.hi] for y in [b.lo,b.hi]]
            return Band.widen(np.minimum.reduce(v),np.maximum.reduce(v))
        return Band.widen(np.minimum(self.lo*b,self.hi*b),np.maximum(self.lo*b,self.hi*b))
    def positive(self):
        if np.min(self.lo)<=0.:raise ArithmeticError('nonpositive interval')
    def __truediv__(self,b):
        if isinstance(b,Band):
            b.positive()
            return self*Band.widen(1./b.hi,1./b.lo)
        return self*(1./b)
    __rmul__=__mul__
    __radd__=__add__
    def sq(self):
        a=self.lo*self.lo;b=self.hi*self.hi
        return Band.widen(np.where((self.lo<0.)&(self.hi>0.),0.,np.minimum(a,b)),np.maximum(a,b))
    def exp(self):return Band.widen(np.exp(self.lo),np.exp(self.hi))
    def log(self):
        self.positive();return Band.widen(np.log(self.lo),np.log(self.hi))
    def sqrt(self):
        self.positive();return Band.widen(np.sqrt(self.lo),np.sqrt(self.hi))
def enclose(a,x,h,z):
    w=a.w
    d=(z+x*w.distal).exp()
    H=(h*2.).exp();N=h.exp()
    loss=(H-1.)*(BASE[0]+BASE[1])+(N-1.)*BASE[2]
    r=1.-loss*(w.balance/BASE[3:].sum())
    rb=r-loss*((1.-w.balance)/BASE[3])
    t=np.exp(w.tail)
    c=Band(1.,1.)
    L=np.array([1.,0.,0.])
    origin=np.zeros(3)
    regions=[]
    for j in range(2):regions.append((j,c,N,H,np.array([3.74,0.,.05]),L,None))
    regions.extend([(2,c,N.sqrt(),N,origin,L,None),(3,c,rb.sqrt(),rb,origin,L,None),
        (4,Band(t,t),(r/t).sqrt(),r,np.array([-.58,0.,0.]),L,None)])
    for side in ['Right','Left']:
        hip,knee,ank,mtp=[seg(side,s) for s in ['Hip','Knee','Ankle','MTP']]
        for sec,a0,b0,sy,off in [('Thigh',hip,knee,c,None),('Shank',knee,ank,d,None),('Tarsus',ank,mtp,d,ank-knee)]:
            axis=(b0-a0)/np.linalg.norm(b0-a0)
            for s in ['Prox','Dist']:
                regions.append((INDEX[side+sec+s],sy,(r/sy).sqrt(),r,a0,axis,off))
        regions.append((INDEX[side+'PesDigits'],c,r.sqrt(),r,mtp,L,mtp-knee))
        for s in ['Arm','Forearm','Hand']:
            j=INDEX[side+s]
            regions.append((j,c,r.sqrt(),r,P0[j],L,None))
    assert sorted(q[0] for q in regions)==list(range(25))
    A=0.;sx=[0.,0.]
    for j,sy,tr,fac,pivot,axis,offset in regions:
        proj=np.outer(axis,axis)
        orth=np.eye(3)-proj
        var=V0[j];m=fac*BASE[j]
        v=P0[j]-pivot
        for k in [0,1]:
            px=proj[k];nx=orth[k]
            centroid=sy*float(px@v)+tr*float(nx@v)+float(pivot[k]-C0[k])
            if offset is not None:centroid=centroid+(d-1.)*float(offset[k])
            moment=sy.sq()*float(px@var@px)+tr.sq()*float(nx@var@nx)+(tr*sy)*float(2.*(px@var@nx))
            A=A+m*(centroid.sq()+moment)
            sx[k]=sx[k]+m*centroid
    Y=A-(sx[0].sq()+sx[1].sq())/M0
    turn=r.log()+np.log(I0)-Y.log()-x*(2./3.)
    L=(1.-(d-1.)*float((seg('Right','MTP')-seg('Right','Knee'))[2]/H0))
    acc=r.log()-x/3.-L.log()
    u=(turn*(.7*w.turn_gain)+acc*.3)*w.turnslope-a.a0
    # Mechanical bite scales exactly with exp(2x/3+2h). Control shift vanishes at 0.
    v=(x*(w.inc*w.exp_bite+1.-w.inc)+h*(2.*w.inc*w.head_eff))*w.biteslope-a.b0
    return u+Band(-1.e-10,1.e-10),v+Band(-1.e-10,1.e-10)
def split_cells(span,head,leg,n=8):
    e=[np.linspace(l,h,n+1) if h>l else np.array([l,h]) for l,h in [np.log([1.-span,1.+span]),[-head,head],[-leg,leg]]]
    p=np.array(list(itertools.product(*[range(len(y)-1) for y in e]))).T
    return [Band(y[k],y[k+1]) for k,y in zip(p,e)]
def angle_bound(a,td,tu,u,v):
    def diff(x,y):return log_prob(a.s,td,x[:,None],y[:,None])-log_prob(a.s,tu,x[:,None],y[:,None])
    delta=np.maximum(abs(diff(u.lo,v.hi)),abs(diff(u.hi,v.lo)))
    best=np.maximum(log_prob(a.s,td,u.hi[:,None],v.hi[:,None]),log_prob(a.s,tu,u.hi[:,None],v.hi[:,None]))
    val=float((angular(np.exp(best))-angular(np.exp(best-delta))).max())
    return val+2.e-12
def assess(a,td,tu,span,h,z,n,checks=1):
    bands=split_cells(span,h,z,n)
    u,v=enclose(a,*bands)
    g=np.random.default_rng(739241)
    largest=0.
    for i in range(checks):
        def point(b):return g.uniform(b.lo,b.hi)
        y=np.column_stack([point(b) for b in bands])
        U,V,_=a.mv(y)
        assert (u.lo<=U).all() and (u.hi>=U).all() and (v.lo<=V).all() and (v.hi>=V).all()
        gap=abs(angular(np.exp(log_prob(a.s,td,U[:,None],V[:,None])))-angular(np.exp(log_prob(a.s,tu,U[:,None],V[:,None]))))
        largest=max(largest,gap.max())
    top=angle_bound(a,td,tu,u,v)
    c=np.array(list(itertools.product(np.log([1.-span,1.+span]),[-h,h],[-z,z])))
    U,V,_=a.mv(c)
    p=np.exp(log_prob(a.s,td,U[:,None],V[:,None]));q=np.exp(log_prob(a.s,tu,U[:,None],V[:,None]))
    d=abs(angular(p)-angular(q))
    i,j=np.unravel_index(d.argmax(),d.shape)
    assert top>=max(largest,d.max())
    rho=np.cos(top)
    return dict(margin=span,h_bound=h,z_bound=z,n=n,blocks=len(u.lo),angle_bound=top,corner_gap=d.max(),
        gap_ratio=top/d.max()-1.,samples=checks*len(u.lo),random_gap=largest,necessary=ceil(np.log(.19)/(2.*np.log(rho))-1.e-5),
        sufficient=enough(p[i,j],q[i,j]),corner=int(i),cell=int(j),U_min=u.lo.min(),U_max=u.hi.max(),V_min=v.lo.min(),V_max=v.hi.max())
def main():
    rows=[]
    for kind,style in [('local','log'),('label','ends')]:
        a=Factorization(basis(BASELINE,designs()[style]))
        b=a.bounds(kind)
        td=.9*b.upper+.1*a.t;tu=.9*b.lower+.1*a.t
        for span in [.05,.10,.20]:
            for h,z in [(0.,0.),(.03,.02),(.06,.04),(.12,.08)]:
                for n in ([4,10,20] if h else [64,1024]):
                    r=assess(a,td,tu,span,h,z,n,2)
                    rows.append(dict(spectrum=style,**r))
    f=pd.DataFrame(rows)
    f.to_csv(RX/'shape_check.csv',index=False)
    print(f[f.n.isin([20,1024])][['spectrum','margin','h_bound','gap_ratio','necessary','sufficient','samples']].round(5).to_string(index=False))
if __name__=='__main__':main()