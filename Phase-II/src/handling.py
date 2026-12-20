"""BX3. Inheritable geometry and a physically gated food claim in the 28-coordinate world."""
from reaction import *
from reaction_panel import MEAS
import parcels as pb
import anatomy as body0
from moments import decimal
from pathlib import Path
from functools import lru_cache
from scipy.special import expit
import re
BX=pb.BX
BURDEN=BH/'handling'
FIELDS_H=['ordinary_kg','challenge','undersize','exposed_kg','other_kg','geometric','capable','capacity_kg','held','protected_kg',
          'injury','work','effort','lost_kg','arm_length','allocation','use_probability','occupants']
GP=AG+['allocation','participation']
CONTROL=['access','threat','load_code','shape','mu','strength','tilt','alternative','voluntary','work','risk','development','meat_share','weight']
DEFAULTS=np.array([1.,.6,4.,1.,1.,1.,0.,0.,0.,1.,1.,.003,.08,1.])
assert len(DEFAULTS)==len(CONTROL)
SHAPE=16
ENTRY_HOLD=14
def blocks():
    """First moments and second moments of normalized modified arms.
    A single table includes both arms. The last three entries bound self-weight per kg per side.
    """
    a=np.zeros((len(pb.PERCENT)*len(pb.DELTA),SHAPE))
    for i,p,d,b in pb.types():
        col=a[i]
        col[0]=b.L
        C=pb.forward(b,np.zeros(3))[-1][0]
        L=b.lengths
        A=np.sum(L*body0.BASE[12:15])/pb.BASEM
        mass=b.mass()*1./A
        assert abs(mass.sum()-pb.BASEM)<1.e-12
        for j in range(3):
            v=pb.geom()[1+j];v=v/np.linalg.norm(v)
            x=L[j]*np.outer(v,v);y=(np.eye(3)-np.outer(v,v))/np.sqrt(A)
            cov=body0.V0[12+j]
            col[1:4]+=mass[j]*C[j]*[2.,0.,2.]
            col[4:7]+=2.*mass[j]*(C[j]**2+np.diag(x@cov@x.T))
            col[7:10]+=4.*mass[j]*np.diag(x@cov@y.T)
            col[10:13]+=2.*mass[j]*np.diag(y@cov@y.T)
        col[13:16]=get(pb.arcfile(i))['self_moment']
    return a
@lru_cache
def tables():
    d0=pd.read_csv(BX/'reference.csv')
    d=d0[d0.pose_index==1]
    dims=(len(pb.PERCENT)*len(pb.DELTA),len(pb.SCALES),len(pb.LOADS),len(pb.NORMALS))
    tab=np.zeros(dims+(ENTRY_HOLD,))
    labels=['stop','u','v']+sum([[s+str(j) for s in ('inward','up','gravity')] for j in range(3)],[])+['dx','pitch_margin']
    code=(d['index'].to_numpy(),np.searchsorted(pb.SCALES,d.ratio),np.searchsorted(pb.LOADS,d.kg),np.searchsorted(pb.NORMALS,d.tilt))
    tab[code]=d[labels].values
    assert np.count_nonzero(tab[...,0])==len(d)
    a=blocks()
    return tab,a
def code_body(t=24,c=64,d=8):
    txt=expression_program(t,c,d).split('/* BQ6 |')[0]
    assert '#define NBIO' not in txt
    # Remove the standalone assay, while retaining the original trophic and accounting code.
    txt=txt[:txt.index('ENTRY void philox_verify')]+txt[txt.index('#define PRED (2*CAP)'):]
    body=decimal((ROOT/'src/burden.h').read_text())
    early,late=body.split('typedef struct {R possible',1)
    late='typedef struct {R possible'+late
    def sub(old,new):
        nonlocal txt
        if txt.count(old)!=1:raise KeyError((old,txt.count(old)))
        txt=txt.replace(old,new)
    sub(' R kg,cx,cy,cz',' R arm_load,kg,cx,cy,cz')
    sub('INLINE Body getbody(const R *g){',early+'''
INLINE Body getbody(const R *g,const R *table){
 const R *part=table+arm_shape(g)*SHAPE_RECORD;
''')
    sub('al=EX(g[3]),am','al=part[0],am')
    sub('*(g[3]+g[4])','*(LN(al)+g[4])')
    sub('*g[3]+g[4]+','*LN(al)+g[4]+')
    a,b=txt.split(' R attachment=',1)
    q,r=b.split(' v.repair=',1)
    txt=a+' R attachment='+q.replace('g[3]','LN(b.al)')+' v.repair='+r
    # Inertial coefficients from the independently transformed shoulder chain.
    lines=[l for l in txt.splitlines() if '+=ma*' in l];assert len(lines)==5
    for l in lines:sub(l+'\n','')
    sub(' const R x=tx/M0,',''' const R ma_r=SQ(ma);
 q.arm_load=ma*ARM_M*.5;
 tx+=ma*part[1];ty0+=ma*part[2];tz+=ma*part[3];
 xx+=ma*(part[4]+ma_r*part[7]+ma*part[10]);
 yy+=ma*(part[5]+ma_r*part[8]+ma*part[11]);
 zz+=ma*(part[6]+ma_r*part[9]+ma*part[12]);
 const R x=tx/M0,''')
    sub(' v.neural+=p[C_ASSORT]*(sq(g[26])+sq(g[27]));','')
    # Extra founder variation is now controlled by the recipe exactly as for other loci.
    sub('if(j+l>=26 && k==0 && config[w*NP+C_KILL]<.5){\n                g[j+l]=x;continue;\n             }','')
    sub('typedef struct {\n const R *gene;',late+'''\ntypedef struct {
 R note[POST];
 const R *gene;''')
    sub('int gen,int slot,const R *env,Habitat h,const R *p){','int gen,int slot,const R *env,Habitat h,const R *p,const R *loci,const R *cfg){')
    sub('   u->b=getbody(u->gene);','   u->b=getbody(u->gene,loci);')
    sub('   u->l=demand(u->b,u->gene,env,h,p);','''   u->l=demand(u->b,u->gene,env,h,p);
   u->b.arm_load*=cfg[13];
   R code=10.*(arm_shape(u->gene)%15-7);
   u->l.repair+=cfg[11]*sq(code/70.);
   u->note[14]=u->b.al;u->note[15]=code;
   u->note[16]=cfg[8]>.5?sigmoid(u->gene[27]):1.;u->note[17]=1.;
''')
    sub('   U *pressure,int *victim,R *claim){','   U *pressure,int *victim,R *claim,int others,const R *cfg,const R *supply,const R *loci){')
    sub(' score_event(&a->acc,w,t);',''' if(w.stage==4)challenge(&w,a->gene,a->b,w.prey?B:A,a->s,t,others,cfg,supply,loci,a->note);
 score_event(&a->acc,w,t);''')
    sub('const R *spec,U *hits','const R *spec,const R *supply,const R *loci,const R *settings,R *returns,U *hits')
    sub('    int n0=nn[2],n1=nn[3];','''    const R *cfg=settings+CONSEQ*(w+(k==0?patches/DEM:0));
    int n0=nn[2],n1=nn[3];''')
    sub('slot+j,e,h,p);','slot+j,e,h,p,loci,cfg);')
    sub('hits+z*PREY,victim+r,claim+r);','hits+z*PREY,victim+r,claim+r,nn[1-k],cfg,supply,loci);')
    sub('       y[35]=v[j].gene[25];','''       y[35]=v[j].gene[25];
       R *dst=returns+((long long)z*PRED+slot+j)*POST;
       for(int f=0;f<POST;++f)dst[f]=v[j].note[f];''')
    txt+='''
ENTRY void handling_stats(const R *out,const U *pop,R *result,int n){
 LOOP(n){
    int w=i/(POST*2),g=i/POST%2,field=i%POST;
    R s=0.;
    for(int j=0;j<DEM;++j){
         int z=w*DEM+j,k=pop[4*z+g];
         for(int l=0;l<k;++l)s+=out[((long long)z*PRED+g*CAP+l)*POST+field];
    }
    result[i]=s;
 }
}
ENTRY void review_handling(const R *genes,const R *cfg,const int *what,const R *supply,const R *loci,R *out,int n){
 LOOP(n){
     const R *g=genes+i*NG;
     const R *p=cfg+i*CONSEQ;
     Body b=getbody(g,loci);
     b.arm_load*=p[13];
     int k=arm_shape(g);
     Hold h=affordable(b,k,what[2*i],what[2*i+1],p,supply,loci);
     R x[22]={b.kg,b.cx,b.cy,b.cz,b.yaw,b.pitch,b.roll,b.al,b.arm_load,b.w,k,
        h.possible,h.use,h.performance,h.squeeze,h.normal,h.tor0,h.tor1,h.tor2,h.own,h.friction,h.angle};
     for(int j=0;j<22;++j)out[i*22+j]=x[j];
 }
}
'''
    return txt
@lru_cache(maxsize=6)
def kernels_h(t,c,d,dev,vector):
    text=code_body(t,c,d)
    names=KERNELS+['allele_probability','transmission','handling_stats','review_handling']
    if dev:return dict(zip(names,gpu(text,names)))
    c=cpu(text,vector)
    z={k:getattr(c,k) for k in names}
    for k in z:z[k].restype=None
    return z
class Handler(FreeUse):
    def __init__(self,device=True,turns=24,cap=64,case='trunk',cells=KEYS,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=kernels_h(turns,cap,self.d,device,vector)
        self.base_geo=shape_files(case,device,False)
        self.hand_data=[self.xp.asarray(a) for a in tables()]
        self.sync()
    def allocate(self,worlds,clock=1):
        super().allocate(worlds,clock)
        self.settings=self.xp.asarray(np.tile(DEFAULTS,(2*self.w,1)))
        self.encounters=self.xp.empty((self.z,self.cap*2,len(FIELDS_H)))
        self.receipts=self.xp.empty((self.steps,self.w,2,len(FIELDS_H)))
        self.geo=self.base_geo+self.hand_data+[self.settings,self.encounters]
        return self
    def feed(self,log=None):
        super().feed(log)
        self.call('handling_stats',self.w*2*len(FIELDS_H),self.encounters,self.pop,self.receipts[self.index])
    def probe(self,g,cfg,what):
        n=len(g)
        a=self.xp.empty((n,22),'f8')
        u=[self.xp.asarray(v,dtype=h,order='C') for v,h in zip([g,cfg,what],['f8','f8','i4'])]
        self.call('review_handling',n,*u,*self.hand_data,a)
        return self.host(a)
if __name__=='__main__':
    print('characters',len(code_body()),tables()[0].shape,flush=True)
    for dev in [False,True]:
        s=Handler(dev)
        print('made',dev,flush=True)
        g=np.array([np.r_[G0,50.,0.]])
        g[:,5]=np.log(1.5)
        print(s.probe(g,DEFAULTS[None,:],[[1,4]]),flush=True)
