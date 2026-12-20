"""BP7 Direct lower-jaw clearance inside fully changing ecological communities."""
from deployment import *
import chord
from mouth_panel import DENSE
from bite_law import generated
import json
BP7=BH/'swept'
SIZE=28
N_BINS=8
DETAIL='gap drop X H radius nl rh ax az ground location seat generation trial prey pose linear length muscle arc grip score jaw hand challenge gain mode prey_kg'.split()
assert len(DETAIL)==SIZE
def checked(t=24,c=64,d=8):
    txt=switch(t,c,d)
    def replace(a,b):
        nonlocal txt
        if txt.count(a)!=1:raise ValueError((a,txt.count(a)))
        txt=txt.replace(a,b)
    replace(generated(),chord.option(DENSE))
    add=chord.build(DENSE)
    add=add[add.index('typedef struct {R x,y;} Point;'):add.index('ENTRY void articulate')]
    src=(ROOT/'src/sweep_gate.h').read_text()
    replace('INLINE Trial act(',add+'\n#define WIDTH_EVENT '+str(SIZE)+'\n'+src+'\nINLINE Trial act(')
    replace('R avail0,R avail1){','R avail0,R avail1,Archive arc){')
    replace('r(.68),r(.65));','r(.68),r(.65),null_arc);')
    replace('Memory m={{0}};Record d={0};','Archive null_arc={0};Memory m={{0}};Record d={0};')
    replace('U *pressure,int *victim,R *claim){','U *pressure,int *victim,R *claim,Archive arc){')
    replace('(R)n1/(2*CAP));','(R)n1/(2*CAP),arc);')
    replace('R *report,int gen,int patches){','''R *report,U *totals,U *record,R *bank,int bound,int step,int gen,int patches){''')
    replace('q[j]=hunt(&v[j],t,n0,n1,prey,p,h,shape,hits+z*PREY,victim+r,claim+r);','''Archive arc={totals+8*(2*z+k),record,bank,bound,z,slot+j,gen,(U)step};
          q[j]=hunt(&v[j],t,n0,n1,prey,p,h,shape,hits+z*PREY,victim+r,claim+r,arc);''')
    first=txt.index('      if(w.score>0. && p[C_EARLY]>.5){')
    last=txt.index('   }\n }\n if(w.score>0. && p[C_ACTION]',first)
    replace('w.eligibility=(H+radius','int level=-1,certified=-1,mode=(int)p[C_EARLY];R saved=0.;\n w.eligibility=(H+radius')
    first=txt.index('      if(w.score>0. && p[C_EARLY]>.5){')
    last=txt.index('   }\n }\n if(w.score>0. && p[C_ACTION]',first)
    txt=txt[:first]+'''      if(w.score>0.){
         level=0;
         if(mode>0 && mode<4){
            int dental_id;
            if(bite_check(gap,drop,b.nl,b.rh,mode,&dental_id))level=1;
            else{w.score=0.;w.pose=-1;}
         }else if(mode>=4){
            int full=(mode-1)%3+1;
            level=test_open(gap,drop,X,H,radius,b.nl,b.rh,geo.ax,geo.az,ground,full,5);
            if(level==5){certified=slot;saved=w.score;}
            if(level<5||mode>=7){w.score=0.;w.pose=-1;}
         }
      }
''' + txt[last:]
    replace('w.threshold=load;','''w.threshold=load;
 if(level>=0&&arc.counts){
    INCREASE(arc.counts+level);
    if(hand>0.)INCREASE(arc.counts+6);
    if(certified>=0){
       if(bite.force+pull(b,saved)*p[C_CONTACT]>=load)INCREASE(arc.counts+7);
       archive_gate(arc,t,certified,gap,drop,X,H,radius,b,geo,ground,bite.force,saved,load,j,mode,s,p,v.mass);
    }
 }''')
    return txt
@lru_cache(maxsize=4)
def kern(t,c,d,device,vector):
    txt=checked(t,c,d);names=KERNELS+['allele_probability','transmission']
    if device:return dict(zip(names,gpu(txt,names)))
    lib=cpu(txt,vector);result={k:getattr(lib,k) for k in names}
    for f in result.values():f.restype=None
    return result
class Dynamic(FreeUse):
    def __init__(self,case='trunk',device=True,cells=KEYS,cap=64,turns=24,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=kern(turns,cap,self.d,device,vector)
        self.geo=shape_files(case,device,False);self.sync()
    def store_events(self,limit=0,step=1):
        xp=self.xp
        self.total=xp.zeros((self.steps,self.w,self.d,2,N_BINS),'u4')
        self.book=xp.zeros(1,'u4')
        self.events=xp.empty((max(limit,1),SIZE),dtype='f8')
        self.limit,self.sample=limit,step
    def call(self,key,size,*a,**kw):
        if key=='encounter':
            a=(*a[:-1],self.total[self.index],self.book,self.events,self.limit,self.sample,a[-1])
        super().call(key,size,*a,**kw)
    def export(self):
        v=self.host(self.total)
        n=int(self.host(self.book)[0])
        if n>self.limit:raise OverflowError((n,self.limit))
        ev=self.host(self.events[:n])
        if n:
            order=np.lexsort((ev[:,13],ev[:,11],ev[:,10],ev[:,12]))
            ev=ev[order]
            assert np.isfinite(ev).all() and (np.diff(ev[:,:14],axis=0)!=0).any(axis=1).all()
        if self.limit>0 and self.sample==1:assert n==v[...,5].sum()
        return v,ev
def first_setting(i,cell=371,mode=2,active=True):
    return dict(block=cell,id=i,clock=1,transfer='selected',case='trunk',agency='obligate',cost=1.,
         market=True,social=True,neutral=False,relax=1.,shape='default',stage='all',guild='HR',filter=mode,
         use=('on' if active else 'off'),arm='main')
def initialize(s,h,n,offset=0):
    worlds=initialise(s,[h],n,step=offset)
    if h.get('control')=='gap':s.params[:,PARAM.index('gap')]=DEFAULT['gap']
    if h.get('rival','off')=='off':
        s.params[:s.w,PARAM.index('contact')]=0.
    elif h['rival']=='same':
        pass
    else:raise ValueError(h['rival'])
    return worlds
