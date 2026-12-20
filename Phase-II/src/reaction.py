"""BQ6. Endogenous cue-driven development and within-life learning."""
from deployment import *
from bounded import rewrite
from moments import decimal
from functools import lru_cache
from windows_apex import TICKS
BQ6=BH/'norms'
AXES=AG+['gain_slope','memory_slope']
CUES=['zero','density','rival','prey','coin','exact','climate','scrambled','heavy']
FIELDS0=['basal_gain','basal_retention','signal','gain','retention','low_gain','low_retention','high_gain','high_retention','sq_gain','sq_retention','n']
ACTIONS=['reverse','no_slope','natural']
PREVIEW=[0,7,31,79,175,263]
def assemble():
    return tuple(('assay.h','arena.h','ledger.h','snapshot.h','transmit.h'))
def expression_program(t,c,d):
    txt=rewrite(add_record(program(assemble(),False,t,c,d)))
    assert txt.count('C_ASSORT')==1 and txt.count('C_ACTION')==1 and txt.count('C_NICHE')==1
    def one(a,b):
        nonlocal txt
        if txt.count(a)!=1:raise KeyError(a)
        txt=txt.replace(a,b)
    one('#define NG 26\n','#define NG 28\n')
    one('#define PWIDTH (2*NG+ITEMS+10)','#define PWIDTH (2*26+ITEMS+10)')
    one('int area=k<2?NG:HQ;','int area=k<2?26:HQ;')
    one('v.overhead=p[C_ARMCOST]','v.neural+=p[C_ASSORT]*(sq(g[26])+sq(g[27]));\n v.overhead=p[C_ARMCOST]')
    one('INLINE int true_site(','''INLINE R land_quality(Stream s,int actual){
 s.id=actual?0xffffffe3u:0xffffffe4u;
 return (R)(blocks(s,9009).a>>31);
}
INLINE int true_site(''')
    one('return uniform(mix)<p[C_PREDICTABLE]?anchor:(int)(iid>>31);','''R chance=p[C_NICHE]>1.5?land_quality(s,1):p[C_PREDICTABLE];
 return uniform(mix)<chance?anchor:(int)(iid>>31);''')
    # Remove inherited founding spread just for the two slope genes when requested.
    assert txt.count('C_KILL')==1
    one('R x=b[0];','''R x=b[0];
             if(j+l>=26 && k==0 && config[w*NP+C_KILL]<.5){
                g[j+l]=x;continue;
             }''')
    txt+='\n'+decimal((ROOT/'src/plasticity.h').read_text())
    return txt
@lru_cache(maxsize=6)
def plastic_kernels(t,c,d,device,vector):
    code=expression_program(t,c,d)
    keys=KERNELS+['allele_probability','transmission','express','restore','express_stats','projected_birth']
    if device:return dict(zip(keys,gpu(code,keys)))
    lib=cpu(code,vector)
    out={k:getattr(lib,k) for k in keys}
    for f in out.values():f.restype=None
    return out
class Plastic(FreeUse):
    def __init__(self,device=True,turns=24,cap=64,case='trunk',cells=KEYS,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=plastic_kernels(turns,cap,self.d,device,vector)
        self.geo=shape_files(case,device,False);self.sync()
        self.points=PREVIEW;self.pulse=False
    def allocate(self,worlds,clock=1):
        super().allocate(worlds,clock)
        self.bio=self.xp.empty((self.z,self.cap,len(FIELDS0)))
        self.pattern=self.xp.empty((self.steps,self.z,len(FIELDS0)))
        self.future=self.xp.zeros((len(self.points),self.z,3,2))
        self.queue=self.xp.empty((self.z,2))
        self.scratch=self.xp.empty((1,),dtype='f8')
        self.rate=self.params[:self.w,PARAM.index('fecund')].copy()
        return self
    def express(self,action):
        self.call('express',self.z*self.cap,self.pool,self.pop,self.seeds,self.params,self.bio,self.scratch,self.index,action)
    def clear(self):self.call('restore',self.z*self.cap,self.pool,self.bio)
    def feed(self,log=None):
        j=self.index
        if self.pulse:self.params[:self.w,PARAM.index('fecund')]=self.rate*(.35 if j%32==30 else 1.)
        # Counterfactual, then baseline last. hits and all live data are reset before each call.
        survey=j in self.points
        for a in ([-1,0,1] if survey else [1]):
            self.express(a)
            super().feed(log if a==1 else None)
            self.clear()
            if survey:
                self.call('projected_birth',self.z,self.fert,self.road[j],self.queue)
                self.future[self.points.index(j),:,1+a]=self.queue
        self.call('express_stats',self.z*len(FIELDS0),self.bio,self.pattern[j])
    def births(self):return self.host(self.future).reshape(len(self.points),self.w,self.d,3,2).sum(2).transpose(1,0,2,3)
    def response(self):
        y=self.host(self.pattern).reshape(self.steps,self.w,self.d,len(FIELDS0))
        return y.sum(2)
