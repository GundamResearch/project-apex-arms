"""CM. Direct interception by every pursuing individual. Use the 28+6 engine and CH control tapes."""
import pursuit as cl
from evasion_panel import *
CM=BH/'tracking'
def compiled_cm(t=24,c=64,d=8,trace=False):
    source=text_ch(t,c,d)
    def sub(a,b):
        nonlocal source
        if source.count(a)!=1:raise ValueError(a,source.count(a))
        source=source.replace(a,b)
    for label in ['GAIT','ACTION','SMOOTH','MOUTH','DISP','GUARD','ASSORT','DOSE','SELECTION']:
        assert source.count('C_'+label)==1
    sub('typedef struct { R q[4]; } Memory;', (ROOT/'src/pursuit.h').read_text()+'\n#define APX_NOSE '+str(cl.an.REF['head_x'])+'\n'+
         (ROOT/'src/live_approach.h').read_text()+'\ntypedef struct { R q[6]; } Memory;')
    sub('i<4;++i)m->q[i]*=keep;','i<6;++i)m->q[i]*=keep;')
    sub('INLINE R best_value(Memory m,int j){return high(m.q[2*j],m.q[2*j+1]);}',
        '''INLINE R best_value(Memory m,int j,const R *p){
         R side=high(m.q[3*j],m.q[3*j+1]),straight=m.q[3*j+2];
         return p[C_MOUTH]<.5?straight:p[C_MOUTH]<1.5?side:high(side,straight);
        }''')
    sub('best_value(m,1)-best_value(m,0)','best_value(m,1,p)-best_value(m,0,p)')
    sub(' if(best!=anchor)v.speed*=1.-p[C_THERMAL_SIZE];','')
    a=source.index(' // Microtopography');b=source.index(' Jaw bite=',a)
    policy=(ROOT/'src/live_policy.h').read_text().replace(' Passage reach=', ' if(best!=anchor)v.speed*=1.-p[C_THERMAL_SIZE];\n Passage reach=')
    source=source[:a]+policy+'\n'+source[b:]
    sub('m.arm=w.prey*2+w.route','m.arm=w.prey*3+w.route')
    sub('m.arm=(int)(a.a>>30);','m.arm=(int)draw(a.a,6);')
    sub('d->indirect+=z.route','d->indirect+=(z.route!=2)')
    # Unused summary slots are renamed below, not used in selection or diagnostics of the CH ledger.
    sub('d->force+=z.force;d->arm+=z.arm_N;','d->force+=z.cost;d->arm+=z.feedback;')
    sub('d->qp+=z.score','d->qp+=z.paid')
    if trace:
        sub('score_event(&a->acc,w,t);','''if(t==0){
            R mark[14]={w.stage,w.prey,w.route,w.micro,w.work,w.paid,w.p1,w.feedback,w.cost,w.utility,
                        w.prey?B.speed:A.speed,w.prey?B.mass:A.mass,w.prey?B.flight:A.flight,w.prey?B.defense:A.defense};
            for(int j=0;j<14;j++)a->note[j]=mark[j];
        }
        score_event(&a->acc,w,t);''')
        sub('for(int t=0;t<TURNS;++t){\n       Update q[WIDTH];','for(int t=0;t<1;++t){\n       Update q[WIDTH];')
        sub('    challenge(&w,a->gene,a->b,w.prey?B:A,a->s,t,others,cfg,supply,loci,a->note);','')
    return source+'\n'+(ROOT/'src/live_tally.h').read_text()
SUMMARY_CM='hunters seen pursued contact kill awarded work terminal_work lateral sided early early_match late late_match unknown bad harm fresh need neuro'.split()
@lru_cache(maxsize=8)
def kernels_cm(t,c,d,device,vector,trace):
    src=compiled_cm(t,c,d,trace)
    names=KERNELS+['allele_probability','transmission','handling_stats','review_handling','cc_toggle','ch_other','ch_stats','count_cm']
    if device:return dict(zip(names,gpu(src,names)))
    lib=cpu(src,vector)
    values={k:getattr(lib,k) for k in names}
    for k in values:values[k].restype=None
    return values
def condition_cm(label='flexible',block=276,lag=.75,library=2,course=15.,cue=0.,law=0,step=.125,travel=0.,kinetic=1.,benefit=False,extras=None,**kw):
    assert step in [.25,.125,.0625] and 0<=lag<=1.25 and lag/step==round(lag/step) and library in range(3)
    assert 0.<=cue<=1. and law in (0,1,2) and 0.<=travel<=1.
    more=dict(gait=step,action=lag,mouth=float(library),guard=cue,smooth=float(law),disp=course,assort=travel,
        dose=kinetic,selection=float(benefit))
    return condition_ch(label,block,extras=extras,**kw)|dict(physical=more)
class Direct(Escape):
    def __init__(self,device=True,turns=24,cap=64,case='trunk',cells=KEYS,vector=True,trace=False):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=kernels_cm(turns,cap,self.d,device,vector,trace)
        self.base_geo=cm.shape_files(case,device,False)
        self.hand_data=[self.xp.asarray(a) for a in tables_m()]
        self.sync()
        self.select('active','attached')
    def allocate(self,worlds,clock=1):
        # Keep demographic, mating, geographic inputs intact at all times. The C slots
        # are overlaid only in the buffer sent to the encounter engine.
        super().allocate(worlds,clock)
        self.expenditure=self.xp.empty((self.steps,self.w,2,len(SUMMARY_CM)),self.dt)
        self.trajectory_parameters=self.params.copy()
        for k,v in self.current['physical'].items():
            self.trajectory_parameters[:,PARAM.index(k)]=v
        return self
    def feed(self,log=None):
        super().feed(log)
        self.call('count_cm',self.w*2,self.pop,self.report,self.expenditure[self.index],cooperative=self.cap)
    def call(self,op,*args,**kw):
        if op=='encounter':
            args=list(args);assert args[5] is self.params
            args[5]=self.trajectory_parameters
        return super().call(op,*args,**kw)
if __name__=='__main__':
    print('assembled',len(compiled_cm()),len(compiled_cm(trace=True)))
    for device in [False,True]:
        t=perf_counter()
        s=Direct(device)
        s.current=condition_cm()
        setup(s,s.current,1,71048,'enabled')
        print('init',device,perf_counter()-t)
        w=s.run([0],1)
        print(w.keys(),s.host(s.report)[0,0,:20],perf_counter()-t,flush=True)