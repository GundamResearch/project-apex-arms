"""CM2c. Conditional branch enumeration. State is private to a single working process."""
from live_score import *
from pursuit_refine import refine
from functools import lru_cache
import ctypes as ct
LIMIT=24*8*128
def inst():
    s=compiled_cm()
    def one(x,y):
        nonlocal s
        assert s.count(x)==1,x
        s=s.replace(x,y)
    one('INLINE Passage finish_chase(Body b,', '''// Private sequential CPU use only. Pointers are set before any feeding step.
static unsigned char *visible_choice,*instrument;
static double *uncertain_input;
ENTRY void install_filter(unsigned char *a,unsigned char *b,double *c){
 visible_choice=a;instrument=b;uncertain_input=c;
}
INLINE int index_ambig(Stream s,int t){ return (t*DEM+s.zone)*(2*CAP)+s.id; }
INLINE Passage finish_chase(Stream s,int t,Body b,''')
    one('return passage(S,cmd,(int)(4./h),0,(double *)0);','''Passage trace_result=passage(S,cmd,(int)(4./h),0,(double *)0);
 if(!trace_result.hit&&trace_result.ambiguous){
    int a=index_ambig(s,t);
    instrument[a]=1;
    for(int j=0;j<32;j++)uncertain_input[36*a+j]=S[j];
    for(int j=0;j<4;j++)uncertain_input[36*a+32+j]=cmd[j];
 }
 return trace_result;''')
    one('Passage reach=finish_chase(b,l,','Passage reach=finish_chase(s,t,b,l,')
    one('(p[C_SELECTION]>.5)','(visible_choice[index_ambig(s,t)]>0)')
    return s
class Explorer:
    def __init__(self):
        s=Direct(False)
        self.lib=cpu(inst(),True)
        f=self.lib.encounter;f.restype=None
        s.kernels={**s.kernels,'encounter':f}
        self.sign=np.zeros(LIMIT,dtype='u1')
        self.touched=np.zeros(LIMIT,dtype='u1')
        self.inputs=np.empty((LIMIT,36),'d')
        self.lib.install_filter.restype=None
        self.lib.install_filter(ptr(self.sign),ptr(self.touched),ptr(self.inputs))
        self.sim=s
    def visit(self,sequence,witness,aka=None):
        s=self.sim
        while s.index<s.steps:
            gen=s.index
            self.calls+=1
            self.sign.fill(0)
            if aka:
                for i,b in aka:self.sign[i]=b
            self.touched.fill(0)
            s.feed()
            bill=s.expenditure[gen,0]
            self.physical+=int(bill[:,2].sum())
            forks=np.flatnonzero(self.touched)
            assert len(forks)==bill[:,14].sum() and not bill[:,15].any()
            j=len(aka) if aka else 0
            if aka:assert np.array_equal(forks[:j],[i for i,_ in aka])
            if len(forks)==j:
                s.evolve()
                aka=None
                continue
            index=int(forks[j])
            a=self.inputs[index].copy()
            truth=refine(a[:32],a[32:])
            assert truth['ambiguous']==1 and truth['answer'] in (0,1) and not truth['original']
            time,r=divmod(index,8*128);patch,unit=divmod(r,128)
            self.nodes.append(dict(prefix=sequence,gen=gen,turn=time,region=patch,unit=unit,arc=a.tolist(),**truth))
            state=(s.pool.copy(),s.pop.copy(),s.arrived.copy())
            for action in (0,1):
                s.pool[:],s.pop[:],s.arrived[:]=state
                s.index=gen
                self.visit(sequence+str(action),witness and truth['answer']==action,(aka or [])+[(index,action)])
            return
        counts=s.pop[0].copy()
        total=s.expenditure[:,0].sum(0)
        assert total[:,14].sum()==len(sequence)
        self.out.append(dict(sequence=sequence,refined=bool(witness),alive=bool(counts[:,0].sum()),
            focal=int(counts[:,0].sum()),rival=int(counts[:,1].sum()),terminal=counts.tolist(),totals=total.tolist()))
    def explore(self,item,off):
        self.calls=self.physical=0;self.nodes=[];self.out=[]
        s=self.sim;s.current=item['h']
        s.select(item['policy'],item['link'])
        seed=setup(s,s.current,1,off,'enabled')
        self.visit('',True)
        assert len(self.out)==len(self.nodes)+1
        assert sum(x['refined'] for x in self.out)==1
        a=[x['sequence'] for x in self.out]
        assert '1' not in a[0] and '0' not in a[-1]
        return dict(seed=seed,feeds=self.calls,work=self.physical,tree=self.nodes,leaves=self.out)
def verify_one(leaf,ref,total):
    np.testing.assert_array_equal(leaf['terminal'],ref)
    np.testing.assert_allclose(leaf['totals'],total,rtol=1.e-11,atol=1.e-6)
    for j in [0,1,2,3,4,8,9,10,11,12,13,14,15]:
        np.testing.assert_array_equal(np.asarray(leaf['totals'])[:,j],total[:,j])
def contrast_check(item,x,i,positive):
    c=item['h']
    h=c|{'physical':c['physical']|{'selection':1. if positive else 0.}}
    s=engine(False)
    z,m=invoke_cm(s,h,item['policy'],item['link'],1,i)
    verify_one(x['leaves'][-1 if positive else 0],z['terminal'][0],z['energy'][0,3])
    return m['paths']
def test_explorer():
    plan=design_cm()
    folder,sig=prepare(plan)
    s=Explorer();y=[];t0=perf_counter()
    for j in [0,9,15]:
        x,m=record(plan,j,0,sig)
        for i in np.where(x['energy'][:,3,:,14].sum(1)>0)[0][:1]:
            i=int(i);item=plan['cells'][j]
            audit=s.explore(item,i)
            assert audit['tree']
            verify_one(audit['leaves'][0],x['terminal'][i],x['energy'][i,3])
            p=contrast_check(item,audit,i,True)
            print('replay',j,i,p,len(audit['tree']),[k['answer'] for k in audit['tree']],
                [k['focal'] for k in audit['leaves']],round(perf_counter()-t0,2),flush=True)
            y.append(dict(cell=j,world=i,**audit))
    assert len(y)>=1
    put(CM/'tree_validation.json',y)
if __name__=='__main__':test_explorer()