"""CE. Independent within-source selection switches for focal, rival and prey."""
from founder_flow import *
import descent as cd
import sys,os,json
from itertools import product
from functools import lru_cache
CE=BH/'retention'
# 1 focal, 2 rival, 4 both herbivore guilds. A set bit chooses reproductive-weight lottery.
AWAKE={str(code):[(0,code)] for code in range(8)}
for q in [32,80]:
    AWAKE['first'+str(q)]=[(0,7),(q,6)]
    AWAKE['last'+str(q)]=[(0,6),(q,7)]
def traced_role(t,c,d):
    raw=recording(t,c,d)
    def swap(a,b):
        nonlocal raw
        assert raw.count(a)==1
        raw=raw.replace(a,b)
    swap('neutral=p[C_NEUTRAL]>r(.5);','neutral=((int)p[C_NEUTRAL]&(k<2?(1<<k):4))==0;')
    swap('neutral=pars[(patch/DEM)*NP+C_NEUTRAL]>r(.5);',
          'neutral=(((int)pars[(patch/DEM)*NP+C_NEUTRAL])&1)==0;')
    return raw
@lru_cache(maxsize=3)
def kernel_ce(t,c,d,dev,vec):
    code=traced_role(t,c,d)
    if dev:return dict(zip(NAMES_CD,gpu(code,NAMES_CD)))
    library=cpu(code,vec)
    ks={name:getattr(library,name) for name in NAMES_CD}
    for k in ks:ks[k].restype=None
    return ks
class Switch(Descendants):
    def __init__(self,device=True,vector=True):
        self.cells=tuple(KEYS);self.turns=24;self.cap=64;self.case='trunk';self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=kernel_ce(24,64,self.d,device,vector)
        self.base_geo=cm.shape_files('trunk',device,False)
        self.hand_data=[self.xp.asarray(a) for a in tables_m()]
        self.sync()
        self.policy='whole'
        self.pattern=[(0,7)]
    def evolve(self):
        for t,mode in self.pattern:
            if self.index==t:self.params[:,PARAM.index('neutral')]=float(mode)
        return super().evolve()
    def process(self,h,n,offset,switch='7',policy='whole',access='enabled'):
        self.pattern=AWAKE[switch]
        return ancestry_run(self,h,n,offset,policy,access)
def common(h,x,mode,obs=None):
    x.current=h;x.policy='whole'
    setup(x,h,3,83000,'enabled')
    x.pattern=AWAKE[mode]
    z=x.run([0],1,True)
    return z['genes'],z['terminal'],x.host(x.link[0])
def checks():
    t0=perf_counter()
    x=Switch(False);gpu_x=Switch(True);base=Descendants(False)
    h=conditions_cc(block=251,start='wide')
    q=[common(h,x,str(i)) for i in range(8)]
    count={}
    for i in range(8):
        y,m,l=q[i]
        np.testing.assert_array_equal(m,q[0][1])
        np.testing.assert_array_equal(l,q[7 if (i&1) else 0][2])
        for j,(a,b) in enumerate([(0,64),(64,128),(128,256),(256,384)]):
            z=y[:,:,a:b];other=q[7 if (i&(1<<min(2,j))) else 0][0][:,:,a:b]
            np.testing.assert_array_equal(z,other)
            if i==7:
                count[str(j)]=int((z!=q[0][0][:,:,a:b]).any(-1).sum())
                assert count[str(j)]>0
    results=[];total=0
    for i,switch in enumerate(['7','0','6','1','first32','last80','5','3']):
        h=conditions_cc(block=251,force='historic' if i%2==0 else 'open')
        u,b,s=x.process(h,3,84000,switch)
        v,k,a=gpu_x.process(h,3,84000,switch)
        worst=0.
        for name,o in (u|b).items():
            w=(v|k)[name]
            if name in ['c','terminal','link','w']:np.testing.assert_array_equal(o,w)
            else:np.testing.assert_allclose(o,w,atol=2.e-8,rtol=1.e-10)
            worst=max(worst,float(np.max(abs(o.astype('d')-w)/np.maximum(1.,abs(o)))))
        if switch in ('7','0'):
            c,y,_=ancestry_run(base,h|dict(drift=float(switch=='0')),3,84000)
            for name,arr in (u|b).items():np.testing.assert_array_equal(arr,(c|y)[name])
        tags=history_cd(u,s['seed'],threads=2)
        if switch in ('first32','last80'):
            g='7' if switch=='first32' else '6';change=AWAKE[switch][1][0]
            first,d,_=x.process(h,3,84000,g)
            for name in ['link','w']:np.testing.assert_array_equal(first[name][:,:change],u[name][:,:change])
            assert np.any(first['link'][:,change:]!=u['link'][:,change:])
        total+=s['character_draws']
        row=dict(switch=switch,err=worst,tags=s['character_draws'],final=b['terminal'][:,:,0].sum(1).tolist())
        results.append(row);print(row,flush=True)
    put(CE/'check.json',dict(seconds=perf_counter()-t0,first_update_changes=count,tests=results,tags=total))
if __name__=='__main__':checks()
