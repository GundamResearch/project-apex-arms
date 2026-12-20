"""CA3. Same automatic receipt engine as BX with a mutable signed rotation tilt."""
from handling_trial import *
import handling as hx
import handling_trial as tx
import motor_cover as tc
from motor_cover import CA,ANGLES,ASPECTS,MASS_GRID,TILTS
from typing import NamedTuple
import inspect
AREA=BH/'gesture'
GENE_NAMES=GP[:-1]+['axis']
LOG_FIELDS=FIELDS_H[:16]+['axis','occupants']
RECORD_LENGTH=24
def assembly(t=24,c=64,d=8):
    src=hx.code_body(t,c,d)
    def replace(x,y):
        nonlocal src
        if src.count(x)!=1:raise KeyError((x,src.count(x)))
        src=src.replace(x,y)
    replace('return j*15+k;', '''int turn=maxi(0,mini(10,(int)FLOOR(.5+g[27]*.25)+5));
  return turn*165+j*15+k;''')
    replace('#define ROW_HOLD 14','#define ROW_HOLD 24')
    replace('return ((i*5+shape)*20+load)*3+beta;','return (i*3+shape)*20+load;')
    replace('if(shape<0)shape=draw(z.c,5);','if(shape<0)shape=draw(z.c,3);')
    replace('int volunteer=cfg[8]>r(.5)?uniform(extra.a)<sigmoid(g[27]):1;','int volunteer=1;')
    replace('u->note[16]=cfg[8]>.5?sigmoid(u->gene[27]):1.;','''R orient=4.*(arm_shape(u->gene)/165-5);
   u->l.repair+=cfg[8]*sq(orient/20.);
   u->note[16]=orient;''')
    replace('q.performance=high(effort,own)*b.s;','''if(cfg[6]>.5){
        R norm2=0.;
        for(int j=0;j<3;++j){
            R m0=fy*a[14+j]+fz*a[17+j]+arm*a[20+j];
            norm2+=m0*m0;
        }
        R cap=360.*muscle*cfg[5];
        effort=high(effort,SQ(norm2)/cap);
        own=high(own,arm*a[23]/cap);
    }
    q.performance=high(effort,own)*b.s;''')
    return src
@lru_cache
def tables_m():
    d0=pd.read_csv(CA/'reference.csv.gz')
    d=d0[d0.pose_index==1]
    h=pd.read_csv(CA/'arcs.csv')
    n=len(h)
    assert len(h)==len(ANGLES)*165
    a=np.tile(hx.blocks(),(len(ANGLES),1))
    i0=np.searchsorted(ANGLES,h.axis)*165+h['index'].to_numpy()
    assert len(set(i0))==n
    a[i0,13:16]=h[['roof0','roof1','roof2']].values
    tab=np.zeros((n,len(ASPECTS),len(MASS_GRID),RECORD_LENGTH),'d')
    labels=['stop','u','v']+sum([[s+str(j) for s in ('inward','up','gravity')] for j in range(3)],[])+['dx','pitch_margin']
    labels+=[key+str(j) for key in ['Fy','Fz','G'] for j in range(3)]+['own3']
    code=(np.searchsorted(ANGLES,d.axis)*165+d['index'].to_numpy(),np.searchsorted(ASPECTS,d.ratio),np.searchsorted(MASS_GRID,d.kg))
    tab[code]=d[labels].values
    assert np.count_nonzero(tab[...,0])==len(d)
    t0,a0=hx.tables()
    np.testing.assert_allclose(a[5*165:6*165],a0,atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(tab[5*165:6*165,:,:,:14],np.take(t0[:,:,:,0],[pb.SCALES.index(y) for y in ASPECTS],axis=1),atol=1.e-11,rtol=1.e-11)
    # Retain the exact floating values of the previously tested calculation at zero,
    # preventing changes of order of operations in the identity control.
    a[5*165:6*165]=a0
    tab[5*165:6*165,:,:,:14]=np.take(t0[:,:,:,0],[pb.SCALES.index(y) for y in ASPECTS],axis=1)
    return tab,a
@lru_cache(maxsize=8)
def kernels_m(t,c,d,dev,vector):
    text=assembly(t,c,d)
    names=KERNELS+['allele_probability','transmission','handling_stats','review_handling']
    if dev:return dict(zip(names,gpu(text,names)))
    lib=cpu(text,vector)
    z={k:getattr(lib,k) for k in names}
    for k in z:z[k].restype=None
    return z
class Motor(Handler):
    def __init__(self,device=True,turns=24,cap=64,case='trunk',cells=KEYS,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=kernels_m(turns,cap,self.d,device,vector)
        self.base_geo=shape_files(case,device,False)
        self.hand_data=[self.xp.asarray(a) for a in tables_m()]
        self.sync()
    def allocate(self,worlds,clock=1):
        self.preparing=True
        try:return super().allocate(worlds,clock)
        finally:self.preparing=False
    def start(self):
        if self.preparing:return super().start()
        # setup() in handling_trial places the two predator recipes here before any births.
        h=self.current
        self.recipe[:,0,27,:]=self.xp.asarray([h['steer'], -h['width_axis'], h['width_axis'],h['sd_axis']])
        # Keep rival displacement variation common even when the focal shaft allele is frozen.
        self.recipe[:,1,26,3]=5. if h['rival']=='evolving' else 0.
        self.recipe[:,1,27,:]=self.xp.asarray([0.,-20.,20.,h['rival_axis'] if h['rival']=='evolving' else 0.])
        self.settings[:,8]=h['axis_cost']
        self.settings[:,6]=h['norm']
        if h.get('hold_rom',False):self.recipe[:,0,5,3]=0.
        super().start()
def setting0(rom,scope,name,block,sd_axis=1.,width_axis=20.,axis_cost=.003,
             steer=0.,rival_axis=0.,norm=0.,hold_rom=False,**kwargs):
    a=recipe(rom,scope,name,block=block,**kwargs)
    assert a['voluntary']==0. and a['tilt']==0 and a['prior']==0. and a['shape'] in (-1,0,1,2)
    assert abs(steer)<=width_axis<=20.
    return a|dict(steer=steer,sd_axis=sd_axis,width_axis=width_axis,axis_cost=axis_cost,rival_axis=rival_axis,norm=norm,hold_rom=hold_rom)
def run_one(s,h,n,offset,policy):
    s.current=h
    return cohort(s,h,n,offset,policy)
if __name__=='__main__':
    print(len(assembly()))
    for dev in [False,True]:print(dev,len(kernels_m(24,64,8,dev,True)))
