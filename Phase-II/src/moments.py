"""BE. Generate closed polynomial moments from 25 reference regions for C17 and CUDA."""
from anatomy import *
from native import build,WORK,has_simd
from device_log import cp,sync,model,Meter
import ctypes as ct,re
from time import perf_counter
SOURCE=ROOT/'src'
def real(x):
    return 'r('+format(float(x),'.17g')+')'
def terms(j,k):
    # u = offset + a*long factor (possibly a translated anchor)
    #            + b*radial factor. b for pes and skull is transverse.
    start,normal=direction(j,k)
    L=np.outer(normal,normal);Q=np.eye(3)-L
    v=P0[k]-start
    t=start.copy();a=L@v;b=Q@v
    if j in (0,7):
        t=t+a;a=np.zeros(3);Q=Q
        # identity axial scale, parameter travels with another region
        if j==0:shift=SPAN*np.array([1.,0.,0.])
        else:
            side='Right' if TAG[k].startswith('Right') else 'Left'
            shift=seg(side,'MTP')-seg(side,'Knee')
        t-=shift;a+=shift
    if j==6 and 'Tarsus' in TAG[k]:
        side='Right' if TAG[k].startswith('Right') else 'Left'
        shift=seg(side,'Ankle')-seg(side,'Knee')
        t-=shift;a+=shift
    V=V0[k]
    u=np.diag(L@V@L.T);w=np.diag(Q@V@Q.T);m=2.*np.diag(L@V@Q.T)
    def raw(t):
        F=np.stack([t*t,2.*a*t,2.*b*t,a*a,2.*a*b,b*b],1)
        if j in (0,7):
            F[:,0]+=u;F[:,2]+=m
        else:F[:,3]+=u;F[:,4]+=m
        F[:,5]+=w
        return F
    first=np.c_[t,a,b,np.zeros((3,3))]
    second=raw(t)
    side='Right' if TAG[k].startswith('Right') else 'Left'
    swing=raw(t-seg(side,'Hip'))[[0,2]].sum(0) if j>=5 else np.zeros(6)
    return BASE[k]*np.vstack([first,second,swing])
def pform(v,f,n):
    basis=['',f,n,f+'*'+f,f+'*'+n,n+'*'+n]
    return '+'.join(real(u)+(('*'+k) if k else '') for u,k in zip(v,basis) if abs(u)>1.e-12)
@lru_cache(maxsize=1)
def moments():
    lines=[]
    short=['mb','mn','bt','mt','ma','w','w','w']
    for j,ix in enumerate(GROUPS):
        m=sum(terms(j,i) for i in ix)
        f=['nl','nl','ONE','tl','al','ONE','d','d'][j]
        n=['rh','rn','rb','ty','ra','rw','rd','rw'][j]
        for row,name in enumerate(['tx','ty0','tz','xx','yy','zz','swg']):
            y=pform(m[row],f,n)
            if y:lines.append(name+'+='+short[j]+'*('+y+');')
    return '\n'.join(lines)
def definitions(extra=''):
    d={'NS':NG,'M0':M0,'HIP0':H0,'I0':I0,'SWING0':base_swing(),'BITE0':F0,'CM0':C0[0],'LEGDIFF':(seg('Right','Knee')-seg('Right','MTP'))[2],
       'BASE_X':REF['total_length'],'TAIL_SPAN':-.58-REF['tail_x'],'N_SPAN':SPAN,'DESTAL':DISTAL,'REF_MT':MT,
       'HEAD_M':H,'NECK_M':N,'BODY_M':T,'TAIL_M':Y,'ARM_M':A,'MUS_MAIN':MUS-120.87040791406045-62.-370.-4.-PECT,'BASE_ALLOWANCE':T+L1+L2+L3-PECT-COAT0,'FEA0':COAT0,
       'PECT0':PECT,'DENT0':DENT,'NEU0':NEURAL0,'MEAT_MJ':MEAT}
    return extra+'\n'+''.join('#define '+k+' '+(str(x) if k=='NS' else real(x))+'\n' for k,x in d.items())
def decimal(code):
    # Prevent implicit double promotion of float expressions in the shared files.
    return re.sub(r'(?<![.\w])((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![.\w])',r'r(\1)',code)
def source(components=(),fast=False,opts=''):
    header=(SOURCE/'types.h').read_text()
    c=header+'\n'+definitions(opts)+'\n'
    c+=decimal((SOURCE/'anatomy.h').read_text()).replace('/*MOMENTS*/',moments())+'\n'
    for x in components:c+=decimal((SOURCE/x).read_text())+'\n'
    return ('#define SINGLE 1\n' if fast else '')+c
def cpu(code,vector=True):
    WORK.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(code.encode('utf-8')).hexdigest()[:12]
    f=WORK/('organism_'+key+'.c')
    if not f.exists():f.write_text(code,encoding='utf-8')
    return ct.CDLL(str(build(vector,f)))
def gpu(code,names,strict=True,flags=()):
    options=('--std=c++17',)+(('--fmad=false',) if strict else ())+tuple(flags)
    module=cp.RawModule(code=code,options=options)
    return [module.get_function(k) for k in names]
def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)
FIELDS=list(tensor(G0))
def compile_test(g,fp32=False,vector=True,both=True):
    c=source(('anatomy_test.h',),fp32)
    dt=np.float32 if fp32 else np.float64
    x=np.ascontiguousarray(g,dtype=dt);output=np.zeros((len(x),len(FIELDS)),dtype=dt)
    lib=cpu(c,vector);f=lib.checkbody;f.restype=None
    t=perf_counter()
    f(ptr(x),ptr(output),ct.c_int(len(x)))
    tc=perf_counter()-t
    if not both:return output,tc
    ker,=gpu(c,['checkbody'])
    def run():
        gx=cp.asarray(x);go=cp.empty(output.shape,dtype=dt)
        ker(((len(x)+127)//128,),(128,),(gx,go,np.int32(len(x))))
        return go.get()
    run();sync();t=perf_counter();data=run();sync();elapsed=perf_counter()-t
    return output,data,dict(cpu_s=tc,gpu_s=elapsed,reg=ker.num_regs)