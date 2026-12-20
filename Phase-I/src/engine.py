"""Compile the shared expression graph to scalar f64/f32, AVX-512 16-wide f32 and CUDA f32/f64.
Inputs and outputs are contiguous structure-of-arrays (parameters x cases). No unsafe fast math.
"""
from model import *
import ctypes as ct, subprocess, platform, shutil
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import ziglang
BUILD=ROOT/'build'
BUILD.mkdir(exist_ok=True)
F=BUILD/'apex_cpu.c'; G=BUILD/'apex_gpu.cu'; LIB=BUILD/'apex_cpu.dll'
Z=Path(ziglang.__file__).parent/'zig.exe'
class Expr:
    __array_priority__=3000
    def __init__(self,x):self.x=x
    @staticmethod
    def name(a):
        if isinstance(a,Expr):return a.x
        a=float(a)
        assert np.isfinite(a)
        if a==0:a=0.
        return 'C('+repr(a)+')'
    @staticmethod
    def new(op,*args):
        names=tuple(Expr.name(a) for a in args)
        key=(op,names)
        if key in Expr.db:return Expr.db[key]
        val=Expr('x'+str(len(Expr.db)))
        code=' '+op+' '
        if op in '+-*/':code=code.join(names)
        else:code=op+'('+','.join(names)+')'
        Expr.db[key]=val
        Expr.lines.append('    const T '+val.x+' = '+code+';')
        return val
    def __add__(self,x):return self.new('+',self,x)
    def __radd__(self,x):return self.new('+',x,self)
    def __sub__(self,x):return self.new('-',self,x)
    def __rsub__(self,x):return self.new('-',x,self)
    def __mul__(self,x):return self.new('*',self,x)
    def __rmul__(self,x):return self.new('*',x,self)
    def __truediv__(self,x):return self.new('/',self,x)
    def __rtruediv__(self,x):return self.new('/',x,self)
    def __neg__(self):return self.new('-',0.,self)
    def __pow__(self,n):
        assert n in (2,3)
        return self*self if n==2 else (self*self)*self
class Jit:
    @staticmethod
    def lo(a,b):return Expr.new('LO',a,b)
    @staticmethod
    def hi(a,b):return Expr.new('HI',a,b)
    @staticmethod
    def sqrt(a):return Expr.new('SQ',a)
    @staticmethod
    def cbrt(a):
        # positive input; 6 Newton iterations on the declared design domain.
        x=1.
        for i in range(6):x=(2.*x+a/(x*x))/3.
        return x
def expressions():
    Expr.lines=[];Expr.db={}
    args=[Expr.new('GET',i) for i in range(N)]
    # GET is an indexed load, never vectorize its index.
    Expr.lines=[f'    const T x{i} = GET({i});  // {k}' for i,k in enumerate(NAMES)]
    out=evaluate(args,Jit)
    return '\n'.join(Expr.lines+[f'    PUT({i},{out[k].x});  // {k}' for i,k in enumerate(OUT)])
def source(gpu,t,wide,body):
    n=('apex_v16' if wide else ('apex_f' if t=='float' else 'apex_d'))
    scalar=t
    if wide:
        macros="""#define T __m512
#define C(x) _mm512_set1_ps((float)(x))
#define GET(k) _mm512_loadu_ps(input + (k)*stride+i)
#define PUT(k,x) _mm512_storeu_ps(output + (k)*stride+i,x)
#define LO(x,y) _mm512_min_ps(x,y)
#define HI(x,y) _mm512_max_ps(x,y)
#define SQ(x) _mm512_sqrt_ps(x)
"""
    else:
        macros='#define T '+t+'\n'+"""#define C(x) ((T)(x))
#define GET(k) input[(k)*stride+i]
#define PUT(k,x) output[(k)*stride+i]=(x)
#define LO(x,y) ((x)<(y)?(x):(y))
#define HI(x,y) ((x)>(y)?(x):(y))
#define SQ(x) """+('sqrt' if gpu else '__builtin_sqrt')+('f' if t=='float' else '')+'(x)\n'
    sig=('extern "C" __global__ void ' if gpu else '__declspec(dllexport) void ')+n+'(const '+scalar+'* __restrict input, '+scalar+'* __restrict output, int stride, int begin, int end) {\n'
    head='  int i=begin+blockIdx.x*blockDim.x+threadIdx.x; if (i>=end) return;\n  {\n' if gpu else '  for(int i=begin;i<end;i+='+('16' if wide else '1')+') {\n'
    return macros+sig+head+body+'\n  }\n}\n'+'\n'.join('#undef '+n for n in ['T','C','GET','PUT','LO','HI','SQ'])+'\n'
def render():
    body=expressions()
    tag='// Generated from src/model.py. Change the model, then regenerate using src/engine.py.\n'
    cpu=tag+'#include <immintrin.h>\n'+''.join(source(False,t,w,body) for t,w in [('double',False),('float',False),('float',True)])
    gpu=tag+''.join(source(True,t,False,body) for t in ['float','double'])
    return cpu,gpu
def build(force=False):
    cpu,gpu=render()
    changed=not F.exists() or F.read_text('utf8')!=cpu
    if not G.exists() or G.read_text('utf8')!=gpu:G.write_text(gpu,'utf8')
    if not changed and not force and LIB.exists():return
    F.write_text(cpu,'utf8')
    argv=[str(Z),'cc','-O3','-march=znver5','-shared','-fno-vectorize','-fno-slp-vectorize','-ffp-contract=off','-fno-math-errno','-fno-trapping-math','-o',str(LIB),str(F)]
    p=subprocess.run(argv,cwd=BUILD,capture_output=True)
    (LOG/'compiler.log').write_bytes((' '.join(argv)+'\n').encode()+p.stdout+p.stderr)
    if p.returncode:raise RuntimeError(p.stderr.decode('utf8','replace')[:2000])
    disassemble()
def disassemble():
    import pefile,capstone
    pe=pefile.PE(str(LIB))
    symbols={x.name.decode():x.address for x in pe.DIRECTORY_ENTRY_EXPORT.symbols}
    md=capstone.Cs(capstone.CS_ARCH_X86,capstone.CS_MODE_64)
    lines=[];stats={}
    for name,addr in symbols.items():
        lines.append(name+':')
        z=0;arith=0;total=0
        for i in md.disasm(pe.get_data(addr,64000),addr):
            text=f'{i.address:08x}   {i.mnemonic} {i.op_str}'
            lines.append(text);total+=1
            if 'zmm' in i.op_str:
                z+=1
                if i.mnemonic.startswith(('vmul','vadd','vdiv','vsub','vmax','vmin','vsqrt')):arith+=1
            if i.mnemonic=='ret' and name in ('apex_v16','apex_f','apex_d'):break
        stats[name]=dict(zmm_instructions=z,zmm_arithmetic=arith,static_instructions_before_ret=total)
    pe.close()
    (BUILD/'disassembly.txt').write_text('\n'.join(lines),'utf8')
    writej(BUILD/'instructions.json',stats)
    print(stats,flush=True)
    assert stats['apex_v16']['zmm_arithmetic']>160
class Native:
    def __init__(self,nworkers=16,mode='v16'):
        self.mode=mode; self.lib=ct.CDLL(str(LIB))
        self.dtype=np.float64 if mode=='d' else np.float32
        self.fun=getattr(self.lib,'apex_'+mode)
        self.fun.restype=None
        self.fun.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]
        self.workers=nworkers
        self.pool=ThreadPoolExecutor(nworkers) if nworkers>1 else None
    def __call__(self,A,Y=None):
        n=A.shape[1]
        assert n<=43000000 and A.shape[0]==N and A.flags.c_contiguous and A.dtype==self.dtype
        if self.mode=='v16':assert n%16==0
        if Y is None:Y=np.empty((len(OUT),n),self.dtype)
        assert Y.shape==(len(OUT),n) and Y.flags.c_contiguous and Y.dtype==self.dtype
        x=A.ctypes.data;y=Y.ctypes.data
        if self.pool is None:self.fun(x,y,n,0,n)
        else:
            chunk=((n+self.workers-1)//self.workers+15)//16*16
            jobs=[self.pool.submit(self.fun,x,y,n,i,min(n,i+chunk)) for i in range(0,n,chunk)]
            for future in jobs:future.result()
        return Y
    def close(self):
        if self.pool:self.pool.shutdown()
@lru_cache(None)
def kernel(double=False):
    import cupy as cp
    k=cp.RawKernel(G.read_text('utf8'),'apex_d' if double else 'apex_f',options=('--std=c++17',))
    k.compile()
    return k
def device(A,Y=None):
    import cupy as cp
    n=A.shape[1];assert n<=43000000 and A.shape[0]==N and A.flags.c_contiguous
    assert A.dtype in (np.float32,np.float64)
    if Y is None:Y=cp.empty((len(OUT),n),dtype=A.dtype)
    assert Y.shape==(len(OUT),n) and Y.flags.c_contiguous and Y.dtype==A.dtype
    kernel(A.dtype==np.float64)(((n+255)//256,),(256,),(A,Y,np.int32(n),np.int32(0),np.int32(n)))
    return Y
def gpu(A):
    import cupy as cp
    return cp.asnumpy(device(cp.asarray(A)))
if __name__=='__main__':
    build(True)
    A=np.ascontiguousarray(np.tile(X0[:,None],(1,256)),dtype='f4')
    stack=np.stack(list(evaluate(A.astype('f8')).values()))
    for name in ['d','f','v16','gpu','gpu64']:
        y=A.astype('f8') if name in ('d','gpu64') else A
        x=gpu(y) if name.startswith('gpu') else Native(1,name)(y)
        print(name,np.max(abs(stack-x)/(abs(stack)+1e-6)),x[:6,0],flush=True)
        assert np.allclose(stack,x,rtol=1e-5,atol=2e-5)