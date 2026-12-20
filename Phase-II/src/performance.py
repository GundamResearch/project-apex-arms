"""Windows hardware audit. Timings include returning full state arrays.
This benchmark is independent of the empirical and holdout experiments.
"""
from io_apex import put,dump,OUT,sha,utc
from population import *
from native import Native,build,has_simd
from gpu import Batch,cp,pack
import time,platform,threading,sys
from concurrent.futures import ThreadPoolExecutor
import psutil,pynvml as nv
import pefile,capstone
def disassembly(vec):
    file=build(vec)
    pe=pefile.PE(str(file))
    base=next(e.address for e in pe.DIRECTORY_ENTRY_EXPORT.symbols if e.name==b'epoch')
    end=next(e.struct.EndAddress for e in pe.DIRECTORY_ENTRY_EXCEPTION if e.struct.BeginAddress==base)
    engine=capstone.Cs(capstone.CS_ARCH_X86,capstone.CS_MODE_64)
    engine.skipdata=True
    v=[f'{i.address:08x} {i.mnemonic} {i.op_str}' for i in engine.disasm(pe.get_data(base,end-base),base) if 'zmm' in i.op_str]
    return dict(dll_sha256=sha(file),symbol='epoch',offset=base,length=end-base,zmm_instructions=len(v),examples=[s for s in v if 'madd' in s][:6])
class Monitor:
    def __init__(self):
        self.proc=psutil.Process()
        self.log=[];self.step='setup'
        self.base=time.perf_counter()
        self.cpu=self.proc.cpu_percent()
        nv.nvmlInit()
        self.device=nv.nvmlDeviceGetHandleByIndex(0)
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.sample,daemon=True)
    def sample(self):
        while not self.stop.is_set():
            d=self.device
            a=nv.nvmlDeviceGetUtilizationRates(d)
            self.log.append(dict(elapsed=time.perf_counter()-self.base,stage=self.step,cpu_thread_equiv=self.proc.cpu_percent()/100,rss_MB=self.proc.memory_info().rss/1e6,used_vram_MB=nv.nvmlDeviceGetMemoryInfo(d).used/1e6,gpu_percent=a.gpu,gpu_W=nv.nvmlDeviceGetPowerUsage(d)/1000,gpu_C=nv.nvmlDeviceGetTemperature(d,0)))
            self.stop.wait(.08)
    def __enter__(self):
        self.thread.start()
        return self
    def __exit__(self,*err):
        self.stop.set();self.thread.join();nv.nvmlShutdown()
def problems(m,b,t):
    # Same forcing and initial states across backends. Negative and positive pulses.
    i=np.arange(b)
    u=.9*np.sin(i*.17)
    f=.5+.43*np.cos(i*.07)
    amp=np.where(i%2,1.,-1.)*f
    a=np.array([m.K(v) for v in u])
    lo=np.array([m.K(v-w) for v,w in zip(u,amp)])
    hi=np.array([m.K(v+w) for v,w in zip(u,amp)])
    l=t//8
    return np.repeat(np.stack([a,lo,hi,a],1),[l,l,l,t-3*l],axis=1)
def details(ref,A,m):
    def total(B):return B[:,:m.N].sum(1)
    def mean(B):return (B[:,:m.N]@m.x)/total(B)
    def tv(B,C):return .5*np.abs(B[:,:m.N]/total(B)[:,None]-C[:,:m.N]/total(C)[:,None]).sum(1)
    return dict(worst_state_abs=float(abs(ref-A).max()),worst_logmass=float(abs(mean(ref)-mean(A)).max()),worst_TV=float(tv(ref,A).max()),worst_density_rel=float(abs(total(ref)/total(A)-1).max()))
def bench(m,b,t,repeats,monitor,refkey):
    cpu=Native(m,False);v=Native(m,True)
    S=problems(m,b,t)
    init=m.initial()
    gpu_in=pack([init]*b)
    rec=[];control=None
    for label,engine,j in [('scalar',cpu,1),('avx',v,1),('avx',v,8),('avx',v,16),('avx',v,24),('avx',v,32),('gpu64',None,1),('gpu32',None,1)]:
        name=label+('_'+str(j) if engine else '')
        monitor.step='warmup'
        gpusec=[]
        if engine:
            engine.run(S[0],init)
            pool=ThreadPoolExecutor(j) if j>1 else None
            def do(i):return engine.run(S[i],init)
            if pool: list(pool.map(do,range(j)))
        else:
            gpu=Batch([m],label=='gpu64')
            gpu.run(gpu_in,S[:,:5],chunk=5)
            cp.cuda.Stream.null.synchronize()
            # Every timed run rebuilds driver, initial arrays and common coefficient tables on GPU.
        monitor.step=refkey+'/'+name
        seconds=[]
        for _ in range(repeats):
            start=time.perf_counter()
            if engine:
                A=pack(list(pool.map(do,range(b)) if pool else map(do,range(b))))
            else:
                gpu=Batch([m],label=='gpu64')
                gpu.init(gpu_in,S)
                a=cp.cuda.Event();z=cp.cuda.Event();a.record()
                gpu.execute(24)
                z.record();z.synchronize()
                A=gpu.output()
                gpusec.append(cp.cuda.get_elapsed_time(a,z)/1000)
            seconds.append(time.perf_counter()-start)
        monitor.step='validation'
        if engine and pool:pool.shutdown()
        if control is None:control=A
        check=details(control,A,m)
        med=float(np.median(seconds))
        row=dict(panel=refkey,backend=name,batch=b,updates=t,consumer_cells=int(m.N),prey_cells=m.G*m.n,median_s=med,resident_median_s=float(np.median(gpusec)) if gpusec else None,
             speedup=(rec[0]['median_s'] if rec else med)/med,throughput_states_s=b*t/med,replicate_seconds=' '.join(f'{x:.7f}' for x in seconds),**check)
        rec.append(row)
        print(refkey,name,round(med,4),round(row['speedup'],2),check['worst_logmass'],flush=True)
    return rec
def main():
    dest=OUT/'performance';dest.mkdir(parents=True,exist_ok=True)
    records=[]
    with Monitor() as mon:
        arch=dict(utc=utc(),host=platform.system()+' '+platform.release(),python=sys.version,physical=psutil.cpu_count(False),logical=psutil.cpu_count(True),ram=int(psutil.virtual_memory().total),
           gpu=nv.nvmlDeviceGetName(mon.device),vram=int(nv.nvmlDeviceGetMemoryInfo(mon.device).total),driver=nv.nvmlSystemGetDriverVersion(),cuda=cp.cuda.runtime.runtimeGetVersion(),cupy=cp.__version__,simd=bool(has_simd()),scalar=disassembly(False),vector=disassembly(True))
        if platform.system()=='Windows':
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as h:arch['cpu']=winreg.QueryValueEx(h,'ProcessorNameString')[0].strip()
        put(dest/'machine.json',arch)
        for f,b,t,rep,key in [(Food(),320,768,3,'binary'),(Food(11,1.),256,512,3,'spectrum')]:
            rec=bench(Population(BASELINE,COARSE,f),b,t,rep,mon,key)
            records.extend(rec)
            dump(dest/'times.csv',records)
            dump(dest/'telemetry.csv',mon.log)
    dump(dest/'telemetry.csv',mon.log)
if __name__=='__main__':main()