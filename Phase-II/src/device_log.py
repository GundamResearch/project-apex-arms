"""Low-overhead sampling of whole-device activity, with monotonic clocks."""
import os,site,time,threading,statistics,sys
from io_apex import *
import numpy as np
if os.name=='nt' and os.environ.get('CUDA_PATH'):
    home=Path(os.environ['CUDA_PATH'])
    if home.parent.name=='nvidia' and str(home.parents[3]) not in site.PREFIXES:site.PREFIXES.insert(0,str(home.parents[3]))
    os.environ.setdefault('CUPY_CACHE_IN_MEMORY','1')
import cupy as cp
def sync():cp.cuda.Stream.null.synchronize()
def model():
    v=cp.cuda.runtime.getDeviceProperties(0)
    return dict(name=v['name'].decode(),cc=cp.cuda.Device().compute_capability,
        driver=cp.cuda.runtime.driverGetVersion(),runtime=cp.cuda.runtime.runtimeGetVersion(),cupy=cp.__version__,
        memory_MiB=v['totalGlobalMem']/2**20,sm=v['multiProcessorCount'])
class Meter:
    def __init__(self,interval=.34):
        self.interval=interval;self.stop=threading.Event();self.records=[];self.active='create'
    def observe(self):
        import pynvml as n,psutil
        self.n=n
        h=self.h
        p=psutil.Process()
        p.cpu_percent();psutil.cpu_percent()
        while not self.stop.is_set():
            try:
                m=n.nvmlDeviceGetMemoryInfo(h);u=n.nvmlDeviceGetUtilizationRates(h)
                self.records.append(dict(t=round(time.perf_counter()-self.t,4),part=self.active,util=u.gpu,mem_util=u.memory,
                    used_MiB=m.used/2**20,free_MiB=m.free/2**20,watt=n.nvmlDeviceGetPowerUsage(h)/1000.,
                    degC=n.nvmlDeviceGetTemperature(h,n.NVML_TEMPERATURE_GPU),mhz=n.nvmlDeviceGetClockInfo(h,n.NVML_CLOCK_SM),
                    process_MiB=p.memory_info().rss/2**20,cpu_pct=p.cpu_percent(),host_pct=psutil.cpu_percent()))
            except Exception as exc:self.error=str(exc);return
            self.stop.wait(self.interval)
    def __enter__(self):
        self.error=None;self.t=time.perf_counter();self.stamp=utc()
        try:
            import pynvml as n
            n.nvmlInit()
            self.h=n.nvmlDeviceGetHandleByIndex(0)
            self.thread=threading.Thread(target=self.observe,daemon=True);self.thread.start()
        except Exception as exc:self.error=str(exc)
        return self
    def __exit__(self,*args):
        self.stop.set()
        if hasattr(self,'thread'):self.thread.join()
        self.duration=time.perf_counter()-self.t
    def stats(self,part=None):
        r=[q for q in self.records if not part or q['part']==part]
        out=dict(samples=len(r),start=self.stamp,wall_s=time.perf_counter()-self.t if not hasattr(self,'duration') else self.duration,
                 error=self.error,interpretation='Whole device and whole host except for process memory and process CPU percent. Process CPU 100% = one logical core.')
        if r:
            for k in ('util','watt','used_MiB','degC','mhz','process_MiB','cpu_pct','host_pct'):
                z=np.array([q[k] for q in r])
                out[k]=dict(mean=float(z.mean()),max=float(z.max()),q50=float(np.quantile(z,.5)),q90=float(np.quantile(z,.9)))
        return out