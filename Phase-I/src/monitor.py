"""System-wide NVML readings (WDDM) and process-tree resources. Sampling is best effort."""
from common import *
import threading, psutil, warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    import pynvml as nv
class Meter:
    def __init__(self,name,period=.08):
        self.label=name;self.period=period;self.stage='init';self.rows=[]
        self.proc=psutil.Process()
        self.start_t=time.perf_counter()
        self.end=threading.Event()
        self.thread=threading.Thread(target=self.sample,daemon=True)
        try:
            nv.nvmlInit();self.dev=nv.nvmlDeviceGetHandleByIndex(0)
        except Exception:self.dev=None
    def sample(self):
        def gpu(fn,*args):
            try:return float(fn(self.dev,*args))
            except Exception:return 0.
        psutil.cpu_percent()
        last={}
        while not self.end.is_set():
            now=time.perf_counter()
            rss=0.;cores=0.;lst={}
            for pr in [self.proc]+self.proc.children(recursive=True):
                try:
                    ti=pr.cpu_times();rss+=pr.memory_info().rss
                    lst[pr.pid]=(now,ti.user+ti.system)
                    if pr.pid in last:
                        t0,c=last[pr.pid]
                        cores+=(ti.user+ti.system-c)/(now-t0)
                except (OSError,psutil.Error):pass
            last=lst
            try:
                util=nv.nvmlDeviceGetUtilizationRates(self.dev).gpu;used=nv.nvmlDeviceGetMemoryInfo(self.dev).used
            except Exception:util=0;used=0
            row=dict(t_s=round(now-self.start_t,5),stage=self.stage,host_cpu_pct=psutil.cpu_percent(),process_active_cores=round(cores,3),
                process_rss_MiB=round(rss/1048576,1),available_RAM_MiB=round(psutil.virtual_memory().available/1048576,1),
                gpu_pct=util,vram_all_MiB=round(used/1048576,1),gpu_W=gpu(nv.nvmlDeviceGetPowerUsage)/1000.,
                gpu_C=gpu(nv.nvmlDeviceGetTemperature,nv.NVML_TEMPERATURE_GPU),sm_MHz=gpu(nv.nvmlDeviceGetClockInfo,nv.NVML_CLOCK_SM))
            self.rows.append(row)
            self.end.wait(self.period)
    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):
        self.end.set();self.thread.join()
        if self.rows:table(LOG/(self.label+'-telemetry.csv'),self.rows)
        stats={}
        for stage in set(r['stage'] for r in self.rows):
            rows=[r for r in self.rows if r['stage']==stage]
            stats[stage]={'samples':len(rows)}
            for k in list(rows[0])[2:]:
                a=np.array([r[k] for r in rows])
                stats[stage][k]=dict(min=a.min(),median=np.median(a),max=a.max(),mean=a.mean())
        writej(LOG/(self.label+'-telemetry.json'),stats)