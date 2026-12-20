"""Extend the independent CPU time audit to the extra Span20 footprints.
Call only after the full GPU width sweep. Original Clock20 and Span20 counts stay separate.
"""
from cpu_bounds import *
from scipy.ndimage import uniform_filter
import collections
import csv, itertools
G=RES/'span20'
def compute_masks(b,j,h,widths):
    bit,pitch=m.witness.masks(b,j)
    # Obtain analytical point energies at each quadrature station.
    P,_,slope=m.witness.solve(bit,pitch,h,matrices=True)
    mul=int(round(pitch*1000./h))
    y,x=np.where(bit.repeat(mul,axis=0).repeat(mul,axis=1))
    i=(y-y.min())[:,None]*2+[0,0,1,1]
    k=(x-x.min())[:,None]*2+[0,1,0,1]
    a=np.zeros((int(i.max()+1),int(k.max()+1)))
    for d in sorted(widths):
        n=round(2*d/h)
        a[i,k]=1.
        # Separable running means, all full windows, zero padding outside.
        use=uniform_filter(a,size=n,mode='constant',cval=0.)>1.-1.e-9
        ar=np.empty((int(use.sum()),7))
        for col in range(7):
            a[i,k]=P[:,col].reshape(-1,4)
            ar[:,col]=uniform_filter(a,size=n,mode='constant',cval=0.)[use]
        yield d,ar,slope
def work(group):
    b,j,h=group
    path=G/'cpu'/f'{b}_{j}_{h}.json'
    if path.exists():return readj(path)
    out=[];ws={w for bb,jj,hh,w in widths if (bb,jj,hh)==group}
    for d,ar,slope in compute_masks(b,j,h,ws):
        for (c,body,law),x in sorted(loads.items()):
            if b!=body:continue
            r=table0[c,b,law,j,h,d]
            assert int(r['count'])==len(ar)
            t=int(r['at'])-1;peak=float(r['peak'])
            result=m.check_time(np.ascontiguousarray(x[:,m.SHAFT.index(j),:]),ar,slope,t,peak)
            out.append(dict(case=c,body=b,law=law,shaft=j,pitch_mm=h,width_mm=d,step=t+1,reported_MPa=peak,load=r['load'],**result))
    print(group,len(out),round(time.perf_counter()-start,2),'s',flush=True)
    writej(path,out);return out
if __name__=='__main__':
    start=time.perf_counter()
    table0={(r['case'],r['body'],r['law'],int(r['shaft']),float(r['pitch_mm']),float(r['width_mm'])):r for r in readtab(G/'windows.csv')}
    assert len(table0)==16896
    widths={k[1:2]+k[3:] for k in table0};assert len(widths)==132
    groups=sorted({k[:3]for k in widths});assert len(groups)==36
    loads,_=initial()
    with ThreadPoolExecutor(max_workers=4)as pool:
        rows=sum(pool.map(work,groups),[])
    assert len(rows)==16896
    table(G/'bounds.csv',rows);shutil.copyfile(G/'bounds.csv',m.DATA/'Span20_bounds.csv')
    result=dict(series=len(rows),direct=sum(r['direct']for r in rows),bounded=sum(r['bounded']for r in rows),
                max_error_MPa=max(r['error_MPa']for r in rows),max_gap_MPa=max(r['upper_gap_MPa']for r in rows),elapsed=time.perf_counter()-start)
    writej(G/'cpu_summary.json',result)
    print(result);checkpoint('Span20_bounded',sha=sha(G/'bounds.csv'),**result)
