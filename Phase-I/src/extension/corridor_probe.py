"""Auxiliary geometry check using fixed observed S trajectories, irrespective of success.
L and S use identical anchors, paths and local planes. No integration or selection by duration.
"""
from plan12 import *
import path_audit as pa
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
V=RES/'corridor16c';SRC=RES/'gradient14'
def one(q):
    case,law,arc=q
    src=SRC/'inputs'/f'N_{case}_S'
    path=SRC/'runs'/f'N_{case}_S_{law}_local'
    x=ET.fromstring(gzip.decompress((src/'configuration.xml.gz').read_bytes()))
    repl=ET.fromstring(gzip.decompress((V/'inputs/N_P01_L/configuration.xml.gz').read_bytes()))
    ident=f'L_on_S_{case}_{law}_{arc}'
    # Keep all anchors, origins, poses, muscle XML and motion from S.
    for z in x.findall("JOINT[@Type='Fixed']"):
        p=repl.find("JOINT[@ID='"+z.get('ID')+"']")
        assert p.get('StressOrientation')==z.get('StressOrientation')
        for key in ('StressBitmap','StressBitmapDimensions','StressBitmapPixelSize'):z.set(key,p.get(key))
    with tempfile.TemporaryDirectory(dir=W,prefix='Lroute_')as temp:
        d=Path(temp);(d/'configuration.xml.gz').write_bytes(gzip.compress(ode.to_bytes(ET.ElementTree(x)),mtime=0))
        v,raw,_,sample=pa.audit(ident,(d,path),arc,False,True)
    cloud=sample[sample[:,10]>0]
    if arc==48:
        out=V/'probes';out.mkdir(exist_ok=True)
        np.savez_compressed(out/(ident+'.npz'),crossing=cloud[:,[0,1,2,3,4,7,8]])
    def metrics(a):
        pre=a[a[:,8]<=0];delta=pre[:,8]-pre[:,7]
        return dict(crossings=len(a),intrusive=len(np.unique(a[a[:,11]>0,0])),
            lost=len(np.unique(a[(a[:,8]>0)&(a[:,7]<0),0])),worse=len(np.unique(pre[delta>.005,0])),
            max_deeper_mm=np.max(delta,initial=0.)*1000,prior_deep=len(np.unique(pre[pre[:,8]<-.005,0])),
            worst_signed_mm=np.min(a[:,7],initial=1.)*1000)
    result=[]
    for k in [0,2,1,-1]:
        cells=cloud if k<0 else cloud[cloud[:,2].astype(int)%3==k]
        area='All'if k<0 else pa.bones[k].replace('LeftMid','').replace('RightMid','').replace('Joint','')
        result.append(dict(case=case,law=law,arc=arc,region=area,frames=v['T'],sha_trace=sha(path/'trace.npz'),**metrics(cells)))
    return result
def main():
    opts=list(itertools.product(['P01','Q01','P02','P03','P04'],LAWS,[48,96]))
    checkpoint('L16_paths_start',sha=sha(__file__),traces=10,angles=[48,96])
    with Meter('preload_L16',1.)as t,ThreadPoolExecutor(3)as pool:
        t.stage='pose';results=[r for x in pool.map(one,opts)for r in x]
    for k in sorted(set(x['region']for x in results)):
        for arc in [48,96]:
            group=[a for a in results if a['region']==k and a['arc']==arc]
            print(k,arc,len(group),sum(bool(a['worse']or a['lost']or a['intrusive'])for a in group),max(q['max_deeper_mm']for q in group),max(q['lost']for q in group),flush=True)
    table(V/'sections_fixed.csv',results)
    shutil.copyfile(V/'sections_fixed.csv',ROOT/'publication/data/L16_clearance.csv')
    checkpoint('L16_paths_end',sha=sha(V/'sections_fixed.csv'),n=len(results))
if __name__=='__main__':main()