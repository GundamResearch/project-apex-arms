"""Reintegrate each strictly cleared proposal from frozen body definitions."""
from common import *
import clearance_tests as ct, factorial as fx, path_audit as pa,margin_capture as cap
from argparse import ArgumentParser
from xml.etree import ElementTree as ET
import gzip
RC=RES/'respace'
OUT=RC/'validation'
def panel():
    trunk=readj(RES/'trichannel/verification/protocol.json')['choices']
    pool={}
    assert sha(RC/'selection.json')==readj(RC/'summary.json')['names']
    for leg,r in readj(RC/'selection.json').items():
        parent=r['parent']
        orig,opts=trunk[parent]
        cfg=readj(IN/'patterns'/(leg+'.json'))['patterns']
        ref=readj(IN/'patterns'/(opts['bitmap_file']+'.json'))['patterns']
        assert all(cfg[g]==ref[g] for g in ['Tarsus','Shank']) and cfg['Thigh']!=ref['Thigh']
        assert sha(IN/'patterns'/(leg+'.json'))==r['sha']
        q=fx.evaluate(np.array(orig),detail=True)
        assert abs(q['shape']['mass']-fx.M0)<1.e-8
        name=leg+'-'+parent.split('-')[1]
        pool[name]=(np.array(orig),dict(bitmap_file=leg,bitmap_hash=r['sha'],tensor_fraction=.5))
    return pool
def verify(pool):
    check=[]
    for name in pool:
        leg=name.split('-')[0]
        sel=readj(RC/'selection.json')[leg]
        data=np.load(RC/(sel['parent']+'.npz'))
        src=OUT/'ode'/(name+'_P00_box_local')
        xml=ET.fromstring(gzip.decompress((src/'configuration.xml.gz').read_bytes()))
        for side in (0,3):
            mask,d,c=pa.board(xml.find("JOINT[@ID='"+pa.bones[side]+"']"))
            cloud=data['full_points']
            xyz=cloud[:,:2].copy()
            L=data['zero_full'].copy()
            if side==3:xyz[:,1]*=-1;L[:,1]*=-1
            gap=pa.sd((mask,d,c),xyz)
            ok=cloud[:,2]>0.
            clear=gap[ok].min()*1.e3;inc=(cloud[~ok,2]-gap[~ok]).max()*1.e3
            peak=abs(L@cap.stencil((mask,d,c))).max()*1.e-6
            assert max(abs(sel['validation'][k]-v) for k,v in [('min_clear_mm',clear),('old_mm',inc),('whole_MPa',peak)])<1.e-6
            check.append(dict(key=name,side=side,area=mask.sum()*d.prod(),min_clear_mm=clear,worst_mm=inc,peak=peak))
    table(OUT/'mapping.csv',check)
def main(n):
    t=time.perf_counter()
    OUT.mkdir(exist_ok=True);ct.OUT=OUT
    pool=panel();trials={'P00':{'traction':.85},'Q00':{'traction':1.}}
    writej(OUT/'protocol.json',dict(subjects=pool,trials=trials,controls=['S4','G19'],criteria=sha(ROOT/'docs/股段正净空.md'),
          selection=sha(RC/'selection.json')))
    checkpoint('respace_test',protocol=sha(OUT/'protocol.json'))
    groups,steps=ct.movements(trials,pool,n,True,'respace_validation',True)
    verify(pool)
    records=ct.spatial(groups)
    for r in groups:
        r['loss']=int(r['box_lost_positive_clearance_frames'])+int(r['disk_lost_positive_clearance_frames'])
        r['strict']=r['qualified'] and r['no_worsening'] and not r['loss']
    table(OUT/'validation.csv',groups)
    s=dict(solves=4*len(groups),groups=len(groups),steps=steps,motion=sum(r['qualified'] for r in groups),
            without_new=sum(r['qualified'] and r['no_new'] for r in groups),stable=sum(r['qualified'] and r['no_worsening'] for r in groups),
            strict=sum(r['strict'] for r in groups),names=[r['key']+'_'+r['case']+'_'+r['control'] for r in groups if r['strict']],
            paths=sum(r['n_paths'] for r in records),duration=time.perf_counter()-t)
    writej(OUT/'summary.json',s);checkpoint('respace_validation',**s);print(s)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--threads',type=int,default=6);main(p.parse_args().threads)