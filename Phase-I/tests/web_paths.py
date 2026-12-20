"""Cross-check every displayed muscle point and every crossing in an offline browser."""
from web_lab import *
import numpy as np
import zlib
RAW=ROOT/'results'/'path_audit'
def crc(a):return zlib.crc32(np.ascontiguousarray(a).tobytes())
def check():
    start=time.perf_counter()
    rec={}
    models=json.loads((ROOT/'results'/'lab_data.json').read_text('utf8'))['muscle_streams']
    with browser() as page:
        errors,out=load(page)
        js=page.evaluate
        page.click('[data-tab="routes"]')
        def ready(name):
            page.wait_for_function("k=>$('routeWait').hidden && Routes.inspect().current===k",arg=name,timeout=18000)
        ready('NR30_disk085')
        assert page.inner_text('#routeLabel')=='RightIT2' and page.inner_text('#routeStatus')=='新增深交叠'
        page.click('#routeFocus');page.click('#routePlay')
        v=page.inner_text('#routeTime')
        page.wait_for_function("x=>$('routeTime').textContent!==x",arg=v)
        page.click('#routePlay')
        page.click('#routeWorst')
        assert float(page.inner_text('#rSigned'))<-31
        page.click('#rFind')
        with page.expect_download() as dl:page.click('#routeCSV')
        d=dl.value
        with d.path().open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        d.delete()
        assert len(rows)==js("Routes.inspect().data.start[2001]")
        assert len(set(row['time_s'] for row in rows if row['new']=='1'))==485
        page.click('#through');page.click('#showOthers')
        for key in models:
            page.select_option('#rSpec',key)
            ready(key)
            ans=js("""()=>{
              const {data:d}=Routes.inspect();
              const tbl=Uint32Array.from({length:256},(_,n)=>{let r=n;for(let i=8;i--;)r=r&1?(0xedb88320^(r>>>1)):r>>>1;return r});
              const hash=a=>{let c=-1;for(const v of new Uint8Array(a.buffer,a.byteOffset,a.byteLength))c=tbl[(c^v)&255]^(c>>>8);return (c^-1)>>>0};
              const hits=Array.from({length:6},(_,j)=>{const s=new Set(),u=new Set();for(let r=d.start[j*2001];r<d.start[j*2001+2001];r++){
                if(d.anchors[r*9+6])s.add(d.anchors[r*9]);if(d.anchors[r*9+7])u.add(d.anchors[r*9])}
                return [s.size,u.size]});
              return {hits,crc:[hash(d.muscle),hash(d.anchors),hash(d.start),hash(d.lost),hash(d.older)],n:d.start[12006],
                 displayed:d.info.summary.map(s=>[+s.new_frames,+s.new_persistent_frames]),labels:d.info.labels}
            }""")
            folder=ROOT/models[key].get('archive','results/path_audit')
            assert folder in [RAW,ROOT/'results/extra_paths']
            z=np.load(folder/(key+'_paths.npz'))
            assert list(z['names'])==ans.pop('labels')
            assert crc(z['relative'])==ans['crc'][0]
            a=np.load(folder/(key+'_crossings.npz'))['data']
            a=a[(a[:,10]==1)&(np.abs(a[:,3:5]).max(1)<.235)]
            # Rebuild using structured column sorting for distinct frame, shaft, path and depth.
            ii=np.rec.fromarrays([a[:,k] for k in [2,0,1,7]])
            a=a[np.argsort(ii,kind='stable')]
            wire=a[:,[0,1,3,4,7,8,11,12,9]].copy()
            wire[:,2:6]*=1e5
            assert crc(np.rint(wire).astype('<i2'))==ans['crc'][1],(key,ans['crc'])
            of=np.searchsorted(a[:,2]*2001+a[:,0],np.arange(12007))
            assert crc(of.astype('<u4'))==ans['crc'][2]
            lost=((a[:,8]>0)&(a[:,7]<0)).astype('u1')
            older=((a[:,8]<=0)&(a[:,8]-a[:,7]>.005)).astype('u1')
            assert [crc(lost),crc(older)]==ans['crc'][3:]
            assert ans['hits']==ans.pop('displayed') and ans['n']==len(a)
            rec[key]=ans
            for j in [1,2,3,4,5,0]:
                page.select_option('#rBone',str(j))
                assert page.locator('#rFind').is_enabled()==bool(ans['hits'][j][0])
                lo,hi=of[2001*j],of[2001*(j+1)]
                for f,bb in [(older,'#rOlder'),(lost,'#rLost')]:
                    assert page.locator(bb).is_enabled()==bool(f[lo:hi].any())
                    if f[lo:hi].any() and key.startswith('MD3TC5-H0_disk085_S4'):
                        page.click(bb)
                        assert '消失' in page.inner_text('#routeStatus') or '加深' in page.inner_text('#routeStatus')
                        if j==0:shot(page,'lostFocus')
                page.click('#routeWorst')
                assert page.inner_text('#rSigned')!='—'
        for tab in ('jaw','gait','lab','pool','routes','gait','routes'):
            page.click(f'[data-tab="{tab}"]')
            if tab=='routes':ready(key)
        js("""()=>{for(const k of ['F20','A20','Stan','NR30_disk085']){$('rSpec').value=k;$('rSpec').dispatchEvent(new Event('change'))}}""")
        ready('NR30_disk085')
        assert not (errors or out),(errors,out)
        result=dict(streams=rec,anchors=sum(v['n'] for v in rec.values()),points=501*78*18*len(rec),n_sections=len(rec)*6,csv=len(rows),errors=errors,outbound=out,seconds=time.perf_counter()-start)
        writej(LOG/'offline_path_test.json',result)
        print({k:v for k,v in result.items() if k!='streams'})
if __name__=='__main__':check()
