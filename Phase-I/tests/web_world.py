"""Offline test of all paired body transforms and support envelopes."""
from web_lab import *
from world_cases import source
from common import readj,RES
import numpy as np,hashlib
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main():
    count=frames=windows=0;traces=0;dmetric=0;begin=time.monotonic()
    with browser(1460,975) as page:
        errors,net=load(page);js=page.evaluate
        page.click('#rDirect')
        page.wait_for_function("()=>$('rWait').hidden&&Release.current.packet")
        assert js("()=>!S.view.flat&&S.view.host===$('rView')&&Release.current.ghost.children.length===21")
        shot(page,'release_all',True);shot(page,'release')
        page.click('#rTen')
        assert js("()=>Math.abs(Release.current.packet.t[Release.current.frame]-Release.current.packet.info.f.tilt10)<.00001")
        page.click('#rNext');page.click('#rPrev')
        page.click('#rLast');page.click('[data-rview="front"]')
        shot(page,'release_front')
        page.click('#rPlay');page.wait_for_function("()=>Release.current.playing&&Release.current.frame>=6")
        page.click('#rPlay')
        page.click('#rMode [data-key="hinge"]')
        assert js("()=>!Release.current.ghost.visible&&Release.current.mode==='hinge'")
        page.click('#rMode [data-key="free"]');page.click('#rMode [data-key="paired"]')
        page.click('[data-rview="oblique"]')
        names=js('()=>cfg.names')
        for k,c,l in readj(RES/'world/protocol.json')['schedule']:
            ident='_'.join([k,c,l]);o,normal=source(k,c,l)
            for s in ('world','couple'):
                result=js("""async ([k,c,l,s])=>{
                $('rAnimal').value=k;$('rCtrl').value=c;$('rLaw').value=l;$('rStudy').value=s;
                await Release.open(true);$('rLast').click();
                const r=Release.current,z=r.packet,out={k:z.info.ident,n:z.info.n,source:z.info.source,poses:[],hashes:{}};
                for(let key of ['t','hpose','fpose','hangle','fangle','hC','fC','hFz','fFz']){
                  let d=await crypto.subtle.digest('SHA-256',z[key]);
                  out.hashes[key]=Array.from(new Uint8Array(d)).map(b=>b.toString(16).padStart(2,'0')).join('')
                }
                for(let i=0;i<21;i++)for(let m of [S.view.objects[i],r.ghost.children[i]])out.poses.push([...m.position.toArray(),m.quaternion.w,m.quaternion.x,m.quaternion.y,m.quaternion.z]);
                return out
                }""",[k,c,l,s])
                assert result['k']==ident and result['source']==s
                n=result['n'];frames+=2*n;count+=1
                saved={};h=result['hashes']
                for p,name in [('h','hinge'),('f','free')]:
                    folder=RES/s/name/ident
                    folder0=normal if s=='world' and p=='h' else folder
                    with np.load(folder0/'trace.npz') as z:
                        col=[list(z['bodies']).index(b) for b in names]
                        a=z['states'][:n,col,:7].astype('f4')
                        assert digest(z['time'][:n])==h['t']
                        assert digest(a)==h[p+'pose']
                        assert digest(z['grf'][:n,[2,7]].astype('f4'))==h[p+'Fz']
                        saved[p]=a[-1].astype(float)
                    with np.load(folder/'impulses.npz') as z:
                        assert digest(z['angle'][:n])==h[p+'angle']
                        assert digest(z['com'][1:1+n])==h[p+'C']
                poses=np.array(result['poses']).reshape(21,2,7)
                for j,p in enumerate(['f','h']):
                    tr=saved[p].copy();tr[:,0]-=saved['h'][0,0]
                    tr[:,3:]/=np.linalg.norm(tr[:,3:],axis=1)[:,None]
                    dmetric=max(dmetric,float(abs(poses[:,j]-tr).max()))
                assert dmetric<1.e-6
                if s=='world':
                    data=js("""()=>{
                     let answers=[];
                     for (let ms of [5,25,50,100])for(let j of [0,1,2]){
                       $('rBin').value=ms+' ms';$('rTarget').value=String(j);$('rBin').onchange();
                       const a=Release.current.envelope.a;
                       answers.push({ms,j,n:a.length,out:a.filter(d=>d.gap>.001).length,lat:a.filter(d=>d.side>.001).length,
                        head:$('rOutside').textContent,weight:a.reduce((v,d)=>v+(d.gap>.001?d.J:0),0)});
                     }return answers
                    }""")
                    with np.load(RES/'footprint/trials'/ident/'limits.npz') as z:
                        for r in data:
                            p='w%d_'%r['ms'];j=r['j'];gap=z[p+'gap'][:,j]
                            assert len(gap)==r['n'] and int(sum(gap>.001))==r['out'] and r['head'].startswith(str(r['out'])+' / ')
                            assert abs(r['weight']-z[p+'normal'][gap>.001].sum())<.15
                            assert int(sum(z[p+'lateral'][:,j]>.001))==r['lat']
                            if j==2:windows+=len(gap)
            print(ident,frames,flush=True)
        page.select_option('#rStudy','world');page.wait_for_function("()=>$('rWait').hidden&&Release.current.packet.info.source==='world'")
        for selector,expected in [('#rCsv',js('()=>Release.current.packet.info.n*42')),('#rSupportCsv',js('()=>Release.current.envelope.a.length'))]:
            with page.expect_download() as d:page.click(selector)
            with d.value.path().open(encoding='utf-8-sig',newline='') as f: rows=list(csv.reader(f))
            assert len(rows)==1+expected and all(len(r)==len(rows[0]) for r in rows)
            traces+=expected
        for w in (1440,1280,1140,965,862,760,690,580,414,390,360,320):
            page.set_viewport_size({'width':w,'height':850})
            page.wait_for_timeout(100)
            assert js("()=>document.documentElement.scrollWidth<=innerWidth+1"),w
            if w in [390,1280]:shot(page,'release_'+str(w),True)
        page.set_viewport_size({'width':1440,'height':900})
        page.click('[data-tab="gait"]');page.wait_for_function("()=>S.view.host===$('viewer')&&S.view.last===S.id")
        assert js('()=>!Release.current.ghost.visible&&S.view.layers.visible&&S.view.objects.length===21')
        assert not net and not errors and page.locator('#fault').is_hidden(),(errors,net)
        rec=dict(pairs=count,frames=frames,points=frames*21,support_windows=windows,comparisons=count*9,
            max_transform=dmetric,csv_rows=traces,network=net,seconds=time.monotonic()-begin)
        assert rec['points']==readj(RES/'world/lab.json')['samples'] and windows==82586
        writej(LOG/'web_world.json',rec);print(rec,flush=True)
if __name__=='__main__':main()
