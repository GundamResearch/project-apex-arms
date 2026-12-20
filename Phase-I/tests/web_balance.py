"""Browser, local path, export, pose, telemetry and layout checks for free controls."""
from web_lab import *
from common import RES,readtab
import numpy as np,hashlib
from lab_data import BODY
def main(partial):
    with browser(1460,962)as page:
        js=page.evaluate;errors,net=load(page)
        page.click('[data-tab="balance"]')
        def ready():
            page.wait_for_function("()=>S.tab==='balance'&&Balance.snapshot.packet&&$('uWait').hidden")
        ready();shot(page,'control',True)
        assert js("()=>Balance.snapshot.ghost.visible")
        page.click('#uStart');page.click('#uPlay');page.wait_for_timeout(310);page.click('#uPlay')
        assert js("()=>Balance.snapshot.frame>4&&!Balance.snapshot.motion")
        for w in [1370,1163,1161,1159,1090,962,927,890,821,797,776,728,725,683,611,601,425,390,360,320]:
            page.set_viewport_size({'width':w,'height':873});page.wait_for_timeout(120)
            if w in [390,320,1163,890]:shot(page,'control'+str(w),True)
            assert js('()=>document.documentElement.scrollWidth<=innerWidth+1&&$("uView").clientWidth>244&&$("uAnalysis").scrollWidth<=$("uAnalysis").clientWidth+1'),w
        page.set_viewport_size({'width':1440,'height':955})
        page.select_option('#uMetric','3')
        if not partial:
            assert js("()=>!!cfg.control.branch.H")
            page.select_option('#uMetric','14');page.click('#uLast');shot(page,'hip',True)
            page.select_option('#uMode','base');page.select_option('#uBack','off');page.click('#uStart')
            page.select_option('#uMode','full')
        page.select_option('#uStudy','B');ready()
        page.select_option('#uArm','Q');ready()
        page.select_option('#uSurface','disk');ready()
        page.select_option('#uWrap','balanced');ready()
        page.select_option('#uKey','Stan-H0');ready()
        page.select_option('#uMetric','4');page.click('[data-uview="side"]');page.click('#uLast')
        info=js("()=>Balance.snapshot.packet.info")
        assert 'Stan_H0_Q_disk_balanced' in info['ident']
        with page.expect_download()as dl:page.click('#uCsv')
        with dl.value.path().open(encoding='utf-8-sig')as f:r=list(csv.DictReader(f))
        dl.value.delete()
        assert len(r)==sum(a['n'] for a in info['settings'].values())
        assert abs(float(r[-1]['t_s'])-float(page.inner_text('#uTime')))<.000051
        page.click('#uStart');page.click('#uPlay');page.click('[data-tab="gait"]')
        assert js("()=>!Balance.snapshot.ghost.visible&&!Balance.snapshot.motion&&S.view.layers.visible")
        traces=js("""async()=>{
          let result=[];
          async function sha(v){const b=await crypto.subtle.digest('SHA-256',new Uint8Array(v.buffer,v.byteOffset,v.byteLength));
            return Array.from(new Uint8Array(b),q=>q.toString(16).padStart(2,'0')).join('')}
          for(let name in cfg.control.catalog){
            let d=await loadData('control_'+name);
            for(let [k,row] of Object.entries(d.info.settings)){
               result.push([name,k,row,await sha(d[k+'_p']),await sha(d[k+'_read'])])
            }
          }
          return result
        }""")
        if not partial:assert len(traces)==len(readtab(RES/'hip/lab.csv'))
        import scipy.spatial.transform as st
        frames=0
        for name,key,item,h1,h2 in traces:
            file=RES/('hip' if name.startswith('H')else'attitude')/'check'/item['id']/'trace.npz'
            assert item['sha']==hashlib.sha256(file.read_bytes()).hexdigest()
            with np.load(file)as z:
                states=z['states'];t=z['time'];pose=states[:,[list(z['bodies']).index(k)for k in BODY],:7]
                assert h1==hashlib.sha256(pose.astype('<f4').tobytes()).hexdigest()
                tr=states[:,list(z['bodies']).index('Trunk')];R=st.Rotation.from_quat(tr[:,3:7],scalar_first=True).as_matrix()
                pitch=np.degrees(np.arcsin(-R[:,2,0]));roll=np.degrees(np.arcsin(R[:,2,1]));yaw=np.degrees(np.arctan2(-R[:,0,1],R[:,1,1]))
                sensor=z['sensors'];idx=np.arange(len(t))*50//20
                active=sensor[idx,9:].reshape(len(t),2,-1)
                if key=='off':assert not np.any(active)
                if name.startswith('B'):active=np.concatenate((active,np.zeros((len(t),2,1))),2)
                if key=='base':assert not np.any(active[:,:,2])
                read=np.column_stack((t,tr[:,:3],pitch,roll,yaw,z['angle'],z['grf'][:,[2,7]],z['stress'].max(1),sensor[idx,0],active.reshape(len(t),-1)))
                assert h2==hashlib.sha256(read.tobytes()).hexdigest(),name
                frames+=len(t)
        assert not net and not errors,(net,errors)
        q=dict(clips=len(traces),frames=frames,poses=frames*21,channels=18,sha256=len(traces)*3,csv_rows=len(r),web=net)
        if not partial:writej(LOG/'web_balance.json',q)
        print(q)
if __name__=='__main__':main('--partial'in sys.argv)
