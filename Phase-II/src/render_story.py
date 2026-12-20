"""Offline scripted cinematography. WebGL loads the scientific rig and original motion table."""
from io_apex import *
from lab_preview import Launch,visit
import os,time,base64,subprocess,sys,shutil
import pandas as pd,numpy as np
L=Path(os.environ['APEX_LIB'])
ART=Path(os.environ['APEX_WORK'])/'tmp/film'
MEDIA=ROOT/'media';R=OUT/'release';A=R/'directions'
ART.mkdir(exist_ok=True,parents=True)
FF=Path(os.getenv('APEX_FF',shutil.which('ffmpeg') or ROOT.parents[1]/'Caches/ffmpeg/bin/ffmpeg.exe'))
def payload():
    v=pd.read_csv(R/'synthesis/community.csv').query('branch=="all"').set_index('cell')
    assert len(v)==72 and (v['focal.L']<1).all() and (v.absolute>1).sum()==36
    settings=json.loads(v.reset_index()[['cell','food','focal.L','absolute']].rename(columns={'focal.L':'L'}).to_json(orient='records',double_precision=12))
    g=[dict(L=float(v.loc[j,'focal.L']),cell=j) for j in (332,672,1012)]
    switches=pd.read_csv(A/'arm_checks.csv')[['cell','original','se','n']]
    assert len(switches)==12 and switches.n.sum()==1475 and (switches.original<0).all()
    raw=pd.read_csv(R/'observations/estimates.csv')
    learning=raw[raw.question.eq('total')&((raw.panel.eq('CC_main')&raw.setting.eq('expanded'))|(raw.panel.eq('CC_stress')&raw.setting.eq('unpredictable')))]
    learning=learning.sort_values('estimate',ascending=False)[['n','estimate','low','high','family']]
    assert list(learning.n)==[16384,512] and list((learning.estimate*100).round(2))==[6.26,-10.94]
    t=pd.read_csv(OUT/'cranial/book/limits.csv').query("mode=='published' and specimen=='BHI 3033' and mm==25").set_index('key')
    q=t.loc[['F','G','F+G'],'limit_MPa'].to_numpy()
    assert abs(q[2]-1/(1/q[0]+1/q[1]))<1e-9
    return dict(settings=settings,gallery=g,switches=switches.to_dict('records'),learning=learning.to_dict('records'),teeth=q.tolist())
def prep(b):
    p=b.tab(1920,1080)
    visit(p,'reach','lang=en')
    p.add_script_tag(content=(L/'Atlas/measurements.js').read_text(encoding='utf8'))
    p.add_script_tag(content=(ROOT/'src/film.js').read_text(encoding='utf8'))
    s=base64.b64encode((L/'Plates/32 Shared.png').read_bytes()).decode()
    p.evaluate('''async s=>{window.sectionsImage=new Image();sectionsImage.src='data:image/png;base64,'+s;await sectionsImage.decode()}''',s)
    print('initial',p.evaluate('x=>composeFilm(x)',payload()),flush=True)
    return p
def frame(p,i):
    raw=base64.b64decode(p.evaluate('k=>movieFrame(k)',i))
    assert raw[:4]==b'\x89PNG'
    return raw
def test(p):
    stats=[];t=time.perf_counter()
    for k in ['cover','Arms','Learning','Torque','Outcomes','Contact',5,118,120,186,240,361,421,668,711,775,1002,1092,1194,1247]:
        s=time.perf_counter()
        (ART/(str(k)+'.png')).write_bytes(frame(p,k));stats.append(time.perf_counter()-s)
    print('seconds',round(time.perf_counter()-t,2),'mean',round(np.mean(stats),3))
    print(p.evaluate('movieReport()'))
def render(p,b):
    start=time.perf_counter();movie=ART/'After_the_boundary.mp4'
    for k in ['cover','Arms','Learning','Torque','Outcomes','Contact']:(ART/(k+'.png')).write_bytes(frame(p,k))
    cmd=[str(FF),'-hide_banner','-loglevel','error','-nostdin','-y','-f','image2pipe','-framerate','24','-vcodec','png','-i','pipe:0',
      '-an','-filter:v','scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=limited',
      '-c:v','libx264','-preset','slow','-threads','9','-crf','15','-g','48','-pix_fmt','yuv420p','-profile:v','high','-level:v','4.1','-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
      '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv','-movflags','+faststart',
      '-metadata','title=After the boundary | PROJECT APEX II','-metadata','comment=Research draft. Skeleton adapted from Sellers et al. 2017 CC BY 4.0. Modified geometry, poses and experimental rig.',
       str(movie)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for i in range(1248):
                proc.stdin.write(frame(p,i))
                if i%120==0:print('frame',i,round(time.perf_counter()-start,2),flush=True)
        finally:proc.stdin.close()
        assert proc.wait()==0
    info=p.evaluate('movieReport()')
    assert not (info['overflow'] or b.requests or b.alarms) and info['maxerr']<1.e-5
    info.update(n=1248,seconds=52,wall=time.perf_counter()-start,sha256=sha(movie),movie_bytes=movie.stat().st_size)
    for k in ['cover','Arms','Learning','Torque','Outcomes','Contact']:shutil.copyfile(ART/(k+'.png'),MEDIA/(k+'.png'))
    shutil.copyfile(movie,MEDIA/movie.name)
    put(R/'film/frames.json',info);put(R/'film/shown.json',payload())
    print(info,flush=True)
if __name__=='__main__':
    b=Launch()
    try:
        p=prep(b)
        if '--final' in sys.argv:render(p,b)
        else:test(p)
    finally:b.close()