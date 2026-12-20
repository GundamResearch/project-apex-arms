"""Decode the master, count frames, verify subtitle timing, save a contact sheet outside the study."""
import json,subprocess,hashlib,re,os
from pathlib import Path
R=Path(__file__).resolve().parents[1]
media=R/'publication'/'media';name='APEX-forces';p=media/(name+'.mp4')
def read(path):return json.loads(path.read_text('utf8'))
m=json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json','-show_format','-show_streams','-count_frames',p]))
v=next(x for x in m['streams']if x['codec_type']=='video');a=next(x for x in m['streams']if x['codec_type']=='audio')
assert [v['width'],v['height'],v['r_frame_rate'],v['codec_name'],v['pix_fmt']]==[1080,1920,'24/1','h264','yuv420p']
assert int(v['nb_read_frames'])==960 and a['codec_name']=='aac'
assert max(abs(float(x['duration'])-40)for x in (a,v,m['format']))<.035
def stamps(f):
    text=f.read_text(encoding='utf-8-sig')
    assert '\ufffd'not in text
    def sec(t):
        h,m,s=t.replace(',','.').split(':');return int(h)*3600+int(m)*60+float(s)
    spans=[(sec(l),sec(r))for l,r in re.findall(r'([\d:.,]+) --> ([\d:.,]+)',text)]
    assert len(spans)==14 and all(0<=x<y<=40 for x,y in spans)
    assert all(u[1]<=w[0]for u,w in zip(spans,spans[1:]))
    return spans
sets=[stamps(media/(name+'.'+l+'.'+k))for k in ('vtt','srt')for l in ('en','zh')]
assert all(q==sets[0]for q in sets)
d=Path(os.environ['APEX_TEMP'])/'qa'/'encoded-forces.jpg'
subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-xerror','-y','-i',p,'-vf',r'select=eq(n\,0)+eq(n\,69)+eq(n\,144)+eq(n\,221)+eq(n\,302)+eq(n\,381)+eq(n\,447)+eq(n\,520)+eq(n\,605)+eq(n\,751)+eq(n\,850)+eq(n\,948),scale=224:-2,tile=6x2:padding=3:color=0x9aa9a7','-frames:v','1','-q:v','2','-update','1',d],check=True)
q=dict(sha=hashlib.sha256(p.read_bytes()).hexdigest(),frames=960,seconds=40,duration_audio=float(a['duration']),cues=14,width=1080,height=1920,rate=24,master_size=p.stat().st_size)
(R/'logs'/'forcesFilm_QA.json').write_text(json.dumps(q,indent=2),'utf8');print(q)