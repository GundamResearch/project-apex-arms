"""Verify numerical integrity of the projected count bars after H.264 compression."""
from pathlib import Path
import sys,subprocess,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
from scipy import signal
from scipy.io import wavfile
film=ROOT/'publication/media/APEX-vertical.mp4';fps=24;duration=32
def run(args):return subprocess.run(['ffmpeg','-hide_banner','-xerror','-threads','4','-filter_threads','3','-i',str(film)]+args,check=True,capture_output=True)
meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(film)]))
v,a=meta['streams']
assert v['codec_name']=='h264' and v['pix_fmt']=='yuv420p' and a['codec_name']=='aac'
assert float(v['duration'])==float(a['duration'])==duration and int(v['nb_frames'])==768 and v['width']==1080 and v['height']==1920
ref={int(r['ceiling']):r for r in readtab(ROOT/'publication/data/Rules_grid.csv')}
# Decode exactly 384 frames covering the count panels. Read RGB directly from raw frames.
buf=run(['-ss','11','-t','16','-map','0:v:0','-vf','crop=960:672:56:858,format=rgb24','-f','rawvideo','pipe:1']).stdout
px=np.frombuffer(buf,'u1').reshape(-1,672,960,3);assert len(px)==384
ids=np.rint(76+7.22*np.arange(128)+2.3-56).astype(int)
def recorded(frame,offset):
    sample=frame[offset+90-858,ids].astype(float)
    margin=sample.max(1)-sample.min(1)
    return int((margin>36.).sum())
seen=set();n=0;rows=[]
for j,frame in enumerate(px):
    t=j/24+11
    lim=100 if t<16 else 100+int(np.floor(.5+60*min(1.,max(0.,(t-16-.32)/3.18))))
    positions={'S':1123,'R':1400}if t<22 else {'S':817,'R':1115,'G':1415}
    for k,y in positions.items():
        val=recorded(frame,y);expect=int(ref[lim][k]);seen.add(lim)
        assert val==expect,(j,t,k,lim,expect,val)
        rows.append(dict(frame=264+j,second=t,body=k,MPa=lim,decode=val,raw=expect))
        n+=1
assert seen==set(range(100,161))
tags=readj(LOG/'portrait_score.json')
a0=Path(os.environ['APEX_WORK'])/'motion/portrait.wav';lags=[]
audio=np.frombuffer(run(['-map','0:a:0','-ac','2','-ar','48000','-f','f32le','pipe:1']).stdout,'<f4').reshape(-1,2)
assert abs(audio).max()<.995
if a0.is_file():
    sr,x=wavfile.read(a0);assert sha(a0)==tags['sha256']
    for a in tags['events']:
        i=round(sr*a['start']);y=x[i-2400:i+6400].mean(axis=1)/32768.;z=audio[i-2400-2050:i+6400+2050].mean(axis=1)
        j=signal.correlate(z,y,mode='valid',method='fft').argmax()
        f=float(y@z[j:j+len(y)]/np.linalg.norm(y)/np.linalg.norm(z[j:j+len(y)]))
        lags.append(dict(delay=int(j)-2050,corr=f))
        assert abs(j-2050)<240 and f>.9
# Check actual movement in the original motion plates, including both ends.
frames=np.frombuffer(run(['-map','0:v:0','-vf','scale=108:192,format=gray','-f','rawvideo','pipe:1']).stdout,'u1').reshape(-1,192,108)
assert len(frames)==768 and frames.mean((1,2)).min()>3
diff=abs(np.diff(frames.astype('f4'),axis=0)).mean((1,2))
for i,j in [(0,120),(120,264),(648,768)]:assert min(diff[i:j-1])>.02
loud=run(['-vn','-af','loudnorm=I=-16:TP=-2:LRA=11:print_format=json','-f','null','-']).stderr.decode('utf8','replace')
level=json.loads(re.search(r'\{[^{}]+\}',loud).group())
assert -18.<float(level['input_i'])<-14. and float(level['input_tp'])<-.5
rec=dict(sha=sha(film),bytes=film.stat().st_size,frames=768,seconds=32,fps=24,bars=n,bar_frames=len(px),thresholds=len(seen),audio=lags,
        LUFS=level['input_i'],dBTP=level['input_tp'],LRA=level['input_lra'],cuts=tags['cuts'])
writej(LOG/'portrait_QA.json',rec);table(LOG/'portrait_bars.csv',rows);print(rec)
