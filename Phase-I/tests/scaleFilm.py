"""Verify numerical integrity of the projected count bars after H.264 compression."""
from pathlib import Path
import sys,subprocess,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
from scipy import signal
from scipy.io import wavfile
film=ROOT/'publication/media/APEX-scale.mp4';fps=24;duration=36
def run(args):return subprocess.run(['ffmpeg','-hide_banner','-xerror','-threads','4','-filter_threads','3','-i',str(film)]+args,check=True,capture_output=True)
meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(film)]))
v,a=meta['streams']
assert v['codec_name']=='h264' and v['pix_fmt']=='yuv420p' and a['codec_name']=='aac'
assert float(v['duration'])==float(a['duration'])==duration and int(v['nb_frames'])==864 and v['width']==1080 and v['height']==1920
# Read the 64 encoded dots at every frame and compare with the CSV in case order.
ref=readtab(ROOT/'publication/data/Span20_pairs.csv')
buf=run(['-ss','11','-t','15','-map','0:v:0','-vf','crop=950:200:64:1500,format=rgb24','-f','rawvideo','pipe:1']).stdout
px=np.frombuffer(buf,'u1').reshape(-1,200,950,3)
assert len(px)==360
hits=[]
xs=np.rint(103+(np.arange(64)%16)*58.2-64).astype(int)
ys=1522+np.arange(64)//16*54-1500
for i,w in enumerate([0.,.625,1.25]):
    z=sorted([r for r in ref if r['body']=='B' and float(r['pitch_mm'])==.625 and float(r['width_mm'])==w],key=lambda r:r['case'])
    expected=np.array([int(r['both'])for r in z])
    assert len(z)==64
    for frame in px[i*120:(i+1)*120]:
        observed=frame[ys,xs,0]<100
        assert np.array_equal(expected,observed)
    hits.append(int(expected.sum()))
assert hits==[0,24,64]
# The final panel compares both bodies at each square width in the claimed range.
last=run(['-ss','26','-t','5','-map','0:v:0','-vf','crop=960:640:60:866,format=rgb24','-f','rawvideo','pipe:1']).stdout
bars=np.frombuffer(last,'u1').reshape(-1,640,960,3);assert len(bars)==120
for b,y in [('B',96),('L',533)]:
    for i,w in enumerate(np.arange(1.25,5.1,.625)):
        n=sum(int(r['both'])for r in ref if r['body']==b and float(r['pitch_mm'])==.625 and float(r['width_mm'])==w)
        assert n==(64 if b=='B'else 0)
        assert np.all((bars[:,y,78+136*i,0]<110)==(n==64))
tags=readj(LOG/'scaleFilm_score.json')
a0=Path(os.environ['APEX_WORK'])/'motion/width.wav';lags=[]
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
assert len(frames)==864 and frames.mean((1,2)).min()>3
diff=abs(np.diff(frames.astype('f4'),axis=0)).mean((1,2))
for i,j in [(0,120),(120,264),(744,864)]:assert min(diff[i:j-1])>.02
loud=run(['-vn','-af','loudnorm=I=-16:TP=-2:LRA=11:print_format=json','-f','null','-']).stderr.decode('utf8','replace')
level=json.loads(re.search(r'\{[^{}]+\}',loud).group())
assert -18.<float(level['input_i'])<-14. and float(level['input_tp'])<-.5
cues=(film.parent/'APEX-scale.en.vtt').read_text('utf8')
pairs=re.findall(r'00:00:([0-9.]+) --> 00:00:([0-9.]+)',cues)
assert len(pairs)==14 and float(pairs[0][0])==0 and float(pairs[-1][1])==36 and all(a[1]==b[0]for a,b in zip(pairs,pairs[1:]))
rec=dict(sha=sha(film),bytes=film.stat().st_size,frames=864,seconds=36,fps=24,counts=hits,
        decoded_cells=360*64,decoded_bars=120*14,audio=lags,
        LUFS=level['input_i'],dBTP=level['input_tp'],LRA=level['input_lra'],cuts=tags['cuts'])
writej(LOG/'scaleFilm_QA.json',rec);print(rec)
