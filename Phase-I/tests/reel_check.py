"""Independent decode pass on the public MP4. Verify recorded camera times, cuts, audio lags and caption coverage."""
from pathlib import Path
import sys,subprocess,os,re,itertools
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
from scipy.io import wavfile
from scipy import signal
film=ROOT/'publication/media/APEX.mp4'
meta=readj(LOG/'reel_score.json')
starts=meta['cuts'];N=1248;FPS=24
def ff(args):return subprocess.run(['ffmpeg','-hide_banner','-xerror','-threads','4','-filter_threads','2','-i',str(film)]+args,capture_output=True,check=True)
v,a=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(film)]))['streams']
assert (int(v['width']),int(v['height']),v['pix_fmt'],v['r_frame_rate'],a['codec_name'])==(1920,1080,'yuv420p','24/1','aac')
assert v['codec_name']=='h264'and float(v['duration'])==float(a['duration'])==52. and int(v['nb_frames'])==N
source=Path(os.environ['APEX_MODEL'])/'Plate12/source'
camera=readj(source/'cameras.json')
for name,expected in zip(('dawn','walk','detail','hinge','free','return'),(120,168,144,144,144,120)):
    rows=camera[name];assert len(rows)==expected
    t=[q['t']for q in rows];assert max(abs(np.diff(np.diff(t))))<1.e-8
    assert all(r['frame']==j for j,r in enumerate(rows))
    assert max(abs(np.diff([q['x']for q in rows])))<.20
assert [q['t']for q in camera['hinge']]==[q['t']for q in camera['free']]
assert abs(camera['free'][-1]['t']-1.5851)<1.e-6
vox=np.frombuffer(ff(['-map','0:v:0','-vf','scale=192:108,format=gray','-f','rawvideo','pipe:1']).stdout,'u1').reshape(-1,108,192)
level=vox.mean((1,2));diff=np.abs(np.diff(vox.astype('f4'),axis=0)).mean((1,2))
edits=[int(z)+1 for z in sorted(np.argsort(-diff)[:7])]
expected=[j*24 for j in starts[1:-1]]
assert len(vox)==N and level.min()>5 and level.max()<250,(len(vox),level.min(),level.max())
assert edits==expected,(edits,expected)
# Only physical playback intervals are required to be in continuous motion. The final hold is intentional.
motion={}
for k in [0,1,2,6,7]:
    start=starts[k]*24;stop=starts[k+1]*24-(48 if k==6 else 0)
    block=diff[start:stop-1]
    assert np.median(block)>.14 and block.min()>.01,(k,block.min(),block.mean())
    motion[str(k)]=dict(min=float(block.min()),median=float(np.median(block)),max=float(block.max()))
pcm=np.frombuffer(ff(['-map','0:a:0','-ac','2','-ar','48000','-f','f32le','pipe:1']).stdout,'<f4').reshape(-1,2)
wav=pcm.mean(axis=1);lags=[]
track=Path(os.environ['APEX_WORK'])/'motion/track.wav'
if track.is_file():
    assert sha(track)==meta['sha']
    sr,orig=wavfile.read(track);assert sr==48000
    y=orig.mean(axis=1)/32768.
    for e in meta['accents']:
        n=round(e['start']*sr);lo=n-2500;hi=n+5600
        x=y[lo:hi];w=wav[lo-2048:hi+2048]
        k=int(signal.correlate(w,x,mode='valid',method='fft').argmax())
        corr=float(x@w[k:k+len(x)]/np.linalg.norm(x)/np.linalg.norm(w[k:k+len(x)]))
        assert abs(k-2048)<240 and corr>.9,(e,corr,k)
        lags.append(dict(frame=round(e['start']*24),delta_samples=k-2048,corr=corr))
assert np.isfinite(wav).all()and abs(pcm).max()<.98 and np.linalg.norm(wav)>1.
probe=ff(['-vn','-af','loudnorm=I=-16:TP=-2:LRA=11:print_format=json','-f','null','-']).stderr.decode('utf8','replace')
norm=json.loads(re.search(r'\{[^{}]+\}',probe).group())
assert -18.<float(norm['input_i'])<-14. and float(norm['input_tp'])<-.6
caps={}
for lang in ('en','zh'):
    text=(film.parent/f'APEX.{lang}.vtt').read_text('utf8')
    cues=[(float(u),float(w))for u,w in re.findall(r'00:00:([\d.]+) --> 00:00:([\d.]+)',text)]
    assert len(cues)==14 and cues[0][0]==0 and cues[-1][1]==52 and all(k[1]==c[0]for k,c in zip(cues,cues[1:]))
    caps[lang]=len(cues)
info=dict(sha=sha(film),bytes=film.stat().st_size,frames=len(vox),fps=24,width=1920,height=1080,seconds=52,codec=v['codec_name'],audio=a['codec_name'],
    cuts=edits,plate_frames=sum(len(w)for w in camera.values()),motion=motion,caption_cues=caps,accents=lags,LUFS=norm['input_i'],dBTP=norm['input_tp'],LRA=norm['input_lra'])
print(info);writej(LOG/'reel_QA.json',info)
