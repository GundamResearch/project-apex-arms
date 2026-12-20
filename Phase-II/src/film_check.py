"""Final stream, timing, decode, cut and geometry checks. Writes two optional subtitle scripts."""
from render_story import *
import re,json
SK=Path(os.getenv('APEX_VIDEO_PROBE',ROOT.parents[1]/'CodexData/skills/video-delivery-check/scripts/probe_delivery.py'))
EXE=FF.with_name('ffprobe.exe')
CUES=[
 (0,5,'If the lineage of T. rex survived,\nwould its arms grow longer?','如果霸王龙谱系跨过白垩纪末，\n它的前肢会变长吗？'),
 (5,10,'We tested a reconstructed pair of arms\nagainst a supported 60 kg load.','先用重建前肢接近一个有支撑的\n60 千克理想载荷。'),
 (10,15.5,'As the support is removed, each hand takes\n294 N vertically in this static model.','在这个静力模型里，支撑逐步撤去，\n每侧最终承担约 294 牛的竖直力。'),
 (15.5,19,'Mean arm length increased\nin 36 of 72 simulated settings.','72 组条件中，36 组的\n平均绝对臂长增加。'),
 (19,22.5,'After adjusting for body size,\nall 72 means fell.','校正体型之后，\n72 组的平均相对臂长都下降。'),
 (22.5,26,'In 12 coevolving settings, enabling contact\nwent with relatively shorter arms.','在 12 组共同演化对照中，\n打开前肢接触时，手臂反而相对更短。'),
 (26,29.5,'Contact adds force, work and injury risk.\nThe two treatments had equal persistence.','接触同时带来附加力、做功与受伤风险。\n两组延续的总数一样。'),
 (29.5,33.5,'These solids show three simulated adults.\nOrange marks their forelimbs.','三个模拟成体的节段质量与惯量用椭球表示。\n橙色是前肢。'),
 (33.5,37.5,'A long-armed individual can belong\nto a setting with a short-armed mean.','即使相对臂长均值下降，\n个别成体仍能长出很长的手臂。'),
 (37.5,41.5,'In a different food contest, a costly learning rule\nraised persistence by 6.26 percentage points.','另一组护食试验中，有成本的学习规则\n让延续率提高 6.26 个百分点。'),
 (41.5,45.5,'With random routes in one stress test,\nthe net effect turned negative.','在优势路线随机的压力测试中，\n学习的净效应转为负值。'),
 (45.5,49,'A simulation can test a mechanism.\nIt cannot predict a missing history.','模拟能检验机制，\n无法预言一段没有发生的历史。'),
 (49,52,'PROJECT APEX II\nAI-assisted research draft, awaiting review.','PROJECT APEX 第二阶段\n人工智能参与研究，尚未经同行评审。')]
def stamp(t):return '00:00:%02d,%03d'%(int(t),round((t%1)*1000))
def check():
    film=MEDIA/'After_the_boundary.mp4'
    info=get(R/'film/frames.json')
    assert sha(film)==info['sha256'] and not info['overflow'] and info['maxerr']<1.e-5
    assert len(CUES)==13 and all(hi==CUES[i+1][0] for i,(_,hi,*_) in enumerate(CUES[:-1]))
    stats={}
    for k,code in enumerate(['en','zh-Hans']):
        text='\n\n'.join(f'{i+1}\n{stamp(t)} --> {stamp(u)}\n{q[k]}' for i,(t,u,*q) in enumerate(CUES))
        target=film.with_suffix('.'+code+'.srt')
        target.write_text(text+'\n',encoding='utf-8')
        if SK.exists():
            raw=subprocess.check_output([sys.executable,str(SK),str(film.relative_to(ROOT)),'--srt',str(target.relative_to(ROOT)),'--ffprobe',str(EXE)],cwd=ROOT)
            probe=json.loads(raw)
            assert len(probe['streams'])==1 and float(probe['duration_s'])==52
            assert probe['subtitles']['last_end_ms']==52000 and not probe['subtitles']['overlapping_cues']
            stats[code]=probe
    p=subprocess.check_output([str(EXE),'-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,nb_frames,color_range,color_space,color_transfer,color_primaries:frame=best_effort_timestamp_time','-of','json',str(film)])
    probe=json.loads(p);times=[float(x['best_effort_timestamp_time']) for x in probe['frames']];stream=probe['streams'][0]
    assert len(times)==1248 and abs(max(abs(t-i/24) for i,t in enumerate(times)))<1e-6
    assert stream['width']==1920 and stream['height']==1080 and stream['r_frame_rate']==stream['avg_frame_rate']=='24/1' and stream['pix_fmt']=='yuv420p'
    assert all(stream[x]=='bt709' for x in ('color_space','color_transfer','color_primaries'))
    subprocess.run([str(FF),'-hide_banner','-v','error','-xerror','-i',str(film),'-map','0:v:0','-map','0:a?','-f','null','-'],check=True)
    cuts=[0,119,120,180,239,240,241,311,360,371,372,500,539,540,660,707,708,810,899,900,998,1091,1092,1200,1247]
    (ART/'decoded').mkdir(exist_ok=True)
    test='select='+('+'.join('eq(n\\,%d)'%i for i in cuts))
    subprocess.run([str(FF),'-hide_banner','-v','error','-y','-xerror','-i',str(film),'-vf',test,'-fps_mode','vfr','-start_number','0',str(ART/'decoded/f%02d.png')],check=True)
    for i,t in enumerate(cuts):assert (ART/f'decoded/f{i:02d}.png').stat().st_size>12000
    meta=dict(sha256=info['sha256'],stream=stream,timestamps=len(times),cuts=cuts,full_decode=True,probes=stats)
    put(R/'film/decode.json',meta)
    print(stream,'full decode and timestamps verified',list(stats))
if __name__=='__main__':check()