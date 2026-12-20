"""Build deterministic, self-contained ZIPs for sharing the browser lab and editing the 3D scene.
Source archives and model deliverables live together. No executable from a paper is distributed.
"""
from io_apex import *
import shutil,zipfile,sys,io,os,platform,re
from collections import OrderedDict
from hashlib import sha256
from time import perf_counter
from tempfile import mkdtemp
LIB=Path(os.environ['APEX_LIB']).resolve()
SHARE=LIB/'outputs'
PORT=ROOT/'results/reader'
WORK=Path(os.environ['APEX_WORK']).resolve()/'tmp'
FIXTIME=(2026,12,19,0,0,0)
def serial(s):return s.encode('utf-8')
def project(path,patterns):
    for pattern in patterns:
        for f in sorted(path.glob(pattern)):
            assert f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(path.resolve()),f
            yield f
SOURCE_NAMES=['gallery*.py','gallery*.cu','gallery*.h','lab_*.cjs','lab_*.py','package_lab.py','model_kit.py']
def gather_scene():
    files=OrderedDict()
    for p in project(LIB,['*.blend','*.glb','Plates/*.png','Source/*.py','Source/*.npz','Source/*.json',
                          'Validation/*.json','Validation/*.csv','Web/*.js','README.md','LICENSE.md']):
        files[p.relative_to(LIB).as_posix()]=p
    for p in project(ROOT/'src',SOURCE_NAMES):
        f=LIB/'Source'/'Research'/p.name
        f.parent.mkdir(exist_ok=True)
        if not f.exists() or sha(f)!=sha(p):shutil.copyfile(p,f)
        files[f.relative_to(LIB).as_posix()]=f
    assert sum(k.startswith('Plates/') for k in files)>=13
    for label in ['scene','glb','two_scene','two_gltf','reading_scene','reading_gltf']:
        item=get(LIB/'Validation'/(label+'.json'))
        assert item['sha256']==sha(files[item['file']])
    return files
LAB_README="""PROJECT APEX    ·    Offline laboratory    ·    Research edition
=================================================================

Extract the entire archive first. Open index.html in a recent desktop browser.
For Chinese, use the language switch at the top or open Chinese.html.
If the 3D device cannot start, open Software.html for interactive diagrams.
No account, network, plug-in or Python environment is needed. Keep all folders in place.
The only external links are voluntary visits to source works on the credits page.

A short route
1. Forelimbs. Open One reading to compare the 68 and 80 kg loads at a 74 kg reading.
   Move the required shoulder gap from 9 to 10.1 mm and see why the choice changes.
   In Light touch select 71.5 kg and change the reading error from −0.25 to +0.25°.
   Compare two ways to hold 70 kg under Two axes. Try the 1° release on a
   preset reconstruction or choose another geometry. Open the contact grid,
   select a verified grip and send it to the stage. Measurements refer to a reconstructed model.
2. Earth. Select a region, change the population or follow route transfers. In the Arctic
   test compare land above zero with land at or above zero at 5 Ma.
3. Ancestry. Choose a trait and follow a single individual back to its founder.
4. Learning. On the first reference history, compare the first, middle and last hunters.
   Make a manual decision, inspect the memory changes, then clear your choices.
5. Findings. Select an estimate. Explore settings with opposite effects or download the CSV.
   Signs always use the first condition minus the second, in the measure on the screen.

Mouse or touch rotates a 3D view. Focus a timeline and use arrow keys to move one step.
The WebGL and software displays both read the local numerical tables. This viewer reads
selected runs. The full study contains the simulation sources, all keys and raw results.
See about.html for sources, licence details and changes. Keep this notice and all credits.
Re-use questions about the study itself belong to its author.

请先完整解压，再用浏览器打开 Chinese.html。保留所有子文件夹。三维加速不可用时，
可打开 Software.html 并点右上角切换中文。无需安装程序，也无需联网。

建议按前肢、地球、谱系、学习、结论的次序体验。打开“读数误差”，对比同一读数下的 68 和 80 千克姿势。
在“轻触试探”中选 71.5 千克，把读数误差从 −0.25° 改到 +0.25° 比较两种策略。
前肢页可在“两种转轴”中比较 70 千克的两种姿势，也能调整载荷、形状、活动幅度与方向，
再将通过条件的构型放回骨架。地球页能测试海拔零米是否应算陆地。谱系页改变追查性状就可能
找到不同的祖先。学习页允许改选路线或放弃，改动不影响原始记录。结论页可查看不同环境下的
平均差异和区间。所有表格均可离线查看。界面只能回放选定历史，完整演算另见研究档案。
研究使用条件模型，不能借此断言恐龙在真实历史中一定怎样演化。来源和许可见 about.html。
"""
def launch(query,name):
    return serial('<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="0;URL=index.html?'+query+'"><title>APEX</title></head><body><a href="index.html?'+query+'">'+name+'</a></body></html>\n')
def gather_lab():
    lab=ROOT/'lab'
    files=OrderedDict()
    for f in project(lab,['index.html','about.html','theme.css','app/*.js','vendor/*','data/*.js','data/*/*.js']):
        files[f.relative_to(lab).as_posix()]=f
    files['paths.js']=serial("window.APEX_MODELS='models/';\nwindow.APEX_FILES='files/';\n")
    files['outputs/APEX Referee.zip']=SHARE/'APEX Referee.zip'
    files['One reading.html']=launch('cue=74&amp;room=10','One reading, two loads')
    files['读数误差.html']=launch('lang=zh&amp;cue=74&amp;room=10','同一个读数，两种可能的重量')
    files['Light touch.html']=launch('sense=71.5','A supported probe')
    files['轻触试探.html']=launch('lang=zh&amp;sense=71.5','接触角试验')
    files['Chinese.html']=launch('lang=zh','打开中文实验台')
    files['Software.html']=launch('software','Interactive diagrams')
    files['Two axes.html']=launch('pair=70&amp;axis=6','Two axes at 70 kg')
    files['两种转轴.html']=launch('lang=zh&amp;pair=70&amp;axis=20','两种转轴试验')
    files['README.txt']=serial(LAB_README)
    for f in project(LIB/'Web',['*.js']):files['models/'+f.name]=f
    methods=sorted({y for f in project(lab/'app',['*.js']) for y in re.findall('(?:[0-9]+[a-z]?_[A-Za-z0-9_]+)',f.read_text(encoding='utf8')) if (ROOT/'protocol'/(y+'.md')).exists()})
    for y in methods:files['files/protocol/'+y+'.md']=ROOT/'protocol'/(y+'.md')
    sources=json.loads((lab/'data/proof.js').read_text(encoding='utf8').split('=',1)[1].strip()[:-1])['sources']
    for loc in sources.values():
        path=ROOT/loc['path'];assert sha(path)==loc['sha']
        files['files/'+loc['path']]=path
    for f in ['descent/decisions/cases.csv']:
        table='results/ecosystem/worlds/'+f
        files['files/'+table]=ROOT/table
    assert sum(k.startswith('data/lives/') for k in files)==80
    assert len(methods)>=15,methods
    cfg=get(lab/'vendor/manifest.json')
    assert sha(lab/'vendor/three-r182.js')==cfg['deployed_sha256']
    return files
def bundle(name,entries):
    if name=='APEX Laboratory':
        for k,v in entries.items():
            s=v.read_bytes() if isinstance(v,Path) else v
            assert not re.search(rb'file://(?:[/\\]|[a-zA-Z]|%[0-9A-Fa-f])',s),k
            for token in [b':\\\\Users\\\\',b':\\Users\\',b'APEX-work',b'APEX-20261216',b'GPT\xe7\xbc\x93\xe5\xad\x98']:
                assert token not in s,(k,token)
    t=perf_counter();f=SHARE/(name+'.zip');f.parent.mkdir(exist_ok=True)
    tmp=f.with_suffix('.zip.partial')
    names=sorted(entries);assert len(names)==len(set(k.lower() for k in names))
    hashes=[]
    with zipfile.ZipFile(tmp,'w') as z:
        def write(k,payload):
            item=zipfile.ZipInfo(name+'/'+k,FIXTIME)
            item.compress_type=zipfile.ZIP_DEFLATED
            item.external_attr=0o100644<<16
            z.writestr(item,payload,compresslevel=6)
        for k in names:
            assert '..' not in k.split('/') and not k.startswith('/') and ':' not in k
            v=entries[k]
            raw=v.read_bytes() if isinstance(v,Path) else v
            hashes.append(sha256(raw).hexdigest()+'  '+k)
            write(k,raw)
        write('SHA256SUMS.txt',serial('\n'.join(hashes)+'\n'))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(f)
    d=dict(filename=f.name,sha256=sha(f),bytes=f.stat().st_size,files=len(hashes)+1,seconds=perf_counter()-t,
           python=platform.python_version())
    put(PORT/(name.replace(' ','_')+'.json'),d)
    print(d,flush=True)
    return f
def verify(file):
    dest=Path(mkdtemp(prefix='验收 移动副本 ',dir=WORK))
    with zipfile.ZipFile(file) as z:
        for info in z.infolist():
            name=Path(info.filename)
            assert name.parts[0]==file.stem and '..' not in name.parts
            assert (dest/name).resolve().is_relative_to(dest)
            z.extract(info,dest)
    target=dest/file.stem
    for line in (target/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        sig,entry=line.split('  ',1);assert sha(target/entry)==sig
    return target
if __name__=='__main__':
    if 'browser' in sys.argv:
        archive=bundle('APEX Laboratory',gather_lab())
        if 'verify' in sys.argv:
            folder=verify(archive)
            print(folder,flush=True)
            os.chdir(folder.parent)
            from lab_audit import run
            from lab_cover_check import verify as verify_cover
            from lab_cue_check import verify as verify_cue
            from lab_touch_check import verify as verify_touch
            verify_touch(folder/'index.html')
            verify_cue(folder/'index.html')
            verify_cover(folder/'index.html')
            run(folder/'index.html','entry','portable')
            run(folder/'index.html','software','portable_fallback')
            run(folder/'index.html','viewport','portable_layout')
    if 'edit' in sys.argv:
        archive=bundle('APEX Mechanism',gather_scene())
        if 'verify' in sys.argv:print(verify(archive),flush=True)
