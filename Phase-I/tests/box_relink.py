"""Recompile the exceptional-step object in a separate source location and re-link 8 engines.
A GaitSym object tree from tools/build_hip.py is required (not a compilation from an empty tree).
Compare numeric records, event vectors and full summaries against retained outputs."""
import sys,shutil,os,tempfile,subprocess,gzip
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from box_review import *
import box_binary as test, box_other as extra
from engine_pairs import txt
def main():
    fb.set_reference();results=[]
    jobs=test.selection()
    with tempfile.TemporaryDirectory(prefix='box_link_',dir=W)as tmp:
        q=Path(tmp);(q/'tools').mkdir();(q/'src').mkdir()
        for name in ['tools/build_boxfix.py','src/cone_lcp.h','src/box_retry.h']:
            shutil.copy2(ROOT/name,q/name)
        assert (W/'gaitbuild/hip_balanced.o').is_file()
        subprocess.run([sys.executable,q/'tools/build_boxfix.py'],check=True)
        def case(j):
            v=inputs(j)if j['study']=='joint_check'else extra.prepare(j)
            old=v['exe'];new=q/'build/boxfix'/old.name
            v['exe']=new
            mode='replay'
            ready=OUT/mode/j['origin']
            assert (ready/'meta.json').is_file()
            a=readj(ready/'meta.json')
            j=dict(j);j['idx']=a['idx']
            b=run(j,q/'evaluations',v)
            attrs=['steps','time_s','peak_MPa','mean_mps','travel_m','mechanical_J','metabolic_J','repairs','after','before','freeerr','route_samples']
            for k in attrs:assert a[k]==b[k],(j,k,a[k],b[k])
            logs=[];size=0
            for name in ['events.bin.gz','box.csv','systems.bin.gz','posture.csv','control.csv','trace.npz']:
                u=ready/name;z=q/'evaluations'/j['origin']/name
                if not u.exists():
                    assert not z.exists(),name
                    continue
                if name.endswith('.gz'):x=gzip.decompress(u.read_bytes());y=gzip.decompress(z.read_bytes())
                else:x=u.read_bytes();y=z.read_bytes()
                assert x==y,(j,name)
                logs.append(name);size+=len(x)
            rec=dict(id=j['origin'],engine=old.name,exe_original=sha(old),exe_relinked=sha(new),text_original=txt(old),text_relinked=txt(new),
                 fields=len(attrs),identical_files=len(logs),names=' '.join(logs),bytes=size,steps=int(a['steps']),retries=a['repairs'])
            print(j['origin'],len(logs),a['steps'],flush=True);return rec
        with ThreadPoolExecutor(3)as pool:results=list(pool.map(case,jobs))
    builds={v['engine']:v for v in results}
    assert len(builds)==8
    table(LOG/'box_relinked.csv',results)
    summary=dict(executables=len(builds),sources='recompiled LCP intervention, existing base objects, new link',jobs=len(jobs),
           exe_match=sum(r['exe_original']==r['exe_relinked'] for r in builds.values()),text_match=sum(r['text_original']==r['text_relinked']for r in builds.values()),
           events=sum(r['retries'] for r in results),steps=sum(r['steps']for r in results),files=sum(r['identical_files']for r in results),uncompressed=sum(r['bytes']for r in results))
    writej(LOG/'box_relinked.json',summary);print(summary)
if __name__=='__main__':main()
