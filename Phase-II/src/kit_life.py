"""Build a deterministic stand-alone archive from the verified papers and records."""
from io_apex import *
import zipfile,sys
from pathlib import PurePosixPath
from hashlib import sha256
W=Path(os.getenv('APEX_WORK',ROOT))
K=ROOT/'reproduction'
NAME='01_Replacement'
def pack():
    names={}
    def take(path,asname=None):
        source=ROOT/path
        assert source.is_file() and not source.is_symlink(),path
        label=asname or source.relative_to(ROOT).as_posix()
        assert label not in names,label
        names[label]=source
    def find(folder,pat):
        for q in sorted((ROOT/folder).glob(pat)):
            if q.is_file():take(q)
    for mod in ('feasibility io_apex review_life check_stationary check_floor capped cap_check near_limit life_bounds life_precise life_cpu life_sim device_log offsets conditional_bounds mixture_tail mixture_transport mixture_median forced_age exact_transport life_figures press lab_preview paper_demography').split():
        take('src/'+mod+'.py')
    for script in ('sad_replay.cjs','sad_replay.R','life_kernel.cu'):take('src/'+script)
    for path in ['data/life','media/figures/'+NAME,'results/life']:find(path,'**/*')
    for pat in ('72*.md','lock_BL*.json','lock_BL*.zip'):find('protocol',pat)
    for rel in ['data/literature/references.json','paper/typeset.css',f'paper/print/{NAME}.html',f'paper/qa/{NAME}.json']:
        take(rel)
    take(f'output/pdf/{NAME}.pdf',NAME+'.pdf')
    take('paper/kit/01_README.md','README.md')
    for short in ['requirements-cpu.txt','requirements-cuda.txt']:take('paper/kit/'+short,short)
    K.mkdir(exist_ok=True)
    archive=K/(NAME+'.zip')
    temp=W/'tmp'/(NAME+'_working.zip')
    with zipfile.ZipFile(temp,'w') as z:
        def save(q,b):
            assert '\\' not in q and '..' not in PurePosixPath(q).parts and ':' not in q,q
            inf=zipfile.ZipInfo(NAME+'/'+q,date_time=(2026,12,20,0,0,0))
            inf.compress_type=zipfile.ZIP_DEFLATED;inf.external_attr=0o100644<<16
            z.writestr(inf,b)
        hashes=[]
        for k,p in sorted(names.items()):
            raw=p.read_bytes()
            save(k,raw)
            hashes.append(sha256(raw).hexdigest()+'\t'+k+'\n')
        save('CHECKSUMS.tsv',''.join(hashes).encode('utf-8'))
    with zipfile.ZipFile(temp) as z:assert not z.testzip()
    temp.replace(archive)
    print(len(names),archive.stat().st_size,sha(archive))
    if '--test' in sys.argv:
        t=W/'tmp'/'人口学 复核'/sha(archive)[:10]
        t.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive) as z:z.extractall(t)
        print(t/NAME)
if __name__=='__main__':pack()
