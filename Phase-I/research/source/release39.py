"""Copy portable scientific inputs and proofs. No binaries, private paths or network requests."""
from pathlib import Path
import shutil,hashlib,re,sys,json
BASE=Path(__file__).resolve().parents[1]
D=BASE/'data';P=BASE.parent/'publication'
tests=['check_forces','check_interference','check_angles','check_sector','check_twist','check_drives','check_location','check_windows','check_transfer45','check_cross','check_pair47','check_traction','scan43','proof23','proof25','proof26','proof30','certmap23','enclose23']
def build(preview=False):
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    cop={}
    def cp(src,dest):
        if not dest.exists()or sha(src)!=sha(dest):shutil.copyfile(src,dest)
        assert sha(src)==sha(dest)
        cop[dest.relative_to(P).as_posix()]=dest.stat().st_size
    protocols=BASE/'protocols';ledger=protocols/'ledger.txt'
    lines=ledger.read_text('utf-8-sig').strip().splitlines();checked=set()
    for line in lines:
        k,f=line.split()[-2:]
        assert sha(protocols/f)==k,(f,k,sha(protocols/f))
        checked.add(f)
    assert checked=={p.name for p in protocols.glob('*.md')},checked
    for f in protocols.iterdir():
        if f.is_file():cp(f,P/'protocols'/f.name)
    for f in tests:
        a=BASE/'source'/(f+'.py');cp(a,P/'source'/a.name)
    for f in D.iterdir():
        if not f.is_file()or not f.name[:2].isdigit():continue
        if f.suffix not in ('.gz','.json','.csv'):continue
        if f.name.startswith(('22_try','22_pilot','42_full')):continue
        if f.name.startswith('28_')and 'peaks.csv' in f.name:continue
        if f.name.startswith('29_')and 'peaks.csv'in f.name and '_d_main_' not in f.name:continue
        if f.name.startswith('26_')and 'peaks.csv'in f.name and '_fine_' not in f.name:continue
        if f.name.startswith('40_')and preview:continue
        cp(f,P/'data'/f.name)
    for n in [24,25,27,31,33]+([]if preview else [40,46,47,48]):
        for name in ('runs.csv','settings.csv','inertia.csv','inputs.csv','lock.json','summary.json'):
            source=D/('live'+str(n))/name
            f=str(n)+'_'+('motion_'if name=='summary.json'else '')+name
            assert not (D/f).exists(),f
            cp(source,P/'data'/f)
    if not preview:
        for required in ['33_runs.csv','39_cases.csv','40_cases.csv','42_summary.csv','43_unprompted.csv','43_box.csv.gz','47_choice.csv','48_traction.csv','48_runs.csv']:
            assert 'data/'+required in cop
    print('Transferred',len(cop),sum(cop.values()),'bytes. Local plan hashes',len(lines))
    (BASE/'logs'/'transfer.json').write_text(json.dumps(cop,indent=2)+'\n','utf8')
if __name__=='__main__':build('--preview'in sys.argv)
