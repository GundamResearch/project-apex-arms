"""Extract CM4 independently from stored counts and guild summaries. Preserve all contact branches."""
from io_apex import *
import gzip,io,sys,numpy as np
D=OUT/'ecosystem/worlds/tracking'
R=D/'recurrence'
A=OUT/'release/pursuit'
def emit(f,x):
    (A/f).write_bytes(gzip.compress(x,compresslevel=5,mtime=0))
def extract():
    A.mkdir(exist_ok=True,parents=True)
    trace=[];v=io.StringIO();c=csv.writer(v,lineterminator='\n')
    fields=['cell','key','focal']+[p+str(g)+'_'+s for p in ('early','late') for g in (0,1) for s in ('X','W','V','alive')]
    c.writerow(fields)
    def row(j,k,t,v):
        assert np.asarray(t).shape==(8,4) and np.asarray(v).shape==(4,2,13)
        return [int(j),int(k),sum(int(r[0]) for r in t),*np.asarray(v)[1:3,:,[0,1,2,8]].ravel().tolist()]
    dirs={};plan=sha(R/'design.json')
    for j in range(36):
        for k in range(0,2048,16):
            f=R/f'c{j:03d}_{k:04d}.npz';a=get(f.with_suffix('.json'))
            assert sha(f)==a['sha'] and (a['cell'],a['key'],a['design'],a['seed'])==(j,k,plan,1728307027+k)
            assert a['policy_ch']==('active','paid_B','silent_F')[j%6//2] and a['link']==('attached','borrowed')[j%2]
            trace.append(dict(path=f.relative_to(ROOT).as_posix(),sha256=a['sha']))
            with np.load(f) as z:
                t,y,p=z['terminal'],z['evo'],z['out_persistence']
                assert np.array_equal(t[:,:,0].sum(1)>0,p)
                for h in range(16):
                    x=row(j,k+h,t[h],y[h]);c.writerow(x);dirs[j,k+h]=x,a['sha']
        print(j,len(dirs),flush=True)
    emit('cohorts.csv.gz',v.getvalue().encode())
    forks=[];controls=[]
    audit={(r['world'],r['node']):r for r in readcsv(D/'arcs/audit.csv') if r['group']=='recurrence'}
    from arcs_panel import pursuit,compiled
    compiled(False,False)
    for f in sorted((R/'forks').glob('c*.json')):
        a=get(f);j,k=a['cell'],a['key'];x,sig=dirs[j,k];assert a['primary']==sig
        trace.append(dict(path=f.relative_to(ROOT).as_posix(),sha256=sha(f)))
        leaf={w['sequence']:row(j,k,w['terminal'],w['phases']) for w in a['leaves']}
        assert np.allclose(x,leaf[a['leaves'][0]['sequence']],rtol=0,atol=1e-13)
        for t in a['tree']:
            rec=audit[f.stem,t['prefix']];q=np.asarray(t['arc'])
            _,data=pursuit(q[:32],q[32:],device=False,trace=True,simd=False)
            z=dict(initial=[float(value).hex() for value in [q[22],q[14],q[15],q[16],q[17],q[30],q[18],q[19],4.]],
                   steps=[[float(value).hex() for value in arr] for arr in data[0,0,:-1,11:15]])
            assert len(z['steps'])==32 and rec['inputs_sha']==hashlib.sha256(json.dumps(z,sort_keys=True).encode()).hexdigest()
            controls.append(dict(world=f.stem,node=t['prefix'],verdict=t['answer'],hit=int(rec['hit']),control=z))
        forks.append(dict(world=f.stem,cell=j,key=k,leaves=leaf))
    assert len(controls)==len(audit)==1940 and len(forks)==1808
    for name,q in [('controls',controls),('choices',forks)]:emit(name+'.json.gz',json.dumps(q,separators=(',',':')).encode())
    dump(A/'parents.csv',trace)
    for f,u in [(R/'primary.csv','primary.csv'),(R/'forks/results.csv','refined.csv')]:
        (A/u).write_bytes(f.read_bytes())
    print(len(trace),len(dirs),len(controls))
if __name__=='__main__':extract()
