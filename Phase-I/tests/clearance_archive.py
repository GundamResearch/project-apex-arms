"""Reopen genomes, verify ancestry, exact equality, and independent final stress / clearance."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from clearance import *
def run():
    t=time.perf_counter()
    sorted_by_arm={};N=16384
    for key in ['R1','E1','R2','E2']:
        genes=[];n_changed=0
        for g in range(32):
            z=np.load(OUT/'samples'/f'{key}_{g:02d}.npz')
            val=z['genes']
            assert val.dtype==np.uint16 and val.shape==(N,DIMS)
            par=z['parents']
            assert par.min()>=-1 and par.max()<N*g and par.shape==(N,3)
            assert np.all((par<0).sum(1)%3==0)
            n_changed+=np.sum(par[:,0]>=0)
            genes.append(val)
        x=np.vstack(genes)
        assert abs(n_changed/(31*N)-(.96 if key[0]=='E' else 0))<.01
        sorted_by_arm[key]=x
        f=np.load(OUT/f'{key}_front.npz')
        assert np.array_equal(f['genes'],x[f['row']])
    d=training();err=[]
    for name,v in readj(OUT/'plans.json').items():
        p=v['source'];x=sorted_by_arm[p['tag']][p['id']]/65535.
        assert (x==v['genes']).all()
        stat=Scorer(d).score(x[None,:])[0]
        q,ref,dt,data,e=verify(d,x,stat,True)
        actual,ds=rb.decode(readj(rb.PAT/(name+'.json'))['patterns']['Thigh'])
        assert np.array_equal(q,actual) and abs(dt-ds*np.sqrt(v['budget'][0]))<1.e-12
        dist=abs(data[11]-v['femur_MPa'])
        assert dist<1.e-9 and sha(rb.PAT/(name+'.json'))==v['sha']
        err.append(dist)
    X=np.vstack(list(sorted_by_arm.values()))
    count=len(np.unique(X.view('V30')))
    for i in ('1','2'):assert np.array_equal(sorted_by_arm['R'+i][:N],sorted_by_arm['E'+i][:N])
    v=dict(entered=len(X),unique_genomes=count,repeated=len(X)-count,n_initial_shared=N*2,other_repeat=len(X)-count-N*2,
           error_MPa=max(err),seconds=time.perf_counter()-t)
    print(v);writej(OUT/'ancestry.json',v)
if __name__=='__main__':run()
