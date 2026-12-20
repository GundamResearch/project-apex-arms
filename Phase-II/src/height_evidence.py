"""CN3b. Rerunnable certificate generator, adverse weight and free capture height."""
from relaxed_pair import *
def save_or_test(r,trace,k,mode):
    f=PROOFS/(k+'.bin')
    if mode=='replay':
        assert trace==zlib.decompress(f.read_bytes())
        assert get(f.with_suffix('.json'))['signature']==sha(f)
    else:
        f.write_bytes(zlib.compress(trace,9))
        put(f.with_suffix('.json'),dict(signature=sha(f),**r))
def run(mode='save',precision=(112,192)):
    PROOFS.mkdir(exist_ok=True,parents=True)
    h=[]
    for prec in precision:
        reset(prec)
        masses=minima()
        a,b=gravity()
        save_or_test(a,b,'gravity_'+str(prec),mode)
        for k in [-1,0,5,10,15]:
            title='fixed_free_mass' if k<0 else f'height_{k:02d}'
            p=Allocation() if k<0 else Height(str(k),str(k+5))
            out,name=p.prove()
            assert not out['miss'] and not out['frontier']
            print(prec,title,out['nodes'],out['depth'],round(out['seconds'],2),flush=True)
            save_or_test(dict(mass_check=masses,**out),name,title+'_'+str(prec),mode)
            h.append(dict(stage=title,precision=prec,seconds=out['seconds'],nodes=out['nodes'],depth=out['depth'],
                        leaves=sum(out['leaves'].values()),**out['leaves']))
    if mode=='save':
        dump(PROOFS/'summary.csv',h)
    reset(112)
if __name__=='__main__':
    import sys
    run('replay' if '--replay' in sys.argv else 'save')