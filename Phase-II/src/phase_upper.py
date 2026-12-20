"""CO6. Controls for angular choice across separation requirements."""
from choose_axis import *
from reach_pair import prove
SPECS={
   'room':((6,330,'67','80'),9890000),
   'fine':((20,309,'30','74'),10140000),
   'step':((7.25,331,'62','79'),10065000),
   'chain':((6.25,338.5,'67','79.8'),10100000),
   'last':((6,336.5,'67.8','80'),10030000)}
def prove_min():
    for z in [112,192]:
        from axis_confusion import clear
        clear(z)
        record,trace=prove(Pair(30,80))
        assert not record['pending'] and not record['unresolved']
        path=SAVE/('unspaced_'+str(z)+'.bin')
        path.write_bytes(zlib.compress(trace,9))
        put(path.with_suffix('.json'),dict(**record,trace=sha(path)))
def make(specs):
    verify_geometry();wh.ctx.prec=192;ax=Axial()
    mesh=env.compact(arm.source_default())
    for k,(v,t) in specs.items():verify(k,v,ax,mesh,spacing=t)
if __name__=='__main__':
    prove_min();make(SPECS)
