"""Recompute the original integer bilateral clearance bounds from compact geometry.
This part reuses the application certificate checker. Initial partition counts differ.
"""
from positive import ACTIONS
from model import *
from verify import store,DEST
if not (HERE/'bone_envelope.py').exists():sys.path.insert(0,str(HERE.parent))
precision=ctx.prec
import bone_envelope as envelope
ctx.prec=precision
def geometry():
    d,h=raw()
    assert all(Decimal(t)==x for t,x in zip(envelope.BASE,d['axes']['Shoulder']))
    for x,y,z in zip(d['pins']['Shoulder'],d['hip_origin'],envelope.PIN):
        assert abs(x+y-Decimal(int(z))/10**6)<Decimal('1e-13')
    assert abs(d['hip_origin'][1])<Decimal('1e-13')
    return tuple(h[k] for k in ['upper','upper_f','girdle','girdle_f'])
def bilateral(names=()):
    data=geometry();d,h=raw()
    p=json.loads((DEST/('positive_'+str(ctx.prec)+'.json')).read_text())
    cert={}
    for k,y in p['actions'].items():
        if names and k not in names:continue
        tilt,az,lo,hi,reserve,spacing=ACTIONS[k]
        assert list(ACTIONS[k])==y['spec']
        minimum=Fraction(spacing)*10**6
        assert minimum.denominator==1
        t=Fraction(y['rotation_deg_upper_micro'],10**6)
        records=[]
        for left in (False,True):
            z=envelope.prove_side(data,left,(tilt,az),t,d['move_nm'],int(minimum),levels=27)
            assert not z['failed'] and not z['pending']
            records.append(z)
        cert[k]=records
        print(k,'mm >=',spacing,'both sides',sum(r['total'] for r in records),flush=True)
    assert len(cert)
    store('bilateral_'+str(ctx.prec),cert)
if __name__=='__main__':bilateral(sys.argv[1:])
