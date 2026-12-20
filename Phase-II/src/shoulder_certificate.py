"""CO2A | infimum clearance of a two-action motion and its best sagittal registrations."""
from bone_envelope import *
from io_apex import *
from decimal import Decimal
from itertools import product
JG=OUT/'object/allocation/axis_choice/apposition/spacing'
MOVE=[-10000000,0,-4513552]
GOALS=[
 dict(name='neutral',shift=[0,0,0],lower=6872860,upper=6872880,left=True,tilts=(6,),stops=['0.000001'],fixed='0',limit=0),
 dict(name='reference',shift=[0,0,0],lower=2888840,upper=2888860,left=True,tilts=(6,20),stops=['60','60'],fixed='60',limit=0),
 dict(name='sagittal',shift=MOVE,lower=9686160,upper=9686180,left=True,tilts=(6,20),stops=['60','60'],fixed='60',limit=10**7),
 dict(name='used',shift=[-10000000,0,-4498936],lower=9688060,upper=9688090,left=True,tilts=(6,20),stops=['59.97319188','58.21398384'],fixed='59.97319187',limit=10**7)]
def verify_geometry():
    a=json.loads((INPUT/'traits'/'arm_facts.json').read_text(),parse_float=Decimal)
    b=json.loads((RAW/'reference_body.json').read_text(),parse_float=Decimal)
    assert all(Decimal(x)==y for x,y in zip(BASE,a['axes']['Shoulder']))
    for u,v,s in zip(a['pins']['Shoulder'],b['hip_origin'],PIN):
        assert abs(u+v-Decimal(int(s))/10**6)<Decimal('1e-13')
    assert max(abs(v) for v in b['hip_origin'][1:2])<Decimal('1e-13')
def solve(data,o,repeat=False):
    name=o['name'];s0=perf_counter()
    ctx.prec=192 if repeat else 112
    w=JG/(name+'_roof.json')
    h=roof(data,o['upper'],degree=Fraction(o['fixed']),left=o['left'],limit=o['limit'],source=get(w) if repeat else None)
    assert not repeat or get(w)==h
    if not repeat:put(w,h)
    results=[]
    for left in (False,True):
        for d,t in zip(o['tilts'],o['stops']):
            b=prove_side(data,left,d,Fraction(t),o['shift'],o['lower'],levels=25 if repeat else 32)
            assert not b['failed'] and not b['pending'],b
            results.append(b)
    q=dict(task=name,lower_nm=o['lower'],upper_nm=o['upper'],cells=h['rectangles'],
           offset=o['shift'],angles=o['stops'],cap=o['limit'],seconds=perf_counter()-s0,
           boxes=sum(x['box_tests'] for x in results),projections=sum(x['directions'] for x in results),
           precision=ctx.prec)
    print(q,flush=True)
    return dict(**q,reports=results)
if __name__=='__main__':
    JG.mkdir(exist_ok=True,parents=True)
    archive=Path(os.environ.get('APEX_ARCHIVE',RAW/'GaitSym_Software_and_Files.zip'))
    data=compact(archive);verify_geometry()
    for repeat in [False,True]:
        r=[solve(data,o,repeat) for o in GOALS]
        put(JG/('repeat.json' if repeat else 'certify.json'),r)
