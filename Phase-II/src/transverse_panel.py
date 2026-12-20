"""CP3b. Adjacent enclosures at both transition angles and multiple elbow ranges."""
from transverse import *
import decimal,json,zlib
def after(x):return str(decimal.Decimal(str(x))+decimal.Decimal('0.00001'))
NORMAL=[(0,'24.31047','152.40513'),(10,'28.94274','150.10785'),(20,'33.90000','147.64571'),
        (30,'38.89855','144.75676'),(40,'43.67357','141.08910'),(50,'47.97689','136.12177'),
        (60,'51.67699','129.06300'),('67.5','54.38029','121.76319')]
SPAN=[(25,'.25788','152.48589'),(30,'2.63887','152.92593'),(40,'7.57914','153.87987'),
      (45,'10.13260','154.39259'),(50,'12.73777','154.92613'),(55,'15.39173','155.47672'),
      (60,'18.09153','156.03965'),(65,'20.83418','156.60948'),(70,'23.61666','157.18031'),
      (72,'24.74014','157.40757')]
def portfolio():
    for unit,t,axis in [(True,'6.89682','322.75026'),(False,'6.94196','322.72362')]:
        label='early_unit' if unit else 'early_span'
        yield case(label,unit,'scale',0,t),case(label,unit,'exchange',after(t),after(t)),axis
    label='late_span'
    yield case(label,False,'exchange','24.45043',72),case(label,False,'scale',0,'24.45042'),'152.43897'
    for e,t,a in NORMAL:
        label='late_unit_'+str(e)
        yield case(label,True,'exchange',after(t),72,e),case(label,True,'scale',0,t,e,e),a
    for t,e,a in SPAN:
        label='extent_'+str(t)
        yield case(label,False,'exchange',t,72,e),case(label,False,'scale',t,t,after(e),after(e)),a
    for label,unit,winner,t,e,m in [('margin60',True,'exchange',60,0,'.2134'),
                ('mm60',False,'exchange',60,0,'.0436'),('flex60',True,'exchange',60,'67.5','.0364'),
                ('one60',False,'exchange',60,15,'.008'),('small60',False,'exchange',60,10,'.020'),
                ('flex55',True,'exchange',55,'67.5','.0037')]:
        yield case(label,unit,winner,t,72,e,margin=m),None,None
def run():
    t0=perf_counter();TRANS.mkdir(exist_ok=True,parents=True)
    init(144)
    graphs=[];summary=[]
    for a,b,r in portfolio():
        q=bound(a);inv=witness(b,r) if b else None
        graphs.append(dict(universal=q,witness=inv))
        summary.append(dict(test=a['label'],unit=int(a['unit']),winner=a['winner'],min_shoulder=a['shoulder'][0],max_shoulder=a['shoulder'][1],
              max_elbow=a['elbow'][1],pivot=q['minimum'],guarantee=a['margin'],boxes=len(q['cells']),split=q['count'],
              example_az=r,example_elbow=b['elbow'][1] if b else '',example_end=b['shoulder'][1] if b else '',
              example_value=inv['minimum'] if b else ''))
        print(a['label'],q['count'],round(perf_counter()-t0,2),flush=True)
    f=TRANS/'angles.bin'
    f.write_bytes(zlib.compress(json.dumps(graphs,separators=(',',':')).encode(),8))
    dump(TRANS/'angles.csv',summary)
    init(224)
    z=json.loads(zlib.decompress(f.read_bytes()))
    checks=0
    for (a,b,r),item in zip(portfolio(),z,strict=True):
        assert a==item['universal']['spec']
        checks+=replay(item['universal'])
        if b:
            assert b==item['witness']['spec']
            witness(b,r)
    p,q,_,a,b,c,P,Q=fixed()
    v,w=vectors(fixed(),rad(0),False)
    info=dict(first=144,second=224,tests=len(z),positive_quadratics=checks,sha256=sha(f),source=sha(INPUT/'traits'/'arm_facts.json'),
        span_v_mm=str(norm(v)*1000),span_w_mm=str(norm(w)*1000),angle=str((dot(v,w)/(norm(v)*norm(w))).acos()*180/A.pi()),
        cells=sum(r['boxes'] for r in summary),wall=perf_counter()-t0)
    put(TRANS/'verification.json',info)
    print(info)
if __name__=='__main__':run()
