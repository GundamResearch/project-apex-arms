"""Rebuild the CP2d Boolean task cube from contact moment coefficients, standard Python."""
from pathlib import Path
from math import sin,cos,radians,hypot,sqrt
import gzip,struct,json,hashlib,csv,time
H=Path(__file__).resolve().parent
D=H/'choice'
if not D.is_dir():D=H.parent/'results/release/choice'
def run():
    if not __debug__:raise RuntimeError('Use assertions')
    if (H/'MANIFEST.csv').exists():
        for r in csv.DictReader((H/'MANIFEST.csv').open(encoding='utf-8',newline='')):
            assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256']
    raw=gzip.decompress((D/'moments.bin.gz').read_bytes())
    meta=json.loads((D/'moments.json').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==meta['sha'] and len(raw)==meta['rows']*31*8
    # The support of the original retained principal contact is taken as given.
    # Rebuild all mass-scaled loads and use the alternative tangent addition formula.
    out=[0]*(450*246)
    ids=set();threshold=float('inf');delta=0.;pitch=0;start=time.perf_counter()
    for vals in struct.iter_unpack('<31d',raw):
        i,deg,r,kg,u,margin,angle,l,axial,g3=vals[:10]
        assert axial>.0001 and angle==2
        slot=int(i);a,b=divmod(slot,29)
        L=1+(.9+.025*a-1)*(377.05689203222727+192.51396141839882)/(377.05689203222727+192.51396141839882+241.27970498572887)
        assert abs(l-L)<2e-14
        task=(.55,.7,1.).index(r);mass=(40,50,60,70,80,90).index(kg)
        addr=mass*41+int(deg)+20
        assert (slot,addr,task) not in ids and 0<=slot<609 and -20<=deg<=20 and deg==int(deg)
        ids.add((slot,addr,task))
        if margin<=0:continue
        pitch+=1
        roof,y,z,g,Y,Z,G=[vals[k:k+3] for k in range(10,31,3)]
        W=L*(4.528148765681939+sqrt(L)-1);s=min(1,L**.75)
        B=9.80665*kg/2
        c,t=cos(radians(angle)),sin(radians(angle))
        for choice,f in enumerate((.8,1.,1.2)):
            A=B*(c+f*t)/(f*c-t)*1.025
            normal=A*c-B*t
            assert 0<A*t+B*c<f*normal
            axial_score=max([normal/650]+[max(abs(W*g[j]+B*z[j]+A*y[j]),W*roof[j])/v for j,v in enumerate((360,189,54))])
            norm=hypot(*(W*G[j]+B*Z[j]+A*Y[j] for j in range(3)))
            for number,stress in enumerate((axial_score,max(axial_score,norm/360,W*g3/360))):
                for power,v in enumerate((.8,.9,1.,1.1,1.2)):
                    threshold=min(threshold,abs(stress/s-v))
                    if stress>v*s:continue
                    k=((number*3+choice)*5+power)*3+task
                    for angle_idx,end in enumerate((40,50,60,70,72)):
                        if u<=end:out[(k+90*angle_idx)*246+addr]|=1<<slot
    result=b''.join(v.to_bytes(77,'little') for v in out)
    source=gzip.decompress((D/'flags.bin.gz').read_bytes())
    errors=sum((x^y).bit_count() for x,y in zip(result,source))
    print('Retained',len(ids),'positive pitch slack',pitch,'closest normalized capacity difference',threshold)
    print('Cases',450*21*29*6*41,'success',sum(x.bit_count() for x in out),'differences',errors,'time',time.perf_counter()-start)
    assert result==source and threshold>1e-10
    print('PASS contact coefficients to every command flag')
if __name__=='__main__':run()
