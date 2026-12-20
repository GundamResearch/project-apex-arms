"""BV1. Project certified intervals into width and mass-ratio obstructions."""
from ground_support import *
from collections import defaultdict
from math import pi
from reach import angles,pose
from scipy.stats import qmc
SIZES={'long':('2.60','1.25'),'compact':('1.65','1.15'),'round':('1','1'),'wide':('.70','.70')}
PINS=json.loads((INPUT/'traits'/'arm_facts.json').read_text(),parse_float=Decimal)['pins']
X,Y,Z=[val(a) for a in PINS['Shoulder']]
W=-Y;HIP=val(body.H0);M=val(body.M0)
def raw():
    return [i for f in sorted((OUTBV/'proofs').glob('*.json')) if not f.name.endswith('critical.json') for i in get(f)['entries']]
def rounddown(x,digits=8):
    k=max(0,int(float(x.lower())*10**digits)-1)
    if k>0:assert val(Fraction(k,10**digits))<x
    return k/10**digits
def screen(low,angles,pitch,a,c,height,length,width,tol=True):
    # For any axisymmetric movement, independently mirroring the two hinge boxes.
    # The lateral support ignores ground height. Add the vertical support for grounded prey.
    su=rad(pitch).sin();cu=rad(pitch).cos()
    z=height*HIP+Z*cu-X*su
    b0=val('.045') if tol else 0
    b1=val('.025') if tol else 0
    best=val(-1);n=0
    for node in angles:
        sc=rad(node).cos();st=rad(node).sin()
        item=(width*W*sc+z*st+length*low[node]-b0)/((sc*sc+c*c*st*st).sqrt()+c*st+b1)
        if item>best:best=item;n=node
    if not best>0:best=val(0)
    mass=val(4)*A.pi()/3*a*c*950*(best**3)
    return dict(width_min=rounddown(best),obstruction_deg=n,mass_min=rounddown(mass,4),
                ratio_min=rounddown(mass/M),omitted_9=bool(mass*335>9*M),omitted_12=bool(mass*335>12*M))
def crosscheck(entries):
    groups=defaultdict(list)
    for v in entries:groups[v['name'],v['rom']].append(v)
    rows=[]
    for (name,r),data in groups.items():
        u=qmc.Sobol(3,seed=909774,scramble=True).random_base2(13)
        # Include all raw witnesses in the independent scipy computation and
        # corner points, plus an interior random sample for gross inconsistencies.
        x=np.concatenate([np.array([v['witness'] for v in data],float),np.array(list(product((0,1),repeat=3))),u])
        lo,hi=np.array(bounds(name,r),float).T
        t=np.deg2rad(lo+x*(hi-lo))
        z,b=pose(t,1.,name,True)
        delta=b['D']-geom(name)[0]
        normal=np.array([[float(k.mid()) for k in rim(v['pitch'],v['angle'])] for v in data])
        m=delta@normal.T
        lower=np.array([float(q['lo']) for q in data])
        high=np.array([float(q['hi']) for q in data])
        diag=np.diag(m[:len(data)])
        assert np.all(m>=lower-1.e-13) and np.all(diag<=high+1.e-13)
        err=np.abs(diag-[float(trial(name,r,v['pitch'],v['angle'],v['witness']).mid()) for v in data])
        assert max(err)<1.e-13
        rows.append(dict(kind=name,mobility=r,angles=len(u),objectives=len(data),tested=m.size,
           max_abs_m=max(err),smallest_slack=(m-lower).min(),span_witness_passes_nodes=int(b['clear'][0])))
    dump(OUTBV/'independent.csv',rows)
    return sum(v['tested'] for v in rows),max(v['max_abs_m'] for v in rows)
def certify():
    rows=[];gap=[];coverage={};slope={}
    entries=raw();checks,error=crosscheck(entries)
    for name in KINDS:
        limbs=sum(norm(k) for k in anatomy(name)[0])
        v=rad(30)
        limit=(X*v.cos()+Z*v.sin())/limbs
        assert limit>val('2.3164')
        coverage[name]=rounddown(limit)
    for v in entries:
        if v['angle']==0:
            low,hi=val(v['lo']),val(v['hi'])
            for length,dev in product(LENGTH,['0.75','1','1.25']):
                L=val(length);w=val(dev)
                # Signed outward direction, hence valid even if the permitted extremes cross midline.
                lower=w*W+L*low;upper=w*W+L*hi
                delta=low*L
                gap.append(dict(kind=v['name'],mobility=v['rom'],L=length,shoulder=dev,
                    gap_min=rounddown(2*lower),gap_unconstrained_hi=np.ceil(float((2*upper).upper())*1.e7+1.)/1.e7,
                    movement_per_L_m=v['lo'],wider=bool(low>0),narrower=bool(hi<0),
                    nonnegative=bool(lower>=0),signed_lower=float((2*lower).lower())))
            slope[v['name'],v['rom']]=low
    tables=defaultdict(dict)
    for q in entries:
        if q['angle']!=0:tables[q['name'],q['rom'],q['pitch']][q['angle']]=val(q['lo'])
    def append(name,r,pitch,a,c,height,length,width,free,shape,low,tolerant):
        limit=screen(low,sorted(low),pitch,val(a),val(c),val(height),val(length),val(width),tolerant)
        rows.append(dict(name=name,mobility=r,pitch=pitch,hip=height,L=length,shoulder=width,shape=shape,
                 condition='span' if free else 'ground',tolerance=bool(tolerant))|limit)
    for (name,r),value in slope.items():
        for shape,L,w,tol in product(SIZES,LENGTH,['0.75','1','1.25'],[False,True]):
            append(name,r,0,*SIZES[shape],1,L,w,True,shape,{0:value},tol)
    for (name,r,p),low in tables.items():
        low[0]=slope[name,r]
        for shape,L,h,w,tol in product(SIZES,LENGTH,HEIGHT,['0.75','1','1.25'],[False,True]):
            append(name,r,p,*SIZES[shape],h,L,w,False,shape,low,tol)
    dump(OUTBV/'span.csv',gap)
    df=pd.DataFrame(rows)
    df.to_csv(OUTBV/'obstructions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    q=df[(df.name=='basis')&(df.shoulder=='1')&df.tolerance&df.mobility.isin(['1','1.5','1.89'])&df.L.isin(['1','1.50','2'])].copy()
    q.to_csv(OUTBV/'examples.csv',index=False)
    review=dict(reference_kg=body.M0,pitch_safe_below=coverage,cases=len(rows),gap=len(gap),validation=checks,max_err_m=error)
    put(OUTBV/'screening.json',review);print(review)
    print(q[(q.condition=='span')|((q.pitch==30)&(q.hip=='0.75'))].pivot(index=['mobility','L','condition'],columns='shape',values='ratio_min').round(6).to_string())
if __name__=='__main__':certify()
