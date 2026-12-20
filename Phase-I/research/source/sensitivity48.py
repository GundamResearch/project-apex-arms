"""Post hoc sensitivity for study 48. Exact rationals on the published decimal strings.
Default is read-only. Uses the standard library, without resimulation or stochastic sampling.
"""
from fractions import Fraction as F
from statistics import median
from pathlib import Path
import csv,sys,itertools,json
BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'data'
def read(q):
    with (DATA/q).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def output(name,rows):
    content=','.join(rows[0])+'\n'+''.join(','.join(map(str,r.values()))+'\n'for r in rows)
    file=DATA/name
    if '--build'in sys.argv:file.write_text(content,encoding='utf8')
    else:assert content==file.read_text('utf8')
def test():
    v=read('48_traction.csv');assert len(v)==16 and all(int(r['P_clear'])*int(r['Q_clear'])==1 for r in v)
    peaks=['P_K_R25','P_K_X31','P_V_X31','P_V_R25','Q_K_R25','Q_K_X31','Q_V_X31','Q_V_R25']
    tau=F(75,1000)
    def diffs(x):return [t-u for t,u in zip(x[::2],x[1::2])]
    def tie(a,b,c,d):return c/(c+d)-a/(a+b)
    cases=[];data=[]
    for r in v:
        x=[F(r[k])for k in peaks]
        a,b,c,d=diffs(x)
        assert min(a,b,c,d,c-a,b-d)>0
        delta=tie(a,b,c,d)
        assert abs(float(delta)-float(r['delta_w']))<1e-12
        radius=min(a/2,b/2,c/2,d/2,(c-a)/4,(b-d)/4)
        joint=max(F(0),min(radius,(delta-tau)/(2/(a+b)+2/(c+d))))
        data.append((int(r['block']),x,radius,joint,delta))
        cases.append(dict(pair=r['index'],block=r['block'],delta_w=float(delta),direction_sup_MPa=float(radius),joint_sup_MPa=float(joint)))
    output('48_margins.csv',cases)
    bounds=[];N=0
    for s in ('0','0.01','0.05','0.10','0.25','0.50','1.00','2.00','5.00'):
        e=F(s);primary=joint=0
        # Brute force the 256 corners of eight independent peak intervals.
        for block,x,p,g,delta in data:
            ok=greater=True
            for vertex in itertools.product((-e,e),repeat=8):
                z=[x[i]+vertex[i]for i in range(8)];N+=1
                a,b,c,d=diffs(z)
                if min(a,b,c,d,c-a,b-d)<=0:
                    ok=greater=False
                elif tie(a,b,c,d)<tau:greater=False
            assert ok==(p>e)
            assert (ok and greater)==(ok and (g>e)) # no grid value is an endpoint in this data set
            primary+=int(ok);joint+=int(ok and greater)
        bounds.append(dict(e_MPa=s,direction=primary,direction_and_shift=joint,meets_both=int(primary>=14 and joint>=12)))
    output('48_bounds.csv',bounds)
    removal=[]
    for i in range(1,9):
        y=[z[-1]for z in data if z[0]!=i];assert len(y)==14
        removal.append(dict(omit_block=i,n=14,median_shift_pp=float(100*median(y)),positive=sum(t>0 for t in y)))
    output('48_blocks.csv',removal)
    print('Vertices checked',N,'including repeated points at radius zero.')
    print('Delta w, median change in percentage points after block omission',min(z['median_shift_pp']for z in removal),max(z['median_shift_pp']for z in removal))
    print('Primary 14, secondary 12 suprema in MPa',*[float(sorted([r[j]for r in data],reverse=True)[k-1])for j,k in ((2,14),(3,12))])
    print('Counts',[(x['e_MPa'],x['direction'],x['direction_and_shift'])for x in bounds])
    assert [(q['direction'],q['direction_and_shift'])for q in bounds if q['e_MPa']in ('0','0.50','1.00')]==[(16,13),(14,12),(11,7)]
if __name__=='__main__':test()
