"""Reconstruct missing-slot bounds in force units with the openpyxl extraction,
and bisect the critical common area without using hidden_sites or its analytical root."""
from cranial_audit import *
from itertools import combinations
def main():
    p=PATH/'book'
    # S2 columns via the independent openpyxl path.
    _,_,records,_,_=extract()
    known={(q['specimen'],q['tooth']):q for q in records}
    import openpyxl,io
    file=RAW/'41598_2017_2161_MOESM1_ESM.xls'
    sh=openpyxl.load_workbook(io.BytesIO(file.read_bytes()),data_only=True).worksheets[1]
    keys={}
    for i in range(28,35):
        k=sh['A'+str(i)].value
        keys[k]={sh[c+'39'].value.lower().split(' (')[0]:sh[c+str(i)].value for c in 'EFGKLM'}
    arr=pd.read_csv(p/'missing.csv')
    errs=[]
    for (mode,goal),r in arr.groupby(['mode','threshold']):
        assert len(r)==105
        for box,arm in keys.items():
            first=next(v for v in records if v['specimen']==box)
            M=first['direct_M' if mode.startswith('scaled') else 'stored_M']
            L={k:(known[box,k]['active_arm'] if (box,k) in known and 'label' not in mode else arm[k]) for k in arm}
            A={k:known.get((box,k),{}).get('a25') for k in arm}
            for pair in combinations(arm,2):
                rows=r[(r.specimen==box)&(r.pair==' + '.join(pair))]
                assert len(rows)==1
                val=rows.iloc[0]
                def cost(x):
                    return sum((A[k] if A[k] is not None else x)*goal/(M/L[k]) for k in pair)
                assert (cost(1.e-9)<=1)==bool(val.any_positive)
                assert (sum(A[k] is None for k in pair)==val.missing)
                if not val.missing:assert not val.any_positive
                else:
                    x,y=-2000.,2000.
                    assert cost(x)<1<cost(y)
                    for _ in range(64):
                        u=.5*(x+y)
                        if cost(u)>1:y=u
                        else:x=u
                    errs.append(abs(x-val.critical_area_mm2))
                for name in ['pooled','homologous','width']:
                    def minimal(k):
                        if A[k] is not None:return A[k]
                        if name=='pooled':return min(w['a25'] for w in records)
                        if name=='homologous':return min(w['a25'] for w in records if w['tooth'][-1]==k[-1])
                        width={sh['A'+str(i)].value:sh['B'+str(i)].value for i in range(4,11)}
                        return min(w['a25']*(width[box]/width[w['specimen']])**2 for w in records)
                    F=M/sum(minimal(k)*L[k] for k in pair)
                    assert abs(F-val[name+'_MPa'])<1.e-9
    assert len(errs)==392 and max(errs)<1.e-10
    q=dict(combinations=len(arr),roots=len(errs),max_error_mm2=float(max(errs)))
    print(q);put(PATH/'hidden_test.json',q)
if __name__=='__main__':main()
