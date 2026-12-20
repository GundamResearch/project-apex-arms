"""Paired block readout. Lower is better. Every population is a fixed list, not a prevalence estimate."""
from shape21 import *
from collections import Counter
CELLS=list(itertools.product(REGIONS.values(),LAWS))
def group21(rows):
    groups={}
    for r in rows:
        name=(float(r['sigma']),r['case'],r['body'],r['loads'],r['region'],r['law'])
        group=groups.setdefault(name,[])
        group.append(r)
    for key,q in groups.items():
        assert len(q)==2
        assert sorted(int(v['shaft']) for v in q)==[ID[key[4]]-3,ID[key[4]]]
        r=max(q,key=lambda v:float(v['peak']))
        groups[key]=dict(value=float(r['peak']),upper=max(float(r2['upper'])for r2 in q),
                      base=max(float(r2['base'])for r2 in q),at=int(r['step']),side=int(r['shaft']),loop=int(r['loop']))
    return groups
def compare(groups,b='B',src='own',ref='S',sigma=5.,cases=None,label=None):
    a0=ref if src=='own' else src
    a1=b if src=='own' else src
    if cases is None:cases=sorted(set(k[1]for k in groups))
    casedata=[];cellrows=[]
    for case in cases:
        v=[];w=[];rr=[];lo=[];hi=[];base=[];walls=[]
        for region,law in CELLS:
            p=groups[sigma,case,ref,a0,region,law]
            q=groups[sigma,case,b,a1,region,law]
            v.append(p['value']);w.append(q['value'])
            rr.append(w[-1]/v[-1]);hi.append(q['upper']/v[-1]);lo.append(w[-1]/p['upper'])
            base.append(q['base']/p['base'])
            walls.append(q['loop'])
            cellrows.append(dict(sigma=sigma,body=b,reference=ref,loads=src,case=case,region=region,law=law,
                   ref_MPa=v[-1],test_MPa=w[-1],ratio=rr[-1],lower=lo[-1],upper=hi[-1],ref_step=p['at'],
                   test_step=q['at'],ref_shaft=p['side'],test_shaft=q['side'],ref_loop=p['loop'],test_loop=q['loop']))
        crit=int(np.argmax(rr))
        casedata.append(dict(sigma=sigma,body=b,reference=ref,loads=src,case=case,
            pass4=int(max(rr)<1),whole=int(max(w)<max(v)),ratio4=max(rr),worst_region=CELLS[crit][0],
            worst_law=CELLS[crit][1],lower=max(lo),upper=max(hi),base=max(base),whole_ratio=max(w)/max(v),
            thigh=max(rr[:2]),shank=max(rr[2:]),thigh_box=rr[0],thigh_disk=rr[1],shank_box=rr[2],shank_disk=rr[3]))
    v=lambda k:np.array([x[k]for x in casedata])
    q=v('ratio4')
    stats=dict(sigma=sigma,body=b,reference=ref,loads=src,n=len(cases),pass4=sum(int(t<1)for t in q),
        base_pass=int(np.sum(v('base')<1)),changed=int(np.sum((v('base')<1)!=(q<1))),
        definite=int(np.sum(v('upper')<1)),possible=int(np.sum(v('lower')<1)),
        whole=int(sum(v('whole'))),median_whole=np.median(v('whole_ratio')),
        thigh=int(sum(v('thigh')<1)),shank=int(sum(v('shank')<1)),t50=np.median(v('thigh')),s50=np.median(v('shank')),
        minimum=q.min(),median=np.median(q),maximum=q.max(),q10=np.quantile(q,.1),q90=np.quantile(q,.9),
        close=np.min(abs(q-1)),within_one_pct=int(sum(abs(q-1)<.01)),gain_5pct=int(sum(q<=.95)),loss_5pct=int(sum(q>=1.05)),
        worst_is_shank=int(sum(v('worst_region')=='shank')))
    return casedata,cellrows,stats
def report():
    rows=csvin('21_replay_peaks.csv')
    widths=sorted(set(float(r['sigma'])for r in rows))
    a=[];b=[];c=[]
    groups=group21(rows)
    for w in widths:
        for body,src in [('B','own'),('B','S'),('B','B'),('L','own')]:
            cd,ce,x=compare(groups,body,src,'S',w)
            a.extend(cd);b.extend(ce);c.append(x)
            print('%5.2f %s %3s'% (w,body,src),'4 lower %2d/%2d, both thigh %2d shank %2d, min med max %.4f %.4f %.4f, whole %2d, possible %d–%d'%tuple(
              x[k]for k in ['pass4','n','thigh','shank','minimum','median','maximum','whole','definite','possible']))
    if len(widths)==7:
        csvout('21_cases.csv',a);csvout('21_cells.csv',b);csvout('21_summary.csv',c)
        assert all(t['possible']==t['definite']for t in c)
if __name__=='__main__':report()
