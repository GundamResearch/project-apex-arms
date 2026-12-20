"""Aggregate locked paired endpoints, failures and matched-motion contrasts."""
from post24 import *
from scipy.stats import t as student
from collections import defaultdict

def group(rows):
    lookup=defaultdict(list)
    for r in rows:
        key=(r['arm'],r['case'],r['body'],r['loads'],r['law'],r['region'])
        lookup[key].append(r)
    out={}
    for k,v in lookup.items():
        assert len(v)==2
        rec=max(v,key=lambda x:float(x['peak']))
        d=dict(lo=float(rec['peak']),hi=max(float(p['upper'])for p in v),at=int(rec['step']),
               side=int(rec['shaft']),count=2)
        if v[0]['observed_lo']:
            d['full_lo']=max(float(p['observed_lo']) for p in v)
            d['full_hi']=max(float(p['observed_hi']) for p in v)
        out[k]=d
    return out
def ratio_ci(r):
    x=np.array(r)
    if len(x)!=8:return ('','')
    diff=student.ppf(.975,7)*np.std(x,ddof=1)/np.sqrt(8.)
    return x.mean()-diff,x.mean()+diff
def classify(agg,M,arm,c,src='own',alt='S15'):
    z=dict(arm=arm,case=c,group='wide' if c[0]=='W'else'main',block=1+(int(c[1:])-1)//4,
           loads=src,reference=alt)
    r0='S15' if src=='own'else src
    r1='C'if src=='own'else src
    meta0=[M[arm,c,r0,g] for g in LAWS]
    meta1=[M[arm,c,r1,g] for g in LAWS]
    motion=lambda v:int(all(p['comparable']for p in v))
    reached=lambda v:int(all(p['complete']for p in v))
    z.update(two=int(all(p['two_seconds'] for p in meta0+meta1)),
             converged=int(all(p['converged']for p in meta0+meta1)),
             motion_S=motion(meta0),motion_C=motion(meta1),full_S=reached(meta0),full_C=reached(meta1))
    z.update(pass4=0,possible=0,strict_gain05=0,thigh_pass=0,shank_pass=0,
             worst='',best='',thigh='',shank='',thigh_box='',thigh_disk='',shank_box='',shank_disk='',
             max_S='',max_C='',whole_ratio='',lower_whole=0,upper='',limiter='',nearest='',
             full4=0,full4_possible=0,full_hi_ratio='',full_lo_ratio='',full_S_lo='',full_S_hi='',full_C_lo='',full_C_hi='',
             safe2_S=0,safe2_C=0,safe10_S=0,safe10_C=0,motion_safe_S=0,motion_safe_C=0,
             cost_ratio='',speed_change='',metabolic_ratio='')
    cells=[]
    if not(z['two']and z['converged']):return z,cells
    full=(src=='own'and alt=='S15')
    rr=[];lo=[];hi=[];old=[];new=[];later_hi=[];later_lo=[]
    for k,(region,law)in enumerate(CELLS):
        a=agg[arm,c,alt,r0,law,region];b=agg[arm,c,'C',r1,law,region]
        old.append(a);new.append(b)
        rr.append(b['lo']/a['lo']);lo.append(b['lo']/a['hi']);hi.append(b['hi']/a['lo'])
        name=region+'_'+law
        z[name]=rr[-1]
        if full:
            later_hi.append(b['full_hi']/a['full_lo']);later_lo.append(b['full_lo']/a['full_hi'])
        cells.append(dict(arm=arm,case=c,group=z['group'],loads=src,reference=alt,region=region,law=law,
                      S=a['lo'],C=b['lo'],delta=b['lo']-a['lo'],ratio=rr[-1],lower=lo[-1],upper=hi[-1],
                      at_S=a['at'],at_C=b['at'],shaft_S=a['side'],shaft_C=b['side']))
    s=max(q['lo'] for q in old);t=max(q['lo']for q in new)
    z.update(pass4=int(max(hi)<1),possible=int(max(lo)<1),strict_gain05=int(max(hi)<.95),
             thigh_pass=int(max(hi[:2])<1),shank_pass=int(max(hi[2:])<1),
             worst=max(rr),best=min(rr),thigh=max(rr[:2]),shank=max(rr[2:]),
             max_S=s,max_C=t,whole_ratio=t/s,lower_whole=int(max(q['hi']for q in new)<s),
             upper=max(hi),limiter='_'.join(CELLS[np.argmax(rr)]),nearest=min(abs(1-x)for x in rr),
             safe2_S=int(max(q['hi']for q in old)<=100.),safe2_C=int(max(q['hi']for q in new)<=100.))
    if full and z['full_S']and z['full_C']:
        z.update(full4=int(max(later_hi)<1),full4_possible=int(max(later_lo)<1),
                 full_hi_ratio=max(later_hi),full_lo_ratio=max(later_lo))
    if full:
        for letter,base_v,data in [('S',old,meta0),('C',new,meta1)]:
            if z['full_'+letter]:
                m0=max(q['full_lo']for q in base_v);m1=max(q['full_hi']for q in base_v)
                z['full_'+letter+'_lo']=m0;z['full_'+letter+'_hi']=m1
                z['safe10_'+letter]=int(m1<=100.)
                z['motion_safe_'+letter]=int(z['motion_'+letter]and m1<=100.)
    if full and z['motion_S']and z['motion_C']:
        def cost(v,k):return np.mean([p[k]/(p['mass_kg']*p['travel_m'])for p in v])
        speed=lambda x:np.mean([p['mean_mps']for p in x])
        z.update(cost_ratio=cost(meta1,'mechanical_J')/cost(meta0,'mechanical_J'),
                 speed_change=speed(meta1)-speed(meta0),
                 metabolic_ratio=cost(meta1,'metabolic_J')/cost(meta0,'metabolic_J'))
    return z,cells

def stats24(sel):
    ok=[r for r in sel if r['worst']!='']
    med=lambda k:float(np.median([r[k]for r in ok if r[k]!='']))if any(r[k]!=''for r in ok)else''
    n=lambda k:sum(r[k]for r in sel)
    data={k:sel[0][k] for k in ('arm','group','loads','reference')}
    data.update(n=len(sel),observed=len(ok),pass4=n('pass4'),possible=n('possible'),gain05=n('strict_gain05'),
              thigh=n('thigh_pass'),shank=n('shank_pass'),whole=n('lower_whole'),
              median_S=med('max_S'),median_C=med('max_C'),median_whole=med('whole_ratio'),
              median_worst=med('worst'),median_thigh=med('thigh'),median_shank=med('shank'),
              minimum=min((r['worst'] for r in ok),default=''),maximum=max((r['worst']for r in ok),default=''),
              full_S=n('full_S'),full_C=n('full_C'),motion_S=n('motion_S'),motion_C=n('motion_C'),
              both_full=sum(r['full_S']and r['full_C']for r in sel),full4=n('full4'),full4_possible=n('full4_possible'),
              matched=sum(r['motion_S']and r['motion_C']for r in sel),
              on_matched=sum(r['full4']and r['motion_S']and r['motion_C']for r in sel),
              on_matched_possible=sum(r['full4_possible']and r['motion_S']and r['motion_C']for r in sel),
              cost_ratio=med('cost_ratio'),metabolic_ratio=med('metabolic_ratio'),speed_change=med('speed_change'),
              safe2_S=n('safe2_S'),safe2_C=n('safe2_C'),safe10_S=n('safe10_S'),safe10_C=n('safe10_C'),
              motion_safe_S=n('motion_safe_S'),motion_safe_C=n('motion_safe_C'))
    return data
def outcomes():
    M=metadata()
    agg=group(csvin('24_peaks.csv'))
    cases=[];cells=[];summ=[];summary=[]
    T=csvin(LIVE/'settings.csv')
    for arm,cat in itertools.product(['N','K'],['main','wide']):
        keys=[r['case']for r in T if r['group']==cat and (arm=='N'or int(r['position'])==1)]
        for src,alt in [('own','S15'),('S15','S15'),('C','S15'),('S15','S5')]:
            z=[]
            for c in keys:
                rec,cc=classify(agg,M,arm,c,src,alt)
                cells+=cc;cases.append(rec);z.append(rec)
            out=stats24(z)
            # Mask non-applicable movement and cost comparisons on load swaps.
            if src!='own':
                for k in list(out)[list(out).index('full_S'):]:out[k]=''
            print(arm,cat,src,alt,'passed',out['pass4'],'of',out['n'],'observed',out['observed'],
                'median',round(out['median_worst'],4)if out['median_worst']!=''else'-','motion',out['matched'],
                'full4',out['full4'],'-',out['full4_possible'])
            summ.append(out)
            if src=='own':
                for field in ('worst','thigh','shank','whole_ratio'):
                    vals=[]
                    for block in range(1,9):
                        u=[r for r in z if r['block']==block]
                        if all(r[field]!=''for r in u):vals.append(float(np.mean([r[field]for r in u])))
                    a,b=ratio_ci(vals)
                    summary.append(dict(arm=arm,group=cat,field=field,complete_blocks=len(vals),
                         mean=float(np.mean(vals))if len(vals)==8 else'',lower=a,upper=b,
                         drop_lo=(sum(vals)-max(vals))/7 if len(vals)==8 else'',
                         drop_hi=(sum(vals)-min(vals))/7 if len(vals)==8 else''))
    csvout('24_cells.csv',cells);csvout('24_paired.csv',cases);csvout('24_summary.csv',summ);csvout('24_blocks.csv',summary)
if __name__=='__main__':outcomes()
