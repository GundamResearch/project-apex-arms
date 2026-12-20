"""Partial identification over the 13 unrepresented M3–M5 columns.
Use printed slots to define missingness. Separate 'label' from the numerical S2F assignments.
"""
from force_share import *
def allslots(path,mode):
    groups=profiles(path,mode)
    (_,_,), (s,_)=readbook(path)
    bykey={};width={}
    for row in range(7):
        name=s['A'+str(4+row)]
        width[name]=s['B'+str(4+row)]
        known={v['label']:v for v in groups[name]}
        assert len(known)==len(groups[name])
        M=groups[name][0]['torque']
        for pos in 'EFGKLM':
            k=s[pos+'39'].split(' (')[0].lower()
            assert k[-1] in '345'
            L=s[pos+str(28+row)]
            u=known.get(k)
            bykey[name,k]=dict(specimen=name,label=k,profile=u['code'] if u else '',arm=u['arm'] if u else L,
                 width=width[name],M=M,A=u['area'][25] if u else None)
    assert len(bykey)==42
    rows=list(bykey.values())
    true=[v for v in rows if v['profile']]
    assert len(true)==29
    for b in rows:
        b['global']=min(z['A'] for z in true)
        b['homolog']=min(z['A'] for z in true if z['label'][-1]==b['label'][-1])
        b['scaled']=min(z['A']*(b['width']/z['width'])**2 for z in true)
    return rows
def hidden(path,d):
    data=[];out=[];brief=[]
    for mode in SOURCES:
        q=allslots(path,mode)
        for v in q:data.append(dict(mode=mode,**v))
        for threshold in CRIT:
            values=[]
            for a,b in combinations(q,2):
                if a['specimen']!=b['specimen']:continue
                assert a['M']==b['M']
                known=[i for i in [a,b] if i['profile']]
                unknown=[i for i in [a,b] if not i['profile']]
                fixed=sum(v['arm']*v['A'] for v in known)
                coef=sum(v['arm'] for v in unknown)
                limit=(a['M']/threshold-fixed)/coef if unknown else ''
                if coef:
                    assert (fixed+limit*coef)*threshold==a['M']
                    assert (fixed+(limit+Q('0.00000001'))*coef)*threshold>a['M']
                def P(u):return a['M']/(fixed+sum(i['arm']*i[u] for i in unknown))
                can=(fixed<a['M']/threshold if unknown else fixed<=a['M']/threshold)
                item=dict(mode=mode,threshold=threshold,specimen=a['specimen'],pair=a['label']+' + '+b['label'],
                    known_columns='+'.join(v['profile'] for v in known),missing=len(unknown),unknown_arm_sum=coef,
                    measured_product=fixed,any_positive=int(can),critical_area_mm2=limit,min_observed=a['global'],
                    pooled_MPa=P('global'),homologous_MPa=P('homolog'),width_MPa=P('scaled'))
                for k in ('pooled_MPa','homologous_MPa','width_MPa'):
                    if not can:assert item[k]<threshold
                if coef:assert (limit>=a['global'])==(P('global')>=threshold)
                values.append(item)
            assert len(values)==105
            out+=values
            for n in (0,1,2):
                group=[i for i in values if i['missing']==n]
                v=max(group,key=lambda i:i['critical_area_mm2'] if n else i['pooled_MPa'])
                row=dict(mode=mode,threshold=threshold,missing=n,n=len(group),possible=sum(x['any_positive'] for x in group),
                        specimen=v['specimen'],pair=v['pair'],critical_area_mm2=v['critical_area_mm2'])
                for key in ('pooled_MPa','homologous_MPa','width_MPa'):
                    row['best_'+key]=max(i[key] for i in group)
                    row['passes_'+key.split('_')[0]]=sum(i[key]>=threshold for i in group)
                brief.append(row)
    for name,table in [('slots',data),('missing',out),('missing_bounds',brief)]:save(d/(name+'.csv'),table)
    return brief
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    local=(here/FILE).is_file()
    root=(here if local else here.parent/'data/raw')
    out=here/'audit' if local else here.parent/'results/cranial/book'
    out.mkdir(exist_ok=True,parents=True)
    q=hidden(root/FILE,out)
    for x in q:
        if x['mode']=='label' and x['threshold']==65:print(x['n'],x['possible'],x['specimen'],x['pair'],float(x['best_pooled_MPa']))
