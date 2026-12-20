"""BS3. Resolve six numerically flagged comparisons without overwriting raw scores."""
from new_polygons import *
from new_scores import readfits,group_count,report
def settle():
    p=pd.read_csv(DIRECTORY/'polygons.csv.gz').query("tier=='exception'").reset_index(drop=True)
    d,z=current()
    for i,h in p[p.verified==0].iterrows():
        a=h.to_dict()
        for size in (4096,8192):
            a=attempt(z,(h.primal,h.dual),h['index'],h.task,size)
            if a['verified']:break
        for k,v in a.items():p.loc[i,k]=v
    assert (p.verified!=0).all() and p.residual.max()<1.e-6 and p.violation.max()<1.e-6
    p.to_csv(DIRECTORY/'resolutions.csv',index=False)
    print(p[['index','task','edges','lower','upper','verified']].to_string(index=False,float_format=lambda z:f'{z:.10f}'))
    b=readfits()
    count=0
    for i,key in enumerate(STUDY):count+=b[key+'_miss'].sum()
    assert count==len(p)
    for i,k in p.iterrows():
        ix=int(k['index']);task=k.task
        assert b.loc[ix,task+'_miss']
        b.loc[ix,task]=bool(k.verified==1)
        b.loc[ix,task+'_miss']=False
    for k in ('axial','rise','side','dive','reverse'):
        assert not ((~b[k+'_full'])&b[k+'_jaw']).any()
        b[k+'_extra']=b[k+'_full']&~b[k+'_jaw']
    records=group_count(b)
    records.to_csv(DIRECTORY/'finalCounts.csv',index=False)
    table=report(records);table.to_csv(DIRECTORY/'finalResults.csv',index=False)
    raw=pd.read_csv(DIRECTORY/'results.csv')
    u=raw[(raw.initial!=table.initial)|(raw.expanded!=table.expanded)]
    u.to_csv(DIRECTORY/'impacted.csv',index=False)
    print(len(u),u.key.unique())
if __name__=='__main__':settle()
