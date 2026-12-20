"""BP6 - direct, controlled differences and sensitivity to the rival's anatomy."""
from transfer_gate import *
from deploy_score import analyze
from world_score import *
from scipy.stats import binomtest
BIN=['F_persist','jointly_ratio','jointly_absolute_ratio','jointly_geo','assisted_ratio','arm_short']
PRIMARY=['jointly_ratio','F_persist','d_arm_selection','d_flex_selection']
def read_update(p):
    x,y=pack(p,True,('duration','transmission','initial','endpoint','decision'))
    err=analyze(x,y)
    d=emit(p,x,y)
    assert np.all(y['E_held'][d.use=='off']==0.)
    print(p.name,x['metrics'],err)
    return d,y
def primary():
    d,y=read_update(VALID)
    p=[]
    for target in PRIMARY:
        v=y[target]
        for t in (0,1):
            w=v[0]-v[4]
            if t:w=w-v[1]+v[5]
            mu=w.mean()
            se=w.std(ddof=1)/np.sqrt(len(w))
            q=tcritical(len(w))
            item=dict(measure=target,contrast=['ungated−medium','use interaction'][t],
                 mean=mu,se=se,low=mu-q*se,high=mu+q*se,n=len(w),critical=q)
            if not t and target in BIN:
                a,b=int(sum(w>0)),int(sum(w<0))
                item.update(gain=a,loss=b,exact=binomtest(a,a+b).pvalue if a+b else 1.)
            p.append(item)
    pd.DataFrame(p).to_csv(VALID/'contrasts.csv',index=False)
    print(pd.DataFrame(p).round(5).to_string(index=False))
def tcritical(n):return t.isf(.025/8,n-1)


def sensitivity():
    d,y=read_update(OTHER)
    key=[]
    # Never infer pairing from physical row order. All settings matter.
    labels=[x['label'] for x in get(OTHER/'plan.json')['cells']]
    def token(v):return tuple(sorted((k,z) for k,z in v.items() if k!='use'))
    off={token(v):j for j,v in enumerate(labels) if v['use']=='off'}
    assert 2*len(off)==len(d)
    for i,v in enumerate(labels):
        if v['use']!='on':continue
        ref=off.pop(token(v))
        a=d.iloc[i]
        assert a.use=='on' and d.iloc[ref].use=='off'
        a0,b0=[get(OTHER/f'p{j:04d}.json')['blocks'][0] for j in (i,ref)]
        assert a0['start']==b0['start'] and a0['end']==b0['end']
        for name in set(BIN+PRIMARY+'F_L F_A F_J F_G F_per24 F_head F_neck F_mass F_hind F_crown F_girth F_kg_body F_prefer F_persist_policy F_detour F_arm_use F_load_response F_use d_arc_selection d_grip_selection d_mass_selection joint_strong_contacts joint_absolute_arm joint_absolute_area'.split()):
            result=rowdiff(y[name][i],y[name][ref],y['F_persist'][i],y['F_persist'][ref])
            if name in BIN:
                u=y[name][i]-y[name][ref]
                j,k=int(sum(u>0)),int(sum(u<0))
                result.update(win=j,loss=k,exact=binomtest(j,j+k).pvalue if j+k else 1.)
            key.append(dict(cell=i,ref=ref,outcome=name,id=int(a.id),arm=a.arm,agency=a.agency,
                      focal=int(a['filter']),rival=int(a.rival))|result)
    assert not off
    tbl=pd.DataFrame(key).sort_values(['cell','outcome'])
    writegzip(tbl,OTHER/'differences.csv.gz')
    print(tbl.query("outcome=='jointly_ratio' & arm=='central'")[['id','focal','delta','mcse','marginal1','marginal0']].round(4).to_string(index=False))
if __name__=='__main__':primary();sensitivity()
