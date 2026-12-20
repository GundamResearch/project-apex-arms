"""Map all fresh, joint witnesses to their complete mechanical records."""
from new_contacts import *
from contact_panel import arms as moment_arms
from friction import solve as threshold,analytic,mu_from_sine
def read(f):
    h=get(f.with_suffix('.json'));assert h['sha']==sha(f) and h['book']==sha(HOLD/'protocol.json')
    with np.load(f) as z:return h,{k:z[k] for k in z.files}
def assemble(case,a,hs,data,tag,mode,pad):
    score=data[tag+'_levels'];l=data['entry']
    keep=score[l]==5
    index=np.flatnonzero(keep)
    if not len(index):return None
    alt=np.empty(len(score),int)
    alt[score==5]=np.arange((score==5).sum())
    y=data[tag+'_witness'][alt[l[index]]]
    v=data['query'][l[index]]
    e=data['labels'][index];ctx=data['context'][index]
    assert np.all(y[:,0]==5)
    # Recheck every crossing, including a subset of intermediate configurations.
    errors=[];ee=[]
    for j in range(0,len(v),256):
        piece=slice(j,j+256)
        u,b,piv,tilt=validate(v[piece],y[piece],mode,pad,DENSE)
        errors.append([u,b])
        ee.append(extra_checks(case,v[piece],y[piece],piv,tilt,e[piece],mode,DENSE))
    coords,normal,correction,f=geometry(case,v,y,e)
    o=e[:,0]//2-a
    s=np.exp(np.array([h['mass'] for h in hs])[o]/3)
    d=pd.DataFrame(dict(case=case,tag=tag,index=index,block=a,location=l[index],cell=e[:,0]//2,
             arm=e[:,0]%2,life=e[:,1],tick=e[:,2],guild=e[:,3],pose=e[:,4],
             jaw=ctx[:,2],hand=ctx[:,3],challenge=ctx[:,4],score=ctx[:,7],
             linear=s,radius=v[:,4],claw_adjust=correction))
    d[FIELDS_BODY]=np.vstack(ee)
    d['spacing']=(d.neck_gap>=.15)&(d.arm_neck>.15)&((d.arm_skull>0)|(d.arm_side>0))
    d['strict']=d.spacing&(d.upper_ray<=.037)&(d.lower_ray<=.037)&(d.open_ray<1.e-6)
    d['tight']=d.strict&(d.upper_ray<=.015)&(d.lower_ray<=.015)&(d.claw_adjust<=.035)
    d['id']=np.array([h['id'] for h in hs])[o];d['family']=np.array([h['family'] for h in hs])[o]
    # Use the same moment-arm implementation. Remove current contact multiplier,
    # then let it divide by one (the standard control). Posture ID and arm factor remain fixed.
    temp=d.copy()
    temp.hand/=np.array([h['contact'] for h in hs])[o]
    q=e.copy();q[:,0]=0
    joint,cap=moment_arms(temp,dict(posture=q,x=v,coords=coords))
    g=coords/v[:,4,None,None]
    z=dict(x=v,posture=e,guard=y,coordinates=g,inward=normal,caps=d[['jaw','hand','challenge']].to_numpy(),joint=joint,cap=cap)
    return d,z,np.max(errors,axis=0)
def count(hs,start,data,tag,case):
    e=data['labels'];t=data['tally']
    assert t[:,12].sum()==0.
    ok=data[tag+'_levels'][data['entry']]
    out=[]
    for j,h in enumerate(hs):
        for k in [0,1]:
            m=e[:,0]==2*(j+start)+k
            p=e[m]
            assert np.unique(p[:,1:3],axis=0).shape[0]==len(p)
            context=data['context'][m]
            raw=(context[:,2]+context[:,3])>=context[:,4]
            line=dict(id=h['id'],family=h['family'],cell=start+j,arm=k,case=case,tag=tag,lives=SAMPLE,
                 decisions=SAMPLE*24,intercept=int(t[j,4]),eligible=int(t[j,10]),grip=int(m.sum()),scalar=raw.sum())
            for i,c in enumerate(TIERS):line[c]=int((ok[m]>i).sum())
            if line['sweep']>line['grip'] or line['grip']>line['eligible']:raise ArithmeticError(line)
            out.append(line)
    return out
def run():
    old=perf_counter()
    rows=[];full=[];parts=[];stats=[];errors=[]
    for j,(case,a,hs,f) in enumerate(paths()):
        h,data=read(f);stats.append(h)
        for tag,mode,pad in SCENARIOS:
            if tag+'_levels' not in data:continue
            rows.extend(count(hs,a,data,tag,case))
            u=assemble(case,a,hs,data,tag,mode,pad)
            if u is None:continue
            df,z,r=u
            errors.append(r);full.append(df);parts.append(z)
        if j%5==0:print(j,case,a,sum(len(k) for k in full),round(perf_counter()-old,1),flush=True)
    t=pd.concat(full,ignore_index=True)
    z={k:np.concatenate([h[k] for h in parts]) for k in parts[0]}
    x,u=z['coordinates'],z['inward']
    ft=analytic(x,u);hs=threshold(x,u,3,39);jt=threshold(x,u,2,39)
    assert abs(jt.mean(1)-ft).max()<1.e-8
    levels=np.c_[mu_from_sine(ft),mu_from_sine(hs.mean(1))]
    z['threshold']=levels
    t['mu_jaw']=levels[:,0];t['mu_hands']=levels[:,1]
    t['scalar']=t.jaw+t.hand>=t.challenge
    t.to_csv(HOLD/'conditions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    df=pd.DataFrame(rows)
    assert len(t)==int(df.sweep.sum())
    df.to_csv(HOLD/'census.csv',index=False)
    size=dict(n=len(t),protocol=sha(HOLD/'protocol.json'),csv=sha(HOLD/'conditions.csv.gz'),census=sha(HOLD/'census.csv'),
       equality=float(abs(jt.mean(1)-ft).max()),geometric=np.max(errors,axis=0).tolist())
    for k in ['n','decisions','checks','holds','unique','seconds']:size['raw_'+k]=sum(q[k] for q in stats)
    checkpointer(HOLD/'feasible.npz',size,z)
    print(size)
    print(t.groupby(['case','tag','family']).agg(n=('arm','size'),safe=('strict','sum'),mu=('mu_hands','median')))
def current():
    p=HOLD/'feasible.npz';b=get(p.with_suffix('.json'))
    assert b['sha']==sha(p) and b['census']==sha(HOLD/'census.csv') and b['csv']==sha(HOLD/'conditions.csv.gz')
    with np.load(p) as z:return pd.read_csv(HOLD/'conditions.csv.gz'),{k:z[k] for k in z.files}
if __name__=='__main__':run()
