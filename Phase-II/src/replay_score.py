"""AS. Exact additive decomposition and descriptive errors over paired histories."""
from replay import *
from curvature_score import describe
def load():
    blocks=[];details=[]
    for i in range(0,settings()[0].n,UNIT):
        p=RE/f'as_{i:04d}.npz';j=get(p.with_suffix('.json'))
        assert sha(p)==j['sha']
        with np.load(p) as f:blocks.append(f['stats'])
        details.append(j)
    data=np.concatenate(blocks)
    y,cost,g=read(0)
    assert data.shape==(len(y),2,len(STEPS),37)
    assert np.array_equal(cost[:,:2,1]-np.array([60,0]),data[:,:,:,34].sum(2))
    audit=dict(bodies=int(sum(v['size'] for v in details)),replays=len(y)*2,max_record_error=max(v['record'] for v in details),
         max_body_error=max(v['body'] for v in details),max_path_error=max(v['closure'] for v in details),
         max_parent_error=data[:,:,:,35].max(),audited_states=int(data[:,:,:,36].sum()),evaluations=int(data[:,:,:,34].sum()))
    return data,y[:,:2],audit
def calculation(v,y,i,j):
    n=len(y);m=v[:,:,i+1:j+1].sum(2)
    def gap(x):return x[:,0]-x[:,1]
    A=y[:,:,j,6:9]-y[:,:,i,6:9]
    P=y[:,:,j,1:4]-y[:,:,i,1:4]
    D=m[:,:,:3];Z=m[:,:,27:30]
    S=m[:,:,3:27].reshape(n,2,8,3)
    both=np.stack([S[:,0,0],S[:,1,7]],axis=1)
    rule=(S[:,:,0]-S[:,:,7]).mean(1)
    state=gap(.5*(S[:,:,0]+S[:,:,7]))
    reach=.5*(S[:,:,0]-S[:,:,1]+S[:,:,6]-S[:,:,7])
    control=.5*(S[:,:,0]-S[:,:,6]+S[:,:,1]-S[:,:,7])
    neg=.25*sum(S[:,:,r+2]-S[:,:,r+6]+S[:,:,r]-S[:,:,r+4] for r in [0,1])
    pos=.25*sum(S[:,:,r+4]-S[:,:,r+6]+S[:,:,r]-S[:,:,r+2] for r in [0,1])
    err=max(np.max(abs(u)) for u in [A-D-both-Z,rule+state-gap(both),(reach+control).mean(1)-rule,neg+pos-control])
    assert err<2.e-10,err
    detail=dict(visible=gap(P),additive=gap(A),residual=gap(P-A),balance=gap(D),selection=gap(both),noise=gap(Z),
        rule=rule,state=state,control=control.mean(1),negative=neg.mean(1),nonnegative=pos.mean(1),reach=reach.mean(1),
        on_minus=S[:,0,0]-S[:,0,7],on_plus=S[:,1,0]-S[:,1,7],selection_minus=both[:,0],selection_plus=both[:,1],
        control_minus=control[:,0],control_plus=control[:,1],negative_minus=neg[:,0],negative_plus=neg[:,1])
    out=[]
    for index,key in enumerate(['x','h','z']):
        for term,h in detail.items():
            a=h[:,index]
            out.append(dict(start=STEPS[i],end=STEPS[j],n=n,axis=key,term=term,**describe(a),positive=int(sum(a>0))))
    sample=[]
    for k,name in enumerate(['minus','plus']):
        z=m[:,k];u=STEPS[j]-STEPS[i]
        sample.append(dict(start=STEPS[i],end=STEPS[j],arm=name,n=n,frequency=(z[:,30]/u).mean(),
             pooled=z[:,33].sum()/z[:,34].sum(),mean_V=(z[:,31]/u).mean(),mean_h=(z[:,32]/u).mean(),
             adults=int(z[:,34].sum()),patches=int(z[:,36].sum())))
    return out,sample,err
def report():
    v,y,check=load()
    rows=[];exposure=[];eps=0.
    k=STEPS.index(2240)
    for i,j in sorted({(0,j) for j in range(1,len(STEPS))}|{(j-1,j) for j in range(1,len(STEPS))}|{(k,len(STEPS)-1)}):
        z,x,e=calculation(v,y,i,j)
        eps=max(eps,e);rows.extend(z);exposure.extend(x)
    a=pd.DataFrame(rows);b=pd.DataFrame(exposure)
    a.to_csv(RE/'terms.csv',index=False);b.to_csv(RE/'exposure.csv',index=False)
    print(check)
    print(b[(b.start==2240)|((b.start==1)&(b.end>=2240))].to_string(index=False))
    u=a[(a.start==1)&(a.end==4480)].pivot(index='term',columns='axis',values='mean')
    print(u.round(6).to_string())
    def questions(t):
        return bool(all(abs(t.loc['control',k])>abs(t.loc['reach',k]) and t.loc['negative',k]>abs(t.loc['nonnegative',k]) for k in ['x','h']))
    q=dict(check,closure=eps,AS1=bool(eps<2.e-10 and check['max_body_error']<1.e-11),
        AS2=bool(u.loc['rule','x']>2*abs(u.loc['visible','x']) and u.loc['state','x']<0.),AS3=questions(u))
    for name,l,r in [('early',1,2240),('late',2240,4480)]:
        t=a[(a.start==l)&(a.end==r)].pivot(index='term',columns='axis',values='mean')
        q['AS3_'+name]=questions(t)
        print(name,t.loc[['rule','state','reach','control','negative','nonnegative']].round(6).to_string())
    if (DEST/'contrasts.csv').exists():
        t=pd.read_csv(DEST/'contrasts.csv',dtype={'mask':str})
        t=t[(t.step==4480)&(t.family=='mask')].set_index('mask')
        q['AS4']=bool(abs(t.loc['101','gap'])<.5*abs(u.loc['visible','x'])<=abs(t.loc['110','gap']))
    put(RE/'status.json',q)
    print(q)
if __name__=='__main__':report()
