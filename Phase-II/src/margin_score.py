"""BW5. Check every reported continuous-search solution plus the BW2 solver warning."""
from object_margin import *
from fractions import Fraction
def rational_verify(tr,w,n,kg,limits,normal_max,mu):
    # Exact rational LP in the squeeze after rounding only the input geometry.
    # Unit inward (0,u,v), upward force fixed by equilibrium. Minimize effort.
    F=lambda x:Fraction.from_float(float(x))
    h=F(kg*G0/2.)
    u,v=F(n[1]),F(n[2])
    m=F(mu);c=F(normal_max)
    assert v+m*u>0
    lo=(u-m*v)*h/(v+m*u)
    hi=(u+m*v)*h/(v-m*u) if v>m*u else None
    lines=[(u/c,v*h/c)]
    for j in range(3):
        a=F(tr[j,1])/F(limits[j]);b=(F(tr[j,2])*h+F(w[j]))/F(limits[j])
        lines.extend([(a,b),(-a,-b),(0,abs(F(w[j])/F(limits[j])))])
    nodes=[lo] if hi is None else [lo,hi]
    for i,(a,b) in enumerate(lines):
        for l,t in lines[:i]:
            if a==l:continue
            x=(t-b)/(a-l)
            if x>=lo and (hi is None or x<=hi):nodes.append(x)
    effort,q=min((max(a*x+b for a,b in lines),x) for x in nodes)
    return dict(need=float(effort),squeeze=float(q),vertices=len(nodes),exact_num=str(effort.numerator),exact_den=str(effort.denominator))
def issue():
    f=pd.read_csv(BW2/'conic.csv.gz')
    v=f[f.solved!='Solved']
    pick=pd.read_csv(BW2/'selected.csv.gz')
    cases=pick[~pick.duplicated(FIELDS_KEY+['setting'])].merge(v,on=FIELDS_KEY+['setting'],validate='1:1')
    out=[]
    for r in cases.itertuples(index=False):
        b=next(q for q in shifts() if q.key==r.build)
        a=geometry(r.name)[1][r.pose]
        m,(tr,gr,half,n)=piece(a,b,r.shape,r.mass,r.vid,r.other,r.fraction,r.sine)
        t=condition(b,**CONDITIONS[r.setting])
        d=rational_verify(tr,gr@t[4:],n,r.mass,TO*t[2],t[1]*t[3],t[0])
        assert max(abs(d['need']-r.required),abs(1/d['need']-r.score))<1.e-8
        out.append(m|d|dict(tag=r.solved,setting=r.setting,name=r.name,build=r.build,required=r.required,inverse=r.score,
            gap=abs(d['need']-r.required),difference=abs(1/d['need']-r.score)))
    put(BW5/'warning.json',dict(warnings=out))
    return out
def audit():
    f=pd.read_csv(BW5/'search.csv')
    grid=list(cases());assert len(f)==len(grid)
    for k in grid[0]:np.testing.assert_array_equal(f[k].values,[v[k] for v in grid])
    rows=[];z=f[(f.score>0.)&~f.relax]
    for j,row in z.iterrows():
        b=Shift(step=row['step'])
        a=np.deg2rad([row.shoulder_deg,row.elbow_deg,row.wrist_deg])
        m,(tr,gr,half,n)=piece(a,b,'wide',120.,int(row.vertex),int(row.other),row.part,row.sine)
        w=gr@condition(b,kg=row.kg)[4:]
        d=rational_verify(tr,w,n,120.,TO,650.,row.mu)
        answer,F=conic_effort(tr,w,TO,row.mu,650.,half,n,120.,True)
        err=max(abs(d['need']-answer['required']),abs(1/d['need']-row.score))
        assert err<1.e-7
        tv=tr@F[0]+w
        rows.append(m|d|dict(row=j,shape='wide',step=row['step'],mu=row.mu,arm_kg=row.kg,name=row['name'],
             warning=answer['solved'],score=row.score,error=err,shoulder=tv[0],elbow=tv[1],wrist=tv[2],slope=n[2]/n[1]))
    z=pd.DataFrame(rows)
    frames=[postcheck(df,Shift(step=d)) for d,df in z.groupby('step')]
    t=pd.concat(frames,ignore_index=True)
    assert t.self.sum()==0 and abs(t.mesh_gap).max()<1.e-11 and t.axis_clear.min()>0.
    t.to_csv(BW5/'audit.csv',index=False)
    q=f.groupby(['step','name'],sort=False).score.agg(['min','max','median','count',lambda x:(x>0.).sum(),lambda x:(x>=1.).sum()])
    q.columns=['min','best','median','count','admitted','passed']
    q.to_csv(BW5/'scores.csv')
    return dict(count=len(z),max_error=t.error.max(),mesh=abs(t.mesh_gap).max(),thorax=t.axis_clear.min(),winners=t.warning.value_counts().to_dict())
if __name__=='__main__':
    t=perf_counter()
    print(issue())
    ans=audit()|dict(seconds=perf_counter()-t)
    put(BW5/'checks.json',ans)
    print(ans)
