"""BB3. Age-bracketed, plate-following comparison to local proxy compilations."""
from seasonal import *
from shapely import contains_xy
def inventory():
    a=pd.read_excel(T/'na_veg1.xlsx').iloc[:331]
    g=pd.read_excel(T/'grass.xlsx',sheet_name=1,header=4)
    b=pd.read_csv(T/'biome_Dataset_S1.csv')
    a0=pd.DataFrame(dict(src='veg',source_row=a.index+2,x=a.iloc[:,0],y=a.iloc[:,1],
       older=a.iloc[:,2],younger=a.iloc[:,3],age=(a.iloc[:,2]+a.iloc[:,3])/2,
       open=(a.iloc[:,4]=='Open').astype(int),author=a.iloc[:,5],study=a.iloc[:,6].str.strip()))
    g0=pd.DataFrame(dict(src='grass',source_row=g.index+6,x=g.iloc[:,3],y=g.iloc[:,2],older=g.iloc[:,6].fillna(g.iloc[:,4]),
       younger=g.iloc[:,5].fillna(g.iloc[:,4]),age=g.iloc[:,4],pct_open=g.iloc[:,8],author=g.iloc[:,0],study=g.iloc[:,0]))
    b0=pd.DataFrame(dict(src='biome',source_row=b.index+2,x=b.lon,y=b.lat,older=b.time_start,younger=b.time_end,
       age=(b.time_start+b.time_end)/2,expected=b.expected,proxy=b.lithology,published=b['HadCM3L-C']))
    q=pd.concat([a0,g0,b0],ignore_index=True)
    q.insert(0,'id',np.arange(len(q)))
    q['family']=q.author.str.split('[ ,]').str[0]
    for n in ('x','y'):q[n]=q[n].astype(float)
    q['reversed']=q.older<q.younger
    q['min_age']=q[['older','younger','age']].min(axis=1)
    q['max_age']=q[['older','younger','age']].max(axis=1)
    q['tile']=np.floor(q.x/10).astype(int).astype(str)+'/'+np.floor(q.y/10).astype(int).astype(str)
    return q
def attach(q):
    X=q.x.to_numpy();Y=q.y.to_numpy()
    a=[[] for i in range(len(q))]
    for i,xc,o,e,s in polygons():
        inside=contains_xy(s,X+360*np.rint((xc-X)/360),Y)
        for k in np.flatnonzero(inside):a[k].append((i,o,e))
    return a
def expand(q):
    ts=times()
    points={};rows=[];members=attach(q)
    for r in q.itertuples():
        vals=sorted({r.min_age,r.age,r.max_age,*ts[(ts>=r.min_age)&(ts<=r.max_age)]})
        for t in vals:
            if t==r.age:tag='centre'
            elif t==r.min_age:tag='young'
            elif t==r.max_age:tag='old'
            else:tag='inside'
            i=np.clip(np.searchsorted(ts,t),1,len(ts)-1);z0,z1=ts[i-1:i+1]
            u=np.clip((t-z0)/(z1-z0),0.,1.)
            ii=i-1+int(u>.5)
            sel={p for p,older,younger in members[r.id] if older>=t>=younger}
            a=dict(id=r.id,src=r.src,when=tag,curr=t,snap=ts[ii],nearest_idx=ii,old_w=u,hi=i,
                   nplate=len(sel),edge_age=not ts[0]<=t<=ts[-1])
            rows.append(a)
            if len(sel)!=1:
                a['flag']='ambiguous' if sel else 'unassigned';continue
            p=next(iter(sel));a['plate']=p
            a['flag']='ok'
            for j in range(i-1,i+1):
                if (j==i and u==0.) or (j==i-1 and u==1.):continue
                if not any(pid==p and start>=ts[j]>=end for pid,start,end in members[r.id]):
                    a['flag']='outside_plate';continue
                if (j,r.id,p) in points:continue
                try:x,y=locate(r.x,r.y,p,ts[j])
                except (ValueError,KeyError,AssertionError):
                    a['flag']='unresolved_rotation';continue
                points[(j,r.id,p)]=(x,y)
    return rows,points
def lookup(points):
    d={}
    with h5py.File(HAD,'r') as f:
        for j,t in enumerate(times()):
            ix=[k for k in points if k[0]==j]
            if not ix:continue
            x,y,c,a,b=extract(f,j)
            good=(c>0)&(c<6)&np.isfinite(a).all(2)&np.isfinite(b).all(2)
            U=sphere(x[good],y[good]);Y=np.array([points[k] for k in ix])
            z=sphere(*Y.T)
            dist,ii=cKDTree(U).query(z,4);dist=km(dist)
            _,centre=cKDTree(sphere(x.ravel(),y.ravel())).query(z)
            local=c.ravel()[centre]
            w=1/np.maximum(dist,5);w[dist>150]=0
            w/=np.maximum(w.sum(1,keepdims=True),1e-12)
            temps=np.sum(a[good][ii]*w[...,None],1)
            prec=np.sum(b[good][ii]*w[...,None],1)
            for n,key in enumerate(ix):
                d[key]=(Y[n],dist[n,0],int(c[good][ii[n,0]]),int(local[n]),temps[n],prec[n])
    return d
def run():
    q=inventory()
    rows,points=expand(q)
    d=lookup(points);vec=[];idx=[]
    names='-ABCDE'
    for k,r in enumerate(rows):
        if r['flag']!='ok':continue
        i=r['hi'];w=r['old_w'];p=r['plate'];h=r['id']
        pt,dist,cl,co,_,_=d[r['nearest_idx'],h,p]
        r.update(px=pt[0],py=pt[1],nearest_km=dist,central_marine=not (0<co<=5),local_class=names[cl])
        if r['src']=='biome':
            r['matches']=int(r['local_class'] in q.iloc[h].expected) if dist<=150 else np.nan
        lo=d[i-1,h,p] if w<1 else d[i,h,p]
        hi=d[i,h,p] if w>0 else lo
        r['farther_km']=max(lo[1],hi[1])
        if r['farther_km']>150:r['flag']='no_local_land';continue
        vec.append(np.array(lo[-2:])*(1-w)+np.array(hi[-2:])*w);idx.append(k)
    a,b=np.stack(vec,1)
    u=pd.DataFrame(metrics(a,b),index=idx)
    u['growing']=np.maximum(a-5.,0.).mean(1)
    a0=pd.concat([pd.DataFrame(rows),u],axis=1)
    a0.to_csv(E/'site_intervals.csv',index=False)
    k=a0[a0.when=='centre'].drop(columns=['src','when'])
    main=q.merge(k,on='id',how='left',validate='one_to_one')
    z=a0[a0.flag=='ok'].groupby('id').agg(valid_points=('curr','count'),n_classes=('local_class','nunique'),
        temp_min=('mat_C','min'),temp_max=('mat_C','max'),match_min=('matches','min'),match_max=('matches','max'))
    main=main.merge(z,on='id',how='left',validate='one_to_one')
    main.to_csv(E/'sites.csv',index=False)
    print(pd.crosstab(main.src,main.flag));v=main.query('flag=="ok"')
    print(v.groupby('src')[['reversed','central_marine','edge_age','nearest_km','valid_points','matches']].mean())
    print(pd.crosstab(v.published,v.matches))
    print('S1',v.query('src=="biome"').groupby('expected')[['matches','match_min','match_max']].mean())
    print(pd.crosstab(v.src,v.n_classes))
if __name__=='__main__':run()