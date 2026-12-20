"""BM3. Critical levels on the integer degree PALEOMAP grids.
Compare a max–min search with sparse connected components at strict thresholds.
"""
from palaeo import *
from scipy.sparse.csgraph import connected_components
import heapq
LEVELS=[-80.,-40.,-20.,-.01,0.,.01,20.,40.,80.]
def geometry(age,sector):
    x,y,v,area=mapgrid()
    z=dem(age)
    band=(y>=5)&(y<=83)
    if sector=='Arctic':band&=(y>=45)&(abs(x)>=100)
    # keep all cells of the northern hemisphere but remove the seam for the Atlantic comparison
    wrap=sector!='Atlantic'
    a,b=positions(age)[5:7]
    r,c=z.shape
    def near(q):
        lo,la=q
        return int((round(la)+90)*c+(round(lo)+180))
    g,h=near(a),near(b)
    assert band.flat[g] and band.flat[h] and min(z.flat[g],z.flat[h])>40.
    return z,band,wrap,g,h
def highpath(z,band,wrap,g,h):
    r,c=z.shape
    valid=band.ravel();v=z.ravel()
    score=np.full_like(v,-np.inf)
    q=[(-v[g],g)];score[g]=v[g]
    while q:
        a,i=heapq.heappop(q);a=-a
        if i==h:return a
        if score[i]>a:continue
        col=i%c
        for t in [i+c,i-c,i+1 if col<c-1 else (i-c+1 if wrap else i),i-1 if col else (i+c-1 if wrap else i)]:
            if valid[t]:
                y=min(a,v[t])
                if y>score[t]:
                    score[t]=y;heapq.heappush(q,(-y,t))
    raise ValueError
def matrix(z,band,wrap,wet,g,h,penalty=False):
    valid=band&wet
    count=z.size
    ids=np.arange(count).reshape(z.shape)
    right=valid&np.roll(valid,1,axis=1)
    if not wrap:right[:,0]=False
    a,b=[np.r_[m[right],n[valid&np.roll(valid,1,axis=0)]] for m,n in
          [(ids,ids),(np.roll(ids,1,axis=1),np.roll(ids,1,axis=0))]]
    if penalty is False:
        weights=np.ones(a.size)
        graph=csr_matrix((weights,(a,b)),shape=(count,count))
        _,tags=connected_components(graph,directed=False)
        return tags[g]==tags[h]
    p=mapgrid()[2].reshape(-1,3)
    basic=distance(p[a],p[b])
    # Each visit to a critical vertex costs 1e8 km, more than any simple path.
    a,b=np.r_[a,b],np.r_[b,a]
    weights=np.r_[basic,basic]+(z.ravel()[b]==penalty)*1.e8
    graph=csr_matrix((weights,(a,b)),shape=(count,count))
    d,prev=dijkstra(graph,indices=g,return_predecessors=True)
    if not np.isfinite(d[h]):return np.nan,[]
    path=[h]
    while path[-1]!=g:
        path.append(int(prev[path[-1]]));assert path[-1]>=0
    path=path[::-1]
    length=float(np.sum(distance(p[path[:-1]],p[path[1:]])))
    assert np.all(valid.ravel()[path])
    assert abs(d[h]-length-1.e8*sum(z.ravel()[path]==penalty))<1.e-3
    return length,path
def run():
    body=[];traces=[];sweep=[]
    x,y,_,_=mapgrid()
    old=pd.read_csv(E/'routes.csv').query("neighbours==4 and a=='Alaska' and b=='Siberia'")
    for u in AGES:
        for sector in ['global','Arctic','Atlantic']:
            z,b,w,g,h=geometry(u,sector)
            k=highpath(z,b,w,g,h)
            assert matrix(z,b,w,z>=k,g,h) and not matrix(z,b,w,z>k,g,h)
            length,route=matrix(z,b,w,z>=k,g,h,k)
            regular,j=matrix(z,b,w,z>0.,g,h,np.inf)
            assert bool(j)==bool(k>0)
            for r,path in [('threshold',route),('native',j)]:
                for i,t in enumerate(path):
                    traces.append(dict(age=int(u),sector=sector,route=r,sequence=i,lon=x.flat[t],lat=y.flat[t],z=z.flat[t],weak=int(z.flat[t]==k)))
            row=dict(age=int(u),sector=sector,critical=k,weakest_count=int(np.sum(z.ravel()[route]==k)),threshold_km=length,native_km=regular,
                landstrict=int(k>0),landzero=int(k>=0),alaska=z.flat[g],siberia=z.flat[h],start=g,end=h,n0=np.sum(b&(z==0.)),
                in40=np.sum(b&(abs(z)<40)&(z!=0.)))
            for l in LEVELS:
                entry=matrix(z,b,w,z>l,g,h)
                assert entry==(k>l)
                sweep.append(dict(age=int(u),sector=sector,level=l,link=int(entry)))
                if l in (-40.,0.,40.) and sector=='global':
                    a=old[(old.age==u)&(old.shore==l)].iloc[0]
                    assert a.passable==int(entry)
                    if l==0. and entry:np.testing.assert_allclose(a.path_km,regular,atol=1.e-6)
            body.append(row)
    states=pd.DataFrame(body)
    states.to_csv(E/'gateway.csv',index=False)
    pd.DataFrame(traces).to_csv(E/'gateway_paths.csv',index=False)
    u=pd.DataFrame(sweep)
    u.to_csv(E/'gateway_sweep.csv',index=False)
    print(states.pivot(index='age',columns='sector',values='critical').to_string())
    print(u.groupby(['level','sector']).link.sum().unstack().to_string())
if __name__=='__main__':run()
