"""Exact witnesses for transfer among all optimal contiguous B-category encoders."""
from equal_codes import *
FACTORS=['rom','norm','mu','power','shape']
def opt(v,w,axis,batches):
    # Use integer lexicographic scalarization. Range of the second coordinate
    # is smaller than P, so differences of one in primary score are decisive.
    bound=int(batches)*21*29*6
    P=bound+1
    V=v.astype('i8')
    W=w.astype('i8')
    assert np.all(W>=0) and np.all(V>=0)
    assert W.max()<=batches*29 and V.max()<=450*29
    assert 450*3654*P+bound<2**62
    levels=[]
    for sign in [1,-1]:
        a=V*P+sign*W
        rows=list(exact(gain(a)))
        limits=[]
        for b,(cost,ends) in enumerate(rows[:21],1):
            allocation=rule(a,ends)
            train=int(check(V,allocation));test=int(check(W,allocation))
            assert 0<=test<=bound and cost==P*train+sign*test
            limits.append((train,test))
        levels.append(np.array(limits))
    high,low=levels
    np.testing.assert_array_equal(high[:,0],low[:,0])
    assert np.all(low[:,1]<=high[:,1])
    return high[:,0],low[:,1],high[:,1]
def audit(tr,te):
    # Brute force triangular interval lists with independent forward accumulation.
    n=len(tr)
    vals={}
    for i in range(n):
        for j in range(i+1,n+1):
            a=tr[i:j].sum(0);c=te[i:j].sum(0)
            m=a.max(-1)
            lo,hi=0,0
            for k in range(6):
                ok=c[k,a[k]==m[k]]
                lo+=ok.min();hi+=ok.max()
            vals[i,j]=np.array([m.sum(),lo,hi])
    rows=[]
    for b in (1,2,4):
        wall=[]
        for s in combinations(range(1,n),b-1):
            wall.append(sum(vals[p] for p in zip((0,*s),(*s,n))))
        r=np.stack(wall)
        w=r[r[:,0]==r[:,0].max()]
        rows.append((w[0,0],w[:,1].min(),w[:,2].max()))
    return np.array(rows)
def run():
    start=perf_counter()
    B,df,j=panel()
    cases=[('fixed',str(i),[j],[i]) for i in range(len(B))]
    cases.append(('pooled','all',[j],np.arange(len(B))))
    for k in FACTORS:
        for value in df[k].unique():
            cases.append((k,str(value),df.index[df[k]!=value],df.index[df[k]==value]))
    out=[]
    orig=pd.read_csv(Z/'transfer.csv')
    for axisi,axis in enumerate(['length','allocation']):
        V=B.sum(2 if axisi==0 else 1,dtype='i4')
        for name,id,a,b in cases:
            v=V[a].sum(0);w=V[b].sum(0)
            tr,low,high=opt(v,w,axis,len(b))
            if name=='pooled' or (name=='fixed' and id in ['0','202','224']) or (name!='fixed' and len(a)==360):
                np.testing.assert_array_equal(np.stack((tr,low,high),1)[[0,1,3]],audit(v,w))
            default=[]
            for k,(_,ends) in enumerate(list(exact(gain(v)))[:21]):
                d=rule(v,ends)
                assert check(v,d)==tr[k]
                target=int(check(w,d));default.append(target)
                assert low[k]<=target<=high[k]
            if name=='fixed':
                h=orig.loc[(orig.axis==axis)&(orig.condition==int(id))].sort_values('b')
                np.testing.assert_array_equal(h['count'].values,default)
            for k,val in enumerate(tr):
                out.append(dict(test=name,target=id,axis=axis,b=k+1,n_train=len(a),n_test=len(b),
                    train=int(val),low=int(low[k]),default=default[k],high=int(high[k])))
        print(axis,len(out),round(perf_counter()-start,2),flush=True)
    dump(Z/'tied_ranges.csv',out)
    t=pd.DataFrame(out)
    g=t[t.axis=='allocation'].merge(t[t.axis=='length'],on=['b','test','target','n_train','n_test'],suffixes=['_A','_L'])
    g['Dmin']=g.low_A-g.high_L
    g['Dmax']=g.high_A-g.low_L
    g['D']=g.default_A-g.default_L
    assert (g.Dmin<=g.D).all() and (g.D<=g.Dmax).all()
    g.to_csv(Z/'transfer_range.csv',index=False)
    rows=[]
    for (test,b),x in g.groupby(['test','b']):
        rows.append(dict(test=test,b=b,conditions=len(x),wins=int((x.D>0).sum()),loss=int((x.D<0).sum()),required_win=int((x.Dmin>0).sum()),
                     required_loss=int((x.Dmax<0).sum()),both=int(((x.Dmin<0)&(x.Dmax>0)).sum()),
                     minsum=int(x.Dmin.sum()),maxsum=int(x.Dmax.sum()),sum=int(x.D.sum()),range_low=x.Dmin.min(),range_high=x.Dmax.max()))
    dump(Z/'range_summary.csv',rows)
    print(pd.DataFrame(rows).query('b in [2,4,8,16,21] and test in ["fixed","pooled"]').to_string(index=False))
    print('finished',round(perf_counter()-start,2))
if __name__=='__main__':run()
