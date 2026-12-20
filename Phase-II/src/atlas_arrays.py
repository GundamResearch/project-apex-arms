"""Export only the already-simulated focal states for the directional atlas."""
from synthesis_tables import *
import gzip
A=RELEASE/'directions'
A.mkdir(exist_ok=True)
def get_input():
    src=PANEL/'branches'
    p=get(src/'plan.json'); raw0=raw('BK')
    g=get(RELEASE/'portraits/traits.json')
    names=g['genes']
    b=raw0[raw0.branch.eq('all')].copy()
    hist=[];evidence=[]
    for j,df in b.groupby('cell'):
        f=src/f'p{j//3:04d}.npz'
        meta=get(f.with_suffix('.json'));h=sha(f)
        assert h==meta['sha'] and j==meta['cells'][j%3]
        z=np.load(f);ids=128*(j%3)+np.arange(128)
        n=pd.DataFrame(z['adult'][ids],columns=p['columns']).filter(regex=r'^focal\.').rename(columns=lambda k:k.split('.',1)[1])
        assert np.array_equal(n.n,df['focal.n']) and np.array_equal(z['terminal'][ids].sum(1)[:,0],df.end)
        assert np.array_equal(df.rep.values,np.arange(128))
        t=n.loc[:,['n']+names+['kg_body','L','A','G','coverage','strong_arm']].copy()
        for k in names+['kg_body','L','A','G']:
            k0='focal.'+k
            if k0 in b.columns:np.testing.assert_allclose(t[k],df[k0],rtol=3.e-14,atol=1.e-11)
        t['absolute']=df.absolute.to_numpy()
        assert (t[t.n==0]==0).all().all()
        assert np.all(t.n[df.end.values>0]>0)
        keys=['cell','rep','seed','food','regime','guild','end']
        hist.append(pd.concat([df[keys].reset_index(drop=True),t],axis=1))
        evidence.append(dict(cell=j,filename=str(f.relative_to(ROOT).as_posix()),sha256=h,repetitions=128,offset=int(ids[0])))
    frame=pd.concat(hist,ignore_index=True)
    assert len(frame)==9216 and (frame.n>0).sum()==8994
    (A/'adults.csv.gz').write_bytes(gzip.compress(frame.to_csv(index=False,lineterminator='\n').encode('utf8'),mtime=0))
    (A/'traits.json').write_bytes((RELEASE/'portraits/traits.json').read_bytes())
    dump(A/'sources.csv',evidence)
    print('confirmed',len(evidence),'arrays',len(frame),'rows',frame.end.gt(0).sum(),'with recruits')
if __name__=='__main__':get_input()
