"""Archive numerical microdata for the completed contact and skull sensitivity studies."""
from archive_evidence import recorded,SRC,OUT,ROOT,sha,get,dump,np,pd,Path
from synthesis_tables import SUP
DYN=OUT/'cranial/evolution'
S=OUT/'release/contact'
def write(key,rows):
    pd.concat(rows,ignore_index=True).to_csv(S/(key+'.csv.gz'),index=False,lineterminator='\n',compression={'method':'gzip','mtime':0})
def raw():
    S.mkdir(parents=True,exist_ok=True)
    rows=[]
    for f in sorted((DYN/'response').glob('*/plan.json')):
        p=get(f);folders=p['key']
        for j in range(0,p['trials'],p['width']):
            r=f.parent/f'k{j:04d}_-1.npz'
            with recorded(r,sha(f)) as (z,h):
                seeds=p['seed']+p['pre_add'][0]+j+np.arange(p['width'])
                assert np.array_equal(z['seed'],seeds)
                counts=z['donor_final'].sum(1)[:,0]
                assert np.array_equal(counts,z['donor'][:,-1,0])
                assert np.sum(counts>0)==h['last']
                rows.append(pd.DataFrame(dict(block=p['block'],name=folders.rsplit('_',2)[0],eighths=p['numerator'],code=p['code'],seed=seeds,last=counts)))
    assert sum(map(len,rows))==110592
    write('response',rows)
    samples=[]
    for tag in ['square','blind','linear','mixed','affine','cube']:
        d=DYN/'core'/(tag+'_median');f=d/'plan.json';p=get(f)
        for j in range(0,2048,512):
            with recorded(d/f'k{j:04d}_-1.npz',sha(f)) as (z,h):
                seeds=z['seed'];col=p['log_fields']
                assert (seeds[2]==np.arange(j,j+512)+p['seed']).all()
                assert (seeds[0]==seeds[2]+p['pre_add'][0]).all()
                start=z['donor_counts'].sum(1)[:,0]
                assert np.array_equal(start>=6,z['eligible'])
                last=z['donor_final'].sum(1)[:,0];a=z['natural'][:,-1,:]
                adult=a[:,col.index('focal.n')]
                assert (adult==z['donor'][:,-2,0]).all()
                q=dict(panel=d.name,seed=seeds[2],donor_seed=seeds[0],resident_seed=seeds[1],available=start,
                       last=last,exposed=adult)
                for k in ('head','arm','mass','learn','L','kg_body'):
                    q[k]=a[:,col.index('focal.'+k)]
            for k in range(32):
                with recorded(d/f'k{j:04d}_{k:02d}.npz',sha(f)) as (z,h):
                    assert np.array_equal(z['seed'],seeds[2])
                    assert (z['count'][:,0,0]==(6 if k==0 else 6*(start>=6))).all()
                    q['m'+str(k)]=z['count'][:,-1,0]
            samples.append(pd.DataFrame(q))
    assert sum(map(len,samples))==12288
    write('skull',samples)
    dump(S/'provenance.csv',list(SRC.values()))
    data=[]
    for f in ['paths','switch','shapley','paired']:
        a=pd.read_csv((DYN/'response' if f in ('paths','switch') else OUT/'release/head')/(f+'.csv'))
        if f=='paths':a=a.query("variable=='focal.terminal'")
        if f=='shapley':a=a.query("measure=='present'")
        for row in a.to_dict('records'):
            data.append(dict(kind=f,context=str(row.get('panel',row.get('eighths'))),effect=row.get('test',row.get('measure')),
                   **{k:row[k] for k in ['n','estimate','mcse','low','high','family']}))
    assert len(data)==24+13+42+25
    dump(S/'estimates.csv',data)
    for d,k in [(DYN/'response','response'),(OUT/'release/head','skull')]:
        a=pd.read_csv(d/'natural.csv')[['panel','worlds','exposed','last','head','mass_kg','L']]
        a.to_csv(S/(k+'_natural.csv'),index=False,lineterminator='\n')
    dump(S/'checksums.csv',[dict(path=f.name,sha256=sha(f)) for f in sorted(S.iterdir()) if f.name!='checksums.csv' and f.is_file()])
    print('inputs',len(SRC),'tests',len(data))
if __name__=='__main__':raw()
