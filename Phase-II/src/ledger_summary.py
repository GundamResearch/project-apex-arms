"""BH. Preserve design-cell diagnostics and within-survivor statistics."""
from ledger_stress import *
def score(dest=L):
    rows=[];counts=[]
    for i in range(0,len(DESIGN),CELLS):
        f=dest/f's{i:03d}.npz'
        h=get(f.with_suffix('.json'));assert h['sha']==sha(f)
        counts.append(h)
        with np.load(f) as g:
            q=g['records'][-1];p=g['terminal'].sum(axis=1);bound=g['bound'];r=g['resource'];n=g['occ']
        for j in range(CELLS):
            m=dict(zip(PARAMS,DESIGN[i+j]))
            for u in range(REP):
                k=j*REP+u
                d=dict(i=i+j,rep=u,**m,finalF=p[k,0],finalR=p[k,1],finalA=p[k,2],finalB=p[k,3],
                    nF=q[k,0],edge=bound[k,0] if p[k,0] else np.nan,m_high=bound[k,1] if p[k,0] else np.nan,avg_log=bound[k,2] if p[k,0] else np.nan,
                    intake=r[k,0],harm=r[k,1],kills=r[k,2],range_last=int(n[-1,k,0]),peak=int(n[:,k,0].max()),alive_intervals=int(np.sum(n[:,k,0]>0)))
                for name in ('kg_body','L','A','G','J','coverage','learn','retain','held','kill','carrion','fitness','fresh','shared','neural','extra_cost'):
                    d[name]=q[k,FIELDS['focal.'+name]]/q[k,0] if q[k,0] else np.nan
                rows.append(d)
    d=pd.DataFrame(rows)
    d['extinct']=(d.finalF==0).astype(int);d['last_spending']=d.shared/(d.shared+d.fresh)
    d.to_csv(dest/'rows.csv.gz',index=False,compression=dict(method='gzip',compresslevel=4,mtime=0))
    cells=d.groupby('i').mean(numeric_only=True).reset_index()
    cells.to_csv(dest/'cells.csv',index=False)
    keep=['finalF','extinct','kg_body','L','A','J','G','learn','retain','edge','carrion','last_spending']
    print(d.query('random_parent==0').groupby(['meal','excess'])[keep].mean().round(3).to_string())
    print('total',len(d),'steps',sum(v['epochs']*v['n'] for v in counts),'counts',np.sum([c['breeders'] for c in counts],0),'error',np.max([c['max_err'] for c in counts],0))
if __name__=='__main__':score()