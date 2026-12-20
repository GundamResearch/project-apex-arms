"""BU. Compare to a completely fixed expressed phenotype, actual alleles and independent backward paths."""
from drop_edges import *
def pairs_one(x,edges,k):
    ids=np.flatnonzero(edges[-1]>>31)
    n=len(ids);sq=[];distinct=[]
    for step in range(len(edges),-1,-1):
        count=np.bincount(ids,minlength=512)
        sq.append((count*count).sum())
        distinct.append(sum(count>0))
        if step:
            a=edges[step-1,ids];assert (a>>31).all()
            ids=np.where((a>>(18+k))&1,a&511,(a>>9)&511).astype(int)
    return sq[::-1],distinct[::-1]
def same_world(s,r,n,d):
    # Producing different genomic values can alter snapshots, but never the actual
    # ecosystem in the passive control, when compared with fixed genes at baseline.
    note=[]
    for sim in (s,Tracer(device=s.device)):
        initialize_bu(sim,r,n,start=396,frozen=r['rule']=='passive' and sim is not s)
        tx=np.arange(d+1)
        a=sim.run(tx,d+1,True)
        h=a['snapshot']
        keep=np.ones(h.shape[-1],dtype=bool)
        if r['rule']=='passive':
            for t in TRAITS:keep[FIELDS['focal.'+t]]=False;keep[FIELDS['focal.sq_'+t]]=False
            for t in ('L','A','J','G','strong_arm','short_arm'):keep[FIELDS['focal.'+t]]=False
            temp=a['genes'][:,:,:64]
            for k in LOCI:temp[...,k]=0.
        note.append(dict(qc=a['qc'],snapshot=h[...,keep],terminal=a['terminal'],genes=a['genes']))
    for key in note[0]:np.testing.assert_array_equal(note[0][key],note[1][key],err_msg=key)
def run():
    names=[(0,'plains','native','active'),(2,'two','isolated','passive'),(1,'eight','native','uniform'),(5,'many','native','passive')]
    base=[];rows=[];n=6
    for dev in (True,False):
        s=Descent(dev)
        for j,(b,o,m,r) in enumerate(names):
            v=next(v for v in info_bu(b) if (v['origin'],v['geo'],v['rule'])==(o,m,r))
            d=12+3*j
            same_world(s,v,n,d)
            out,meta=get_bu(s,v,n,start=612,depth=d,examples=True)
            wide=0.
            if dev:base.append(out)
            else:
                for k in ('example','home','squares','distinct','fate','terminal'):np.testing.assert_array_equal(base[j][k],out[k])
                for k in ('marks','transmission','endpoint','initial','adult'):
                    np.testing.assert_allclose(base[j][k],out[k],atol=1.e-9,rtol=1.e-11)
                    if k=='marks':wide=abs(base[j][k]-out[k]).max()
            for w in range(out['example'].shape[1]):
                for a in range(8):
                    q,t=pairs_one(None,out['example'][:,w],a)
                    np.testing.assert_array_equal(q,out['squares'][w,:,a])
                    np.testing.assert_array_equal(t,out['distinct'][w,:,a])
            row=v|dict(device=dev,genotype=max(meta['autopsy']['errors']),marker=float(wide),n=n,updates=d+1,
                controls=n*(d+1),backward=out['example'].shape[1]*8,passive_matching=r=='passive')
            print(row,flush=True);rows.append(row)
    put(BUDIR/'qa.json',rows)
if __name__=='__main__':run()
