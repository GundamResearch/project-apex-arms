"""Check support diagnostics via independent binning of raw contact points and saved momentum increments."""
from world_cases import *
def main():
    out=RES/'footprint';total=[];stats=readtab(out/'bounds.csv')
    hist=readtab(out/'runs.csv')
    assert len(hist)==32 and len(stats)==32*4*3 and len(set(a['id'] for a in hist))==32
    u=np.array([[math.cos(math.pi*i/16),math.sin(math.pi*i/16)] for i in range(32)])
    for a in hist:
        ident=a['id'];folder=out/'trials'/ident;pre=RES/'world/hinge'/ident
        r=readj(pre/'audit.json')
        assert a['tick']==r['sha256_tick'] and a['aux']==r['sha256_aux'] and a['archive']==sha(folder/'patch.npz')
        with np.load(folder/'patch.npz') as z:t=z['tick'];x=z['position'];f=z['force']
        assert r['points']==len(t) and len(t)==len(x)==len(f)
        with np.load(folder/'limits.npz') as z:g=dict(z)
        with np.load(pre/'impulses.npz') as z:w=dict(z)
        alpha=.85*(math.sqrt(2.) if a['contact']=='box' else 1.)
        # Regroup independently by direct index searches, without intermediate 5 ms limits.
        # For nested coarser windows the tightest directional supports of all 5 ms bins are equivalent.
        allE=[];allW=[];largest=0.;nwindows=0
        for ms in (5,25,50,100):
            k='w%d_'%ms;indices=g[k+'index'];ii=ms//5
            first=indices*ii+1
            last=first+ii
            step=ms*10
            left=np.searchsorted(t,2+step*indices)
            right=np.searchsorted(t,2+step*(indices+1))
            assert np.all(right>left)
            # Compare all 32 projections on every retained 5 ms interval and a strided subset of larger windows.
            idx=np.arange(len(left)) if ms==5 else np.unique(np.r_[np.arange(0,len(left),11),len(left)-1])
            sizehist=[];A=np.zeros_like(g[k+'bound'][idx])
            # Vectorized segmented max with disjoint gaps explicitly included.
            pos,back=np.unique(np.concatenate([left[idx],right[idx]]),return_inverse=True)
            position=back[:len(idx)]
            for block in range(0,32,8):
                axes=u[block:block+8]
                val=x[:,0,None]*axes[None,:,0]+x[:,1,None]*axes[None,:,1]+alpha*abs(x[:,2,None])
                end=pos[pos<len(x)]
                A[:,block:block+8]=np.maximum.reduceat(val,end,axis=0)[position]
            allE.append(near(A,g[k+'bound'][idx],5.e-11))
            # Individual point forces and moments, summed by tick boundaries.
            def diff(series,left,right):
                base=np.zeros((len(series)+1,series.shape[1]),dtype=np.float64)
                base[1:]=np.cumsum(series,axis=0,dtype=np.float64)
                return base[right]-base[left]
            ground=diff(np.column_stack([f[:,2],np.cross(x,f)]),left,right)*.0001
            expected=w['P'][last,2]-w['P'][first,2]+ms*.001*7206.495718438044*9.81
            allW.append(near(expected,ground[:,0],5.e-6))
            near(ground[:,0],g[k+'normal'],5.e-6)
            ideal=(w['H'][last]-w['H'][first])[:,:2]-diff(w['integrated'][:,6:8],first,last)
            remove=ground[:,1:3]+diff(w['extra'][:,3:5],first,last)
            xy=np.stack([ground[:,1:3],remove,ideal],1)[:,:,::-1]*[-1,1]/ground[:,0,None,None]
            allE.append(near(xy,g[k+'xy'],3e-6))
            lateral=np.maximum(xy[:,:,1]-g[k+'bound'][:,None,8],-xy[:,:,1]-g[k+'bound'][:,None,24])
            near(lateral,g[k+'lateral'],3e-6)
            signed=(np.einsum('nmi,ki->nmk',xy,u)-g[k+'bound'][:,None,:]).max(2)
            allE.append(near(signed,g[k+'gap'],3e-6))
            largest=max(largest,signed[:,0].max())
            ref=[h for h in stats if h['key']==a['key'] and h['control']==a['control'] and h['contact']==a['contact'] and int(h['ms'])==ms]
            assert len(ref)==3
            for i,h in enumerate(ref):
                assert h['model']==['ground','replace','internal'][i] and len(signed)==int(h['n'])
                e=signed[:,i]
                assert int(h['outside'])==int((e>.001).sum())
                near(float(h['weighted']),np.average(e>.001,weights=ground[:,0]))
                near(float(h['p50']),np.mean(e>.05))
                near(float(h['p10']),np.mean(e>.01))
                near(float(h['lat']),np.mean(lateral[:,i]>.001))
            nwindows+=len(signed)
        total.append(dict(id=ident,n=nwindows,points=len(t),largest_control=largest,distance_err=max(allE),force_err=max(allW)))
        print(ident,nwindows,flush=True)
    assert max(a['largest_control'] for a in total)<.001
    checks=dict(n=len(total),windows=sum(a['n'] for a in total),points=sum(a['points'] for a in total),max_m=max(a['distance_err'] for a in total),
       max_Ns=max(a['force_err'] for a in total),control=max(a['largest_control'] for a in total))
    assert checks['windows']==readj(out/'summary.json')['windows']
    table(LOG/'footprint_check.csv',total);writej(LOG/'footprint_check.json',checks);print(checks)
if __name__=='__main__':main()
