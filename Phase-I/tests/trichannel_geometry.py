"""Independent CPU rasterization and full four-neighbour connectivity audit, no CUDA.
The fixed 91-cell board must leave the entire one-cell exterior margin unoccupied."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
from scipy.ndimage import label, binary_fill_holes
TC=RES/'trichannel'
def test_seed(seed):
    z=np.load(TC/f'candidates_{seed}.npz')
    g=z['genes'];idx=z['index'];v=z['output']
    # Independent mesh with an even wider exterior border. Occupied coordinates outside 45 must not exist.
    x,y=np.meshgrid(np.arange(-48,49),np.arange(-48,49))
    coords=np.stack([x,y],axis=-1).reshape(-1,2).astype('f8')
    counts=[];old_issue=0;edge=0;max_err=0.;gap=48
    for i,(b,ang,order,t,c,h,u1,u2) in enumerate(g):
        R=np.array([[np.cos(ang),np.sin(ang)],[-np.sin(ang),np.cos(ang)]])
        uv=coords@R
        u=uv[:,0]
        ax=np.abs(uv[:,0]/34);by=np.abs(uv[:,1]/(b*34))
        rad=(ax**(2+int(order))+by**(2+int(order)))
        shell=rad<=1.
        remove=(rad<(1.-t)**(2+int(order)))&(np.abs(u-u1)>c/2)&(np.abs(u-u2)>h/2)
        island=(shell&~remove).reshape(x.shape)
        a,n=label(island);m,r=label(~island)
        assert (n,r)==(1,4),(seed,idx[i],n,r)
        occupied=coords[island.ravel()]
        err=abs(np.array([len(occupied),*occupied.mean(0)])-v[i,:3]).max()
        assert err<1e-10,(seed,idx[i],err)
        max_err=max(max_err,err)
        border=45-int(abs(occupied).max())
        assert border>=1
        gap=min(gap,border)
        if border<=7:
            edge+=1
            small=island[10:-10,10:-10]
            if label(~small)[1]!=4 or int(abs(occupied).max())>38:old_issue+=1
        if seed==758881 and idx[i]==92387:
            assert label(~island[10:-10,10:-10])[1]==5
            assert r==4
    return dict(seed=seed,n=len(idx),min_empty_border=gap,old_board_boundary=edge,old_mismatches=old_issue,
       max_coordinate_error=max_err)
if __name__=='__main__':
    t=time.perf_counter()
    rows=[]
    for s in range(758881,758885):
        r=test_seed(s);rows.append(r);print(r,flush=True)
    table(TC/'connected.csv',rows)
    info=dict(n=sum(r['n'] for r in rows),min_border=min(r['min_empty_border'] for r in rows),
           max_error=max(r['max_coordinate_error'] for r in rows),seconds=time.perf_counter()-t)
    assert info['n']==readj(TC/'search.json')['eligible']
    writej(TC/'connectivity.json',info);checkpoint('tc_independent',**info);print(info)
