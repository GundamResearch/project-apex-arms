"""CP1j. Fixed λ=0 mechanics-specific memory rule on the reserved azimuths.
Compare recomputing the cue table with transporting the original table, unchanged.
"""
import sys
from small_memory import *
from fine_choices import FP
from shortcode import Messages
DEST=SM/'angles'
def masks(a):
    v=a[2,0,1,2,:,:,1,:]
    z=np.stack([np.sum(v[:,:,c:c+5]*np.array([1,2,4,8,16]),axis=2) for c in range(6)],axis=1)
    return z.astype('u1')
def entry(phi):
    d=FP/phi;file=d/'panel.npz'
    assert sha(file)==get(d/'metrics.json')['sha']
    with np.load(file) as z:m=masks(z['feasible'])
    return m
def run(full=False):
    old=masks(tables()[1])
    assert np.array_equal(old,np.array([actions(j) for j in range(165)]))
    targets=[];rows=[]
    if not full:
        targets=[('base',old,old)]
        for name in ('angle290','angle350'):
            new=entry(name)
            targets.extend([(name+'_prior',new,new),(name+'_fixed',old,new)])
        new=entry('check320')
        assert np.array_equal(old,new[...,::4])
        targets.append(('fine_tilt',new,new))
    else:
        new=entry('angle320')
        targets.append(('fine_all',new,new))
        np.testing.assert_array_equal(new.reshape(21,29,6,-1)[::2,::2].reshape(165,6,41),entry('check320'))
    for k,(name,a,b) in enumerate(targets):
        print('new',name,a.shape,b.shape,flush=True)
        # Same five mutable bits, same choice rule, at most a changed anatomical table.
        place=DEST/name
        frame=evaluate(a,b,place,[F(0)],ENV,inspect=24)
        detail=pd.read_csv(place/'results.csv')
        for q in detail.to_dict('records'):
            rows.append(dict(panel=name,**q))
    a=pd.DataFrame(rows)
    a.to_csv(DEST/('body.csv' if full else 'angles.csv'),index=False)
    small=a[(a.scenario.isin(['constant','iid','reverse','noise_10']))&a.method.isin(['none','keep'])]
    print(small.pivot(index=['panel','method'],columns='scenario',values='success').round(6).to_string())
if __name__=='__main__':run('full' in sys.argv)
