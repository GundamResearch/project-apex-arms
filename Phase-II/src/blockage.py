"""CO4. Shortlist pairs of material points. Candidate generation cannot certify a gap."""
from shoulder_gap import *
import bone_envelope as be
from shoulder_certificate import MOVE
from itertools import product
SAVE=JG/'decision'
def store_points(extra=()):
    h,g=pair()
    t=[(d,p,y) for d in (3,5,6,7,9,12,15,18,19,20) for p in range(245,371,5) for y in (42,48,52,54,56,57,58,59,60)]
    t+=list(extra)
    frames=np.stack([transform(d,p,theta,np.array(MOVE)*1e-6) for d,p,theta in t])
    frames[:,1]*=-1;frames[:,1,3]-=2*ref()[1][0][1]
    z=gap(frames,ceiling=.016)
    i=np.flatnonzero((z[:,0]>0)&(z[:,2]>=0))
    u=frames[i];v=z[i];a=v[:,1].astype('i8');b=v[:,2].astype('i8')
    tri=h.tr.v[a]@u[:,:,:3].transpose(0,2,1)+u[:,None,:,3]
    w,s,p=be.closest(tri,g.tr.v[b],True)
    err=abs(np.sqrt(be.norm2(w))-v[:,0]).max()
    assert err<1e-9
    record=np.column_stack([h.tr.ids[a],g.tr.ids[b],[be.bary(v) for v in s],[be.bary(v) for v in p]])
    record=np.unique(record,axis=0)
    SAVE.mkdir(parents=True,exist_ok=True)
    np.save(SAVE/'opponents.npy',record,allow_pickle=False)
    put(SAVE/'opponents.json',dict(poses=len(t),pairs=len(record),mismatch=float(err),sha=sha(SAVE/'opponents.npy'),extra=list(extra)))
    print(len(t),len(record),err,flush=True)
if __name__=='__main__':store_points()
