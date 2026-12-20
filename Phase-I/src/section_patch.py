"""Drop-in GaitSym bitmap design. The optional tensor perturbation acts within a segment;
it does not move the COM, add any mass, or supply extra actuator volume."""
from morph import *
from reference import bitmap
def apply(x,bitmap_file,tensor_fraction,bitmap_hash,rig,q,a):
    p=IN/'patterns'/(bitmap_file+'.json')
    if bitmap_hash:assert sha(p)==bitmap_hash
    patterns=readj(p)['patterns'];frac=float(tensor_fraction)
    assert 0<=frac<=1.
    maxerr=0.;change=0.;diff=np.zeros((3,3))
    for j in x.findall("JOINT[@Type='Fixed']"):
        n=j.get('ID');key=next(key for key in ['Thigh','Shank','Tarsus'] if key in n)
        if key not in patterns:continue
        i=['Thigh','Shank','Tarsus'].index(key);d=patterns[key]
        X,da0,_=bitmap(j)
        fx,fy=nvec(j.get('StressBitmapPixelSize'))/.005
        arr=d['rows'];dx=d['pixel_m']
        # Local y is mirrored between the two source bitmaps. Earlier symmetric shells are unchanged.
        if d.get('mirror',False) and n.startswith('Left'):arr=arr[::-1]
        j.set('StressBitmapDimensions',f'{len(arr[0])} {len(arr)}')
        j.set('StressBitmapPixelSize','%.17g %.17g'%(dx*fx,dx*fy))
        j.set('StressBitmap',' '+' '.join(arr)+' ')
        Y,da1,_=bitmap(j)
        maxerr=max(maxerr,abs(len(X)*da0-len(Y)*da1))
        assert maxerr<1.e-11
        if frac==0.:continue
        plane=matq(j.get('StressOrientation'))[:,:2]
        delta=plane@(Y.T@Y/len(Y)-X.T@X/len(X))@plane.T
        # Portion of the pair's accounting mass moved radially, equally on both sides.
        bone_k=frac*K[5+i]*q['shape']['bone_ratio'][5+i]*a[0]**3*.5
        idx=[ID[j.get('Body1ID')],ID[j.get('Body2ID')]]
        for u in idx:
            body=x.find("BODY[@ID='"+BODY[u]+"']")
            mass=rig['M'][u];part=bone_k*mass/sum(rig['M'][v] for v in idx)
            I0=moments(body)
            I1=I0+part*cov2tensor(delta)
            assert np.min(np.linalg.eigvalsh(tensor2cov(I1)))>0.
            body.set('MOI',vec_moi(I1))
            diff+=I1-I0
            change=max(change,np.linalg.norm(I1-I0)/np.linalg.norm(I0))
    return dict(section_area_error=maxerr,inertia_fraction=frac,max_segment_tensor_rel=change,whole_yaw_delta=diff[2,2])
def vec_moi(I):return ' '.join('%.17g'%v for v in to_mom(I))
