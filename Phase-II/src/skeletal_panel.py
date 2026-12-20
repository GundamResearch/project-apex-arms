"""BV4C audit. Test all three segments on both sides against every axial triangle.
The archived lower jaw is held in its original pose. Not a mouth-closure test.
"""
from skeletal_bvh import *
def collapse(z,a,b):
    return dict(count=z[:,0],first=a.label(z[:,1]),second=b.label(z[:,2]))
def arm_intersection(f,dev=True,axial_only=False):
    # Relative transforms keep the static target in the original frame.
    result={}
    for i in range(3):
        result['axial'+str(i)]=contact(limb(i),axis(),f[:,i],dev)
        if not axial_only:
            for j in range(i):
                result[f'self{i}{j}']=contact(limb(i),limb(j),relative(f[:,i],f[:,j]),dev)
    return result
def angles_grid():
    a=[]
    for name in ['basis','shift']:
        theta=geometry(name)[1]
        for k in range(3):
            b=np.unique(theta[:,k])
            f=np.zeros((len(b),3));f[:,k]=b
            for L in (LARRAY if k==0 else [1.]):
                s=pose_frames(f,np.full(len(f),L))
                a0=limb(k)
                if k==0:z=contact(a0,axis(),s[:,0]);o=axis()
                else:
                    o=limb(k-1);z=contact(a0,o,relative(s[:,k],s[:,k-1]))
                w=collapse(z,a0,o)
                a.append(pd.DataFrame(dict(name=name,segment=k,L=L,angle=np.rad2deg(b))|w))
    return pd.concat(a,ignore_index=True)
def seen(f,t,prefix=''):
    for k,v in t.items():
        f[prefix+k]=v[:,0]
        a,b=(limb(int(k[-1])),axis()) if k.startswith('axial') else (limb(int(k[-2])),limb(int(k[-1])))
        f[prefix+k+'_example_moving']=a.label(v[:,1])
        f[prefix+k+'_example_static']=b.label(v[:,2])
def clear_arms(q):
    # Transform outer hulls. A clear halfspace excludes cross-arm interference for all triangles.
    lateral=np.full((len(q),3),np.inf)
    with np.load(TRAITS/'limb_support.npz') as h:
        for i,name in enumerate(arm.FILES):
            lateral[:,i]=-(h[name]@q[:,i,1,:3].T+q[:,i,1,3]).max(0)
    return lateral.min(1)
def audit_segments(w,display=True):
    f=arm_intersection(w,True)
    g=w.copy();g[:,:,1]*=-1
    mirrored=arm_intersection(g,True,True)
    mask=np.unique(np.rint(np.linspace(0,len(w)-1,17)).astype(int))
    for y,e in [(f,w),(mirrored,g)]:
        for k,z in arm_intersection(e[mask],False,y is mirrored).items():np.testing.assert_array_equal(y[k][mask],z)
    r=pd.DataFrame(dict(side_margin=clear_arms(w)))
    seen(r,f);seen(r,mirrored,'left_')
    holder=[k for k in r.columns if 'axial' in k and 'example' not in k]
    r['axial_total']=r[holder].sum(axis=1)
    r['moving_total']=r['self10']+r['self20']+r['self21']
    r['no_added_joint']=(r['axial_total']+r['self20']+r['self21']==0)&(r.side_margin>1.e-7)
    r['rigid']=r.no_added_joint&(r['self10']==0)
    if display:print(r[['side_margin','axial_total','self10','self20','self21','rigid','no_added_joint']].describe(include='all').round(5).to_string(),flush=True)
    return r
def inspect_object(d):
    u=axis();a=sphere_contact(u,d)
    t=np.unique(np.linspace(0,len(d)-1,144,dtype=int))
    b=sphere_contact(u,d.iloc[t],False)
    np.testing.assert_array_equal(a[t],b)
    min_ratio=np.array([min(1.,float(SIZES[s][0]),float(SIZES[s][1])) for s in d['shape']])
    return pd.DataFrame(dict(axis_radius_gap=a[:,0],axis_clear=a[:,0]*min_ratio,axis_label=u.label(a[:,1].astype(int))))
def main():
    t=perf_counter()
    with Meter(.3) as log:
        SELF.mkdir(exist_ok=True,parents=True)
        grid=angles_grid()
        grid.to_csv(SELF/'joints.csv',index=False)
        s=grid.groupby(['name','segment','L'])['count'].agg(['min','max','size',lambda x:(x==0).sum()])
        print(s.to_string(),flush=True)
        d=pd.read_csv(TANGENT/'best.csv')
        keys=['L','theta1','theta2','theta3']
        h=d.drop_duplicates(keys).reset_index(drop=True)
        w=pose_frames(np.deg2rad(h[keys[1:]].values),h.L.to_numpy())
        r=audit_segments(w)
        d=d.merge(pd.concat([h[keys],r],axis=1),on=keys,how='left',validate='m:1')
        assert d['self10'].notna().all()
        p=inspect_object(d)
        d=pd.concat([d,p],axis=1)
        assert np.isfinite(d.axis_clear).all()
        d['torso_only']=d.no_added_joint&(d.axis_clear>1.e-8)
        d['complete']=d.rigid&(d.axis_clear>1.e-8)
        d.to_csv(SELF/'BV4B.csv',index=False)
        r=dict(selected=len(d),angles=len(h),check_axial=int((d.axis_clear<=1.e-8).sum()),
            minimum_axial=d.axis_clear.min(),passes_except_elbow=int(d.torso_only.sum()),
            pass_rigid=int(d.complete.sum()),range_elbow=[int(grid[grid.segment==1]['count'].min()),int(grid[grid.segment==1]['count'].max())])
        print(r)
    put(SELF/'qa.json',r|dict(runtime=perf_counter()-t,meter=log.stats(),device=model()))
    if log.records:dump(SELF/'usage.csv',log.records)
if __name__=='__main__':main()