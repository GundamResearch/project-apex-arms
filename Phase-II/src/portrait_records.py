"""Parameter-only moment solids for actual adults from cell 587. No anatomical surface is inferred."""
from io_apex import *
import numpy as np,pandas as pd
import anatomy as ax
A=OUT/'release/portraits'
B=OUT/'release/synthesis'
L=Path(os.environ['APEX_LIB'])/'Portraits'
def build():
    L.mkdir(exist_ok=True)
    recipe=get(A/'traits.json')
    ag=recipe['genes'];init=np.array(recipe['initial'])
    ex=pd.read_csv(A/'examples.csv')
    pop=pd.read_csv(A/'adults.csv.gz')
    hist=pd.read_csv(B/'profiles.csv').set_index('rep')
    assert [len(pop),len(ex)]==[747,5]
    data=[];err=max_mass=0.
    for rep,a in pop.groupby('rep'):
        q=hist.loc[rep]
        assert a.step.iloc[0]==int(q.active_steps)
        if rep==48:
            assert len(a)==1 and q.recruits==0
            continue
        assert len(a)==q.adults
        metrics=np.array([np.exp(a.mass).mean()*ax.M0,np.exp(a.arm).mean(),np.exp(a.flex).mean(),np.exp(a.grip).mean(),
              np.exp(a.mass/3+a.arm).mean(),a.learn.mean(),np.mean((a.arm>np.log(1.25))&(a.flex>np.log(1.2))&(a.grip>0))])
        target=q[['kg_body','L','A','G','absolute','learn','strong_arm']].to_numpy('d')
        err=max(err,float(np.max(abs(metrics-target)/np.maximum(1.,abs(target)))))
        assert err<1.e-11
    compile_models(A,L,recipe,ex,err)
def compile_models(A,L,recipe,ex,err,atlas=False):
    ag=recipe['genes'];init=np.array(recipe['initial'])
    max_mass=0.;data=[]
    runs=[];max_iner=0.
    for i in [-1]+list(range(len(ex))):
        g=init if i==-1 else ex.iloc[i][ag].to_numpy('d')
        z=ax.tensor(g[None,:25],True)
        wt=z['wt'][0];ctr=z['ctr'][0];v=z['V'][0];S=z['s'][0];cm=z['cm'][0];I=z['I'][0]
        key='Reference' if i==-1 else 'P'+str(int(ex.iloc[i].rep)).zfill(3)
        if atlas and i>=0:key=str(ex.iloc[i]['sample'])
        assert np.isfinite(v).all() and wt.min()>0 and np.all(np.linalg.eigvalsh(v)>0)
        metric=dict(kg=float(wt.sum()),length=z['length'][0],hip=z['hip'][0],bite_N=z['bite'][0],
          arm_kg=float(wt[ax.GROUPS[4]].sum()),arm_ratio=np.exp(g[3]),absolute_ratio=np.exp(g[0]/3+g[3]),
          area=np.exp(g[4]),grip=np.exp(g[6]),head=np.exp(g[1]),neck=np.exp(g[13]),tooth=np.exp(g[7]),
          tail=np.exp(g[10]),insulated=1/(1+np.exp(-g[15])),loft=9*np.exp(g[16]),gain=g[19],retain=g[20],
          social=g[24],muscle_kg=z['muscle'][0],cm_x=cm[0],cm_y=cm[1],cm_z=cm[2],yaw=I[2,2],pitch=I[1,1],roll=I[0,0])
        max_mass=max(max_mass,abs(wt.sum()-ax.M0*np.exp(g[0])))
        ident=dict(sample=key)
        if i>=0:ident.update({k:(str(ex.loc[i,k]) if k=='region' else int(ex.loc[i,k])) for k in ['rep','step','slot','region','seed','n']})
        else:ident.update({k:None for k in ['rep','step','slot','region','seed','n']})
        if atlas:ident['cell']=None if i<0 else int(ex.loc[i,'cell'])
        data.append(ident|metric)
        bodies=[];cd=np.zeros((3,3));cs=np.zeros(3)
        for h in range(25):
            eig,axes=np.linalg.eigh(v[h]*5)
            if np.linalg.det(axes)<0:axes[:,0]*=-1
            rad=np.sqrt(eig);m=axes*rad
            kind=next(k for k,gp in enumerate(ax.GROUPS) if h in gp)
            bodies.append(dict(name=ax.TAG[h],kind=kind,mass=wt[h],centre=ctr[h].tolist(),axes=axes.tolist(),radii=rad.tolist()))
            # Independently sum rotated uniform ellipsoid inertias + parallel-axis terms.
            diag=(eig.sum()-eig)/5
            d=ctr[h]-cm
            cd+=wt[h]*((axes*diag)@axes.T+(d@d)*np.eye(3)-np.outer(d,d))
            cs+=wt[h]*ctr[h]
        np.testing.assert_allclose(cs/wt.sum(),cm,atol=2e-14)
        max_iner=max(max_iner,float(np.max(np.abs(cd-I))))
        runs.append(ident|dict(genes=g.tolist(),metrics=metric,parts=bodies))
    assert max_iner<1e-8 and max_mass<1e-9
    dump(A/'profiles.csv',data)
    plate=dict(units='m kg s',frame='right handed, x forward, y left, z up, hip reference origin',members=runs,traits=recipe,
         note='Ellipsoids matching second moments. Centres and radii are in metres. Not a soft-tissue or skeletal restoration.')
    put(L/'Measurements.json',plate)
    (L/'measurements.js').write_text(('window.APEX_ATLAS=' if atlas else 'window.APEX_MOMENTS=')+json.dumps(plate,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\n',encoding='utf-8')
    report=dict(examples=len(ex),adults=int(ex.n.sum()),body_count=len(runs),total_solids=25*len(runs),profile_error=err,mass_absolute_kg=max_mass,
          inertia_absolute_kg_m2=max_iner,source=sha(A/('pool.csv' if atlas else 'adults.csv.gz')),moments=sha(L/'Measurements.json'))
    put(A/'checks.json',report);print(report)
if __name__=='__main__':build()
