"""Parametric lever diagram. Arch curvature, thickness and illustrative teeth are display assumptions.
Analytical radius, tooth factor, posteriormost station, counted positions and mass model come from the numerical study.
"""
from common import *
from lab_data import AS,pack,slim,registry
from validation_data import refresh
import jaw_audit as jaw
import argparse,shutil
class Buffer:
    def __init__(self):self.v=[];self.f=[]
    def surface(self,points,flip=False):
        # Cross sections run along a swept spine. Close each end with a fan.
        n,k,_=points.shape;v=points.reshape(-1,3);m=sum(len(x) for x in self.v)
        self.v.extend([v,points[[0,-1]].mean(axis=1)])
        cells=[]
        for i in range(n-1):
            for j in range(k):
                a=i*k+j;b=i*k+(j+1)%k;c=a+k;d=b+k
                cells+=((a,b,c),(c,b,d))
        for i in range(k):
            j=(i+1)%k
            cells+=[(k*n,j,i),(k*n+1,(n-1)*k+i,(n-1)*k+j)]
        f=np.array(cells)
        if flip:f=f[:,::-1]
        self.f.append(f+m)
    def emit(self,prefix):
        p=np.vstack(self.v).astype('f4');t=np.vstack(self.f)
        assert np.isfinite(p).all() and t.min()==0 and t.max()==len(p)-1 and len(p)<65536
        return {prefix+'v':p,prefix+'f':t.astype('u2')}
def build(j,n):
    upper=Buffer();lower=Buffer();teeth=Buffer();contact=Buffer()
    h=j['h'];s=j['radius'];zbase=.104*s
    steps=np.r_[np.linspace(1.218*h,j['dist'],5)[:-1],np.linspace(j['dist'],j['post'],n-4)]
    assert (-np.diff(steps)>.026*s).all() and abs(steps[4]-j['dist'])<1.e-12
    def width(x):
        return .197*j['width']*np.sqrt(np.maximum(0.,1.-(x/(j['tip']*1.016))**3))
    for sign in (-1,1):
        # The two rails converge toward the tip. Neither is a reconstruction of the fossil.
        x=np.linspace(.003,j['tip'],78)
        y=sign*width(x)
        for bowl,z,depth in ((upper,zbase+.0495,.052),(lower,-.040,.040)):
            t=np.arange(14)*2*np.pi/14
            thick=1.-.23*(x/j['tip'])**3
            lift=(.034 if bowl is upper else -.018)*np.maximum(1.-x/j['post'],0.)**2
            z0=z+lift
            points=np.stack([np.broadcast_to(x[:,None],(len(x),len(t))),y[:,None]+.037*thick[:,None]*np.cos(t),z0[:,None]+depth*thick[:,None]*np.sin(t)],axis=2)
            if bowl is lower:points[:,:,2]+=depth*(1.-thick[:,None])
            bowl.surface(points)
        for i,a in enumerate(steps):
            u=np.linspace(0,1,12)[:,None]
            phi=2*np.pi*np.arange(14)/14
            size=.013*s*np.sqrt(np.maximum(.0008,1.-u**1.46))**1.12
            centre=a+.019*s*(1-u**2)
            xx=centre+size*np.cos(phi)
            yy=width(a)*sign+size*.70*np.sin(phi)
            zz=np.broadcast_to((1-u)*(zbase+.024),xx.shape)
            (contact if i==4 else teeth).surface(np.stack([xx,yy,zz],2),True)
    info=dict(post=j['post'],tip=j['tip'],lever=j['dist'],radius=j['radius'],n=n,width=j['width'],stations=steps)
    return upper.emit('upper')|lower.emit('lower')|teeth.emit('crowns')|contact.emit('m5'),info
def main(studio):
    src=readj(RES/'jaw_joint/genomes.json')|readj(RES/'pressure/genomes.json')
    assert len(src)==28
    defs={};pkg={};cases=[]
    out={r['key']:r for r in readtab(RES/'final_cross/heads.csv')}
    for k,a in src.items():
        code='H0' if k=='Stan' else k
        values=np.array(a);j=jaw.geometry(values)
        elements,info=build(j,int(values[25]))
        desc=out[code];valid=jaw.solve(j,'M5',jaw.BASE)
        assert abs(valid['out']-float(desc['M5_kN'])*1000)<1.e-6
        short='原型' if k=='Stan' else 'T2 齿列' if k=='T2' else '末轮头颌'
        for t in jaw.CASES:
            for mode in ('mixed','affine','iso'):
                for op in [.15,.26,.40]:
                    for speed in (0.,1.):
                        res=jaw.solve(j,t,dict(jaw.BASE,gape_m=op),mode,speed)
                        cases.append(dict(id=k,task=t,mode=mode,gap=op,speed=speed,force_N=res['out'],limit=res['lim'],theta=res['angle'],pressure=res['pressure'],max_strain=res['strain'].max()))
        defs[k]=dict(a=values,geometry=j,description=short,score=float(desc['capped_mean']),reach=float(desc['reach']),rate=float(desc['rate_proxy']),
            valid=desc['valid']=='True',speed=float(desc['M5_speed_kN']),name=code,**info)
        pack('arc_'+k,elements,info)
        if studio:
            for tag,data in elements.items():pkg[k+'_'+tag]=data
    if studio:
        P=Path(os.environ['APEX_MODEL'])/'sources'
        np.savez_compressed(P/'dental.npz',**pkg);writej(P/'dental.json',defs)
        for n in ['dental_scene.py']:
            if (ROOT/'tools/studio'/n).is_file():shutil.copy2(ROOT/'tools/studio'/n,P/n)
    (AS/'dental.js').write_text('window.APEX.dental='+slim(defs)+';','utf8')
    table(RES/'final_cross/dental_probes.csv',cases);refresh()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--studio',action='store_true')
    main(p.parse_args().studio)
