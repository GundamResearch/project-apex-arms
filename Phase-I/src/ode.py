"""Transfer a design to the public GaitSym XML and re-solve it. No claim of gait optimization.
The observation-only build is produced by tools/build_observer.py. See also docs/ODE.md.
"""
from morph import *
import tempfile,re,hashlib,gzip
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
RUNNER=ROOT/'third_party/observed.exe'
BLABEL=['LeftMidShank','LeftMidTarsus','LeftMidThigh','RightMidShank','RightMidTarsus','RightMidThigh']
def vec(x):return ' '.join('%.17g'%v for v in x)
def to_bytes(x):return ET.tostring(x.getroot(),encoding='utf8',xml_declaration=False)
class InvalidPath(Exception):
    def __init__(self,bad,info):
        self.bad=bad;self.info=info
        super().__init__('Unroutable: '+','.join(bad))
def probe(raw,folder,allow_invalid=False):
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'probe.flag').write_text('1')
    (folder/'src.xml').write_bytes(raw)
    p=subprocess.run([RUNNER,'-c','src.xml','--runTimeLimit','1'],cwd=folder,timeout=18,capture_output=True)
    if p.returncode!=0 or not (folder/'lengths.csv').exists():raise ValueError('GaitSym probe: '+p.stderr.decode(errors='ignore')[:240])
    lens={i['name']:float(i['length_m']) for i in readtab(folder/'lengths.csv')}
    if len(lens)!=78 or (not allow_invalid and not all(np.isfinite(l) and l>0. for l in lens.values())):raise ValueError('Incomplete or invalid actuator length')
    return lens
@lru_cache(None)
def lens0(code):
    with tempfile.TemporaryDirectory(dir=W) as d:return probe(raw_gait(code).read_bytes(),Path(d))
def muscle_weights(x,q):
    # Actuator PCA fractional changes. Account separately for all fore- and hindlimb
    # effective actuator volumes. Do not add these actuators to tissue mass a second time.
    mu=q['shape']['muscle_ratio']
    u0=sum(U[i] for i in (3,5,6,7,8))+.50*U[2]
    un=sum(U[i]*mu[i] for i in (3,5,6,7,8))+.50*U[2]*mu[2]
    values={};v=vr=0.
    for j in x.findall('MUSCLE'):
        name=j.get('ID');region=name.replace('Right','').replace('Left','')
        if region not in A0:values[name]=mu[4];continue
        val=mu[3] if region in ('CFL','CFB') else (.44*mu[2]+.56*mu[5]) if j.get('OriginBodyID')=='Trunk' else mu[5] if 'Thigh' in j.get('OriginBodyID') else (.8*mu[6]+.2*mu[7])
        values[name]=val
        v0=float(j.get('PCA'))*float(j.get('FibreLength'))
        v+=v0*val;vr+=v0
    for name in values:
        if name.replace('Right','').replace('Left','') in A0:values[name]*=(un/u0)/(v/vr)
    return values
def build_xml(a,folder,code='4',scale_dt=1.,clock_factor=1.,traction=None,strength=1.,threshold=None,by_section=None,relax=False,bitmap_file=None,tensor_fraction=0.,bitmap_hash=None,grade=0.,crossgrade=0.,soil=1.,drive=None,amplitude=1.,common_ground=False):
    """At the reference all offsets, segment tensors and muscle parameters are unchanged.
    by_section=(3 x 2) is a material-only test: paired section x and y scale, inertial envelope fixed."""
    a=np.asarray(a,float)
    s,h,hw,n,l,b,t,r,f,d,m,p,w=a[:13]
    x,Q,X,V,omega=reference_state(code)
    base_step=float(x.find('GLOBAL').get('IntegrationStepSize'))
    q=evaluate(a,detail=True)
    g0=q['shape'];L=q['leg'];period0=float(x.find('DRIVER').get('CycleTimes').split()[0])
    if abs(L-1.)<1e-14:L=1.
    time_ratio=np.sqrt(L)*clock_factor
    refcase=np.array_equal(a[:23],X0[:23])
    if by_section is None and refcase and not np.array_equal(a[27:],X0[27:]):
        by_section=np.stack((q['ax'],q['ay']),axis=1)
    rig=scalar_rig(a)
    physical_info=dict(length_min=1.,length_max=1.,anchor_error=0.,body_mass=rig['M'].sum(),period=period0*time_ratio,
        time_scale=time_ratio,leg_scale=L,source=code,step=scale_dt*base_step)
    if drive is not None:physical_info['period']*=1.+float(drive[-1])
    if not refcase:
        Xn,Vn,wn=retarget(Q,X,V,omega,L,np.sqrt(L),rig) # perturb the controller, not the initial velocity
        Xn[:,0]-=Xn[0,0]
        def ml(nm,q0):
            i=ID[nm]
            if i==0:
                # The axial body includes the entire tail, trunk, neck and skull.
                u=q0+STATIC[0];x0=u[0]
                if x0<-.68:index=3
                elif x0<2.5:index=2
                elif x0<3.8:index=1
                else:index=0
                dest=np.array(g0['groups'][index][:3])*s+rig['Ag'][index]@(u-R[index][1])
                return dest-rig['P'][0]
            # Keep routes through a hinge attached to that hinge.
            for j,pa in enumerate(rig['parents']):
                if j==0 or BODY[j].endswith('Dist'):continue
                if i not in [pa,j]:continue
                side=int(i==j)
                if np.linalg.norm(q0-rig['old'][j,side])<.025:
                    return rig['new'][j,side]+s*(q0-rig['old'][j,side])
            return rig['Ag'][group(nm)]@q0
        def offset(attr):
            nm=attr.split()[0];return nm+' '+vec(ml(nm,xyz(attr)))
        # Preserve the initial minimum foot gap/indentation relative to the old step.
        floor0=[];floor1=[]
        for el in x.findall('GEOM'):
            nm=el.get('BodyID');i=ID[nm]
            pos=el.get('Position');rad=float(el.get('Radius'))
            el.set('Position',offset(pos));el.set('Radius',str(rad*s))
            if i>0:
                floor0.append((X[i]+Q[i]@xyz(pos))[2]-rad)
                floor1.append((Xn[i]+Q[i]@xyz(el.get('Position')))[2]-rad*s)
            # Same relative contact compliance at similar stance.
            if not common_ground:
                el.set('SpringConstant',str(float(el.get('SpringConstant'))*s**3/L))
                el.set('DampingConstant',str(float(el.get('DampingConstant'))*s**3/np.sqrt(L)))
        correction=min(floor0)*L-min(floor1)
        Xn[:,2]+=correction
        physical_info['floor_correction_m']=float(correction)
        for j in x.findall('BODY'):
            i=ID[j.get('ID')]
            j.set('Mass',str(rig['M'][i]));j.set('MOI',vec(to_mom(rig['I'][i])))
            j.set('Position','World '+vec(Xn[i]));j.set('Offset',vec(-H0-rig['P'][i]))
            j.set('LinearVelocity',vec(Vn[i]));j.set('AngularVelocity',vec(wn[i]))
        dis=[]
        for j in x.findall('JOINT'):
            if j.get('Type')=='Hinge':
                p0,p1=ID[j.get('Body1ID')],ID[j.get('Body2ID')]
                x1,x2=rig['new'][p1]
                j.set('HingeAnchor',BODY[p0]+' '+vec(x1));j.set('Body2HingeAnchor',BODY[p1]+' '+vec(x2))
                dis.append(np.linalg.norm(Xn[p0]+Q[p0]@x1-Xn[p1]-Q[p1]@x2))
            elif j.get('Type')=='Fixed':
                j.set('StressOrigin',offset(j.get('StressOrigin')))
        physical_info['anchor_error']=float(max(dis))
        for j in x.findall('MUSCLE'):
            for key in ['Origin','Insertion','ViaPoint0','ViaPoint1','ViaPoint2','CylinderPosition','Cylinder1Position','Cylinder2Position']:
                if j.get(key):j.set(key,offset(j.get(key)))
            for version in ['Cylinder','Cylinder1','Cylinder2']:
                if j.get(version+'Radius'):
                    nm=j.get(version+'BodyID')
                    ratio=g0['wy'][2 if nm=='Trunk' else group(nm)]
                    j.set(version+'Radius',str(float(j.get(version+'Radius'))*s*ratio))
        oldlens=lens0(code)
        newlens=probe(to_bytes(x),folder/'probe',True)
        invalid=lambda trial:sorted(k for k,v in trial.items() if not np.isfinite(v) or v<=0.)
        original=invalid(newlens)
        physical_info['initial_bad']='|'.join(original)
        physical_info['radius_relax']=1.
        # An explicitly separate conditional experiment. Never change radii for a feasible path.
        if original and relax:
            reset={j.get('ID'):j for j in x.findall('MUSCLE') if j.get('ID') in original}
            r0={name:{key:j.get(key) for key in ('CylinderRadius','Cylinder1Radius','Cylinder2Radius') if j.get(key)} for name,j in reset.items()}
            for factor in (.99,.97,.93,.88,.82,.76,.70):
                for name in invalid(newlens):
                    j=reset[name]
                    for key,value in r0[name].items():j.set(key,str(float(value)*factor))
                newlens=probe(to_bytes(x),folder/'probe',True)
                physical_info['radius_relax']=factor
                if not invalid(newlens):break
        if invalid(newlens):raise InvalidPath(invalid(newlens),physical_info)
        ratios={n:newlens[n]/oldlens[n] for n in oldlens}
        physical_info['length_min']=min(ratios.values());physical_info['length_max']=max(ratios.values())
        weights=muscle_weights(x,q)
        for j in x.findall('MUSCLE'):
            nm=j.get('ID');rr=ratios[nm]
            for key in ('FibreLength','TendonLength','InitialFibreLength'):
                j.set(key,str(float(j.get(key))*rr))
            j.set('PCA',str(float(j.get('PCA'))*weights[nm]*s**3/rr))
    if time_ratio!=1.:
        for j in x.findall('DRIVER'):
            j.set('CycleTimes',vec(nvec(j.get('CycleTimes'))*time_ratio))
    if scale_dt!=1.: x.find('GLOBAL').set('IntegrationStepSize',str(scale_dt*base_step))
    if strength!=1.:
        for j in x.findall('MUSCLE'):j.set('ForcePerUnitArea',str(float(j.get('ForcePerUnitArea'))*strength))
    if traction is not None:
        for e in x.findall('GEOM'):e.set('Mu',str(traction))
    for j in x.findall("JOINT[@Type='Fixed']"):
        k=next(k for k,key in enumerate(['Thigh','Shank','Tarsus']) if key in j.get('ID'))
        if not refcase or by_section is not None:
            uv=by_section[k] if by_section is not None else np.array([q['ax'][k],q['ay'][k]])*s
            j.set('StressBitmapPixelSize',vec(nvec(j.get('StressBitmapPixelSize'))*uv))
        if threshold is not None:j.set('StressLimit',str(threshold*1.e6))
    if grade!=0. or crossgrade!=0.:
        unit=np.array([-grade,-crossgrade,-1.])
        x.find('GLOBAL').set('GravityVector',vec(9.81*unit/np.linalg.norm(unit)))
    if soil!=1.:
        for e in x.findall('GEOM'):
            e.set('SpringConstant',str(float(e.get('SpringConstant'))*soil))
            e.set('DampingConstant',str(float(e.get('DampingConstant'))*np.sqrt(soil)))
    if drive is not None:
        import control_patch
        control_patch.apply(x,np.asarray(drive))
    if amplitude!=1.:
        assert .8<=amplitude<=1.2
        clipped=0
        for j in x.findall('DRIVER'):
            pulse=nvec(j.get('Heights'))*amplitude
            clipped+=int((pulse>1.).sum())
            j.set('Heights',vec(np.clip(pulse,0.,1.)))
        physical_info['saturated_pulses']=clipped
    if bitmap_file is not None:
        import section_patch
        data=section_patch.apply(x,bitmap_file,tensor_fraction,bitmap_hash,rig,q,a)
        physical_info.update(data)
    if amplitude==1. and grade==crossgrade==0. and soil==1. and drive is None and bitmap_file is None and refcase and clock_factor==1 and scale_dt==1 and strength==1 and traction is None and by_section is None and threshold is None:
        return raw_gait(code).read_bytes(),physical_info
    return to_bytes(x),physical_info
def run(a,tag,save,seconds=0.,cycles=2,trace=0,keep=True,**opts):
    start=time.perf_counter()
    target=Path(save)/tag
    target.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=W,prefix='solver_') as temp:
        folder=Path(temp)
        method=opts.get('solver','classic')
        disk=opts.get('contact_model','box')=='disk'
        runner=RUNNER if method=='classic' else ROOT/'third_party'/(('cone_' if disk else 'route_')+method+'.exe')
        if disk:assert method in ('local','published')
        try:
            raw,info=build_xml(a,folder,**{k:v for k,v in opts.items() if k not in ('solver','contact_model','cone_eps')})
        except InvalidPath as e:
            row=dict(tag=tag,steps=0,time_s=0.,invalid=1,completed=False,upright=False,threshold_pass=False,
                wall_s=time.perf_counter()-start,target_s=float(seconds or e.info['period']*cycles),
                reason='initial_geometry',route_fail='|'.join(e.bad),route_samples=0,**e.info)
            row['pass']=False
            if keep:
                with gzip.open(target/'unrouted.xml.gz','wb',compresslevel=4) as h:h.write((folder/'probe/src.xml').read_bytes())
            writej(target/'meta.json',dict(a=a,options=opts,trace=trace,summary=row))
            return row
        duration=float(seconds or info['period']*cycles)
        (folder/'src.xml').write_bytes(raw)
        if keep:
            with gzip.open(target/'configuration.xml.gz','wb',compresslevel=4) as h:h.write(raw)
        if trace:(folder/'trace.flag').write_text(str(int(trace)))
        cmd=[runner,'-c','src.xml','--simulationTimeLimit',str(duration),'--runTimeLimit','2']
        env=None
        if disk:
            env=dict(os.environ,APEX_CONE_EPS=str(opts.get('cone_eps','1e-11')))
            env.pop('APEX_CONE_SAMPLE',None)
        proc=subprocess.run(cmd,cwd=folder,timeout=360,capture_output=True,env=env)
        log=(proc.stdout+proc.stderr).decode('utf8','replace')
        (target/'solver.log').write_text(log,'utf8')
        if not (folder/'summary.csv').exists():raise ValueError(log[:260])
        row={k:float(v) for k,v in readtab(folder/'summary.csv')[0].items()}
        from collections import Counter
        counts=Counter()
        for logf in folder.glob('*_invalid.txt'):
            counts.update(logf.read_text().splitlines())
        row.update(route_samples=sum(counts.values()),route_fail='|'.join(sorted(counts)))
        if disk:
            test={k:float(v) for k,v in readtab(folder/'disk.csv')[0].items()}
            row['cone_nonconv']=int(test['nonconv'])
            row['cone_residual']=test['relative_residual']
            writej(target/'disk.json',test)
        if counts:writej(target/'route_invalid.json',dict(counts))
        if trace:
            layout=(folder/'layout.txt').read_text().splitlines()
            names=[n.split()[1] for n in layout if n.startswith('body')]
            names2=[n.split()[1] for n in layout if n.startswith('shaft')]
            z=np.fromfile(folder/'motion.f64',dtype='<f8').reshape(-1,1+13*21+6+10+2)
            np.savez_compressed(target/'trace.npz',time=z[:,0],bodies=names,shafts=names2,
                states=z[:,1:274].reshape(-1,21,13),stress=z[:,274:280],grf=z[:,280:290],energy=z[:,290:])
    row['peak_MPa']=max(row['peak'+str(i)] for i in range(6))
    row['completed']=bool((row['time_s']>=duration-info['step']*.02) and not row['invalid'] and 'Failed' not in log)
    row['upright']=bool(row['min_z']>=2.0*info['leg_scale'] and row['max_sin_pitch']<.38 and row['min_vx']>0 and row['max_abs_y']<1.05*info['leg_scale'])
    row['threshold_pass']=row['peak_MPa']<=100.
    row['pass']=bool(row['completed'] and row['upright'] and row['threshold_pass'] and not row['route_samples'])
    row['reason']=('dynamic_geometry' if row['route_samples'] else 'overload' if not row['threshold_pass'] else 'stopped' if not row['completed'] else 'posture' if not row['upright'] else 'pass')
    if row.get('cone_nonconv',0):row['pass']=False;row['reason']='contact_nonconv'
    row['mechanical_COT']=row['mechanical_J']/(row['mass_kg']*max(row['travel_m'],1e-6))
    row.update(tag=tag,target_s=duration,wall_s=time.perf_counter()-start,**info)
    writej(target/'meta.json',dict(a=a,options=opts,trace=trace,summary=row))
    return row
if __name__=='__main__':
    from search import ratios
    p=np.load(RES/'qualified/pool.npz')
    idx=np.argmax(ratios(p['Y'][:,:4096*6]).min(0)*np.char.startswith(p['source'][:4096*6],'F'))
    top=p['A'][:,idx].astype(float)
    cases=[(X0,'ref'),(top,'raw_best'),((X0+top)/2,'half'),(X0+.08*(top-X0),'near')]
    def test(v):
        a,tag=v;a[25]=np.rint(a[25])
        r=run(a,tag,W/'morphtest',trace=50)
        print(tag,{k:r[k] for k in ['mass_kg','peak_MPa','mean_mps','time_s','anchor_error','length_min','length_max','pass','wall_s']},flush=True)
    with ThreadPoolExecutor(4) as pool:list(pool.map(test,cases))