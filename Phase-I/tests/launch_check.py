"""Independent energy and event checks for the initial twist trials."""
from world_cases import *
from launch import prescribe
from collections import Counter
def main():
    out=RES/'launch'
    lock=readj(out/'selection.json');config=readj(out/'protocol.json')
    assert sha(out/'train.csv')==lock['archive'] and sha(out/'protocol.json')==lock['protocol']
    emax=0;pointmax=0;framecount=0
    params=readtab(out/'genomes.csv')
    design={int(r['num']):[float(r[c]) for c in ('z0','z1','z2')] for r in params}
    assert len(design)==len(set(tuple(r)for r in design.values()))==256
    design[0]=[0.,0.,0.]
    for k in ('Stan-H0','RC3B-H0'):
        ranked=sorted([q for q in readtab(out/'train.csv') if q['key']==k],key=lambda q:(-float(q['score']),int(q['num'])))
        assert [int(q['num']) for q in ranked[:8]]==lock['choices'][k]
    assert sorted(set([0]+sum(lock['choices'].values(),[])))==lock['common']
    orders={};starts={};checked=set();sets=[]
    for k,s in itertools.product(config['subjects'],'PQ'):
        folder=RES/('factorial' if k=='Stan-H0' else 'respace/validation')
        xml=gzip.decompress((folder/'ode'/f'{k}_{s}00_box_local/configuration.xml.gz').read_bytes())
        order=[b.get('ID') for b in ET.fromstring(xml).findall('BODY')]
        starts[k,s]=load_bodies(xml,order);orders[k,s]=order
        a,m,I=starts[k,s]
        print(k,s,'KE/J',calc(a,m,I)[3])
    data=sum([readtab(out/f'block{i}.csv') for i in range(10)],[])+readtab(out/'runs.csv')
    assert len(data)==1024+32*len(lock['common'])
    for a in data:
        p=out/a['phase']/a['trial']
        r=readj(p/'audit.json');k,s=r['key'],r['arm'];n=r['num']
        assert a['trial']==r['trial'] and a['xml']==r['xml'] and a['token']==r['token'] and int(a['steps'])==r['steps']
        check=r['phase']=='check'
        cfg=(k,s,n)
        if cfg not in checked:
            if (p/'configuration.xml.gz').exists():xml=gzip.decompress((p/'configuration.xml.gz').read_bytes())
            else:xml=prescribe(k,s,design[n])[0]
            assert hashlib.sha256(xml).hexdigest()==r['xml'] and b'TrunkFloatingHinge' not in xml
            x,m,I=starts[k,s]
            v,m2,I2=load_bodies(xml,orders[k,s])
            assert np.array_equal(v[:,:7],x[:,:7]) and np.array_equal(m,m2) and np.array_equal(I,I2)
            P,H,C,E=calc(x,m,I);Q,G,U,F=calc(v,m,I)
            near(E,r['E0'])
            emax=max(emax,float(abs(E-F)/E));assert abs(E-F)<1.e-6
            near(Q[1]/m.sum()-P[1]/m.sum(),r['dVy'])
            w=np.array([r['dWx'],0.,r['dWz']]);near(v[:,10:]-x[:,10:],w)
            # Pairwise differences after removing the prescribed rigid angular increment.
            vel=v[:,7:10]-x[:,7:10]
            residual=vel[None,:,:]-vel[:,None,:]-np.cross(w,x[None,:,:3]-x[:,None,:3])
            pointmax=max(pointmax,abs(residual).max());assert pointmax<1.e-9
            near((G-H)-np.cross(C,Q-P),np.array([r['dHx'],r['dHy'],r['dHz']]))
            checked.add(cfg)
        if check:
            xml=gzip.decompress((p/'configuration.xml.gz').read_bytes())
            assert hashlib.sha256(xml).hexdigest()==r['xml']
            with np.load(p/'trace.npz') as z:tm=z['time'];tr=z['states'][:,list(z['bodies']).index('Trunk')]
        else:
            with np.load(p/'samples.npz') as z:tm=z['time'];tr=z['trunk']
        framecount+=len(tm)
        Q0=starts[k,s][0][orders[k,s].index('Trunk'),3:7]
        u=tr[:,3:7];angles=tilt(np.vstack([Q0,u]))
        vz=rotate(u/np.linalg.norm(u,axis=1,keepdims=True),np.array([1.,0.,0.]))[:,2]
        fail=(angles>20.)|(abs(tr[:,1])>1.05)|(tr[:,2]<2.)|(tr[:,7]<=0.)|(abs(vz)>=.38)
        near(angles.max(),r['tilt'])
        near(r['simulated'],r['steps']*1.e-4)
        when=tm[fail][0] if fail.any() else r['simulated'];near(when,r['pose_time'])
        if check:assert 'contact abort' in r['stop'] and not r['complete']
        sets.append((r['phase'],r['trial'],r['nonconv'],r['steps']))
    log=readtab(RES/'retry/runs.csv')
    assert all(r['stop']=='contact' and int(r['nonconv'])==0 for r in log if r['repair']=='True')
    assert len(log)==16
    aux=readtab(RES/'retry/continuation.csv')
    assert len(aux)==9 and all(r['match']=='True' for r in aux)
    summary=dict(n=len(data),inputs=len(checked),frames=framecount,steps=sum(r[3] for r in sets),prior_nonconv=sum(r[2] for r in sets),max_energy_relative=emax,relative_velocity_error=pointmax,confirmed_unresolved=0)
    writej(LOG/'launch_check.json',summary);print(summary)
if __name__=='__main__':main()
