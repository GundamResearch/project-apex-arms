"""Cross-check free trunk, launch, feedback and exceptional systems from retained records."""
from world_cases import *
from launch import prescribe,digest,initial
from scipy.signal import lfilter
from retry_independent import unpack,solve
from collections import Counter
def main():
    out=RES/'attitude'
    summary=readj(out/'summary.json'); cfg=readj(out/'protocol.json');freeze=readj(out/'selection.json')
    for a,p in [('protocol','protocol.json'),('cells','training_pairs.csv'),('genomes','genomes.csv')]:
        assert sha(out/p)==freeze[a]
    P=(out/'input.f64').read_bytes()
    assert digest(P)==cfg['controller']
    genome=readtab(out/'genomes.csv')
    V={int(r['num']):np.array([float(r['x%d'%j])for j in range(11)])for r in genome}
    assert len(V)==512==len(set(tuple(v)for v in V.values())) and np.max(np.abs(list(V.values())))<=1.
    V[0]=np.zeros(11)
    ranking=readtab(out/'training_pairs.csv')
    def top(key,max_index=512):
        q=[r for r in ranking if r['key']==key and int(r['num'])<=max_index]
        return [int(r['num']) for r in sorted(q,key=lambda r:(-float(r['score']),int(r['num'])))[:8]]
    for item in genome[128:]:
        n=int(item['num']);b=int(item['block']);j=int(item['parent']);u=128+24*(b-1)
        assert 1<=n-u<=24 and j in top(cfg['targets'][int(n-u>12)],u)
    assert {k:top(k) for k in cfg['targets']}==freeze['elites'] and sorted(set(sum(freeze['elites'].values(),[])))==freeze['panel']
    rows={};meter=Counter();iterlog=[];start={}
    ref=np.load(out/'targets.npz');period=float(ref['period']);scale=.15
    assert np.sum(ref['sign']!=0)==58
    for stage in ('zero','train','check'):
        table1=readtab(out/(stage+'.csv'))
        for item in table1:
            name=item['id'];folder=out/stage/name;a=readj(folder/'audit.json')
            n=a['num'];key=a['key'];arm=a['arm'];g=a['contact'];power=a['on'];wrap=a['wrap']
            assert stage==a['stage'] and a['id']==name and int(item['steps'])==a['steps']
            assert str(a['xml'])==item['xml'] and a['token']==item['token']
            assert power==(stage=='train' or name.endswith('_on'))
            rkey=(stage,n,key,arm,wrap,g,power)
            assert rkey not in rows
            rows[rkey]=a;meter[stage]+=1;meter['steps']+=a['steps']
            if (n,key,arm) not in start:
                xml=prescribe(key,arm,V[n][:3])[0]
                assert b'TrunkFloatingHinge' not in xml
                base=initial(key,arm)[0];names=[v.get('ID')for v in ET.fromstring(base).findall('BODY')]
                X,m,I=load_bodies(base,names);Y,m2,I2=load_bodies(xml,names)
                assert np.array_equal(m,m2) and np.array_equal(I,I2) and np.array_equal(X[:,:7],Y[:,:7])
                rel=abs(calc(X,m,I)[3]-calc(Y,m,I)[3])/calc(X,m,I)[3]
                meter['energy_err']=max(float(rel),meter['energy_err']);assert rel<1.e-12
                start[n,key,arm]=digest(xml),Y[names.index('Trunk')]
            xmlhash,y=start[n,key,arm]
            assert xmlhash==a['xml']
            gain=V[n][3:] if power else np.zeros(8)
            cmd=P+np.array(gain,dtype='<f8').tobytes()
            assert digest(cmd)==a['code'] and 0<=a['rms']<=a['max_command']<.15000001
            tmax=3. if stage=='train' else 10.
            near(a['time_s'],a['steps']*.0001)
            if stage=='train':
                with np.load(folder/'samples.npz') as z:t=z['time'];tr=z['trunk'];angle=z['angle']
            if stage!='train' or a['complete']:
                assert digest(gzip.decompress((folder/'configuration.xml.gz').read_bytes()))==a['xml']
                with np.load(folder/'trace.npz') as z:
                    t=z['time'];tr=z['states'][:,list(z['bodies']).index('Trunk')]
                    angle=z['angle'];s=z['sensors']
                m=len(s)
                assert m==a['updates']==(a['steps']+19)//20
                near(s[:,0],.002*np.arange(m))
                # Source's four channels at time zero, checked with quaternion-rotated basis.
                w=y[10:];R=rotate(y[3:7],np.eye(3)).T
                u=ref['template'][0]
                raw=[(R[2,1]+.16*w[0])/.13,(-R[0,1]+.16*w[2])/.10,(-R[2,0]-u[0]+.14*(w[1]-u[1]))/.12,(y[2]-u[2]+.13*(y[9]-u[3]))/.22]
                near(np.array(raw),s[0,1:5])
                beta=np.exp(-.002/.024)
                smooth=lfilter([1-beta],[1.,-beta],np.clip(s[:,1:5],-2.,2.),axis=0)
                delay=np.vstack([np.zeros((25,4)),smooth[:-25]])
                meter['delay_err']=float(max(meter['delay_err'],near(s[:,5:9],delay,1.e-10)))
                outcmd=scale*np.clip(np.column_stack([delay@gain.reshape(2,4).T,(delay*[-1,-1,1,1])@gain.reshape(2,4).T]),-1.,1.)
                meter['gain_err']=float(max(meter['gain_err'],near(outcmd,s[:,9:],1.e-10)))
                meter['reads']+=m;meter['leg_commands']+=a['steps']*58
                if not power:assert a['rms']==a['max_command']==a['delta']==0.
                if stage=='check' and power and arm=='P' and wrap=='original':
                    with np.load(out/'train'/name/'samples.npz') as z:
                        assert np.array_equal(z['trunk'],tr[:len(z['time'])])
                if stage=='check' and power:
                    b=rows[stage,n,key,arm,wrap,g,False]
                    assert b['xml']==a['xml']
                    with np.load(out/stage/b['id']/'trace.npz') as z:
                        assert np.array_equal(z['states'][:10],np.load(folder/'trace.npz')['states'][:10])
            meter['frames']+=len(t);angles=tilt(np.vstack([y[3:7],tr[:,3:7]]))
            near(angles,angle);near(angles.max(),a['angle_max'])
            vz=rotate(tr[:,3:7]/np.linalg.norm(tr[:,3:7],axis=1,keepdims=True),np.array([1.,0.,0.]))[:,2]
            fail=(angles>20.)|(abs(tr[:,1])>1.05)|(tr[:,2]<2.)|(tr[:,7]<=0.)|(abs(vz)>=.38)
            post=t[fail][0] if fail.any() else a['time_s'];near(post,a['pose_time'])
            near(a['speed'],a['distance']/a['time_s'])
            score=post+.2*a['time_s']-.0125*angles.mean()-.2*abs(tr[:,1]).mean()-.20*abs(a['speed']/5.56-1.)-.10*a['rms']-int(bool(a['route'] or a['nonconv']))
            near(a['score'],score)
            if a['time_s']<tmax-1.e-7:assert 'contact abort' in a['stop'] and not a['complete']
            if a['retry']:
                source=(folder/'exception.dat').read_text().splitlines();assert len(source)==a['retry']
                for i,line in enumerate(source):
                    data=(folder/('contact_%03d.bin'%i)).read_bytes()
                    A,b,x0,limits,link=unpack(data)
                    x,e,j,c=solve(A,b,limits,link)
                    diff=abs(x-x0).max()/max(1.,abs(x0).max())
                    it=digest(A.tobytes()+b.tobytes()+limits.tobytes()+link.tobytes())
                    iterlog.append(dict(stage=stage,id=name,sample=i,hash=it,relative=diff,projection=e,calls=c,strict=diff<1.e-6 and e<1.e-8))
                    print('retry',n,i,diff,e,flush=True)
        print(stage,len(table1),flush=True)
    for stage,fname in [('train','training_pairs.csv'),('check','pairs.csv')]:
        for r in readtab(out/fname):
            n=int(r['num']);pair=[rows[stage,n,r['key'],r['arm'],r['wrap'],g,r['on']=='True'] for g in ['box','disk']]
            score=np.array([a['score']for a in pair])
            near(float(r['score']),score.min()+.15*score.mean())
            near(float(r['posture']),min(a['pose_time']for a in pair))
            assert (r['success']=='True')==all(a['success'] for a in pair)
    assert len(rows)==summary['n'] and summary['steps']==meter['steps'] and summary['retry']==len(iterlog)
    if iterlog:
        table(out/'continuation.csv',iterlog)
        meter.update(dict(retry=len(iterlog),distinct=len({it['hash']for it in iterlog}),strict=sum(bool(it['strict'])for it in iterlog),max_diff=float(max(it['relative'] for it in iterlog)),max_root=float(max(it['projection'] for it in iterlog))))
    writej(LOG/'attitude_check.json',dict(meter));print(dict(meter))
if __name__=='__main__':main()
