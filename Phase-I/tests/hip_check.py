"""Check final free-body attempts from XML, causal drive states, ranks and linear systems."""
from world_cases import *
from launch import prescribe,initial,digest
from scipy.signal import lfilter
from retry_independent import unpack,solve
from collections import Counter
OUT=RES/'hip'
OLD=RES/'attitude'
def direct(xml,names):
    root=ET.fromstring(xml);order=[b.get('ID')for b in root.findall('BODY')]
    x,m,I=load_bodies(xml,order)
    def point(entry):
        words=entry.split();i=order.index(words[0])
        return x[i,:3]+rotate(x[i,3:7],np.array(words[1:],float))
    v=np.zeros(len(names))
    for g in root.findall('MUSCLE'):
        if g.get('OriginBodyID')!='Trunk' or 'Thigh' not in g.get('InsertionBodyID') or g.get('Strap')!='TwoPoint':continue
        name=g.get('ID');link=('Left' if name.startswith('L')else'Right')+'HipJoint'
        h=point(root.find("JOINT[@ID='"+link+"']").get('HingeAnchor'))
        a=point(g.get('Origin'))-h;b=point(g.get('Insertion'))-h
        v[names.index(name)]=np.sign(a[2]*b[0]-a[0]*b[2])
    return v
def verify(partial=False):
    plan=readj(OUT/'protocol.json');raw=(OUT/'input.f64').read_bytes()
    assert digest(raw)==plan['input'] and raw[:-624]==(OLD/'input.f64').read_bytes()
    buf=np.frombuffer(raw[-624:],dtype='<f8')
    assert sum(buf!=0)==12
    z=np.load(OLD/'targets.npz');names=list(z['names'])
    memo={};order={};index={};systems=[];meter=Counter()
    for k,s in itertools.product(plan['targets'],'PQ'):
        xml=initial(k,s)[0];assert np.array_equal(direct(xml,names),buf)
        keys=[v.get('ID')for v in ET.fromstring(xml).findall('BODY')]
        order[k,s]=keys;index[k,s]=load_bodies(xml,keys)
    genes=readtab(OUT/'genomes.csv');train=readtab(OUT/'training_pairs.csv')
    X={int(q['num']):np.array([float(q['x%d'%i]) for i in range(15)])for q in genes}
    assert np.max(np.abs(list(X.values())))<=1.
    def elite(k,num):
        return [int(q['num'])for q in sorted([r for r in train if r['key']==k and int(r['num'])<=num],key=lambda r:(-float(r['score']),int(r['num'])))[:10]]
    for q in genes[96:]:
        t=int(q['num']);u=96+(int(q['block'])-1)*32;r=elite(plan['targets'][int(t-u>16)],u)
        assert 1<=t-u<=32 and int(q['parent']) in r and int(q['mixed'])in r
    if not partial:
        lock=readj(OUT/'selection.json')
        assert lock['protocol']==sha(OUT/'protocol.json') and lock['genomes']==sha(OUT/'genomes.csv') and lock['cells']==sha(OUT/'training_pairs.csv')
        assert len(X)==1248
        assert lock['elites']=={k:elite(k,1248)[:8]for k in plan['targets']} and lock['panel']==sorted(set(sum(lock['elites'].values(),[])))
    records={}
    for stage in (['train'] if partial else ['train','check']):
        for item in readtab(OUT/(stage+'.csv')):
            folder=OUT/stage/item['id'];a=readj(folder/'audit.json')
            k,s,n,mode=a['key'],a['arm'],a['num'],a['mode']
            law=a['contact'];wrap=a['wrap'];tag=(stage,n,k,s,law,wrap,mode)
            assert tag not in records;records[tag]=a
            assert item['id']==a['id'] and item['token']==a['token'] and int(item['steps'])==a['steps']
            assert a['target']==(5.5 if stage=='train' else 10.)
            near(a['steps']*.0001,a['time_s'])
            meter['steps']+=a['steps'];meter[stage]+=1
            if (k,s,n) not in memo:
                xml=prescribe(k,s,X[n][:3])[0];assert b'TrunkFloatingHinge' not in xml
                b,m,I=load_bodies(xml,order[k,s]);B,M,J=index[k,s]
                assert np.array_equal(b[:,:7],B[:,:7]) and np.array_equal(m,M) and np.array_equal(I,J)
                E=calc(B,M,J)[3];err=abs(calc(b,m,I)[3]/E-1.)
                assert err<1.e-12;meter['energy_err']=max(meter['energy_err'],float(err))
                memo[k,s,n]=digest(xml),b[order[k,s].index('Trunk'),3:7]
            expected,q=memo[k,s,n];assert expected==a['xml']
            gain=X[n][3:].copy()
            if mode=='off':gain[:]=0.;assert a['max_command']==0.
            if mode=='base':gain[-4:]=0.
            assert digest(raw+gain.astype('<f8').tobytes())==a['code'] and 0<=a['rms']<=a['max_command']<.15000001
            if stage=='train':
                with np.load(folder/'samples.npz')as z:t=z['time'];tr=z['trunk'];angle=z['angle']
                if n<=16:
                    p=OLD/'check'/f"B{a['prior']:03}_{k}_original_{law}_P_on"/'trace.npz'
                    with np.load(p)as old:
                        assert np.array_equal(old['states'][:,list(old['bodies']).index('Trunk')],tr)
                    meter['baselines']+=1
            if stage=='check' or a['complete']:
                xml=gzip.decompress((folder/'configuration.xml.gz').read_bytes());assert digest(xml)==expected
                with np.load(folder/'trace.npz')as z:
                    t=z['time'];tr=z['states'][:,list(z['bodies']).index('Trunk')];angle=z['angle'];S=z['sensors'];poses=z['states'][:10]
                if stage=='check' and mode!='off':
                    control=records[stage,n,k,s,law,wrap,'off']
                    assert control['xml']==a['xml']
                    with np.load(OUT/stage/control['id']/'trace.npz')as old:assert np.array_equal(poses,old['states'][:10])
                if stage=='check' and mode=='full' and wrap=='original' and s=='P':
                    with np.load(OUT/'train'/a['id']/'samples.npz')as z:assert np.array_equal(z['trunk'],tr[:len(z['time'])])
                assert S.shape==((a['steps']+19)//20,15)
                meter['measurements']+=len(S);meter['leg_commands']+=58*a['steps']
                beta=math.exp(-.002/.024)
                d=np.pad(lfilter([1.-beta],[1.,-beta],np.clip(S[:-25,1:5],-2.,2.),axis=0),((25,0),(0,0)))
                near(S[:,0],np.arange(len(S))*.002)
                meter['delay_err']=max(meter['delay_err'],float(near(S[:,5:9],d,1.e-10)))
                output=.15*np.clip(np.column_stack([p@gain.reshape(3,4).T for p in (d,d*[-1,-1,1,1])]),-1.,1.)
                meter['command_err']=max(meter['command_err'],float(near(output,S[:,9:],1.e-10)))
            meter['frames']+=len(t)
            angles=tilt(np.vstack([q,tr[:,3:7]]));near(angles,angle)
            axis=rotate(tr[:,3:7]/np.linalg.norm(tr[:,3:7],axis=1,keepdims=True),np.array([1.,0.,0.]))[:,2]
            fail=(angles>20.)|(abs(tr[:,1])>1.05)|(tr[:,2]<2.)|(tr[:,7]<=0.)|(abs(axis)>=.38)
            post=t[fail][0] if fail.any()else a['time_s'];near(post,a['pose_time'])
            near(a['speed'],a['distance']/a['time_s'])
            score=post+.2*a['time_s']-.0125*angles.mean()-.2*abs(tr[:,1]).mean()-.20*abs(a['speed']/5.56-1.)-.10*a['rms']-int(bool(a['route'] or a['nonconv']))
            near(a['score'],score)
            if not a['complete']:assert 'contact abort'in a['stop']
            if a['retry']:
                logs=(folder/'exception.dat').read_text().splitlines()
                assert len(logs)==a['retry']
                for i,line in enumerate(logs):
                    A,b,x0,bounds,links=unpack((folder/('contact_%03d.bin'%i)).read_bytes())
                    x,e,it,work=solve(A,b,bounds,links)
                    diff=abs(x0-x).max()/max(1.,abs(x0).max())
                    systems.append(dict(stage=stage,id=a['id'],sample=i,root_error=e,relative=diff,iterations=it,calls=work,
                       hash=digest(A.tobytes()+b.tobytes()+bounds.tobytes()+links.tobytes()),strict=diff<1.e-6 and e<1.e-8))
        print(stage,len(records),len(systems),flush=True)
        for row in (train if stage=='train' else readtab(OUT/'pairs.csv')):
            group=[records[stage,int(row['num']),row['key'],row['arm'],law,row['wrap'],row['mode']]for law in ['box','disk']]
            score=[x['score']for x in group]
            near(float(row['score']),min(score)+.15*np.mean(score));near(float(row['posture']),min(x['pose_time']for x in group))
            assert (row['success']=='True')==all(x['success']for x in group)
    if not partial:
        summ=readj(OUT/'summary.json')
        assert summ['n']==len(records) and summ['steps']==meter['steps'] and meter['baselines']==64 and len(systems)==summ['retry']
        if systems:
            table(OUT/'continuation.csv',systems)
            meter.update(dict(retry=len(systems),strict=sum(bool(x['strict'])for x in systems),distinct=len({x['hash']for x in systems}),
                    max_diff=float(max(x['relative']for x in systems)),max_root=float(max(x['root_error']for x in systems))))
        writej(LOG/'hip_check.json',dict(meter))
    print(dict(meter))
if __name__=='__main__':verify('--partial'in sys.argv)
