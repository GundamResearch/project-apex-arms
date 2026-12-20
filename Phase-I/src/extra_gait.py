"""μ = .85, using original retained states and independent exact filtered section loads."""
from lab_data import *
import margin_capture as cap
from validation_data import refresh
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor
SPECS={
 'Stan-H0':('StanP','Stan','参考 P','原始形态，μ = 0.85。'),
 'MD3TC5-H0':('MD3TC5','MD3TC5','H0 三腔','三内腔跖段。保持 H0 头躯，仍有浅交叠。'),
 'MD5TC2-C2':('MD5TC2','MD5TC2','C2 三腔','组合 C2 头躯。三内腔跖段，仍有浅交叠。'),
 'RC3B-H0':('RC3B','RC3B','H0 净空','从 MD3TC5 继续调整股段。名义六截面未丢失原正净空。')}
def pack_case(task):
    key,c,g=task
    label,name,sub,desc=SPECS[key]
    test=c+'_'+g
    id=label+'_'+test
    p,q=cap.registry(key,c,g)
    original=readj(p/'meta.json');a=np.array(original['a'])
    rig=rigdata(a)
    state=dict(np.load(q/'trace.npz'))
    names=list(state['shafts']);assert list(cap.pa.bones)==BONES
    assert len(state['time'])==2001
    t=state['time'];analysis={};blocks={};metadata=[];record={};where={};sig={'l':[],'p':[]}
    for m,short in zip(cap.MODES,('p','l')):
        path,folder=cap.registry(key,c,g,m);where[m]=folder.relative_to(ROOT).as_posix()
        orig=readj(folder/'meta.json');r=orig.get('summary',orig)
        if (folder/'trace.npz').is_file():assert np.array_equal(np.load(folder/'trace.npz')['states'],state['states'])
        required=['time_s','steps','mean_mps','travel_m','completed','upright','mass_kg','peak_MPa','peak_N_BW','metabolic_J','mechanical_J','route_samples']
        sample={f:r[f] for f in required}
        assert sample['completed'] and sample['upright'] and not sample['route_samples']
        rate=sample['mechanical_J']/sample['mass_kg']/sample['travel_m']
        assert abs(rate-r.get('mechanical_COT',r.get('cost',0.)))<1.e-9
        sample.update(target_s=10.,mechanical_COT=rate,period=original['summary']['period'],reason='pass' if r['peak_MPa']<=100. else 'overload',
            MPa=[r['peak'+str(names.index(n))] for n in BONES],peakt=[r['time'+str(names.index(n))] for n in BONES])
        sample['pass']=sample['peak_MPa']<=100.
        assert sample['pass']==r.get('structural',r.get('pass'))
        record[short]=sample
    for f in ['travel_m','mean_mps','mechanical_J','time_s','steps']:
        assert abs(record['p'][f]-record['l'][f])<1.e-7
    for j,(nm,board,load) in enumerate(cap.streams(key,c,g)):
        assert nm==BONES[j]
        mat,pitch,ctr=board
        y,x=np.where(mat);assert max(mat.shape)<=255
        pt=(np.c_[x,y]+.5-ctr)*pitch
        G=np.c_[np.ones(len(pt)),pt[:,1],-pt[:,0]]
        B=np.linalg.solve((G.T@G)*pitch.prod(),G.T).T*1.e-6
        boundary=ConvexHull(pt).vertices
        blocks[f'xy{j}']=np.c_[x,y].astype('u1')
        blocks[f'B{j}']=B.astype('f4');blocks[f'e{j}']=boundary.astype('u2')
        metadata.append(dict(size=float(pitch[0]),sy=float(pitch[1]),area=pitch.prod()*len(x),ctr=ctr-.5,span=np.ptp(pt,axis=0)+pitch,N=len(pt)))
        filtered=sosfilt(butter(2,5.,fs=1.e4,output='sos'),load[:,:,:3],axis=0)
        for v,axis in enumerate(['p','l']):
            L=filtered[:,v].copy()
            hh=L[ConvexHull(L).vertices]
            raw=(hh[:,None,:]*B[boundary][None,:,:]).reshape(-1,3)
            vv=ConvexHull(np.r_[raw,-raw]).vertices
            support=raw[np.unique(vv%len(raw))]
            blocks[axis+str(j)]=L[::50].astype('f4')
            blocks['max'+axis+str(j)]=support.astype('f4')
            check=abs(support.sum(1)).max()
            assert abs(check-record[axis]['MPa'][j])<1.e-6
            sig[axis].append(abs(L[::50]@B[boundary].T).max(1))
    for mode in ['p','l']:
        signal=np.array(sig[mode]).T
        blocks0=signal.astype('f4')
        analysis[mode]=blocks0
        if mode=='l' or (ROOT/where['published']/'trace.npz').is_file():
            backed=np.load(ROOT/where['published' if mode=='p' else 'local']/'trace.npz')['stress']
            error=np.max(abs(signal-backed[:,[names.index(n) for n in BONES]]))
            assert error<1.e-6,error
    movie,detail=pack_motion(label,test,where,state,t,record,analysis,rig['mass'])
    sections=pack('sections_'+id,blocks,metadata)
    an=dict(a=a,label=name,sub=sub,description=desc+' 三维骨架示意外形，材料几何见截面页。',area=evaluate(a,detail=True)['area'],
        rig=rig,extra=True,key=key,clips={})
    title=c+' · '+('原接触' if g=='box' else '圆盘')+' 0.85'
    return label,test,title,an,detail,movie,sections
def run():
    actors={};trials={};valid=[];t0=time.perf_counter()
    tasks=[(k,c,g) for k,c in cap.TARGETS for g in cap.CONTACT]
    with Meter('extra_gait',.35) as met,ThreadPoolExecutor(2) as pool:
        met.stage='pack'
        for name,test,title,an,detail,movie,section in pool.map(pack_case,tasks):
            actors.setdefault(name,an)['clips'][test]=detail
            trials[test]=title
            valid.append(dict(id=name,test=test,gait_file=movie['path'],sections_file=section['path'],frames=detail['frames'],peak_P=detail['p']['peak_MPa'],peak_L=detail['l']['peak_MPa']))
    (AS/'supplement.js').write_text('window.APEX.motionExtras='+slim(actors)+';Object.assign(window.APEX.tests,'+slim(trials)+');','utf8')
    table(RES/'margin/lab_plays.csv',valid)
    refresh()
    stats=dict(actors=len(actors),motions=len(valid),frames=sum(r['frames'] for r in valid),seconds=time.perf_counter()-t0)
    writej(RES/'margin/lab.json',stats);print(stats)
if __name__=='__main__':run()