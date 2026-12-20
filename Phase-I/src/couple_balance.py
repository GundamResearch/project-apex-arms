"""Inertial-frame check of line wrenches. Control variants share their entire input XML."""
from world_balance import *
import world_balance as original
ST=RES/'couple'
def registration():
    method=readj(original.OUT/'protocol.json')
    q=dict(previous=sha(original.OUT/'protocol.json'),rule=sha(ROOT/'docs/绕行力矩.md'),
        control=sha(ROOT/'src/world_balance.py'),code=sha(ROOT/'src/couples.h'),build=sha(ROOT/'tools/build_couple.py'),
        binaries={k:sha(ROOT/'third_party'/f'couple_{k}.exe') for k in ('box','disk')},schedule=method['schedule'],
        branches=method['variants'])
    p=ST/'protocol.json'
    if p.exists():assert readj(p)==q
    else:writej(p,q);checkpoint('couple_lock',sha=sha(p))
    return q
def test(task):
    args=task[:4];bypass=task[4]
    base=ST/'bypass' if bypass else ST
    rec=original.trial(args,base,'couple',bypass)
    ident='_'.join(args[:3]);p=base/args[3]/ident
    summary=readtab(p/'wrench_summary.csv')[0]
    data=readtab(p/'couples.csv')
    assert len(data)==int(summary['muscles'])==78 and int(summary['passive'])==int(bypass)
    assert len({r['muscle'] for r in data})==78
    assert all(int(r['n'])==rec['steps'] for r in data)
    m=sum(float(r['applied_J']) for r in data)
    assert math.isclose(m,float(summary['correction_J']),abs_tol=1.e-6)
    if bypass:
        assert m==0. and float(summary['added_Nm'])==0.
        with np.load(p/'impulses.npz') as q:
            net=np.array([[r[c] for c in ('ix','iy','iz')] for r in data],float).sum(0)
            # Net force of each route must vanish, so local and fixed-world torques coincide.
            diff=norm(q['extra'][:,9:12].sum(0)-net)
            assert diff<1.e-5,(diff,ident)
    top=max(data,key=lambda r:float(r['torque_rms']))
    bykind={f'rms{j}':max([float(r['torque_rms']) for r in data if int(r['type'])==j]) for j in range(3)}
    v=dict(**rec,passive=bypass,max_force=float(summary['Fmax']),error_Nm=float(summary['error_Nm']),
         correction_J=float(summary['correction_J']),max_corr_Nm=float(summary['added_Nm']),tangent_error_Nm=float(summary['link_error_Nm']),
         dual=sum(int(r['dual']) for r in data),**bykind,top=top['muscle'])
    assert v['max_force']<1e-4 and v['tangent_error_Nm']<1e-4,(v['max_force'],v['tangent_error_Nm'])
    assert v['error_Nm']<1e-4,v['error_Nm']
    return v
def main(n):
    t=time.perf_counter()
    fb.set_reference();protocol=registration();data=[]
    with Meter('couples',.5) as m,ThreadPoolExecutor(n) as pool:
        for variant,bypass,count in [('free',True,4),('hinge',True,4),('free',False,32),('hinge',False,32)]:
            label=('bypass_' if bypass else '')+variant
            m.stage=label
            batch=[(*params,variant,bypass) for params in protocol['schedule'][:count]]
            rows=list(pool.map(test,batch))
            table(ST/(label+'.csv'),rows)
            data.extend(rows)
            print('verified',label,len(rows),'force',max(x['max_force'] for x in rows),'moment',max(x['error_Nm'] for x in rows),flush=True)
    assert len(data)==72
    pairs=[]
    for r in data:
        mode=r['mode'];ident='_'.join([r['key'],r['control'],r['contact']])
        a=readj(original.OUT/mode/ident/'audit.json')
        assert r['xml']==a['xml']
        if r['passive']:
            assert r['sha256_tick']==a['sha256_tick'] and r['sha256_aux']==a['sha256_aux']
            continue
        stat=dict(key=r['key'],control=r['control'],contact=r['contact'],mode=mode)
        for field in ('time_s','peak','valid','speed','complete','angle_max','tilt10','H_max_Nms','plus_pairs_Nms','hinge_rms_Nm','work_center','head_Ns','tail_Ns'):
            stat[field]=r[field];stat['prior_'+field]=a[field]
        stat['pair']=a['valid'] and r['valid']
        stat['delta']=r['peak']-a['peak'] if stat['pair'] else None
        pairs.append(stat)
    table(ST/'paired.csv',pairs)
    p=dict(n=len(data),bypass=sum(int(r['passive']) for r in data),steps=sum(r['steps'] for r in data),points=sum(r['points'] for r in data),
      frames=sum(r['frames'] for r in data),nonconv=sum(r['nonconv'] for r in data),elapsed=time.perf_counter()-t,
      max_error=max(r['error_Nm'] for r in data),max_force=max(r['max_force'] for r in data),max_tangent_error=max(r['tangent_error_Nm'] for r in data),
      valid={k:sum(r['valid'] for r in pairs if r['mode']==k) for k in ['free','hinge']},protocol=sha(ST/'protocol.json'))
    writej(ST/'summary.json',p);checkpoint('couple',**p);print(p)
if __name__=='__main__':
    a=ArgumentParser();a.add_argument('--threads',type=int,default=5)
    main(a.parse_args().threads)
