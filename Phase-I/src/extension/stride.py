"""Engineering branch based on prescribed joint-level motion, subject to torque limits."""
from frontal import *
def command(gain=1.,damp=1.,cap=1.,pitch=0.,pitch_rate=0.):
    u=np.zeros(48)
    u[:3]=[100001,25,PERIOD]
    u[4:8]=np.array([650.,450.,200.,55.])*gain
    u[8:12]=np.array([36.,18.,6.,1.3])*damp
    u[12:16]=np.array([30.,22.,12.,5.])*cap
    u[16:18]=pitch,pitch_rate
    return u
def plan(stage,i,p,h,law,target=5.,**kwargs):
    o=item(stage,i,H=h,target=target,law=law,**kwargs)
    o['pin']=p
    return o
def baseline():
    one=plan('record',0,np.zeros(48),parent(0),'box',10.,record=True)
    r=run([one],1,'record')[0]
    with np.load(BASE/'record'/r['id']/'trace.npz')as z,np.load(RES/'factorial/ode/Stan-H0_P00_box_local/trace.npz')as u:
        for k in ['time','states','energy','stress','grf']:assert np.array_equal(z[k],u[k]),(k,np.max(abs(z[k]-u[k])))
    print('Hinged recording fully matches nominal S4',r['steps'],flush=True)
def test(n):
    runlist=[]
    for i,(gain,cap,pitch)in enumerate([(0,0,0),(.22,1,0),(.6,1,0),(1.25,1,0),(2.4,1,0),(1.25,1,260),(.5,1,300),(3.,2,500)]):
        for k in range(3):
            H=parent(0).copy()if k==0 else parent(626).copy()
            if k==1:H[3:]=0
            command0=command(gain,gain**.65,cap,pitch,pitch*.22)
            for law in ['box','disk']:runlist.append(plan('tracking',10*i+k,command0,H,law,record=True))
    data=run(runlist,n,'tracking',False)
    for v in data[::2]:
        g=[r for r in data if v['number']==r['number']]
        print(v['number'],*[round(r['posture'],3)for r in g],*[round(v[u],3)for u in ['speed','angle_max','y_max','power_kW','pos_J','fd']],flush=True)
    for r in data:
        if r['number']==0:
            a=np.load(BASE/'tracking'/r['id']/'trace.npz')
            b=np.load(RES/'world/free'/('Stan-H0_S4_'+r['law'])/'trace.npz')
            assert all(np.array_equal(a[k],b[k])for k in ('states','energy'))
    print('No assistance reproduces the original unrestrained trajectories.')
if __name__=='__main__':
    if '--record'in sys.argv:baseline()
    if '--pilot'in sys.argv:test(int(sys.argv[-1]))
