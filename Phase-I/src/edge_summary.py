"""Post-selection sensitivity of just P20. Interpolate at a common physical time."""
from common import *
import itertools
D=RES/'edge_summary'
def run():
    allcells=[];records=[];series={};sums=[]
    for family in ['fixed','spring']:
        st='edge_'+family
        v=readj(RES/st/'summary.json')
        assert bool(v['spring_damping'])==(family=='spring')
        if v['repairs']:assert readj(RES/st/'independent.json')['n']==v['repairs']
        sums.append(v)
        for src in [st]+(['refine']if family=='fixed' else []):
            cells=[r for r in readtab(RES/src/'cells.csv')if r['case']=='P20'and (src=='refine'or float(r['us'])!=100)]
            data=[r for r in readtab(RES/src/'runs.csv')if r['case']=='P20']
            for c in cells:
                b=c['body'];us=float(c['us']);dt=us*1.e-6
                erp=.2 if family=='fixed' else dt*2.e13/(dt*2.e13+8.e9)
                cfm=1.e-10 if family=='fixed' else 1./(dt*2.e13+8.e9)
                alpha=dict(family=family,source=src,step_us=us,body=b,erp=erp,cfm=cfm,
                           stiffness=erp/(dt*cfm),damping=(1.-erp)/cfm,comparable=c['comparable']=='True',qualified=c['qualified']=='True',
                           passed=c['strict']=='True',peak=float(c['peak']),min_time_s='',repairs='',nonconv='')
                if us!=100:
                    vs=[z for z in data if z['body']==b and float(z['us'])==us]
                    assert len(vs)==4 and len({a['config']for a in vs})==1
                    alpha.update(min_time_s=min(float(r['time_s'])for r in vs),repairs=sum(int(r['repairs'])for r in vs),nonconv=sum(int(r['nonconv'])for r in vs))
                    assert abs(alpha['peak']-max(float(r['peak'])for r in vs))<1.e-10
                    for z in vs:
                        assert abs(float(z['steps'])*dt-float(z['time_s']))<1.e-8
                        if z['mode']!='local':continue
                        x=RES/src/'runs'/z['trial']
                        with np.load(x/'sample.npz')as sam:
                            t=sam['time'];a=sam['trunk'];s=sam['stress'].max(1)
                            assert np.isfinite(a).all()and np.isfinite(s).all()and abs(t[0]-dt)<1.e-9 and np.allclose(np.diff(t),.005)
                            series[family,us,b,z['contact']]=(t,a,s)
                        records.append(dict(family=family,step_us=us,body=b,law=z['contact'],samples=len(t),peak_step=float(z['peak']),
                          peak_sample=s.max(),hash=sha(x/'sample.npz'),path=x.relative_to(RES).as_posix()))
                allcells.append(alpha)
    assert len(allcells)==16 and len(records)==28
    pairs=[]
    for l,u,r,v in [('fixed',50,'fixed',25),('fixed',25,'fixed',12.5),('fixed',12.5,'fixed',6.25),
                     ('spring',50,'spring',25),('spring',25,'spring',12.5)]+[('fixed',h,'spring',h)for h in [50,25,12.5]]:
        for b,g in itertools.product(['RC3B','Stan'],['box','disk']):
            t,A,X=series[l,u,b,g];w,B,Y=series[r,v,b,g]
            x=np.arange(1,2001)*.005;x=x[x<=min(t[-1],w[-1])]
            assert len(x)>0
            shift=np.linalg.norm(np.stack([np.interp(x,t,A[:,i])-np.interp(x,w,B[:,i]) for i in range(3)],axis=1),axis=1)
            ds=np.interp(x,t,X)-np.interp(x,w,Y)
            a=dict(body=b,contact=g,first=l,start_us=u,second=r,end_us=v,until=x[-1],n=len(x),max_mm=shift.max()*1.e3,rms_mm=np.mean(shift**2)**.5*1.e3,
                   first_100mm=x[shift>.1][0] if np.any(shift>.1)else'',s_rms_MPa=np.mean(ds**2)**.5,s_max_MPa=abs(ds).max())
            for h in [1,2,5,10]:a[f'max_{h}s_mm']=float(shift[x<=h].max())*1000 if x[-1]>=h else ''
            pairs.append(a)
    allcells.sort(key=lambda r:(r['family'],-r['step_us'],r['body']))
    table(D/'cells.csv',allcells);table(D/'traces.csv',records);table(D/'differences.csv',pairs)
    s={k:sum(int(z[k])for z in sums)for k in ['n','steps','nonconv','repairs','complete']}
    assert s['n']==40
    s.update(records=len(records),comparisons=len(pairs),fixed=[r['step_us']for r in allcells if r['body']=='RC3B'and r['family']=='fixed'and r['passed']],
             spring=[r['step_us']for r in allcells if r['body']=='RC3B'and r['family']=='spring'and r['passed']])
    writej(D/'summary.json',s);checkpoint('edge_summary',**s);print(s)
if __name__=='__main__':run()
