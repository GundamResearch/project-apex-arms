"""Choose by a prespecified search objective, then fix finite Laurent contours.
No seeded held-out trajectories are used to construct or rank these shapes.
"""
from annulus23 import *
def alljobs():
    return csvin('22_sweep1.csv')+csvin('22_sweep2.csv')
def preferred(j,cap):
    rows=[r for r in alljobs()if int(r['j'])==j and float(r['cap'])==cap and int(r['valid'])]
    return min(rows,key=lambda z:(float(z['checked_rho']),z['id']))
def frontier():
    data=[]
    for j in REGIONS:
        for cap in CAPS:
            tr=preferred(j,cap)
            f,x=readopt(tr['id'])
            sec=f.curves(x)
            aa=family(j,int(tr['kind']),3).evaluate(x)
            q0=np.vstack([aa['B']])
            ratios={str(w):ratio_fast(q0,target(j,(float(w),),224))[0]for w in sorted(SIGMAS)}
            enclosed=sum(p[0].geometry()[0]for p in sec)
            ref=sum(polygon(p[0])[0]for p in outlines('S',j))
            data.append(dict(region=REGIONS[j],cap=cap,id=tr['id'],calls=int(tr['calls']),optimizer_status=int(tr['success']),
                guard=float(tr['full_guard']),support=float(tr['support']),wall=float(tr['wall']),gap=float(tr['gap']),
                radius=float(tr['min_radius']),enclosed=enclosed,relative_enclosed=enclosed/ref,J=aa['J'],
                worst=max(ratios.values()),min_factor=1/max(ratios.values()),**ratios))
    csvout('22_frontier.csv',data)
    for r in data:print(r['id'],'outer %.3f gross %.3f factor %.4f'%tuple(r[k]for k in ['support','relative_enclosed','min_factor']))
def build():
    specs={};rows=[]
    for j in REGIONS:
        preferred_id=preferred(j,1.2)['id']
        F,x=readopt(preferred_id)
        for b in ('S5','S15','C'):
            if b=='C':
                v=F.curves(x);K=192 if j==5 else 256
            else:
                v=sections('S',j,float(b[1:]));K=256 if b=='S5'else 96
            spec,rec=mapping(v,j,K,n=1024,sample=16384)
            key=b+'_'+REGIONS[j]
            specs[key]=spec
            assert rec['star']>.35 and rec['displacement']<.01
            d=tofield(spec)
            sec=d['sec']
            assert abs(d['A']-AREAS[j])<1.e-6 and abs(d['c'])<1.e-9
            for a,pair in zip(spec['areas'],sec):
                assert abs(props(pair)[0]-a)<1e-6
            geo=audit(sec)
            guard=-1.
            if b=='C':
                # Direct radial test on dense samples independent of the discovery family.
                E=envelope(j)
                guards=[]
                for pair in sec:
                    q=pair[0];o=q.c[len(q.c)//2]
                    g=q.grid(16384,0)[0]
                    assert (xy(g)@E.T).max()<1.20
                    tree=obs_tree(j);val,ind=tree.query(xy(g))
                    # Every witness must be outside in polar coordinates.
                    a=np.angle(g-o)%(2*np.pi)
                    k=np.argsort(a)
                    R=np.interp(np.angle(obs(j)-o),a[k],abs(g[k]-o),period=2*np.pi)
                    assert min(abs(obs(j)-o)-R)>5.
                    guards.append(val.min()-sum(abs(q.c*q.k))*np.pi/len(g))
                guard=min(guards)
                assert guard>5. and geo['min_wall_mm']>15. and geo['radius_min_mm']>10.
                if j==3:assert geo['gap_mm']>5.
            ext=max((xy(p[0].grid(8192,0)[0])@envelope(j).T).max()for p in sec)
            ref=sum(polygon(p[0])[0]for p in outlines('S',j))
            gross=sum(p[0].geometry()[0]for p in sec)
            # Direct comparison with the unmodified radial or Gaussian representation.
            sample=solve_all(v,.55)
            mismatch=abs(sample['J']/d['J']-1)
            checks=validation(spec,{'S5':.40,'S15':.68,'C':1.05}[b])
            print('independent',key,checks['n'],checks['delta_J'],checks['delta_tau'])
            assert checks['delta_J']<1.e-8 and checks['delta_tau']<2e-6
            rows.append(dict(key=key,body=b,region=REGIONS[j],source=preferred_id if b=='C' else 'S'+b[1:],
               order=K,match_mm=rec['displacement'],min_angular=rec['star'],J=d['J'],J_shift=mismatch,
               J_check=checks['delta_J'],shear_check=checks['delta_tau'],guard=guard,support=ext,exterior_area=gross,
               gross_vs_native=gross/ref,**geo))
            print(key,K,'match %.6g mm, J vs Nyström %.2g peak shear gap %.2g, gross %.3f'%(
                rec['displacement'],checks['delta_J'],checks['delta_tau'],gross/ref),flush=True)
    csvout('23_maps.csv',rows)
    payload=dict(format='APEX Laurent annulus / v1',scale=SCALE,coordinates='mm',sections=specs)
    p=OUT/'23_contours.json'
    if p.exists():assert jread(p)==payload
    else:djson(p,payload)
    print('frozen',sha(p),flush=True)
def spec23(body,j):
    return jread('23_contours.json')['sections'][body+'_'+REGIONS[j]]
@lru_cache(None)
def fixed(body,j,n=4096):
    return tofield(spec23(body,j),n)
if __name__=='__main__':frontier();build()
