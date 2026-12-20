"""Descriptive linear-response map, including breakdown of a few-mode approximation."""
from response import *
from panel import path_test
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,time
FINE_F=np.round(np.arange(.50,.9201,.005),6)
H=(0,12,40,80,160,320,600)
L=70
R=OUT/'response'
def one(item):
    f,kind=item
    style={'ends':Food(),'log':Food(11,1.),'partial':Food(11,.25)}[kind]
    w=replace(BASELINE,heavy=float(f))
    m=Population(w,COARSE,style)
    snap,cycles,defect=steady(m)
    T=Tangent(m,snap)
    y,err=T.susceptibility()
    response,step=order_transfer(T,H,L)
    direct_test=direct(m,snap,0.,H,L,step=1.e-4)
    nonlinear=direct(m,snap,0.,H,L,step=1.)
    onset=direct(m,Native(m,has_simd()).run(np.zeros(100)),0.,H,L,step=1.)
    slopes=(T.gradient()@y)
    rec=dict(f=f,spectrum=kind,cycles=cycles,residual=defect,slope=slopes,
        x=m.stats(snap)['x'],sd=m.stats(snap)['sd_x'],solve_error=err,paired_max_error=float(np.max(abs(response-direct_test))),
        cost_population_updates=cycles+6*(max(H)+2*L)+100)
    modes=[];rows=[]
    # Odd targets sometimes split a conjugate pair. Try several subspaces
    # and report failures. Do not invent modes if the eigensolver fails.
    ok=False
    for nm in (12,13,14,16):
        try:
            lam,weight,lerr,rerr=T.modal(nmode=nm)
            if np.max(abs(np.sort_complex(lam)-np.sort_complex(lam.conj())))>1.e-6:continue
            ok=True
            break
        except (ArithmeticError,ArpackNoConvergence):continue
    rec['valid_modes']=ok
    if ok:
        rec.update(leading=abs(lam[0]),tau=-1./np.log(abs(lam[0])),num_modes=len(lam),left_right_error=lerr,vector_error=rerr)
        approx=(lam[None,:]**np.asarray(H)[:,None])*(((1-lam**L)**2)*weight/(1-lam))
        approx=approx.real
        rise=approx.sum(1)
        for j,v in enumerate(lam):
            modes.append(dict(f=f,spectrum=kind,idx=j,real=float(v.real),imag=float(v.imag),abs_eig=abs(v),period=-1/np.log(abs(v)),
                impulse_re=weight[j].real,impulse_im=weight[j].imag,static_re=(weight[j]/(1-v)).real,**{'c_'+str(h):approx[i,j] for i,h in enumerate(H)}))
    else:rise=np.full(len(H),np.nan)
    for j,h in enumerate(H):
        rows.append(dict(f=f,spectrum=kind,h=h,exact=response[j],replay_epsilon=direct_test[j],finite=nonlinear[j],early=onset[j],
            dominant=rise[j],delay_ratio=tau_max(L,h),fraction=response[j]/slopes))
    return rec,rows,modes,step
def main():
    R.mkdir(exist_ok=True,parents=True)
    dump(R/'tangent_checks.csv',verify())
    plan=[(p,style) for style in ('ends','partial','log') for p in FINE_F]
    t=time.perf_counter()
    output=[]
    jobs=int(os.environ.get('APEX_JOBS',6))
    with ProcessPoolExecutor(jobs) as pool:
        for i,q in enumerate(pool.map(one,plan)):
            output.append(q)
            if i%20==0:
                print(i,len(plan),round(time.perf_counter()-t,2),flush=True)
                put(R/'progress.json',dict(n=i+1,total=len(plan)))
    a,b,c,e=zip(*output)
    for key,table in [('stationary',a),('paired',sum(b,[])),('modes',sum(c,[]))]:
        df=pd.DataFrame(table)
        df.to_csv(R/(key+'.csv'),index=False)
        if key=='stationary':print(df.groupby('spectrum').agg({'residual':'max','solve_error':'max','paired_max_error':'max','valid_modes':'sum','tau':'max'}))
    np.savez_compressed(R/'step.npz',shifts=np.stack(e),f=[v[0] for v in plan],spectrum=[v[1] for v in plan])
    put(R/'progress.json',dict(n=len(plan),total=len(plan),jobs=jobs,elapsed=time.perf_counter()-t,finished=utc()))
if __name__=='__main__':main()
