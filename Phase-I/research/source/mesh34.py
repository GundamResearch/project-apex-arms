"""Mesh sensitivity after the 31b result. Identical equations to solid29.
Offload reconstruction factors to host RAM so there is no VRAM eviction.
"""
import make29 as m
from solid29 import *
from freeze31 import fixed31,map31
from pathlib import Path
import sys
def staged(pair,nt,nr,h,levels,D,gpu=True):
    """Condense an identical stack via reflection and repeated doubling.
    If Z reflects axial displacement, K=[[A,B],[B.T,Z A Z]], B.T=Z B Z.
    The eliminated layer equals F u_left + Z F Z u_right.
    K is never regularized, boundary conditions are imposed at the plates.
    """
    t0=time.perf_counter();xp,host,solve=backend(gpu)
    if gpu:xp.get_default_memory_pool().free_all_blocks()
    z,con=geometry(pair,nt,nr)
    m=3*len(z)
    a,b,c,geo=integrate(D,z,con)
    a=xp.asarray(a);b=xp.asarray(b);c=xp.asarray(c)
    g,w=leggauss(3);N,P=basis1(g)
    H=N.T@(w[:,None]*N)*(h*.5)
    L=N.T@(w[:,None]*P)
    W=P.T@(w[:,None]*P)*(2/h)
    R=xp.asarray(plate(z))
    signs=xp.asarray(np.tile([1.,1.,-1.],len(z)))
    def flip(y):return signs[:,None]*y*signs
    def pairK(i,j):return H[i,j]*a+L[i,j]*b+L[j,i]*b.T+W[i,j]*c
    A=pairK(0,0);B=pairK(0,2);E=pairK(0,1);M=pairK(1,1)
    del a,b,c
    stack=[];stats=[];results={}
    for step in range(max(levels)+1):
        F=-solve(M,E.T.copy())
        # Check columns from both ends and the interior of the retained block.
        k=xp.asarray(np.linspace(0,m-1,min(14,m),dtype=int))
        err=float(xp.max(xp.abs(M@F[:,k]+E.T[:,k]))/xp.max(xp.abs(E)))
        assert err<1e-9
        A=A+E@F
        G=flip(F)
        if step==0:B=B+E@G
        else:B=E@G
        sym=float(xp.maximum(xp.max(xp.abs(A-A.T)),xp.max(xp.abs(B-flip(B.T))))/xp.max(xp.abs(A)))
        assert sym<1.e-8
        A=(A+A.T)*.5;B=(B+flip(B.T))*.5
        stack.append(host(F))
        stats.append((err,sym))
        if step in levels:
            assert step>=1
            K=host(R.T@flip(A)@R)
            middle=G@R
            # Recover displacements of the near-centre element layers from both sides.
            l=xp.zeros_like(R);r=R
            for Lh in stack[:-1][::-1]:
                lower=xp.asarray(Lh)
                rev=flip(lower)
                l=lower@l+rev@middle
                r=lower@middle+rev@r
                del rev,lower
            # 'l' and 'r' are element midpoints at +/- h/2. The adjacent
            # element endpoint layers needed for the one-sided derivatives
            # are also obtained from the same condensation tree.
            left=xp.zeros_like(R);right=R
            for Lh in stack[1:-1][::-1]:
                lower=xp.asarray(Lh)
                rev=flip(lower)
                left=lower@left+rev@middle
                right=lower@middle+rev@right
                del rev,lower
            dm=(left-4*l+3*middle)/h
            dp=(-3*middle+4*r-right)/h
            data=dict(z=z,con=con,K=K,u=host(middle),dm=host(dm),dp=host(dp),D=D,geometry=geo,
                      solve_error=max(q[0]for q in stats),symmetry=max(q[1]for q in stats),span=2**step*h,
                      cells=len(con)*2**step,dofs=m*(2*2**step+1),m=m,wall_s=time.perf_counter()-t0)
            results[step]=data
        E=B
        M=A+flip(A)
        del G,F
    return results

def staged34():
    m.block29=staged
    m.fixed27=fixed31;m.map27=map31
    m.GROUPS29.update(e=(160,6,9),f=(192,6,9))
def check():
    staged34()
    b='X31';d=fixed31(b,5)
    old=m.read29(b,5,'d')
    upd=[staged(d['sec'][0],128,5,1100/512,[9],elasticity(),True)[9]]
    t=np.linspace(-1.,1.,5)
    pos,x=m.result(old,(t,t))
    z,y=m.result(upd,(t,t))
    err=np.max(np.abs(x-y),axis=(0,1))/np.max(np.abs(x),axis=(0,1))
    print('offload check d',err)
    assert abs(pos-z).max()<1.e-9 and err.max()<1.e-8
    m.djson('34_staging.json',dict(body=b,grid='d',max_relative_by_column=err.tolist(),max_coordinate_mm=float(abs(pos-z).max())))
def run(grid,selection):
    staged34()
    with m.Meter('34_mesh_'+grid,.9)as meter:
        t=time.perf_counter();tab=[]
        for b in selection:
            for j in (5,3):
                meter.stage=b+'_'+m.REGIONS[j]
                tab+=m.build(b,j,grid)
                m.csvout('34_build_'+grid+'.csv',tab)
        print('refinement',grid,len(tab),'maximum imbalance',max(x['balance']for x in tab),'time',time.perf_counter()-t)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:run(sys.argv[1],sys.argv[2:])
