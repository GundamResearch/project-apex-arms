"""Independent sparse 3-D assembly with no repeated-cell reduction.

For small cylinders the 81 by 81 volume stiffnesses are integrated from
physical gradients at 4 x 4 x 3 quadrature. All six right-hand sides are
solved at once. Compare cap compliance and recovered centre deformations
against the repeated-block GPU solver. No independently meshed claim.
"""
from make29 import *
from scipy import sparse
from scipy.sparse.linalg import splu
def gradients(nt,nr,nz,length,pair,D):
    z,faces=geometry(pair,nt,nr)
    xy=np.column_stack([z.real,z.imag])
    nodes=len(z)
    h=length/nz
    s=2*nz+1
    pos=np.column_stack((np.tile(xy,(s,1)),np.repeat(np.arange(s)*h/2,nodes)))
    face=faces[:,None,:]+np.arange(3)[None,:,None]*nodes
    dof=(face.reshape(-1,27,1)*3+np.arange(3)).reshape(-1,81)
    X=pos[face.reshape(-1,27)]
    ax,wz=leggauss(3);u,w=leggauss(4)
    B=np.zeros((len(X),6,81))
    H=np.zeros((len(X),81,81));least=1e9
    for k,i,j in itertools.product(range(3),range(4),range(4)):
        # Interpolating polynomials derived by forming the Vandermonde inverse.
        def val(t):
            return np.array([[1.,t,t*t],[0,1.,2*t]])@np.linalg.inv(np.vander([-1.,0.,1.],3,increasing=True))
        q=[val(t)for t in (ax[k],u[i],u[j])]
        G=[]
        for l in range(3):
            G.append(np.kron(np.kron(q[0][int(l==0)],q[1][int(l==1)]),q[2][int(l==2)]))
        J=np.array(G)@X
        det=np.linalg.det(J)
        least=min(least,det.min())
        L=np.linalg.inv(J)@np.array(G)
        for r in range(3):B[:,r,r::3]=L[:,r,:]
        for row,(a,b)in enumerate(((0,1),(1,2),(2,0)),3):
            B[:,row,a::3]=L[:,b,:];B[:,row,b::3]=L[:,a,:]
        H+=(B.transpose(0,2,1)@D@B)*(wz[k]*w[i]*w[j]*det[:,None,None])
    assert least>0
    ix=np.repeat(dof,81,axis=1).ravel();iy=np.tile(dof,(1,81)).ravel()
    v=H.ravel()
    L=nodes*3
    col=np.concatenate([iy+2*L*i for i in range(nz)])
    row=np.concatenate([ix+2*L*i for i in range(nz)])
    K=sparse.coo_matrix((np.tile(v,nz),(row,col)),shape=(L*s,)*2).tocsc()
    return z,K
def audit_direct(pair,b,nt,nr,nz,span):
    t=time.perf_counter()
    D=elasticity()
    z,K=gradients(nt,nr,nz,span,pair,D)
    k=3*len(z)
    R=plate(z)
    mat=sparse.block_diag((sparse.eye(k*(2*nz-1)),R),format='csc')
    joined=(mat.T@(K[k:,k:]@mat)).tocsc()
    rhs=np.zeros((joined.shape[0],6))
    rhs[-6:]=end_matrix(span)
    fac=splu(joined)
    ans=fac.solve(rhs)
    res=np.max(abs(joined@ans-rhs))
    # z layers from fixed to free. Centre z=span/2 is node number nz.
    layer=(mat@ans).reshape(-1,k,6)
    u=layer[nz-1]
    h=span/nz
    lm,lp=layer[nz-2],layer[nz]
    left,right=layer[nz-3],layer[nz+1]
    dm=(left-4*lm+3*u)/h;dp=(-3*u+4*lp-right)/h
    out=[]
    for gpu in [False,True]:
        ex=int(np.log2(nz))
        block=block29(pair,nt,nr,h,[ex],D,gpu)[ex]
        cap,_,err=center29([block])
        row=dict(body=b,device='GPU'if gpu else'CPU',span=span,nt=nt,nr=nr,nz=nz,dofs=k*(2*nz+1),
                residual=res,cap_residual=err)
        for name,x,y in [('cap',cap,ans[-6:]),('centre',block['u']@cap,u),('left',block['dm']@cap,dm),('right',block['dp']@cap,dp)]:
            row[name]=max(np.max(abs(x-y),axis=0)/np.max(abs(y),axis=0))
        row['seconds']=time.perf_counter()-t
        out.append(row);print(row,flush=True)
        assert max(row[k]for k in ('cap','centre','left','right'))<1e-6
    return out
if __name__=='__main__':
    rows=[]
    with Meter('29_direct',.5)as m:
        for body in ('circle','S15','R25','F27'):
            m.stage=body
            pair=(100.,70.)if body=='circle'else fixed27(body,5)['sec'][0]
            rows+=audit_direct(pair,body,12,1,8,1100.)
    csvout('29_direct.csv',rows)
