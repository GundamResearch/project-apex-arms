"""Exact distinct raster + material-ledger count among the geometrically allowed proposals."""
import sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from clearance import *
def run():
    t=time.perf_counter();a=training();score=Scorer(a)
    # Reuse exact encoding, stopping immediately after solving the two x intervals.
    code=(ROOT/'src/clearance.cu').read_text('utf8')
    pre=code[:code.index('    if(o&&')].replace('double* scores','unsigned char* scores').replace('double *out=scores+u*W;','unsigned char *out=scores+u*513;')
    pre+="""
    __shared__ int xmin,ymin;
    if(i==0){xmin=255;ymin=128;for(int z=0;z<512;z++)out[z]=255;out[512]=(unsigned char)A;}
    __syncthreads();
    if(o){atomicMin(&xmin,a);atomicMin(&ymin,i);}
    __syncthreads();
    if(o){
        int j=4*(i-ymin);
        if(h&&a<l&&r<b){
            out[j]=a-xmin;out[j+1]=l-1-xmin;
            out[j+2]=r+1-xmin;out[j+3]=b-xmin;
        }else if(!h){
            out[j]=a-xmin;out[j+1]=b-xmin;
        }else if(h&&a<l){
            out[j]=a-xmin;out[j+1]=l-1-xmin;
        }else if(h&&r<b){
            out[j]=r+1-xmin;out[j+1]=b-xmin;
        }
    }
}"""
    kernel=cp.RawKernel(pre,'design',options=('--std=c++17','--fmad=false'))
    allcodes=[];stats=[];matches=0
    for key in ['R1','E1','R2','E2']:
        masks=[]
        for i in range(32):
            z=np.load(OUT/'samples'/f'{key}_{i:02d}.npz');x=z['genes']/65535.
            value=score.score(x);b,c=loss(value)
            assert np.array_equal(z['scores'],value[:,7:17].astype('f4'))
            keep=x[c[:,0]==0]
            ledger=allocation(a,keep)
            v=cp.empty((len(keep),513),'u1')
            assert (value[c[:,0]==0,17]==ledger).all()
            uv,L,xy=score.client
            kernel((len(keep),),(128,),(uv,cp.asarray(radii(keep)),cp.asarray(ledger.astype('f8')),L,np.int32(len(L)),xy,np.int32(len(xy)),v))
            m=v.get();assert np.array_equal(m[:,512],ledger)
            for k in [0,len(m)-1]:
                q,wall=structure(keep[k])
                y,u=np.where(q)
                exp=np.zeros((128,128),bool);exp[y-y.min(),u-u.min()]=1
                rev=np.zeros_like(exp)
                for row,(u1,u2,u3,u4) in enumerate(m[k,:512].astype(int).reshape(128,4)):
                    if u1<255:rev[row,u1:u2+1]=1
                    if u3<255:rev[row,u3:u4+1]=1
                assert np.array_equal(exp,rev)
                matches+=1
            masks.append(m)
        values=np.vstack(masks)
        count=len(np.unique(values.view('V513')))
        stats.append(dict(group=key,eligible=len(values),distinct=count))
        print(stats[-1],flush=True);allcodes.append(values)
    codes=np.vstack(allcodes)
    num=len(np.unique(codes.view('V513')))
    rec=dict(eligible=len(codes),distinct_with_ledger=num,n_checked=matches,groups=stats,seconds=time.perf_counter()-t)
    writej(OUT/'realizations.json',rec);print(rec)
if __name__=='__main__':run()
