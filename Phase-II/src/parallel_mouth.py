"""Acceleration with a conservative geometric guard, falling back to the full polygon."""
from mouth_panel import *
import itertools
import numpy as np
def hullsubset(z,m):
    """Farthest vertex refinement. Returns the radial error in the original frame, in metres."""
    ids=[np.argmin(z[:,i]) for i in (0,1)]+[np.argmax(z[:,i]) for i in (0,1)]
    ids=sorted(set(ids))
    assert len(ids)>=3
    while True:
        x=z[ids];c=np.roll(x,-1,axis=0)-x
        h=z[:,None]-x
        ratio=np.clip((h*c).sum(2)/(c*c).sum(1),0.,1.)
        distances=np.linalg.norm(h-ratio[:,:,None]*c,axis=2)
        upper=distances.min(1)
        if len(ids)==m:return np.array(ids),float(np.max(upper))+2.e-8
        ids.append(np.argmax(upper))
        ids.sort()
def restricted(m=12,u=10):
    idx,err=hullsubset(UP,m)
    low,_=hullsubset(split(DENSE)[2],u)
    def macro(k,indices,coords):
        return 'JCONST R '+k+'['+str(len(indices))+'][2]={'+','.join('{'+real(a)+','+real(b)+'}' for a,b in coords[indices])+'};\n'
    definitions=macro('topfast',idx,UP)+macro('botfast',low,split(DENSE)[2])
    # Reach beyond a lower edge is a reason to reject path clearance only, even when
    # all upper-bound tests are indeterminate. The full chord test still runs on every pass.
    fast=r'''
INLINE int lower_impossible(Transform h,R radius,R pad){
 Point pin={h.x+h.c*PIN_X-h.s*PIN_Y*h.h,h.y+h.s*PIN_X+h.c*PIN_Y*h.h};
 Transform a=close_at(h,pin,gapes[0][0],gapes[0][1]);
 #pragma unroll
 for(int j=0;j<BOTNUM;++j){
   Point p=map2(a,botfast[j]);
   if(p.y<a.floor+pad-r(1.e-9)||sq(p.x*a.ax)+sq(p.y*a.az)<sq(radius-r(1.e-9)))return 1;
 }
 return 0;
}
INLINE int upper_permitted(Transform a,R radius,R pad){
 Point v=map2(a,topfast[TOPNUM-1]);
 R x=v.x*a.ax,y=v.y*a.az;
 R score=r(1.e9),ground=r(1.e9);
 int outside=0;
 #pragma unroll
 for(int j=0;j<TOPNUM;++j){
    Point pp=map2(a,topfast[j]);
    R xi=pp.x*a.ax,yi=pp.y*a.az;
    ground=low(ground,pp.y-a.floor);
    outside|=(x*yi-y*xi<0.);
    R f=xi-x,g=yi-y;
    R t=clip(-(x*f+y*g)/(f*f+g*g));
    score=low(score,sq(x+t*f)+sq(y+t*g));
    x=xi;y=yi;
 }
 // Failure of the inner polygon certifies failure of the full one.
 if(!outside||score<sq(radius-r(1.e-8))||ground<pad-r(1.e-8))return 0;
 R delta=TOPEPS*high(1.,a.h);
 if(score>sq(radius+delta*high(a.ax,a.az))&&ground>pad+delta)return 1;
 return joint_gap(a,&upper_outline[0][0],N_UPPER,radius,pad)>0.;
}
'''
    return definitions+fast.replace('TOPNUM',str(m)).replace('BOTNUM',str(u)).replace('TOPEPS',real(err))
def changer(code,warp):
    # warp=1 designates ordinary 1 thread per contact with conservative cuts.
    assert warp in (1,4,8,16,32)
    def one(a,b):
        nonlocal code
        if code.count(a)!=1:raise ValueError(a)
        code=code.replace(a,b)
    one('INLINE Guard articulation(',restricted()+'\nINLINE Guard articulation(')
    one('if(need>=2 && joint_gap(a,&upper_outline[0][0],N_UPPER,needle,pad)>r(0.)){','''if(best.level>=2&&lower_impossible(a,needle,pad))continue;
        if(need>=2 && upper_permitted(a,needle,pad)){''')
    if warp==1:return code
    # A tile works on the same target. Each lane advances one subset of teeth.
    # Across tiles the score is max-reduced. Only the score, not a pose, is returned.
    a=code.index('INLINE Guard articulation(')
    b=code.index('#define WIDTH_EVENT',a)
    alt=code[a:b].replace('Guard articulation(', 'Guard distributed(').replace('R pad,int need){','R pad,int need,int lane){')
    stride=min(16,warp)
    alt=alt.replace('for(int i=0;i<15;++i){',f'for(int i=lane%{stride};i<15;i+={stride})'+'{')
    if warp==32:alt=alt.replace('for(int side=-1;side<=1;side+=2){','{int side=lane<16?-1:1;')
    code=code[:b]+alt+code[b:]
    a=code.index('ENTRY void gate_batch(')
    code=code[:a]+'''
ENTRY void gate_batch(int *status,const R *queue,int n){
 int tid=blockIdx.x*blockDim.x+threadIdx.x;
 int lane=tid%STRIDE;
 int point=tid/STRIDE;
 int level=0;
 if(point<n){
   const R *q=queue+point*12;
   Guard g=distributed(q,(int)q[10],0.,5,lane);
   level=g.level;
 }
 for(int size=STRIDE/2;size>0;size/=2){
    int y=__shfl_down_sync(0xffffffffu,level,size,STRIDE);
    if(y>level)level=y;
 }
 if(lane==0&&point<n)status[(int)queue[point*12+11]]=level;
}
'''.replace('STRIDE',str(warp))
    return code
def compare():
    # Large independent fixed ledger, no resident world keys.
    base=[]
    for i,name in enumerate(['broad','trunk','compact']):
        v=ledger(name)['query']
        for mode,tag in [(2,'central'),(3,'liberal')]:
            with np.load(CS/(name+'__'+tag+'.npz')) as z:
                ids=slice(None);level=z['level']
            base.append((v[ids],mode,level))
    return base
if __name__=='__main__':
    for n in (8,10,12,14,16):print(n,hullsubset(UP,n))
