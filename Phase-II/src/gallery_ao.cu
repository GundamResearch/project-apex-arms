/* Surface accessibility for diffuse lighting of the museum mesh, display only. */
__device__ inline float3 norm3(float3 a){
 float h=rsqrtf(a.x*a.x+a.y*a.y+a.z*a.z);
 return make_float3(a.x*h,a.y*h,a.z*h);
}
__device__ inline float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline float3 minus3(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ inline float3 vectorprod(float3 a,float3 b){
 return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ inline float3 raypt(const float *v){return make_float3(v[0],v[1],v[2]);}
__device__ inline bool boxhit(float3 a,float3 inv,float maxd,const float *v){
 if(v[0]>v[3])return false;
 float x=(v[0]-a.x)*inv.x,y=(v[1]-a.y)*inv.y,z=(v[2]-a.z)*inv.z;
 float l=(v[3]-a.x)*inv.x,m=(v[4]-a.y)*inv.y,n=(v[5]-a.z)*inv.z;
 float lo=fmaxf(0.f,fmaxf(fminf(x,l),fmaxf(fminf(y,m),fminf(z,n))));
 float hi=fminf(maxd,fminf(fmaxf(x,l),fminf(fmaxf(y,m),fmaxf(z,n))));
 return lo<=hi;
}
__device__ inline float crossing(float3 origin,float3 dir,float end,const float *tri){
 float3 A=raypt(tri),p=minus3(raypt(tri+3),A),q=minus3(raypt(tri+6),A);
 float3 ort=vectorprod(dir,q);
 float d=dot3(ort,p);
 if(fabsf(d)<1.e-11f)return end;
 float3 h=minus3(origin,A);
 float t=dot3(ort,h)/d;
 if(t<0.f||t>1.f)return end;
 float3 cross=vectorprod(h,p);
 float u=dot3(cross,dir)/d;
 if(u<0.f||u+t>1.f)return end;
 float r=dot3(q,cross)/d;
 return r>0.000012f&&r<end?r:end;
}
extern "C" __global__ void gather(float *v,const float *normal,const float *tri,const float *boxes,
      const float *turn,int depth,int sampling,float limit,float *ambient){
 int id=blockIdx.x;int k=threadIdx.x;
 float3 a=raypt(v+id*3),n=raypt(normal+id*3);
 float3 t=norm3(vectorprod(n,fabs(n.z)<.9f?make_float3(0,0,1):make_float3(1,0,0)));
 float3 b=vectorprod(n,t);
 float3 source=make_float3(a.x+n.x*.00004f,a.y+n.y*.00004f,a.z+n.z*.00004f);
 float value=0.f;
 for(int j=k;j<sampling;j+=blockDim.x){
    float3 d=raypt(turn+3*j);
    float3 ray=make_float3(d.x*t.x+d.y*b.x+d.z*n.x,d.x*t.y+d.y*b.y+d.z*n.y,d.x*t.z+d.y*b.z+d.z*n.z);
    float3 inv=make_float3(1.f/ray.x,1.f/ray.y,1.f/ray.z);
    int stack[24],p=0;
    stack[p++]=1;
    float end=limit;
    while(p){
       int u=stack[--p];
       if(!boxhit(source,inv,end,boxes+6*u))continue;
       if(u<depth){stack[p++]=2*u;stack[p++]=2*u+1;}
       else end=crossing(source,ray,end,tri+9*(u-depth));
    }
    float x=end/limit;
    value+=x*(2.f-x);
 }
 __shared__ float sum[128];
 sum[k]=value;
 for(int step=blockDim.x/2;step>0;step>>=1){
    __syncthreads();
    if(k<step)sum[k]+=sum[k+step];
 }
 if(!k)ambient[id]=sum[0]/sampling;
}
