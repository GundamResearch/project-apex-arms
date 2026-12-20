"""BZ2. Generate all outer bounds or replay each leaf of the full file."""
from axis_cone import *
from concurrent.futures import ProcessPoolExecutor
import sys
def cases():
    for s,w,d,m in product([40,50,60],['wall','neutral','free'],[-40,-20,-10,0,10,20,30,40,50,70],[40,60,80,100]):
        yield case_shape(stop=s,wrist=w,kg=m,step=d)
    for s,w,x,f,m in product([40,50,60],['wall','neutral','free'],[20,50,100],[None,.376473,.5,1.],[60,80]):
        yield case_shape(stop=s,wrist=w,kg=m,extra=x,slope=f)
    for s,sp,d,m in product([40,50,60],[17,22,32],[-20,0,20],[60,80]):
        yield case_shape(stop=s,gap=sp,step=d,kg=m)
def summarize(records):
    df=pd.DataFrame(records)
    df.to_csv(BZ/'bounds.csv',index=False)
    print('unresolved by 0.001 deg',((df.gap_deg>.0010001)|df.high.isna()).sum(),flush=True)
    print(df.query("step==0 and extra==0 and gap==18 and kg in (60,80)").pivot(
         index=['stop','kg'],columns='wrist',values='low').to_string(),flush=True)
def main():
    jobs=int(os.getenv('APEX_JOBS',6))
    BZ.mkdir(parents=True,exist_ok=True);t=perf_counter()
    grid=list(cases());rows=[];trace=bytearray()
    f=BZ/'partition.dat';g=BZ/'cover.json'
    exact_support()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if 'verify' not in sys.argv:
            for i,(r,l) in enumerate(pool.map(certify_case,grid,chunksize=2)):
                rows.append(r);trace.extend(l)
                if i%64==63:print('solved',i+1,len(grid),len(trace),round(perf_counter()-t,2),flush=True)
            f.write_bytes(zlib.compress(bytes(trace),level=9))
            put(g,dict(rows=rows,bits=ctx.prec,sha=sha(f),steps=len(trace),jobs=jobs,seconds=perf_counter()-t))
            summarize(rows)
        index=get(g);assert index['sha']==sha(f)
        bytecode=zlib.decompress(f.read_bytes());off=0;args=[]
        for c,r in zip(grid,index['rows'],strict=True):
            size=r['nodes']
            args.append((c,r,bytecode[off:off+size]));off+=size
        assert off==len(bytecode)==index['steps']
        m=perf_counter()
        nodes=0
        for j,n in enumerate(pool.map(repeat,args,chunksize=2)):
            nodes+=n
            if j%128==127:print('replayed',j+1,nodes,round(perf_counter()-m,2),flush=True)
        assert nodes==off
        v=dict(jobs=jobs,bits=ctx.prec,seconds=perf_counter()-m,nodes=nodes,cases=len(args),
               tips=len(vertices()),smallest_box=min(r['gap_deg'] for _,r,_ in args if r['nodes'] and r['high'] is not None))
        print(v,flush=True);put(BZ/'replay.json',v)
if __name__=='__main__':main()
