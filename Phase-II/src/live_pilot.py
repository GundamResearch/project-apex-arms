from live_approach import *
def run():
    s=Direct()
    print('registers',s.kernels['encounter'].num_regs,s.kernels['encounter'].local_size_bytes,flush=True)
    for j,(lag,lib,food) in enumerate([(.75,2,'thin'),(.5,2,'thin'),(.75,1,'thin'),(.75,0,'thin'),(.75,2,'usual')]):
        h=condition_cm(block=276,library=lib,lag=lag,food=food)
        t=perf_counter()
        z,m=invoke_ch(s,h,'active','attached',32,78213)
        v=compact(z)
        validate_ch(h,v|dict(evo=z['evo']),m,32,78213)
        y=s.host(s.expenditure)
        print('pilot',j,lag,lib,food,round(perf_counter()-t,2),v['out_persistence'].sum(),v['terminal'].sum((0,1)),
            'paths',int(y[...,2].sum()),'all',y.sum((0,1)).astype('i8').tolist(),flush=True)
if __name__=='__main__':run()