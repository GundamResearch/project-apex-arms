"""Forward replay of flagged trajectory, release and contact-sensitivity records."""
from box_review import *
import foot_nodes as fn,launch as la,world_balance as wb,functools
PRIOR=['world','couple','launch','attitude','hip','multirate','compliance']
def plan(phase):
    if phase=='extra':
        a=readtab(OUT/'prior.csv')
        paths=[(x['source'],x['study'],int(x['lcp']),float(x['first']),x['sha256'])for st in PRIOR for x in a if x['study']==st and int(x['lcp'])]
    else:
        import warning_index as wi
        paths=[]
        for j in fn.schedule():
            p=fn.OUT/'cases'/fn.textname(j)/'solver.log'
            a=wi.parse(p)
            if a['lcp']:paths.append((a['source'],'foot_nodes',a['lcp'],a['first'],a['sha256']))
    return [dict(study=st,origin=Path(p).parent.as_posix(),idx=i+1,old_warnings=n,first=t,initial_log=h)
             for i,(p,st,n,t,h) in enumerate(paths)]
@functools.lru_cache(None)
def genes(st):return readtab(RES/st/'genomes.csv')
@functools.lru_cache(None)
def codes():return {fn.textname(j):j for j in fn.schedule()}
def prepare(job):
    st=job['study'];p=RES/job['origin']
    extra=dict(force_trace=False)
    meta='meta.json' if st in ('foot_nodes','multirate','compliance') else 'audit.json'
    a=readj(p/meta)
    dt=.0001;dur=10.;axis='local';ctrl=b''
    if st in ['launch','hip','attitude']:
        k=a['key'];arm=a['arm'];s=a['wrap']
        xml,ds=la.prescribe(k,arm,np.array([a['z0'],a['z1'],a['z2']]))
        assert CODE(xml)==a['xml'] and a['contact']=='box'
        dur=a['target']
        if st=='launch':
            engine='local' if s=='original' else 'couple'
            if a['control']=='G19':ctrl=np.r_[fb.BASE_T,4.,.04,.05,.024,.1,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes()
        else:
            engine=st+'_'+s
            l=12 if st=='hip'else 8
            gain=np.zeros(l)
            if a.get('on') or a.get('mode','off')!='off':
                r=genes(st)[a['num']-1];assert int(r['num'])==a['num']
                gain[:]=[float(r['x'+str(i+3)])for i in range(l)]
                if a.get('mode')=='base':gain[8:]=0.
            extra['posture']=(RES/st/'input.f64').read_bytes()+gain.astype('<f8').tobytes()
            assert CODE(extra['posture'])==a['code']
        extra['force_trace']=p.parent.name!='train'
    elif st in ['world','couple']:
        mode=p.parent.name
        _,_,xml,ctrl=wb.prepare((a['key'],a['control'],'box',mode))
        assert CODE(xml)==a['xml']
        engine=st
        extra['force_trace']=mode=='free'
    elif st=='foot_nodes':
        j=codes()[p.name];xml,_,_,ctrl=fn.inputs(j)
        assert CODE(xml)==a['xml']and a['contact']=='box'
        axis=a['axis'];engine='world' if a['mode']=='free' else axis
        dt=a['us']/1.e6;extra.update(original=a['mode']=='source',skip=5000//a['us'],force_trace=True)
    else:
        c,k,gnd,axis,us=[a[s] for s in ['control','key','contact','mode','us']]
        assert gnd=='box'
        src,prev=fn.mt.sources(k,c,gnd,axis)
        xml=gzip.decompress((src/'configuration.xml.gz').read_bytes())
        if 'equivalent' in p.parts:
            xml=xml.replace(b' ERP="0.2"',b' SpringConstant="20000000000000"').replace(b' CFM="1e-10"',b' DampingConstant="8000000000"')
        dt=us/1.e6
        if us!=100:xml=re.sub(rb' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{dt:.17g}"'.encode(),xml)
        assert CODE(xml)==a['config']
        if c=='G19':ctrl=np.r_[fb.BASE_T,4.,.04,.05,.024,.1,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes()
        engine=axis
    return dict(xml=xml,ctrl=ctrl,exe=ENG/(engine+'.exe'),target=dur,step=dt,leg=1.,axis=axis,source=p,summary=a,feedback=bool(ctrl),**extra)
def main(args):
    fb.set_reference();jobs=plan(args.phase)
    print(args.phase,len(jobs),flush=True)
    if args.validate:
        bad=[]
        for j in jobs:
            try:prepare(j)
            except Exception as e:bad.append((j['origin'],str(e)))
        print('unresolved',len(bad),bad[:5]);assert not bad
    else:
        execute(args.phase,jobs,args.threads,lambda j:run(j,OUT/'replay',prepare(j)),chunk=56 if args.phase=='nodes'else 128)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['nodes','extra'],default='extra')
    p.add_argument('--threads',type=int,default=24)
    p.add_argument('--validate',action='store_true')
    main(p.parse_args())
