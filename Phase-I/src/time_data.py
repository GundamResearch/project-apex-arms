"""Export the measured 5 ms traces and solver peak reports. No browser-side dynamics."""
from validation_data import pack,refresh
from common import *
from reform_data import numeric
import itertools
MR=RES/'multirate';CP=RES/'compliance';PW=RES/'power'
def main(early=False):
    proto=readj(MR/'protocol.json')
    tasks=proto['specimens'];routes={};power={};codes=[];blocks={};nf=np.zeros(4,int)
    rows=readtab(PW/'windows.csv')
    for m,c,g in itertools.product(tasks,proto['controls'],('box','disk')):
        name=f'{m}_{c}_{g}'
        p=PW/'runs'/name;a=readj(p/'report.json');n='work'+str(len(power))
        with np.load(p/'history.npz') as z:
            h=z['history']
            assert np.isfinite(h).all() and len(h)==a['samples']
            # kJ, totals since integration started. Exact cost window values stored separately.
            blocks[n]=h[:,[1,2,3,4]]/1000.
            nf[3]+=len(h)
        motors=readtab(p/'actuators.csv')
        priorities=['net_J','pos_J','neg_J','metabolic_J','ce_pos_J','abs_gap_J','activation_s']
        order=[r['muscle'] for r in motors]
        if not codes:codes=order
        assert set(order)==set(codes) and len(order)==78
        blocks[n+'a']=np.array([[float(motors[order.index(k)][a]) for a in priorities] for k in codes])
        windows={r['window']:{t:numeric(x) for t,x in r.items() if t not in ('key','control','contact','window')}
            for r in rows if (r['key'],r['control'],r['contact'])==(m,c,g)}
        power[name]=dict(part=n,windows=windows,duration=a['time_s'],steps=a['steps'])
    def ingest(base,rule,m,c,us):
        key=f'{m}_{c}_{rule}_{us:g}';arr={};pk=0.;done=passed=True;dt_min=100
        for g in ['box','disk']:
            arr[g]={}
            for proj in ['published','local']:
                path=base/'runs'/f'{m}_{c}_{g}_{proj}_{us}'
                r=readj(path/'meta.json')
                assert (r['key'],r['control'],r['contact'],r['mode'],r['us'])==(m,c,g,proj,us)
                v={k:r[k] for k in ['complete','upright','speed_ok','passed','time_s','peak','mean_mps','nonconv','route','steps']}
                arr[g][proj]=v
                done&=r['complete'] and r['upright'] and not r['route']
                passed&=r['passed'];dt_min=min(r['time_s'],dt_min);pk=max(pk,r['peak']);nf[0]+=1
                if proj=='local':
                    code='m'+str(nf[1]);nf[1]+=1
                    with np.load(path/'sample.npz') as d:
                        s=np.max(np.abs(d['stress']),axis=1)
                        # Keep time and trunk in FP64. Drift resolution is sensitive to roundoff.
                        assert np.isfinite(s).all() and s.max()<=r['peak']+1e-7
                        blocks[code]=np.column_stack([d['time'],s,d['trunk']])
                        arr[g]['trace']=code;nf[2]+=len(s)
        assert key not in routes
        routes[key]=dict(key=m,control=c,rule=rule,dt=us,peak=pk,valid=bool(done),passed=bool(passed),end=dt_min,**arr)
    for m,c,u in itertools.product(tasks,proto['controls'],proto['dt_us']):ingest(MR,'fixed',m,c,u)
    special=readj(CP/'protocol.json')
    if not early:
        for part in special['continuations']:
            eq=part['held']=='spring_damping';u=part['step_us']
            for m,c in itertools.product(part['models'],part['controls']):
                ingest(CP/('equivalent' if eq else 'constant'),'elastic' if eq else 'fixed',m,c,u)
    assert nf[0]==(192 if early else 320) and nf[1]*2==nf[0] and nf[3]==61368
    info=dict(models=tasks,routes=routes,power=power,names=codes,fields=priorities,continuations=[] if early else special['continuations'],totals=nf)
    s=pack('panel_timing',blocks,info)
    print(nf,flush=True);refresh()
    writej(MR/'snapshot.json',dict(pack=s,solves=nf[0],traces=nf[1],frames=nf[2],power_frames=nf[3],work=len(power),partial=early))
if __name__=='__main__':main('--partial' in sys.argv)
