"""Paired controls for body size. Primary Stage II outputs remain untouched."""
from common import *
import dynamics as dy,foot_audit as foot,holdout as h,transfer as tr
from monitor import Meter
from design import X0,M0,U,K
from model import evaluate
OUT=RES/'mass_match'
def content():
    a,n=dy.ids();i=np.flatnonzero(np.char.startswith(n,'O'))
    x=a[:,i].copy();native=np.tile(X0[:,None],(1,len(i)));native[0]=x[0]
    norm=x.copy();norm[0]=1.
    return n[i],i,x,native,norm
def main():
    t=time.perf_counter()
    OUT.mkdir(exist_ok=True)
    keys,idx,x,iso,norm=content();N=len(keys)
    A=np.column_stack([X0,iso,norm]);n=A.shape[1]
    s=A[0]
    ref=np.load(RES/'holdout/metrics.npz');pr=np.load(RES/'dynamic.npz')
    assert np.array_equal(ref['names'][idx],keys)
    target=pr['strict'][idx];light=target&(x[0]<1.)
    assert light.sum()==5
    out=dict(index=idx,names=keys,larger=x[0]>1.,scale=x[0],original_kg=x[0]**3*M0,
             strict_vs_Stan=target,stable_vs_Stan=ref['intersection'][idx]&ref['all_valid'][idx])
    rows=[];diag=[];lite=[];selections={};policy={}
    with Meter('mass_match',.15) as meter:
        meter.stage='material'
        q=evaluate(A,detail=True)
        e=abs(q['mass']-M0*s**3).max()
        for group,base in [('muscle_ratio',U),('bone_ratio',K)]:e=max(e,abs((base@np.stack(q['shape'][group])-base.sum())*s**3).max())
        assert e<1e-7
        # Both controls have identical budgets to their subjects by construction.
        eq_load=tr.scales(q,s)
        err=np.abs(eq_load[:N+1]-eq_load[0]*s[:N+1,None,None]).max()
        assert err<1e-10
        meter.stage='mechanics'
        costs=tr.work_gpu(A).T
        cases=foot.init()
        contact=foot.run_gpu(A,cases)
        assert np.max(abs(contact[:N+1,0]))<1.e-10
        sub=np.array([0,3,N-1,N+2,N*2])
        errors=[]
        for j in sub:
            ce=np.max(abs(tr.work_independent(A[:,j])-costs[:,j]))
            ae=np.max(abs(foot.brute(A[:,j],cases)-contact[j]))
            errors.append([ce,ae])
        assert np.max(errors)<1e-8
        out['iso_contact']=contact[1:N+1];out['norm_contact']=contact[N+1:]
        orig_contact=np.load(RES/'contact/compatibility.npz')['Y'][idx]
        old=np.load(RES/'holdout/loads.npz')
        metricrows=[]
        for tag in ['same_size','normalized']:
            policy[tag]=dict(valid=np.ones(N,bool),joint=np.ones(N,bool),count=np.zeros(N,'i2'),relative=np.ones(N,bool),
                early=np.zeros(N,bool),floor=np.full(N,np.inf))
        for frame in ['published_train','local_train','published_late','local_late']:
            mode,period=frame.split('_');meter.stage=frame
            raw=h.loadset(mode,'4',period)
            cloud,_=h.support_cloud(load=raw);loads=tr.support(eq_load,cloud)
            error=np.max(abs(loads[:N+1]-old[frame][0]*s[:N+1,None]))
            assert error<1.e-8
            out[frame+'_iso_peak']=loads[1:N+1];out[frame+'_norm_peak']=loads[N+1:]
            peak=loads.max(1)
            for code,scene in dy.SCENARIOS.items():
                label=frame+'_'+code
                y,ok=dy.quantify(dy.constants(A,q,peak,costs,scene),1024)
                o=ref[label+'_Y'];valid=ref[label+'_ok']
                assert np.max(abs(y[:,0]-o[:,0]))<1.e-7 and ok[0]==valid[0]
                for tag in ['same_size','normalized']:
                    normed=tag=='normalized'
                    sub0=slice(0,1) if normed else slice(1,N+1)
                    reference=y[:,sub0];b_ok=np.broadcast_to(ok[sub0],N)
                    prop=y[:,N+1:] if normed else o[:,idx]
                    valid_proposal=ok[N+1:] if normed else valid[idx]
                    eligible=(q['feasible'][N+1:]>=1.) if normed else np.ones(N,bool)
                    allowed=valid_proposal&eligible
                    ratio=dy.ratios(prop,reference)
                    both=b_ok&allowed
                    strict=both&(ratio.min(0)>=1.)&(ratio.max(0)>=1.05)
                    p=policy[tag]
                    p['count']+=b_ok
                    p['joint']&=b_ok&allowed
                    p['valid']&=allowed
                    p['relative']&=strict|(~b_ok)
                    p['floor']=np.minimum(p['floor'],np.where(b_ok,ratio.min(0),np.inf))
                    if frame=='published_train' and code=='level':
                        p['early']=strict
                        out[tag+'_y']=prop;out[tag+'_reference']=reference;out[tag+'_R']=ratio;out[tag+'_refok']=b_ok
                        out[tag+'_eligible']=eligible
                    metricrows.append(dict(rule=tag,frame=frame,scene=code,n=N,n_ref=b_ok.sum(),eligible=eligible.sum(),candidates=allowed.sum(),
                        paired=both.sum(),strict=strict.sum(),from_initial_2281=(target&strict).sum(),gained=(strict&~target).sum()))
                for v in np.flatnonzero(light):
                    ratio=dy.ratios(o[:,[idx[v]]],o[:,[0]])[:,0]
                    passed=bool(valid[idx[v]] and valid[0] and min(ratio)>=1. and max(ratio)>=1.05)
                    lite.append(dict(id=keys[v],kg=M0*x[0,v]**3,frame=frame,scene=code,nominal_base_valid=valid[0],candidate_valid=valid[idx[v]],
                         strict=passed if valid[0] else '',limiter=dy.METRICS[ratio.argmin()],worst=ratio.min(),primary=target[v]))
            diag.append(dict(frame=frame,stress_error=error))
            print(frame,'iso peak error',error,flush=True)
        for tag,p in policy.items():
            for k,v in p.items():out[tag+'_'+k]=v
            contact_v=out['norm_contact'] if tag=='normalized' else orig_contact
            air=(contact_v[:,0]<=.010)&(contact_v[:,5]<=.20)
            stable=p['valid']&p['relative']&(p['count']>0)&p['early']
            out[tag+'_retained']=stable;out[tag+'_compatible']=stable&air
            idxs=np.flatnonzero(stable&air)
            rank=idxs[np.argsort(-p['floor'][idxs],kind='stable')]
            selections[tag]=[str(keys[v]) for v in rank[:24]]
            for group,k in [('all',np.ones(N,bool)),('original_strict',target),('original_holdout',out['stable_vs_Stan']),('light',x[0]<=1.)]:
                rows.append(dict(rule=tag,group=group,n=int(sum(k)),nominal_ref_ok=int(sum(k&out[tag+'_refok'])),
                      eligible=int(sum(k&out[tag+'_eligible'])),strict_even=int(sum(k&p['early'])),reference_min=int(np.min(p['count'][k])),reference_max=int(np.max(p['count'][k])),
                      pass_all_valid=int(sum(k&stable)),strict_24_paired=int(sum(k&stable&p['joint'])),compatible=int(sum(k&stable&air))))
        selections['lighter']=list(keys[light])
        out['work']=costs.T
        np.savez_compressed(OUT/'vectors.npz',**out)
        table(OUT/'policies.csv',rows);table(OUT/'scenarios.csv',metricrows);table(OUT/'light_cases.csv',lite)
        writej(OUT/'tests.json',selections)
    r=dict(n=N,new_bodies=2*N,extra_cases=N*2*24,original_strict=int(target.sum()),lighter=int(sum(light)),
       median_kg=float(np.median(out['original_kg'][target])),max_kg_error=e,max_scale_error=err,max_check_cost_or_COP=np.max(errors),
       force_check=diag,seconds=time.perf_counter()-t)
    writej(OUT/'report.json',r);checkpoint('mass_match',**r);print(r)
if __name__=='__main__':main()
