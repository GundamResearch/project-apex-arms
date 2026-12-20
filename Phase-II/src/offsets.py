"""BL8. Grid of alternative expressions for the Article's Tables 3-4. Never used to replace source values."""
from io_apex import *
from feasibility import surv
import check_stationary as simple
import decimal as dec
from math import exp,log
from itertools import product
from collections import Counter
import numpy as np
L=OUT/'life'
def expanded(v,A):
    s,n=int(v['sm']),int(v['end'])
    u=(np.arange(n+2)-s)/(n-s)
    u[:s]=0
    f=v['form']
    if f=='step':b=np.full_like(u,A)
    elif f=='linear':b=np.maximum(0,(1-u)*A)
    elif f=='hyperbolic':b=-A*np.expm1(u*log(.001/A))
    else:
        z=(u/.3)*np.exp(-(u/.3)**2)
        b=A*z/z[:n+1].max()
    b[:s]=0
    return b
def run():
    dec.getcontext().prec=54
    rows=simple.read(L/'extracted.csv')
    sel={(v['type'],v['form'],int(v['sm'])):v['shape'] for v in rows if v['model']=='GTR'}
    same17={k[:2]:v for k,v in sel.items() if k[2]==17}
    adult={a['id']:a for a in readcsv(L/'adult.csv') if a['ulp']=='0.5'}
    report={u['id']:u for u in readcsv(L/'multiprecision.csv')}
    history=[];variants=[];residual=0.
    prec_errors=[]
    for v in rows:
        s,n=int(v['sm']),int(v['end'])
        a0=float(v['aen']);z0=float(v['shape'])
        model=v['model']
        if model=='MTR':
            ell=np.exp(-.002/.2214*np.expm1(.2214*np.arange(n+1)))
            a=1/sum(ell[s:])
        else:
            ell=surv(z0,n)
            a=a0 if model=='GTR' else float(v['gross'])/(n-s+1)
        age=float(v['ead']);val=float(v['value']);birth=float(v['e0'])
        base=dict(id=v['id'],model=model)
        match=simple.shifted(v,same17)
        simple_checks=simple.direct(v)
        for key,t in zip(['product','floor','ceiling','ordering','outside'],['product','gross','conditional','ordered','age']):
            assert simple_checks[key]==(adult[v['id']][t]=='True')
        if model=='GTR':
            low,high,g,root,mean=simple.root_bounds(v)
            q=report[v['id']]
            assert (root is None)==(q['root']=='')
            check=[abs(float(g)-float(q['moment'])),abs(float(low)-float(q['low']))]
            if mean is not None:check.extend([abs(float(mean)-float(q['mean'])),abs(float(root)-float(q['root']))])
            assert max(check)<1.e-10
            prec_errors.append(max(check))
        track=dict(base,form=v['form'],sm=s,aen_input=a0,annual_used=a,same_shape=z0)
        for use in (0,14,15,16,17) if model=='GTR' else [0]:
            z=float(sel[v['type'],v['form'],use]) if use else z0
            e=surv(z,n) if use else ell
            for first,last in product([0,1],repeat=2):
                E0=sum(e[:n+1-last]);E=sum(e[s+first:n+1-last])/e[s]
                err=E-age;err0=E0-birth
                variants.append(dict(base,var='E',setting=f'curve{use}_start{first}_trim{last}',delta=err,hit=abs(err)<.0005))
                if not first:
                    variants.append(dict(base,var='E0',setting=f'curve{use}_trim{last}',delta=err0,hit=abs(err0)<.0005))
                if not first and use==(17 if model=='GTR' else 0) and last:
                    track.update(alt_shape=z,alt_E=E,error_E=err,alt_E0=E0,error_E0=err0)
                if not use and not first and not last:track.update(original_E=E,original_E0=E0)
        for rate,A in [('gross' if model=='extant' else 'derived',a),('table',a0)]:
            if rate=='table' and model=='GTR':continue
            b=expanded(v,A)
            for h,c,d,k in product((0,1),(0,1),(-1,0,1),(0,1)):
                y=ell[s+h:n+1-k]@b[s+h+d:n+1+d-k]/ell[s+c]
                err=y-val
                variants.append(dict(base,var='V',setting=f'{rate}_start{h}_at{c}_lag{d}_trim{k}',delta=err,hit=abs(err)<.0005))
                if rate!='table':
                    if (h,c,d,k)==(0,0,0,0):track.update(original_V=y)
                    if (h,c,d,k)==(1,1,1,0):track.update(alt_V=y,error_V=err)
        distance=max(abs(track['alt_'+k]-float(match[j])) for k,j in [('E0','e0'),('E','ead'),('V','value')])
        residual=max(residual,distance)
        assert distance<1.e-8
        for key,name in [('E0',birth),('E',age),('V',val)]:
            track['original_matches_'+key]=abs(track['original_'+key]-name)<.0005
            track['alt_matches_'+key]=abs(track['error_'+key])<.0005
        history.append(track)
    table=[]
    for model in ('GTR','MTR','extant'):
        trials=[u for u in history if u['model']==model]
        for var in ('E0','E','V'):
            rows0=[v for v in variants if v['model']==model and v['var']==var]
            for setting in sorted(set(v['setting'] for v in rows0)):
                block=[w for w in rows0 if w['setting']==setting]
                assert len(block)==len(trials)
                table.append(dict(model=model,var=var,setting=setting,matches=sum(w['hit'] for w in block),n=len(block),mae=np.mean([abs(w['delta']) for w in block])))
    dump(L/'conventions.csv',history)
    dump(L/'grid_offsets.csv',variants)
    dump(L/'scores_offsets.csv',table)
    out=dict(max_replay=residual,max_root_comparison=max(prec_errors),incomplete_V=[t['id'] for t in history if not t['alt_matches_V']],comparisons=len(variants))
    for model in ('GTR','MTR','extant'):
        block=[v for v in history if v['model']==model]
        out[model]={k:sum(int(u[k]) for u in block) for k in history[0] if '_matches_' in k}
    put(L/'conventions.json',out)
    print(out)
if __name__=='__main__':run()
