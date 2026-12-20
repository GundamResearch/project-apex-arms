"""Centred on the five lighter animals plus the complete union of matched nominal leaders."""
from mass_match import *
from fullbody import group_jobs,lens0
from argparse import ArgumentParser
def main():
    t=time.perf_counter()
    arg=ArgumentParser()
    arg.add_argument('--threads',type=int,default=4);n=arg.parse_args().threads
    a=np.load(OUT/'vectors.npz')
    tags,idx,orig,iso,norm=content()
    light=a['strict_vs_Stan']&(orig[0]<1.)
    select=light|a['same_size_early']|a['normalized_early']
    z=np.flatnonzero(select)
    pop={'Stan':X0}
    rows=[]
    for i in z:
        key=str(tags[i])
        for label,g in [('o',orig),('i',iso),('n',norm)]:
            pop[label+key]=g[:,i]
        rows.append(dict(id=key,kg=a['original_kg'][i],lighter=light[i],same_mass=a['same_size_early'][i],normalized=a['normalized_early'][i]))
    table(OUT/'ode_panel.csv',rows)
    lens0('4')
    jobs=[]
    for key,x in pop.items():
        for contact in ['box','disk']:
            for mode in ['published','local']:
                tag='_'.join([key,contact,mode])
                jobs.append((x,tag,OUT/'ode',0.,0,dict(solver=mode,threshold=400.,contact_model=contact)))
    checkpoint('matched_short_start',n=len(jobs),charts=len(pop),panel_hash=sha(OUT/'ode_panel.csv'))
    with Meter('match_ode',.4) as mon:
        mon.stage='matched_short'
        raw=group_jobs(jobs,OUT/'runs.csv',n)
    by={r['tag']:r for r in raw}
    summary=[]
    for key,x in pop.items():
        d=[by['_'.join([key,c,m])] for c in ['box','disk'] for m in ['published','local']]
        assert len({r['reason']=='initial_geometry' for r in d})==1
        success=all(r['pass'] and not r.get('cone_nonconv',0) for r in d)
        velocity=all('mean_mps' in r and abs(r['mean_mps']/5.56-1)<=.03 for r in d)
        summary.append(dict(subject=key,arm=key[0] if key!='Stan' else 'baseline',original=key[1:] if key!='Stan' else 'Stan',
            kg=M0*x[0]**3,initial_geometry=d[0]['reason']=='initial_geometry',complete=all(r['completed'] for r in d),
            upright=all(r['upright'] for r in d),peak_MPa=max(r.get('peak_MPa',0) for r in d) or '',
            passed_all=success,matched=velocity,matched_pass=success and velocity,
            reason='|'.join(r['reason'] for r in d),nonconv=sum(r.get('cone_nonconv',0) for r in d)))
    table(OUT/'quadruples.csv',summary)
    arms=[]
    for arm in ['baseline','o','i','n']:
        g=[r for r in summary if r['arm']==arm]
        q=dict(arm=arm,n=len(g),**{k:sum(r[k] for r in g) for k in ['initial_geometry','complete','passed_all','matched','matched_pass','nonconv']})
        arms.append(q);print(q)
    table(OUT/'dynamic_groups.csv',arms)
    q=dict(sets=len(summary),n=len(raw),steps=int(sum(r['steps'] for r in raw)),seconds=time.perf_counter()-t,elapsed_sum_s=sum(r['wall_s'] for r in raw))
    writej(OUT/'ode.json',q);checkpoint('matched_short_done',**q)
if __name__=='__main__':main()
