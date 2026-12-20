"""Offline, zipped numeric arrays. No network, API or simulator is used by the browser."""
from lab_data import AS,slim,pack
from common import *
from argparse import ArgumentParser
def bite():
    payload={}
    info={}
    for prefix,group,name in [('r','jaw_joint','paired'),('q','pressure','raw')]:
        z=np.load(RES/group/(name+'.npz'))
        table=readtab(RES/group/'holdout.csv')
        if group=='jaw_joint':
            valid=z['reference_ok'];ref=z['Stan'][valid]
        else:valid=z['valid'];ref=z['ref']
        assert np.all(ref>0.)
        draws=np.flatnonzero(valid)
        out=[];ids={}
        for j,t in enumerate(table):
            id=t['key'];candidate=z[id][valid] if group=='jaw_joint' else z[id]
            x=(candidate/ref).min(1)
            scale=float(t['crown'])
            joint=x/max(1.,scale**2)
            assert abs(float(t['gain' if prefix=='r' else 'force5'])-(x>1.05).mean())<1e-12
            if prefix=='q':
                assert abs(float(t['capped_mean'])-np.minimum(1.1,joint).mean())<1.e-11
            ids[id]=dict(i=j,crown=scale,teeth=int(t['teeth']),speed=float(t.get('speed',t.get('rate_proxy'))),
                       reach=float(t['reach']),pressure=float(t['pressure_MPa']),lever=float(t['lever']),
                       bite=float(t['m5_static_N'])/1000 if prefix=='r' else float(t['M5_kN']))
            out.append(x)
        info[prefix]=dict(n=len(draws),profiles=ids,seed=370279 if prefix=='r' else 370311)
        payload[prefix]=np.stack(out);payload[prefix+'_draw']=draws.astype('u2')
    return pack('panel_jaw',payload,info)
def mass():
    z=np.load(RES/'mass_match/vectors.npz')
    o=np.load(RES/'dynamic.npz')
    idx=z['index'];ids=z['names']
    assert np.array_equal(o['names'][idx],ids)
    data=dict(names=ids.tolist(),n=len(idx),tasks=9)
    raw=dict(index=idx.astype('u4'),kg=z['original_kg'],R=o['R'][:,idx].T,
        strict=z['strict_vs_Stan'].astype('u1'),retained=z['stable_vs_Stan'].astype('u1'),valid=o['feasible'][idx].astype('u1'))
    for flag,k in [('i','same_size'),('n','normalized')]:
        for stat in ['eligible','early','retained','count']:
            raw[flag+'_'+stat]=z[k+'_'+stat].astype('u1')
        raw[flag+'_R']=z[k+'_R'].T
        raw[flag+'_floor']=z[k+'_floor']
    return pack('panel_mass',raw,data)
def cross():
    def clean(q):
        if q=='True':return True
        if q=='False':return False
        try:return float(q)
        except ValueError:return q
    cases={r['case']:{k:clean(t) for k,t in r.items()} for r in readtab(RES/'factorial/cases.csv')}
    rows=[];tags=[];names=[];corrected=[];flagged=[]
    features=['box_valid','disk_valid','box_speed','disk_speed','box_published','box_local','disk_published','disk_local',
      'box_cost','disk_cost','box_end','disk_end','nonconv','complete','matched','qualified','peak']
    for mode,dir in [('S4','factorial'),('G19','feedback_cross')]:
        data=readtab(RES/dir/'paired.csv')
        solved={r['key']+'_'+r['case']:r for r in readtab(RES/'solver_review/analysis'/(dir+'.csv'))}
        assert len(data)==len(solved)==1056
        for r in data:
            line=np.array([clean(r[k]) for k in features],float)
            assert bool(line[15])==bool(line[13] and line[14] and not line[12] and line[16]<=100.)
            assert abs(line[16]-max(line[4:8]))<1.e-10
            rows.append(line)
            pat=solved[r['key']+'_'+r['case']]
            flagged.append(int(pat['flagged']=='True'))
            row={**r,**pat}
            v=np.array([clean(row[k])for k in features],float)
            if not flagged[-1]:assert np.array_equal(line,v)
            assert bool(v[15])==bool(v[13] and v[14] and not v[12] and v[16]<=100.)
            assert abs(v[16]-max(v[4:8]))<1.e-10
            corrected.append(v)
            tag=mode+'_'+r['key']+'_'+r['case']
            tags.append(tag)
            if r['key'] not in names:names.append(r['key'])
    assert len(set(tags))==2112 and len(names)==16 and len(cases)==66
    return pack('panel_cross',dict(stats=np.stack(rows),fixed=np.stack(corrected),flagged=np.array(flagged,'u1')),dict(cases=cases,tags=tags,labels=features,models=names))
def refresh():
    records=[dict(path=v.name,bytes=v.stat().st_size,sha256=sha(v)) for v in sorted(AS.glob('*.js'))]
    spec=readj(RES/'lab_data.json')
    spec.update(files=records,payload=sum(r['bytes'] for r in records))
    writej(RES/'lab_data.json',spec)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--part',choices=['base','cross','all'],default='all');part=p.parse_args().part
    if part in ('base','all'):bite();mass()
    if part in ('cross','all'):cross()
    refresh()