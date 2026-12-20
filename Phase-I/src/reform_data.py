"""Published reconstruction chain: geometry and dynamics evaluated on the very same bodies."""
from validation_data import *
def numeric(v):
    if v in ('True','False'):return v=='True'
    if v=='':return None
    try:return float(v)
    except ValueError:return v
def run():
    studies={'SC':'clearance/verification','AB':'assembly','MD':'medulla','TC':'trichannel/verification','RC':'respace/validation'}
    # Include all nominal trials, including failure terminations and variants of the inertia convention.
    payload={}
    routes=readj(RES/'lab_data.json')['muscle_streams']
    fields=['key','case','control','arm_label','qualified','no_new','no_worsening','complete','matched','nonconv','peak']
    fields+=[k+'_'+v for k in ('box','disk') for v in ('T','end','speed','local','published','cost','frames_with_new','maximum_extra_depth_mm','old_deeper_5mm_frames','lost_positive_clearance_frames')]
    for k,path in studies.items():
        block=readtab(RES/path/'validation.csv')
        rows=[]
        for r in block:
            q={s:numeric(r.get(s,'mid')) for s in fields}
            for g in ['box','disk']:
                token=q['key']+'_'+g+'085_'+q['control']
                if q['case']=='P00' and q['arm_label']=='mid' and token in routes:
                    if path not in routes[token]['src']:continue
                    assert abs(float(routes[token]['local_peak'])-q[g+'_local'])<1.e-8
                    q[g+'_clip']=token
            assert q['qualified']==bool(q['complete'] and q['matched'] and q['peak']<=100 and not q['nonconv'])
            assert q['no_new']==bool(q['complete'] and not (q['box_frames_with_new'] or q['disk_frames_with_new']))
            assert q['no_worsening']==bool(q['no_new'] and max(q[g+'_maximum_extra_depth_mm'] for g in ('box','disk'))<=5)
            rows.append(q)
        assert len(rows)=={'SC':32,'AB':160,'MD':48,'TC':64,'RC':16}[k]
        payload[k]=rows
    folder=RES/'tc_holdout'
    if (folder/'summary.json').is_file():
        records=readtab(folder/'paired.csv')
        cases={q['case']:q for q in readtab(folder/'cases.csv')}
        assert len(records)==768
        lost={}
        for r in readtab(folder/'routes.csv'):
            v=(r['key'],r['control'],r['case'])
            lost[v]=lost.get(v,0)+int(r['lost_clearance'])
        for r in records:
            r['lost']=str(lost[r['key'],r['control'],r['case']]) if r['checked']=='True' else ''
        payload['HO']=[{s:numeric(v) for s,v in {**r,**cases[r['case']]}.items() if s not in ('hash','anchor','arm','leg','head')} for r in records]
    folder=RES/'respace_holdout'
    if (folder/'summary.json').is_file():
        records=readtab(folder/'paired.csv')
        cases={q['case']:q for q in readtab(folder/'cases.csv')}
        assert len(records)==1024
        payload['RH']=[{s:numeric(v) for s,v in {**r,**cases[r['case']]}.items() if s not in ('hash','anchor','arm','leg','head')} for r in records]
    pack('panel_reform',{'marker':np.array([1],'u2')},{'studies':payload})
    refresh()
if __name__=='__main__':run()