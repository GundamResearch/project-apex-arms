"""Export reproducible angular, coupled-beam and mesh sensitivities for in-browser inspection."""
from validation_data import *
from extra_gait import SPECS
import margin_capture as cap
from reform_data import numeric
M=RES/'margin'
def slim_table(file):
    return [{k:numeric(v) for k,v in r.items()} for r in readtab(M/file)]
def run():
    angles=slim_table('angles.csv')
    series=[]
    freq=sorted(set(r['Hz'] for r in angles));deg=sorted(set(r['angle_deg'] for r in angles))
    data={};keys=[]
    raw=slim_table('coupling/sweep.csv');ci=slim_table('coupling/summary.csv')
    curves=[]
    profiles={};codes=['both','published','local']
    names=list(cap.pa.bones)
    models=cap.TARGETS
    for i,(k,c) in enumerate(models):
        code=k+'_'+c
        keys.append(code)
        def choose(rows):return [v for v in rows if v['key']==k and v['control']==c]
        profiles[code]=dict(key=k,control=c,anim=SPECS[k][0],row=i,sections=choose(slim_table('sections.csv')),
              intervals={r['mode']:r for r in choose(ci)})
        src={(r['Hz'],r['angle_deg'],r['ground'],r['mode'],r['shaft']):[r['peak'],r['t']] for r in choose(angles)}
        assert len(src)==len(freq)*len(deg)*24
        for f in freq:
            for a in deg:
                for g in cap.CONTACT:
                    for p in cap.MODES:
                        for m in names:series.append(src[f,a,g,p,m])
        for mode in codes:
            y=sorted([v for v in choose(raw) if v['mode']==mode],key=lambda r:r['eta'])
            assert len(y)==101
            curves.append([v['MPa'] for v in y])
            assert abs(y[-1]['MPa']-profiles[code]['intervals'][mode]['peak1'])<1.e-7
    info=dict(profiles=profiles,bones=names,keys=keys,frequencies=freq,degs=deg,modes=codes)
    assert len(angles)==len(series)==18720
    pack('panel_safety',{'cuts':np.array(series),'coupling':np.array(curves)},info)
    refresh()
if __name__=='__main__':run()