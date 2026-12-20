"""CM3. Intervention on time charged per opportunity, plus ordinary resources."""
from live_sweep import *
LEVELS_T=['4.8','3.6','2.4','ordinary']
def resource_plan():
    cells=[]
    for f,lib,mode in product(LEVELS_T,range(3),TRIO):
        opt=dict(food='usual') if f=='ordinary' else dict(extras={'days':float(f)})
        h=condition_cm(TACTICS[lib],block=278,library=lib,lag=.75,**opt)
        cells.append(dict(h=h,policy=mode,link='attached',level=f))
    plan=dict(group='interval',n=384,width=16,cells=cells,levels=LEVELS_T,**source_cm())
    plan['source']['interval_panel.py']=sha(ROOT/'src/interval_panel.py')
    return plan
def inspect_recipes():
    s=Direct(False)
    baseline=None
    params=[]
    for a in resource_plan()['cells'][::9]:
        s.current=a['h']
        setup(s,s.current,2,384,'enabled')
        if baseline is None:baseline=s.pool.copy()
        np.testing.assert_array_equal(s.pool,baseline)
        p=dict(zip(PARAM,s.params[0]))
        assert p['days']==(2.4 if a['level']=='ordinary' else float(a['level']))
        assert p['handling_time']==0. and p['account']==1.
        params.append(p)
    changed=lambda n:[k for k in PARAM if params[n][k]!=params[n-1][k]]
    assert changed(1)==['days'] and changed(2)==['days']
    assert set(changed(3))=={'meal','fecund','excess','resource'}
    print(pd.DataFrame(params)[['days','handling_time','meal','resource','fecund','excess','account']].to_string(index=False))
def main():
    inspect_recipes()
    submit(resource_plan(),int(os.environ.get('APEX_JOBS','16')),False)
if __name__=='__main__':main()