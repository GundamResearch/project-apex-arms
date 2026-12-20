"""Compact 176-specimen budget atlas for the offline three-dimensional viewer."""
from common import *
from lab_data import pack
from validation_data import refresh
def main():
    d=readj(ROOT/'reports/档案/specimens.json')
    ids=[q['name'] for q in readtab(IN/'variables.csv')]
    items={}
    for row in d['profiles']:
        k=row['summary']['id']
        p=row['variables'];v=[p[key]for key in ids]
        assert len(v)==30
        body=[[r[f]for f in ['kg','muscle_kg','mineral_kg','residual_kg']]for r in row['budget']]
        head=row.get('jaw')
        q=dict(summary=row['summary'],budget=body,params=v,head={h:head[h]for h in ['key','M5_kN','M5_speed_kN','teeth','rate_proxy','capped_mean']}if head else None,
          cases=[{n:r[n] for n in ['arm','control','strict','joint_strict','comparable','peak','flagged']}for r in row['nominal']],
          location=row.get('dynamic_row'),I=row['analytic']['I_kg_m2'],kind=row['options'].get('bitmap_file',''))
        items[k]=q
    a=list(items)
    assert len(a)==176 and sum(len(q['cases'])for q in items.values())==560
    record=pack('panel_profiles',dict(weights=np.array([list(x['summary'].values())[1:]for x in items.values()],'f8')),dict(rows=items,labels=ids))
    writej(LOG/'profile_data.json',dict(asset=record,n=len(a)))
    refresh()
if __name__=='__main__':main()
