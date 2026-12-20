"""Reissue the captioned site comparison from replicated aggregate tables."""
from io_apex import *
import pandas as pd,numpy as np
D=OUT/'release/directions'
def make():
    q=pd.read_csv(D/'directions.csv').pivot(index='cell',columns='variable',values='mean')
    q0=pd.read_csv(D/'candidates.csv').set_index('cell')
    q1=pd.read_csv(D/'pooled.csv');q2=pd.read_csv(D/'arm_checks.csv')
    v=readcsv(OUT/'release/synthesis/community.csv')
    core=[r for r in v if r['branch']=='all']
    for r in core:
        j=int(r['cell'])
        for k in ['kg_body','A','L','learn','retain','absolute']:
            assert abs(q.loc[j,k]-float(r[('focal.' if k!='absolute' else '')+k]))<1e-8
    sections={}
    for j in [332,672,1012]:
        entry=dict(setting=q.loc[j].to_dict(),history=q0.loc[j].to_dict())
        sections[j]=entry
    env=dict(sections=sections,choice=readcsv(D/'weighting.csv'),switches=json.loads(q1.to_json(orient='records',double_precision=12)),
            checks=json.loads(q2.to_json(orient='records',double_precision=12)),overview=readcsv(D/'overview.csv'))
    (ROOT/'guide/atlas-data.js').write_text('window.APEX_LEVELS='+json.dumps(env,separators=(',',':'),ensure_ascii=False,allow_nan=False)+';\n',encoding='utf8')
if __name__=='__main__':make()