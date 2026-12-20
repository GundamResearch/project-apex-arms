"""Serialize cost ledgers and F27 case records for the offline comparison."""
import json,csv,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[2]
R=ROOT/'research'/'data'
def rows(name):
    with (R/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def render():
    data={}
    for k in (23,25,27,31):
        for r in rows(f'{k}_maps'):
            b,region=r['section'].split('_') if k==25 else (r['body'],r['region'])
            data.setdefault(b,{'kg':int(r.get('kg',0))})[region]=float(r.get('gross',r.get('gross_vs_native')))
    f={}
    for r in rows('27b_pairs'):
        if r['arm']=='K' and r['design']=='F27':
            f.setdefault(r['case'],{})[r['loads']]=float(r['max_C'])
    for r in rows('29_27_cases'):
        if r['span']=='1100'and r['grid']in ('six','d')and r['body']=='F27'and r['loads']=='own':
            f[r['case']][r['grid']]=float(r['test'])
    items=[{'id':k,**r}for k,r in sorted(f.items())]
    assert [sum(z[name]<=100 for z in items)for name in ('S15','own','six','d')]==[31,16,0,0]
    gait={}
    for study in [40,47]:
        if not (R/f'{study}_cases.csv').exists():continue
        for r in rows(f'{study}_cases'):
            if r['window']!='2'or r['arm']not in ('K','V'):continue
            b=r['body']if study==47 else 'X31'
            key=str(study)+'_'+b
            assert int(r['SX_observed' if study==40 else 'observed'])
            record={k:float(r[k])for k in ('thigh_box','thigh_disk','shank_box','shank_disk','base','clear')}
            record['peak']=float(r['X'if study==40 else'test'])
            gait.setdefault(key,{}).setdefault(r['case'],{})[r['arm']]=record
    assert all(len(x)==32 and all(len(r)==2 for r in x.values())for x in gait.values())
    (ROOT/'publication'/'web'/'APEX_FORCE_NOTE.js').write_text('window.APEX_FORCE_NOTE='+json.dumps({'gait':gait,'data':data,'items':items,'diff':{r['body']:float(r['med_change'])for r in rows('35_summary')if r['source']==r['body']and r['study']=='33'}},separators=(',',':'),allow_nan=False)+';\n','utf8')
if __name__=='__main__':render()
