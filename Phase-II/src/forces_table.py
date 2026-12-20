"""Re-read the published workbook without spreadsheet software or third-party packages.
Usage: python forces_table.py [supplement.xls] [new output directory].
The authoritative input is the CC BY 4.0 supplement to Gignac & Erickson (2017).
This is an audit and sensitivity calculation. Do not recalculate or save the original workbook.
"""
from pathlib import Path
import hashlib, sys, re, json, csv, zipfile, io, xml.etree.ElementTree as ET
from fractions import Fraction as Q
from itertools import product

if not __debug__: raise RuntimeError("Assertions are required. Omit -O.")
FILE='41598_2017_2161_MOESM1_ESM.xls'
DIGEST='d89cd7d81919d7323923a45e9225cdac5ca90cc817649ab5bf80bf162a4aab15'
ARTICLE={'FMNH PR 2081':(17769,34522),'LACM 23844':(16352,31284),
 'MOR 980':(14201,30487),'MOR 008':(13736,28101),'BHI 3033':(12509,24272),
 'RTMP 81.6.1':(12197,21799),'BHI 4100':(8526,18014)} # Article Table 1
NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
LETTERS=list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')+['A'+c for c in 'ABCD']
MUS='DEFGHIJK'
def small(v):return abs(v)<Q('1e-7')
def readbook(path):
    b=path.read_bytes()
    if hashlib.sha256(b).hexdigest()!=DIGEST:raise ValueError("Input SHA-256 differs. Use the pinned unmodified supplement.")
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        assert z.testzip() is None
        node=lambda key:ET.fromstring(z.read('xl/'+key+'.xml'))
        texts=[''.join(a.itertext()) for a in node('sharedStrings').findall(NS+'si')]
        def cells(i):
            data={};fs={}
            for c in node('worksheets/sheet'+str(i)).iter(NS+'c'):
                k=c.get('r')
                formula=c.findtext(NS+'f');v=c.findtext(NS+'v')
                if formula:fs[k]=formula
                if v:data[k]=texts[int(v)] if c.get('t')=='s' else Q(v)
            return data,fs
        return cells(1),cells(2)
def save(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for row in rows:w.writerow({k:format(float(v),'.15g') if type(v)==Q else v for k,v in row.items()})
def audit(path,d):
    (r,_),(s,form)=readbook(path)
    d.mkdir(parents=True,exist_ok=True)
    exact={}
    # Restricted interpreter only for this workbook's positive-reference ratios.
    def value(cell):
        if cell not in form:return s[cell]
        if cell in exact:return exact[cell]
        lhs,num,den=re.fullmatch(r'([A-Z]+\d+)\*\((B\d+)/(77\.2|B\d+)\)',form[cell]).groups()
        x=value(lhs)*value(num)/(Q('77.2') if den=='77.2' else value(den))
        assert small(x-s[cell])
        exact[cell]=x
        return x
    get=lambda c,j:s[c+str(j)]
    base={c:get(c,16) for c in MUS}
    a={};mus=[];mom=[];teeth=[];pres=[];mm=[]
    for t,c in zip('BCDEFGHI',MUS):
        assert r[t+'13']==base[c]
        assert small(r[t+'10']*r[t+'6']-r[t+'9'])
        assert small(r[t+'12']-r[t+'10']*Q('32.4'))
        mm.append(dict(muscle=r[t+'4'],length_cm=r[t+'6'],volume_cm3=r[t+'7'],area_cm2=r[t+'10'],
            contractile_N=r[t+'12'],vertical_N=base[c],ratio=base[c]/r[t+'12'],
            first_arm_cm=r[t+'15'],second_arm_cm=get(c,4),recruitment_percent=r[t+'17']))
    first=2*sum(x['first_arm_cm']*x['vertical_N']*x['recruitment_percent']/100 for x in mm)
    assert small(first-get('N',16))
    for i in range(7):
        specimen=get('A',i+4)
        assert all(get('A',i+k)==specimen for k in [16,28,40])
        w=get('B',i+4);h=get('C',i+4);assert all(get('B',i+k)==w for k in [16,28,40])
        q=w/get('B',4)
        x=y=z=Q(0);bad=0
        for j,c in enumerate(MUS):
            k=c+str(i+16)
            u=value(k);v=base[c]*q
            lever=get(c,i+4)
            x+=2*lever*u
            y+=2*lever*v
            z+=2*lever*v*q
            if i:
                bad+=int(not small(u-v))
                mus.append(dict(specimen=specimen,cell=k,muscle=mm[j]['muscle'],
                  workbook=form[k],consistent_rule=c+'16*(B'+str(i+16)+'/B16)',cached_N=s[k],replay_N=u,
                  proportional_N=v,change_N=v-u,disagrees=int(not small(u-v)),delta_Ncm=2*(v-u)*lever))
        # Retain the published S1 calibration as the common root even though
        # S2A supplies more decimal places. Also preserve the difference.
        full_precision_root=x
        if not i:x=y=z=first
        m=get('N',i+16);assert small(x-m)
        a[specimen]={}
        for c in 'DEFGHJKLMN':
            k=c+str(i+40)
            label=get(c,39).split(' (')[0].lower()
            L=get(c,i+28)
            if type(L)!=Q:
                assert type(s[k])!=Q;continue
            f=s[k];assert small(x/L-f)
            t=dict(specimen=specimen,tooth=label,cell=k,lever_cm=L,stored_N=f,
                   replay_N=x/L,proportional_N=y/L,quadratic_N=z/L)
            teeth.append(t);a[specimen][label]=t
        measures=lambda key:[r[key] for r in a[specimen].values()]
        spans=lambda key:(min(measures(key)),max(measures(key)))
        assert tuple(map(round,spans('stored_N')))==ARTICLE[specimen]
        lo,hi=spans('proportional_N')
        mom.append(dict(specimen=specimen,width_cm=w,length_cm=h,cells=bad,stored_Ncm=m,replay_Ncm=x,
             using_S2A_Ncm=full_precision_root,proportional_Ncm=y,quadratic_Ncm=z,
             change_pct=100*(y/x-1),min_stored_N=min(measures('stored_N')),max_stored_N=max(measures('stored_N')),
             min_proportional_N=lo,max_proportional_N=hi))
    for col in LETTERS[1:]:
        if col+'65' in s:specimen=s[col+'65']
        if col+'51' in s:assert specimen==s[col+'51']
        label=s[col+'66'].lower().split(' (')[0]
        assert s[col+'52'].lower().split(' (')[0]==label
        key=label.replace('max ','m')
        t=a[specimen][key];opposite=a[specimen][('r' if key[0]=='l' else 'l')+key[1:]]
        for j in range(7):
            k=col+str(j+67);area=col+str(j+53)
            P=s[k];A=s[area];f=A*P;delta=f-t['stored_N']
            assert get('A',j+67)==get('A',j+53)
            match='label' if small(delta) else ('opposite' if small(f-opposite['stored_N']) else 'neither')
            assert match!='neither'
            pres.append(dict(specimen=specimen,tooth=key,cell=k,area_cell=area,depth_mm=get('A',j+67),
                area_mm2=A,stored_MPa=P,implied_N=f,label_N=t['stored_N'],other_side_N=opposite['stored_N'],
                force_match=match,stored_force_label_MPa=t['stored_N']/A,
                proportional_label_MPa=t['proportional_N']/A,
                proportional_same_pair_MPa=(t if match=='label' else opposite)['proportional_N']/A))
    for name,rows in [('reference',mm),('formulas',mus),('moments',mom),('bites',teeth),('pressures',pres)]:
        save(d/(name+'.csv'),rows)
    diff=[r for r in pres if r['force_match']=='opposite']
    vals=lambda key:[r[key] for r in pres]
    report=dict(workbook_sha256=DIGEST,bilateral_reference_Ncm=float(first),n_formulas=len(mus),
       differing_formula_cells=[r['cell'] for r in mus if r['disagrees']],
       n_bites=len(teeth),n_pressures=len(pres),n_opposite=len(diff),
       pressure_cells=[r['cell'] for r in diff],specimens_changed=sum(r['cells']>0 for r in mom),
       exact_published_integer_ranges=len(mom),max_relative_change_pct=float(max(abs(v['change_pct']) for v in mom)),
       max_pressure_change_pct=float(max(abs(100*(v['proportional_label_MPa']/v['stored_MPa']-1)) for v in pres)),
       range_MPa={k:[float(fn(vals(k))) for fn in (min,max)] for k in ['stored_MPa','stored_force_label_MPa',
                    'proportional_label_MPa','proportional_same_pair_MPa']})
    assert len(teeth)==69 and len(pres)==203 and len(mus)==48
    report['max_roundtrip_N']=float(max(abs(t['stored_N']-t['replay_N']) for t in teeth))
    (d/'check.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    local=(here/FILE).is_file()
    src=here/FILE if local else here.parent/'data'/'raw'/FILE
    out=here/'audit' if local else here.parent/'results'/'cranial'/'book'
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else src,Path(sys.argv[2]) if len(sys.argv)>2 else out)