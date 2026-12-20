"""Independently retrieve workbook cells by labelled sections with openpyxl, recheck CS1, trace reuse."""
from io_apex import *
import io,re,sys,openpyxl,numpy as np,pandas as pd
import xml.etree.ElementTree as ET
G=INPUT/'cranial';PATH=OUT/'cranial'
GFILE=RAW/'41598_2017_2161_MOESM1_ESM.xls'
P2=G/'peerj-10-13731-s002.xlsx'
P3=G/'peerj-10-13731-s003.xlsx'
P4=G/'peerj-10-13731-s004.nex'
P9=RAW/'peerj-10-13731-s009.xlsx'
def intact():
    rows=readcsv(G/'sources.csv')
    mains={root['file']:root for root in readcsv(INPUT/'sources.csv')}
    for f in [P9,GFILE]:
        assert sha(f)==mains[f.relative_to(ROOT).as_posix()]['sha256']
    for r in rows:
        src=G/r['file']
        assert src.stat().st_size==int(r['bytes']) and sha(src)==r['sha256']
def publication():
    m=ET.parse(G/'gignac.xml')
    table=m.find('.//table-wrap')
    out={}
    for tr in table.findall('.//tbody/tr'):
        spec,h,w,bites=[''.join(x.itertext()) for x in tr]
        out[spec]=[float(h),float(w),*map(int,bites.replace(',','').split('–'))]
    body=' '.join(''.join(m.find('.//body').itertext()).split())
    assert 'linearly scaled' in body and '31 tooth crowns' in body and 'nearly all maxillary teeth' in body
    return out
def extract():
    intact()
    table=publication()
    wb=openpyxl.load_workbook(io.BytesIO(GFILE.read_bytes()),data_only=True,read_only=True)
    a,b=[list(ws.values) for ws in wb.worksheets];wb.close()
    idx=lambda v:next(i for i,r in enumerate(b) if r[0]==v)
    top=[idx('('+letter+')')+3 for letter in 'ABCDEF']
    assert np.array_equal(np.diff(top[:4]),[12]*3)
    A,B,C,D,E,F=top;E+=1;F+=1
    names=[r[0] for r in b[A:A+7]]
    assert set(table)==set(names)
    for j in top[1:4]:assert [r[0] for r in b[j:j+7]]==names
    v=lambda j:np.array([r[3:11] for r in b[j:j+7]],float)
    width=np.array([table[r][1] for r in names])
    L=v(A);forces=v(B)
    anchor=np.array(a[12][1:9]);assert np.array_equal(anchor,forces[0])
    lever=L.copy();lever[0]=a[14][1:9]
    M=2*np.einsum('ij,ij->i',forces,lever)
    reM=2*(lever@anchor)*width/width[0]
    np.testing.assert_allclose(M,[r[13] for r in b[B:B+7]],rtol=2.e-14)
    err=np.argwhere(np.abs(forces-anchor*width[:,None]/width[0])>1.e-8)
    cells=[openpyxl.utils.get_column_letter(int(j)+4)+str(int(i)+B+1) for i,j in err]
    values={}
    for j,n in enumerate(names):
        for k,header in enumerate(b[D-1]):
            if k<3 or not header or '(N)' not in header or not isinstance(b[C+j][k],(float,int)):continue
            name=header.split(' (')[0].lower()
            arm=b[C+j][k];f=M[j]/arm
            assert abs(f-b[D+j][k])<1.e-7
            values[n,name]=[arm,f,reM[j]/arm]
        ran=[q[1] for (g,_),q in values.items() if g==n]
        assert [round(min(ran)),round(max(ran))]==table[n][2:]
    depth=np.array([b[F+d][0] for d in range(7)])
    assert list(depth)==list(range(1,38,6))
    sides=[];marks=[];arcs=[];records=[];compar=[]
    for i,col in enumerate(b[F-1]):
        if not i or not col:continue
        if b[F-2][i]:name=b[F-2][i]
        side,_,tooth,_=col.lower().split()
        key=side+' m'+tooth
        label=name,key
        op=name,('r' if side=='l' else 'l')+key[1:]
        q=np.array([row[i] for row in b[E:E+7]])
        p=np.array([row[i] for row in b[F:F+7]])
        assert np.all(np.diff(q)>0) and (p>0).all()
        W=np.column_stack([p*q]*2)-np.array([values[label][1],values[op][1]])
        pair=np.abs(W)<1.e-7
        assert np.all(pair.sum(1)==1) and np.array_equal(pair,np.repeat(pair[:1],7,axis=0))
        match=op if pair[0,1] else label
        unmarked=b[E+7][i]=='—'
        site=openpyxl.utils.get_column_letter(i+1)
        if match==op:sides.append(site)
        if not unmarked:marks.append(name+' '+key)
        if unmarked:arcs.append(p[0])
        r=names.index(name)
        records.append(dict(code=site,specimen=name,tooth=key,matched=match[1],free_tip=int(unmarked),
             stored_M=M[r],direct_M=reM[r],label_arm=values[label][0],active_arm=values[match][0],
             **{'a'+str(d):u for d,u in zip(depth,q)}))
        for j,d in enumerate(depth):
            compar.append([q[j],p[j],values[label][1]/q[j],values[label][2]/q[j],values[match][2]/q[j]])
    # Characteristics from the apical exclusions in Methods, checked against S2E.
    excludes=['BHI 3033 l m5','BHI 3033 r m4','BHI 4100 r m3','BHI 4100 r m4','FMNH PR 2081 l m5',
      'MOR 008 r m4','MOR 980 l m5','MOR 980 r m4','RTMP 81.6.1 l m4','RTMP 81.6.1 r m5']
    assert set(excludes)==set(marks) and [round(min(arcs)),round(max(arcs))]==[718,2974]
    return dict(changes=cells,opposite=sides,marked=marks,reported_apex=[min(arcs),max(arcs)],
          profiles=len(records),forces=len(values),formula_difference=len(cells),thresholds=len(compar)),np.array(compar),records,forces,anchor*width[:,None]/width[0]
def propagation(old,new):
    w=openpyxl.load_workbook(P2,data_only=True,read_only=True)
    g=list(w['Gignac2017'].values)
    data=list(w['Data'].values)
    w.close()
    np.testing.assert_allclose(np.array([r[5:13] for r in g[2:9]]),old,rtol=1.e-14)
    expected=np.array([r[6:9] for r in data[25:32]])
    names=[r[0] for r in g[2:9]]
    def areas(z):
        q=z*(100*1.134495564/32.4)
        q[0]=100*np.array(g[28][5:13])
        return np.column_stack([q[:,[0,1,2,4]].sum(1),q[:,3]+q[:,5],q[:,6]+q[:,7]])
    calc=areas(old);newcalc=areas(new)
    np.testing.assert_allclose(calc,expected,rtol=1.e-14)
    pattern=[]
    for i,n in enumerate(names):
        for j,v in enumerate(['mTemp','mQuad','mPt']):
            pattern.append(dict(specimen=n,group=v,entry=26+i,as_stored_mm2=expected[i,j],
                      reweighted_mm2=newcalc[i,j],difference_pct=100*(newcalc[i,j]/expected[i,j]-1)))
    dump(PATH/'follow.csv',pattern)
    # The species-level dry-skull area vector in supplements 3 and 9 matches AMNH 5027.
    # Compare all three coordinates and do not claim no downstream uses elsewhere.
    q=np.array(data[18][6:9])
    assert data[18][1]=='AMNH.5027'
    for file,sheet in [(P3,'PCSA_DrySkull'),(P9,'BiteForce_DrySkull')]:
        vec=pd.read_excel(file,sheet_name=sheet).set_index('Taxon').loc['Tyrannosaurus_rex',['mTemp','mQuad','mPt']].to_numpy(float)
        np.testing.assert_allclose(q,vec,rtol=2.e-9)
        assert np.min(np.max(abs(expected/vec-1),axis=1))>.1
    return dict(max_change_pct=max(abs(r['difference_pct']) for r in pattern),
        affected=int(sum(abs(r['difference_pct'])>1.e-8 for r in pattern)),tracked_in_2017_forces=56,reference='AMNH.5027',
        reconstruction_differences={'BHI3033':[dict(source=r[9],length=r[3],width=r[4],area=sum(r[6:9])) for r in data if r[1]=='BHI.3033']})
def check():
    summary,x,rows,b,z=extract()
    tab=pd.read_csv(PATH/'book/pressures.csv')
    bases=['area_mm2','stored_MPa','stored_force_label_MPa','proportional_label_MPa','proportional_same_pair_MPa']
    raw=tab[bases].to_numpy()
    delta=np.max(abs(x-raw)/raw);assert delta<2.e-14
    assert summary['changes']==get(PATH/'book/check.json')['differing_formula_cells']
    assert summary['opposite']==['Q','AB']
    out=summary|dict(max_rel=delta,reuse=propagation(b,z))
    dump(PATH/'profiles.csv',rows)
    put(PATH/'independent.json',out)
    print(json.dumps(out,indent=1,ensure_ascii=False))
if __name__=='__main__':check()