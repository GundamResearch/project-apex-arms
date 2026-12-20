"""Reconstruct the empirical checks from pinned source files. No web access.
Use plain CSV outputs to distinguish fossil measurements from model outputs.
"""
from io_apex import RAW,OUT,verify_raw,get,put,dump
import numpy as np, pandas as pd,openpyxl,xlrd
import math,io,zipfile,re
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET
R=OUT/'observations'
def save(x,name):
    R.mkdir(parents=True,exist_ok=True)
    x.to_csv(R/(name+'.csv'),index=False)
    return x
def readwb(filename):
    return openpyxl.load_workbook(io.BytesIO((RAW/filename).read_bytes()),read_only=True,data_only=True)
def aggregate(m,p,a):
    total=m.sum()
    cm=m@p/total
    v=(p-cm).T@(m[:,None]*(p-cm))
    return np.r_[total,cm,np.ravel(a.sum(0)+np.eye(3)*np.trace(v)-v)]
def checkbody():
    ref=get(RAW/'reference_body.json')
    # Published XML -> world tensor, independent of the registered atlas
    files=ET.parse(RAW/'peerj-05-3420-s004.xml')
    m=[];a=[];p=[];astatic=[];pstatic=[]
    for b in files.findall('BODY'):
        x,y,z,u,v,w=map(float,b.get('MOI').split())
        mat=np.array([[x,u,v],[u,y,w],[v,w,z]])
        rot=Rotation.from_quat(np.array(b.get('Quaternion').split()[1:],float),scalar_first=True).as_matrix()
        a.append(rot@mat@rot.T)
        astatic.append(mat)
        pstatic.append([-float(s) for s in b.get('Offset').split()])
        p.append([float(x) for x in b.get('Position').split()[1:]])
        m.append(float(b.get('Mass')))
    hip=np.mean([np.array(files.find("JOINT[@ID='"+s+"HipJoint']").get('HingeAnchor').split()[1:],float) for s in ['Left','Right']],axis=0)+pstatic[0]
    assert np.max(abs(hip-ref['hip_origin']))<1e-10
    xml=aggregate(np.array(m),np.array(pstatic)-hip,np.array(astatic))
    moving=aggregate(np.array(m),np.array(p),np.array(a))
    q=ref['parts']
    m=np.array([b['mass'] for b in q])
    p=np.array([b['pos'] for b in q])
    a=np.array([b['mass']*(np.trace(b['C'])*np.eye(3)-b['C']) for b in q])
    registered=aggregate(m,p,a)
    tab=pd.DataFrame({'metric':['mass_kg','x_m','y_m','z_m']+['I'+t+'_kg_m2' for t in ('xx','xy','xz','yx','yy','yz','zx','zy','zz')],'XML_static':xml,'XML_gait_world':moving,'atlas':registered,'difference':registered-xml})
    save(tab,'stan')
    assert np.max(abs(xml-registered))<1e-7,np.max(abs(xml-registered))
    return dict(parts_input=len(files.findall('BODY')),parts_registered=len(q),mass=float(xml[0]),yaw=float(xml[-1]),gait_yaw=float(moving[-1]),max_abs_mixed_units=float(np.max(abs(xml-registered))))
def checkjaw():
    sh=readwb('41598_2017_2161_MOESM1_ESM.xls').worksheets[0]
    a=list(sh.values)
    vals=lambda i: np.array(a[i-1][1:9],float)
    moments=vals(13)*vals(15)*vals(17)/100
    torque=moments.sum()*2/100
    expected=np.array([row[1] for row in a[21:24]])
    p=torque/np.array([1.3,.95,.67])
    err=float(np.max(abs(p-expected)))
    assert err<1e-7 and np.max(abs(moments-vals(19)))<1e-6
    save(pd.DataFrame(dict(tooth=['P1','M5','M12'],outlever_m=[1.30,.95,.67],pred_N=p,ref_N=expected)),'stan_jaw')
    return dict(torque_Nm=float(torque),posterior_N=float(p[-1]),max_abs_N=err)
def closure():
    a=list(readwb('peerj-07-6432-s003.xlsx').worksheets[0].values)
    recs=[]
    for j,row in enumerate(a,1):
        if not isinstance(row[1],(int,float)) or not isinstance(row[13],(int,float)):continue
        name,ml,xl,il,mb,xb,ib=row[:7]
        # reduced-mass expression avoids a shared parallel-axis implementation
        q=il+ib+ml*mb/(ml+mb)*(xl-xb)**2
        recs.append(dict(row=j,name=name,M=mb+2*ml,I_body=ib,I_one_leg=q,reported=row[13],difference=q-row[13]))
    df=save(pd.DataFrame(recs),'parallel_axis')
    assert len(df)==36 and abs(df.difference).max()<1e-7
    # Only the second panel, not the alternate poses as additional taxa.
    pan=df[df.row>=26].copy()
    pan['genus']=pan.name.str.split().str[0]
    pan['scale_resid']=np.log(pan.I_one_leg)-(5/3)*np.log(pan.M)
    pan['tyr']=pan.genus.isin(['Daspletosaurus','Gorgosaurus','Tyrannosaurus','Tarbosaurus','Raptorex'])
    pan['pred_from_rest']=np.exp(pan[~pan.tyr].groupby('genus').scale_resid.mean().mean())*pan.M**(5/3)
    pan['abs_log_err']=abs(np.log(pan.I_one_leg/pan.pred_from_rest))
    save(pan,'inertia_transfer')
    return dict(n=len(df),max_abs_kg_m2=float(abs(df.difference).max()),n_check=int(pan.tyr.sum()),median_factor=float(np.exp(pan[pan.tyr].abs_log_err.median())))
def cross_scaled(df,x,y,b,group,label):
    # test shape of a scaling law, refitting ONLY the intercept outside the held group
    d=df.copy();d['log_x']=np.log(d[x]);d['log_y']=np.log(d[y])
    d['resid']=d.log_y-b*d.log_x
    for g,sub in d.groupby(group):
        train=d[d[group]!=g]
        a=train.resid.mean()
        fit=np.polyfit(train.log_x,train.log_y,1)
        d.loc[sub.index,'power_fixed']=np.exp(a+b*sub.log_x)
        d.loc[sub.index,'power_free']=np.exp(np.polyval(fit,sub.log_x))
    d['factor_fixed']=np.exp(abs(np.log(d.power_fixed/d[y])))
    d['factor_free']=np.exp(abs(np.log(d.power_free/d[y])))
    save(d,label)
    return dict(rows=len(d),groups=int(d[group].nunique()),exponent=b,in_sample_exponent=float(np.polyfit(d.log_x,d.log_y,1)[0]),median_error_factor=float(d.factor_fixed.median()),median_free_factor=float(d.factor_free.median()),max_error_factor=float(d.factor_fixed.max()))
def crocs():
    rows=[]
    t=ET.parse(RAW/'PMC3303775.1.xml')
    for tr in t.find('.//table-wrap').findall('.//tr')[1:]:
        fields=[''.join(e.itertext()).strip() for e in tr]
        if not fields[1] or fields[0]=='Total':continue
        rows.append(dict(taxon=fields[0],genus=fields[0].split()[0],n=int(fields[1]),MRP=float(fields[2]),kg=float(fields[3]),N=float(fields[7])))
    assert len(rows)==23
    return cross_scaled(pd.DataFrame(rows),'kg','N',2/3,'genus','crocodilians')
def bites():
    df=pd.read_excel(RAW/'peerj-10-13731-s009.xlsx',sheet_name='BiteForce_DrySkull',engine='openpyxl')
    df=df[['Genus','BiteForce_Posterior','W_Sk','L_Sk']].copy()
    df['group']=df.Genus.str.split('_').str[0]
    df.loc[df.group.isin(['Gorgosaurus','Tarbosaurus','Tyrannosaurus','Daspletosaurus']),'group']='Tyrannosauridae'
    return cross_scaled(df,'W_Sk','BiteForce_Posterior',2,'group','reconstructed_bites')
def transport():
    # Read table delimiters directly in this pinned legacy Word stream. Never execute macros.
    b=(RAW/'pone.0007783.s002.doc').read_bytes()
    t=b[b.index(b'Bobwhite quail'):].decode('latin1')
    records=[]
    for row in t.split('\x07\x07'):
        a=row.split('\x07')
        if len(a)<9:break
        species=a[0].split(' (')[0]
        records.append(dict(row=len(records)+1,animal=a[0],species=species,mass=float(a[1]),hip_cm=float(a[2]),O2_ml_kg_m=float(a[3]),bird=species in ['Emu','Ostrich','Guinea Fowl','Turkey','Rhea','Bobwhite quail']))
    df=pd.DataFrame(records)
    assert len(df)==15,len(df)
    df['pred']=90.284*df.hip_cm**(-.77)/20.1
    df['factor']=np.exp(abs(np.log(df.pred/df.O2_ml_kg_m)))
    save(df,'transport')
    return dict(rows=len(df),n_bird=int(df.bird.sum()),unique_animals=int(df.species.nunique()),bird_median_factor=float(df[df.bird].factor.median()),all_median_factor=float(df.factor.median()),max_factor=float(df.factor.max()))
def cenogrid():
    f=(RAW/'cenogrid.tsv').read_text(encoding='utf-8').split('*/\n',1)[1]
    data=pd.read_csv(io.StringIO(f),sep='\t',usecols=[4,15,18],low_memory=False)
    assert '18O' in data.columns[1] and 'CorrAdjusted' in data.columns[1]
    data.columns=['Ma','delta18O','smoothed']
    data=data[(data.Ma>=0)&(data.Ma<66)].copy()
    data['bin']=np.floor(data.Ma*2).astype(int)
    d=data.groupby('bin').agg(n=('delta18O','count'),median=('delta18O','median'),mean_smooth=('smoothed','mean'),q10=('delta18O',lambda x:x.quantile(.1)),q90=('delta18O',lambda x:x.quantile(.9)))
    d['Ma_mid']=d.index*.5+.25
    d=d.iloc[::-1].reset_index(drop=True)
    assert len(d)==132 and (d.n>0).all()
    d['centered']=(d['median']-d['median'].median())/(d['median'].quantile(.9)-d['median'].quantile(.1))
    save(d,'isotope_template')
    return dict(rows=int(d.n.sum()),bins=len(d),min_n=int(d.n.min()),max_n=int(d.n.max()))
def references():
    b=readwb('BRV-100-1829-s006.xlsx')
    v=list(b.worksheets[1].values)
    recs=[]
    for col in list(zip(*v))[1:]:
        if col[0] is None:continue
        recs.append(dict(taxon=col[0],**{r[0].strip().replace(' ','_'):col[i] for i,r in enumerate(v[1:7],1)}))
    d=save(pd.DataFrame(recs),'body_mass_variants')
    h=ET.parse(RAW/'PMC3036655.1.xml').find('.//table-wrap')
    records=[]
    for j,row in zip([2,4,6,8,10],['Upper','Doldrums_lag','3B1_lag','Lower','Total']):
        tr=h.findall('.//tr')[j]
        values=[''.join(t.itertext()).strip() for t in tr][2:]
        # In the source XML the n and the printed percentage are concatenated.
        # Transcribe n, then check BOTH printed fields and the source totals.
        raw={'Upper':[23,5,5,0,0,0,0],'Doldrums_lag':[16,9,7,4,2,1,0],'3B1_lag':[23,19,18,7,2,1,0],'Lower':[11,11,6,4,5,0,2],'Total':[73,44,36,15,9,2,2]}[row]
        printed=[]
        for s,n in zip(values,raw):
            assert (not s and n==0) or (s.startswith(str(n)) and s.endswith('%'))
            printed.append(int(s[len(str(n)):-1]) if s else 0)
        records.append(dict(level=row,**dict(zip(['Tric','Tyrn','Edmn','Thes','Orni','Pachy','Anky'],raw)),pct_printed=' '.join(map(str,printed)),total=sum(raw)))
    a=save(pd.DataFrame(records),'hell_creek')
    assert np.all(a.iloc[:4,1:8].sum(axis=0).values==a.iloc[4,1:8].values)
    z=zipfile.ZipFile(RAW/'sciadv.aeb7653_data_s1_to_s3.zip')
    sh=xlrd.open_workbook(file_contents=z.read('aeb7653_data_s1.xls')).sheet_by_index(0)
    p=pd.DataFrame([sh.row_values(i) for i in range(1,sh.nrows)],columns=sh.row_values(0))
    p=save(p[(p.Taxon=='Tyrannosaurus rex')&(p['Material type']=='enamel')],'enamel')
    assert len(p)==3
    return dict(enamel_teeth=len(p),taxa=len(d),census_total=int(a.iloc[-1].total))
def run():
    ans=dict(inputs=verify_raw(),body=checkbody(),jaw=checkjaw(),parallel_axis=closure(),crocodilians=crocs(),dry_skulls=bites(),transport=transport(),isotope=cenogrid(),sources=references())
    put(R/'checks.json',ans)
    print(ans)
if __name__=='__main__':run()
