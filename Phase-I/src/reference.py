"""Primary-data checks. Nothing here is an in-vivo measurement of performance."""
from common import *
import xml.etree.ElementTree as E
import re
from zipfile import ZipFile
from openpyxl import load_workbook
from scipy.spatial import ConvexHull
from scipy.signal import butter,sosfilt
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
import trimesh
def mass_fit():
    # Sources S1, Tables S1: 39 extant taxa, intercept constrained to zero.
    xml=E.fromstring(ZipFile(D/'peerj-05-3420-s001.docx').read('word/document.xml'))
    lines=[[''.join(t.text or '' for t in c.findall('.//{*}t')) for c in a.findall('./{*}tc')] for a in xml.find('.//{*}tbl').findall('./{*}tr')][1:]
    table(IN/'Sellers-TableS1.csv',[dict(species=r[0],hull_m3=float(r[1]),kg=float(r[2])) for r in lines])
    v,m=np.asarray([r[1:] for r in lines],float).T
    Gram=np.array([v,m])@np.array([v,m]).T
    axis=np.linalg.eigh(Gram)[1][:,-1]
    sma=np.linalg.norm(m)/np.linalg.norm(v)
    # Bootstrap estimates instability of a small, size-skewed calibration sample. Not a PI for Stan.
    rng=np.random.default_rng(961201);k=rng.integers(0,len(m),(50000,len(m)))
    boot=np.sqrt((m[k]**2).sum(1)/(v[k]**2).sum(1))
    leave=np.sqrt((m@m-m*m)/(v@v-v*v))
    return dict(n=len(m),OLS=v@m/(v@v),SMA=sma,MA=axis[1]/axis[0],SMA_published=1073.292,rounded_hull_m3=6.714,
        prediction_rounded_kg=6.714*sma,inferred_unrounded_hull_m3=7206.496/sma,reported_supplement_kg=7206.496,
        reported_text_kg=7206.7,bootstrap_seed=961201,bootstrap_B=len(boot),sma_bootstrap_025_50_975=np.quantile(boot,[.025,.5,.975]),
        leave_one_min_max=[leave.min(),leave.max()],largest_influence=lines[int(abs(leave-sma).argmax())][0])
def jaws():
    f=next(D.glob('41598*_ESM.xls'))
    # The file has an xls extension but is an OpenXML workbook.
    wb=load_workbook(f.open('rb'),data_only=True)
    s,t=[list(sh.values) for sh in wb]
    grab=lambda idx: np.array(s[idx-1][1:9],float)
    areas=grab(7)/1.056/grab(6)
    total=areas*32.4
    vert=grab(13)
    moments=vert*grab(15)*grab(17)/100
    joint_moment=moments.sum()*2/100
    outs=np.array([1.30,.95,.67])
    bite=joint_moment/outs
    fixed=np.array([s[i][1] for i in (21,22,23)])
    head_mass=2*grab(7).sum()*1.056/1000
    table(IN/'Gignac-S1.csv',[dict(name=name,length_cm=L,volume_cm3=V,PCSA_cm2=P,force_N=T,vertical_N=Y,arm_cm=H,single_moment_Ncm=M) for name,L,V,P,T,Y,H,M in zip(s[3][1:9],grab(6),grab(7),areas,total,vert,grab(15),moments)])
    tooth=[]; pressure=[];ind=[10,11,12,4,5,6] # zero-based S2D teeth L3 L4 L5 R3 R4 R5
    for i in range(7):
        for col in range(1,7):
            a=t[52+i][col];force=t[39][ind[col-1]]
            pred=force/a; ref=t[66+i][col]
            pressure.append(dict(tooth=['L3','L4','L5','R3','R4','R5'][col-1],depth_mm=t[52+i][0],area_mm2=a,F_N=force,pred_MPa=pred,ref_MPa=ref,error_MPa=pred-ref))
    table(IN/'Gignac-S2-pressure.csv',pressure)
    for i in range(7):
        # S2B provides a summed moment. S1 separately gives rounded levers for Stan.
        S2=t[15+i];moment=S2[13]
        for j in [3,4,5,6,7,9,10,11,12,13]:
            out=t[27+i][j]; ref=t[39+i][j]
            if not all(isinstance(e,(float,int)) for e in (moment,out,ref)) or not out:continue
            tooth.append(dict(specimen=S2[0],tooth=t[38][j],moment_Ncm=moment,out_cm=out,pred_N=moment/out,ref_N=ref,error_N=moment/out-ref))
    table(IN/'Gignac-S2-teeth.csv',tooth)
    return dict(torque_Nm=joint_moment,arms_m=outs,forces_N=bite,ref_N=fixed,max_err_N=abs(bite-fixed).max(),
        width_m=t[3][1]/100,skull_length_m=t[3][2]/100,pcsa_residual_cm2=abs(areas-grab(10)).max(),contractile_residual_N=abs(total-grab(12)).max(),
        vertical_over_total_max=(vert/total).max(),clipped_force_change_pct=100*(np.dot(np.minimum(total,vert),grab(15))/moments.sum()-1),
        reconstructed_jaw_muscle_kg_if_rho1056=head_mass,S2_n=len(tooth),S2_max_err_N=max(abs(a['error_N']) for a in tooth),
        S2_npress=len(pressure),S2_max_err_MPa=max(abs(a['error_MPa']) for a in pressure),
        left_m5_area_mm2=[t[52+i][3] for i in range(7)],left_m5_depth_mm=[t[52+i][0] for i in range(7)])
def paper_table(pmc,num):
    xml=E.parse(D/f'PMC{pmc}.1.xml')
    return [[''.join(c.itertext()).strip() for c in row] for row in xml.findall('.//table-wrap')[num-1].findall('.//tr')]
def inertia_other():
    book=load_workbook(D/'peerj-07-6432-s003.xlsx',data_only=True).active
    rows=[]
    for i,row in enumerate(book.values,1):
        if not all(isinstance(a,(int,float)) for a in row[1:7]+row[13:14]) or not row[0]:continue
        m,x,I,M,X,J=row[1:7];ref=row[13]
        cm=(m*x+M*X)/(m+M)
        pred=I+J+m*M/(m+M)*(x-X)**2
        rows.append(dict(row=i,taxon=row[0],leg_kg=m,body_kg=M,leg_x=x,body_x=X,leg_I=I,body_I=J,cm=cm,pred=pred,ref=ref,error=pred-ref))
    table(IN/'Snively-S3.csv',rows)
    published=paper_table('6387760',3)[2:]
    comp=[]
    for sub,ix in [('Acrocanthosaurus',31),('Giganotosaurus',32),('Tyrannosaurus rex (adult)',16),('Tyrannosaurus rex (adult)',42)]:
        r=[s for s in rows if s['row']==ix][0]
        art=[s for s in published if s[0].startswith(sub)][int(ix==42)]
        v=[float(s.replace(',','')) for s in art[1:]]
        comp.append(dict(taxon=r['taxon'],S3_row=ix,area_cm2=v[0],Table3_mass_kg=v[1],S3_mass2legs_kg=r['body_kg']+2*r['leg_kg'],
            Table3_axial=v[3],S3_axial=r['body_I'],Table3_withleg=v[5],S3_withleg=r['pred'],Table3_A_over_I=v[0]/v[3],S3_A_over_I=v[0]/r['body_I'],S3_A_over_withleg=v[0]/r['pred']))
    table(IN/'Snively-crosscheck.csv',comp)
    return dict(n=len(rows),max_err=max(abs(r['error']) for r in rows),mismatches=[r['row'] for r in rows if abs(r['error'])>1e-5],compare=comp)
def cranial():
    data=readj(D/'rowe_files.json')
    rows=[]
    for tb in (1,2):
        for row in paper_table('11387897',tb)[1:]:
            v=np.array([float(a.rstrip('%')) for a in row[1:]])
            # Published values are the symmetric percent difference, not a signed percent change.
            for i in (1,2):
                p=200*abs(v[i]-v[0])/(v[0]+v[i])
                rows.append(dict(table=tb,taxon=row[0],muscle_change_pct=10 if i==1 else -10,base=v[0],trial=v[i],symmetric_pct=p,article_pct=v[i+2],error_pp=p-v[i+2]))
    table(IN/'Rowe-sensitivity.csv',rows)
    return dict(dataset_doi='10.17632/7sshbwc6ms.1',files=[x['filename'] for x in data],n_files=len(data),
        filenames_mention_Stan=sum(bool(re.search('3033|Stan',a['filename'],re.I)) for a in data),differences=len(rows),
        max_abs_diff_pp=max(abs(r['error_pp']) for r in rows),Sue=[r for r in rows if '2081' in r['taxon']],cae_solved=False)

def moments(b):
    a,c,d,e,f,h=nvec(b.get('MOI'))
    return np.array([[a,e,f],[e,c,h],[f,h,d]])
def tensor2cov(I):return np.eye(3)*np.trace(I)/2-I
def cov2tensor(C):return np.eye(3)*np.trace(C)-C
def aggregate(pos,weight,cov):
    m=weight.sum()
    cm=weight@pos/m
    d=pos-cm
    C=(d.T*weight)@d+np.einsum('i,ijk->jk',weight,cov)
    return cm,cov2tensor(C)
def anatomy():
    sk=readj(IN/'skeleton.json')
    x=E.parse(raw_gait())
    xx=x.findall('BODY')
    hip=np.mean([nvec(x.find("JOINT[@ID='"+s+"HipJoint']").get('HingeAnchor').split(' ',1)[-1]) for s in ('Left','Right')],0)-nvec(xx[0].get('Offset'))
    V=np.load(W/'bone_cloud.npz')['Trunk']
    parts=[x for x in readtab(IN/'bone_parts.csv') if x['body']=='Trunk']
    keys=[]
    for p in parts:
        k=p['part'].split('_Untitled')[0]
        keys.append('tail' if 'caudal' in k or 'haemal' in k else 'neck' if 'cervical' in k or 'c_ribs' in k or 'atlas' in k else 'upper' if k in ['stan_skull','Upper_teeth','palette'] else 'lower' if k in ['stan_mandible','lower_teeth'] else 'body')
    g1=np.repeat(keys,[int(r['n_v']) for r in parts])
    groups=['upper','lower','neck','body','tail']
    hull=[trimesh.convex.convex_hull(V[g1==k]) for k in groups]
    volume=np.array([c.volume for c in hull])
    pos=np.array([c.center_mass for c in hull])
    C=np.array([tensor2cov(c.moment_inertia/c.volume) for c in hull])
    axial_mass=float(xx[0].get('Mass'))
    m=volume/volume.sum()*axial_mass
    refcm=-nvec(xx[0].get('Offset'))
    refI=moments(xx[0])
    cm,I=aggregate(pos,m,C)
    # Register an affine correction for the small mismatch in reconstructed hull moments.
    # The transform is global, imposed once before the virtual experiments.
    L=np.linalg.cholesky(tensor2cov(refI))@np.linalg.inv(np.linalg.cholesky(tensor2cov(I)))
    pos_new=(pos-cm)@L.T+refcm
    Cnew=L@C@L.T
    cm_fit,I_fit=aggregate(pos_new,m,Cnew)
    full=[]
    for k,n in enumerate(groups):
        full.append(dict(name=n,mass=m[k],pos=pos_new[k]-hip,C=Cnew[k],hull_volume=volume[k],bounds=hull[k].bounds-hip))
    for b in xx[1:]:
        full.append(dict(name=b.get('ID'),mass=float(b.get('Mass')),pos=-nvec(b.get('Offset'))-hip,C=tensor2cov(moments(b))/float(b.get('Mass'))))
    ps=np.array([p['pos'] for p in full]);ms=np.array([p['mass'] for p in full]);Cs=np.array([p['C'] for p in full])
    bodycm,bodyI=aggregate(ps,ms,Cs)
    vol15=sk['hull_15_sum']-sk['hull_15']['Trunk']+volume.sum()
    pivots={}
    for j in x.findall("JOINT[@Type='Hinge']"):
        a=j.get('HingeAnchor').split()
        t=x.find("BODY[@ID='"+a[0]+"']")
        pivots[j.get('ID')]=np.array(a[1:],float)-nvec(t.get('Offset'))-hip
    first=sk['parts'][0]
    out=dict(parts=full,pivots=pivots,hip_origin=hip,whole_mass=ms.sum(),COM=bodycm,whole_I=bodyI,trunk_mass=axial_mass,
        trunk_COM=refcm-hip,trunk_I=refI,reg_L=L,raw_cm_error_m=cm-refcm,raw_I_error_pct=(np.diag(I)/np.diag(refI)-1)*100,
        registered_cm_abs_m=abs(cm_fit-refcm).max(),registered_I_abs=abs(I_fit-refI).max(),hull_m3=vol15,unsplit_axial_m3=sk['hull_15_sum'],
        total_length=first['bounds_m'][1][0]-first['bounds_m'][0][0],head_x=first['bounds_m'][1][0]-hip[0],tail_x=first['bounds_m'][0][0]-hip[0],
        xml_integration_step_s=float(x.find('GLOBAL').get('IntegrationStepSize')),muscles=len(x.findall('MUSCLE')),bodies=len(xx))
    writej(IN/'reference_body.json',out)
    return {k:v for k,v in out.items() if k not in ['parts','pivots']}
def bitmap(j):
    nx,ny=map(int,j.get('StressBitmapDimensions').split())
    dx,dy=nvec(j.get('StressBitmapPixelSize'))
    # GaitSym reads the bitmap bottom-up, then puts material at the cell centres.
    a=np.fromiter((int(i) for i in j.get('StressBitmap') if i in '01'),int).reshape(ny,nx)[::-1]
    y,x=np.where(a)
    points=np.c_[(x+.5)*dx,(y+.5)*dy]
    ctr=points.mean(0)
    points-=ctr
    return points,dx*dy,ctr
def independent_section(pts,da,loads):
    # Balance axial force and the two bending moments, using a linear stress basis.
    # Filtering commutes with the linear solve, NOT with the subsequent min/max.
    q=np.c_[np.ones(len(pts)),pts[:,1],-pts[:,0]]
    B=np.linalg.solve((q.T@q)*da,q[ConvexHull(pts).vertices].T)
    stress=loads@B
    return np.c_[stress.min(1),stress.max(1)]
def replay_audit(code):
    x=E.parse(raw_gait(code)); b=x.findall('BODY')
    orig=np.load(RES/'gait2016'/f'{code}.npz')
    t=np.load(RES/'gait'/f'{code}.npz')
    info=readj(RES/'gait'/f'{code}_run.json')
    dt=float(x.find('GLOBAL').get('IntegrationStepSize'))
    cycle=float(x.find('DRIVER').get('CycleTimes').split()[0])
    err=max(float(abs(t[n]-orig[n]).max()) for n in info['bodies']+info['joints'])
    sas=[]; sections={}; series={}
    for k,n in enumerate(info['joints']):
        j=x.find("JOINT[@ID='"+n+"']")
        p,da,ctr=bitmap(j)
        ix,iy,ixy=np.sum(p[:,1]**2)*da,np.sum(p[:,0]**2)*da,(p[:,0]@p[:,1])*da
        stats=np.r_[ctr,len(p)*da,ix,iy,ixy]
        check=t[n+'-section']
        assert np.allclose(stats,check,atol=1e-12)
        sec=t[n]
        hz=float(j.get('StressLimitCutoffFrequency'))
        sos=butter(2,hz,fs=1/dt,output='sos')
        loads=sec[:,12:15] # Fz, Mx, My
        fl=sosfilt(sos,loads,axis=0)
        pred=independent_section(p,da,loads)
        pred5=independent_section(p,da,fl)
        real=sec[:,16:18];real5=sec[:,18:20]
        peak=np.max(abs(real5))
        sas.append(dict(source=code,joint=n,n_pixels=len(p),A=stats[2],Ix=ix,Iy=iy,Ixy=ixy,raw_error_Pa=abs(pred-real).max(),filt_error_Pa=abs(pred5-real5).max(),
            filtered_error_relative=abs(pred5-real5).max()/peak,peak_MPa=peak*1e-6,raw_peak_MPa=abs(real).max()*1e-6,peak_time_s=sec[abs(real5).max(1).argmax(),0]))
        sections[n]=dict(xy=p,pixel_area=da,origin=ctr,area=stats[2],Ix=ix,Iy=iy,Ixy=ixy)
        series[n]=fl
    if str(code)=='4':writej(IN/'sections.json',sections)
    np.savez_compressed(RES/'gait'/f'{code}_loads5Hz.npz',**series)
    # Legacy has no contact list in this CLI path. Only use 2017 GRFs after momentum audit.
    v=sum(float(j.get('Mass'))*t[j.get('ID')][:,4:7] for j in b)
    m0=sum(float(j.get('Mass'))*nvec(j.get('LinearVelocity')) for j in b)
    mass=sum(float(j.get('Mass')) for j in b)
    L,R=t['LeftGRF'],t['RightGRF']
    f=L[:,:3]+R[:,:3]
    total=f+mass*nvec(x.find('GLOBAL').get('GravityVector'))
    impulse=np.cumsum(total,axis=0)[::50]*dt
    res=np.abs(v-m0-impulse).max(0)
    n=len(f); stop=n*dt;speed=info['score_m']/stop
    # Duty and flight fractions over complete cycles; report full run separately.
    ncut=int(cycle/dt*int(stop/cycle))
    stance=(np.array([L[:ncut,2],R[:ncut,2]])>100)
    flight=~np.any(stance,axis=0)
    ff=(f[:,2]<100)
    longest=max([0]+list(np.diff(np.flatnonzero(np.diff(np.r_[0,flight.astype(int),0])))[::2]))
    meta=dict(code=code,steps=n,duration=stop,cycle=cycle,cycles=int(stop/cycle),score_m=info['score_m'],mean_speed_m_s=speed,
        full_duration=bool(stop>=float(x.find('GLOBAL').get('TimeLimit'))),mean_speed_in_full_cycles_m_s=np.interp(ncut*dt,t['Trunk'][:,0],t['Trunk'][:,1])/(ncut*dt),
        peak5_MPa=max(a['peak_MPa'] for a in sas),limit_MPa=float(x.find("JOINT[@Type='Fixed']").get('StressLimit'))*1e-6,
        max_rel_beam_error=max(a['filtered_error_relative'] for a in sas),max_momentum_error_Ns=res,
        duty_left_right=stance.mean(1),flight_fraction=flight.mean(),flight_all=ff.mean(),longest_flight_s=longest*dt,
        max_abs_v16_v17_bodies_joints=err,contacts='2017 GRFs only; 2016 CLI contact lists empty',dt=dt)
    return meta,sas
def main():
    summ=dict(mass=mass_fit(),bite=jaws(),turn=inertia_other(),skull=cranial(),body=anatomy())
    allrows=[]
    for k in ['4','5']:
        meta,rows=replay_audit(k)
        summ['gait'+k]=meta;allrows+=rows
        print(k,meta)
    table(RES/'beam_validation.csv',allrows)
    writej(RES/'reference.json',summ)
    checkpoint('reference',mass=summ['body']['whole_mass'],gait_steps=[summ['gait'+k]['steps'] for k in ['4','5']])
    print('body',summ['body'])
if __name__=='__main__':main()