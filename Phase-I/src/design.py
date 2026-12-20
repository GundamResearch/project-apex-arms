"""Design space, SI properties of the calibrated 25-part reference and fixed tissue ledger."""
from common import *
import xml.etree.ElementTree as ET
ref=readj(IN/'reference_body.json')
bench=readj(RES/'reference.json')
M0=ref['whole_mass'];I0=ref['whole_I'][2][2]
BITE=bench['bite']['forces_N'][1]
GNAME=('head','neck','torso','tail','arm','thigh','shank','tarsus','foot')
def group(n):
    if n in ['upper','lower']:return 0
    if n in ('neck','body','tail'):return {'neck':1,'body':2,'tail':3}[n]
    return 5 if 'Thigh' in n else 6 if 'Shank' in n else 7 if 'Tarsus' in n else 8 if 'Pes' in n else 4
def aggregate(parts):
    p=np.array([a['pos'] for a in parts]); w=np.array([a['mass'] for a in parts])
    C=np.array([a['C'] for a in parts])
    mu=w@p/w.sum()
    V=(np.einsum('i,ijk->jk',w,C)+((p-mu).T*w)@(p-mu))/w.sum()
    return float(w.sum()),mu,V
sets=[[a for a in ref['parts'] if group(a['name'])==i] for i in range(9)]
R=[aggregate([a for a in A if i<4 or a['name'].startswith('Left')]) for i,A in enumerate(sets)]
M=np.array([sum(a['mass'] for a in A) for A in sets])
assert abs(M.sum()-M0)<1e-8
# An aggregate allocation hypothesis, not a compositional measurement of this fossil.
# Effective tissue accounting does not add the ODE actuator volumes on top of segment mass.
U=np.array([bench['bite']['reconstructed_jaw_muscle_kg_if_rho1056'],62,0,370,4,825,625,28,12.])
U[2]=.50*M0-U.sum()
K=np.array([150,19,375,93,2,154,139,64,30.])
P=M-K-U
assert min(P)>0
GS=ET.parse(raw_gait())
A0={j.get('ID')[5:]:float(j.get('PCA')) for j in GS.findall('MUSCLE')[:29]}
# Assumed sets contributing to fore-aft ground force, one side. The effective leverage
# coefficient is an assumption. The original individual-muscle solver is audited separately.
HIP_PCSA=sum(A0[k] for k in ['CFL','CFB','FTE','FTI1','FTI3','ILFB','ISTR'])
ANK_PCSA=sum(A0[k] for k in ['FB','FL','FDL','GL','GM'])
PIV={k.replace('Right','').replace('Joint',''):np.array(v) for k,v in ref['pivots'].items() if k.startswith('Right')}
PIV['Hip'][0]=PIV['Hip'][2]=0
# name, Chinese, low, high, reference, interpretation. All ratio parameters are dimensionless.
VARS=[
 ('s','体尺',.84,1.19,1,'s³ = total mass / reference mass'),
 ('hl','颅长',.72,1.32,1,'head length'),
 ('aspect','颅宽深比',.65,1.54,1,'width / depth ratio'),
 ('nl','颈长',.58,1.58,1,'neck length'),
 ('bl','躯干长',.78,1.24,1,'hip to shoulder girdle and tail root'),
 ('pel','躯干宽深比',.72,1.55,1,'torso width / depth ratio'),
 ('tl','尾长',.53,1.52,1,'tail behind sacrum'),
 ('al','前肢长',.45,2.10,1,'forelimb scale'),
 ('fl','股段长',.78,1.28,1,'thigh length'),
 ('sl','胫段长',.75,1.32,1,'shank length'),
 ('ml','跖段长',.62,1.50,1,'metatarsal length'),
 ('pl','足长',.76,1.38,1,'foot length'),
 ('pw','足宽',.76,1.50,1,'foot width'),
 ('jaw','颌肌配额',.68,1.50,1,'jaw muscle weight before normalization'),
 ('nmu','颈肌配额',.65,1.60,1,'neck muscle weight'),
 ('tmu','尾肌配额',.62,1.45,1,'tail muscle weight'),
 ('fmu','股肌配额',.79,1.28,1,'thigh muscle weight'),
 ('smu','胫肌配额',.75,1.30,1,'distal muscle weight'),
 ('hbo','颅骨配额',.76,1.36,1,'cranium and tooth bone weight'),
 ('fbo','股骨配额',.73,1.38,1,'femur bone weight'),
 ('sbo','胫骨配额',.72,1.38,1,'shank bone weight'),
 ('mbo','跖骨配额',.66,1.54,1,'metatarsal bone weight'),
 ('pbo','趾骨配额',.76,1.45,1,'digit bone weight'),
 ('lever','闭颌内力臂',.84,1.17,1,'adductor moment arm index'),
 ('row','后齿位置',.87,1.14,1,'M12 out-lever multiplier'),
 ('teeth','单侧有效齿数',9,16,12,'integer maxillary positions, virtual dental arc'),
 ('dental','牙体配额',.75,1.4,1,'fraction of cranial mineral allocated to crowns'),
 ('fa','股截面长宽比',.69,1.46,1,'femur pixel x/y aspect'),
 ('sa','胫截面长宽比',.69,1.46,1,'shank pixel x/y aspect'),
 ('ma','跖截面长宽比',.69,1.46,1,'metatarsal pixel x/y aspect')]
NAMES=[v[0] for v in VARS]
N=len(VARS)
LOW,HIGH,X0=np.array([v[2:5] for v in VARS],float).T
def config():
    rows=[dict(group=k,total_kg=m,muscle_kg=u,mineral_bearing_kg=b,other_kg=p) for k,m,u,b,p in zip(GNAME,M,U,K,P)]
    table(IN/'tissues.csv',rows)
    table(IN/'variables.csv',[dict(name=k,zh=zh,low=a,high=b,reference=x,meaning=desc) for k,zh,a,b,x,desc in VARS])
    return dict(variables=N,muscle=U.sum(),bone=K.sum(),passive=P.sum(),hip_area=HIP_PCSA,ankle_area=ANK_PCSA)
if __name__=='__main__':print(config())