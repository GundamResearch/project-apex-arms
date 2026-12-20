"""APEX reference reconstruction. No installation needed for base verification.
Optional --scan PATH reads only AxialSkeleton.obj from the original Figshare archive.
"""
from pathlib import Path
import sys,math,hashlib,json,zipfile,csv,re,argparse,xml.etree.ElementTree as ET
from decimal import Decimal as D,getcontext
from itertools import product
getcontext().prec=52
HERE=Path(__file__).resolve().parent
ROOT=HERE if (HERE/'data').is_dir() else HERE.parent
RAW=ROOT/'data/raw'
DIMS=range(3)
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def filehash(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(h.read()).hexdigest()
def tab(f):
    with f.open('r',encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def xml():
    t=ET.parse(RAW/'peerj-05-3420-s004.xml')
    bodies=t.findall('BODY');assert len(bodies)==21 and len(t.findall('MUSCLE'))==78
    rows=[]
    for a in bodies:
        m=D(a.get('Mass'));p=[-D(v) for v in a.get('Offset').split()]
        x,y,z,xy,xz,yz=map(D,a.get('MOI').split())
        rows.append((m,p,[[x,xy,xz],[xy,y,yz],[xz,yz,z]]))
    def joint(side):
        a=t.find("JOINT[@ID='"+side+"HipJoint']").get("HingeAnchor").split()
        assert a[0]=='Trunk'
        return list(map(D,a[1:]))
    hip=[(x+y)/2+z for x,y,z in zip(joint('Left'),joint('Right'),rows[0][1])]
    M=sum(k[0] for k in rows)
    com=[sum(m*p[j] for m,p,I in rows)/M for j in DIMS]
    J=[[D(0)]*3 for i in DIMS]
    for m,p,I in rows:
        r=[v-w for v,w in zip(p,com)]
        for a,b in product(DIMS,repeat=2):
            J[a][b]+=I[a][b]+m*((sum(t*t for t in r) if a==b else D(0))-r[a]*r[b])
    ref=read(RAW/'reference_body.json')
    c=[i-j for i,j in zip(com,hip)]
    errM=abs(float(M)-ref['whole_mass'])
    errC=max(abs(float(k)-v) for k,v in zip(c,ref['COM']))
    errI=max(abs(float(J[i][j])-ref['whole_I'][i][j]) for i,j in product(DIMS,repeat=2))
    assert errM<1.e-8 and errC<1.e-9 and errI<1.e-7,(errM,errC,errI)
    assert len(ref['parts'])==25
    return dict(bodies=len(rows),muscles=78,mass=float(M),reference_parts=25,hip=list(map(float,hip)),centroid=list(map(float,c)),
        central_inertia=[list(map(float,j)) for j in J],mass_absolute=errM,centroid_absolute=errC,inertia_absolute=errI),rows
def snively():
    with zipfile.ZipFile(RAW/'peerj-07-6432-s003.xlsx') as z:
        t=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    vals={}
    for a in t.findall('.//{*}c'):
        v=a.find('{*}v')
        if v is not None and v.text and a.get('t') in (None,'n'):vals[a.get('r')]=D(v.text)
    rows=[]
    for j in range(2,47):
        if 'N'+str(j) not in vals:continue
        b,c,d,e,f,g,n=(vals[k+str(j)] for k in 'BCDEFGN')
        # Reduced mass identity, independent of the centroid calculation in H:M.
        result=g+d+(b*e)/(b+e)*(c-f)**2
        rows.append(dict(row=j,observed=float(n),calculated=float(result),error=float(abs(n-result))))
    assert len(rows)==36 and max(q['error'] for q in rows)<1.e-7
    return rows
def scan(f,ref,xmlrows,hip):
    import numpy as np
    from scipy.spatial import ConvexHull
    # Compute moments of tetrahedra from a fixed interior point to hull faces.
    def integrate(P):
        v=P.mean(0);q=ConvexHull(P);A=P[q.simplices]-v
        w=np.abs(np.linalg.det(A))/6.
        assert abs(w.sum()-q.volume)<1.e-8
        total=A.sum(1)
        centroid=np.average(total,axis=0,weights=w)/4.
        second=(np.einsum('n,ni,nj->ij',w,total,total)+np.einsum('n,nki,nkj->ij',w,A,A))/(20.*w.sum())
        cov=second-np.outer(centroid,centroid)
        assert np.linalg.eigvalsh(cov).min()>0.
        return w.sum(),centroid+v,cov
    part=[p for p in tab(ROOT/'data/traits/bone_parts.csv') if p['body']=='Trunk']
    name=['upper','lower','neck','body','tail']
    def group(v):
        k=v.split('_Untitled')[0]
        if 'caudal' in k or 'haemal' in k:return 'tail'
        if 'cervical' in k or 'c_ribs' in k or 'atlas' in k:return 'neck'
        if k in ['stan_skull','Upper_teeth','palette']:return 'upper'
        if k in ['stan_mandible','lower_teeth']:return 'lower'
        return 'body'
    data={k:[] for k in name}
    with zipfile.ZipFile(f) as z:
        member,=[k for k in z.namelist() if k.endswith('/GaitSym Bones/AxialSkeleton.obj')]
        buf=z.read(member)
    blocks=re.split(rb'^o ([^\n]*)\n',buf,flags=re.M)
    names=[]
    for a,b in zip(blocks[1::2],blocks[2::2]):
        vectors=re.findall(rb'^v ([^\n]+)',b,re.M)
        if not vectors:continue
        P=np.fromstring(b' '.join(vectors).decode('ascii'),sep=' ').reshape(-1,3)
        tag=a.decode('utf-8').strip()
        names.append((tag,len(P)));data[group(tag)].append(P)
    assert names==[(r['part'],int(r['n_v'])) for r in part]
    del buf,blocks
    V,C,Q=[np.array(a) for a in zip(*(integrate(np.vstack(data[n])) for n in name))]
    M,P,I=xmlrows[0];weights=V*float(M)/V.sum()
    P=np.array(P,float);I=np.array(I,float);cm=np.average(C,axis=0,weights=weights)
    body=np.einsum('i,ijk->jk',weights,Q)+np.einsum('i,ij,ik->jk',weights,C-cm,C-cm)
    raw=np.trace(body)*np.eye(3)-body
    target=np.eye(3)*np.trace(I)/2-I
    L=np.linalg.cholesky(target)@np.linalg.inv(np.linalg.cholesky(body))
    C=(C-cm)@L.T+P-np.array(hip);Q=L@Q@L.T
    errors={}
    for key,arr in [('mass',weights),('pos',C),('C',Q)]:
        reference=np.array([r[key] for r in ref['parts'][:5]])
        errors[key]=float(abs(arr-reference).max())
    assert errors['mass']<1e-5 and errors['pos']<1e-7 and errors['C']<1e-7,errors
    return dict(source_sha256=filehash(f),objects=len(part),vertices=sum(n for k,n in names),raw_offset_m=(cm-P).tolist(),
       prior_diagonal_disagreement_pct=((np.diag(raw)/np.diag(I)-1)*100).tolist(),registered_error=errors)
def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    ap=argparse.ArgumentParser();ap.add_argument('--scan',type=Path);ap.add_argument('--output',type=Path)
    x=ap.parse_args()
    if (ROOT/'MANIFEST.csv').is_file():
        for r in tab(ROOT/'MANIFEST.csv'):assert filehash(ROOT/r['path'])==r['sha256'],r['path']
    obj,rows=xml()
    v=snively()
    obj['snively_n']=len(v);obj['snively_max']=max(r['error'] for r in v)
    if x.scan:obj['scan']=scan(x.scan,read(RAW/'reference_body.json'),rows,obj['hip'])
    if x.output:
        x.output.mkdir(parents=True,exist_ok=True)
        (x.output/'audit.json').write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
        with (x.output/'rotation.csv').open('w',encoding='utf-8',newline='') as h:
            z=csv.DictWriter(h,v[0].keys());z.writeheader();z.writerows(v)
    print('PASS',json.dumps(obj))
if __name__=='__main__':main()
