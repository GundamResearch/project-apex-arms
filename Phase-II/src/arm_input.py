"""Small, auditable facts from the archived reconstruction (no executable extracted).

For regeneration only, pass the original Sellers et al. archive as the argument.
Its URL is https://ndownloader.figshare.com/files/7674388 (CC BY 4.0).
The simulation uses the resulting facts and therefore needs no 171 MB download.
"""
from mechanics import REF,JOINT,seg,REG,BASE
from traits_io import T,sha,RAW,put,OUT
from zipfile import ZipFile
import re,numpy as np,pandas as pd,pathlib,os,sys
from scipy.spatial import ConvexHull
from lxml import etree as ET
def extract(source,output):
    assert sha(source)=='89dd85e668cbf012e0aca76e344cae4b03e5be6e3bbdcb75ea79b1b904ab54b1'
    hip=np.asarray(REF['hip_origin'])
    with ZipFile(source) as z:
        records=[]
        for typ in ['RightHand','AxialSkeleton']:
            q=next(s for s in z.namelist() if s.endswith('/'+typ+'.obj'))
            name='';u=[]
            def consume(name,u):
                if not u:return
                a=np.fromstring(b' '.join(u),dtype='f8',sep=' ').reshape(-1,3)-hip
                records.append((name,a))
            for v in z.open(q):
                if v.startswith(b'o '):
                    consume(name,u);u=[]
                    name=v[2:].split(b'_Untitled')[0].strip().decode()
                elif v.startswith(b'v '):u.append(v[2:])
            consume(name,u)
    # Use the point furthest from the wrist and the in-plane mean, independently per ungual.
    wrist=seg('Right','Wrist')
    claw={}
    for name,v in records:
        if 'claw' not in name:continue
        d=np.linalg.norm(v-wrist,axis=1)
        claw[name[2]]=dict(n=len(v),tip=v[np.argmax(d)].tolist(),distal=v[d>=np.quantile(d,.95)].mean(0).tolist(),length=float(max(d)))
    assert len(claw)==2
    # Slices through the thoracic envelope. Omit scapulocoracoid from the primary
    # check since the shoulder is seated inside it. Also output inclusive stress case.
    thor=['rib_pair_','dorsal_','gastralia','furcula','stan_sacral']
    def hull(keys):
        v=np.vstack([a for n,a in records if n.startswith(tuple(keys))])
        h=ConvexHull(v)
        # Normal directions of an outer polytope. Keep axial and radial directions.
        k=480
        u=2*(np.arange(k)+.5)/k-1;a=np.arange(k)*np.pi*(3-np.sqrt(5))
        n=np.column_stack([np.sqrt(1-u*u)*np.cos(a),np.sqrt(1-u*u)*np.sin(a),u])
        n=np.vstack([n,np.eye(3),-np.eye(3)])
        dist=np.max(v[h.vertices]@n.T,axis=0)
        faces=np.column_stack([n,-dist])
        return dict(vertices=len(v),hull=len(h.vertices),volume=h.volume,faces=faces.tolist())
    ht=hull(thor);hg=hull(thor+['scap_corcoid'])
    pins={n:seg('Right',n).tolist() for n in ('Shoulder','Elbow','Wrist')}
    r=ET.parse(str(RAW/'peerj-05-3420-s004.xml'),ET.XMLParser(no_network=True,resolve_entities=False))
    axes={}
    for j in pins:
        node=r.find(".//JOINT[@ID='Right"+j+"Joint']")
        a=np.array(node.get('HingeAxis').split()[1:],float)
        axes[j]=(a/np.linalg.norm(a)).tolist()
    mass=[dict(name=m.get('ID'),pca=float(m.get('PCA')),length=float(m.get('FibreLength'))) for m in r.findall('.//MUSCLE')]
    for m in mass:
        m.update(kg=m['length']*m['pca']*1060)
    right=[v for v in mass if v['name'].startswith(('RightShoulder','RightElbow','RightWrist'))]
    assert len(right)==10
    teeth={}
    for name,v in records:
        if name not in ['Upper_teeth','lower_teeth']:continue
        teeth[name]=dict(lo=v.min(0).tolist(),hi=v.max(0).tolist(),median=np.median(v,axis=0).tolist())
    info=dict(credit='Modified from Sellers et al. 2017, doi:10.6084/m9.figshare.4700275.v1. CC BY 4.0.',
              axes=axes,pins=pins,claw=claw,teeth=teeth,thorax=ht,thorax_girdle=hg,all_actuators_kg_if1060=sum(q['kg'] for q in mass),
              arm_actuators_kg_if1060=sum(q['kg'] for q in right),arm_actuators=right,arm_segments_kg=sum(BASE[12:15]))
    put(output,info)
    print({k:info[k] for k in ['claw','teeth','arm_actuators_kg_if1060','arm_segments_kg']})
    print([(q['vertices'],q['hull'],q['volume']) for q in (ht,hg)])
if __name__=='__main__':extract(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]))