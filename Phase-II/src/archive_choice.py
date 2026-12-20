"""Create the discrete, mechanically derived opportunity input and article tables for 04."""
from equal_codes import *
import gzip
from hashlib import sha256
from pathlib import Path
DATA=OUT/'release/choice'
J=Z/'joint'
H=J/'wrist'
def write(k,a):
    a.to_csv(DATA/(k+'.csv'),index=False,lineterminator='\n')
def extract():
    DATA.mkdir(exist_ok=True,parents=True)
    x,d,j=panel()
    assert x.shape==(450,21,29,6,41) and j==202
    t=get(D/'metrics.json');assert list(t['tilts'])==list(range(-20,21))
    masks=np.packbits(x.transpose(0,3,4,1,2).reshape(450,6,41,-1),axis=3,bitorder='little')
    assert masks.shape==(450,6,41,77) and masks.max()==255
    (DATA/'flags.bin.gz').write_bytes(gzip.compress(masks.tobytes(),mtime=0))
    free=pd.read_csv(Z/'free/solutions.csv',dtype={'code':str})
    write('mask',free[['condition','axis','n','score','cuts','contiguous','independent','ties','mask','choices','trials']])
    joint=get(J/'all.json')
    put(DATA/'response.json',[{k:r[k] for k in ('condition','choices','value','ties','independent')} for r in joint])
    geometry={}
    for label,h,a,c in [('pilot',16,50,954),('transfer',19,49,941)]:
        z=H/label
        g=get(z/'metrology.json')
        geometry[label]={k:v for k,v in g.items() if k!='reference'}|dict(tilt=h,rotation=a,cut=c)
        for k in ('readings','transfer','error'):(DATA/(label+'_'+k+'.csv')).write_bytes((z/(k+'.csv')).read_bytes())
    put(DATA/'mount.json',geometry)
    r=d.copy();r.insert(0,'condition',range(len(r)))
    for name in ('length','allocation'):
        q=free[free.axis==name].set_index('condition').sort_index()
        assert np.array_equal(q.index,r.index)
        for k in ('score','cuts','ties','contiguous','independent'):
            r[name+'_'+k]=q[k].values
    for k in ('value','independent','better','ties'):
        r['joint_'+k]=[int(v[k]) for v in joint]
    r['binary_delta']=r.allocation_score-r.length_score
    r['complete_delta']=r.allocation_score-r.known_length
    w=pd.read_csv(DATA/'transfer_transfer.csv')
    assert np.array_equal(w.mass,r.only_mass) and np.array_equal(w['all'],r.available)
    for key in ('accessible','frozen','decoder','retrained'):r[key]=w[key]
    z=pd.read_csv(Z/'all_sets.csv')
    for key in ('wins','loss','minimum','maximum'):r['sets_'+key]=z[key]
    write('counts',r)
    assert (r.joint_better==r.joint_value-r[['allocation_score','length_score']].max(axis=1)).all()
    allsets=get(Z/'all_sets.json')
    meta={k:t[k] for k in ('sha','az','percent','delta','tilts','minimum','schedules')}
    meta.update(mass=[40,50,60,70,80,90],example=202,objective='sum over 609 builds and 6 tasks',
       columns='little-endian bit i*29+j of flags[condition,mass,tilt,77]',mask_total=int(free.trials.sum()),
       flagsha=sha256(masks.tobytes()).hexdigest(),sets=allsets['sets'],source_hashes={
       f.relative_to(ROOT).as_posix():sha(f) for f in [D/'panel.npz',D/'dimensions.csv',J/'all.json',Z/'free/solutions.csv',Z/'all_sets.csv',
       H/'pilot/metrology.json',H/'transfer/metrology.json',H/'transfer/transfer.csv']})
    put(DATA/'experiment.json',meta)
    print('Input',x.size,'entries. Illustration',j,'with',x[j].sum(),'passes. Witness',joint[j]['value'])
if __name__=='__main__':extract()
