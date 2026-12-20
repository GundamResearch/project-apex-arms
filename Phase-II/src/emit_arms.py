"""Freeze contact and moment coefficients for the six-load appearance table only."""
from io_apex import *
import gzip,numpy as np
H=OUT/'object/allocation/axis_choice/experience/dense/contacts'; R=OUT/'release/choice'
def pack():
    fields='index axis ratio kg stop pitch_margin tilt length axial_gap own3'.split()
    fields+=[k+str(i) for k in ['roof','inward','up','gravity','Fy','Fz','G'] for i in range(3)]
    chunks=[];source=[]
    for i in range(609):
        a=H/f'r{i:04d}.npz';b=H/f'p{i:04d}.npz'
        with np.load(a) as z:
            assert str(z['sha'])==sha(b)
            u=z['values'];col=z['columns'].tolist();f=lambda s:u[:,col.index(s)]
            take=(f('az')==320)&(f('kg')>=40)&(f('kg')<=90)
            assert np.all(f('index')==i) and np.all(f('pose_index')==1)
            q=u[take,:][:,[col.index(s) for s in fields]]
            source.append(dict(index=i,source=a.name,sha256=sha(a),parent=sha(b),rows=len(q)))
            chunks.append(q)
    table=np.concatenate(chunks).astype('<f8')
    assert np.isfinite(table).all()
    raw=table.tobytes()
    put(R/'moments.json',dict(magic='binary64 little endian',fields=fields,rows=len(table),sha=hashlib.sha256(raw).hexdigest(),
        units='m, kg, s, degree. Axial and spatial moment responses per N or kg. Pitch_margin is screened by positive sign.'))
    (R/'moments.bin.gz').write_bytes(gzip.compress(raw,compresslevel=2,mtime=0))
    dump(R/'moments_parents.csv',source)
    print('contact table',table.shape,(R/'moments.bin.gz').stat().st_size)
if __name__=='__main__':pack()
