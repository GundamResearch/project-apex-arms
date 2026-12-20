"""Deliver all raw unfiltered thigh forces and all tensor columns for series 33 S15 case P01.
Gzip CSVs have round-tripping decimal values. No opaque binaries needed in the public exhibit.
"""
from time29 import *
import gzip
def zip43(name,arr,header):
    dest=OUT/('43_'+name+'.csv.gz')
    with gzip.GzipFile(filename=str(dest),mode='wb',compresslevel=5,mtime=0)as f:
        np.savetxt(f,arr,fmt='%.17g',header=header,comments='',delimiter=',')
    assert np.array_equal(arr,np.loadtxt(dest,delimiter=',',skiprows=1))
    print(name,len(arr),dest.stat().st_size,sha(dest),flush=True)
def main():
    labels=['F','Mx','My','T','Vx','Vy']
    for law in ('box','disk'):
        d=OUT/'live33'/'runs'/('K_P01_S15_'+law)
        assert sha(d/'loads.npz')==jread(d/'meta.json')['load_sha']
        v=np.load(d/'loads.npz')['wrench'][:,[1,3]].reshape(40000,-1)
        zip43(law,v,','.join([s+'_'+l for s in ('L','R')for l in labels]))
    for b in ('F27','X31'):
        z,F=fmt29(b,5,'d')
        zip43(b,np.column_stack([z.real,z.imag,F.reshape(-1,36)]),','.join(['x','y']+[s+'_'+l for s in ['xx','yy','zz','xy','yz','xz']for l in labels]))
if __name__=='__main__':main()
