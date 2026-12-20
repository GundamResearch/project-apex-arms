"""Visualize a solved section. Analytic normal stress and Saint-Venant Q4 torsion at Gauss points."""
from common import *
from functools import lru_cache
import struct,zlib,base64
M=RES/'margin'
@lru_cache(None)
def index():return readj(M/'fields.json')
stops=np.array([[0,24,55,85],[25,39,107,143],[50,44,165,166],[75,156,218,173],[90,242,224,153],
 [100,249,172,80],[110,225,84,49],[130,124,31,63]])
def colors(x):
    return np.stack([np.interp(x,stops[:,0],stops[:,i]) for i in range(1,4)],-1).round().astype('u1')
def points(k,slot=2001):
    id=index()['records'][k];pre=id['grid']
    rec=index()['grids'][pre]
    with np.load(M/'fields.npz') as z:
        T=z[id['id']][slot]
        p=z[pre+'_ij'].astype('i4')
        tau=z[pre+'_tau'].astype('f8')*T[3]
    q=np.array([[0,0],[0,1],[1,0],[1,1]])
    coords=((p-rec['c'])[:,None,:]+(q*2.-1.)/np.sqrt(12.)).reshape(-1,2)*rec['step']
    normal=np.c_[np.ones(len(coords)),coords[:,1],-coords[:,0]]@np.array(rec['B'])@T[:3]
    vm=np.hypot(normal,np.sqrt(3.)*tau)
    if slot==2001:assert abs(np.percentile(vm,95)-id['p95'])<1.e-4
    pixel=(p[:,None,:]*2+q).reshape(-1,2)
    return dict(pixel=pixel-pixel.min(0),d=np.array(rec['step'])/2,center=(np.array(rec['c'])-p.min(0)+.5)*2,
          xy=coords,sigma=normal,tau=np.abs(tau),vm=vm,T=T,t_sec=(id['peak']+1 if slot==2001 else 50*slot+1)*1.e-4)
def rgba_uri(c):
    h,w,_=c.shape
    def ch(t,s):
        raw=t+s
        return struct.pack('>I',len(s))+raw+struct.pack('>I',zlib.crc32(raw))
    data=b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',w,h,8,6,0,0,0))
    raw=np.zeros((h,w*4+1),'u1')
    raw[:,1:]=c.reshape(h,-1)
    data+=ch(b'IDAT',zlib.compress(raw.tobytes(),8))+ch(b'IEND',b'')
    return 'data:image/png;base64,'+base64.b64encode(data).decode()
def plate(k,slot=2001):
    s=points(k,slot)
    x,y=s['pixel'].T;wh=s['pixel'].max(0)+1
    col=np.zeros((*wh[::-1],4),dtype='u1')
    col[-y-1,x,:3]=colors(s['vm']);col[-y-1,x,3]=255
    return rgba_uri(col),wh*s['d'],s['t_sec'],np.percentile(s['vm'],95)
if __name__=='__main__':
    for k in index()['records']:print(k,*plate(k)[1:])
