"""Byte-limited read-only NetCDF sampling of selected public Zenodo records."""
from pathlib import Path
import io,json,requests,os,importlib
from io_apex import get,put
class Remote(io.RawIOBase):
    def __init__(self,folder,filename,size,url,limit=1<<20,chunk=1<<16):
        self.name=filename;self.folder=folder;self.size=size;self.url=url
        self.chunk=chunk;self.loc=0;self.used=0;self.limit=limit;self.nreq=0
        self.session=requests.Session()
        self.parts={};self.hist=[]
    def seek(self,n,whence=0):
        self.loc=(0,self.loc,self.size)[whence]+n;return self.loc
    def tell(self):return self.loc
    def readable(self):return True
    def seekable(self):return True
    def writable(self):return False
    def fetch(self,start,stop):
        p=self.folder/(self.name+f'_{start}_{stop}.slice')
        if p.exists() and p.stat().st_size==stop-start:return p.read_bytes()
        if self.used+stop-start>self.limit:raise ValueError('request would exceed cap')
        if self.nreq>70:raise ValueError('excessive requests')
        with self.session.get(self.url,headers={'Range':'bytes=%d-%d'%(start,stop-1),'Accept-Encoding':'identity'},stream=True,timeout=(10,36)) as r:
            if r.status_code!=206:raise ValueError(str(r.status_code))
            if r.headers['Content-Range']!=f'bytes {start}-{stop-1}/{self.size}':raise ValueError('size')
            v=r.content
            if len(v)!=stop-start:raise ValueError('length')
            self.used+=len(v);self.nreq+=1
            p.write_bytes(v)
            return v
    def readinto(self,b):
        i=self.loc;j=min(self.size,i+len(b));pos=0
        self.hist.append((i,j))
        while i<j:
            k=i//self.chunk
            a=k*self.chunk;u=min(a+self.chunk,self.size)
            if k not in self.parts:self.parts[k]=self.fetch(a,u)
            m=min(j,u)-i;b[pos:pos+m]=self.parts[k][i-a:i-a+m];i+=m;pos+=m
        self.loc=j;return pos
    @classmethod
    def site(cls,root,i,**kw):
        a=get(root/'biomes.json')
        z=next(v for v in a['files'] if v['key'].startswith('Dataset_S%d_'%i))
        return cls(root,z['key'],z['size'],z['links']['self'],**kw)
if __name__=='__main__':
    import h5py
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    def stat(i):
        D=Path(os.environ['APEX_WORK'])/'refs'
        r=Remote.site(D,i,limit=640000)
        try:
            with h5py.File(r,'r') as f:
                u=f['temperature']
                print(i,u.shape,u.chunks,u.compression,f['time'][:].round(2).tolist(),r.nreq,r.used,flush=True)
        except Exception as e:print(i,type(e).__name__,str(e)[:90],flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(stat,[5,3,6,7,4]))