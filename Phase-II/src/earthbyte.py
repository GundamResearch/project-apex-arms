"""Recover chosen public PaleoDEM and PALEOMAP entries with HTTP Range.

Methods respect the directory and ZIP CRC. The complete 67 MB of ZIP files
never has to be downloaded. No executable is extracted or invoked.
"""
from pathlib import Path
import struct,io,zipfile,zlib,requests,json
MAP='https://www.earthbyte.org/webdav/ftp/Data_Collections/Scotese_Wright_2018_PaleoDEM/Scotese_Wright_2018_Maps_1-88_1degX1deg_PaleoDEMS_nc.zip'
ROT='https://www.earthbyte.org/webdav/ftp/earthbyte/Scotese_PaleoAtlas_v3.zip'
class PublicZip:
    def __init__(self,url,cache):
        self.url=url
        self.temp=Path(cache)
        self.key=Path(url).name
        self.s=requests.Session()
        self.s.headers['Accept-Encoding']='identity'
        self.size=0
        self.xfer=0
        trailer=self.span(-65536,-1)
        n=trailer.rfind(b'PK\x05\x06')
        assert n>0
        sig,d1,d2,n1,n2,length,start,comment=struct.unpack_from('<4s4H2IH',trailer,n)
        assert d1==d2==0 and n1==n2 and length<=n
        self.size=start+length+22+comment
        self.z=zipfile.ZipFile(io.BytesIO(trailer))
        self.fix=self.size-len(trailer)
    def span(self,start,end):
        f=self.temp/(self.key+'_'+str(start)+'_'+str(end)+'.slice')
        if f.is_file():return f.read_bytes()
        span=str(start) if start<0 else str(start)+'-'+str(end)
        if start>=0 and (end-start>6e6 or end<start):raise ValueError((start,end))
        with self.s.get(self.url,headers={'Range':'bytes='+span},stream=True,timeout=(15,55)) as r:
            if r.status_code!=206:raise ValueError((self.key,r.status_code))
            s,_,a=r.headers['Content-Range'].partition('/')
            n=int(a)
            lo=n+start if start<0 else start
            hi=n-1 if end<0 else end
            if s!=f'bytes {lo}-{hi}':raise ValueError(s)
            v=r.content
            assert len(v)==hi-lo+1
            f.write_bytes(v);self.xfer+=len(v)
            return v
    def files(self):
        return [a for a in self.z.infolist() if a.file_size>0 and not a.filename.startswith('__MACOSX')]
    def read(self,pattern):
        candidates=[q for q in self.files() if pattern==q.filename or pattern==Path(q.filename).name]
        assert len(candidates)==1,pattern
        return self.group(candidates)[candidates[0].filename]
    def group(self,entries):
        i=min(q.header_offset for q in entries)+self.fix
        j=min(self.size-1,self.fix+max(q.header_offset+q.compress_size for q in entries)+850)
        raw=self.span(i,j)
        out={}
        for q in entries:
            k=q.header_offset+self.fix-i
            assert raw[k:k+4]==b'PK\x03\x04'
            nl,el=struct.unpack_from('<HH',raw,k+26)
            h=k+30+nl+el
            data=raw[h:h+q.compress_size]
            if q.compress_type==8:data=zlib.decompress(data,-15)
            else:assert q.compress_type==0
            assert len(data)==q.file_size and zlib.crc32(data)==q.CRC
            out[q.filename]=data
        return out