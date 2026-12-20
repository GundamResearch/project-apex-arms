"""Read the short initial range of four CC-BY FOAM classic netCDF files.

No evaporation or runoff fields are required. The received bytes up to and
including topsoil temperature are kept unchanged, with no synthetic observations.
"""
from io_apex import *
from traits_io import T
import numpy as np
import io
from scipy.io import netcdf_file
NC_SIZE=8261200
NC_STOP=3542608
AGES=(0,20,40,60)
def address(age):return 'https://zenodo.org/api/records/6620748/files/%dMa_Pohletal2022_DIB_PhaneroContinentalClimate.nc/content'%age
def basename(age):return 'Pohl_%02dMa.prefix'%age
def fetch(age,folder=T):
    import requests
    p=folder/basename(age)
    if p.is_file():return p
    with requests.get(address(age),headers={'Range':'bytes=0-%d'%(NC_STOP-1),'Accept-Encoding':'identity'},stream=True,timeout=(10,60)) as r:
        assert r.status_code==206,(r.status_code,age)
        assert r.headers['Content-Range']=='bytes 0-%d/%d'%(NC_STOP-1,NC_SIZE),r.headers['Content-Range']
        b=r.content
        assert len(b)==NC_STOP and b[:4]==b'CDF\x01'
    p.write_bytes(b)
    return p
def read(age,folder=T):
    # Construct views only of complete variables within the prefix.
    # EOF bounds are checked against the headers for all requested variables.
    b=(folder/basename(age)).read_bytes()
    assert len(b)==NC_STOP
    class Header(netcdf_file):
        def _read_var(self):
            a=super()._read_var()
            start,end=a[-2],sum(a[-2:])
            if end<=NC_STOP:full[a[0]]=(start,end)
            return a
    full={}
    with Header(io.BytesIO(b+b'\0'*(NC_SIZE-NC_STOP))) as f:
        assert set(full)==set('lon lat time topo koppen area precip tssub1'.split())
        assert full['tssub1'][1]==NC_STOP
        out={k:f.variables[k].data.astype(float) for k in full}
        assert f.variables['precip'].dimensions==('lon','lat','time')
    return out
if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else T
    for age in AGES:
        p=fetch(age,folder);u=read(age,folder)
        print(age,p.stat().st_size,[(k,int(np.isfinite(u[k]).sum()),np.nanmin(u[k]),np.nanmax(u[k])) for k in ('precip','tssub1','topo','koppen')],flush=True)