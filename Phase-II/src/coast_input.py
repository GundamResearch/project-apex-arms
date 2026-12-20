"""Kocsis and Scotese PALEOMAP v7.3. Geometry-only source files, CC BY 4.0."""
from earthbyte import PublicZip
from io_apex import *
import os,time
URL='https://zenodo.org/records/7994000/files/paleocoastlines_v7_shapefiles.zip'
BASE=ROOT/'data'/'coast'
def fetch():
    dest=BASE
    dest.mkdir(parents=True,exist_ok=True)
    z=PublicZip(URL,Path(os.environ['TMP']))
    out=[]
    for age in range(0,71,5):
        name=str(age)+'Ma_CS_v7.shp'
        if age==55:continue   # no 55 Ma coastline product in this archive
        file=dest/name
        if not file.is_file():
            data=z.read('CS/'+name)
            assert len(data)<=2.e7
            file.write_bytes(data)
            time.sleep(.6)
        out.append(dict(file='data/coast/'+name,byte_size=file.stat().st_size,age=age,sha256=sha(file),container=URL,member='CS/'+name,
            origin='Kocsis and Scotese, PaleoMAP PaleoCoastlines 7.3',doi='10.5281/zenodo.7994000',article='10.1016/j.earscirev.2020.103463',
            license='CC BY 4.0',note='Only ESRI shapes, no properties. Decimal degree horizontal coordinates.'))
        print(age,len(out),z.xfer,flush=True)
    dump(BASE/'sources.csv',out)
if __name__=='__main__':fetch()
