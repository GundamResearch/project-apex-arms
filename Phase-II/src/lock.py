"""Write-once local method record for development/holdout transparency."""
from io_apex import *
import zipfile,sys
def freeze(name,files):
    folder=ROOT/'protocol'
    archive=folder/(name+'.zip')
    spec=folder/(name+'.json')
    if spec.exists() or archive.exists():raise FileExistsError(name)
    rec=dict(locked=utc(),name=name,source='Local file hashes only. No public registration or independent timestamp.',files={})
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in files:
            path=ROOT/n
            rec['files'][n]=sha(path)
            z.write(path,n)
    rec['zip_sha256']=sha(archive)
    put(spec,rec)
    print(rec['locked'],rec['zip_sha256'])
if __name__=='__main__':freeze(sys.argv[1],sys.argv[2:])
