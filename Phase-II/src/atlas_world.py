"""Extract three previously evaluated settings. Only replay the displayed histories."""
from io_apex import *
import kit_earth as ke
import zlib
A=OUT/'release/directions'
folder=A/'world'
if __name__=='__main__':
    seq={int(x['cell']):int(x['rep']) for x in readcsv(A/'candidates.csv') if int(x['selected'])}
    assert sorted(seq)==[332,672,1012]
    seq.update({k+1:v for k,v in seq.items()})
    ke.PICK=list(seq)
    ke.FOLDER=folder
    ke.extract()
    f=folder/'expected.json.z'
    records=[x for x in json.loads(zlib.decompress(f.read_bytes())) if x['rep']==seq[x['cell']]]
    assert len(records)==6
    f.write_bytes(zlib.compress(json.dumps(records,separators=(',',':')).encode('utf8'),6))