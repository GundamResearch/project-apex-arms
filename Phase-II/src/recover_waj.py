"""Repeat both restored drivers independently without touching production evidence."""
from io_apex import *
import sys
import numpy as np
import price_w as w
import precision_aj as aj
ALT=Path(os.environ.get('APEX_WORK',OUT/'build'))/'recheck_WAJ'
w.DEST=ALT/'transmission'
aj.DEST=ALT/'precision'
def compare():
    result={}
    for label,dest in [('AJ',aj.DEST),('W',w.DEST)]:
        dirs=OUT/dest.name
        before={i.name for i in dirs.iterdir() if i.suffix in ['.gz','.csv','.npz']}
        now={i.name for i in dest.iterdir() if i.suffix in ['.gz','.csv','.npz']}
        assert before==now and len(now)>0
        arrays=matches=0
        for f in sorted(now):
            if f.endswith('.npz'):
                with np.load(dirs/f) as x,np.load(dest/f) as y:
                    assert x.files==y.files
                    for k in x.files:
                        np.testing.assert_array_equal(x[k],y[k]);arrays+=1
            else:assert sha(dest/f)==sha(dirs/f),f
            matches+=int(sha(dest/f)==sha(dirs/f))
        result[label]=dict(files=len(before),arrays_identical=arrays,byte_identical=matches)
        print(label,result[label],flush=True)
    put(OUT/'audit/driver_replay.json',dict(results=result,date=utc(),w_time=get(w.DEST/'time.json'),w_checks=get(w.DEST/'checks.json')))
if __name__=='__main__':
    if 'check' not in sys.argv:
        ALT.mkdir(parents=True,exist_ok=True)
        w.launch()
        aj.run()
    compare()
