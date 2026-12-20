"""Apply unchanged FE and bandwidth protocols to the last holdout."""
import make29 as m, time29 as t
from freeze31 import fixed31,map31,NAMES31
import sys,time
def construct31(tag):
    m.fixed27=fixed31;m.map27=map31
    out=[];start=time.perf_counter()
    with m.Meter('31_fe_'+tag,.8)as meter:
        for b in NAMES31:
            for j in (5,3):
                meter.stage=b+'_'+m.REGIONS[j]
                out+=m.build(b,j,tag,(-1,0,1,2)if tag in ('b','c')else(0,))
                m.csvout('31_build_'+tag+'.csv',out)
    print('new FE',tag,len(out),'max force',max(x['balance']for x in out),time.perf_counter()-start)
def bands31(opt):
    import bands28
    import read31
    bands28.NewSix=read31.NewSix
    bands28.fixed27=fixed31
    if opt=='summary':bands28.summarize28(31)
    else:bands28.collect28(31,opt)
if __name__=='__main__':
    key=sys.argv[1]
    if key=='build':construct31(sys.argv[2])
    elif key=='bands':bands31(sys.argv[2])
    elif key=='score':t.analyze(31,sys.argv[2],sys.argv[3]if len(sys.argv)>3 else 'main')
    else:raise ValueError(key)
