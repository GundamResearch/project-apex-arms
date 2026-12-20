"""Repeat CO4 decisions with full precision change. Optional tighter bounds stay exploratory."""
from axis_confusion import *
TRIPLES=[('extreme',30,80),('cross1',30,75),('cross2',67,80)]
ZOOM=[('out2',30,74.5),('in2',67.25,80),('out3',30,74.375),('in3',67.375,80),('out4',30,74.3125),('in4',67.5,80)]
def run(stage):
    for prec in (112,192):
        for k,m,M in stage:
            p=SAVE/(k+'_'+str(prec)+'.json')
            result=show(k,m,M,prec,verbose=0,mode='review' if p.is_file() else 'save')
            if stage is TRIPLES:
                assert not result['unresolved'] and result['pending']==0
            if prec==192 and not result['unresolved']:
                old=get(SAVE/(k+'_112.json'))
                assert old['leaves']==result['leaves'] and old['nodes']==result['nodes']
if __name__=='__main__':
    run(TRIPLES)
    run(ZOOM)
