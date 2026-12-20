"""CO5. Retain 10 mm, but permit all squeeze ratios ≥1.001 times minimum."""
from cue_relief import survey
from axis_confusion import show
if __name__=='__main__':
    survey('r65',65,80,1.001)
    for k,m,M in [('forceA',30,76),('forceB',64,80),('forceC',30,75.75),('forceD',63.75,80),('forceE',30,80)]:
        out=show(k,m,M,112,ratio='1.001',verbose=0)
        if not out['unresolved']:show(k,m,M,192,ratio='1.001',verbose=0)
