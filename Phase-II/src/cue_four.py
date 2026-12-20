"""CO5. Four-way choice test and two constraints individually removed."""
from axis_confusion import *
masses=[('pivot1',62.375,79.25),('pivot2',62.25,79.375),('pivot3',62.125,79.50),
        ('pivot4',62.375,79.375),('pivot5',62.5,79.25)]
if __name__=='__main__':
    for k,lo,hi in masses:
        r=show(k,lo,hi,verbose=0)
        if not r['unresolved']:show(k,lo,hi,192,verbose=0)
