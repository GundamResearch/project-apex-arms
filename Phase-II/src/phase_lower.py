"""CO6. Distinct sufficient requirements for a menu, lower side."""
from axis_confusion import *
BANDS=[('wall',68,80,'10.15'),('wall1',68,80,'10.1'),('wall2',68,80,'10.08'),
       ('threeA',30,75.5,'9.5'),('threeB',63.5,80,'9.5'),
       ('threeC',30,75.25,'9.5'),('threeD',63.25,80,'9.5'),
       ('threeE',30,75.25,'9.45'),('threeF',63.25,80,'9.45'),
       ('fourA',30,74.5,'9.975'),('fourB',62.5,79.25,'9.975'),('fourC',67.25,80,'9.975'),
       ('fourD',30,74.5,'9.95'),('fourE',62.5,79.125,'9.95'),('fourF',67.125,80,'9.95')]
def bulk(jobs):
    for k,m,M,g in jobs:
        for z in [112,192]:
            f=SAVE/(k+'_'+str(z)+'.json')
            if f.exists():
                a=get(f)
                assert not a['unresolved'] and not a['pending'] and a['controls']['clearance']==g
                continue
            a=show(k,m,M,z,verbose=0,spacing=g)
            if a['unresolved']:break
if __name__=='__main__':bulk(BANDS)
