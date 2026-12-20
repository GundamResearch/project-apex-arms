"""CO5. Fourth action at e=6 kg. First three verified in choose_axis.py."""
from choose_axis import *
ZONES={'connector':(6.25,334.5,'67','79.8'),'terminal':(6,336,'67.625','80')}
if __name__=='__main__':
    verify_geometry();wh.ctx.prec=192;ax=Axial()
    mesh=env.compact(arm.source_default())
    for k,v in ZONES.items():verify(k,v,ax,mesh)
