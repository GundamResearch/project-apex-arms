"""CO5 positive witness. Light and bridge may still keep their larger squeeze."""
from choose_axis import *
if __name__=='__main__':
    wh.ctx.prec=192;verify_geometry()
    verify('relax',(6.625,334,'65','80'),Axial(),env.compact(arm.source_default()),spacing=10000000,reserve='1.001')
