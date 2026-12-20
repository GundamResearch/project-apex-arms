"""CO5. Keep a 9 mm separation requirement, and use the original squeeze."""
from choose_axis import *
if __name__=='__main__':
    wh.ctx.prec=192;verify_geometry()
    verify('nine',(7.5,302,'62','80'),Axial(),env.compact(arm.source_default()),spacing=9000000)
