"""Small, bilateral, matched perturbations of public stacked activation pulses.
All numbers are dimensionless. A delay of 0.001 is a thousandth of one cycle.
"""
from common import nvec
import numpy as np
GROUPS=(('CFL','CFB','FTE','FTI1','FTI3','ISTR','ILFB'),
        ('ADD1','ADD2','PIFI1','PIFI2','PIFE1','PIFE2','PIFE3','ITC','IFE'),
        ('AMB','FMTE','FMTI','IT1','IT2','IT3'),
        ('FB','FL','GL','GM','FDL'),('EDL','TA'))
INDEX={k:i for i,lst in enumerate(GROUPS) for k in lst}
DIM=11
LIM=np.r_[np.repeat(.014,5),np.repeat(.0016,5),.0028]
def apply(x,drive):
    assert drive.shape==(DIM,) and (abs(drive)<=LIM+1e-15).all()
    def encode(a):return ' '.join('%.17g'%v for v in a)
    for tag in x.findall('DRIVER'):
        name=tag.get('TargetID').replace('Left','').replace('Right','')
        if name in INDEX:
            i=INDEX[name]
            if drive[i]!=0.:tag.set('Heights',encode(np.clip(nvec(tag.get('Heights'))*(1+drive[i]),0.,1.)))
            if drive[i+5]!=0.:tag.set('Delays',encode(np.mod(nvec(tag.get('Delays'))+drive[i+5],1.)))
        if drive[10]!=0.:tag.set('CycleTimes',encode(nvec(tag.get('CycleTimes'))*(1+drive[10])))
