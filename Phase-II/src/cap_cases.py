"""CO7b. Keep one common assumption set for both uncertainty axes."""
from cap_positive import *
MORE=dict(
  tip=('19.96','308.5','.02',30,74,10),
  l1=('7.30','328.5','.02',62,79,10),
  l2=('6.22','334.5','.02',67,'79.8',10),
  end=('5.99','335.7','.02','67.8',80,10),
  nine=('7.59','301.5','.02',62,80,9),
  spare=('6','330','.02',67,80,9.5))
PLAN={'control_'+k:v for k,v in CONTROL.items()}
PLAN.update({'hold_'+k:v for k,v in MORE.items()})
def make(bits=192,names=None):
    clear(bits)
    for key in (names or PLAN):
        report=check(key,*PLAN[key],bits=bits)
        if not report.get('complete'):put(BASE/f'{key}_{bits}_pending.json',report)
if __name__=='__main__':make(*([int(sys.argv[1]),sys.argv[2:]] if len(sys.argv)>1 else []))
