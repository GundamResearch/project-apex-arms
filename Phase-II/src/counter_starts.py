"""CL5. New independent evaluation of frozen three-, five-, and seven-state policies."""
from counter_training import *
import pursuit_cue as base
def key_eval(r):return 4952023+538*r
def configure():
    base.seed4=key_eval
    base.HOLD=TASK
def read5(k,r):
    configure()
    return base.load_test(k,r)
if __name__=='__main__':
    configure()
    base.main()