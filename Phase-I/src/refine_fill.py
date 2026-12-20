"""Post hoc completion of all paired P/S4 perturbations. Retain initial selection separately."""
import refine_pass as rf
def setup():
    assert rf.phase=='refine'
    rf.phase='fill_p'
    rf.policy='P区补齐.md'
    rf.positive=False
    rf.R=rf.RES/rf.phase
    rf.kk.OUT=rf.R
    rf.CASES=[f'P{i:02}' for i in range(1,33) if f'P{i:02}'not in rf.CASES]
    assert len(rf.CASES)==23
if __name__=='__main__':
    a=rf.argparse.ArgumentParser()
    a.add_argument('--threads',type=int,default=26)
    a.add_argument('--plan',action='store_true')
    opt=a.parse_args()
    setup()
    if opt.plan:print(len(rf.plan()['jobs']))
    else:rf.run(opt.threads)
