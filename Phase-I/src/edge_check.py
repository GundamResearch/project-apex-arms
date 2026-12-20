"""Post-hoc stress test of the P20 case. No new candidate selection."""
import refine_pass as rf
def setup(condition):
    assert condition in ['spring','fixed']
    rf.phase='edge_'+condition
    rf.policy='P20边界.md'
    rf.equivalent=(condition=='spring')
    rf.step_panel=[50,25,12.5] if rf.equivalent else [12.5,6.25]
    rf.R=rf.RES/rf.phase
    rf.kk.OUT=rf.R
    rf.CASES=['P20']
if __name__=='__main__':
    a=rf.argparse.ArgumentParser()
    a.add_argument('condition',choices=['fixed','spring'])
    a.add_argument('--threads',type=int,default=12)
    opt=a.parse_args();setup(opt.condition)
    rf.run(opt.threads)
