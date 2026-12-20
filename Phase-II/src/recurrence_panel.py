"""CM4. Lifelong learning and heritable prey responses under actual trajectory scoring."""
from live_sweep import *
BOTH=['active','paid_B','silent_F']
def plan_repeat(n=2048):
    cells=[]
    for delay,j,p,a in product([.5,.75],range(3),BOTH,LINK):
        h=condition_cm(TACTICS[j],279,library=j,lag=delay)
        cells.append(dict(h=h,policy=p,link=a,condition=len(cells)//6))
    plan=dict(group='recurrence',n=n,width=16,cells=cells,**source_cm())
    plan['source']['recurrence_panel.py']=sha(ROOT/'src/recurrence_panel.py')
    return plan
if __name__=='__main__':
    submit(plan_repeat(),int(os.environ.get('APEX_JOBS','11')),False)