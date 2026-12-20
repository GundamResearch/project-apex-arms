"""Pilot elastic hip joints in the exact free-trunk model before tuning."""
from frontal import *
def demo(n):
    values=[(400.,30.,75.),(900.,50.,100.),(1700.,70.,110.),(3500.,100.,120.),(6500.,145.,160.),(20000.,240.,220.),(4000.,85.,60.)]
    allcases=[]
    for j,c in enumerate(values,1):
        for h in [0,1,2,3]:
            v=parent(626).copy()if h in (1,2)else parent(1210).copy()if h==3 else parent(0).copy()
            if h==1:v[3:]=0
            for l in ('box','disk'):
                allcases.append(item('elastic',j*10+h,params(*c),H=v,law=l,target=4.,record=True))
    out=run(allcases,n,'elastic',False)
    for v in out[::2]:
        p=[z for z in out if z['number']==v['number']]
        print(v['number'],*[round(r['posture'],3)for r in p],*[round(u,4)for u in [v['angle_max'],v['max_rad'],v['clip'],v['net_J'],v['speed']]])
    print('max passive net',max(u['net_J']for u in out))
if __name__=='__main__':demo(int(sys.argv[1]))
