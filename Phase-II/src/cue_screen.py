"""CO3b. Explore overlap and a larger repertoire."""
from turn_escape import *
def grid(lo,hi):
    a=directions(lo,hi)
    i,g=screen(a,M0,[.5,.7,.8,.9,.95,1.],cap=.012)
    a.loc[i,'sample_mm']=g.min(1)
    a.loc[i,'end_mm']=g[:,-1]
    print('weights',lo,hi,flush=True)
    print(a.nlargest(3,'sample_mm')[['d','az','deg','peak','sample_mm']].round(5).to_string(index=False),flush=True)
    a.to_csv(JG/('Q'+str(lo)+'_'+str(hi)+'.csv'),index=False)
    return a
if __name__=='__main__':
    for r in [(69.75,80),(72.9,80),(71,80),(73.5,80),(30,74),(30,75),(60,75)]:
        grid(*r)
