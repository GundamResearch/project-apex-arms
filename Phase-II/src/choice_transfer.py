"""Post hoc generalisation checks of CP2k using only existing Boolean opportunities."""
from equal_codes import *
BASE=OUT/'release/choice'
def spread(g,k):
    """A single fixed split learnt on the development condition, action list re-trained."""
    S=g.sum((1,2)).max(-1).sum(-1)
    L=g.sum(2).max(-1).sum((1,2))
    A=sum(g[:,:,v].sum((1,2)).max(-1).sum(-1) for v in (k<=0,k>0))
    return S,L,A
def check():
    b,d,j=panel();Z0=get(BASE/'experiment.json')
    r=[]
    for u,a,c,t in [('original',None,None,None)]+[('growth',i,k,None) for i in range(2) for k in range(2)]+[
                     ('command',None,None,o) for o in range(4)]:
        g=b[:,slice(None) if a is None else slice(a,None,2),slice(None) if c is None else slice(c,None,2),:,
            slice(None) if t is None else slice(t,None,4)]
        levels=np.array(Z0['delta']);k=levels if c is None else levels[c::2]
        s,l,y=spread(g,k)
        name=u if u=='original' else u+str(a)+str(c) if t is None else u+str(t)
        for i in range(len(d)):
            r.append(dict(grid=name,condition=i,n=np.prod(g.shape[1:-1]),actions=g.shape[-1],mass=s[i],length=l[i],split=y[i],
                  difference=y[i]-l[i],rom=d.rom.iloc[i]))
        print(name,s[j],l[j],y[j],(y>l).sum(),(y==l).sum(),(y<l).sum(),flush=True)
    pd.DataFrame(r).to_csv(BASE/'grids.csv',index=False,lineterminator='\n')
if __name__=='__main__':check()
