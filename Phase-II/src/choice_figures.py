"""Graphics for the discrete decision experiment, sourced from the released tables."""
from press import *
from functools import lru_cache
import gzip,numpy as np,pandas as pd
from pathlib import Path
DATA=OUT/'release/choice'
SOURCE='results/release/choice/'
FLAGS=SOURCE+'flags.bin.gz'
META=SOURCE+'counts.csv'
mm='Consolas, monospace'
@lru_cache(None)
def r(key):return pd.read_csv(DATA/(key+'.csv'))
def data():return r('counts')
@lru_cache(None)
def cube(i=202):
    b=gzip.decompress((DATA/'flags.bin.gz').read_bytes())
    a=np.frombuffer(b,np.uint8).reshape(450,6,41,77)[i]
    return np.unpackbits(a,axis=-1,bitorder='little')[:,:,:609].transpose(2,0,1).reshape(21,29,6,41).astype(bool)
def spacer(a,b,x,y):return lambda v:x+(v-a)/(b-a)*(y-x)
def vtxt(v):return ('−' if v<0 else '+' if v>0 else '')+str(abs(int(v)))
def digits(c,x,y,n,z=BLACK,size=14,weight=500):
    c.text(x,y,n,size,z,weight,'end')
def split():
    c=Chart(262,'Two arms of equal length accept disjoint commands at 70 kg')
    cap=data().iloc[202];assert cap.available==2256
    c.title1(2,18,'A','Same combined length')
    c.title1(342,18,'B','Different usable tilts')
    c.line(316,4,316,238,LIGHT)
    x=spacer(-4,21,367,647);w=240/569.57085345
    for t in range(0,21,5):
        c.line(x(t),50,x(t),203,LIGHT)
        c.text(x(t),225,str(t)+'°',13,MUTE,500,'middle')
    for i,(delta,k,col) in enumerate([(-30,19,NAV),(30,7,TEAL)]):
        y=79+i*97
        p=377.0568920322-delta;q=192.5139614184+delta
        c.text(15,y-23,'d = '+vtxt(delta)+' mm',14,col,700)
        c.line(17,y,257,y,LPALE,15)
        mid=17+p*w
        c.line(17,y,mid,y,col,12);c.line(mid,y,257,y,AMBER,12)
        for pt in (17,mid,257):c.dot(pt,y,6.3,'white',col,2.4)
        c.text((17+mid)/2,y+28,f'{p:.1f}',13,NAV,600,'middle')
        c.text((257+mid)/2,y+28,f'{q:.1f}',13,BROWN,600,'middle')
        hits=np.flatnonzero(cube()[4,(delta+70)//5,3])-20
        assert k in hits and np.all(np.diff(hits)==1)
        c.line(x(hits[0]),y,x(hits[-1]),y,col,2)
        for j in hits:c.dot(x(j),y,4.2,col)
        c.dot(x(k),y,8,'white',col,2.7)
        c.dot(x(k),y,3,col)
        c.text(np.mean([x(hits[0]),x(hits[-1])]),y-24,str(hits[0])+'° to '+str(hits[-1])+'°',14,col,700,'middle')
    c.text(16,251,'Upper arm',13,NAV,600);c.text(173,251,'Forearm (mm)',13,BROWN,600)
    c.text(499,251,'Shoulder tilt at a 70 kg load',13,MUTE,600,'middle')
    return c
def example():
    a=data().iloc[202]
    c=Chart(371,'Optimized coverage at known mass with seven levels of anatomical information')
    x=spacer(1800,2300,212,597)
    for t in (1800,1900,2000,2100,2200,2300):
        c.line(x(t),35,x(t),326,LIGHT)
        c.text(x(t),348,f'{t:,}',13,MUTE,500,'middle')
    c.text(4,18,'Anatomical report',14,NAV,700)
    c.text(222,18,'Build–load pairs covered',14,NAV,700)
    digits(c,666,18,'Count',NAV,14,700)
    options=[('only_mass','None',MUTE),('length_score','Length  ·  one bit',BLUE),('known_length','Length  ·  all levels',BLUE),
      ('allocation_score','Exchange  ·  one bit',TEAL),('joint_value','Both  ·  one bit',RUST),('known_allocation','Exchange  ·  all levels',TEAL),('available','Both  ·  all levels',NAV)]
    for i,(k,n,col) in enumerate(options):
        y=51+43*i
        c.text(4,y+5,n,14.5,col,600)
        if i:c.line(x(a.only_mass),y,x(a[k]),y,col,3.3)
        c.dot(x(a[k]),y,5.2,col)
        digits(c,665,y+5,f'{int(a[k]):,}',col,15,700)
    c.line(x(a.only_mass),35,x(a.only_mass),322,MUTE,1.15,'3 3')
    return c
def tasks():
    c=Chart(325,'Feasible shoulder tilts by exchange at one total length, at 60 and 80 kg')
    u=cube()[4]
    for i,t in enumerate((2,4)):
        x0=54+328*i
        c.title1(x0,16,'AB'[i],f'{40+t*10} kg')
        xx=lambda k:x0+(k+20)*6.35
        yy=lambda h:42+(70-h)/5*8.05
        c.rect(x0-3.15,yy(70)-4,260.35,29*8.05,LPALE)
        for k,h in zip(*np.where(u[:,t])):
            c.rect(xx(h-20)-3.14,yy(k*5-70)-3.94,6.26,7.87,TEAL)
        for j in (-70,-35,0,35,70):
            digits(c,x0-9,yy(j)+4,vtxt(j),MUTE,12)
        for k in (-20,-10,0,10,20):
            c.text(xx(k),yy(-70)+23,vtxt(k)+'°',12.5,MUTE,500,'middle')
        c.line(x0-3,yy(0)-4,xx(20)+3,yy(0)-4,RUST,1.6)
        for a,(rest,command) in enumerate(((False,20 if i==0 else 16),(True,9 if i==0 else 2))):
            begin=yy(70)-4 if rest else yy(0)-4
            end=yy(0)-4 if rest else yy(-70)+4
            c.line(xx(command),begin,xx(command),end,'white',3.7)
            c.line(xx(command),begin,xx(command),end,NAV,1.9)
    c.text(335,319,'Tested tilt about the reference axis',14,MUTE,600,'middle')
    return c


def effects():
    c=Chart(362,'Every one of 450 conditions, sorted within excursion, comparing one bit with full length')
    u=data()
    c.text(6,16,'Excursion',13.7,NAV,700)
    c.text(116,16,'Allocation bit minus complete length, in covered pairs',14,NAV,700)
    x=spacer(-10,245,109,605)
    for v in range(0,241,40):
        c.line(x(v),35,x(v),305,LIGHT if v else NAV,1.25 if not v else .8)
        c.text(x(v),327,str(v),13,MUTE,500,'middle')
    for i,(k,z) in enumerate(u.groupby('rom')):
        y=61+53*i
        c.text(8,y+5,str(k)+'°',16,NAV,600)
        v=np.sort(z.complete_delta.to_numpy())
        points=np.unique(v)
        for a in points:
            l=(v==a).sum()
            c.dot(x(a),y,l**.5*1.83,TEAL if a>0 else RUST if a<0 else MUTE,opacity=.78)
        c.line(x(v.min()),y,x(v.max()),y,TEAL,.7)
        mid=float(np.median(v))
        c.line(x(mid),y-10,x(mid),y+10,NAV,2.2)
        digits(c,659,y+5,('+' if mid>0 else '')+f'{mid:g}',NAV,15,700)
    digits(c,661,16,'Median',NAV,13.5,700)
    c.text(353,355,'One mark per distinct difference, area proportional to frequency',13,MUTE,500,'middle')
    return c
def partitions():
    c=Chart(410,'One binary wrist comparator separates the builds that prefer the two programs')
    x=spacer(90,140,155,615);y=spacer(-70,70,343,61)
    v=cube().reshape(609,6,41)
    w=np.array(get(DATA/'response.json')[202]['choices'])
    z0,z1=[v[:,np.arange(6),order].sum(1) for order in w]
    marks=z0-z1
    u=r('transfer_readings')
    g=u.distance.values.reshape(21,29)
    assert ((marks>0)&(u.distance.values>=941)).sum()==0 and ((marks<0)&(u.distance.values<941)).sum()==0
    for i,(q,l,col) in enumerate([(0,'Short reading',TEAL),(1,'Long reading',NAV),(2,'Equal count',LIGHT)]):
        a=[103,293,483][i];c.rect(a,6,14,14,col,r=1);c.text(a+21,18,l,14,NAV,600)
    for i in range(21):
        for k in range(29):
            point=marks[29*i+k]
            col=TEAL if point>0 else NAV if point<0 else LIGHT
            c.rect(x(90+2.5*i)-10.9,y(k*5-70)-4.5,21.8,9,col,r=.7)
    for v0 in (-70,-50,-25,0,25,50,70):digits(c,129,y(v0)+4,vtxt(v0),MUTE,13.5)
    for k in range(90,141,10):c.text(x(k),371,str(k)+'%',13.5,MUTE,500,'middle')
    c.text(386,404,'Combined shaft length relative to reference',14,NAV,600,'middle')
    c.text(51,202,'Exchange towards forearm (mm)',14,NAV,600,'middle',rot=-90)
    cross=lambda l:-70+5*(941-g[l,0])/(g[l,1]-g[l,0])
    for col,sz in [('white',5.6),(AMBER,3)]:c.line(x(90),y(cross(0)),x(140),y(cross(20)),col,sz)
    return c
def uncertainty():
    c=Chart(352,'Readout error applied once to a build or repeatedly at different loads')
    a=r('transfer_error')
    for i,(start,top,mini,maxi,yt,xt) in enumerate([(58,2,2014,2024,[2014,2016,2018,2020,2022,2024],[0,.5,1,1.5,2]),
         (391,60,1720,2040,[1720,1800,1880,1960,2040],[0,10,20,30,40,50,60])]):
        x=spacer(0,top,start,start+252);y=spacer(mini,maxi,258,52)
        c.title1(start,17,'AB'[i],['Fine scale','Broader errors'][i])
        for k in yt:
            c.line(start,y(k),start+252,y(k))
            digits(c,start-8,y(k)+4,f'{k:,}',MUTE,12.3)
        for k in xt:
            c.text(x(k),280,str(k),12.5,MUTE,500,'middle')
        for field,col in [('each',TEAL),('whole_frozen',BLUE),('frozen',RUST)]:
            b=a[a.radius<=top];pts=[(x(k),y(l)) for k,l in zip(b.radius,b[field])]
            c.points(pts,col,1.9)
            for xx,yy in pts:c.dot(xx,yy,2.5,col)
        if i:
            c.line(start,y(1865),start+252,y(1865),NAV,1.25,'4 4')
            c.text(start+9,y(1865)+16,'Mass only',12.5,NAV,600)
    c.text(335,311,'Bounded error in millimetres',14,MUTE,600,'middle')
    for l,n,v in [(4,'Refit, per task',TEAL),(204,'Fixed, read once',BLUE),(437,'Fixed, per task',RUST)]:
        c.line(l,339,l+29,339,v,2.7);c.text(l+37,344,n,14,NAV,600)
    return c
def transfer():
    a=data().query("accessible==1")
    c=Chart(353,'A fixed wrist-span rule can lose to mass only after an environmental shift')
    x=spacer(0,359,65,648)
    ds=a.sort_values(['frozen','condition']).copy()
    for k in ('frozen','decoder','retrained','joint_value'):ds[k]-=ds.only_mass
    ds=ds.sort_values(['frozen','decoder'])
    low=math.floor(min(ds.frozen)/100)*100;hi=math.ceil(max(ds.decoder)/100)*100
    step=200 if hi-low>750 else 100
    y=spacer(low,hi,294,60)
    for k in range(0,hi+1,step):
        c.line(65,y(k),648,y(k),LIGHT if k else NAV,1.15);digits(c,55,y(k)+5,str(k),MUTE,13)
    for k in range(-step,low-1,-step):
        c.line(65,y(k),648,y(k),LIGHT);digits(c,55,y(k)+5,vtxt(k),MUTE,13)
    for idx,(_,v) in enumerate(ds.iterrows()):
        c.line(x(idx),y(v.frozen),x(idx),y(v.decoder),LIGHT,.82)
        c.dot(x(idx),y(v.decoder),2,TEAL,opacity=.85)
        c.dot(x(idx),y(v.frozen),1.7,RUST,opacity=.86)
    c.text(4,18,'Change in pairs covered',14,NAV,700)
    for k,txt,color in [(249,'Frozen actions',RUST),(444,'Retuned actions',TEAL)]:
        c.dot(k,13,4.5,color)
        c.text(k+12,18,txt,13.7,NAV,600)
    for j0 in [0,89,179,269,359]:c.text(x(j0),314,str(j0+1),13,MUTE,500,'middle')
    c.text(355,345,'Conditions ordered by change under frozen actions',14,NAV,600,'middle')
    return c
