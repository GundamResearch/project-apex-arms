"""Data graphics for the tooth-pressure manuscript."""
from press import *
import numpy as np,pandas as pd
ROOT_C=OUT/'cranial'
B=ROOT_C/'book'
ART3=Path(os.environ.get('APEX_LIB',ROOT/'library'))/'Plates'
K=[1,7,13,19,25,31,37]
LOC='results/cranial/book/'
def book(name):return pd.read_csv(B/(name+'.csv'))
def pick(name,mode='published',**kw):
    z=book(name)
    if mode is not None:z=z[z['mode']==mode]
    for k,v in kw.items():z=z[z[k].eq(v)]
    return z
def fig_cover():
    c=Chart(326,'One bilateral moment at the right fourth and fifth maxillary positions, BHI 3033')
    c.rect(0,5,268,318,'#f1f3f1')
    c.image(ART3/'32 Shared.png',10,4,246,292)
    c.text(64,300,'F   ·   R4',13,TEAL,700,'middle')
    c.text(202,300,'G   ·   R5',13,RUST,700,'middle')
    c.text(292,24,'BHI 3033     /     25 mm',13,MUTE,700)
    c.text(292,55,'Separate pressure limits',19,NAV,700)
    lookup=pick('limits',mm=25,specimen='BHI 3033').set_index('key')
    for key,y,fill,s in [('F',89,TEAL,'R4'),('G',128,RUST,'R5')]:
        p=lookup.loc[key].limit_MPa
        c.text(292,y,s,14,fill,700)
        c.rect(329,y-12,p*2.49,14,fill)
        c.text(662,y,f'{p:.1f} MPa',15,NAV,700,'end')
    c.line(329+65*2.49,68,329+65*2.49,143,NAV,1.5,'3 3')
    c.label(329+65*2.49,159,'65 MPa',12,a='middle')
    c.line(292,174,665,174)
    c.text(292,200,'Moment needed at 65 MPa each',17,NAV,700)
    q=[65/lookup.loc[k].limit_MPa for k in ['F','G']]
    dx=206
    for k in range(2):
        x=292+dx*sum(q[:k]);c.rect(x,216,dx*q[k],29,[TEAL,RUST][k])
        c.text(x+dx*q[k]/2,236,['R4    ','R5    '][k]+f'{q[k]:.1%}',14,'white',700,'middle')
    x=292+dx
    c.line(x,208,x,258,NAV,2);c.label(x,270,'100% available',12.5,a='middle')
    c.text(292,309,f'Best common pressure     {lookup.loc["F+G"].limit_MPa:.1f} MPa',18,TEAL,700)
    return c
def singlemap():
    c=Chart(622,'Single-position means for the 29 published profiles at all seven depths')
    u=pd.read_csv(ROOT_C/'profiles.csv')
    x=book('pressures')
    assert len(x)==203
    c.text(2,15,'Specimen',13,NAV,700)
    c.text(153,15,'Col.',13,NAV,700)
    c.text(211,15,'Site',13,NAV,700)
    xx=lambda j:284+58*j
    for j,k in enumerate(K):
        c.text(xx(j),15,str(k)+' mm',12.5,TEAL if k==25 else MUTE,700,'middle')
    last=''
    for i,v in enumerate(u.itertuples()):
        y=24+19*i
        if v.specimen!=last:
            c.line(0,y-1,666,y-1,'#c1d1d5',.9)
            c.text(2,y+13.5,v.specimen,13,NAV,700)
            last=v.specimen
        c.text(164,y+13.5,v.code,13,MUTE,400,'middle')
        c.text(222,y+13.5,v.tooth[0].upper()+v.tooth[-1]+('' if v.free_tip else '*'),13,NAV,400,'middle')
        a=x[(x.specimen==v.specimen)&(x.tooth==v.tooth)].sort_values('depth_mm')
        assert a.depth_mm.tolist()==K
        for j,r in enumerate(a.stored_MPa):
            bg,fg=('#d4ece7',NAV) if r>71 else (('#f6dda9',BROWN) if r>65 else ('#f3e6df',RUST))
            c.rect(xx(j)-28,y,56,18,bg)
            c.text(xx(j),y+13.5,format(r,'.1f' if r<1000 else '.0f'),12.5,fg,700 if j==4 else 400,'middle')
    c.rect(xx(4)-28,23,57,552,'none',NAV,1.5)
    for x1,bg,s in [(2,'#d4ece7','> 71 MPa'),(142,'#f6dda9','> 65 to 71'),(269,'#f3e6df','≤ 65')]:
        c.rect(x1,594,15,15,bg)
        c.label(x1+21,607,s,13)
    c.label(662,607,'*  Excluded at the apex in [1]',13,a='end')
    return c
def simplex():
    c=Chart(334,'Feasible pressure pairs and optimal allocation for two sites at 25 mm')
    for j,(k,title) in enumerate([('F+G','BHI 3033   /   R4 and R5'),('W+Y','MOR 980   /   R3 and R5')]):
        z=pick('limits',mm=25).set_index('key')
        a,b=k.split('+')
        m,n,o=[z.loc[t,'limit_MPa'] for t in [a,b,k]]
        dx=j*337
        c.title1(dx+5,19,'AB'[j],title,14.5)
        scale=2.25 if not j else 1.68
        X=lambda x:dx+56+scale*x
        Y=lambda y:263-scale*y
        for t in ([0,20,40,60,80,100] if not j else [0,25,50,75,100,125]):
            c.line(X(t),Y(0),X(t),Y(219/scale),'#dfe7e8',.8)
            c.line(X(0),Y(t),X(219/scale),Y(t),'#dfe7e8',.8)
            c.label(X(t),279,t,12,a='middle')
            c.label(X(0)-7,Y(t)+4,t,12,a='end')
        c.points([(X(0),Y(0)),(X(0),Y(n)),(X(m),Y(0))],TEAL,.6,'#cbe5e2',close=True)
        c.line(X(m),Y(0),X(0),Y(n),TEAL,2.4)
        c.line(X(0),Y(0),X(218/scale),Y(218/scale),GRAY,1.3,'3 4')
        c.line(X(0),Y(0),X(226/scale),Y(0),MUTE,1.1)
        c.line(X(0),Y(0),X(0),Y(226/scale),MUTE,1.1)
        c.dot(X(65),Y(65),5.5,RUST)
        c.text(X(65)+9,Y(65)-6,'65, 65',13,RUST,700)
        c.dot(X(o),Y(o),5.3,NAV,'white',1.5)
        c.text(X(o)+24,Y(o)+10,f'{o:.2f}',14,NAV,700)
        c.label(X(101/scale),304,a+'   ·   pressure (MPa)',13,a='middle')
        c.label(dx+15,Y(107/scale),b+'   ·   pressure (MPa)',13,a='middle',rot=-90)
        c.text(dx+58,326,'Optimum    '+format(float(z.loc[k,'optimal_shares'].split(' ')[0]),'.1%')+' of the moment to '+a,12.5,TEAL,700)
    return c
def blend(x,lo,hi):
    a,b=[np.array([int(s[i:i+2],16) for i in (1,3,5)]) for s in (lo,hi)]
    return '#%02x%02x%02x'%tuple(np.rint(a+(b-a)*x).astype(int))
def depth():
    c=Chart(332,'Pair counts at equal depths and for both assignments of unequal depths')
    c.title1(3,17,'A','Both sites at the same depth',14)
    c.title1(307,17,'B','Different depths at two sites',14)
    c.label(3,42,'Admissible pairs out of 56',13)
    d=pick('limits',size=2)
    for j,k in enumerate(K):
        y=61+34*j
        c.label(4,y+12,str(k)+' mm',13)
        n=int(d.loc[d.mm==k,'at65'].sum())
        c.rect(60,y,192,15,LPALE)
        c.rect(60,y,192*n/56,15,TEAL)
        c.text(280,y+13,str(n),13,NAV,700,'end')
    c.line(297,36,297,310)
    a=pick('unequal').groupby(['mm_first','mm_second']).at65.sum().unstack().to_numpy()
    z=a+a.T
    c.label(651,41,'Depth at the second site (mm)',13,a='end')
    for i,k in enumerate(K):
        x=356+i*44;y=70+i*32
        c.label(x+21,60,k,13,a='middle')
        c.label(346,y+20,k,13,a='end')
        for j,h in enumerate(K):
            r=z[i,j]
            fill=blend(r/112,'#f0f4f4','#006a63')
            c.rect(356+j*44,y,43,31,fill)
            c.text(377+j*44,y+20,r,13,'white' if r>=66 else NAV,700 if i==4 or j==4 else 400,'middle')
    c.rect(355,69+32*4,308,33,'none',RUST,1.6)
    c.label(311,183,'First (mm)',12.5,rot=-90,a='middle')
    c.text(4,317,'P ≥ 65 MPa at each site',13,TEAL,700)
    c.label(658,317,'Admissible orders out of 112',13,a='end')
    return c


def missing():
    z=pick('missing',mode='label',threshold=65,missing=2)
    z2=pick('missing',mode='scaled_label',threshold=65,missing=2)
    c=Chart(302,'Missing left M4 and M5 at LACM 23844 constrain how broadly the bound can be applied')
    c.title1(3,18,'A','The 42 potential positions',14.5)
    c.title1(331,18,'B','LACM 23844   /   L4 and L5',14.5)
    s=pick('slots',mode='label')
    order=['l m3','l m4','l m5','r m3','r m4','r m5']
    for j,k in enumerate(order):c.label(131+j*31+13,48,k[0].upper()+k[-1],12.5,a='middle')
    for j,(key,q) in enumerate(s.groupby('specimen',sort=False)):
        y=58+29*j
        c.text(3,y+16,key,12.5,NAV,700)
        for i,k in enumerate(order):
            value=q[q.label==k].iloc[0];x=131+i*31
            keep=pd.notna(value.profile)
            c.rect(x,y,27,23,TEAL if keep else '#f9ebe1')
            c.text(x+13.5,y+16,value.profile if keep else '?',12,'white' if keep else RUST,700,'middle')
            if key=='LACM 23844' and k in ('l m4','l m5'):c.rect(x,y,27,23,'none',RUST,1.4)
    c.label(3,281,'Letters mark S2E columns',12.5)
    c.label(307,281,'?   no series',12.5,RUST,a='end')
    c.line(325,35,325,293)
    X=lambda x:400+2.02*(x-110)
    Y=lambda y:250-1.86*(y-110)
    for i in [110,140,170,200,230]:
        c.line(X(i),Y(110),X(i),Y(225))
        c.line(X(110),Y(i),X(230),Y(i))
        c.label(X(i),267,i,12,a='middle')
        c.label(392,Y(i)+4,i,12,a='end')
    r=z[z.specimen=='LACM 23844'].sort_values('critical_area_mm2').iloc[-1]
    assert r.pair=='l m4 + l m5'
    a,b=s[(s.specimen==r.specimen)&(s.label=='l m4')].iloc[0],s[(s.specimen==r.specimen)&(s.label=='l m5')].iloc[0]
    y=lambda x:(a.M/65.-a.arm*x)/b.arm
    x2=(a.M/65.-b.arm*110)/a.arm
    v=110
    x1=max(v,(a.M/65.-b.arm*230)/a.arm)
    c.points([(X(110),Y(110)),(X(110),Y(min(230,y(110)))),(X(x1),Y(y(x1))),(X(x2),Y(110))],TEAL,.4,'#d4ebe7',close=True)
    c.line(X(x1),Y(y(x1)),X(x2),Y(110),TEAL,2)
    g=r.min_observed
    c.rect(X(g),Y(230),X(230)-X(g),Y(g)-Y(230),'#e9cac0',opacity=.65)
    c.line(X(g),Y(g),X(g),Y(230),RUST,1.2,'3 3')
    c.line(X(g),Y(g),X(230),Y(g),RUST,1.2,'3 3')
    c.line(X(110),Y(110),X(230),Y(230),GRAY,1,'2 3')
    c.dot(X(g),Y(g),4,RUST)
    c.text(411,218,'Feasible',13,TEAL,700)
    c.text(633,57,'Both at or',12.5,BROWN,700,'end')
    c.text(633,74,'above the',12.5,BROWN,700,'end')
    c.text(633,91,'observed min.',12.5,BROWN,700,'end')
    c.label(525,291,'Area at L4 (mm²)',13,a='middle')
    c.label(354,147,'Area at L5 (mm²)',13,a='middle',rot=-90)
    return c
def calibrate():
    c=Chart(283,'How alternative posterior-force mappings change the count for BHI 3033')
    d=pick('limits',specimen='BHI 3033',size=2,mm=25)
    M=pick('moments',mode=None,specimen='BHI 3033').iloc[0].stored_Ncm
    xs=sorted(d.required65*M/67000.)
    vx=lambda x:46+17.75*(x-21)
    y=lambda v:222-10.5*v
    for v in [0,5,10,15]:
        c.line(vx(21),y(v),vx(55.4),y(v))
        c.label(36,y(v)+4,v,12.5,a='end')
    for t in [22,26,30,34,38,42,46,50,54]:
        c.line(vx(t),222,vx(t),227,MUTE)
        c.label(vx(t),244,t,12.5,a='middle')
    a=[(vx(21),y(0))]
    for j,w in enumerate(xs):
        a.extend([(vx(w),y(j)),(vx(w),y(j+1))])
    a.append((vx(55.4),y(len(xs))))
    c.points(a,TEAL,2.5)
    c.label(15,y(7.5),'Pairs admitted',13,a='middle',rot=-90)
    options=[('Reference',M/67000.,NAV)]
    for t in pick('projected',mode=None,pressure=65,lever_cm=67,group='all').itertuples():
        options.append((t.model.title(),t.force_N/1000,RUST))
    for t,x,tone in options:
        n=sum(b<=x for b in xs)
        c.line(vx(x),47,vx(x),y(n),tone,1.2,'3 4')
        c.text(vx(x),16,t,13,tone,700,'middle')
        c.text(vx(x),35,f'{x:.2f} kN',12,tone,400,'middle')
        c.dot(vx(x),y(n),4.6,tone,'white',1)
        if n>0:c.text(vx(x)-7,y(n)-12,str(n),14,tone,700,'end')
    c.label(vx(39),272,'Force mapped at a 67 cm posterior lever (kN)',13,a='middle')
    c.text(vx(39.4),200,f'{xs[0]:.2f} kN',13,TEAL,700,'end')
    return c
def bench():
    c=Chart(296,'A regression sensitivity and the unknown alignment of two indentation peaks')
    c.title1(3,18,'A','Slow tests at 1 mm/s',14.2)
    c.title1(354,18,'B','Paired peak demands',14.2)
    t=pd.read_csv(ROOT_C/'indent/trials.csv')
    a=t[t.speed==1.]
    raw=get(ROOT_C/'indent/checks.json')
    h=raw['regressions']
    X=lambda u:50+16.6*u
    Y=lambda v:229-v*16.1
    for k in (0,2,4,6,8,10):
        c.line(50,Y(k),325,Y(k),LIGHT if k!=10 else RUST,1,'3 3' if k==10 else None)
        c.label(43,Y(k)+4,k,12,a='end')
    for i in range(0,16,3):
        c.line(X(i),Y(0),X(i),Y(0)+5,MUTE)
        c.label(X(i),247,i,12,a='middle')
    for q,f,d in [(h[0],TEAL,None),(h[1],NAV,'4 3')]:
        c.points([(X(k),Y((q['slope']*k+q['intercept'])/1000.)) for k in (q['min_mm'],q['max_mm'])],f,2.2,stroke_dasharray=d)
    for row in a.itertuples():
        c.dot(X(row.thickness),Y(row.peak/1000.),4.5,NAV if row.peak<10000 else RUST,'white',.95)
    c.label(185,273,'Cortical thickness (mm)',13,a='middle')
    c.label(15,135,'Peak force (kN)',13,a='middle',rot=-90)
    c.label(316,58,'Nominal range',12,RUST,a='end')
    c.line(343,33,343,273)
    for j,q in enumerate(raw['levers']):
        y=47+j*120
        end=298*q['always']/q['n']
        c.text(360,y,['All 17 trials','15 below 10 kN'][j],13.5,NAV,700)
        c.rect(360,y+14,298,24,RUST)
        c.rect(360,y+14,end,24,TEAL)
        c.text(367,y+31,f"{q['always']:,} of {q['n']:,}",13,'white',700)
        c.text(360,y+60,'Fit even with peaks aligned',13,TEAL,400)
        c.text(360,y+81,f"{q['timing']:,} depend on timing",13,RUST if j==0 else MUTE,700)
    return c
