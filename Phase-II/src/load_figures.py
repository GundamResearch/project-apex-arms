"""Figures for the mechanics manuscript. Each plotted number comes from the archived cases."""
from press import *
from fractions import Fraction as Q
import numpy as np
from functools import lru_cache
import json,gzip
from math import sin,cos,pi,tan,radians
from scipy.spatial.transform import Rotation
from itertools import product
LIB=Path(os.environ['APEX_LIB'])
BASE=OUT/'object/allocation/axis_choice'
CO=BASE/'apposition'
DEC=CO/'spacing/decision'
REF=BASE/'referee'
CR=CO/'size';REV=CR/'replay'
PFX='results/object/allocation/axis_choice/'
SPEC=get(LIB/'Source/Review/declared.json')
PLACES=get(LIB/'Source/reading.json')['cases']
ACTIONS=get(REF/'positive_144.json')['actions']
MENU={i['label']:i for i in get(REF/'menu.json')}
CRDATA=get(REV/'limits_224.json')['claims']
NAMES='light bridge connector heavy'.split()
def plate(i):return next((LIB/'Plates').glob(f'{i:02} *.png'))
def st(x):return str(int(x)) if float(x)==int(x) else f'{float(x):g}'
def kg(x):return st(float(Q(x)))
def axis(c,x0,x1,y,lim,ticks,unit,fy=19,h=0):
    def xx(m):return x0+(x1-x0)*(m-lim[0])/(lim[1]-lim[0])
    for t in ticks:
        z=xx(t);c.line(z,y-h,z,y+5,LIGHT,1)
        c.label(z,y+fy,st(t),12.6,a='middle')
    c.line(x0,y,x1,y,MUTE,1)
    if unit:c.label((x0+x1)/2,y+fy+20,unit,13,a='middle')
    return xx
def dotbar(c,u,v,y,color=TEAL,r=4,w=3):
    c.line(u,y,v,y,color,w);c.dot(u,y,r,color);c.dot(v,y,r,color)
def key(c,x,y,k,txt,col=TEAL):
    c.rect(x,y-11,k,11,col)
    c.text(x+k+6,y,txt,13.2,BLACK)
def arrow(c,x,y,u,v,col=NAV,t=2):
    L=math.hypot(u-x,v-y);a=(u-x)/L;b=(v-y)/L
    c.line(x,y,u-5*a,v-5*b,col,t)
    c.points([(u,v),(u-10*a+4*b,v-10*b-4*a),(u-10*a-4*b,v-10*b+4*a)],col,0,col,True)
def first():
    c=Chart(307,'One ambiguous cue and two mechanically distinct holds')
    for i,(r,f) in enumerate(zip(PLACES[-2:],(23,24))):
        m=r['kg'];x=i*342;u=x+163
        assert m in (68,80) and r['cue']==74 and r['tilt']==6
        c.title1(x+3,17,'AB'[i],f'Actual mass {m} kg')
        c.image(plate(f),x+10,28,306,198)
        c.line(x,232,x+326,232)
        c.text(x+6,255,'Stop angle',13.5,MUTE)
        c.text(x+6,286,f'{r["stop"]:.2f}°',25,NAV,700)
        c.text(x+146,255,'Required elbow moment',13.5,MUTE)
        c.text(x+146,286,f'{abs(r["torque"][1]):.2f} N m',24,TEAL if i==0 else RUST,700)
    return c
def motion():
    c=Chart(266,'Posture of a reflected pair and the contact plane in frontal section')
    c.title1(1,18,'A','One approaching arm')
    c.image(plate(22),0,34,326,226)
    c.title1(350,18,'B','Forces on the object')
    X,Y=506,147;rx,ry=100,70
    c.line(X,40,X,240,MUTE,1,'3 4')
    c.add('<ellipse '+attr(cx=X,cy=Y,rx=rx,ry=ry,fill=WARM,stroke=BROWN,stroke_width=1.4) + '/>')
    c.text(X+10,65,'Midline',12.8,MUTE)
    c.text(X-6,136,'m',16,BROWN,700,'middle')
    arrow(c,X,Y,X,Y+84,BROWN,2.7)
    c.text(X+9,231,'mg',15,BROWN,700)
    a=radians(2)
    for i in [-1,1]:
        x=X+i*rx/math.hypot(1,.7*tan(a));y=Y-.49*abs(x-X)*tan(a)
        c.line(x-48*i*sin(a),y-48*cos(a),x+48*i*sin(a),y+48*cos(a),MUTE,1.2,'3 3')
        arrow(c,x,y,x-i*56,y,TEAL,2.5)
        arrow(c,x,y,x,y-51,BLUE,2.5)
        c.dot(x,y,3.6,NAV)
        c.text(x-i*30,y+19,'S',14.5,TEAL,700,'middle')
        c.text(x-i*4,y-65,'mg / 2',13,BLUE,700,'middle')
    c.text(X,260,'Arrows give force components.',12.7,MUTE,400,'middle')
    return c
def one_set():
    c=Chart(278,'True mass coverage and certified cue intervals for the four-command construction')
    primary=MENU['four-primary'];assert primary['error_kg']==['6','6']
    c.title1(2,18,'A','Covered masses')
    c.title1(344,18,'B','Safe readings at ±6 kg')
    f=axis(c,52,311,226,(30,80),[30,40,50,60,70,80],'Actual mass (kg)',h=192)
    g=axis(c,359,642,226,(24,86),[24,40,55,68,86],'Indicated mass (kg)',h=192)
    for i,(a,k) in enumerate(zip(primary['actions'],NAMES)):
        assert k==a['name']
        y=60+i*46;col=(TEAL,BLUE,AMBER,RUST)[i]
        low,high=map(float,a['mass']);u,v=[float(Q(t)) for t in a['safe_cue']]
        c.text(14,y+5,'ABCD'[i],15,col,700)
        dotbar(c,f(low),f(high),y,col,4,4)
        c.text((f(low)+f(high))/2,y-11,f'{st(low)}–{st(high)}',13,NAV,400,'middle')
        dotbar(c,g(u),g(v),y,col,3.2,4)
        c.text(min(612,max(391,(g(u)+g(v))/2)),y-11,f'{st(u)}–{st(v)}',13,NAV,400,'middle')
    return c
def ambiguity():
    c=Chart(306,'Four incompatible observations and three decisive exclusion pairs')
    c.title1(1,19,'A','What each cue can mean')
    c.title1(395,19,'B','Commands must differ')
    obs=[30,68.375,73.25,80]
    x=axis(c,96,351,253,(30,80),[30,40,50,60,70,80],'True mass (kg)',h=210)
    for j,m0 in enumerate(obs):
        y=72+51*j;low=max(30,m0-6);high=min(80,m0+6)
        c.text(3,y+5,str(j+1),15,TEAL,700)
        c.text(75,y+5,st(m0),14,NAV,700,'end')
        dotbar(c,x(low),x(high),y,BLUE)
        c.text(min(318,max(118,(x(low)+x(high))/2)),y-12,f'{st(low)}–{st(high)}',12.3,MUTE,400,'middle')
    c.text(76,40,'Cue (kg)',12.2,MUTE,400,'end')
    pos=[(448,74),(612,74),(612,222),(448,222)]
    for i,j in [(0,1),(1,2),(2,3),(3,0),(1,3),(0,2)]:
        u,v=pos[i];w,z=pos[j]
        c.line(u,v,w,z,TEAL if {i,j}=={1,2} else '#819da3',3 if {i,j}=={1,2} else 2)
    for i,(u,v) in enumerate(pos):
        c.dot(u,v,17,NAV);c.text(u,v+5,str(i+1),15,'white',700,'middle')
    c.text(530,267,'All six pairs conflict.',13.8,NAV,700,'middle')
    c.label(530,290,'One vertex per observed value',12.7,a='middle')
    return c
def intervals():
    c=Chart(292,'Known density. Exact repertoire bounds versus prescribed shoulder clearance')
    x=axis(c,122,620,242,(8.87,10.25),[9,9.2,9.4,9.6,9.8,10,10.2],'Minimum separation of shoulder meshes (mm)',h=205)
    c.text(2,18,'Commands',14,NAV,700)
    c.text(650,18,'Error bound ±6 kg   ·   Squeeze multiplier ≥1.025',13,MUTE,400,'end')
    for i,(k,col) in enumerate(zip(['less-room','between','four','over'],[TEAL,BLUE,AMBER,RUST])):
        z=MENU[k];count=z['exact_count']
        a,b=z['space_mm'];p=x(max(8.87,float(a)));q=x(min(10.25,float(b or 10.25)))
        y=60+i*48
        c.text(5,y+5,str(count or 'Impossible'),15,col,700)
        c.line(119,y,624,y,LIGHT,1)
        c.line(p,y,q,y,col,6)
        if count!=2:c.dot(p,y,4.5,col)
        else:arrow(c,p+12,y,p-7,y,col,4)
        if count:c.dot(q,y,4.5,col)
        else:arrow(c,q-14,y,q+6,y,col,4)
        value='0–9' if count==2 else (f'{a}–{b}' if b else '≥10.1')
        if count in [2,3]:c.text(q+11,y+5,value,13.7,NAV,700)
        else:c.text(p-12,y+5,value,13.7,NAV,700,'end')
    return c
def pose_inputs():
    with np.load(LIB/'Source/Review/rig.npz') as a:
        x=a['hand'][13278].astype('d')*1.e-6
    o=np.array(SPEC['pins']['Shoulder'])
    def unit(x):return np.array(x)/np.linalg.norm(x)
    w=unit(SPEC['spacer'])*SPEC['length_mm']*.001
    v=x-o-np.array(SPEC['hip_origin'])+w
    u=-unit(SPEC['axes']['Shoulder'])
    b=unit([0,0,1]-u[2]*u);c=np.cross(u,b)
    return o,v,u,b,c
def stops(masses,d,q):
    o,v,u,b,c=pose_inputs()
    axis=cos(radians(d))*u+sin(radians(d))*(cos(radians(q))*b+sin(radians(q))*c)
    radius=(3*np.asarray(masses)/(4*pi*950*.49))**(1./3.)
    gap=-radius/np.hypot(1,.7*tan(radians(2)))-o[1]-v[1]
    B=v[1]-np.dot(v,axis)*axis[1];C=np.cross(axis,v)[1]
    angle=np.rad2deg(2*np.arctan(gap/(C+np.sqrt(C*C-(2*B+gap)*gap))))
    return angle
def feel():
    c=Chart(323,'A contact angle separates two otherwise overlapping mass ranges')
    sense=get(CO/'precision/touch_192.json')
    c.title1(1,18,'A','First contact on a supported probe')
    c.title1(390,18,'B','After ±0.2° readout error')
    y=lambda s:252-12.8*(s-43)
    x=axis(c,52,342,252,(30,80),[30,40,50,60,70,80],'Mass at fixed density (kg)',h=0)
    for a in [44,48,52,56,60]:
        c.label(43,y(a)+4,st(a)+'°',12.7,a='end');c.line(52,y(a),342,y(a))
    ss=np.linspace(30,80,201)
    angles=stops(ss,19.9,314)
    c.line(x(70),y(46.45),x(73),y(46.45),AMBER,6)
    c.points([(x(k),y(w)) for k,w in zip(ss,angles)],TEAL,2.7)
    for k in [70,73]:c.dot(x(k),y(stops(k,19.9,314)),3.1,RUST)
    c.label(69,202,'Larger bodies stop',13.4)
    c.label(69,220,'the motion earlier.',13.4)
    g=lambda a:393+(a-45.75)*200
    for j,z in enumerate(sense['probed']):
        l=z['ndeg_min']*1.e-9;u=z['ndeg_max']*1.e-9
        yy=90+j*120;col=(TEAL,BLUE)[j]
        c.text(393,yy-26,str(z['kg'])+' kg',14,col,700)
        c.line(g(l-.2),yy,g(u+.2),yy,col,21,opacity='.22')
        dotbar(c,g(l),g(u),yy,col,3,4)
        c.label(393,yy+33,'Raw stop',12.3)
        c.text(651,yy+33,f'{math.floor(l*1000)/1000:.3f}°–{math.ceil(u*1000)/1000:.3f}°',12.5,col,700,'end')
    c.line(g(46.45),69,g(46.45),223,RUST,1.4,'3 3')
    c.rect(461,137,147,24,'white')
    c.text(g(46.45),154,'Switch at 46.45°',13.6,RUST,700,'middle')
    axis(c,396,652,263,(45.765,47.045),[45.8,46.2,46.6,47],'Observed shoulder angle (°)')
    return c


def diskmap():
    c=Chart(425,'Adaptive exclusion of every direction in a twenty-degree spherical cap')
    coarse='#cce0e7';dam='#c6533a';stop='#143f54'
    key(c,52,417,15,'No contact in time',coarse)
    key(c,263,417,15,'Elbow limit',dam)
    key(c,429,417,15,'Shoulder separation',stop)
    for j,name in enumerate(['unspaced','wall1']):
        data=json.load(gzip.open(REF/(name+'.json.gz')))
        a=data['test'];l,h,mm,r=a['inputs']
        c.title1(11+j*339,20,'AB'[j],f'{l} and {h} kg    /    {mm} mm')
        d=277;R=d/.7*sin(radians(20));X=178+333*j;Y=191
        c.add(f'<clipPath id="only{j}"><circle cx="{X}" cy="{Y}" r="{num(R)}"/></clipPath>')
        c.add(f'<g clip-path="url(#only{j})">')
        c.dot(X,Y,R,coarse)
        paths={dam:[],stop:[]};squares=[]
        for k,i,n,why in data['leaves']:
            if why==6:continue
            w=d/2**k;p=X-d/2+i*w;q=Y+d/2-(n+1)*w
            s=f'M{num(p)} {num(q)}h{num(w)}v{num(w)}h-{num(w)}z'
            if why in [2,4,5]:paths[dam if why==2 else stop].append(s)
            if k<=6:squares.append(s)
        for col,v in paths.items():
            if v:c.path(''.join(v),col,.12,col)
        c.path(''.join(squares),'white',.7,opacity=.76)
        c.add('</g>')
        c.dot(X,Y,R,'none',NAV,1)
        for t in [-.3,0,.3]:
            z=X+t*d/.7;yy=Y-t*d/.7
            c.line(z,Y+d/2,z,Y+d/2+4,MUTE);c.line(X-d/2-4,yy,X-d/2,yy,MUTE)
            c.label(z,Y+d/2+20,st(t),12.6,a='middle')
            c.label(X-d/2-7,yy+4,st(t),12.6,a='end')
        c.line(X-4,Y,X+4,Y,NAV,1.2);c.line(X,Y-4,X,Y+4,NAV,1.2)
        c.text(X,381,f'{a["leaves"]:,} terminal cells  ·  depth {a["depth"]}',14,NAV,700,'middle')
    return c
def cell(x):return float(re.search(r'\[(-?\d+\.?\d*)',x).group(1))
def forces():
    c=Chart(298,'Feasible force paths and a counterexample to premature squeezing')
    c.title1(1,18,'A','Paths in contact force space')
    c.title1(350,18,'B','Wrist moment at full squeeze')
    x=lambda s:58+s*.532
    y=lambda v:240-v*.463
    S=1.025*.5*80*9.80665*tan(radians(47))
    p,q=30*9.80665/2,80*9.80665/2
    for v in range(0,401,100):
        c.label(46,y(v)+4,st(v),12.7,a='end')
        c.line(58,y(v),x(S+25),y(v))
    c.label(13,145,'Vertical force (N)',13,a='middle',rot=-90)
    axis(c,58,x(460),240,(0,460),[0,100,200,300,400],'Inward force (N)')
    c.points([(x(0),y(0)),(x(S),y(p)),(x(S),y(q))],TEAL,1.6,'#d4ede6',True)
    for xx,yy in [(0,0),(S,p),(S,q)]:c.dot(x(xx),y(yy),4.3,TEAL)
    c.line(x(0)+6,y(0)-1,x(S),y(0)-1,RUST,2.4,'4 3')
    c.dot(x(S),y(0),4.6,RUST)
    c.text(x(S)-3,y(q)-11,'80 kg',13,TEAL,700,'end')
    c.text(x(S)+1,y(p)+31,'30 kg',13,TEAL,700,'end')
    c.text(281,226,'Preload',13,RUST,700,'end')
    z=axis(c,402,645,240,(0,70),[0,15,30,45,60],'Wrist moment (N m)',h=178)
    c.line(z(54),62,z(54),240,NAV,1.4,'4 3')
    c.text(z(54),52,'Limit 54',13,NAV,700,'middle')
    for i,b in enumerate(get(REV/'preload_224.json')):
        v=80+i*46
        c.text(366,v+5,'ℓmno'[i],15,NAV,700)
        u0,u1,u2=[cell(b[k]) for k in ['wrist_0','wrist_30','wrist_80']]
        assert u0>54>u1>u2
        dotbar(c,z(u2),z(u1),v,TEAL,4,3);c.dot(z(u0),v,4.5,RUST)
    return c
def layouts():
    c=Chart(342,'Changing one input by 0.17 percent changes the minimum set of commands')
    for i,(title,chain,col,data) in enumerate([('189 N m    /    four commands','lmno',TEAL,'weights'),('188.674 N m    /    five commands','ABCDE',RUST,'decimal_forces')]):
        x=49+340*i;w=262
        c.title1(i*340+2,20,'AB'[i],title)
        F=axis(c,x,x+w,289,(30,80),[30,40,50,60,70,80],'Size index k',h=254)
        tab={w['test']:w['inputs'] for w in get(REV/(data+'_224.json'))}
        old=None
        for j,id in enumerate(chain):
            l,h=map(float,tab[id][2:4]);y=69+48*j
            if old is not None:
                assert l<=old-1.9999999
                c.rect(F(l),y-47,F(old)-F(l),46,col,opacity=.18)
            dotbar(c,F(l),F(h),y,col,4,3.7)
            c.text((F(l)+F(h))/2,y-11,st(l)+'–'+st(h),12.8,NAV,400,'middle')
            c.text(x-32,y+5,'ℓ' if id=='l' else id,14,col,700)
            old=h
        if i==0:
            c.label(49,266,'Shared band at each join = 2 units',13)
    return c
def surface():
    import pandas as pd
    c=Chart(302,'A shoulder gap can coexist with decreasing alignment of putative facing surfaces')
    for i,(emitter,side,title) in enumerate([('girdle','toward','Facing subset of girdle'),('upper','all','All nearby humeral faces')]):
        x0=43+i*337;w=266
        x=axis(c,x0,x0+w,232,(0,100),[0,25,50,75,100],'Progress to first contact (%)')
        y=lambda a:232-a*5.6
        for t in (0,10,20,30):
            c.label(x0-10,y(t)+4,st(t),12.7,a='end')
            c.line(x0,y(t),x0+w,y(t))
        c.title1(i*337+1,19,'AB'[i],title)
        c.label(x0,43,'Aligned area (cm²)',13)
        for j,id in enumerate(NAMES):
            data=pd.read_csv(DEC/(id+'_rays.csv.gz'))
            z=data.query('mirror==0 and normal=="smooth" and radius==80 and emit==@emitter and face==@side')
            assert len(z)==121 and np.all(np.diff(z.fraction)>0)
            col=(TEAL,BLUE,AMBER,RUST)[j]
            c.points([(x(k*100),y(v)) for k,v in zip(z.fraction,z.A40)],col,2.1,stroke_dasharray=(None,'5 1','6 2','2 2')[j])
            c.dot(x(100),y(z.A40.iloc[-1]),2.9,col)
            if i==0:key(c,130+j*112,299,20,'ABCD'[j],col)
    return c


def massroom():
    a=get(REV/'mass_224.json')
    extra=100*cell(a['illustration_80']['relative_extra'])
    four,five=[100*float(x['allowed_extra']) for x in a['support']]
    conflict=100*float(a['extra_limit'])
    c=Chart(236,'A single hold can fail before a repertoire must change')
    c.title1(1,19,'A','Maximum extra moving mass on each side')
    X=axis(c,192,633,181,(0,7),[0,1,2,3,4,5,6,7],'Proportional increase in segment masses (%)',h=137)
    for i,(lab,l,u,col,tag) in enumerate([('Original D at 80 kg',0,extra,BLUE,'elbow limit at ≈1.52%'),('Four commands',0,four,TEAL,'guaranteed through 3.4%'),('Five commands',conflict,five,RUST,'required for 5–6.8%')]):
        y=66+i*45
        c.text(2,y+5,lab,14,NAV,700)
        dotbar(c,X(l),X(u),y,col,4.2,5)
        if i<2:c.text(X(u)+12,y+5,tag,13.4,col,700)
        else:c.text(X(l)-11,y+5,tag,13.4,col,700,'end')
    return c
