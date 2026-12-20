"""Original vector plots for the independent life-history audit. Underlying CSV paths in captions.csv."""
from press import *
import pandas as pd,numpy as np
from feasibility import schedule,surv
L=OUT/'life'
def read(f):return pd.read_csv(L/(f+'.csv'))
def key(t='controls'):
    return read(t).query('model=="GTR"').set_index('id',drop=False)
def exhibit(zh=False):
    v=key().loc['T3-02']
    assert round(v.recomputed_R,6)==3.140685 and round(v.normalized_age)==21
    c=Chart(228,'一张生命表的两种检验' if zh else 'A minimum output above replacement and a raw moment beyond the lifespan')
    T=lambda en,cn:cn if zh else en
    c.title1(2,16,'A',T('Net reproduction per newborn','每个新生个体的净繁殖量'))
    c.title1(2,134,'B',T('Age at reproduction (years)','生育年龄（岁）'))
    x=lambda u:15+u*611/3.5
    for u in np.arange(0,3.51,.5):
        c.line(x(u),83,x(u),89,MUTE)
        c.label(x(u),105,f'{u:g}',13,a='middle')
    c.line(x(0),83,x(3.5),83,MUTE)
    c.rect(x(0),49,x(1)-x(0),24,TEAL)
    c.rect(x(1),49,x(v.recomputed_R)-x(1),24,RUST)
    c.line(x(1),42,x(1),84,NAV,1.6)
    c.text(x(1),36,T('Replacement','恰好更替'),13,NAV,700,'middle')
    c.text(x(v.recomputed_R),36,T('Minimum 3.141','最低 3.141'),14,RUST,700,'end')
    c.text(x(1)+8,66,T('Excess already fixed by the floor','仅最低生存率带来的超额'),13,'white',700)
    y=lambda u:15+u*611/70
    c.line(y(0),198,y(70),198,MUTE)
    for u in (0,7,14,21,28,35,42,49,56,63,70):
        c.line(y(u),198,y(u),204,MUTE)
        c.label(y(u),221,u,13,a='middle')
    c.rect(y(14),175,y(28)-y(14),18,'#c1e3db')
    c.line(y(14),174,y(14),198,TEAL,1.6)
    c.line(y(28),174,y(28),198,TEAL,1.6)
    c.dot(y(21),184,5,TEAL)
    c.text(y(21),164,T('Mean 21.0','均值 21.0'),14,TEAL,700,'middle')
    c.label(y(28)+7,189,T('Last age','末龄'),13,TEAL)
    c.line(y(40),184,y(v.printed_g),184,RUST,1.3,'3,3')
    c.line(y(v.printed_g),173,y(v.printed_g),197,RUST,2)
    c.text(y(v.printed_g),164,T('Unscaled first moment 65.954','未归一化的一阶矩 65.954'),14,RUST,700,'end')
    return c
def cohort():
    x=key()
    c=Chart(413,'Minimum net reproduction in 32 life-table scenarios, grouped by age at maturity')
    cat=['step','hyperbolic','linear','Weibull']
    c.text(0,16,'Egg model and schedule',13,NAV,700)
    c.text(428,16,'Maturity (yr)',13,NAV,700,'middle')
    left=201;dx=116;dy=39;top=55
    for i,s in enumerate([14,15,16,17]):c.text(left+dx*i+dx/2,42,s,15,MUTE,700,'middle')
    for j in range(8):
        law=('Reptile','Bird')[j//4]
        a=cat[j%4]
        y=top+j*dy+11*(j>=4)
        if j%4==0:c.text(0,y+23,law,14,NAV,700)
        c.text(76,y+23,a.capitalize(),14,BLACK)
        for i in range(4):
            z=x.query('type==@law and form==@a and sm==14+@i').iloc[0]
            m=z.gross*.001
            alt=law=='Reptile' and m<1
            block=(WARM if m>1 else '#eaf3f2') if not alt else '#e9eef6'
            ink=RUST if m>1 else BLUE if alt else TEAL
            l=left+dx*i
            c.rect(l,y,dx-3,dy-3,block)
            c.text(l+14,y+23,f'{m:.3f}',14.7,ink,700)
            c.text(l+dx-15,y+22,z.id[3:],12.5,ink,400,'end')
            if m>1:c.rect(l,y,3.4,dy-3,RUST)
            if alt:c.line(l,y+3,l+5,y+3,BLUE,4)
    for i,(pos,hue,t) in enumerate([(0,RUST,'13   Floor above one'),(195,BLUE,'3   Possible, reported age too low'),(474,TEAL,'16   Pass both checks')]):
        c.rect(pos,394,11,11,hue)
        c.text(pos+17,405,t,13,hue,700)
    return c
def bands():
    table0=key()
    b=read('monotone').query("floor==.001 and q==1 and root==True and id.str.startswith('T3')").sort_values(['scenario','form','sm'])
    seq=['T3-14','T3-23','T3-32']+[f'T3-{j:02}' for m in range(4) for j in range(6+m,37,9)]
    b=b.set_index('id').loc[seq]
    c=Chart(545,'Age support at replacement for all 19 feasible deterministic cases')
    x=lambda g:178+(g-15)*466/8.5
    y=lambda j:68+j*21.4+9*int((j+1)//4)
    c.text(2,17,'Model',13,NAV,700);c.text(119,17,'Row',13,NAV,700)
    c.text(174,17,'Mean age of a parent (yr)',14,NAV,700)
    for i in range(15,24):
        c.label(x(i),43,i,13,a='middle')
        c.line(x(i),52,x(i),y(len(b)-1)+12,LIGHT)
    for j,(key0,r) in enumerate(b.iterrows()):
        v=table0.loc[key0];a=y(j);color=BLUE if j<3 else TEAL
        if j in (0,3,7,11,15):
            if j:c.line(0,a-15,665,a-15,LIGHT)
            nm='R · Weibull' if j==0 else 'B · '+('Rising' if v.form=='hyperbolic' else v.form.capitalize())
            c.text(1,a+5,nm,13,NAV,700)
        c.label(142,a+5,key0[3:],13,a='end')
        c.line(x(r.g_min),a,x(r.g_max),a,color,5)
        c.dot(x(r.g_fit),a,4.7,color,'#ffffff',1.2)
        if j<3:
            c.line(x(v.g)+6,a,x(r.g_min)-5,a,RUST,1.2,'3,2')
        u=x(v.g)
        c.points([(u-4,a-4),(u+4,a-4),(u,a+3.2)],RUST,1,'#ffffff',True)
    yy=529
    c.line(2,yy,30,yy,TEAL,5)
    c.text(39,yy+4,'All monotone curves',13,NAV,400)
    c.dot(264,yy,4.7,TEAL)
    c.text(276,yy+4,'Fitted survival',13,NAV,400)
    c.points([(438,yy-4),(446,yy-4),(442,yy+3.2)],RUST,1.3,'white',True)
    c.text(455,yy+4,'Published generation time',13,NAV,400)
    return c
def conditional():
    v=key();c=Chart(314,'Conditional birth totals versus remaining years, maturity 14, bird calibration')
    for j,ident in enumerate(['T3-06','T3-07']):
        x0=5+j*337
        r=v.loc[ident]
        c.title1(x0,16,'AB'[j],('Constant' if j==0 else 'Increasing')+' · '+ident)
        c.label(x0,42,'Future births per survivor',13)
        b=schedule(28,14,r.aen,r.form)[14:]
        x=lambda g:x0+43+(g-1)*263/14
        y=lambda a:253-a*185/825
        for u in range(0,801,200):
            c.label(x0+33,y(u)+4,u,12.5,a='end')
            c.line(x(1),y(u),x(15),y(u),LIGHT)
        for t in (1,5,10,15):c.label(x(t),274,t,13,a='middle')
        c.label((x(1)+x(15))/2,300,'Remaining years, E',13,a='middle')
        pts=[(x(k),y(u)) for k,u in enumerate(np.cumsum(b),1)]
        c.points(pts,TEAL,1.8,'#c5e4dc',True)
        for X,Y in pts:c.dot(X,Y,2.5,TEAL)
        c.line(x(r.ead),y(0),x(r.ead),y(r.value),MUTE,1.1,'3,2')
        c.dot(x(r.ead),y(r.value),4.7,RUST)
        c.text(x(r.ead),y(r.value)-13,f'{r.value:.1f}',13.3,RUST,700,'middle')
    return c
def riskcurve():
    c=Chart(275,'Identification intervals for the chance that the first moment must exceed 28')
    z=read('forced/risk').query('model=="Reptile" and curve=="mix" and sd_ratio==1 and floor==.001').set_index('style')
    x=lambda y:170+479*(y-.46)/.24
    c.text(2,17,'Maturity rule',13,NAV,700)
    c.text(174,17,'Forced exceedance probability',14,NAV,700)
    for j in range(46,71,4):
        p=j/100;u=x(p)
        c.label(u,44,f'{j}%',13,a='middle')
        c.line(u,54,u,205,NAV if p==.5 else LIGHT,1.3 if p==.5 else .9,'4 2' if p==.5 else None)
    for i,(rule,title) in enumerate([('floor','Down'),('round','Nearest year'),('ceil','Up')]):
        v=z.loc[rule];y=81+i*52
        c.text(2,y+5,title,14,NAV,700)
        col=RUST if rule=='ceil' else TEAL
        c.line(x(v.lo),y,x(v.hi),y,col,4.1)
        c.dot(x(v.independent),y,5,col,'white',1)
        for pt in [v.lo,v.hi]:
            c.line(x(pt),y-5,x(pt),y+5,col,1.7)
            if .49999<pt<.5:
                c.text(x(pt)+7,y-12,'49.99993',12.5,col,700)
            else:c.text(x(pt),y-12,f'{pt*100:.2f}',12.5,col,700,'middle')
    c.line(4,233,34,233,TEAL,4);c.text(44,237,'All joint distributions',13,BLACK,400)
    c.dot(238,233,5,TEAL);c.text(252,237,'Independent inputs',13,BLACK)
    c.line(454,223,454,243,NAV,1.2,'4,2')
    c.text(468,237,'Majority threshold',13,BLACK)
    return c
