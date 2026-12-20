"""Data-bound figures for After the boundary. Use EN and Chinese legends with one data path."""
from press import *
from synthesis_tables import PANEL,RELEASE,OBS,SUP,R0,raw,file,table0,values
from functools import lru_cache
import numpy as np,pandas as pd
from itertools import product

GOLD='#966213';OCEAN='#006876';SMOKE='#dae5e7';GHOST='#f2f6f7'
MONO='Consolas, monospace'
ROWS='results/release/synthesis/'
ENDS='results/release/observations/estimates.csv'
WORLDS='results/ecosystem/worlds/'
@lru_cache(None)
def plate(n):
    p=Path(os.environ.get('APEX_LIB',str(ROOT/'plates')))
    return next((p/'Plates').glob(f'{n:02d} *.png'))
@lru_cache(None)
def earth(k):return pd.read_csv(OUT/'earth'/(k+'.csv'))
@lru_cache(None)
def book():return values()
def subq(panel,setting=None):
    q=book()
    g=q.loc[q.panel.eq(panel)]
    return g if setting is None else g[g.setting==str(setting)]
def tr(cn):return (lambda en,zh:zh if cn else en)
def signed(v,d=2):return ('+' if v>0 else '−' if v<0 else '')+f'{abs(v):.{d}f}'
def textnum(c,x,y,label,color=BLACK,sz=13,b=500,anchor='end'):
    c.text(x,y,label,sz,color,b,anchor)
def scale(a,b,l,h):
    return lambda v:l+(v-a)*(h-l)/(b-a)
def staff(c,x,lo,hi,vals,sz=12,at=None,ratio=None,label=None):
    for i,k in enumerate(vals):
        c.line(x(k),lo,x(k),hi,NAV if k==at else LIGHT,1.35 if k==at else .9)
        s=label(k) if label else str(k).replace('-','−')
        c.text(x(k),hi+16,s,sz,MUTE,500,'middle')
    if ratio:c.text(x(vals[-1])+12,hi+16,ratio,sz,MUTE)
def mark(c,x,y,m,l,h,color=TEAL,r=4):
    assert l<=m<=h
    c.line(x(l),y,x(h),y,color,2.2)
    for v in (l,h):c.line(x(v),y-3.3,x(v),y+3.3,color,1.25)
    c.dot(x(m),y,r,color,'white',.85)
def dotkey(c,x,y,s,color,r=4):
    c.dot(x,y-4,r,color);c.text(x+10,y,s,13,color,600)
def climate(cn):
    t=tr(cn);c=Chart(468,t('Regional climate analogues and relative sea level','区域气候类比与相对海平面'))
    g=earth('seasonal')
    x=scale(66,0,66,640)
    dotkey(c,69,17,t('Great Plains','大平原'),OCEAN)
    dotkey(c,212,17,t('Alaska','阿拉斯加'),PURPLE)
    dotkey(c,336,17,t('South','南部内陆'),RUST)
    c.text(640,17,t('19 model ages','19 个模式时片'),13,MUTE,600,'end')
    for j,(key,tag,labels,series) in enumerate([
        ('mat_C',t('Mean annual temperature  /  °C','年均温  /  °C'),[-20,0,20,40],True),
        ('npp_gdm',t('Annual production proxy  /  g dry mass per m²','年生产力代理  /  克干重每平方米'),[0,700,1400,2100],True),
        ('sea_m',t('Sea level relative to modern  /  m','相对于现代的海平面  /  米'),[-60,-20,20,60,100],False)]):
        top=57+130*j;bottom=top+95
        y=scale(labels[0],labels[-1],bottom,top)
        c.title1(2,top-10,'ABC'[j],tag,14)
        for l,r in ((66,63.8),(.9,0)):c.rect(x(l),top,x(r)-x(l),bottom-top,WARM)
        for v in labels:
            c.line(x(66),y(v),x(0),y(v),LIGHT if v else '#9eb7ba')
            textnum(c,56,y(v)+4,str(v).replace('-','−'),MUTE,12)
        for age in [66,56,46,36,26,16,6,0]:c.line(x(age),top,x(age),bottom,SMOKE,.75)
        for region,color in ([('South',RUST),('Alaska',PURPLE),('Plains',OCEAN)] if series else [('Plains',NAV)]):
            a=g[g.region==region].sort_values('age',ascending=False)
            assert len(a)==266 and a[key].max()<=labels[-1] and a[key].min()>=labels[0]
            c.points([(x(w),y(v)) for w,v in zip(a.age,a[key])],color,1.75 if series else 1.4)
        if j==0:
            for age in earth('hadcm3').age.unique():c.line(x(age),top,x(age),top+5,GRAY,1.4)
    for v in [66,56,46,36,26,16,6,0]:c.text(x(v),434,str(v),13,MUTE,500,'middle')
    c.text(354,458,t('Age before present  /  Ma','距今百万年'),14,NAV,600,'middle')
    return c
def gateway(cn):
    t=tr(cn);c=Chart(313,t('Crossing is sensitive to the definition of land','陆地定义改变潜在通路'))
    a=earth('gateway').query("sector=='global'").set_index('age')
    b=earth('coast_vectors').set_index('age')
    c.title1(2,18,'A',t('Alaska to Siberia   ·   route present','阿拉斯加至西伯利亚   ·   存在通路'))
    x=scale(70,0,214,647)
    for j,age in enumerate(range(70,-1,-5)):c.text(x(age),45,str(age),12,MUTE,500,'middle')
    c.text(7,45,t('Map age / Ma','地图年龄 / 百万年'),13,MUTE)
    for i,(name,g,col) in enumerate([(t('Elevation > 0 m','高程 > 0 米'),a.landstrict,NAV),(t('Elevation ≥ 0 m','高程 ≥ 0 米'),a.landzero,TEAL),(t('Coastline polygons','海岸多边形'),b.connected,RUST)]):
        y=67+i*30
        c.text(7,y+5,name,14,col,600)
        for age in range(70,-1,-5):
            if age not in g.index:
                c.line(x(age)-5,y,x(age)+5,y,GRAY,1.7)
            else:c.rect(x(age)-9,y-9,18,18,col if g.at[age] else GHOST,col if g.at[age] else LIGHT,1,2)
    g=table0('geography/cells').query("force=='historic'").groupby('rule')[['F_east','F_east_last']].sum().mul(128).round().astype(int)
    c.title1(2,171,'B',t('Eastern occupancy   ·   768 assignments per rule','东部出现记录   ·   每种规则 768 条'))
    for i,(r,label) in enumerate([('front',t('Earlier window','窗口前移')),('native',t('Reference','基准')),('back',t('Later window','窗口后移'))]):
        u,v=g.loc[r];y=202+29*i;x0=135
        c.text(7,y+4,label,14,NAV,500)
        c.rect(x0,y-7,389,14,GHOST);c.rect(x0,y-7,389*u/768,14,'#8bc1bc');c.rect(x0,y-7,389*v/768,14,TEAL)
        textnum(c,653,y+4,f'{v}   /   {u}',NAV,14,600)
    c.rect(135,289,12,12,TEAL);c.text(154,300,t('Last census','末次出现'),13,NAV,600)
    c.rect(299,289,12,12,'#8bc1bc');c.text(318,300,t('Ever observed','曾经出现'),13,NAV,600)
    return c
def stages(cn):
    t=tr(cn)
    c=Chart(374,t('A lifetime and a replacement step','个体经历与种群更替'))
    c.title1(2,18,'A',t('One adult   ·   up to 24 opportunities','一名成体   ·   最多 24 次机会'))
    def cell(x,y,w,h,a,b,color=NAV,fill=GHOST):
        c.rect(x,y,w,h,fill,None,None,4)
        c.text(x+w/2,y+23,a,14.7,color,700,'middle')
        c.text(x+w/2,y+45,b,13.1,color,400,'middle')
    def arrow(a,y,b,color=MUTE):
        c.line(a,y,b-2,y,color,1.25)
        c.points([(b-7,y-4),(b,y),(b-7,y+4)],color,1,color,True)
    for i,(s,z) in enumerate([(t('Offer','出现目标'),t('Two prey guilds','两个猎物类群')),(t('Choose','决定'),t('Route & pursuit','路线与追逐')),(t('Contact','接触'),t('Jaw & limb tests','颌与前肢检验')),(t('Feedback','反馈'),t('Intake & cost','摄入与代价'))]):
        a=2+i*171
        cell(a,38,149,60,s,z,TEAL if i==1 else NAV,LPALE if i==1 else GHOST)
        if i<3:arrow(a+149,68,a+169)
    c.points([(589,98),(589,141),(475,141)],TEAL,1.3)
    cell(193,112,282,58,t('Memory of four alternatives','四个选项的记忆'),t('Experience ends at replacement','每次更替都清空'),TEAL,LPALE)
    c.points([(193,141),(158,141),(158,104),(235,104),(235,99)],TEAL,1.3)
    c.points([(231,104),(235,98),(239,104)],TEAL,.8,TEAL,True)
    c.line(2,191,665,191,LIGHT)
    c.title1(2,220,'B',t('One region   ·   before reproduction','一个地区   ·   繁殖前'))
    cell(2,239,190,62,t('Shared food','共享食物'),t('Duplicate claims scaled','折减重复索取'),BROWN,WARM)
    cell(237,239,192,62,t('Net budget','净预算'),t('Heat, injury, growth','热平衡、受伤、发育'))
    cell(473,239,191,62,t('Next cohort','下一批后代'),t('Recruit & disperse','补充与迁移'))
    arrow(192,270,235);arrow(429,270,471)
    c.rect(2,322,662,43,NAV,None,None,4)
    c.text(333,349,t('Parent traits  →  recombination  →  mutation  →  new individuals','亲本性状  →  重组  →  变异  →  新个体'),15,'#ffffff',600,'middle')
    return c
def clocks(cn):
    t=tr(cn)
    c=Chart(340,t('Mean mass under equally fitting ancestral rates','祖先成功率相同的模型给出不同体重'))
    m=subq('BR').copy()
    m.index=m.setting.astype(int)
    x=scale(6,8.5,210,644)
    staff(c,x,49,292,[6,6.5,7,7.5,8,8.5],at=None)
    c.line(x(R0/1e3),36,x(R0/1e3),292,NAV,1.4,'4 4')
    c.text(x(R0/1e3),24,t('Reference 7.206 t','基准 7.206 吨'),13,NAV,600,'middle')
    names=[t('Reference rule','基准规则'),t('Same capture  −','总捕获率相同  −'),t('Same capture  +','总捕获率相同  +'),t('Same stages  −','分阶段概率相同  −'),t('Same stages  +','分阶段概率相同  +')]
    for i,(a,b) in enumerate(zip(names,[MUTE,RUST,TEAL,RUST,TEAL])):
        y=67+50*i
        c.text(4,y+4,a,15,b,600)
        if i in (0,2):c.line(4,y+25,652,y+25,LIGHT,.8)
        for j,offset in enumerate([-12,-4,4,12]):
            z=m.loc[5*j+i]
            mark(c,x,y+offset,z.estimate/1000,z.low/1000,z.high/1000,b,3.25)
    c.text(426,333,t('Mean late mass  /  tonnes','后期平均体重  /  吨'),14,NAV,600,'middle')
    return c
def branches_map(cn):
    t=tr(cn);c=Chart(413,t('Mean final adult body mass in 72 community treatments','72 组群落条件下的末期成体平均体重'))
    a=file('community').query("branch=='all'").set_index(['block','guild'])
    names=['H0','H','H0R0','HR0','H0R','HR']
    colors=['#ebeeef','#e7ecde','#c6ddd6','#91c1b8','#397870','#256e70','#184755']
    def fill(x):
        j=max(0,min(6,int((x-2.0)/1.65)))
        return colors[j],NAV if j<4 else '#ffffff'
    c.text(3,20,t('Rival','竞争者'),14,MUTE,600)
    for i,g in enumerate([t('Absent','缺席'),t('Fixed','固定'),t('Evolving','演化')]):
        x=172+166*i
        c.rect(x,2,159,25,GHOST)
        c.text(x+79,20,g,14,NAV,700,'middle')
    c.text(3,45,t('Prey','猎物'),14,MUTE,600)
    for j,name in enumerate(names):
        x=172+j*83
        c.text(x+38,45,t('Evolve','演化') if j%2 else t('Fixed','固定'),13,MUTE,500,'middle')
    for i in range(12):
        y=57+26*i+(i//4)*10
        if i%4==0:
            cap=[t('Usual','常规'),t('Scarce','稀缺'),t('Delayed','延迟')][i//4]
            c.rect(1,y,68,101,LPALE,None,None,2)
            c.text(35,y+55,cap,14,TEAL,600,'middle')
        c.text(77,y+16,[t('Default','默认'),t('Random','随机'),t('Stable','稳定'),t('Reversal','反转')][i%4],13,NAV,500)
        for j,name in enumerate(names):
            q=a.loc[(i,name)]
            v=q['focal.kg_body']/1000
            x=172+83*j
            fill0,text0=fill(v)
            c.rect(x,y,76,23,fill0,None,None,1)
            c.text(x+38,y+16,f'{v:.2f}',14,text0,600,'middle')
    c.text(665,408,t('Tonnes   ·   one mean per history with adults','单位为吨   ·   每条有成体的历史等权'),13,MUTE,500,'end')
    return c
def arms(cn):
    t=tr(cn);c=Chart(371,t('Body growth can mask relative shortening','体型增长可掩盖前肢相对缩短'))
    a=file('community').query("branch=='all'")
    for i,(key,name) in enumerate(zip(['usual','thin','delayed'],[t('Usual food','常规食物'),t('Scarce food','食物稀缺'),t('Delayed output','延迟繁殖')])):
        v=a[a.food==key].sort_values(['guild','block'])
        assert len(v)==24
        x=scale(.60,1.17,198,640);y=49+100*i
        c.rect(194,y-11,458,91,GHOST,None,None,2)
        c.text(5,y+17,name,15,NAV,700)
        c.text(6,y+41,t('Absolute gain','绝对增长'),13,MUTE,500)
        c.text(6,y+65,f'{int((v.absolute>1).sum())} / 24',18,TEAL,700)
        for k in [.6,.7,.8,.9,1.,1.1]:
            c.line(x(k),y-10,x(k),y+79,NAV if k==1 else LIGHT,1 if k==1 else .8)
        for r,(_,z) in enumerate(v.iterrows()):
            yy=y-5+r*3.46
            c.line(x(z['focal.L']),yy,x(z.absolute),yy,'#a6bdc1',.85)
            c.dot(x(z['focal.L']),yy,1.87,RUST)
            c.dot(x(z.absolute),yy,1.87,TEAL)
    dotkey(c,200,18,t('Size-adjusted length','校正体型后的长度'),RUST)
    dotkey(c,433,18,t('Absolute length','绝对长度'),TEAL)
    for k in [.6,.7,.8,.9,1.,1.1]:c.text(x(k),346,f'{k:.1f}',13,NAV,500,'middle')
    c.text(417,368,t('Relative to the reference animal','相对于基准个体的倍数'),13.2,MUTE,500,'middle')
    return c


def sweep(cn):
    t=tr(cn);c=Chart(428,t('Paired change in the probability of joint redevelopment','联合强化概率的成对变化'))
    x=scale(-4.5,4.5,210,501)
    for j,(panel,labels,title) in enumerate([
        ('BP8',['medium','liberal'],t('Swept clearance   ·   4,096 keys','留出颌部运动空间   ·   4,096 个配对')),
        ('BP9',['needs_axial','needs_rise'],t('Additional load required   ·   1,024 keys','需要额外承载   ·   1,024 个配对'))]):
        y0=20+151*j
        c.title1(2,y0,'AB'[j],title)
        textnum(c,663,y0,t('On     /     Off','可用   /   关闭'),MUTE,13,600)
        a=subq(panel).query("outcome=='jointly_ratio'").set_index(['setting','question'])
        for k in range(-4,5,2):c.line(x(k),y0+13,x(k),y0+13+len(a)*27,NAV if k==0 else LIGHT,1.25 if k==0 else .8)
        for i,((s,u),r) in enumerate(a.iterrows()):
            m=r.estimate*100;y=y0+30+i*27
            color=TEAL if m>0 and r.exact_lo>0 else MUTE
            c.text(3,y+4,s,13.5,NAV,600)
            c.text(52,y+4,{labels[0]:t('Medium','中等') if not j else t('Axial','轴向'),labels[1]:t('Liberal','宽松') if not j else t('Rising','抬升')}[u],13.5,NAV,500)
            textnum(c,193,y+4,signed(m),color,13.5,600)
            mark(c,x,y,m,r.exact_lo*100,r.exact_hi*100,color)
            textnum(c,600,y+4,int(r['first']),NAV,14,500)
            c.text(614,y+4,'/',12,MUTE,500,'middle');textnum(c,663,y+4,int(r['second']),NAV,14,500)
    for k in range(-4,5,2):c.text(x(k),371,str(k).replace('-','−'),13,MUTE,400,'middle')
    c.text(x(0),395,t('Difference in percentage points','相差的百分点'),14,NAV,600,'middle')
    c.text(x(0),418,t('Conservative simultaneous 95% bounds','保守的 95% 同时区间'),13,MUTE,500,'middle')
    return c
def contest(cn):
    t=tr(cn);c=Chart(355,t('Food protection and learning across the four expanded treatments','四个扩展条件中的食物保护与学习'))
    g=subq('CC_main','expanded').set_index('question')
    tags=[('access',t('Access to handling','可动用前肢')),('total',t('Expression, net','表达的净效应')),('information',t('Updating, cost paid','成本已付时可更新')),('access_by_total',t('Access × expression','前肢 × 表达')),('access_by_information',t('Access × updating','前肢 × 更新'))]
    x=scale(-3,25,222,576)
    staff(c,x,38,280,[0,5,10,15,20,25],at=0)
    c.text(4,19,t('Matched difference','成对差异'),14,NAV,700)
    textnum(c,659,19,t('Estimate','估计值'),MUTE,13,600)
    for i,(key,tag) in enumerate(tags):
        y=60+49*i;g0=g.loc[key]
        if i==3:c.line(0,y-25,659,y-25,LIGHT,.9)
        col=[BROWN,TEAL,OCEAN,MUTE,MUTE][i]
        c.text(4,y+5,tag,14.5,col,600)
        mark(c,x,y,100*g0.estimate,100*g0.low,100*g0.high,col,5.2)
        textnum(c,659,y+5,signed(g0.estimate*100),col,15,600)
    c.text(394,322,t('Change in persistence  /  percentage points','延续率变化  /  百分点'),14,NAV,700,'middle')
    c.text(394,346,t('16,384 paired keys   ·   five simultaneous intervals','16,384 个配对   ·   5 个同时区间'),13,MUTE,400,'middle')
    return c
def stresses(cn):
    t=tr(cn);c=Chart(432,t('Does usable information repay its cost?','有用的信息能否抵偿成本？'))
    u=subq('CC_stress').set_index(['question','setting'])
    order=u.loc['total'].sort_values('estimate',kind='stable').index
    assert len(order)==52
    x=scale(0,51,53,643)
    c.title1(2,18,'A',t('Active minus silent   ·   net expression','正常使用减去暂时静默   ·   表达净效应'))
    c.title1(2,222,'B',t('Active minus disabled   ·   costs still charged','正常使用减去付费禁用   ·   成本照付'))
    for i,key in enumerate(['total','information']):
        top=33+204*i;bottom=top+137
        ticks=([-20,-10,0,10,20,30],[ -10,0,10,20,30,40,50])[i]
        y=scale(ticks[0],ticks[-1],bottom,top)
        for k in ticks:
            c.line(47,y(k),651,y(k),NAV if k==0 else LIGHT,1.2 if k==0 else .85)
            textnum(c,39,y(k)+4,str(k).replace('-','−'),MUTE,12.8)
        for j,k in enumerate(order):
            q=u.loc[(key,k)]
            a,b,d=[q[v]*100 for v in ('low','high','estimate')]
            assert ticks[0]<=min(a,d) and max(b,d)<=ticks[-1],(key,k,a,b)
            color=RUST if b<0 else TEAL if a>0 else '#70838d'
            c.line(x(j),y(a),x(j),y(b),color,1.15)
            c.dot(x(j),y(d),3,color)
        if i==0:
            c.text(49,191,t('Random routes','随机路线'),13,RUST,600)
            c.text(649,191,t('Ordered by A  →','按图 A 排序  →'),13,MUTE,500,'end')
    c.text(348,397,t('Same 52 conditions in both rows  ·  512 keys each','上下两图的 52 个条件一一对应   ·   各 512 个配对'),13.3,NAV,600,'middle')
    c.text(348,419,t('Percentage points  ·  simultaneous 95% intervals','百分点   ·   95% 同时区间'),13,MUTE,500,'middle')
    return c
def evasion(cn):
    t=tr(cn);c=Chart(346,t('Separating escape variability within and among prey units','区分猎物单元内与单元间的逃逸差异'))
    c.title1(2,18,'A',t('Same response frequency   ·   different sources','相同反应频率   ·   两种来源'))
    for i,title in enumerate([t('Variable within a unit','单元内部变化'),t('Different among units','单元之间不同')]):
        x=4+i*339
        c.rect(x,34,321,102,GHOST,None,None,3)
        c.text(x+160,55,title,14,NAV,600,'middle')
        for j in range(4):
            for k in range(6):
                c.dot(x+48+46*j,68+11*k,3.9,TEAL if (k+j)%2==0 and not i or i and j%2==0 else RUST)
        c.text(x+259,85,'W = 1' if i==0 else 'W = 0',14,NAV,600,'middle')
        c.text(x+259,111,'V = 0' if i==0 else 'V = 1',14,NAV,600,'middle')
    c.title1(2,172,'B',t('Effect of tactic ownership × predator updating','策略归属与捕食者更新经验的交互作用'))
    x=scale(-.028,.02,228,576)
    staff(c,x,189,297,[-.02,-.01,0,.01,.02],at=0,label=lambda v:'0' if not v else signed(v,2))
    u=subq('CH_main').query("question=='interaction_paid_B'").set_index('outcome')
    for i,(k,name) in enumerate(zip('XWV',[t('Predictability','可预测度'),t('Within-unit variation','单元内变化'),t('Between-unit variation','单元间变化')])):
        q=u.loc['late_'+k]
        y=207+36*i;color=RUST if i==0 else TEAL
        c.text(4,y+5,k,15,color,700)
        c.text(30,y+5,name,14,NAV,500)
        mark(c,x,y,q.estimate,q.low,q.high,color)
        textnum(c,664,y+5,signed(q.estimate,4),color,14,600)
    assert abs(u.loc[['late_X','late_W','late_V'],'estimate'].sum())<1e-10
    c.text(407,339,t('Change in index units   ·   last 32 updates','指数差   ·   最后 32 步'),13.4,NAV,600,'middle')
    return c
def crossover(cn):
    t=tr(cn);c=Chart(366,t('Outcome after transplantation into four recipient settings','移植到四组受体环境后的延续率'))
    q=file('cross').query("setting=='again'")
    c.title1(3,20,'A',t('Origin of six introduced founders','六名移入创始者的来源'))
    dotkey(c,43,48,t('Isolated','隔离'),RUST)
    dotkey(c,202,48,t('Open routes','开放通路'),TEAL)
    c.text(648,48,t('Absolute difference','绝对差'),13,MUTE,600,'end')
    x=scale(.6,1,219,558)
    staff(c,x,91,284,[.6,.7,.8,.9,1],at=None,label=lambda k:f'{k*100:.0f}%')
    c.text(4,80,t('Residents','原有群落'),13,MUTE,600)
    c.text(110,80,t('Future','后续环境'),13,MUTE,600)
    textnum(c,653,80,t('points','百分点'),MUTE,13,600)
    for i,r in enumerate(q.itertuples()):
        a=r.d0/r.directions;b=r.d1/r.directions;y=112+i*49
        assert .6<=a<b<=1
        for j,v in enumerate((r.resident,r.future)):
            c.text(4+j*106,y+5,t('Open','开放') if v else t('Isolated','隔离'),14,NAV,500)
        c.line(x(a),y,x(b),y,'#8aa5aa',2.4)
        c.dot(x(a),y,5.3,RUST);c.dot(x(b),y,5.3,TEAL)
        textnum(c,652,y+5,signed(100*(b-a)),TEAL,15,600)
    c.text(386,329,t('Persistence in the recipient','受体中的谱系延续率'),14,NAV,600,'middle')
    c.text(386,354,t('1,800 eligible blocks    ·    3,600 directions','1,800 个合格组   ·   3,600 个方向'),13,MUTE,500,'middle')
    return c
def donors(cn):
    t=tr(cn);c=Chart(270,t('Founders transferred among evolved communities','创始者在演化过的群落间移植'))
    v=file('transplant').set_index('outcome')
    x=scale(0,100,149,577)
    staff(c,x,40,205,[0,25,50,75,100],at=0)
    for i,(k,n) in enumerate([('home',t('Home','原群落')),('foreign',t('Away','外来群落')),('naive',t('Ancestral','祖先型'))]):
        col=[TEAL,BLUE,RUST][i];row=v.loc['whole_'+k]
        y=69+i*55
        c.text(3,y+4,n,15,NAV,600);c.rect(x(0),y-8,x(row['mean']*100)-x(0),16,col)
        textnum(c,665,y+5,f"{row['mean']*100:.2f}%",col,15,700)
    c.text(4,19,t('Founder type','创始者'),14,MUTE,600)
    textnum(c,663,19,t('Fraction retaining a lineage','移植后仍延续的比例'),MUTE,13.5,600)
    c.text(356,251,t('Persistence  /  percent','延续率  /  %'),14,NAV,600,'middle')
    return c
def profile(cn):
    t=tr(cn);c=Chart(416,t('Four histories under the same forcing','同一外部条件下的四条历史'))
    g=file('trajectories')
    ids=[0,61,73,50];cols=[MUTE,TEAL,RUST,PURPLE]
    names=[t('First','首条'),t('Joint','联合强化'),t('Shortest','最短'),t('Fast update','高更新率')]
    for i,(a,b,d) in enumerate(zip(ids,cols,names)):
        dotkey(c,[7,139,289,450][i],18,f'{a:03d}   {d}',b)
    x=scale(1,264,67,637)
    for j,(k,title,ticks,ratio) in enumerate([('L',t('Size-adjusted length','校正体型后的臂长'),[.5,1,1.5,2],1),('learn',t('Updating gain','更新率'),[0,.2,.4,.6],1)]):
        y0=62+j*183
        y=scale(ticks[0],ticks[-1],y0+116,y0)
        c.title1(2,y0-12,'AB'[j],title,14.5)
        for i in ticks:
            c.line(x(1),y(i),x(264),y(i),LIGHT if i!=1 else GRAY)
            textnum(c,53,y(i)+4,f'{i:.1f}',MUTE,12.5)
        for a,color in zip(ids,cols):
            v=g[g.rep==a]
            points=[(x(k1),y(t2*ratio)) for k1,t2 in zip(v['update'],v['focal.'+k])]
            c.points(points,color,1.75)
            for p1,p2 in points:c.dot(p1,p2,3.4,color,'white',.6)
        if j==1:
            for k1 in v['update']:c.text(x(k1),382,k1,12.5,MUTE,500,'middle')
    c.text(346,410,t('Exposure index   ·   stored observations','暴露序号   ·   留存的观测点'),13,NAV,600,'middle')
    return c


def width_laws(cn):
    t=tr(cn)
    c=Chart(321,t('Width selection and transport under alternative force scalings','咬力规则改变头宽与移植贡献'))
    f=RELEASE/'head'
    a=pd.read_csv(f/'natural.csv').set_index('panel')
    b=pd.read_csv(f/'shapley.csv').query("measure=='present' and test=='width'").set_index('panel')
    order=['blind','linear','mixed','affine','square','cube']
    names=[t('Constant','无附加项'),t('Linear','线性'),t('Mixed','混合'),t('Affine','仿射'),t('Square','平方'),t('Cube','立方')]
    c.title1(122,18,'A',t('End log width','末期对数头宽'),14)
    c.title1(373,18,'B',t('Founder contribution','创始者贡献'),14)
    c.text(3,42,t('Width law','头宽规则'),13,MUTE,500)
    c.text(658,42,t('Eligible','合格'),13,MUTE,500,'end')
    x=scale(-.23,.23,118,318)
    s=scale(0,40,375,575)
    staff(c,x,52,272,[-.2,-.1,0,.1,.2],at=0)
    staff(c,s,52,272,[0,10,20,30,40],at=0)
    for i,k in enumerate(order):
        u=a.loc[k+'_median'];v=b.loc[k+'_median']
        y=70+37*i
        color=RUST if u['head']<0 else TEAL
        c.text(3,y+4,names[i],14,NAV,600)
        c.line(x(0),y,x(u['head']),y,color,2.2)
        c.dot(x(u['head']),y,4,color)
        mark(c,s,y,v.estimate*100,v.low*100,v.high*100,BLUE,4)
        textnum(c,657,y+4,f'{int(v.n):,}',NAV,13,600)
    c.text(220,313,t('log factor','对数倍数'),13,MUTE,500,'middle')
    c.text(473,313,t('percentage points','百分点'),13,MUTE,500,'middle')
    return c
def reduction(cn):
    t=tr(cn);c=Chart(316,t('Averaging a task before computing its consequences','先平均任务再计算其后果的偏差'))
    b=OUT/'cranial/evolution/response'
    v=pd.read_csv(b/'paths.csv').query("variable=='focal.terminal'").set_index(['eighths','test'])
    x=scale(-3,12,194,585)
    staff(c,x,58,258,[-3,0,3,6,9,12],at=0)
    tags=[('total',t('Total','合计')),('capture',t('Capture','捕获')),('injury',t('Injury','受伤')),('meal',t('Food yield','取食量'))]
    cols=[PURPLE,TEAL,BLUE]
    c.text(4,18,t('Paired task fraction','双齿任务占比'),14,NAV,600)
    for j,k in enumerate((2,4,6)):dotkey(c,204+110*j,18,str(k*100//8)+'%',cols[j])
    c.text(659,18,t('At 50%','占比一半时'),13,MUTE,500,'end')
    for i,(key,label0) in enumerate(tags):
        y=83+50*i
        c.text(3,y+4,label0,14.5,NAV,600)
        if i==0:c.line(1,y+24,664,y+24,LIGHT,1)
        for j,k in enumerate((2,4,6)):
            q=v.loc[(k,key)]
            mark(c,x,y+11*(j-1),100*q.estimate,100*q.low,100*q.high,cols[j],3.9)
        textnum(c,658,y+5,signed(v.loc[(4,key)].estimate*100),TEAL,14.6,700)
    c.text(383,300,t('Pre-averaged minus sampled  /  percentage points','预先平均减逐次抽样  /  百分点'),14,NAV,600,'middle')
    return c
