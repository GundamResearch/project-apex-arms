"""Paired vector plates for the English and Chinese articles. Coordinates from the frozen files."""
from pathlib import Path
import sys,os,json,math,gzip,csv,functools
MASTER=Path(__file__).resolve().parents[2]
BASE=MASTER/'research';RAW=BASE/'data'
sys.path.insert(0,str(MASTER/'tools'/'press'))
from graphics import *
from figures import footer
from freeze31 import fixed31,REGIONS
from read31 import NewSix
from annulus23 import ccw
from time29 import fmt29,vm_from_stress
import publish_figs
from collections import defaultdict
BLUE='#265979';RUST='#b74021';PEACH='#fae1d5';DARK='#102b30';GREEN='#026b63';BG='#f5f4ed';GRAY='#4b6463'
COLORS={'S15':DARK,'S5':BLUE,'C':TEAL,'T25':RUST,'R25':GREEN,'D27':BLUE,'E27':RUST,'W27':GREEN,'F27':RUST,'H30':TEAL,'G31':GREEN,'X31':BLUE,'Z31':RUST}
name=lambda s:'C22'if s=='C'else s
@functools.lru_cache(None)
def rows(path):
    with open(RAW/path,encoding='utf-8-sig',newline='')as f0:return list(csv.DictReader(f0))
def pick(path,**kw):
    return [r for r in rows(path)if all(str(r[k])==str(v)for k,v in kw.items())]
def only(path,**kw):
    x=pick(path,**kw)
    assert len(x)==1,(path,kw,len(x))
    return x[0]
def median(data,key):return float(np.median([float(x[key])for x in data]))
class Plate(Graphic):
    def __init__(self,n,h,title,desc,zh=False,w=1800):
        self.n=n;self.zh=zh
        self.tr=lambda v:v[int(self.zh)]if isinstance(v,tuple)else str(v)
        super().__init__(w,h,self.tr(title),self.tr(desc))
    def t(self,x,y,s,k=29,c=INK,a='start',bold=False,mono=False,serif=False):
        ff=MONO if mono else (SERIF if serif else SANS)
        if self.zh:ff+=',Microsoft YaHei'
        self.txt(x,y,self.tr(s),k,c,ff,bold,a)
    def title(self,x,y,letter,s):
        self.t(x,y,letter,40,GREEN,bold=True)
        self.t(x+56,y,s,34,INK,bold=True)
    def foot(self,s):
        self.line(22,self.h-61,self.w-22,self.h-61,RULE,1.5)
        self.t(22,self.h-20,s,24,GRAY)
        self.mono(self.w-22,self.h-20,'APEX   /   '+str(self.n),22,GREEN,'end',True,2)
        return self
    def panel(self,x,y,w,h,c=BG):self.rect(x,y,w,h,c)
    def dotgrid(self,x,y,seq,nx=16,dx=28,dy=27,r=9):
        for i,v in enumerate(seq):
            self.dot(x+(i%nx)*dx,y+i//nx*dy,r,GREEN if v==1 else '#cc4e29'if v==0 else '#c3c9c6')
    def silhouette(self,b,j,x,y,scale,col,fill=None,overlay=False,N=288):
        data=fixed31(b,j);paths=[]
        for pair in data['sec']:
            for q in pair:
                z=q.grid(N*8,0)[0][::8]
                paths.append('M'+' '.join(f'{x+scale*i.real:.2f},{y-scale*i.imag:.2f}'for i in z)+'Z')
        outline=' '.join(paths)
        if overlay:self.path(outline,col,2.6,'8 6')
        else:self('<path d="'+outline+'" fill="'+(fill or col)+'" fill-rule="evenodd" stroke="'+col+'" stroke-width="2"/>')
def linechart(g,x0,x1,y0,y1,lo,hi,ys,units,vals,markers=True):
    x=lambda i:x0+(x1-x0)*i/(len(vals[0][0])-1)
    y=lambda v:y1-(v-lo)*(y1-y0)/(hi-lo)
    for u in ys:
        g.line(x0,y(u),x1,y(u),RULE,1.7 if u!=1 else 3)
        g.t(x0-18,y(u)+8,units(u),26,GRAY,'end',mono=True)
    for seq,col in vals:
        g.path([(x(i),y(v))for i,v in enumerate(seq)],col,5.3)
        if markers:
            for i,v in enumerate(seq):g.dot(x(i),y(v),9,col,WHITE,2)
    return x,y
@functools.lru_cache(None)
def cloud(j):
    from abolish25 import rawpoints
    w=rawpoints(j)
    return w[np.max(np.stack([abs(w.real),abs(w.imag)]),axis=0)<182]
def makecloud():
    vv=[]
    for j in REGIONS:
        q=cloud(j)
        _,ix=np.unique(np.round(np.array([q.real,q.imag]).T/1.6),axis=0,return_index=True)
        vv.extend(dict(region=REGIONS[j],x_mm=q[t].real,y_mm=q[t].imag)for t in ix)
    from shape21 import csvout
    csvout('32_paths_plot.csv',vv)
def f28(zh):
    g=Plate(28,1098,('The same material can take up more space','同样多的骨料，也可能需要更宽的空间'),
      ('Smoothed reference and three hollow alternatives. Crosses mark the common centroid. Dots show free muscle centreline crossings from the design set. All drawings have the same scale.',
      '参照和三个空腔改型采用相同比例尺。十字是截面形心，点为设计样本中的肌肉路径交点。'),zh)
    g.title(26,62,'a',('Thigh','大腿'))
    g.t(1764,60,('Exterior area enclosed, relative to the original outline','外轮廓包围的面积相对原始轮廓的变化'),26,GRAY,'end')
    g.line(23,90,1777,90)
    g.title(26,580,'b',('Shank','小腿'))
    g.line(23,602,1777,602)
    for i,b in enumerate(('S15','C','T25','R25')):
        x=231+443*i;c=COLORS[b]
        g.t(x,148,name(b),40,c,'middle',True,mono=True)
        for j,y in [(5,308),(3,790)]:
            a=fixed31(b,j);scale=1.02
            g.silhouette(b,j,x,y,scale,c,fill={'S15':'#c6d0cf','C':'#80bcb0','T25':'#f4ad94','R25':'#73b6a8'}[b])
            for q in pick('32_paths_plot.csv',region=REGIONS[j]):
                X=float(q['x_mm']);Y=float(q['y_mm'])
                if abs(Y)<134 and abs(X)<177:g.dot(x+scale*X,y-scale*Y,2.6,'#8a3864',opacity=.76)
            g.line(x-9,y,x+9,y,INK,2.6);g.line(x,y-9,x,y+9,INK,2.6)
            if b in ('S15','C'):v=only('23_maps.csv',body=b,region=REGIONS[j])
            else:v=only('25_maps.csv',section=b+'_'+REGIONS[j])
            pct=100*(float(v['gross_vs_native'])-1.)
            g.t(x,y+(188 if j==5 else 200),(sign(pct,1) if abs(pct)>.05 else "0.0")+"%",32,c,'middle',True,True)
        if i<3:
            for y1,y2 in ((124,504),(622,1000)):g.line(x+221,y1,x+221,y2,DIM,1.5)
    g.line(1546,575,1648,575,INK,5);g.t(1748,584,'100 mm',25,INK,'end')
    return g.foot(('Constant material areas of 22,050 and 22,625 mm². Violet dots are a spatial subsample of training crossings.',
                   '大腿与小腿的材料面积分别恒为 22,050 和 22,625 平方毫米。紫点为抽稀显示的设计期路径交点。'))
def f29(zh):
    g=Plate(29,905,('An earlier redesign fails when the contour changes','只改变边界的平滑程度，旧方案就可能失效'),
       ('B17 on 64 archived pairs. A higher Gaussian width smooths the geometry, with no change to the definition of a point peak. The shank drives the reversal.',
        '64 组旧记录中，调大高斯宽度会把轮廓磨平，读数仍取单点峰值。小腿的相对表现发生反转。'),zh)
    g.title(24,61,'a',('Regional peak relative to S','分区峰值与参照 S 的比值'))
    g.title(1147,61,'b',('Passes out of 64','通过组数 · 共 64 组'))
    v=pick('21_summary.csv',body='B',loads='own')
    lab=[f"{float(q['sigma']):g}"for q in v]
    vv=[([float(q[k])for q in v],col)for k,col in (('t50',GREEN),('s50',RUST))]
    x,y=linechart(g,125,1015,172,656,.8,1.25,[.8,.9,1.,1.1,1.2],lambda u:f'{u:.1f}',vv)
    for i,s in enumerate(lab):g.t(x(i),712,s,27,INK,'middle',mono=True)
    g.t(560,775,('Contour smoothing width σ (mm)','轮廓平滑宽度 σ（毫米）'),29,GRAY,'middle')
    for X,t,c in [(150,('Thigh','大腿'),GREEN),(438,('Shank','小腿'),RUST)]:
        g.line(X,126,X+55,126,c,5);g.dot(X+27,126,8,c);g.t(X+70,135,t,29,c,bold=True)
    g.t(1012,y(1)-13,('Tie','持平'),24,GRAY,'end')
    g.t(572,y(1.139)-24,'1.139',31,RUST,'middle',True,True)
    g.t(572,y(.984)+47,'0.984',31,GREEN,'middle',True,True)
    g.line(1089,97,1089,800,RULE)
    for X,t in [(1204,'σ (mm)'),(1423,('Every test','四项都降')),(1665,('Highest only','最高值降'))]:
        g.t(X,144,t,26,INK,'middle',True)
    for i,q in enumerate(v):
        yy=201+87*i;g.t(1204,yy+11,lab[i],29,INK,'middle',mono=True)
        for X,key in [(1423,'pass4'),(1665,'whole')]:
            z=int(q[key]);g.rect(X-105,yy-36,210,74,PEACH if not z else GREEN if z==64 else MINT)
            g.t(X,yy+12,z,35,WHITE if z==64 else RUST if not z else GREEN,'middle',True,True)
    return g.foot(('Design B17 · 2 s · 5 Hz · four-resultant model · panel a gives the median of the less favourable contact ratio.',
      'B17 方案 · 前两秒 · 5 赫兹 · 四分量模型。左图先取两种接触中较差的比值，再取中位数。'))

def f30(zh):
    from peak21 import boundary
    from scipy.spatial import ConvexHull
    g=Plate(30,888,('One test covers an infinity of applied loads','用一次几何检验覆盖无数种载荷'),
       ('Two projections of the response hull. For the proof both bending coefficients and squared torsion are combined in a three-dimensional test.',
        '这里只画响应包络的两个投影，完整检验同时比较两个弯曲系数和扭转剪应力系数的平方。'),zh)
    g.title(24,59,'a',('Two directions of bending','两个方向的弯曲响应'))
    g.title(926,59,'b',('Bending and torsion together','同时考察弯曲和扭转'))
    g.line(891,32,891,777,RULE)
    for panel in range(2):
        x0=[114,1018][panel];x1=x0+700
        X=lambda a:x0+350+a*233
        Y=(lambda b:417-b*196)if not panel else(lambda b:692-b*935)
        for j in range(-1,2):
            g.line(X(j),140,X(j),698,DIM,2)
            g.t(X(j),737,str(j).replace('-','−'),26,GRAY,'middle',mono=True)
        for j in ([-1,0,1]if not panel else[0,.2,.4,.6]):
            g.line(x0,Y(j),x1,Y(j),RULE,1.7)
            g.t(x0-10,Y(j)+9,str(j).replace('-','−'),26,GRAY,'end',mono=True)
        g.t(x0,115,('Bending response p₂','弯曲响应 p₂') if not panel else ('Torsion response q','扭转响应 q'),27,GRAY)
        g.t(x0+350,786,('Bending response p₁','弯曲响应 p₁'),27,GRAY,'middle')
        for b,m,c in [('S15',1.,DARK),('C',1.05,GREEN)]:
            z,t,fv,n=boundary(fixed31(b,5))
            a=fv*1000.*m
            pts=np.column_stack([a[:,0],a[:,1] if not panel else a[:,2]**2])
            ku=np.arange(0,len(pts),13)
            if panel:pts=np.vstack([pts,[pts[:,0].min(),0],[pts[:,0].max(),0]])
            h=ConvexHull(pts);p=pts[h.vertices];r=p[np.r_[np.arange(0,len(p),max(len(p)//512,1)),0]]
            g.path([(X(x),Y(y))for x,y in r],c,4,'6 6'if b=='S15'else'',.89,fill='#e9eeee'if b=='S15'else'#cae4dc')
            if panel:
                for i in ku[::2]:
                    x,y=pts[i]
                    g.dot(X(x),Y(y),2.65,c)
        if not panel:
            g.line(243,405,307,405,DARK,4,'7 5')
            g.t(328,411,('S15 reference','S15 参照'),28,DARK,bold=True)
            g.line(243,459,307,459,GREEN,4)
            g.t(328,468,('C22 at ×1.05','C22 乘以 1.05'),28,GREEN,bold=True)
        else:g.t(1703,123,('q scales by 1.05²','q 按 1.05² 放大'),25,GREEN,'end',True)
    return g.foot(('Thigh · p in MPa per kN m · q in squared units · projections are explanatory. The exact checker uses three coordinates.',
        '大腿截面 · p 的单位为兆帕每千牛米，q 为该单位的平方。投影仅用于说明，程序核验全部三个坐标。'))
PALETTE=['#183e5b','#1b5167','#176678','#167c84','#319290','#59a897','#85bba4','#abcdb1','#d1dbb9','#f1e4ba',
         '#ffe1ad','#ffd098','#ffba83','#f99e70','#ee805b','#da6348','#c3483b','#a52f34','#812634','#601d30','#421829']
def mapfield(g,z,u,x,y,scale,lo,hi):
    import contourpy
    z=np.c_[z,z[:,0]];u=np.c_[u,u[:,0]]
    P=contourpy.contour_generator(x=x+scale*z.real,y=y-scale*z.imag,z=u,fill_type='OuterOffset')
    vals=np.linspace(lo,hi,len(PALETTE)+1);vals[-1]=max(hi+1,u.max()+1);vals[0]=min(lo-1.,u.min()-1.)
    for i,col in enumerate(PALETTE):
        pts,rel=P.filled(vals[i],vals[i+1])
        for p,r in zip(pts,rel):
            d=''.join('M'+' '.join(f'{X:.2f},{Y:.2f}'for X,Y in p[j:k])+'Z'for j,k in zip(r[:-1],r[1:]))
            g('<path d="'+d+'" fill="'+col+'" stroke="'+col+'" stroke-width="0.85" fill-rule="evenodd"/>')
    for row in [z[0],z[-1]]:
        g.path([(x+scale*v.real,y-scale*v.imag)for v in row],INK,1.7)
def colorbar(g,x,y,w,maximum,label):
    for i,col in enumerate(PALETTE):g.rect(x+i*w/len(PALETTE),y,w/len(PALETTE)+.5,24,col)
    for i in range(5):
        q=maximum*i/4
        g.t(x+w*i/4,y+61,f'{q:g}',26,GRAY,'middle',mono=True)
    g.t(x+w/2,y-18,label,27,GRAY,'middle')
def sample31plot():
    from shape21 import csvout
    data=[]
    for b in ('S15','C','T25','R25'):
        z,m=NewSix(b,5,.3,8192).matrices(25)
        h=np.hypot(40000*m[:,4]+90000*m[:,6],40000*m[:,5]+90000*m[:,7])
        for i in range(0,len(h),32):data.append(dict(body=b,layer=i//8192,node=i%8192,x_mm=z[i].real,y_mm=z[i].imag,shear_MPa=h[i]))
    csvout('32_side_force.csv',data)
def f31(zh):
    g=Plate(31,808,('A sideways push reverses the ranking','只加一股侧向力，排名就反过来'),
      ('Predicted shear at 40 and 90 kN in the transverse directions. Numerically shaded surfaces are distinct from the certified one-sided inequalities.',
       '对大腿截面沿两个横向方向施加 40 和 90 千牛的合力。颜色来自数值计算，单向界限来自独立的区间计算。'),zh)
    g.title(24,57,'a',('Load through the centroid (40, 90 kN)','合力通过形心（40、90 千牛）'))
    g.t(1766,55,('No applied torque, bending or axial force','不施加扭矩、弯矩或轴力'),28,GRAY,'end')
    g.line(23,88,1770,88)
    for i,(b,q)in enumerate([('S15','≤ 10.57'),('C','≥ 16.58'),('T25','≥ 19.26'),('R25','≥ 20.30')]):
        x=237+i*442;y=333;scale=1.29
        d=pick('32_side_force.csv',body=b)
        z=np.array([float(r['x_mm'])+1j*float(r['y_mm'])for r in d]).reshape(25,-1)
        h=np.array([float(r['shear_MPa'])for r in d]).reshape(25,-1)
        g.t(x,146,name(b),38,INK,'middle',True,True)
        mapfield(g,z,h,x,y,scale,0.,20.)
        point=z.ravel()[h.argmax()]
        g.dot(x+scale*point.real,y-scale*point.imag,9,WHITE,INK,3)
        g.t(x,559,q+' MPa',34,GREEN if i==0 else RUST,'middle',True)
        g.t(x,605,('Certified upper limit','已核对的上界')if i==0 else('Certified lower limit','已核对的下界'),26,GRAY,'middle')
        if i<3:g.line(x+218,122,x+218,605,DIM)
    colorbar(g,434,662,932,20.,('Shear magnitude (MPa)','剪应力大小（兆帕）'))
    return g.foot(('Thigh at ν = 0.30 · ring marks the peak on the plot grid · darkest band includes values above 20 MPa.',
                   '大腿截面 · 泊松比 0.30 · 白圈标出绘图网格上的峰值。最高色阶包含超过 20 兆帕的点。'))

def f32(zh):
    g=Plate(32,924,('Lower regional peaks in all 64 primary settings','常规范围内的 64 组都降低了分区峰值'),
      ('Each pair uses its own two-second movement. More extreme perturbations yield two adverse results and twelve incomplete pairs.',
       '每个模型都使用自己的两秒动作。加大扰动后，两个算例反转，另有十二组没有双方完整记录。'),zh)
    g.title(25,60,'a',('C22 relative to S15','C22 与 S15 的比较'))
    g.title(973,60,'b',('Do both regions improve?','两个部位都改善了吗？'))
    g.line(936,32,936,810,RULE)
    x=lambda q:136+(q-.80)/.48*719
    y=lambda q:747-(q-.72)/.38*580
    g.rect(x(.8),y(1),x(1)-x(.8),y(.72)-y(1),MINT)
    for q in [.8,.9,1.,1.1,1.2]:
        g.line(x(q),y(.72),x(q),y(1.10),RULE if q!=1 else INK,1.6 if q!=1 else 2.5)
        g.t(x(q),784,f'{q:.1f}',26,GRAY,'middle',mono=True)
    for q in [.8,.9,1.,1.1]:
        g.line(x(.8),y(q),x(1.28),y(q),RULE if q!=1 else INK,1.6 if q!=1 else 2.5)
        g.t(117,y(q)+8,f'{q:.1f}',26,GRAY,'end',mono=True)
    g.t(130,120,('Shank peak ratio','小腿峰值比'),26,GRAY)
    g.t(467,829,('Thigh peak ratio','大腿峰值比'),28,GRAY,'middle')
    data=pick('24_paired.csv',arm='N',loads='own')
    for q in data:
        if not q['thigh']:continue
        X,Y=x(float(q['thigh'])),y(float(q['shank']))
        if q['group']=='main':g.dot(X,Y,8,GREEN,WHITE,1.15,.83)
        else:
            c=RUST if q['pass4']=='0'else BLUE
            g.path([(X,Y-12),(X+12,Y),(X,Y+12),(X-12,Y),(X,Y-12)],c,2.4,fill=WHITE)
            if c==RUST:g.t(X+23,Y-12,q['case'],26,c,'start',True,True)
    g.t(283,705,('Both lower','两处都降'),27,GREEN,'middle',True)
    g.dot(1016,137,9,GREEN);g.t(1044,147,('Primary range','常规扰动'),27,INK)
    g.path([(1366,125),(1378,137),(1366,149),(1354,137),(1366,125)],BLUE,3,fill=WHITE)
    g.t(1398,147,('Wider range','加宽扰动'),27,INK)
    for idx,(key,title)in enumerate([('main',('Primary · 2 s','常规 · 2 秒')),('wide',('Wider · 2 s','加宽 · 2 秒')),('matched',('Primary · 10 s matched','常规 · 双方运动合格的 10 秒'))]):
        group=[v for v in data if (v['group']==key if idx!=2 else v['group']=='main'and v['motion_S']==v['motion_C']=='1')]
        group.sort(key=lambda u:u['case'])
        seq=[int(q['full4'if idx==2 else'pass4'])if q['two']=='1'else -1 for q in group]
        Y=235+idx*195
        g.t(1000,Y,title,29,INK,bold=True)
        g.t(1745,Y,f'{seq.count(1)} / {len(seq)}',34,GREEN,'end',True,True)
        g.dotgrid(1012,Y+38,seq,16,44,31,11)
    for x0,v,c in [(1008,('Lower','减压'),GREEN),(1223,('Higher','反转'),RUST),(1440,('Incomplete','记录不足'),'#c3c9c6')]:
        g.dot(x0,819,10,c);g.t(x0+21,828,v,25,GRAY)
    return g.foot(('Each region uses its less favourable contact ratio · only 41 of 64 primary settings qualify in both models at 10 s.',
         '每个部位均取两种接触条件下较差的比值。常规范围的 64 组中有 41 组双方都达到 10 秒运动要求。'))
def f33(zh):
    g=Plate(33,1006,('A reversal in the final stride','最后一步出现反转'),
      ('At 100 microseconds C22 has a higher late peak under disk friction. Exchanging the load histories isolates the motion change. The reversal disappears at the two finer time steps.',
       '100 微秒时 C22 的后期峰值较高。交换载荷后可分离动作的影响。两档更细的时间步下，反转都消失。'),zh)
    g.title(25,61,'a',('The last two seconds of case P32','P32 算例的最后两秒'))
    g.t(1765,59,('Thigh stress (MPa) · disk contact','大腿应力（兆帕） · 圆盘接触'),27,GRAY,'end')
    X=lambda v:135+(v-8)*790
    Y=lambda v:422-v*1.55
    for tick in (0,50,100,150,200):
        g.t(115,Y(tick)+8,tick,25,GRAY,'end',mono=True);g.line(135,Y(tick),1715,Y(tick),DIM,1.8)
    g.rect(X(9.78),Y(205),X(9.97)-X(9.78),Y(0)-Y(205),PEACH,opacity=.68)
    for b,c in [('S15',DARK),('C',RUST)]:
        v=[(float(q['t']),float(q['worse']))for q in pick('24b_clock.csv',law='disk',loads=b,shape=b)if float(q['t'])>=8]
        assert len(v)>=400
        g.path([(X(x),Y(y))for x,y in v],c,4.5)
    for u in [8.,8.5,9.,9.5,10.]:g.t(X(u),468,f'{u:.1f} s',26,GRAY,'middle',mono=True)
    for x,c,k in [(184,DARK,'S15'),(423,RUST,'C22')]:
        g.line(x,148,x+59,148,c,5);g.t(x+79,158,k,29,c,bold=True)
    g.t(1526,126,('9.90 s','9.90 秒'),28,RUST,'end',True)
    g.line(23,506,1777,506,RULE,2)
    g.title(25,575,'b',('Swap the loading history','互换载荷历程'))
    g.title(956,575,'c',('Shorten the time step','缩短积分时间步'))
    g.line(895,551,895,906,RULE)
    tab=pick('24b_summary.csv',law='disk',region='thigh')
    for x,b in [(440,'S15'),(708,'C22')]:
        g.t(x,652,(b+' loads',b+' 载荷'),27,GRAY,'middle',True)
    for i,b in enumerate(('S15','C')):
        yy=718+i*112
        g.t(45,yy+13,(name(b)+' shape',name(b)+' 截面'),30,INK,bold=True)
        for x,u in [(440,'S15'),(708,'C')]:
            val=float(tab[0][b+'_on_'+u])
            g.rect(x-126,yy-45,252,100,MINT if i else BG)
            g.t(x,yy+17,f'{val:.1f}',42,GREEN if i else INK,'middle',True,True)
    for x,k in [(1084,('Step','时间步')),(1330,'S15'),(1527,'C22'),(1703,('Δ MPa','差值'))]:
        g.t(x,652,k,27,GRAY,'middle',True)
    for i,r in enumerate(tab):
        y=716+i*77
        a=float(r['S15_on_S15']);b=float(r['C_on_C'])
        for X,v,c in [(1084,r['us']+' µs',INK),(1330,f'{a:.1f}',INK),(1527,f'{b:.1f}',INK),(1703,sign(b-a,1),GREEN if b<a else RUST)]:
            g.t(X,y,v,33,c,'middle',X>1650,True)
        g.line(967,y+22,1770,y+22,DIM)
    return g.foot(('Post hoc case · 5 ms samples above · tables use all solver steps through 10 s at each integration step size.',
                   '事后挑选的反例 · 上图每 5 毫秒显示一个样本 · 下表在各档步长上读取全部积分时刻的峰值。'))
def f34(zh):
    g=Plate(34,902,('The price of leaving a gap','为肌肉避让空间的代价'),
      ('As the required distance from the training lines increases, the best screened moment factor falls. Plotted points are search results and not optimality bounds.',
       '留给路径的距离越大，搜索找到的力矩倍率通常越低。每个点是已找到的方案，不能视为理论上限。'),zh)
    g.title(24,62,'a',('Thigh · best factor found','大腿 · 搜到的最高倍率'))
    g.title(1041,62,'b',('Shank · best factor found','小腿 · 搜到的最高倍率'))
    for ix,(j,x0,x1,caps,lo,hi,ticks)in enumerate([(5,124,888,[1.2,1.35,1.4,1.45,1.5,1.55,1.6],.68,1.11,[.7,.8,.9,1.,1.1]),(3,1130,1625,[1.2,1.35],.96,1.35,[1.,1.1,1.2,1.3])]):
        X=lambda v:x0+(v-caps[0])/(caps[-1]-caps[0])*(x1-x0)
        Y=lambda v:700-(v-lo)/(hi-lo)*556
        for s in ticks:
            g.line(x0,Y(s),x1+98,Y(s),INK if s==1 else DIM,2.6 if s==1 else 1.7)
            g.t(x0-15,Y(s)+9,f'{s:.1f}',26,GRAY,'end',mono=True)
        for k,col in zip((3,5,10,15),(GREEN,BLUE,RUST,PURPLE)):
            series=[]
            for cap in caps:
                vals=[float(z['gain'])for z in pick('30_sweep.csv',valid=1,j=j)if float(z['cap'])==cap and float(z['tube'])==k]
                series.append((X(cap),Y(max(vals))))
            g.path(series,col,5)
            for x,y in series:g.dot(x,y,8.5,col,WHITE,1.6)
            g.t(x+20,y+(1 if k==5 and not ix else 8),f'{k} mm',25,col,bold=True)
        for h in caps:g.t(X(h),745,f'{h:.2f}',26,GRAY,'middle',mono=True)
        g.t((x0+x1)/2,794,('Allowed support factor','允许的外轮廓支撑倍率'),28,GRAY,'middle')
    g.line(1011,113,1011,806,RULE)
    return g.foot(('One unit marks a tie · coloured lines label the design buffer · each dot selects the better of two valid search resolutions.',
                   '1 表示持平 · 曲线旁标注的是设计留隙 · 每点取两档参数化搜索中通过几何检查的较优者。'))

def f35(zh):
    g=Plate(35,898,('A small shift in cutoff changes the threshold result','时间滤波的截止频率会改变达标结论'),
      ('At every cutoff R25 reduces stress in both regions under both contact laws. The number under the absolute screen falls from 32 to zero as cutoff changes from 3 to 4 Hz.',
       'R25 在九种读法下都通过两部位、双接触模型的相对检验。3 赫兹换成 4 赫兹，绝对达标数却从 32 变成了 0。'),zh)
    v=pick('28_25_summary.csv',body='R25',grid='fine',source='own')
    assert len(v)==9
    g.title(24,65,'a',('Median of each setting’s highest stress (MPa)','各组最高应力的中位数（兆帕）'))
    g.title(1046,65,'b',('Count out of 32','达标数 · 共 32 组'))
    group=v[:5]
    x,y=linechart(g,118,900,143,688,70,235,[80,100,125,150,175,200,225],lambda w:str(w),
          [([float(q[key])for q in group],col)for key,col in [('median_S_MPa',DARK),('median_MPa',GREEN)]])
    g.line(117,y(100),899,y(100),RUST,3,'11 7')
    g.t(897,y(100)-15,('100 MPa screen','100 兆帕筛选线'),26,RUST,'end',True)
    for i,q in enumerate(group):g.t(x(i),740,f"{float(q['Hz']):g}",29,GRAY,'middle',mono=True)
    for X,Y,c,label in [(160,185,DARK,'S15'),(160,242,GREEN,'R25')]:
        g.line(X,Y,X+60,Y,c,5.3);g.dot(X+30,Y,8,c);g.t(X+82,Y+12,label,31,c,bold=True)
    for i,s in [(0,group[0]),(1,group[1]),(2,group[2])]:
        z=float(s['median_MPa'])
        g.t(x(i)+22,y(z)+(65 if i==1 else (62 if i==2 else 31)),f'{z:.1f}',29,GREEN,mono=True,bold=True)
    g.t(502,796,('Cutoff frequency (Hz)','截止频率（赫兹）'),28,GRAY,'middle')
    g.line(994,91,994,812,RULE,1.5)
    for X,q in [(1120,'Hz'),(1360,('Both lower','两处都降')),(1634,('Both ≤100','两处都 ≤100'))]:
        g.t(X,140,q,27,INK,'middle',True)
    for i,q in enumerate(v):
        Y=194+69*i
        g.t(1114,Y+11,('Raw','原值') if i==8 else f"{float(q['Hz']):g}",29,GRAY,'middle',mono=True)
        for X,key in [(1360,'lower'),(1634,'safe')]:
            h=int(q[key]);g.rect(X-123,Y-27,246,60,GREEN if h==32 else PEACH)
            g.t(X,Y+14,h,32,WHITE if h==32 else RUST,'middle',True,True)
    return g.foot(('R25 · 50 µs · own motions · six resultants · evenly spaced cutoff categories in panel a. Raw spikes depend on time step.',
       'R25 · 50 微秒 · 各自运动 · 六分量应力 · 左图按频率档位等距排列。原始尖峰受时间步影响。'))
def f36(zh):
    g=Plate(36,909,('One design, three ways to test it','同一个方案，三种检验'),
       ('F27 passes 31 of 32 reference-load cases, 16 after the altered body moves, and none after resolving transverse shear. A 3-D solid calculation also gives zero.',
        'F27 套用参照载荷时有 31 组达标，自己运动时剩 16 组，加入横向剪切后为 0 组。三维有限元复算也为 0。'),zh)
    g.title(24,60,'a',('F27 · both regions at or below 100 MPa in both contacts','F27 · 两个部位在两种接触下均不超过 100 兆帕'))
    g.line(23,95,1777,95,RULE)
    sets=[]
    for src in ['S15','own']:
        sets.append({q['case']:float(q['max_C'])for q in pick('27b_pairs.csv',design='F27',arm='K',loads=src)})
    sets+=[{q['case']:float(q['test'])for q in pick('29_27_cases.csv',body='F27',grid=m,loads='own',span=1100)}for m in ('six','d')]
    ids=sorted(sets[0])
    assert all(sorted(t)==ids for t in sets) and len(ids)==32
    labels=[(('Reference loads','借用参照载荷'),('Four resultants','四个载荷分量')),
            (('F27 moves','装回整身运动'),('Four resultants','四个载荷分量')),
            (('Add shear','再计横向剪切'),('Six resultants','六个载荷分量'))]
    for i,(q,(h,s))in enumerate(zip(sets,labels)):
        X=300+600*i
        if i:g.line(X-300,133,X-300,675,RULE)
        seq=[int(q[j]<=100.)for j in ids]
        g.t(X,177,h,38,INK,'middle',True);g.t(X,230,s,29,GRAY,'middle')
        g.t(X-10,412,sum(seq),204,GREEN if i<2 else RUST,'middle',False,serif=True)
        g.dotgrid(X-205,473,seq,8,58.5,44,15.5)
        g.t(X,686,('Median','中位数') [int(zh)]+'  %.2f MPa'%np.median(list(q.values())),31,INK,'middle',mono=True)
    assert not any(v<=100 for v in sets[3].values())
    g.panel(24,728,1752,80)
    g.t(900,779,('Independent 3-D solid check     0 / 32      ·      median %.2f MPa'%np.median(list(sets[3].values())),
         '独立三维有限元复算     0 / 32     ·     中位数 %.2f 兆帕'%np.median(list(sets[3].values()))),32,INK,'middle',True)
    g.three=sets
    return g.foot(('Each dot is one setting, ordered P01–P16 then Q01–Q16 · green meets the screen · 2 s · 5 Hz · 50 µs.',
      '每一点是一组场景，先排 P01 至 P16，再排 Q01 至 Q16。绿色表示达到筛选条件。前两秒 · 5 赫兹 · 50 微秒。'))

@functools.lru_cache(None)
def sample37():
    from web32 import fields
    from shape21 import csvout
    import numpy as np
    rows=[];out=[]
    for b in ('S15','F27','X31'):
        r=only('29_31_d_main_peaks.csv',body=b,case='P01',source=b,law='disk',shaft=5)
        a=fields(b,5)[0];z=a[:,:,0]+1j*a[:,:,1]
        u=np.array([float(r[k])for k in ('F','Mx','My','T','Vx','Vy')])
        v=vm_from_stress(a[:,:,2:].reshape(-1,6,6)@u).reshape(z.shape)
        for (j,k),h in np.ndenumerate(v):
            rows.append(dict(body=b,layer=j,azimuth=k,x_mm=z[j,k].real,y_mm=z[j,k].imag,vm_MPa=h,step=r['step']))
        out.append((b,r,z,v))
    csvout('32_solid_faces.csv',rows)
    return out
def f37(zh):
    g=Plate(37,858,('Different shapes put the hot spot on different rims','应力热点可以从外缘转到内缘'),
        ('Disk contact in P01. The maximum on X31 is on the inside of the shaft. Each map shows its own peak time. The same 38 kg shift produces different stress fields.','第 31 组 P01 的圆形接触模型。X31 的峰值位于内壁。每个截面使用自己的峰值时刻，后两种构型的材料转移量相同。'),zh)
    g.title(24,64,'a',('Right thigh at its own peak  ·  series 31 / P01','右大腿各自的峰值时刻  ·  第 31 组 / P01'))
    g.t(1770,62,('3-D solid  ·  mesh d','三维实体  ·  网格 d'),27,GRAY,'end')
    g.line(24,98,1775,98,RULE)
    for i,(b,r,z,v)in enumerate(sample37()):
        x=300+i*600
        if i:g.line(x-300,126,x-300,616,RULE)
        g.t(x,161,b,45,COLORS[b],'middle',True)
        g.t(x,213,'%6.2f MPa   ·   %.4f s'%(float(r['peak']),float(r['step'])*.00005),29,INK,'middle',mono=True)
        s=1.10;y=412
        mapfield(g,z,v,x,y,s,0,160)
        X=x+s*float(r['x']);Y=y-s*float(r['y_canonical'])
        g.dot(X,Y,11,'none',WHITE,7);g.dot(X,Y,11,'none',DARK,3.6)
        g.t(x,636,('Reference','参照')if i==0 else ('+38 kg to thighs','向大腿转移 38 千克'),28,GRAY,'middle',True)
    colorbar(g,410,703,980,160,('von Mises stress (MPa)','米塞斯等效应力（兆帕）'))
    return g.foot(('Disk contact · markers and labels use element values. Colors average shared nodes for display only.',
        '圆形接触模型。圆圈标记和读数采用单元值，颜色按共享节点取平均，仅用于显示。'))
def f38(zh):
    g=Plate(38,873,('Two predictions made before a new motion test','先写下两个预测，再运行全身模型'),
       ('G31 lowered both regional peaks with more than 10 mm sampled clearance in every setting. Z31 passed the 100 MPa screen in 26 by analytical calculation and 19 by solid calculation.','G31 每组都满足两部位下降及大于 10 毫米的采样净距。Z31 绝对筛选中，解析法通过 26 组，实体法通过 19 组。'),zh)
    for i,(b,goal,title,details) in enumerate([
          ('G31',24,('Both regions lower','两个部位均下降'),('Sampled gap >10 mm','采样净距 >10 毫米')),
          ('Z31',8,('All peaks ≤100 MPa','所有峰值 ≤100 兆帕'),('Sampled gap >0 mm','采样净距 >0 毫米'))]):
        x=24+900*i
        if i:g.line(x-28,24,x-28,776,RULE)
        g.title(x,65,chr(97+i),b+'   /   '+g.tr(title))
        g.t(x,121,details,30,GRAY)
        g.panel(x,167,842,125)
        g.t(x+35,247,('Prediction','事先预测'),33,GRAY)
        g.t(x+797,258,'≥ '+str(goal)+' / 32',72,DARK,'end',serif=True)
        group={q['case']:float(q['min_gap_test2'])for q in pick('31b_pairs.csv',arm='K',design=b,loads='own')}
        assert min(group.values())>(10 if not i else 0)
        for j,(m,label)in enumerate([('six',('Analytical','解析法')),('d',('3-D solid','三维实体'))]):
            y=381+196*j
            sets={q['case']:int(q['safe'if i else'lower'])for q in pick('29_31_cases.csv',body=b,span=1100,loads='own',grid=m)}
            assert group.keys()==sets.keys()
            g.t(x+14,y,label,33,DARK,bold=True)
            g.t(x+790,y+5,f'{sum(sets.values())} / 32',49,GREEN,'end',bold=True,mono=True)
            g.dotgrid(x+41,y+51,[sets[k]for k in sorted(group)],16,50.6,43,14.5)
        s=('Smallest sampled gap','最小采样净距')
        g.t(x+16,762,s,29,GRAY)
        g.t(x+789,762,f'{min(group.values()):.2f} mm',31,DARK,'end',True,True)
    return g.foot(('Two different tests · locally recorded before motion generation · 2 s · both contacts · mesh d at 1100 mm.',
       '左右两个问题的判据不同。全身计算前已在本地留档。两种足底接触 · 前两秒 · 实体网格 d，跨度 1100 毫米。'))
def f39(zh):
    g=Plate(39,928,('The cost of a lower maximum','只看最高值，会错过什么？'),
        ('X31 lowers both peaks. Z31 can pass the absolute screen more often, yet its shank gets worse in every setting. Each dot shows one setting at its less favorable contact ratio.','X31 同时改善两处。Z31 虽更常通过绝对筛选，但每组的小腿都变差。每点取该部位两种接触中较差的比值。'),zh)
    g.title(26,61,'a',('Regional change vs S15 (%)','两部位相对参照的变化（%）'))
    g.title(1060,61,'b',('What counts as a win?','用哪种标准判断？'))
    x0,x1,y0,y1=126,952,145,731
    x=lambda v:x0+(v+35)/42*(x1-x0)
    y=lambda v:y1-(v+35)/56*(y1-y0)
    g.rect(x(-35),y(0),x(0)-x(-35),y(-35)-y(0),'#e4f0ea')
    for a in [-30,-20,-10,0]:
        g.line(x(a),y0,x(a),y1,DARK if not a else RULE,2)
        g.t(x(a),y1+45,str(a).replace('-','−'),28,GRAY,'middle',mono=True)
    for a in [-30,-20,-10,0,10,20]:
        g.line(x0,y(a),x1,y(a),DARK if not a else RULE,2)
        g.t(x0-16,y(a)+7,str(a).replace('-','−'),28,GRAY,'end',mono=True)
    g.t(x0,116,('Shank ↑','小腿 ↑'),28,GRAY,bold=True)
    g.t(x1,829,('Thigh →','大腿 →'),28,GRAY,'end',True)
    g.t(x(-34),y(-32),('Both lower','两处均降'),28,GREEN,bold=True)
    g.t(1074,146,('Design','构型'),28,GRAY,bold=True)
    g.t(1402,146,('Both lower','两处均降'),28,GRAY,'middle',True)
    g.t(1660,146,('≤100 MPa','≤100 兆帕'),28,GRAY,'middle',True)
    for i,(b,tx,ty) in enumerate([('F27',-9,12),('H30',-13,-14.5),('G31',-12,-29),('X31',-23,-11),('Z31',-34,12)]):
        data=pick('29_31_cases.csv',body=b,span=1100,grid='d',loads='own')
        ink=COLORS[b] if b!='F27' else '#966225'
        for q in data:
            h=(float(q['thigh'])-1)*100;v=(float(q['shank'])-1)*100
            assert -35<h<7 and -35<v<21
            g.dot(x(h),y(v),6.8,ink,WHITE,1.2)
        g.t(x(tx),y(ty),b,30,ink,bold=True)
        yy=233+94*i
        g.line(1068,yy-52,1766,yy-52,RULE)
        g.t(1074,yy+12,b,35,ink,bold=True)
        for X,k in [(1402,'lower'),(1660,'safe')]:
            g.t(X,yy+12,f"{sum(int(q[k])for q in data)} / 32",32,DARK,'middle',True,True)
    g.panel(1061,684,710,134)
    g.t(1090,740,('Z31 reduces the larger peak in 32,','Z31 在 32 组里都降低了全局最高值，'),30,INK,bold=True)
    g.t(1090,788,('but raises the shank peak in all 32.','小腿峰值却在 32 组里全部上升。'),30,RUST,bold=True)
    return g.foot(('Series 31 · own loads · 3-D solid · worse of two contact ratios per region · shaded quadrant means both improve.',
       '第 31 组 · 各自载荷 · 三维实体 · 各部位取两种接触下较差的比值。浅色区表示两个部位均有改善。'))

def f40(zh):
    g=Plate(40,914,('Adding the same load can have opposite effects','补回同一组力，却产生相反效果'),
       ('F27 rises and X31 falls. A scalar diagnostic in series 31 and within-setting changes on 64 new motions per shape in series 33.','补回横向力后 F27 上升，X31 下降。左图为第 31 组诊断，右图为第 33 组各自 64 个新场景的配对变化。'),zh)
    g.title(20,65,'a',('Vary the transverse force','改变横向力倍率'))
    g.title(1018,65,'b',('Restore the recorded force','补回原始横向力'))
    g.t(22,126,('Median maximum (MPa)  /  series 31','总峰值中位数（兆帕） /  第 31 组'),28,GRAY)
    g.t(1020,126,('Paired change (MPa)  /  series 33','配对变化（兆帕） /  第 33 组'),28,GRAY)
    g.line(977,106,977,793,RULE)
    bodies=['F27','X31'];values=[]
    for b in bodies:
        dd=pick('35_curves.csv',study=31,source=b,body=b)
        assert len(dd)==13
        values.append(([float(q['median'])for q in dd],COLORS[b]))
    x,y=linechart(g,112,906,197,666,96,132,[100,105,110,115,120,125,130],lambda v:str(v),values)
    for i in [4,8]:
        g.line(x(i),186,x(i),677,GRAY,1.8,'8 8')
        for v,c in values:g.dot(x(i),y(v[i]),12,c,WHITE,3)
    for i in range(0,13,2):
        g.t(x(i),719,('%g'%(-1+i*.25)).replace('-','−'),28,GRAY,'middle',mono=True)
    g.t(511,782,('Fraction of recorded transverse load','相对记录横向力的倍率'),29,INK,'middle')
    g.t(x(4),174,('Off','移除'),27,GRAY,'middle',True);g.t(x(8),174,('Recorded','原值'),27,GRAY,'middle',True)
    g.t(155,253,'X31',32,BLUE,bold=True);g.t(151,526,'F27',32,RUST,bold=True)
    X=lambda v:1070+660*(v+12)/30
    for u in [-10,-5,0,5,10,15]:
        g.line(X(u),198,X(u),665,DARK if u==0 else RULE,2.5 if not u else 1.5)
        g.t(X(u),718,str(u).replace('-','−'),27,GRAY,'middle',mono=True)
    for i,b in enumerate(bodies):
        vv=sorted(pick('35_cases.csv',study=33,source=b,body=b),key=lambda r:r['case'])
        assert len(vv)==64
        v=median(vv,'change');ink=COLORS[b];y0=279+i*245
        g.t(1039,y0-44,b,32,ink,bold=True)
        g.panel(1460,y0-78,299,50,WHITE)
        g.t(1745,y0-44,f'{v:+.2f} MPa'.replace('-','−'),35,ink,'end',True,True)
        for k,r in enumerate(vv):
            g.dot(X(float(r['change'])),y0+120*k/63,5.6,ink,WHITE,.7)
        g.line(X(0),y0+62,X(v),y0+62,ink,4)
        g.dot(X(v),y0+62,10,ink,WHITE,2.3)
        g.t(X(-.8 if i==0 else .8),y0+71,('64 / 64 ↑'if i==0 else '64 / 64 ↓'),27,ink,'end'if not i else'start',True)
    g.t(1391,782,('Recorded minus off','原值减去移除后的峰值'),29,INK,'middle')
    return g.foot(('3-D solid · 5 Hz · first 2 s · own loads · only multiplier 1 is recorded motion. Lines join sampled medians.',
       '三维实体 · 5 赫兹 · 前两秒 · 各自载荷 · 仅倍率 1 对应原始载荷。折线连接抽样的中位数。'))
def f41(zh):
    g=Plate(41,856,('A whole range of directions','把一个方向推广到一段角度'),
        ('The origin and two extreme actions enclose the sector of possible attenuated loads. Every tested setting passes both sign checks through 30 degrees.','原点和两个边界力向量组成的三角形覆盖衰减后的整个扇形。在 30 度范围内，每个受测场景都通过两项符号检查。'),zh)
    g.title(24,65,'a',('Two tests cover the sector','两个端点覆盖扇形'))
    g.title(921,65,'b',('Smallest X31 margin (MPa)','X31 最小余量（兆帕）'))
    X=120;Y=413;R=520;h=np.pi/6
    plus=Y-R*np.tan(h);minus=Y+R*np.tan(h)
    g(f'<path d="M{X} {Y}L{X+R} {plus}V{minus}Z" fill="#f5e1cf" stroke="{RUST}" stroke-width="3"/>')
    arc=np.linspace(-h,h,121);p=[(X+R*np.cos(q),Y+R*np.sin(q))for q in arc]
    g('<path d="M%d %dL'%(X,Y)+' '.join(f'{x:.2f} {y:.2f}'for x,y in p)+'Z" fill="#c4e6de"/>')
    g.path(p,GREEN,4);g.line(X-48,Y,X+R+144,Y,DARK,2.5)
    g.line(X,Y,X+R,plus,RUST,3);g.line(X,Y,X+R,minus,RUST,3)
    for yy,sign in [(plus,'+'),(minus,'−')]:
        g.dot(X+R,yy,10,RUST,WHITE,2)
        g.t(X+R+24,yy+9,'V'+sign,31,RUST,bold=True)
    g.t(X-5,Y+43,'0',31,DARK,'middle',mono=True)
    g.dot(X+R,Y,10,GREEN,WHITE,2);g.t(X+R+25,Y-14,'V',34,GREEN,bold=True)
    g.t(403,377,'+30°',36,GREEN,'middle',True)
    g.t(403,475,'−30°',36,GREEN,'middle',True)
    g.t(129,191,('Direction varies.','方向可变'),29,GRAY,bold=True)
    g.t(129,231,('Magnitude ≤ original.','大小不超过原值'),28,GRAY)
    g.line(856,118,856,733,RULE)
    vals=[]
    for study,col in [(31,BLUE),(33,GREEN)]:
        q=pick('36_summary.csv',study=study,grid='d')
        assert len(q)==7 and all(r['both']==r['count'] for r in q)
        vals.append(([float(r['min_slack'])for r in q],col))
    x,y=linechart(g,1004,1710,168,624,0,8,[0,2,4,6,8],lambda a:str(a),vals)
    for i in range(7):g.t(x(i),673,str(i*5)+'°',27,GRAY,'middle',mono=True)
    for i,(a,c)in enumerate(vals):
        g.t(1410+261*i,133,('Series '+str(31+2*i),'第 '+str(31+2*i)+' 组'),28,c,'end',True)
    g.t(1350,736,('Maximum angular deviation','角度偏离上限'),28,INK,'middle')
    return g.foot(('Cone tests at 5° intervals · d mesh · positive margin suffices for X31. F27 uses a separate derivative sign.',
        '每隔 5 度检验一次 · 网格 d · X31 余量为正就足够。F27 单独检查方向导数的符号。'))

def f42(zh):
    g=Plate(42,816,('Resolution and a delicate threshold','网格密度与一条敏感的筛选线'),
      ('The absolute count in series 31 varies with mesh. The small-amplitude stress sign in series 33 is also sensitive to resolution.','第 31 组绝对达标数随网格变化。第 33 组中，横向力很小时应力变化的符号也受分辨率影响。'),zh)
    g.title(26,62,'a',('At or below 100 MPa','不超过 100 兆帕'))
    g.title(940,62,'b',('F27 · count with a higher peak','F27 · 峰值上升的场景数'))
    g.t(26,117,('Series 31   /   out of 32','第 31 组   /   共 32 组'),29,GRAY)
    g.t(940,117,('Series 33   /   out of 64','第 33 组   /   共 64 组'),29,GRAY)
    g.line(887,146,887,695,RULE)
    values=[]
    for body in ['X31','Z31']:
        s=[int(only('29_31_summary.csv',body=body,grid=k,span=1100,loads='own')['safe'])for k in 'abcd']
        s+=[int(only('34_summary.csv',study=31,body=body,grid=k,window=2)['safe'])for k in 'ef']
        values.append((s,COLORS[body]))
    x,y=linechart(g,97,788,183,603,0,26,[0,5,10,15,20,25],lambda n:str(n),values,False)
    for i,(seq,col)in enumerate(values):
        for j,v in enumerate(seq):
            if j==0 and i:continue
            g.dot(x(j),y(v),10,col,WHITE,2)
            g.t(x(j),(y(v)-32 if j==0 else y(v)-19 if i else y(v)+43),str(v),29,col,'middle',True,True)
        g.t(112+143*i,184,['X31','Z31'][i],30,col,bold=True)
    for i,v in enumerate('abcdef'):g.t(x(i),654,v,29,GRAY,'middle',mono=True)
    g.t(427,711,('Mesh family','网格编号'),28,GRAY,'middle')
    for i,a in enumerate([1,5,10,50,100]):
        g.t(967,263+82*i,str(a)+'%',30,GRAY,mono=True)
    for k,j in enumerate('def'):
        rec=only('37_summary.csv',study=33,grid=j)
        g.t(1221+207*k,187,j,31,GRAY,'middle',True,True)
        for i,a in enumerate([1,5,10,50,100]):
            v=int(rec['up_'+str(a)]);c=GREEN if v==64 else BG
            g.panel(1121+207*k,217+82*i,199,77,c)
            g.t(1221+207*k,267+82*i,str(v),35,WHITE if v==64 else DARK,'middle',True,True)
    g.t(1366,710,('Fraction of recorded transverse force','相对原始横向力的倍率'),28,GRAY,'middle')
    return g.foot(('Same 1100 mm span and 5 Hz cutoff. The right panel compares with zero transverse force on the same mesh.',
         '跨度统一为 1100 毫米，截止频率 5 赫兹。右图在同一网格上，和移除横向力的结果比较。'))
def f43(zh):
    g=Plate(43,849,('A new cohort, with three endpoints','同一批新场景，三种不同的检验'),
        ('X31 improved all four cells in all 64 settings. Twenty-five also met the threshold with a positive sampled clearance.','X31 在 64 组中均改善四项峰值，其中 25 组也达到筛选线并保持采样路径正净距。'),zh)
    g.title(26,60,'a',('What survived in 64 new settings?','新一批 64 个场景中，哪些结论保留了？'))
    g.line(23,94,1773,94,RULE)
    for i,(key,label)in enumerate([('global',('Lower maximum','总峰值降低')),('lower',('All four lower','四项全部降低')),('joint',('Joint screen','联合达标'))]):
        x=281+i*520
        g.t(x+215,169,label,33,DARK,'middle',True)
        for j,b in enumerate(['F27','G31','X31','Z31']):
            data=sorted(pick('33_cases.csv',arm='K',loads='own',body=b,hz=5,window=2),key=lambda q:q['case'])
            assert len(data)==64
            ans=[int(float(q['whole'])<1.)if key=='global'else int(q[key])for q in data]
            yy=221+j*131
            if not i:
                if b=='X31':g.panel(15,yy-29,1752,128,'#e1efea')
                g.t(37,yy+56,b,46,COLORS[b],bold=True)
            g.dotgrid(x-4,yy,ans,16,20,24,7.9)
            g.t(x+447,yy+53,str(sum(ans)),52,GREEN if sum(ans)else GRAY,'end',True,True)
    g.t(28,757,('Joint screen = all four lower, all ≤100 MPa and positive sampled crossing gap.','联合达标要求四项峰值均降低且不超过 100 兆帕，肌路采样净距为正。'),29,DARK,bold=True)
    return g.foot(('Series 33 · own loads · 2 s · 5 Hz · paired d mesh · each panel reads P01–P32, Q01–Q32.',
            '第 33 组 · 各自载荷 · 前两秒 · 5 赫兹 · 网格 d · 每个面板依次排列 P01 至 P32、Q01 至 Q32。'))
def f44(zh):
    g=Plate(44,844,('What happened after two seconds?','把观察时间延长到十秒'),
       ('Among 25 early passes, 13 settings lacked a matched qualified motion, 8 lost the joint result, and 4 retained it.','25 个早期达标场景中，13 个缺失完整合格配对，8 个失去联合达标，4 个保留。'),zh)
    g.title(19,62,'a',('X31  /  first two seconds','X31  /  前两秒'))
    g.title(981,62,'b',('Follow the 25 early passes','追踪早期达标的 25 组'))
    v=sorted(pick('33_transition.csv',body='X31'),key=lambda r:r['case']);assert len(v)==64
    colors={'retained':GREEN,'unmatched':GRAY,'lost':RUST,'miss2':'#d9dfdc'}
    for i,r in enumerate(v):
        x=79+(i%8)*59;y=187+(i//8)*59
        g.dot(x,y,23,GREEN if r['joint2']=='1'else'#e3e8e5')
        g.t(x,y+6,r['case'],16,WHITE if r['joint2']=='1'else GRAY,'middle',True,True)
    g.t(565,315,'25',139,GREEN,bold=False,serif=True)
    g.t(565,370,('of 64 passed','组达标，共 64 组'),31,INK,bold=True)
    g.t(565,492,'39',82,GRAY,serif=True)
    g.t(565,540,('did not pass','组未达标'),28,GRAY)
    g.line(891,130,891,694,RULE)
    for j,(k,lab,lab2)in enumerate([('unmatched',('Unmatched','无法完整配对'),('Motion criteria failed','运动条件不齐')),
                   ('lost',('Lost the pass','后段不再达标'),('Both runs qualified','双方动作均合格')),
                   ('retained',('Retained','仍达标'),('All tests held','所有条件保持'))]):
        d=[q for q in v if q['transition']==k];y=155+j*183
        g.t(1013,y+82,len(d),82,colors[k],bold=True,mono=True)
        g.t(1165,y+45,lab,32,DARK,bold=True);g.t(1165,y+89,lab2,27,GRAY)
        for i,r in enumerate(d):
            x=1502+i%5*53;yy=y+16+(i//5)*47
            g.dot(x,yy,21,colors[k])
            g.t(x,yy+6,r['case'],16,WHITE,'middle',True,True)
        if j<2:g.line(995,y+151,1756,y+151,RULE)
    g.panel(22,676,1756,84)
    g.t(899,729,('Ten seconds     ·     39 matched     ·     32 improved all four     ·     4 met the joint screen',
       '十秒时     ·     39 组可比     ·     32 组四项全部改善     ·     4 组联合达标'),32,INK,'middle',True)
    return g.foot(('Series 33 · mesh d · both contact laws must qualify for both shapes. Missing comparisons do not count as passes.',
           '第 33 组 · 网格 d · 两种构型在两种足底接触下都须满足运动检验。缺失配对不计为达标。'))
def f45(zh):
    g=Plate(45,810,('Two decisions that change a count','两个选项都能改变过线数'),
      ('At the same cutoff and threshold, all 64 improve relatively. Absolute pass counts depend strongly on both assumptions.','前两秒的 64 组在四种带宽下都通过相对改善。绝对达标数随两项设定显著变动。'),zh)
    g.title(23,63,'a',('X31  /  joint passes out of 64 at two seconds','X31  /  前两秒联合达标数，共 64 组'))
    g.t(23,132,('Cutoff','截止频率'),28,GRAY,bold=True)
    for j,u in enumerate([95,98,99,100,101,102,105]):g.t(365+210*j,133,f'{u}',33,DARK,'middle',True,True)
    for i,h in enumerate([4,5,6,10]):
        data=only('33_summary.csv',arm='K',loads='own',body='X31',hz=h,window=2)
        assert data['lower']=='64'
        y=179+114*i
        g.t(29,y+65,str(h)+' Hz',36,INK,bold=True,mono=True)
        for j,k in enumerate([95,98,99,100,101,102,105]):
            x=365+210*j;v=int(data['joint_'+str(k)])
            a=np.array([240,242,234]);b=np.array([2,100,91])
            color='#'+''.join('%02x'%int(q)for q in a+(b-a)*v/64)
            g.panel(x-102,y,204,105,color)
            g.t(x,y+71,str(v),47,WHITE if v>36 else DARK,'middle',True,True)
            if h==5 and k==100:g.rect(x-101,y,202,105,'none',1.,RUST,6)
    g.t(975,682,('Stress screen (MPa)  ·  outline marks the prespecified comparison','应力筛选线（兆帕）  ·  方框为事先指定的组合'),31,DARK,'middle',True)
    return g.foot(('Series 33 · mesh d · all 64 settings lower all four regional peaks in every row. Thresholds are model choices.',
       '第 33 组 · 网格 d · 每一行均有 64 组四项峰值同时下降。各列的应力筛选线均为建模选择。'))

def f46(zh):
    g=Plate(46,790,('Does the reduction require twist?','减压是否依赖扭矩？'),('Torque is removed before switching the transverse forces on and off. All 128 changes become positive.','先移除扭矩，再开关横向力，128 个变化量全部变为正。'),zh)
    for i,(x0,key,title,left,right,step,unit)in enumerate([
     (108,'delta',('Recorded torque','原始扭矩'),-16,20,4,1),(1020,'zero_T_change',('Torque set to zero','扭矩归零'),0,18,3,1000)]):
        g.title(x0-71,68,'ab'[i],title)
        g.t(x0-71,117,('Change in peak stress   /   '+('MPa' if not i else 'kPa'),'峰值应力变化   /   '+('兆帕'if not i else'千帕')),27,GRAY)
        X=lambda z:x0+692*(z-left)/(right-left)
        for t in range(left,right+1,step):
            g.line(X(t),188,X(t),598,GRAY if t==0 else RULE,3 if t==0 else 1.4)
            g.t(X(t),637,str(t),26,GRAY,'middle',mono=True)
        for j,b in enumerate(('F27','X31')):
            r=pick('39_cases.csv',window=2,body=b);a=sorted(float(q[key])*unit for q in r);m=np.median(a)
            y=276+j*207
            col=RUST if b=='F27'else GREEN
            g.t(x0,y-58,b,31,col,bold=True)
            g.t(x0+694,y-58,('median  ','中位数  ')[zh]+f'{m:+.2f}',31,col,'end',True,True)
            g.line(X(a[0]),y,X(a[-1]),y,col,3)
            for k,v in enumerate(a):
                pos=np.clip(v,left,right);g.dot(X(pos),y+((k*19)%29-14)*2.7,5.5,col)
            g.dot(X(m),y,12,WHITE,col,5)
            assert a[0]>=left and a[-1]<=right,(a[0],a[-1])
        g.t(x0+341,695,('64 settings per design','每个构型 64 个场景'),26,GRAY,'middle')
    return g.foot(('Different units. Each dot compares the peak with and without transverse force in the same motion. Open circles are medians.',
       '左右单位不同。每点表示同一运动加入横向力前后的峰值差，空心圆为中位数。'))
def f47(zh):
    g=Plate(47,858,('How far apart are the two shapes?','两套截面差了多远？'),('Their outer boundaries are less than 4.8 mm apart in symmetric Hausdorff distance. The inner boundaries are within 6.2 mm.','外边界的双向豪斯多夫距离小于 4.8 毫米，内边界小于 6.2 毫米。'),zh)
    g.title(27,61,'a',('Thigh at model scale','大腿截面等比例叠合'))
    g.title(876,61,'b',('Nearest boundary distance','到另一条边界的最近距离'))
    g.t(27,117,('One axis system   /   same material area','共用坐标系，相同材料面积'),27,GRAY)
    for j,(b,col)in enumerate([('F27',RUST),('X31',GREEN)]):
        g.line(503+158*j,111,549+158*j,111,col,6)
        g.t(557+158*j,120,b,27,col,bold=True)
    for i,rim in enumerate(('outer','inner')):
        R=pick('41_shape.csv',rim=rim)
        for b,col in [('F',RUST),('X',GREEN)]:
            z=[(398+1.86*float(r['x_'+b]),449-1.86*float(r['y_'+b]))for r in R]
            g.path(z+[z[0]],col,3.6)
        y0=369+i*339
        g.t(875,y0-181,[('Outer rim','外边界'),('Inner rim','内边界')][i],31,INK,bold=True)
        g.t(1766,y0-181,['4.59 – 4.79 mm','6.14 – 6.20 mm'][i],29,GREEN,'end',True,True)
        a=[float(r['dist_F'])for r in R]
        X=lambda u:951+812*u/len(a);Y=lambda v:y0-v*23.3
        for t in range(0,7,2):
            g.line(X(0),Y(t),X(len(a)),Y(t),RULE)
            g.t(926,Y(t)+9,t,23,GRAY,'end',mono=True)
        g.path([(X(j),Y(v))for j,v in enumerate(a)],GREEN,3.8)
        g.dot(X(np.argmax(a)),Y(max(a)),7.4,GREEN)
        g.t(1350,y0+42,('Position around the F27 rim','沿 F27 周边的位置'),25,GRAY,'middle')
    g.line(46,743,139,743,INK,5);g.t(153,752,'50 mm',25,GRAY,mono=True)
    return g.foot(('Lines show the F27-to-X31 distance in mm. Intervals bound the symmetric maximum using both directions and a sampling allowance.',
       '曲线为 F27 到 X31 的单向最近距离，单位为毫米。区间同时包含双向最大值及抽样误差。'))
def f48(zh):
    g=Plate(48,852,('Peak relief is local','减压集中在局部'),('On the same thigh loads X31 reduces the largest point stress in every case, yet raises the maximum whole-face RMS in every case.','大腿载荷相同时，X31 每组都降低单点最高应力，也每组都提高全截面均方根应力的最大值。'),zh)
    for i,(key,title,low,hi,tick)in enumerate([
        ('point',('Hottest point','最热的单点'),-12.,16.,4.),
        ('rms',('Whole section   /   RMS','整个截面   /   均方根'),0.,.6,.1)]):
        x0=128+900*i;y0=695
        g.title(x0-96,66,'ab'[i],title)
        g.t(x0-96,122,('Change when side force is restored  /  MPa','补回横向力后峰值应力变化  /  兆帕'),27,GRAY)
        RR=pick('41_cases.csv',mesh='d',kind=key)
        Y=lambda u:y0-(u-low)*492/(hi-low)
        for u in np.arange(low,hi+tick*.2,tick):
            if abs(u)<1.e-8:u=0.
            g.line(x0,Y(u),x0+708,Y(u),GRAY if u==0 else RULE,2.7 if u==0 else 1.5)
            g.t(x0-23,Y(u)+10,str(int(u))if not i else f'{u:.1f}',27,GRAY,'end',mono=True)
        for j,b in enumerate(['F27','X31']):
            color=GREEN if b=='X31'else RUST
            column=x0+170+355*j;values=[float(q[b+'_delta'])for q in RR]
            assert max(values)<hi and min(values)>low
            for k,v in enumerate(values):
                g.dot(column+((k*13)%64-32)*3.95,Y(v),5.8,color)
            m=np.median(values);g.line(column-136,Y(m),column+136,Y(m),DARK,3)
            g.t(column,176,f'{m:+.2f}',33,color,'middle',True,True)
            g.t(column,754,b,32,color,'middle',bold=True)
    return g.foot(('Common S15 motion   /   thigh only   /   64 settings   /   2 s   /   5 Hz   /   mesh d. Lines are medians. Vertical scales differ.',
       '共用 S15 载荷，只测大腿。64 组，前两秒，5 赫兹，网格 d。黑线为中位数。左右纵轴不同。'))
def f49(zh):
    g=Plate(49,706,('Averaging along the wall','沿壁厚平均之后'),('The two opposite changes return at some intermediate widths. Grids d, e and f agree on the counts.','相反响应在若干中间宽度重新出现，三套网格计数一致。'),zh)
    g.t(32,64,('How often does F27 rise while X31 falls?','多少组同时出现 F27 升高、X31 降低？'),37,INK,bold=True)
    g.t(32,117,('Full wall depth, varying fractions of thigh material area · 64 common histories','穿透全壁厚，改变大腿材料面积占比 · 64 组共同载荷'),28,GRAY)
    r=pick('42_summary.csv',mesh='d');vs=[int(q['opposite'])for q in r]
    assert all([int(q['opposite'])for q in pick('42_summary.csv',mesh=m)]==vs for m in 'ef')
    X=lambda k:131+k*128;Y=lambda v:479-18.5*v
    for t in [0,4,8,12,16]:
        g.line(76,Y(t),1730,Y(t),RULE,1.6)
        g.t(55,Y(t)+8,t,24,GRAY,'end',mono=True)
    for i,(rec,q)in enumerate(zip(r,vs)):
        color=GREEN if q else GRAY
        if q:g.panel(X(i)-36,Y(q),72,479-Y(q),color)
        g.t(X(i),Y(q)-17,str(q),29,color,'middle',True,True)
        g.t(X(i),537,f"{float(rec['fraction128'])*100/128:.2f}".rstrip('0').rstrip('.'),26,GRAY,'middle',mono=True)
    g.t(892,608,('Material area in each window  /  %   ·   evenly spaced categories','每个窗覆盖的材料面积占比  /  %   ·   横轴按类别等距排列'),28,GRAY,'middle')
    return g.foot(('Each strip follows the entire wall thickness. Even the first bar is a spatial average. Peak at a point, for comparison, gave 64 of 64.',
       '每个条带都贯穿整层壁厚。最窄一格也已做空间平均。作为参考，单点读数得到 64 / 64。'))

def f50(zh):
    g=Plate(50,855,('The drive challenge','换套指令还能重复吗？'),('Each command uses the same 32 fresh settings. Two separate comparisons are tested. V also changes the initial state.','每套指令施加给同样的 32 组新场景，分别检验两个比较。V 同时更换了初始条件。'),zh)
    g.title(24,66,'a',('Opposite force effects','横向力改变，响应一升一降'))
    g.title(928,66,'b',('Lower in four cells + clear path','四项峰值降低且路径留空'))
    g.t(24,122,('F27 versus X31   /   first 2 s','F27 对 X31   /   前两秒'),28,GRAY)
    g.t(928,122,('X31 versus S15   /   first 2 s','X31 对 S15   /   前两秒'),28,GRAY)
    for j,key in enumerate(('both_signs','lower_clear')):
        x=38+j*906
        for i,k in enumerate('KSRV'):
            q=sorted(pick('40_cases.csv',window=2,arm=k),key=lambda a:a['case'])
            assert len(q)==32
            y=226+123*i
            g.t(x,y+22,['S4','S4 + 23','S4 + 104','S5'][i],30,INK,bold=True,mono=True)
            observed='FX_observed'if not j else'SX_observed'
            g.dotgrid(x+214,y,[int(r[key])if int(r[observed])else -1 for r in q],16,31,33,11)
            n=sum(int(r[key])for r in q)
            g.t(x+815,y+24,str(n)+' / 32',29,INK,'end',True,True)
    for i,(label,c)in enumerate([(('Met condition','达到标准'),GREEN),(('Missed','未达到'),'#cc4e29'),(('No pair','缺少配对'),'#c3c9c6')]):
        g.dot(46+i*360,737,11,c)
        g.t(71+i*360,748,label,28,INK)
    return g.foot(('32 settings per row. Columns within each row follow P01–P16 then Q01–Q16. A setting can recur in both panels.',
    '每行 32 组。同行上排为 P01 至 P16，下排为 Q01 至 Q16。左右面板使用相同场景。'))

def f51(zh):
    g=Plate(51,823,('Following the peak down the leg','沿着后肢追踪峰值'),('The thigh still benefits on S5. The shank carries the highest measured stress for X31 under S5 in every setting.','在 S5 下大腿仍然受益。X31 的最高值却在每组中都落到了小腿。'),zh)
    for i,arm in enumerate('KV'):
        x=116+i*895
        g.title(x-92,66,'ab'[i],('S4   /   '+['thigh controls','shank controls'][0],'S4   /   峰值在大腿')if not i else('S5   /   shank controls','S5   /   峰值在小腿'))
        g.t(x-92,122,('X31  /  higher of the two contacts, MPa','X31  /  取两种接触中较高的读数，兆帕'),28,GRAY)
        group=pick('45_cases.csv',arm=arm,source='own',body='X31')
        assert len(group)==32
        Y=lambda v:677-(v-50)*2.98
        for t in (50,75,100,125,150,175,200):
            g.line(x,Y(t),x+701,Y(t),RULE)
            g.t(x-16,Y(t)+9,t,26,GRAY,'end',mono=True)
        xx=x+129;xt=xx+435
        for q in group:
            a,b=[float(q[f+'_peak'])for f in ['thigh','shank']]
            assert 50<a<=200 and 50<b<=200
            g.line(xx,Y(a),xt,Y(b),'#93b9b4'if not i else'#d8b6a6',2)
        for u,key,color,label in [(xx,'thigh_peak',GREEN,('Thigh','大腿')),(xt,'shank_peak',RUST,('Shank','小腿'))]:
            for q in group:g.dot(u,Y(float(q[key])),5.3,color)
            m=median(group,key)
            g.t(u,185,f'{m:.1f}',33,color,'middle',True,True)
            g.line(u-32,Y(m),u+32,Y(m),DARK,4)
            g.t(u,731,label,30,color,'middle',bold=True)
    return g.foot(('One line per setting. Values above each column are medians. Own motion, two seconds, 5 Hz. Drive and initial state change together.',
          '每条线代表一个场景。上方标注中位数。各自运动，前两秒，5 赫兹。动作指令和初始状态同时改变。'))

def f52(zh):
    g=Plate(52,789,('Demand improvement in both gaits','要求两种步态同时改善'),('Each marker is a fresh setting. Both regions, contact laws and commands count, with sampled muscle clearance on the candidate.','每一点对应一个新场景。同时比较两处骨干、两种接触与两套指令，另要求候选肌路留空。'),zh)
    g.t(28,68,('Four comparisons per gait. Eight to pass together.','每套步态比较四项，两套共八项。'),39,INK,bold=True)
    g.t(28,119,('2 s   /   own histories   /   reference S15   /   32 paired settings','两秒   /   各自运动   /   参照 S15   /   32 组配对场景'),29,GRAY)
    for j,b in enumerate(('X31','R25')):
        x=35+895*j
        g.t(x,218,b,44,BLUE if j==0 else GREEN,bold=True)
        g.line(x,246,x+825,246,RULE)
        q=sorted(pick('47_both.csv',body=b),key=lambda z:z['case']);assert len(q)==32
        for k,(key,title)in enumerate([('K','S4'),('V','S5'),('both',('Both','均过'))]):
            y=313+141*k
            g.t(x,y+28,title,30,INK,bold=True)
            ok=[int(r[key])for r in q]
            g.dotgrid(x+148,y,ok,16,33,34,12)
            g.t(x+798,y+31,f'{sum(ok):2d} / 32',33,GREEN if sum(ok)>16 else RUST,'end',True,True)
        a=sum(int(r['both_screen'])for r in q)
        g.t(x,695,('Also below 100 MPa','另加 100 兆帕线'),27,GRAY)
        g.t(x+798,695,str(a)+' / 32',29,INK,'end',True,True)
    return g.foot(('Green includes a positive candidate path gap. The 100 MPa line is imposed only on the last row. Settings are paired across designs.',
        '绿色需满足候选的抽样肌路间隙为正。只在最后一行叠加 100 兆帕门槛。构型之间逐组配对。'))

def f53(zh):
    g=Plate(53,904,('More traction changes the choice','抓地力改变构型选择'),('Where two gait-weighted scores tie. Each row links two model runs that differ only in the ground traction parameter.','两套步态的加权分数何时相等？每行只改变地面抓力参数。'),zh)
    for idx,n in enumerate([47,48]):
        xx=108+idx*895
        g.title(xx-80,57,'ab'[idx],(('Exploratory   /   +0.15','探索   /   增加 0.15'),('New pairs   /   +0.10','新配对   /   增加 0.10'))[idx])
        g.t(xx-80,112,('Weight on S5 at the tie, %','两者分数相等时的 S5 权重，%'),28,GRAY)
        q=pick(str(n)+'_traction.csv')
        assert len(q)==16
        X=lambda x:xx+724*(x-.2)/.7
        for j in range(2,10):
            z=X(j*.1);g.line(z,168,z,763,DARK if j==5 else RULE,2 if j==5 else 1.5)
            g.t(z,154,str(10*j),24,DARK if j==5 else GRAY,'middle',j==5,True)
        for j,r in enumerate(q):
            u=185+j*37
            g.t(xx-31,u+8,'%02d'%(j+1),22,GRAY,'end',False,True)
            if not r['P_w']or not r['Q_w']:
                g.t(xx+32,u+8,('No crossing','无交点'),23,GRAY);continue
            a,b=map(float,(r['P_w'],r['Q_w']))
            assert .20<=a<=.90 and .20<=b<=.90
            g.line(X(a),u,X(b),u,'#8eaba7',5)
            g.dot(X(a),u,10,BLUE);g.dot(X(b),u,10,RUST)
        g.dot(xx,812,10,BLUE);g.t(xx+22,821,('Lower grip','较低抓力'),28,BLUE)
        g.dot(xx+358,812,10,RUST);g.t(xx+380,821,('Higher grip','较高抓力'),28,RUST)
    return g.foot(('Below the tie weight X31 has the lower score, above it R25 does. Vertical line at equal weighting. Sixteen pairs per panel, eight blocks.',
     '低于交点权重时 X31 的分数较低，高于它时 R25 较低。竖线为两者等权。每个面板含 8 个区组、16 对。'))

def run(ids,zh=False,final=True):
    if 28 in ids and not (RAW/'32_paths_plot.csv').exists():makecloud()
    for no in ids:
        if no==31:sample31plot()
    if zh:
        for no in ids:
            g=globals()['f'+str(no)](True)
            dest=BASE/'figures'/f'Fig{no:02d}.svg'
            dest.write_text(g.svg(),'utf8')
            print(no,'zh',dest.stat().st_size)
    else:
        for n in ids:publish_figs.SPECS[n]=(NAMES[n],lambda n=n:globals()['f'+str(n)](False))
        publish_figs.render(ids)
NAMES={28:'space',29:'contour',30:'envelope',31:'counterexample',32:'validation',33:'late',34:'buffer',35:'frequency',36:'attrition',37:'solid',38:'holdout',39:'joint',40:'shear',41:'cone',42:'resolution',43:'repeat',44:'duration',45:'cutoff',46:'torque',47:'distance',48:'local',49:'wall',50:'drives',51:'migration',52:'gaits',53:'traction'}
if __name__=='__main__':
    ids=list(map(int,sys.argv[1:]))or list(NAMES)
    run(ids,True);run(ids)
