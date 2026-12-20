"""Measurement sensitivity, a terminal audit of the existing 12 contact contrasts."""
from press import *
import gzip,statistics
Z=OUT/'release/arm_audit'
def paired():
    events={}
    with gzip.open(Z/'sums.csv.gz','rt',encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            n=float(r['n']);j=int(r['setting'])
            if n:
                events.setdefault((j,int(r['seed'])),{})[int(r['contact'])]=[float(r[k])/n for k in ['L','absolute']]
    out=[(j,a[1][0]-a[0][0],a[1][1]-a[0][1]) for (j,i),a in sorted(events.items()) if len(a)==2]
    assert len(out)==1475
    return out
def diagram(t):
    z=Chart(311,t('Length contrasts for paired histories and their setting means','每对历史的臂长差与情景均值'))
    z.title1(2,17,'A',t('Each matched history','逐对历史'))
    x=lambda v:38+278*(v+.8)/1.6
    y=lambda v:38+218*(1-v)/2.
    for k in [-.8,-.4,0,.4,.8]:
        z.line(x(k),38,x(k),256,MUTE if k==0 else LIGHT,1 if k==0 else .7)
        z.text(x(k),274,('%.1f'%k).replace('-','−') if k else '0',12,MUTE,400,'middle')
    for k in [-1,-.5,0,.5,1]:
        z.line(38,y(k),316,y(k),MUTE if k==0 else LIGHT,1 if k==0 else .7)
        z.text(31,y(k)+4,('%g'%k).replace('-','−'),11.7,MUTE,400,'end')
    z.text(177,299,t('Relative length difference','相对臂长差'),13,NAV,600,'middle')
    z.text(39,32,t('Absolute length difference','绝对臂长差'),11,MUTE)
    for j,r,a in paired():
        z.dot(x(r),y(a),1.48,TEAL if a<0 and r<0 else RUST if a>0 and r>0 else PURPLE,opacity=.51)
    z.text(50,58,'64',15,PURPLE,700)
    z.text(200,58,'492',15,RUST,700)
    z.text(151,244,'856',15,TEAL,700,'end')
    z.text(301,240,'63',15,PURPLE,700,'end')
    z.title1(351,17,'B',t('Means in 12 settings','12 组情景的均值'))
    zz=lambda v:420+236*(v+.14)/.14
    for k in (-.14,-.1,-.05,0.):
        z.line(zz(k),38,zz(k),256,LIGHT if k else MUTE,.9)
        z.text(zz(k),274,('%.2f'%k).replace('-','−') if k else '0',12,MUTE,400,'middle')
    a=readcsv(Z/'blocks.csv')
    sub=[{int(v['cell']):float(v['delta']) for v in a if v['outcome']==k} for k in ['L','absolute']]
    for i,j in enumerate(sorted(sub[0])):
        ty=i*18+48
        if i in (4,8):z.line(350,ty-10,657,ty-10,LIGHT,.8,'2 4')
        z.text(396,ty+4,j,12,NAV,500,'end')
        q=zz(sub[0][j]);p=zz(sub[1][j])
        z.line(q,ty,p,ty,'#8399a0',1.65)
        z.dot(q,ty,3.65,TEAL)
        z.rect(p-3,ty-3,6,6,RUST)
    z.dot(422,296,4,TEAL);z.text(432,300,t('Relative','相对臂长'),13,TEAL,700)
    z.rect(551,292,7,7,RUST);z.text(565,300,t('Absolute','绝对臂长'),13,RUST,700)
    return z
def bounds(t):
    z=Chart(237,t('Missing-score envelopes and simulated sampling error','缺失赋分范围与模拟误差'))
    x=lambda v:161+(v+.16)/.2*480
    for v in [-.16,-.12,-.08,-.04,0,.04]:
        z.line(x(v),27,x(v),190,NAV if not v else LIGHT,1.2 if not v else .7)
        z.text(x(v),206,('%.2f'%v).replace('-','−') if v else '0',12,MUTE,400,'middle')
    z.text(160,16,t('Shorter with contact','允许接触时较短'),13,TEAL,700)
    z.text(643,16,t('Longer','较长'),13,RUST,700,'end')
    z.text(399,230,t('Difference in units of the ancestral reference','差值，单位为祖先基准'),13,NAV,500,'middle')
    scores=get(Z/'scores.json')['statistics']
    for i,k in enumerate(('L','absolute')):
        score=scores[k];y=44+83*i
        title=[t('Relative','相对臂长'),t('Absolute','绝对臂长')][i]
        c=[TEAL,RUST][i]
        z.text(3,y+3,title,13,c,700)
        for n,lab in enumerate([t('Pairs','配对'),t('Tied','同分'),t('Free','独立')]):
            z.text(142,y+4+23*n,lab,12,MUTE,500,'end')
        v=score['delta'];s=1.96*score['se']
        z.line(x(v-s),y,x(v+s),y,c,2)
        z.dot(x(v),y,4,c)
        for j,(a,b) in enumerate([('tie_low','tie_high'),('lower','upper')]):
            h=y+23*(j+1)
            left=x(score[a]);right=x(score[b])
            z.rect(left,h-3.3,right-left,6.6,c,opacity=.68)
            for tag,at in [(a,left),(b,right)]:
                width=1.96*score[tag+'_se']
                z.line(x(score[tag]-width),h,x(score[tag]+width),h,NAV,1.2)
                z.line(at,h-5,at,h+5,NAV,1.55)
    z.line(2,107,645,107,LIGHT,.7,'3 4')
    return z
def append(d,cn):
    t=lambda e,c:c if cn else e
    p=lambda e,c:para(t(e,c))
    def page(i,en,zh,body):
        title=t(en,zh)
        d.page(title,label(t('Length audit','臂长复核')+f'　/　0{i}')+h2(title)+body,depth=i,css='atlas compact',tag=t('S8    /    Absolute and adjusted length','S8    /    绝对臂长和相对臂长'))
    def img(i,pic,en,zh):
        return d.fig('Length'+str(i),pic,'<b>'+t('Figure','图')+' S8.'+str(i)+'</b>　'+t(en,zh),'results/release/arm_audit/'+('sums.csv.gz' if i==1 else 'scores.json'))
    def lead(e,c):return '<div class="highlight">'+t(e,c)+'</div>'
    page(1,'Does size adjustment explain the result?','只是体型校正造成的吗？',
       lead('All 12 settings also gave shorter absolute arms with contact enabled. The matched means were still above the ancestor in both treatments.',
           '打开接触时，12 组的绝对臂长均值同样更低。合并这些配对，两种处理的绝对臂长均值仍都高于祖先。')+
       img(1,diagram(t),'Enabled minus blocked. Both use the same 1,475 pairs with adults. Points can overlap. Quadrants show counts. Each row on the right averages the matched differences within one setting. Each length is divided by its own ancestral value.',
         '允许接触减去关闭接触。两图均取双方有成体的 1,475 对，左图允许点重叠，象限内标出数量。右图每行是一组情景的配对均值差。两种长度分别用对应的祖先数值归一。')+
       table(t('Measure|Enabled|Blocked|Difference|MC SE|Pairs below zero','指标|允许接触|关闭接触|差值|模拟标准误|负差配对数'),
             [[t('Relative','相对臂长'),'0.9413','1.0015','−0.06015','0.00557','920 / 1,475'],
              [t('Absolute','绝对臂长'),'1.0373','1.1103','−0.07296','0.00647','919 / 1,475']],'dense')+
       p('We compared histories within settings, then weighted the 12 settings equally. Both signs were negative in 856 pairs and positive in 492. The two length measures disagreed in 127 pairs. In each setting, both key halves and the median paired difference agreed with its mean on each scale.',
         '先在情景内比较历史，再让 12 组等权。856 对的两个差值均为负，492 对均为正，另有 127 对的两种指标方向不一。在每组情景内，按随机键前后两半各自取均值，或改取配对差中位数，两项指标方向都维持为负。')+
       h3(t('A check on the exponent','换一种体型校正指数'))+
       p('Let a denote log relative length and m log mass relative to the reference. A length index corrected by exponent b has log value a + (⅓ − b)m. The contact contrast in mean log length is −0.06489 at b = 0 and −0.05672 at b = ⅓. Linearity keeps the sign negative throughout that interval in every setting. This check uses log means. Arithmetic means require the stored sums of individual ratios.',
         '令 a 为相对臂长的对数，m 为质量相对祖先比值的对数。用指数 b 校正后的臂长对数为 a + (⅓ − b)m。b 取 0 与 ⅓ 时，平均对数的接触差分别为 −0.06489 与 −0.05672。由于表达式为线性，这个区间内每个情景的对数差都为负。该推导仅适用于对数均值。算术均值另用个体比值之和重算。'))
    page(2,'Where the sign becomes uncertain','哪些情况下方向仍可能翻转？',
       lead('Extreme scores for 86 absent endpoints allow a small positive absolute contrast. The upper limit for relative length sits only 1.05 simulation SE below zero.',
          '给 86 个缺失终点独立赋极值时，绝对臂长差可略高于零。相对臂长差的上界距零也只有约 1.05 个模拟标准误。')+
       img(2,bounds(t),'Dots show matched means. Bars span adverse scores with double losses tied or free to vary. Thin lines extend 1.96 Monte Carlo SE on either side of each estimate. These are pointwise diagnostics for fixed rules, without selection or multiplicity adjustment.',
         '点为配对均值，色带为双侧消失时同分或独立赋分的极端范围。各端细线为对应估计值上下 1.96 个模拟标准误。仅逐项诊断固定规则，未校正事后选择或多重比较。')+
       table(t('Scoring rule|Lower|Upper|SE at upper|Upper + 1.96 SE','计分方式|下界|上界|上界标准误|上界加 1.96 倍标准误'),
        [[t('Relative · tied','相对 · 同分'),'−0.08017','−0.03812','0.00653','−0.02533'],
         [t('Relative · free','相对 · 独立'),'−0.10938','−0.00892','0.00853','+0.00781'],
         [t('Absolute · tied','绝对 · 同分'),'−0.10309','−0.04053','0.00824','−0.02438'],
         [t('Absolute · free','绝对 · 独立'),'−0.14653','+0.00291','0.01157','+0.02558']],'dense')+
       p('In 18 pairs only contact had adults, in 18 only the control did, and in 25 neither did. In each incomplete pair we allow the missing score to reach either end of the permitted range. Relative endpoints are exp(−0.65) and exp(0.84). For absolute length, multiply by exp(−1.61/3) and exp(0.75/3), respectively. We either tie both losses or vary them separately. Such values are algebraic scores, with no anatomy assigned to an extinct population.',
         '18 对只有接触组仍有成体，18 对只有对照组仍有成体，25 对两边都没有。单侧缺失时允许取上下极值。相对臂长极值为 exp(−0.65) 与 exp(0.84)，绝对臂长再分别乘 exp(−1.61/3) 与 exp(0.75/3)。双侧消失可同分，也可分别赋极值。这样只能考察代数敏感性，无法定义已消失种群的臂长。')+
       box(t('The paired contrast is the supported result. An unconditional direction for arbitrary scoring of extinct histories is too strong. The switch applies to both predators and combines force, work and injury.',
             '有依据的是双方都有成体的配对比较。把它推广到任意灭绝计分和所有历史，证据不足。接触开关同时作用于两类捕食者，合并了出力、做功和受伤。'),True)+
       note(t('Post hoc reuse of the 24 archived BK slices. Run python check_arms.py in the review folder. An independent array calculation matched 65 numbers within 2 × 10⁻¹⁶. No extra simulations.',
          '事后复用 24 份 BK 情景数据。审阅目录运行 python check_arms.py。另一实现从原始数组核对 65 个数，最大差小于 2 × 10⁻¹⁶。没有新增模拟。')))
if __name__=='__main__':
    for cn in [True,False]:
        from paper_synthesis import STYLE
        a=Article('audit_preview_'+str(cn),'S8','APEX','APEX','zh-CN' if cn else 'en')
        a.style=STYLE+'.atlas .highlight {font:21px/1.32 var(--title); color:var(--nav); margin:0 0 16px}:lang(zh-CN) .atlas .highlight{font:19px/1.62 var(--sans)}.atlas h3 {margin-top:15px}.atlas aside {margin:13px 0}'
        append(a,cn)
        a.make(shots='all')
