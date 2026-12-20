"""A results-first guide to existing trajectories. Part of both versions of the synthesis."""
from press import *
import numpy as np,pandas as pd
D=OUT/'release/directions'
L=Path(os.environ['APEX_LIB'])
F=OUT/'release'
def tab(k):return pd.read_csv(D/(k+'.csv'))
seq=[332,672,1012];foods=['usual','thin','delayed']
def armmeans(t):
    a=tab('directions').pivot(index=['cell','food'],columns='variable',values='mean').reset_index()
    q=Chart(236,t('Arm length in the 72 community settings','72 组条件的两种臂长'))
    sx=lambda z:129+447*(z-.6)/.56
    for k,z in enumerate(np.arange(.6,1.151,.1)):
        q.line(sx(z),27,sx(z),206,MUTE if k==4 else LIGHT,1.2 if k==4 else .85)
        q.text(sx(z),226,f'{z:.1f}',13,NAV if k==4 else MUTE,700 if k==4 else 400,'middle')
    q.text(8,16,t('Food rules','资源条件'),13,TEAL,700)
    for h,s,c in [(135,t('Adjusted','校正体型'),TEAL),(282,t('Absolute','绝对长度'),RUST)]:
        q.dot(h,11,4,c);q.text(h+12,16,s,13,NAV,700)
    q.text(sx(1),16,t('Ancestor','祖先'),13,MUTE,700,'middle')
    q.text(660,16,t('Longer','更长'),13,MUTE,700,'end')
    for j,name in enumerate(foods):
        y=46+62*j
        q.text(9,y+12,t(['Usual','Scarce','Delayed'][j],['常规','稀缺','延迟'][j]),15,NAV,700)
        if j:q.line(8,y-27,658,y-27,LIGHT,.7)
        for r,(field,col) in enumerate([('L',TEAL),('absolute',RUST)]):
            v=np.sort(a[a.food==name][field])
            yy=y+r*21
            q.line(sx(v[0]),yy,sx(v[-1]),yy,col,1)
            for i,x in enumerate(v):q.dot(sx(x),yy+(i%3-1)*4.6,3.05,col,'white',.45)
            q.text(660,yy+4,str(int((v>1).sum()))+' / 24',13.3,col,700,'end')
    return q
def plates(t,kind):
    if kind==0:
        q=Chart(185,t('Reference and actual adult from history 332 / 67','基准与 332 / 67 个体'))
        names=['Reference','B332'];w=329;h=130;folder='Atlas'
    elif kind==1:
        q=Chart(156,t('Three individuals under different ecological assumptions','三种生态假设下的三个个体'))
        names=['B332','B672','B1012'];w=216;h=85;folder='Atlas'
    else:
        q=Chart(280,t('Four final adults, four different histories','同一环境，四个终末个体'))
        names=['P000','P061','P073','P050'];w=315;h=113;folder='Portraits'
    for i,key in enumerate(names):
        j=i%2 if kind!=1 else i;x=(334 if kind!=1 else 224)*j;y=i//2*141 if kind==2 else 0
        q.rect(x,y,w+2,q.h-4 if kind!=2 else 136,'#0c2430',r=2.2)
        if kind==0:
            s=[t('Ancestor','祖先基准'),'B332   /   Plains 45'][i]
            labels=['7.21 t','14.85 t']
        elif kind==1:
            s=key+'   '+t(['Usual','Scarce','Delayed'][i],['常规','稀缺','延迟'][i])
            labels=['14.85 t','12.74 t','8.73 t']
        else:
            s=key;labels=['12.55 t','12.47 t','10.86 t','9.77 t']
        q.text(x+12,y+21,s,13.6,'#d2efec',700)
        if kind!=1:q.text(x+w-12,y+21,labels[i],13.4,'#c1ddd9',400,'end')
        else:q.text(x+w-11,y+134,labels[i],13.6,'#d2efec',700,'end')
        q.image(L/folder/(key+'.png'),x+1,y+(30 if kind!=2 else 20),w,h)
        a=min(w/18,h/638*1620/18)
        ty=y+q.h-18 if kind!=2 else y+121
        q.line(x+12,ty,x+12+2*a,ty,'#cde8e2',1.4)
        q.text(x+17+2*a,ty+3,'2 m',11.7,'#cfdfec')
    return q
def paired(t):
    a=tab('arm_checks')
    q=Chart(369,t('Arm contact enabled minus blocked in each matched setting','允许前肢接触减去禁止接触的配对结果'))
    sx=lambda v:187+(v+.145)*432/.18
    for v in [-.14,-.10,-.06,-.02,0.,.02]:
        q.line(sx(v),28,sx(v),337,NAV if v==0 else LIGHT,1.1 if v==0 else .7)
        q.text(sx(v),359,'0' if v==0 else f'{v:+.2f}'.replace('-','−'),12.9,MUTE,400,'middle')
    q.text(6,18,t('Setting','条件'),13,TEAL,700)
    q.text(96,18,t('Route','路线'),13,TEAL,700)
    q.text(202,18,t('Shorter with contact','打开接触后更短'),13,TEAL,700)
    q.text(664,18,t('Pairs','配对'),13,MUTE,700,'end')
    for i,v in a.iterrows():
        y=43+22.7*i
        if i in (4,8):q.line(6,y-12,664,y-12,LIGHT,1)
        if i%4==0:q.text(6,y+4,t(['Usual','Scarce','Delayed'][i//4],['常规','稀缺','延迟'][i//4]),13.7,NAV,700)
        q.text(96,y+4,t(['Default','Random','Stable','Reversal'][i%4],['默认','随机','固定','中途反转'][i%4]),13,MUTE)
        a0=sx(v.original-1.96*v.se);b0=sx(v.original+1.96*v.se)
        for x in (a0,b0):q.line(x,y-3,x,y+3,BLUE)
        q.line(a0,y,b0,y,BLUE,1.45);q.dot(sx(v.original),y,4.2,TEAL,'white',.6)
        q.text(664,y+4,str(int(v.n)),12.5,MUTE,400,'end')
    y=322
    q.line(6,308,664,308,TEAL)
    q.text(6,y+6,t('Equal settings','各组等权'),13,TEAL,700)
    m=tab('pooled').query('branch=="noarm" and variable=="L"').iloc[0]
    p=sx(m.center);e=sx(m.center+1.96*m.se)-p
    q.points([(p-e,y+1),(p,y-5),(p+e,y+1),(p,y+7)],RUST,.9,RUST,True)
    q.text(664,y+6,'1,475',13,NAV,700,'end')
    return q
def paired_costs(t):
    a=tab('controls')
    q=Chart(237,t('The effect of costs on two inherited coordinates','成本对两项遗传性状的影响'))
    for n,key in enumerate(['learn','retain']):
        x=8+337*n
        q.text(x,17,t(['Update gain','Retention coordinate'][n],['更新率','保留度'][n]),14.7,NAV,700)
        s=a.query('branch=="free" and variable==@key')
        xx=lambda k:x+57+425*(k-.1)
        for k in [.2,.3,.4,.5,.6]:
            q.line(xx(k),32,xx(k),201,LIGHT)
            q.text(xx(k),224,str(k),12.8,MUTE,400,'middle')
        for i,(_,r) in enumerate(s.iterrows()):
            y=42+13.5*i
            q.line(xx(r.mean_ref),y,xx(r.mean_switch),y,'#9dbac0',1.5)
            q.dot(xx(r.mean_ref),y,4.05,TEAL);q.dot(xx(r.mean_switch),y,4.05,RUST)
            q.text(x,y+4,str(r.cell),12.1,MUTE)
    return q
def appendix(d,cn):
    t=lambda e,c:c if cn else e
    p=lambda e,c:para(t(e,c))
    start=len(d.pages)
    assert start in (0,36)
    d.style+="""
    .atlas .highlight {font:21px/1.32 var(--title); color:var(--nav); margin:0 0 16px}
    :lang(zh-CN) .atlas .highlight{font:19px/1.62 var(--sans)}
    .atlas h3 {margin-top:15px}
    .atlas aside {margin:13px 0}
    .atlas table.full th,.atlas table.full td {padding:2.15px 5.2px;font-size:13.1px}
    .atlas table.full td:nth-child(2){font-family:Consolas,monospace;color:var(--teal)}
    .atlas .fram {display:block;background:var(--nav);color:white}
    """
    def sheet(i,e,c,body):
        assert len(d.pages)==start+i-1
        head=t(e,c);title=t('Results guide','演化方向图谱')
        d.page(head,label(f'{title} &nbsp; / &nbsp; {i:02d}')+h2(head)+body,depth=1 if i==1 else 2,css='atlas compact',tag=t('S7    /    Directional synthesis & profiles','S7    /    演化方向与个体档案'))
    def plot(i,z,e,c,k):
        s=t('Figure S7.','图 S7.')+str(i)
        return d.fig('Atlas'+str(i),z,'<b>'+s+'</b>　'+t(e,c),'results/release/'+k)
    def focus(e,c):return '<div class="highlight">'+t(e,c)+'</div>'
    def head(e,c):return h3(t(e,c))
    def caution(e,c,warm=False):return box(t(e,c),warm)
    def jump(i,e,c):return goto(start+i,t(e,c))
    qname=lambda j:({332:t('Usual','常规'),672:t('Scarce','稀缺'),1012:t('Delayed','延迟')})[j]
    a=tab('directions').pivot(index='cell',columns='variable',values='mean')
    b=tab('candidates').set_index('cell')
    f=tab('profiles').set_index('sample')
    assert len(a)==72 and int(b['rank'].idxmin())==332
    assert 0.9236<a.loc[332,'L']<.9238 and .6890<f.loc['B332','arm_ratio']<.6892
    sheet(1,'Which changes recur?','如果霸王龙延续下来，哪些方向最有依据？',
      focus('The clearest shape signal is a shorter forelimb relative to body scale. The neck also shortens on that scale, while the model invests more in neck muscle and tooth crowns.',
            '最稳定的前肢信号是相对缩短。颈部相对变短，颈肌投入增加，牙冠相对增高。这是一条更偏头颈取食的模拟路径。')+
      plot(1,armmeans(t),'Each dot is one setting mean across histories with exposed adults. Vertical offsets separate dots. The count on the right gives means above the reference. The two rows for each food rule use the same 24 settings.',
        '每一点代表一个条件下仍有成体的历史均值。纵向错开仅为区分点。右侧统计超过祖先的条件数，同一资源组内两行用的是同一批历史。','directions/directions.csv')+
      head('1   Repeated direction within the community model','1　模型内最稳定的方向')+
      p('All 72 size-adjusted means fell below the reference (0.892–0.976×). All stayed below it when adults were pooled or histories summarized by their median. Only 38 settings cleared a five-standard-error margin. A shorter relative neck, higher neck muscle factor and taller crowns passed that screen in 72.',
        '72 组相对臂长均值都低于祖先，落在 0.892 至 0.976 倍。按成体加权或改看历史中位数，方向仍为 72 组一致。用五个标准误作严格筛查，仍低于祖先的有 38 组。相对颈长下降、颈肌系数和牙冠高度系数上升在 72 组均通过。')+
      head('2   Conditional directions','2　条件明确时才有方向')+
      p('Mean absolute arm length rose under usual food and fell under delayed maturation with modified resources. The value of updating depended on predictability and cost. The skull widened under the default bite law. Removing its direct bite benefit reversed the sign elsewhere.',
        '常规食物组的绝对臂长均值全部增加，延迟成熟且资源规则改变时全部减少。经验更新的收益受路线规律和成本制约。主规则下头部变宽，但在另一套对照里，取消头宽带来的直接咬力优势，方向就会反转。')+
      head('3   Insufficient support','3　证据不足的判断')+
      p('The screen does not establish general arm redevelopment, a rise in intelligence, a single adult mass or an exact external appearance. The inherited updating gain rose in 35 settings and fell in 37.',
        '目前无法支持前肢普遍重新发达、智力持续提高、某一确定体重或唯一的外观。遗传更新率的均值在 35 组上升、37 组下降。')+
      caution('The ordering reflects robustness within the tested rules. All settings share substantial anatomy and costs. This exploratory comparison does not estimate historical probabilities. ',
         '排序依据是给定规则内的一致性。各组共享许多解剖和成本假设。这是事后比较，无法估计真实历史的概率。')+ ' &nbsp; '+jump(2,'Representative case →','代表情景 →'))

    def measures():
        u=a.loc[332];v=b.loc[332];h=f.loc['B332']
        q=[
        ('Mass (t)','体重（吨）',7.2064957,u.kg_body/1000,v.kg_body/1000,h.kg/1000),
        ('Size-adjusted arm','相对臂长',1,u.L,v.L,h.arm_ratio),
        ('Absolute arm','绝对臂长比',1,u.absolute,v.absolute,h.absolute_ratio),
        ('Relative muscle area','前肢相对肌肉截面积',1,u.A,v.A,h.area),
        ('Grip factor','抓持系数',1,u.G,v.G,h.grip),
        ('Head width¹','头宽系数¹',1,math.exp(u['head']),math.exp(v['head']),h['head']),
        ('Neck length¹','颈长系数¹',1,math.exp(u.neck),math.exp(v.neck),h.neck),
        ('Crown height¹','牙冠高度系数¹',1,math.exp(u.crown),math.exp(v.crown),h.tooth),
        ('Updating gain','经验更新率',.24,u.learn,v.learn,h.gain),
        ('Retention coordinate','记忆保留参数',.5,u.retain,v.retain,h.retain)]
        return [[t(e,c)]+[f'{x:.3f}' for x in ns] for e,c,*ns in q]
    sheet(2,'The central scenario and one of its adults','代表情景 332 与其中一个真实模拟个体',
      focus('A larger lineage with a wider head, a relatively short neck and less arm length for its size. Its mean absolute arm length still increased by 10.6%.',
            '群体体型更大，头较宽，颈相对短。手臂相对缩短 7.6%，绝对长度却增加 10.6%。')+
      plot(2,plates(t,0),'At left, the reference. At right, an adult sampled from the simulated record. Orange marks the forelimbs. These 25 solids match segment mass and second moments. Gaps and overlaps have no anatomical meaning.',
        '左为祖先基准，右为记录中的一个成体。橙色为前肢。25 个椭球分别匹配节段质量和二阶矩，不能据此推断皮肤轮廓，间隙与重叠没有解剖含义。','directions/profiles.csv')+
      p('BK 332 has usual food, evolving prey and an evolving rival. The better route reverses after 12 of 24 opportunities. All 128 histories retained recruits. Run 67 had 349 adults and 366 recruits.',
        'BK 332 采用常规资源，猎物和竞争捕食者都能演化。每生有 24 次机会，优势路线中途反转。128 条历史均延续。第 67 号历史末次有 349 个成体，补充后有 366 个后代。图中个体来自大平原区第 45 号位置。')+
      table(t('Measure|Reference|Setting 332|History 67|Adult 45','指标|祖先|332 组均值|67 号历史均值|45 号个体'),measures(),'dense stripes',lines=(1,5,8))+
      note(t('¹ Geometric means of size-adjusted factors. Other group entries are arithmetic means, first over adults, then equally over eligible histories. Absolute and relative arm lengths are ratios to reference. Retention r enters memory decay through 0.72 + 0.28r.',
        '¹ 三项系数用校正体型后的几何均值。其他项先对成体作算术平均，再对符合条件的历史等权平均。两种臂长以祖先为 1。保留参数 r 通过 0.72 + 0.28r 影响记忆衰减。'))+
      caution('Representativeness applies to the selected setting. Individual 45 is near the upper mass limit and has shorter arms even in absolute terms. Its 14.85 t is neither the setting mean nor an estimate of a future species.',
         '代表性首先属于情景。45 号个体接近体重上界，连绝对臂长也比祖先短。它的 14.85 吨不能用作群体均值或未来物种的体重预测。',True))
    def ecology_rows():
        return [[str(j),qname(j),str(int(b.loc[j,'n_world']))+'/128',f"{a.loc[j,'kg_body']/1000:.2f}",f"{a.loc[j,'L']:.3f}",f"{a.loc[j,'absolute']:.3f}",f"{a.loc[j,'learn']:.3f}"] for j in seq]
    def members():
        return [[str(j)+' / '+str(int(b.loc[j,'rep'])),str(int(b.loc[j,'n'])),f"{b.loc[j,'L']:.3f}",f"{f.loc['B'+str(j),'arm_ratio']:.3f}",f"{f.loc['B'+str(j),'area']:.3f}",f"{f.loc['B'+str(j),'grip']:.3f}",f"{f.loc['B'+str(j),'gain']:.3f}"] for j in seq]
    sheet(3,'Three ecologies, one route reversal','相同的路线反转，三套资源与发育条件',
      focus('The setting means straddle the ancestral absolute length. All three fall below the ancestral length after adjustment for body size.',
            '三套情景的绝对臂长均值有增有减，校正体型后的均值却都低于祖先。')+
      table(t('BK|Rules|Recruited|Mass (t)|Relative L|Absolute|Gain','情景|规则|延续历史|体重（吨）|相对臂长|绝对臂长比|更新率'),ecology_rows(),'stripes dense')+
      p('In the scarce treatment, food availability, reproduction and the interval between meals change together. The delayed treatment changes feeding and adds a mass-dependent maturation cost. The comparisons describe bundles of assumptions. Each setting has its own seed block.',
        '稀缺组同时改变食物、繁殖和餐间隔等条件，延迟组改变取食规则，并引入随体重变化的成熟代价。这是组合条件比较，每组有各自的种子段。')+
      plot(3,plates(t,1),'Actual simulated adults at a common scale. The labels give individual mass. Each belongs to the matching setting above. Selection did not use an arm threshold.',
        '同尺度展示三个实际模拟成体。图上标注个体质量，分别来自上表的三种情景。选取时没有使用臂长门槛。','directions/examples.csv')+
      head('Which individual was drawn?','图上画的是谁？')+
      table(t('Setting / run|Adults|Run L|Adult L|Adult A|Adult G|Adult gain','组 / 历史|成体数|群体 L|个体 L|个体 A|个体 G|个体更新率'),members(),'dense stripes')+
      p('The individual in 672 has twice the relative arm length of its ancestor and only 54% of the relative contractile area. Its grip factor also fell. Longer bones alone do not meet the joint criterion L ≥ 1.25, A ≥ 1.20 and G > 1. The main test applies these cutoffs to population means with surviving recruits.',
        '672 号情景的这个个体相对臂长超过祖先两倍，前肢相对肌肉截面积却只剩 54%，抓持系数也下降。仅靠骨段变长，无法同时达到 L ≥ 1.25、A ≥ 1.20、G > 1。主检验用的是有后代的群体均值。')+
      caution('B332, B672 and B1012 identify specimens only in this display. Corresponding data addresses are Plains 45, East 23 and Plains 34 at step 264. Their archived keys are 458459383, 458659375 and 458859419.',
         'B332、B672 和 B1012 是本图的个体代号。第 264 步的记录位置依次为大平原 45、东部 23、大平原 34，随机键为 458459383、458659375、458859419。'))
    sheet(4,'Arms were relatively shorter with contact','开启接触后，前肢反而相对更短',
      focus('The two treatments retained exactly 1,493 of 1,536 lineages each. Even so, the mean difference in relative arm length was −0.0602 reference units across the 12 settings.',
            '两边各有 1,536 条历史，恰好各有 1,493 条延续。允许前肢接触时，相对臂长比禁止时平均少 0.0602 个祖先单位。')+
      plot(4,paired(t),'BK, both prey and both predators evolving. Points show enabled minus blocked among pairs with terminal adults on both sides. Bars span ±1.96 Monte Carlo SE, unadjusted. The diamond gives equal weight to each setting. Each toggle affects both predators.',
         'BK 中两类猎物和两类捕食者均可演化。点为两边都有末次成体的配对差，方向为开启减去关闭。线段为未经多重校正的 ±1.96 个蒙特卡洛标准误。菱形为各组等权结果。开关同时作用于两类捕食者。','directions/arm_checks.csv')+
      p('All 12 estimates were negative in each half of the stored key order. Of 1,475 eligible pairs, weighting pairs equally gives −0.0603. Weighting settings equally gives −0.0602 (SE 0.00557). Omitting any one setting gives −0.0623 to −0.0577. Some individual error bars cross zero.',
        '按键序分成前后两半，每半各 12 个点估计仍都为负。对 1,475 个可比配对等权，差值为 −0.0603。对 12 组等权为 −0.0602，标准误 0.00557。逐组剔除后为 −0.0623 至 −0.0577。单组误差线有的跨过零。')+
      p('There was no parallel change of similar clarity in grip or muscle area. The paired differences were +0.0039 (SE 0.0058) for grip and −0.0245 (0.0078) for relative area. On the log length coordinate the contrast was still negative (−0.0567, SE 0.0054).',
        '抓持和肌肉面积没有同样清楚的方向。抓持系数的配对差为 +0.0039（标准误 0.0058），相对肌肉截面积为 −0.0245（0.0078）。若改用臂长对数，差值仍为负，即 −0.0567（标准误 0.0054）。')+
      caution('Contact adds holding force, work and injury together. Blocking it retains the limbs and their construction costs. This post-hoc contrast cannot isolate a cause, establish a general law of disuse or contradict a conditional benefit of post-capture gripping in a different task.',
        '打开接触会同时引入附加力、做功和受伤风险。关闭时保留前肢及构造成本。这个事后对照无法单独确定原因，也推不出普遍的用进废退规律。另一项护食任务能从短臂抓持中受益，与此相容。',True))

    sheet(5,'Learning responds to its price','经验更新的投入，取决于它的成本',
      focus('Removing two sets of charges more than doubled the mean inherited update gain. An animal still had to learn from its own encounters.',
         '取消更新和保留的两类显式成本后，遗传更新率均值升至原来的约 2.1 倍。每个个体仍须从头学习。')+
      plot(5,paired_costs(t),'Green shows ordinary costs. Orange removes the daily and developmental terms for updating and retention. Each horizontal pair compares setting means among histories with adults. The settings match the preceding page.',
         '绿色为正常成本，橙色取消更新和保留的日常与发育成本项。每行连接同一条件下各自仍有成体的历史均值。组号与上一页对应。','directions/controls.csv')+
      p('Across the 12 coevolving settings, mean gain rose from 0.236 to 0.497 and retention from 0.293 to 0.540. In 1,489 pairs with adults in both treatments, the equal-setting contrasts for paid minus uncharged were −0.260 (SE 0.0035) and −0.246 (0.0038). Both were negative in all 12 settings.',
        '12 组共同演化条件等权时，平均更新率从 0.236 增到 0.497，保留参数从 0.293 增到 0.540。两边仍有成体的 1,489 对中，按组等权的正常成本减免除成本之差分别为 −0.260（标准误 0.0035）和 −0.246（0.0038）。12 组方向一致。')+
      head('A useful update can still be expensive','有用的信息也可能太贵')+
      p('Against a paid but disabled rule, turning on updates in both hunters kept 55 histories alive that were lost without it, while 16 moved the other way. Against the reduced-cost rule, ordinary costs saved four and lost 35. These are counts among 1,536 assignments per arm of the BK comparisons.',
        '两类捕食者均付费时，开启更新后有 55 条历史从失去后代变成延续，另有 16 条反向改变。与免除指定成本相比，正常收费时有 4 条只在这一边延续，35 条只在另一边延续。这里是 BK 每个处理 1,536 次分配的计数。')+
      p('Removing the two charges retains tissue allocation and the cost of attending to others. When access to another animal’s outcome was cut, the inherited attention contrast was only +0.00145 (SE 0.00269). High attention alone gives little evidence of cooperation.',
        '取消两类成本仍保留组织分配与关注同伴的代价。切断同伴信息传递时，正常组与关闭组的遗传关注度之差只有 +0.00145（标准误 0.00269）。仅凭关注度较高，难以支持协作狩猎。')+
      caution('The separate food-competition experiment found a +6.26 percentage-point net gain in persistence. Unpredictable routes could reverse it. These different interventions quantify decision rules and carry no IQ scale.',
        '另一个护食试验中，表达学习系统的净延续率增益为 6.26 个百分点。路线缺乏规律时可以反转。两套干预定义不同，测量的都是决策规则，无法换算为智商。'))
    vals=tab('overview').query("subset=='all'").set_index('variable')
    names=t(['Mass','Head width','Distal residual','Arm length','Arm area','Excursion','Grip','Crown height','Tooth width','Hook','Tail length','Tail radius','Tail muscle','Neck length','Neck muscle','Insulated area','Loft','Visual cue','Odour cue','Update','Retention','Prey preference','Persistence','Detour','Social attention','Carrion effort'],
      ['体重','头宽','后肢远端残差','前肢长度','前肢肌肉截面积','活动范围','抓持','牙冠高度','牙齿宽度','钩曲','尾长','尾半径','尾部肌肉','颈长','颈肌残差','保温面积','保温层厚度','视觉线索','嗅觉线索','更新率','保留度','猎物偏好','追击倾向','绕行偏好','关注同类','腐肉投入'])
    q=get(D/'traits.json')
    def sn(x):return ('0' if x==0 else f'{x:.3f}').replace('-','−')
    rows=[]
    for idx,(n,label0) in enumerate(zip(q['genes'],names)):
        r=vals.loc[n]
        rows.append([label0,n,sn(r.origin),sn(r['min']),sn(r.mid),sn(r['max']),f'{int(r.higher)} / {int(r.lower)}',f'{int(r.plus5)} / {int(r.minus5)}'])
    sheet(6,'All 26 inherited coordinates','全部 26 项遗传性状的方向',
      p('Each row compares 72 setting means with the initial coordinate. “Up / down” counts signs. The last column counts means more than five Monte Carlo SE above or below the initial value. This stringent margin is a descriptive diagnostic. It has no assigned confidence level.',
        '下表比较 72 组条件均值与初始坐标。升降列统计方向，末列仅计超出初值五个蒙特卡洛标准误的组数。这是保守的描述性筛查，没有给它指定置信水平。')+
      table(t('Variable|Code|Initial|Min|Median|Max|Up / down|Beyond 5 SE','性状|代码|初始|最小|中位|最大|升 / 降|超 5 SE 升 / 降'),rows,'full stripes',lines=(3,7,10,13,15,17,19,21,24))+
      note(t('Mass to scent use log factors or residuals, except tail muscle (log-odds shift) and coat (log odds). Below scent are untransformed parameters. Persistence here is pursuit tendency. Neck muscle is an allocation residual. Arm is mean log length, not log of mean length.',
         '体重至嗅觉线索通常是对数倍数或残差，尾肌用对数优势的改变量，保温面积用对数优势。其余为原坐标。追击倾向和谱系延续率是两个量。颈肌项是分配残差，臂长项取对数后再平均。'))+
      caution('Dispersion matters. All 72 mean log area values declined even though mean area ratios rose in all 72. No mean area ratio cleared the five-SE screen. This weak change cannot support universal strengthening.',
        '个体差异影响结论。72 组前肢肌肉面积对数的均值全降，面积倍数的算术均值却全升。后者无一组超过五个标准误，无法据此宣称前肢普遍增强。'))
    cases=pd.read_csv(F/'synthesis/profiles.csv').set_index('rep')
    ex=pd.read_csv(F/'portraits/profiles.csv').set_index('sample')
    def rows2():
        docs=[]
        for j,k in enumerate([0,61,73,50,48]):
            s='P%03d'%k;x=ex.loc[s];r=cases.loc[k]
            docs.append([s,t(['First','Joint','Shortest L','Fast update','Loss'][j],['首条','联合强化','最短相对臂长','更新率最高','失去后代'][j]),
                  str(int(r.recruits)),f'{r.L:.3f}' if k!=48 else '—',f'{x.arm_ratio:.3f}',f'{x.area:.3f}',f'{x.grip:.3f}',f'{x.gain:.3f}'])
        return docs
    sheet(7,'An exception in the very same environment','同一个环境里，少数历史走向另一端',
      focus('One of 128 histories in setting 587 crossed all three arm thresholds and retained recruits. Two histories lost the focal lineage.',
         '在 587 号情景的 128 条历史里，有一条同时通过三道前肢门槛并延续，另外两条失去了目标谱系。')+
      plot(6,plates(t,2),'Four actual final adults in the scarce, stable-route setting. We chose the first history, the joint exception, and histories with the lowest mean relative length and the highest mean updating gain. Orange marks the forelimbs.',
        '食物稀缺且优势路线固定时的四个终末成体。对应首条历史、通过全部门槛的历史、相对臂长均值最低和更新率均值最高的历史。橙色为前肢。','portraits/profiles.csv')+
      table(t('Run|Reason|Recruits|Run L|Adult L|Adult A|Adult G|Gain','历史|选取原因|后代|群体 L|个体 L|个体 A|个体 G|个体更新率'),rows2(),'dense stripes')+
      p('In run 61, 121 of 207 exposed adults individually exceeded all three cutoffs. The group means were 1.551, 1.887 and 1.389. Its 206 recruits establish the endpoint. In run 48 only one adult was left before the final attempt at step 23. No adult survived to step 264 in that run.',
        '61 号历史中，207 个末次成体有 121 个分别超过全部门槛。群体均值为 1.551、1.887、1.389，补充后有 206 个后代。48 号历史在第 23 步最后一次取食前只剩一个成体，到第 264 步已无成体。')+
      caution('The histories were chosen after looking at their outcomes. Within each, the recorded adult closest to its coordinate-wise median was displayed. This median rule differs from the mean rule for 332 and its alternatives. The 00B and 00F kits preserve both rules.',
        '这些历史按结果事后选择，再从每一条中挑选最接近逐项中位数的已有成体。这里用中位数，332 号及其对照用均值。两种选法分别随 00B 与 00F 保存。'))
    sheet(8,'How much does the choice matter?','代表性、选择偏差与可复核范围',
      head('Which setting belongs at the centre?','如何确定中心情景？')+
      p('Among the 12 settings with all four guilds evolving, take the coordinate-wise median of the 26-dimensional setting means. Divide each deviation by the permitted range before summing squared deviations. Setting 332 is nearest (0.02661), followed by 247 (0.02995). Dropping any one coordinate or using absolute deviations retains 332. Using all 72 settings to define the target selects 502 among the 12. Restricting the distance to the first 15 coordinates selects 587.',
       '在四类群均可演化的 12 组内，对每个性状求各条件均值的中位数。各坐标偏差除以允许全距，再求平方和。最近是 332（0.02661），其次是 247（0.02995）。每次去掉一个坐标，或改用绝对距离，仍选 332。若从全部 72 组定义中心再在 12 组中选，会选 502。只比较前 15 项则选 587。')+
      p('For each of three resource treatments with the same reversal, select the history with recruits nearest its setting mean, then the adult nearest its history mean. The same scaled distance is used throughout. A central case can be extreme in one coordinate. No future is assigned a probability.',
        '保持路线反转，在三套资源规则下各选与本组均值最近且仍有后代的历史，再选最接近该历史均值的个体。全程用同一标准化距离。整体居中的样本仍可能在一项性状上极端。')+
      head('Could the missing arms reverse the comparison?','灭绝造成的缺失能否反转方向？')+
      p('The contact comparison has 18 unpaired histories per side and 25 double losses. Let each missing adult mean independently range between exp(−0.65) and exp(0.84), the full allowed range of L. This defines a score even for a loss. It does not impute biology.',
        '接触对照两边各有 18 条只在该侧延续，另有 25 条双侧消失。让每一个缺失的成体均值都能在 L 的允许范围 exp(−0.65) 到 exp(0.84) 内独立取值。这里仅构造敏感性分数，灭绝谱系没有实际臂长。')+
      table(t('Handling of losses|Overall difference|Groups allowing a reversal','缺失处理|合并差值或界限|可反向的组号'),[
        [t('Both present only','仅比较双方有成体的配对'),'−0.0602','—'],
        [t('Double losses tied','双侧消失计为平手'),'[−0.0802, −0.0381]','502, 672'],
        [t('All 86 endpoints free','86 个缺失终点独立取值'),'[−0.1094, −0.0089]','417, 502, 672']],'dense')+
      p('With all 86 absent endpoints set to the reference, the difference is −0.05915. The upper bound adds 43 times the full allowed width divided by 1,536 because each treatment lost 43 histories.',
        '把全部 86 个空缺都填成祖先值，差为 −0.05915。两边各缺 43 条，因此上界可写成 −0.05915 ＋ 43 ×（允许最大值 − 允许最小值）/ 1,536。')+
      head('Changing how parents are drawn','抽取亲本的规则也会改变结果')+
      p('Drawing parents uniformly within the source guild and region gave mean L of 1.131 versus 0.941 with reproductive weighting. Source-region selection and differential survival remained active. The equal-setting paired difference was −0.188 among 1,257 pairs. The switch applies to all guilds and does not isolate a direct effect of the arm.',
        '在来源地区和类群内均匀抽取亲本，平均 L 为 1.131，按繁殖权重抽取为 0.941。地区选择和差异存活仍在起作用。1,257 对两边均有成体的历史，按组等权后，正常组减均匀组为 −0.188。这个开关影响全部类群，无法单独识别前肢的直接作用。')+
      caution('Audit with 00F_Directions.zip. The screen reuses archived assignments. Its estimates are post hoc. A second reading of the original arrays reproduced the selected setting and the contrast. The matched 12 settings use distinct blocks of keys. The ranks apply only within this model family.',
        '核查包为 00F_Directions.zip。本图谱事后复用已存档分配。第二套读取原始数组的程序重现了情景选择与接触差。12 组使用不同随机键段。上述排序仅适用于这组模型。')+
      note(t('APEX II · Generative AI assisted the analysis and writing. Full methods, sources and disclosure are in the main study, pp. 4–10 and 26–30.',
             'APEX 第二阶段　·　生成式人工智能参与分析和写作。完整方法、来源和披露见主报告第 4 至 10 页与第 26 至 30 页。')))
def standalone(cn):
    d=Article('00_Directions_CN' if cn else '00_Directions_EN','界线之后 · 演化方向与代表构型' if cn else 'After the boundary · Directions and individuals',
             '界线之后' if cn else 'After the boundary','APEX II','zh-CN' if cn else 'en')
    from paper_synthesis import STYLE
    d.style=STYLE
    appendix(d,cn)
    return d
if __name__=='__main__':
    for cn in [False,True]:standalone(cn).cli()
