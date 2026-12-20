"""Supporting tables. Keep denominators and calibration separate from the narrative."""
from synthesis_figures import *
def appendix(d,cn,ci):
    t=tr(cn);p=lambda en,zh:para(t(en,zh));head=lambda en,zh:h3(t(en,zh))
    def section(i,title,text,css=''):
        tag=t('Supporting information','补充材料')
        d.page('S'+str(i)+'   '+title,label(tag+' &nbsp; / &nbsp; S'+str(i))+h2(title)+text,depth=1 if i==1 else 2,css=css,tag=tag+'   /   S'+str(i))
    def src(s):return note(t('Audit trail   ·   ','核查路径　')+'<span class="mono">'+s+'</span>')
    def msg(en,zh):return box(t(en,zh))
    def names(q):return [t(*g) for g in q]
    a=get(RELEASE/'reference/audit.json')
    assert a['scan']['vertices']==1368608 and a['snively_n']==36
    section(1,t('From 21 bodies to 25 components','从 21 个刚体到 25 个节段'),
        p('We independently read the XML containing 21 bodies and 78 muscle entries '+ci('sellers scan')+'. Reference-space positions use the negative graphic offsets and an origin at the midpoint of the hip anchors. The moving launch pose is a separate configuration. A 52-digit decimal check gives the following reference-space values.',
          '独立读取含有 21 个刚体、78 条肌肉记录的 XML'+ci('sellers scan')+'。参考空间中用图形偏移量的相反数给出位置，原点设在两侧髋关节锚点的中点。模拟启动姿势是另一种构型。以 52 位高精度小数重算得到以下参考值。')+
        table(t('Reference quantity|x|y|z','参考量|x|y|z'),[
          [t('Centroid / m','质心 / 米')]+[f'{v:.6f}' for v in a['centroid']]]+
          [[t('Inertia row ','惯量第 ')+str(i+1)+t(' / kg m²',' 行 / kg m²')]+[f'{v:,.3f}' for v in row] for i,row in enumerate(a['central_inertia'])],'dense')+
        p('To obtain independent axial moments, integrate the convex hull of each of five labelled groups. Each surface triangle joins an interior point to form a tetrahedron. With that point at the origin, the three other vertices a, b, c and their sum s give the centroid s/4 and second moment',
          '独立复算时，将轴骨分成五个标记组，分别对凸包积分。每个表面三角形与内部一点组成四面体。取该点为原点，另三个顶点为 a、b、c，和为 s，则质心为 s/4，二阶矩为')+
        eq('E[xx<sup>T</sup>] = (ss<sup>T</sup> + aa<sup>T</sup> + bb<sup>T</sup> + cc<sup>T</sup>) / 20','S1')+
        p('Volume weights allocate axial mass. Before registration, the centroid discrepancy reached 0.4815 mm and the largest diagonal inertia difference was 0.03724%. A common affine map, obtained from the Cholesky factors of target and source second moments, aligns the five groups to the original trunk. The remaining 20 bodies are retained.',
          '按体积分配轴骨质量。配准前，质心坐标最大偏差约 0.4815 毫米，惯量对角项最大相对偏差为 0.03724%。用目标和来源二阶矩的 Cholesky 因子求公共仿射映射，把五组配准回原来躯干，另 20 个刚体保持原样。')+
        p('The optional scan replay used 136 objects and 1,368,608 vertices. After applying the same constraints, independent tetrahedra and stored hull coefficients agreed to 1.14 × 10<sup>−13</sup> kg in segment mass. Registration fixes global moments by construction. It cannot determine whether any tissue was proportioned correctly.',
          '可选扫描复算使用 136 个部件、1,368,608 个顶点。施加相同约束后，独立四面体算法与保存的凸包系数所得节段质量最大差约 1.14 × 10<sup>−13</sup> 千克。整体矩的吻合来自配准约束，不能验证组织在各段间的真实分布。')+
        head('A check using a second published geometry','另一来源的几何核对')+
        p('For a leg and axial body of masses m and M, with parallel axes separated by d, the combined inertia adds m M d²/(m + M) to the two central terms. Applying this reduced-mass identity to the numeric rows in worksheet 1 '+ci('turning')+' gives 29,036.198 kg m² for row 17. The two published configurations yield 36 rows in total.',
          '对质量为 m 和 M 的一条腿与轴骨身体，平行轴间距为 d，合并惯量等于两自身惯量之和再加 m M d²/(m + M)。将这个约化质量恒等式用于工作表一的数值行'+ci('turning')+'，第 17 行得到 29,036.198 kg m²。两种配置共 36 行。')+
        src('src/reference_replay.py  ·  results/release/reference/  ·  00D_BodyReference.zip'))
    v=table0('geography/cells').query("rule=='native'")
    specs=[
      ('historic','Monthly reference','月气候基准'),('dry','Cooler, rainfall ×0.72','偏冷，降水 ×0.72'),
      ('wet','Warmer, rainfall ×1.35','偏暖，降水 ×1.35'),('wooded','Woody shift, production ×0.88','木本增加，生产力 ×0.88'),
      ('open','Open shift, production ×1.08','开阔增加，生产力 ×1.08'),('early','Early warming pulse','早期附加增温'),
      ('omit','Without 57.6 Ma slice','删去 57.6 Ma 时片'),('focus','65 km sampling scale','取样尺度 65 千米'),
      ('analogue','Fitted vegetation','拟合植被'),('mixed','Other climate sources','替代气候输入'),
      ('damped','Half temporal deviations','时序离差减半'),('constant','Time mean','时间均值'),('reverse','Reversed chronology','反转时间')]
    rows=[]
    for k,en,zh in specs:
        m=v[v.force==k]
        assert len(m)==6
        rows.append([k,t(en,zh),int(round(m.F_persist.sum()*128)),int(round(m.F_east_last.sum()*128)),f'{m.F_L.mean():.3f}',f'{m.F_learn.mean():.3f}'])
    section(2,t('Environmental transfer checks','环境迁移检验'),
        p('For each sequence use the native route procedure with 128 keys in each of six economies, spanning three food settings and ordinary or stable route signals. All four guilds vary. Presence and eastern recruitment use 768 starts. L and gain average the six means among histories with adults, giving settings equal weight.',
          '每套序列使用基准通路规则，交叉三种食物条件和默认或稳定两种路线信息，共六组，各 128 个键。四个类群都可演化。延续与东部后代的分母为 768。L 与更新率先对有成体的历史取均值，再对六组等权平均。')+
        table(t('Code|Change|Retained|East|L|Gain','代号|变化|延续|东部|L|更新率'),rows,'dense',lines=(5,10))+
        head('Interpreting a transfer failure','怎样理解一次迁移失败')+
        p('The vegetation check starts from 331 Andermann localities '+ci('andermann anddata')+'. Two have no local land match. A stricter transfer omits five overlapping study families, trains on 260 sites and tests on 217 phytolith records from Kukla et al. '+ci('kukla')+'. Climate-based openness and open-habitat grass percentage had rank correlation 0.004 (age-adjusted 0.082). The two observables are different. The regional proxy does not recover that grass record.',
          '植被检验从 Andermann 的 331 个地点开始'+ci('andermann anddata')+'，两个地点缺少本地陆地匹配。更严格的迁移检验排除五个重叠研究来源，在 260 个地点训练，用 Kukla 等的 217 条植硅体记录检验'+ci('kukla')+'。气候预测的开阔度与开阔环境草类百分比秩相关仅为 0.004，校正年龄后为 0.082。二者观测对象不同。区域代理不能复原这套草类记录。')+
        p('The production proxy is the smaller of 3,000 / [1 + exp(1.315 − 0.119T)] and 3,000 [1 − exp(−0.000664P)] for annual mean T in °C and annual precipitation P in mm '+ci('miami')+'. We estimate with climate inputs throughout. The scenarios and windows have no posterior weights.',
          '生产力代理取 3,000 / [1 + exp(1.315 − 0.119T)] 与 3,000 [1 − exp(−0.000664P)] 的较小值。T 为年均摄氏温度，P 为年降水毫米数'+ci('miami')+'。各段均由气候输入估算，未给情景和窗口分配后验概率。')+
        src('results/earth/{sites,open_scores,grass_scores}.csv  ·  results/ecosystem/worlds/geography/cells.csv  ·  src/habitat.py'))


    b=file('community').sort_values('block')
    v=b.query("guild=='HR' and branch=='all'")
    base=b.query("guild=='HR' and branch=='base'").set_index('block')
    assert len(base)==len(v)==12
    q=[]
    for _,r in v.iterrows():
        g=base.loc[r['block']]
        q.append([int(r.cell),int(g.recruited),int(r.recruited),int(r.joint),*[f'{r[k]:.3f}' for k in ['focal.L','focal.A','focal.learn','F_coverage','joint_absolute_head','joint_absolute_neck','joint_absolute_tooth']]])
    section(3,t('Body, information and budget together','把身体、信息和预算放在一起'),
        p('All non-focal groups evolve. In each food block the route patterns are default, independent, stable and reversing. The default draws the local rule with probability 0.9 and uses a fresh bit otherwise. The stable and reversing cases use the rule with probability one. In the latter, the rule flips after 12 decisions. These three challenge patterns use twice the default contrast, including the independent case.',
          '其他类群都可演化。每个食物区块内依次为默认、独立随机、稳定和反转。默认有 0.9 概率采用当地规则，否则另抽一个随机比特。稳定与反转总是采用该规则，反转组在 12 次决策之后改变规则。独立随机、稳定、反转三组的路线对比强度均为默认的两倍。')+
        table(t('Cell|3¹|26¹|Joint|L|A|Gain|Cover|Head|Neck|Tooth','格号|3¹|26¹|联合|L|A|更新|覆盖|头宽|颈长|齿冠'),q,'micro',lines=(4,8))+
        note(t('¹ Counts retaining recruits out of 128 with three or 26 variable focal traits. Joint uses all 128 in the latter. Traits use available adult groups in the 26-trait treatment. L and A are relative to body scaling. Head breadth, neck length and crown height are absolute ratios to the reference. Cover is an insulated fraction.',
           '¹ 从 128 条起点出发，目标只变 3 项或可变 26 项时仍有后代的数量。联合计数使用 26 项组的全部 128 条。性状均值使用 26 项组仍有成体的历史。L、A 校正了体型，头宽、颈长和齿冠高度为相对基准动物的绝对倍数，覆盖指保温面积比例。'))+
        head('Food blocks and paired random keys','食物区块与配对随机键')+
        table(t('Food|Meal cap¹|Supply¹|Fecundity|Days|Residue¹|m','食物|餐量¹|供给¹|繁殖|天数|残余¹|m'),[
           t('Usual|0.17|1.00|1.00|2.4|1.00|0','常规|0.17|1.00|1.00|2.4|1.00|0'),
           t('Scarce|0.09|0.62|0.87|4.8|0.30|0','稀缺|0.09|0.62|0.87|4.8|0.30|0'),
           t('Delayed|0.14|0.82|1.00|2.8|0.60|0.18','延迟|0.14|0.82|1.00|2.8|0.60|0.18')],'dense')+
        note(t('¹ Coefficients. Supply and residue scale production and access respectively. Meal cap multiplies the individual intake limit. The last column is the maturity term in Eq. 2. A block bundles changes and cannot isolate one of them.',
             '¹ 系数。供给与残余分别缩放生产和可及性。餐量系数参与个体上限，m 为式 2 的成熟代价指数。各区块合并多项改变，无法单独认定其中一项的作用。'))+
        p('In BK, key = 458309316 + 50000 × block + replicate with both indices starting at zero. The counter also encodes position and time. Matching is within each block. Thus 72 × 128 allocations in Figure 5 use 12 × 128 distinct keys. Comparing cell 581 with 587 changes the set of segregating coordinates in the four-guild simulation. The long-clock comparison in Figure 4 uses a different population process.',
           'BK 的随机键为 458309316 + 50000 × 区块号 + 重复号，编号均从零开始。计数器还编码位置和时间。同一区块内部配对。因此图 5 的 72 × 128 次分配用了 12 × 128 个不同键。581 与 587 比较改变的是四类群模拟中的可遗传坐标集合。图 4 的长时钟比较使用另一种种群过程。')+
        src('src/branches.py  ·  src/lineage.py  ·  results/release/synthesis/community.csv'))
    path='home/portable/'
    treatments=[('precision','Original host','原群落'),('smoothed','Smooth cap','平滑餐量上限'),('wind','Independent routes','随机路线'),
            ('nosocial','No peer update','无同伴更新'),('norival','No rival','无竞争者'),('census','Reset residents','重置原有成员'),
            ('zero','No variation','无变异'),('replay','Fresh recipient draws','重抽接收方随机流')]
    rows=[]
    for k,en,zh in treatments:
        a=table0(path+k+'/contrasts').query("policy=='whole' and measure=='alive' and denominator=='eligible'").set_index('contrast')
        v=a.loc['home'];u=a.loc['portable']
        assert len(a)>=2 and v.n==u.n
        def span(x):return signed(100*x.estimate)+' ['+signed(100*x.low)+', '+signed(100*x.high)+']'
        rows.append([t(en,zh),str(int(v.n)),span(v),span(u)])
    section(4,t('What the recipient community contributes','接收群落贡献了什么'),
        p('The local advantage asks if home outperforms foreign. The portable component asks if foreign outperforms naive. The simulation includes feedback after introduction and uses six founders throughout these contrasts. Apart from the first row (8,192 attempts), each row below has 1,024 attempted donor pairs. Numbers refer only to pairs with six available at both origins.',
          '本地优势比较本地与外来来源，可迁移部分比较外来与祖先型。引入后继续进行群落反馈，各组都使用六名创始者。第一行尝试 8,192 对，其余各行 1,024 对。下列数值只包括两个来源都能提供六名的配对。')+
        table(t('Comparison|Pairs|Home − foreign|Foreign − naive','比较|合格对数|本地 − 外来|外来 − 祖先型'),rows,'dense',lines=(1,5))+
        note(t('Percentage points, with 95% limits. Row 1 adjusts for 12 contrasts. Other rows are descriptive single-contrast t intervals. Some settings reuse random streams. A zero-width interval in the invariant control describes observed agreement.',
           '单位为百分点，方括号中为 95% 区间。第一行校正 12 项比较，其他为描述性的单项 t 区间。若干条件共用随机流。无变异对照的零宽区间描述观测到的一致性。'))+
        head('A counterexample to a universal 78-point advantage','为什么不能把 78 个百分点推到所有环境')+
        p('Replacing resident phenotypes by fresh starts while retaining their local counts reduced the foreign advantage over naive founders to 24.25 points. A community of already adapted residents is part of the difficulty faced by naive founders. Turning off genetic variation made local, foreign and naive sets coincide among eligible histories.',
          '保留原有各地数量，把成员性状重新初始化，外来相对祖先型的优势降为 24.25 个百分点。一个由已经适应的成员组成的群落，是祖先型创始者面对的困难之一。关闭遗传变异后，合格历史中的三组结果相同。')+
        head('Why negative matching and a positive donor effect coexist','为什么匹配效应为负、来源效应却为正')+
        p('In the separate CT experiment write d<sub>rf</sub> for the open-origin margin with residents r and future f. Then future matching averages a difference of differences. It can be negative with all four d values positive, as in Fig. 12.',
          '在独立的 CT 实验中，令 d<sub>rf</sub> 表示原有群落 r 和未来 f 下开放来源的优势。未来匹配量对差值再作差。即使四个 d 全为正，它也可以为负，正如图 12。')+
        eq('M<sub>future</sub> = [(d<sub>01</sub> − d<sub>00</sub>) + (d<sub>11</sub> − d<sub>10</sub>)] / 4','S2')+
        src('results/ecosystem/worlds/home/portable/*/contrasts.csv  ·  results/ecosystem/worlds/exchange/circulation/scale/transforms.csv'))


    a=table0('swept/repeat/prevalence')
    liberal=a.query("arm=='liberal'")
    assert liberal.joint.sum()==317 and liberal.joint_below_half.sum()==306
    c=table0('swept/feedback/checked')
    u=table0('swept/feedback/blank')
    assert (c.calculated.sum(),c.numerical.sum(),c.uncertain.sum(),u.never.sum())==(88170326,35,17,7025)
    assert u.query("id==1269 and arm=='needs_axial'").iloc[0].at_least_one==192
    rows=[]
    for _,v in a.iterrows():
        rows.append([int(v.id),t(v.arm.capitalize(),{'off':'关闭','medium':'中等','liberal':'宽松'}[v.arm]),
          f'{int(v.survive):,}',int(v.joint),int(v.joint_below_half),f'{100*v.survivor_mean:.2f}%',f'{100*v.weighted:.2f}%'])
    section(5,t('When the mean arm describes a minority','当平均前肢只代表少数个体'),
        p('A population can pass three thresholds on three separate means even if no single animal passes all three. To check this in BP8 we counted adults with L > 1.25, A > 1.20 and G > 1 jointly before pooling. The population criterion includes equality in L and A. Each row begins with 4,096 histories. Counts narrow from retained histories to those passing the joint criterion and, finally, to a subset of these.',
          '三个均值可以分别过线，即使没有一只动物三项都合格。为检查这一点，我们在 BP8 汇总前，逐个统计同时满足 L > 1.25、A > 1.20 和 G > 1 的成体。群体门槛对 L 和 A 允许等号。每行从 4,096 条历史开始，依次缩小计数范围。')+
        table(t('Setting|Access|Retained|Joint|Minority|Equal¹|Pooled¹','条件|权限|延续|联合|少数|等权¹|合并¹'),rows,'dense',lines=(3,))+
        note(t('Minority counts joint histories where fewer than half the adults passed individually. ¹ Fraction passing among the final exposed adults of retained histories. Equal gives every such history the same weight. Pooled gives every such adult the same weight.',
           '“少数”指达到联合门槛，但逐个判断时合格者不到一半的历史数。¹ 分母限于末次仍有后代的历史中最后一批暴露成体。“等权”对每条历史等权，“合并”对每个成体等权。'))+
        p('All 317 liberal joint histories had at least one qualifying adult. In 306, fewer than half the adults qualified. A shift of the means and the spread of one integrated phenotype are distinct questions. The individual percentages also condition on a response to treatment, survival.',
          '宽松组达标的 317 条历史中，每条都至少有一个合格个体，但有 306 条中合格者是少数。均值改变和整套特征普及是两个问题。个体百分比还受到干预后能否幸存的影响。')+
        head('How often did the force gate open?','需要额外承载时，有多少次机会？')+
        p('In the independent BP9 test at 1269, only 192 of 1,024 histories ever admitted axial assistance under the incremental rule. The other 832 had no opportunity for that rule to alter an outcome. Across 24 non-reference cells, 7,025 assignments without a trigger exactly matched their disabled controls on ten stored arrays.',
           '独立检验 BP9 的条件 1269 下，要求额外承载时，1,024 条历史中只有 192 条至少一次获准沿轴向辅助。其余 832 条没有机会通过这条规则改变结果。24 个非基准格中，共有 7,025 次分配从未触发相应干预，保存的十组数组均与关闭组完全一致。')+
        p('Of 88,170,326 force calls, 35 went to an independent cone solver and 17 were flagged uncertain. We required positive evidence of assisted support and evidence of insufficiency for the teeth alone before awarding an incremental benefit. Rare use limits the ability to detect any such benefit.',
          '88,170,326 次承载计算中，35 次转交独立锥规划求解器，其中 17 次标为不确定。只有确认辅助承载足够、且牙齿单独承载不足时，才记作额外贡献。触发过少限制了检测收益的能力。')+
        src('results/ecosystem/worlds/swept/  ·  repeat/prevalence.csv  ·  feedback/{checked,blank}.csv  ·  src/pressure_gate.py'))
    base='tracking/recurrence/'
    main=table0(base+'primary')
    refined=table0(base+'forks/results')
    cases=table0(base+'forks/cases')
    assert len(cases)==1808 and cases.persistence.sum()==8 and cases.branches.sum()==3748
    assert main.resolved.sum()==refined.refined_resolved.sum()==0 and len(main)==len(refined)==60
    selected=main.query("metric=='late_X' and contrast=='interaction_paid_B'").set_index('index')
    fine=refined.query("metric=='late_X' and contrast=='interaction_paid_B'").set_index('test')
    m=table0(base+'summary').query("policy=='active' and link=='attached'").sort_values('cell')
    assert len(m)==6
    rows=[]
    for i,v in selected.iterrows():
        q=fine.loc[i];assert abs(q.original-v.estimate)<1e-12
        rows.append([f'{v.lag:.2f}',t(v.library.capitalize(),{'sides':'仅两侧','forward':'仅直行','flexible':'可选三种'}[v.library]),
           f'{100*m.iloc[i].persistence:.1f}%',signed(v.estimate,4),signed(q.refined_estimate,4),
           '['+signed(q.refined_low,4)+', '+signed(q.refined_high,4)+']'])
    section(6,t('A failed transfer to moving prey','把推断用于移动猎物时，检验未通过'),
        p('In Fig. 10 a prescribed payoff makes predicting the escape side valuable. In CM4, we removed that payoff and computed contact along pursuit trajectories for both predator guilds. The prey still choose a side. Pursuers choose before seeing that draw. A pursuit option can succeed against either side, one side or neither.',
          '图 10 中，预设的收益使猜对逃逸方向具有价值。CM4 去掉这项收益，改用两个捕食类群的追逐轨迹判定接触。猎物依旧选择逃逸侧，捕食者在看见选择结果前决策。同一个追击动作可能对两侧都有效、只对一侧有效，或者两侧都无效。')+
        p('Cross three movement menus with two delays in seconds. Within each setting use 2,048 common keys for six treatments. Each treatment pairs an attached or a borrowed route with active, paid but disabled in both hunters, or unexpressed in the focal hunter. The table gives the late X interaction against paid disabling.',
          '将三套动作和两种延迟时间交叉。每种条件用同一组 2,048 个键，供应六个处理。将自身或借来的逃逸策略与三种更新状态交叉，分别为开启、两个捕食者均付费但停用、目标捕食者不表达。表内为相对付费停用的后期 X 交互作用。')+
        table(t('Lag (s)|Options|P¹|Original|Refined|Simultaneous 95% limits','延迟（秒）|动作|P¹|原判|精判|95% 同时区间'),rows,'dense',lines=(3,))+
        note(t('¹ Persistence with attached routes and active updating. Original scores an unresolved near approach as a miss. The last column uses the refined contact decision. Ten contrasts per setting form one family of 60. All 60 intervals included zero under both procedures.',
            '¹ 自身策略、开启更新时的延续率。原判把未能确认的近接触计作未碰到。最后一列根据精判计算，六种条件各十项对照共 60 项一起校正。两种判法下全部 60 个区间都包含零。'))+
        head('Could the collision detector hide the effect?','接触判定误差能否掩盖效应？')+
        p('Of 73,728 assignments, 1,808 reached a disputed contact. Exploring subsequent choices gave 3,748 terminal branches. Only eight assignments had a branch that changed persistence. Two high-precision procedures agreed at all 1,940 decision nodes given the recorded binary64 controls. They do not test the controls or the animal geometry.',
          '73,728 次分配中有 1,808 次遇到争议接触。展开后续分歧得到 3,748 条终止分支，只有 8 次分配存在可改变延续结局的分支。给定已记录的双精度控制量，两套高精度方法在 1,940 个判断节点上全部一致。它们不能验证控制规律或动物几何。')+
        msg('This is a change of encounter model. It weakens transfer of the original interaction. Very low persistence in some menus also restricts the room for differences.',
           '这里改变了遭遇模型，原交互作用因而缺乏跨模型支持。部分动作条件下的延续率极低，也压缩了能观察到的差异。')+
        src('protocol/104f_armsrace.md  ·  results/ecosystem/worlds/tracking/  ·  recurrence/forks/results.csv  ·  arcs/'))
