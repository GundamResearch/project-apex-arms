"""APEX II credited bilingual synthesis. Python paper_synthesis.py [--cn|--en] [--final] [--figures] [--pp=1,2]"""
from synthesis_figures import *
import os,sys
KEYS0="""inventory sellers scan bite turning rowe rowe_catalog bfcorr padian elbow
scales sense caspar strategy learning experience acara food_dme body_scav growth
vitals life_method life_code earth phanda miller sea maps coast bering
exchange skeels skeelsdata kukla miami philox clopper growth_modes activity scent andermann anddata"""
STYLE="""
.splash h1{font-size:55px;letter-spacing:-.036em;margin:8px 0 12px}
:lang(zh-CN) .splash h1{font-size:50px;letter-spacing:.02em}
.titlesub{font:23px/1.24 var(--title);color:var(--nav);margin:0 0 20px;max-width:642px}
:lang(zh-CN) .titlesub{font:21px/1.5 var(--sans)}
.splash figure{margin:19px 0 21px}
.splash .kicker{font:700 12px/1.35 var(--sans);color:var(--teal);letter-spacing:.095em;margin:0 0 10px}
.pitch{font:20px/1.38 var(--title);color:var(--nav);margin:12px 0 16px}
:lang(zh-CN) .pitch{font:19.5px/1.6 var(--sans)}
.summaryrow{display:grid;grid-template-columns:1fr 1fr 1fr;gap:15px;margin:15px 0 22px}
.summaryrow>div{padding:9px 2px 0;border-top:1.4px solid #82a9aa;color:var(--muted);font:14.1px/1.37 var(--sans)}
.summaryrow strong{display:block;color:var(--teal);font:700 28px/1.25 var(--title);margin-bottom:4px}
.credit{font:13.5px/1.4 var(--sans);color:var(--muted);padding-top:12px;border-top:1px solid var(--line)}
:lang(zh-CN) .splash .credit{font-size:14px}
:lang(zh-CN) .overline{letter-spacing:.04em}
:lang(zh-CN) .refs p{font-family:Georgia,serif;font-size:14.2px}
:lang(zh-CN) figcaption{line-height:1.55;font-size:14px}
:lang(zh-CN) .sheet .flow>h2{font-size:29px}
:lang(zh-CN) .sheet.compact{font-size:16px;line-height:1.54}
:lang(zh-CN) p{word-break:normal}
table.endpoints tr>td:first-child{white-space:nowrap}
table.toc td,table.toc th{padding-top:8px;padding-bottom:8px;text-align:left}
table.toc a{font-weight:700}
table.toc th:first-child{width:86px}
table.toc td:nth-child(2){width:200px;font-weight:700;color:var(--nav)}
.ax p{margin:0 0 8px}
.sheet.smallrefs .refs p{font:14px/1.37 Georgia,serif;margin-bottom:10px}
h3 b{color:var(--teal)}
.grading td:first-child{width:26%}
.byline{font:14px/1.48 var(--sans);color:var(--muted);margin:15px 0}
"""
def citations(s):
    return cite(*(KEYS0.split().index(k)+1 for k in s.split()))
def picture(i,caption,alt,cls=''):
    z=f'<img alt="{H(alt)}" src="{pngpath(plate(i))}">'
    return fig(z,caption,cls)
def twoplates(i,j,caption):
    return fig('<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center">'+''.join(f'<img alt="APEX {p:02d}" src="{pngpath(plate(p))}" style="height:210px;object-fit:contain">' for p in [i,j])+'</div>',caption)
def paper(cn=False):
    t=tr(cn);p=lambda en,zh:para(t(en,zh));head=lambda en,zh:h3(t(en,zh));ci=citations
    title=t('After the boundary','界线之后')
    d=Article(t('00_AfterTheBoundary','00_APEX_CN'),title,t('After the boundary','界线之后'),t('Counterfactual evolution    /    Phase II','反事实演化研究    /    第二阶段'),t('en','zh-CN'))
    d.style=STYLE
    def page(n,section,en,zh,body,depth=1,style=''):
        assert len(d.pages)==n-1
        name=t(en,zh);d.page(name,label(section)+h2(name)+body,depth,css=style)
    def panel(i,fn,en,zh,source):
        header=t(f'Figure {i}. ',f'图 {i}　')
        assert len(d.figures)+1==i
        return d.fig(f'Fig{i:02d}',fn(cn),'<b>'+header+'</b>'+t(en,zh),source)
    def stripe(items):
        return '<div class="summaryrow">'+''.join(f'<div><strong>{m0}</strong>{s}</div>' for m0,s in items)+'</div>'
    def aside(en,zh,warn=False):return box(t(en,zh),warn)
    def section(n,en,zh):return f'{n:02d} &nbsp; / &nbsp; '+t(en,zh)
    def small(en,zh):return note(t(en,zh))
    intro=section(1,'Research question','研究问题')
    basis=section(2,'Fossil constraints & environmental inputs','化石约束与环境输入')
    model=section(3,'Mechanisms & inference','机制与统计')
    size=section(4,'Results   ·   size and community','结果   ·   体型与群落')
    grip=section(5,'Results   ·   forelimbs and feeding','结果   ·   前肢与取食')
    learning=section(6,'Exploratory results   ·   learning and prey','探索性结果   ·   学习与猎物')
    movement=section(7,'Results   ·   transplant experiments','结果   ·   移植实验')
    tests=section(8,'Robustness & numerical audit','稳健性与数值复核')
    end=section(9,'Discussion & transparency','讨论与透明度')
    d.page(title,
        label(t('Research synthesis    /    Palaeobiology & evolutionary ecology','综合研究报告    /    古生物学与演化生态学'))+
        '<h1>'+title+'</h1><div class="titlesub">'+t('When do forelimbs and learning pay off in a simulated tyrannosaur lineage?','如果霸王龙谱系延续下去，前肢与学习能力何时值得投入？')+'</div>'+
        picture(0,t('Digital reconstruction and a test object. The coloured arms illustrate a mechanical experiment. The pose does not document behaviour in life.','数字重建与测试物。着色的前肢演示一次受力实验，不能证明真实动物做过这个动作。'),t('Lateral view of the simulated animal','模拟动物的侧视图'))+
        '<div class="pitch">'+t('After size adjustment, arms and necks shortened and crown height rose across the main screen. Arms could still grow in absolute terms. Learning raised persistence in some settings and reduced it in others.','在主群落模型中，前肢与颈部相对缩短，颈肌投入增加，牙冠相对增高。身体长大时，手臂仍可能变长。经验能否提高谱系延续率，取决于环境规律和学习成本。')+'</div>'+
        stripe([('72 / 72',t('settings with shorter mean arms after size adjustment','组条件中，校正体型后平均臂长缩短')),('36 / 72',t('settings with longer mean arms in absolute terms','组条件中，绝对臂长均值超过祖先')),('1 / 52',t('learning stress tests showing a clear net loss in persistence','组学习压力测试中，净延续率明确下降'))])+
        h3(goto(37,t('Start with the results  ·  Ranked evidence and three possible forms  →','先看结论　·　方向排序、三种情景与实录个体　→')))+
        '<div class="credit">'+t('PROJECT APEX    ·    20 December 2026    ·    English research edition<br>Simulated histories conditional on survival at the boundary. No probability is assigned to that event.','PROJECT APEX　·　2026 年 12 月 20 日　·　中文研究版<br>假定谱系跨过白垩纪末界线。这一条件本身的发生概率不在估计范围内。')+'</div>',css='splash')
    page(2,intro,'Abstract','摘要',
        p('<b>Principal finding.</b> In communities conditional on survival past the end of the Cretaceous, simulated tyrannosaurs consistently had shorter forelimbs for their size. General arm redevelopment and increasing reliance on learning received less support.',
          '<b>主要结论。</b> 假定霸王龙谱系跨过白垩纪末，主群落试验最一致的前肢方向是校正体型后缩短。颈部也相对变短，牙冠相对增高。前肢普遍再发达或学习投入持续增加，均缺少支持。')+
        p('<b>Methods.</b> An individual-based model couples a reconstructed body to two evolving prey guilds, a competing predator and eight moving regions. We vary inherited anatomy, sensory allocation and behaviour. One lifetime offers 24 decisions. Matched interventions alter mechanical access, the expression of a costly updating rule or the ownership of an escape tactic. Separately, a three-trait model tests whether identical ancestral hunting rates identify a direction of body size change.',
          '<b>方法。</b> 个体模型把重建的身体、两类可演化猎物、一类竞争捕食者和八个随板块移动的地区联系起来。每个捕食者在一个模拟生命期有 24 次决策机会。配对实验分别改变前肢能否用于某项任务、是否表达有成本的经验更新规则，以及逃逸策略是否属于遇到的猎物。保留的三性状模型另行检验，相同祖先狩猎成功率能否确定体型的演化方向。')+
        p('<b>Results.</b> Across 72 community settings with all focal traits free, size-adjusted forelimb length averaged 0.892–0.976 times the reference. The joint criterion for persistence, length, muscle area and grip was met in 82 of 9,216 assignments. In two selected niches, permissive contact rules increased that frequency. Six new contrasts requiring an incremental mechanical contribution were inconclusive. In a distinct food-competition experiment, access to a post-capture grip increased persistence by 0.81 percentage points (simultaneous 95% interval 0.32 to 1.30). Net expression of the updating system increased it by 6.26 points (5.58 to 6.94). With unpredictable routes the latter contrast reversed in a stress test. A learning-dependent reduction in route predictability under a prescribed payoff was unresolved in all six tests using pursuit trajectories.',
          '<b>结果。</b> 在允许目标谱系全部性状变化的 72 组群落条件下，控制体型后，平均臂长为基准的 0.892 至 0.976 倍。9,216 次分配中有 82 次同时满足延续、臂长、肌肉面积和抓持标准。两个经过筛选的环境中，宽松接触规则提高了该频率。要求前肢提供额外承载的新一批六个对照均未确认这一优势。另一项食物争夺实验中，允许捕后抓持使延续率提高 0.81 个百分点，95% 同时区间为 0.32 至 1.30。使用经验更新机制的净增益为 6.26 个百分点，区间为 5.58 至 6.94。路线不可预测时，后者转为负值。规定路线收益时出现的、与学习有关的逃逸可预测性下降，在六项追逐轨迹检验中均未能确认。')+
        p('<b>Interpretation.</b> In 1,475 matched histories with adults in both treatments, enabling contact in both predators gave shorter arms in all 12 coevolving settings on average (relative difference −0.0602, SE 0.0056, absolute difference −0.0730, SE 0.0065). These post hoc comparisons are sensitive to extreme scores for missing endpoints. Matching the ancestral success rate did not determine even the sign of late mass change. Mechanical usefulness, inherited investment and population persistence require different evidence. All numerical intervals quantify Monte Carlo variability at fixed assumptions. The design supplies conditional counterexamples and testable mechanisms. It cannot reconstruct a missing history.',
          '<b>解释。</b> 在双方仍有成体的 1,475 对历史中，两类捕食者都可使用前肢接触时，12 组共同演化条件的两种臂长均值都比关闭接触时更低。相对臂长差 −0.0602（标准误 0.0056），绝对臂长比值差 −0.0730（标准误 0.0065）。此为事后分析，对缺失终点的极端赋分敏感。即使祖先成功率相同，后期体重的改变仍可方向相反。机械上有用、遗传投入增加、种群更易延续需要分别举证。区间只描述给定条件下的抽样误差。这里能检验机制、寻找反例，无法还原一段未发生的历史。')+
        aside('<b>Reading the numbers.</b> Persistence means at least one focal breeding unit at final recruitment. A point is one percentage point. Assignment counts include matched controls and shared random keys. The contrast, its denominator and its conditioning are specified alongside each result.',
          '<b>读数约定。</b> 延续表示末次补充后至少还有一个目标繁殖单元。变化量以百分点表示。分配次数包括对照与共享随机数的情形，具体分母和条件随结果列出。')+
        small('Keywords   ·   counterfactual evolution, functional morphology, coevolution, individual-based models, identifiability','关键词　反事实演化、功能形态学、共同演化、个体模型、可识别性'))
    page(3,intro,'Three claims that need different tests','三种结论需要三种检验',
        p('A shorter arm could still help its bearer. A longer one could simply be attached to a larger animal. And a lineage bearing either could vanish. Proposed functions and explanations for forelimb reduction motivate our experiments '+ci('padian elbow')+'. Fossil geometry alone leaves these three outcomes distinct.',
          '较短的手臂仍可能帮上忙。更长的手臂也可能只因整只动物更大。两种谱系都有消失的可能。关于前肢缩短原因和活动范围的研究给出了问题的起点'+ci('padian elbow')+'。化石几何本身无法把这三个判断合并。')+
        table(t('Claim|Observable|Relevant comparison','命题|观测量|适用比较'),[
            t('Useful grip|Force, costs, persistence|Enable or block the same task','抓持有用|承载、成本、延续率|同一任务中允许或禁止抓持'),
            t('Redevelopment|Length, area and grip|Adjust for body growth and retain losses','前肢再发达|长度、面积、抓持|校正体型增长，保留灭绝历史'),
            t('Learning pays|Net persistence|Disable updates or silence expression','学习值得|延续率净变化|禁用更新或暂时抑制表达')],'left')+
        head('Scope of the counterfactual','反事实的边界')+
        p('We condition on founders alive at 66 Ma. The model removes an imposed terminal shock. It has no impact-winter calculation or probability of surviving that shock. The geological sequence borrows information from real Earth, including feedbacks from organisms that actually lived. Alternative plant and resource responses test dependence on that choice. No mammalian radiation, modern vegetation map or replacement dinosaur species is prescribed.',
          '我们假定距今 6,600 万年时仍有创始者存活。模型不施加白垩纪末的灭绝冲击，也没有求解撞击冬天或穿越危机的概率。地质序列借用真实地球的信息，其中难免含有真实生物演化的反馈。为此我们改变了植被和资源的响应方式。模型没有强制哺乳动物崛起、套用现代植被分布，或预设某种恐龙接班。')+
        p('Learning theory predicts that the value of recent experience depends on how long an opportunity repeats '+ci('strategy learning experience')+'. We model an update after an encounter and a reset between cohorts. Our question concerns the value of a decision rule under specific information and cost assumptions. Neither cognition nor neural tissue can be read directly from a successful trial '+ci('caspar')+'.',
          '学习理论提示，经历是否值得记住取决于机会能重复多久'+ci('strategy learning experience')+'。我们让个体经历遭遇后更新判断，下一批个体从零开始。我们关心的是某种决策规则在既定信息与成本下是否有用。一次成功不能换算成认知水平或脑组织数量'+ci('caspar')+'。')+
        head('Guide to the evidence','证据导航')+
        table(t('Pages|Question|Main evidence','页码|问题|主要证据'),[
            [goto(4,'04–06'),t('What is constrained?','哪些有外部依据？'),t('Anatomy and regional histories','解剖重建与区域环境')],
            [goto(7,'07–10'),t('What was simulated?','模拟如何运行？'),t('Inheritance, cost and uncertainty','遗传、成本与不确定性')],
            [goto(11,'11–15'),t('Did arms return?','前肢会再发达吗？'),t('Size, communities and load thresholds','体型、群落和承载门槛')],
            [goto(16,'16–20'),t('What travels?','什么优势能迁移？'),t('Food, experience and founder transfers','食物、经验和创始者移植')],
            [goto(21,'21–36'),t('What can fail?','哪些结论会失效？'),t('Case records, checks and evidence limits','实例、复核与证据边界')],
            [goto(37,'37–44'),t('Which directions recur?','哪些方向反复出现？'),t('Ranked findings and actual simulated adults','证据排序与模拟个体档案')],
            [goto(45,'45–46'),t('Does scale matter?','体型校正影响方向吗？'),t('Absolute length and scoring missing outcomes','绝对臂长、配对反例和缺失赋分')]],'toc dense'))


    page(4,basis,'A starting animal with missing parts','有缺失部位的基准动物',
        p('BHI 3033, known as Stan, supplies a specimen reference. The published inventory does not list a preserved forelimb for this animal '+ci('inventory')+'. The articulated reconstruction combines digital geometry, inferred segments and assumptions about the shoulder. A motion that clears these surfaces is evidence about the assembled model.',
          'BHI 3033 即 Stan，是本研究优先采用的标本参照。已发表的骨骼清单未列出这具标本的前肢'+ci('inventory')+'。带关节的重建组合了数字几何、推定节段与肩部假设。一个动作能否通过碰撞检验，只能直接说明这个组合模型的性质。')+
        picture(1,t('Plate 1. Reconstructed musculoskeletal reference with the forelimb test apparatus. Skeleton adapted from the digital material of Sellers et al. The red ellipsoid represents an imposed task.','图版 1　数字骨骼重建配以前肢装置。骨架改编自 Sellers 等的数字材料，红色椭球代表人为规定的任务。'),t('Body geometry and a grasping target','身体几何与抓持目标'))+
        table(t('Quantity|Reference|Basis','项目|基准值|依据'),[
            [t('Mass','质量'),'7,206.50 kg',t('Sum over 25 reconstructed parts','重建的 25 个节段求和')+ci('sellers scan')],
            [t('Body length / hip height','全长 / 髋高'),'12.532 / 2.986 m',t('Reconstruction in reference pose','基准姿势的重建值')],
            [t('Yaw inertia','偏航惯量'),'18,379 kg m²',t('Recomputed about the centre of mass','绕质心重算')],
            [t('Bite force scale','咬力尺度'),'24.27 kN',t('Bilateral moment / 67 cm lever','双侧合力矩除以 67 厘米力臂')+ci('bite')],
            [t('Muscle mass','肌肉质量'),'3,603.25 kg',t('Assumed 50% at reference','假设基准肌肉占一半')],
            [t('Field demand','野外能耗'),'152–470 MJ/d',t('Extrapolated analogues','类比外推')+ci('food_dme')]],'dense')+
        p('A separate parallel-axis check recovers 36 entries in the Snively et al. supplement to within 2.74 × 10<sup>−12</sup> kg m² '+ci('turning')+'. Those authors used different bodies and axes. Their adult estimate is not substituted for the inertia above. The Rowe study and its Abaqus catalogue '+ci('rowe rowe_catalog')+' inform the scope of cranial comparisons. We did not rerun those finite-element jobs.',
          '另行用平行轴定理复算 Snively 等的附表 36 项，最大绝对差小于 2.74 × 10<sup>−12</sup> kg m²'+ci('turning')+'。该研究采用不同身体与转轴，其成年值没有直接代入上表。Rowe 的研究和 Abaqus 目录'+ci('rowe rowe_catalog')+'用于界定头骨比较的范围，未重新运行其有限元任务。')+
        small('Source files   ·   results/anatomy/ancestor.json, data/raw/Snively-S3.csv and src/mechanics.py. Body position and inertia refer to this pose.','源文件　results/anatomy/ancestor.json、data/raw/Snively-S3.csv 和 src/mechanics.py。位置与惯量均与姿势有关。'))
    page(5,basis,'Borrowing a climate from real Earth','借用真实地球的环境序列',
        p('The reference follows eight moving sites across North America and northeast Asia. We sample monthly near-surface air temperature and precipitation from 19 HadCM3L-C slices, using a 220 km Gaussian scale and a 650 km cutoff on land '+ci('skeels skeelsdata')+'. We interpolate between 63.8 and 0.9 Ma and hold the nearest field beyond those limits.',
          '基准序列追踪北美与东北亚八个随板块移动的地点。我们从 HadCM3L-C 的 19 个时片提取月近地气温与降水，按 220 公里高斯尺度在 650 公里范围内对陆地加权'+ci('skeels skeelsdata')+'。在距今 6,380 万年至 90 万年之间插值，两端超出范围时延用最近的场。')+
        panel(1,climate,'Three of eight windows. Short ticks above A mark source times. Shading indicates held edges. B uses a climate-limited production function. C comes from a separate sea-level reconstruction. Smooth curves do not imply annual observations.',
              '八个窗口中的三个。A 上方短线指示原始模式时片，浅色带表示端点外推。B 为气候限制的生产力函数，C 来自独立海平面重建。连线不表示逐年实测。','results/earth/seasonal.csv, results/earth/hadcm3.csv')+
        p('Each of the 264 midpoints indexes one ecological exposure. Endpoint rows bring the input table to 266 ages per site. CENOGRID marine isotopes, PhanDA temperature estimates and relative sea level are distinct records '+ci('earth phanda miller sea')+'. A Miami-type temperature and precipitation limit supplies potential production '+ci('miami')+'. Herbivore abundance is simulated.',
          '264 个时间段各取中点作为一次环境输入。另存两个端点，每个地点共有 266 个年龄。CENOGRID 海洋同位素、PhanDA 气温估计和相对海平面是不同记录'+ci('earth phanda miller sea')+'。潜在生产力按 Miami 型气温和降水限制计算'+ci('miami')+'，植食者数量由模型产生。')+
        small('The 57.6 Ma grid has extreme monthly values above 60 °C. The omitted-slice and narrower-window challenges are retained. We have not resolved the cause of those extremes.','距今 5,760 万年的网格中有超过 60 °C 的极端月值。保留了删掉该时片和缩小取样窗口两种检验。异常成因尚未解决。'))
    page(6,basis,'Nine maps sit exactly at the shoreline','九张地图恰好卡在海岸线',
        p('On a coarse elevation grid, a path can depend on a cell coded exactly zero. We maximized the minimum elevation along a route, using four neighbours on the 1° maps '+ci('maps')+'. The bottleneck was above zero in two of 15 slices and exactly zero in nine. A coastline polygon test gave a different sequence '+ci('coast')+'.',
          '在粗高程网格上，一条通路可能取决于一个恰好标为零的格子。我们在 1° 地图上沿四邻格寻找最低点尽可能高的路径'+ci('maps')+'。15 个时片中，瓶颈高于零的有 2 个，恰好等于零的有 9 个。改用海岸多边形，得到的时序也不同'+ci('coast')+'。')+
        panel(2,gateway,'A, filled squares indicate routes in a diagnostic that includes 70 Ma for bracketing. The dash at 55 Ma indicates unavailable polygon data in this comparison. B, movement pulses shifted at fixed cumulative cross-region opportunity. The last and ever counts use all starts.',
              'A 中实心方格表示存在通路，7,000 万年时片用于夹定边界。5,500 万年处的短线表示本项比较缺少多边形数据。B 在累计跨区机会不变的条件下平移通行窗口，末次与曾经出现均以全部起点为分母。','results/earth/gateway.csv, results/earth/coast_vectors.csv, '+WORLDS+'geography/cells.csv')+
        p('With earlier versus later cross-region pulses, 579 versus 740 of 768 assignments held eastern recruits at the endpoint. Both retained the focal guild in 753. Eastern means Siberia or Amur. Each rule spans six ecological settings. The experiment isolates the timing of access in this graph. Actual clade exchanges provide context only '+ci('bering exchange')+'.',
          '跨区窗口前移与后移时，768 次分配中末次在东部仍有后代的分别是 579 次和 740 次，两组在任意地区仍延续的都是 753 次。东部指西伯利亚或黑龙江流域。每种规则覆盖六组生态条件。这个对照分离了网络中的通路时机，真实类群交换只作背景'+ci('bering exchange')+'。')+
        head('Can climate stand in for vegetation?','气候能否代替植被？')+
        p('A climate classifier trained on 329 open or closed locality labels '+ci('andermann anddata')+' scored a pooled AUC of 0.721 with both publication and 10° tile held out. The within-group score was 0.532. The primary model therefore treats woody cover as a stipulated response. A fitted analogue is one of 13 environmental scenarios.',
          '用 329 个开阔或郁闭地点标签训练气候分类器'+ci('andermann anddata')+'，同时留出文献来源和 10° 区块时，合并 AUC 为 0.721，组内仅为 0.532。主模型把木本覆盖率列为假设响应。拟合的植被类比是 13 套环境情景之一。'))


    page(7,model,'Four guilds can change together','四类群如何一起变化',
        p('The focal population starts with 40 units on the northern Great Plains. In each of eight regions the reference community starts with 30 rival units, 90 lighter prey groups and 84 heavier prey groups. Maximum capacities per region are 64 for each predator and 128 for each prey guild. Slots represent breeding opportunities. Prey groups are not single herbivores.',
          '目标谱系从北部大平原的 40 个繁殖单元出发。基准群落的八个地区各有 30 个竞争捕食者单元、90 组较小猎物和 84 组较大猎物。每个地区每种捕食者最多 64 个繁殖单元，每类猎物最多 128 组。单元表示繁殖机会。不能把猎物组数直接换算成植食动物只数。')+
        cap(t('<b>Table 1.</b> Independent coordinates permitted to segregate in the full community screen.','<b>表 1</b>　主群落筛选允许分别遗传和变异的连续性状。'))+
        table(t('Per predator|Count|Inherited coordinates','每类捕食者|数量|遗传坐标'),[
          t('Body|3|Log mass, head breadth, residual distal leg length','体型|3|对数体重、头宽、后肢远端长度残差'),
          t('Forelimb|4|Length, muscle area, excursion, grip retention','前肢|4|长度、肌肉截面积、活动范围、抓持保持能力'),
          t('Teeth|3|Crown height, width, curvature','牙齿|3|齿冠高度、粗细、弯曲程度'),
          t('Tail and neck|5|Tail length, radius and muscle fraction, neck length and muscle area','尾、颈|5|尾长、半径、肌肉比例、颈长与颈部肌肉截面积'),
          t('Exterior and senses|4|Insulated fraction and depth, visual and olfactory acuity','体表与感官|4|保温覆盖率与厚度、视觉与嗅觉灵敏度'),
          t('Behaviour|7|Update gain, retention, prey preference, pursuit persistence, detour, social attention and carrion effort','行为|7|更新率、保留度、猎物偏好、追击意愿、绕行、同伴信息关注度与食腐投入'),
          t('Per prey guild|5|Mass, defence, vigilance, escape capacity and diet','每类猎物|5|体重、防御投入、警觉、逃逸能力和食性')],'left dense',lines=(6,))+
        p('The full design has 26 + 26 + 5 + 5 coordinates. The two predator guilds share the same mechanical options. The rival begins with a smaller body and different preferences. Neither is a named modern species. Fixed guilds can lose abundance or disappear. No lost global guild returns in the baseline. Local immigrants can recolonize an empty patch.',
          '完整群落有 26 + 26 + 5 + 5 个坐标。两类捕食者可使用同一套力学机制，竞争者起始体型更小，偏好不同。它们没有被指定为现代物种。固定性状的类群也可以衰退或消失。基准中，全域灭绝不可逆，局部空缺可以由迁入者重新填补。')+
        head('Inheritance and limits','遗传与限制')+
        p('Each recruit samples a source by weighted output and dispersal. Two parent draws use the source’s reproductive weights. Independent bits select one parental value per coordinate. Centred, approximately unit-variance triangular noise is scaled by a trait-specific step. Proposed values reflect at both limits. Initial spread uses the same noise family. No measured genetic covariance or heritability is implied.',
          '每个新单元按各地繁殖输出与迁移概率抽取来源，再按当地繁殖权重抽取两名亲本。每个坐标用一个随机比特选择亲本值。加上均值为零、方差近似为一的三角形噪声乘以性状步长，越界时反射。初始变异使用同类噪声。没有声称这些参数是实测的遗传率或遗传协方差。')+
        p('Insulation and sensory anatomy have fossil context '+ci('scales sense scent')+'. We treat their whole-body coverage, neural costs and benefits as uncertain. Shared-control variants add movement-axis and limb-segment allocation. The escape model adds one coordinate per prey guild. These variants have separate definitions.',
          '体表和感官有化石研究可供参考'+ci('scales sense scent')+'。全身覆盖、神经成本与行为收益仍有较大不确定性。前肢争夺实验另加运动轴和骨段分配，逃逸实验为每类猎物增加一个策略坐标，两者有各自的定义。')+
        small('Bounds, founders and step sizes   ·   results/ecosystem/genes.csv. Cohort update   ·   src/arena.h and src/ledger.h.','上下界、初值和步长见 results/ecosystem/genes.csv。更替过程见 src/arena.h 和 src/ledger.h。'))
    page(8,model,'A body must pay for its meals','取食收益如何支付身体成本',
        p('Let s = (M/M₀)<sup>1/3</sup> denote linear scale and b the head breadth factor after size adjustment. Segment masses are reallocated at fixed individual M. Trunk and limb budgets change as the head, neck, tail, insulation and forelimbs change. Within each candidate the centre c and inertia I are reconstructed from segment positions and central inertias.',
          '令 s = (M/M₀)<sup>1/3</sup> 表示长度尺度，b 表示校正体型后的头宽倍数。每名个体在给定总重 M 下重新分配节段质量。改变头、颈、尾、保温层和前肢会牵动躯干与肢体预算。由各节段位置和自身惯量重算质心 c 与全身惯量 I。')+
        eq('c = ∑ m<sub>i</sub> r<sub>i</sub> / M &nbsp; , &nbsp; I = ∑ [ I<sub>i</sub> + m<sub>i</sub> (‖d<sub>i</sub>‖² 1 − d<sub>i</sub> d<sub>i</sub><sup>T</sup>) ] &nbsp; , &nbsp; d<sub>i</sub> = r<sub>i</sub> − c','1')+
        p('Here 1 denotes the identity matrix. The working bite scale is 24.272 (s b)² kN. Tooth pressure, penetration, extraction, fracture proxy and wear enter separately. A turn and a pursuit use simplified load and travel costs. Posture lookup constrains the additional forelimb contribution. Length, leverage, mismatched attachments and engagement injuries incur costs. The resulting attack is probabilistic.',
          '式中 1 为单位矩阵。工作咬力尺度为 24.272 (s b)² 千牛。齿压、穿刺、抽拔、碎骨代理和磨损分别参与计算。转向和追逐采用简化载荷及行程成本。姿势查表限制前肢的附加作用。长度、杠杆、附着不匹配和接触伤害都会产生代价。最终捕获仍为概率事件。')+
        head('Food accounting','食物收支')+
        p('Fresh intake per kill is capped at c<sub>m</sub>M₀(M/M₀)<sup>0.75</sup>. Duplicate hits share a finite source. Effort e over D days can bid for 50 D e (M/M₀)<sup>0.75</sup> kg from the residue, subject to competing bids and a background sink. This replaces a pilot in which asking for more food could reward an expensive body. Scavenging assumptions are varied '+ci('body_scav activity')+'.',
          '单次捕获可取的鲜肉上限为 c<sub>m</sub>M₀(M/M₀)<sup>0.75</sup>。同一猎物遭多次命中时共同分账。食腐投入 e 在 D 天内可向残余池申请 50 D e (M/M₀)<sup>0.75</sup> 千克，并受其他申请与背景消耗限制。早期方案可能让能耗高的身体因索取更多而获益，故更改了这条规则。另测不同食腐假设'+ci('body_scav activity')+'。')+
        p('Define adequacy a as usable energy taken divided by expenditure, C as the sum of injury, load and developmental charges, N as local predator count, f as fecundity and m as a maturation exponent. At 24 decisions the output weight is',
          '用可得能量除以消耗得到充足度 a。C 汇总伤害、载荷与发育成本，N 是当地捕食者总数，f 为繁殖系数，m 为成熟代价指数。每生 24 次决策时的繁殖权重为')+
        eq('w = 4.25 f  a / (0.85 + a) &nbsp; exp[−C − 0.12 N / 64 − m log(M / M₀)]','2')+
        p('With aggregate incoming weight B in a guild of capacity K, each slot fills with probability 1 − exp(−B/K). Weights are quantized before routing. Prey output depends on shared plant supply, predation, maintenance and thermal stress. The net energy terms extrapolate physiological analogues. No digestive or reproductive life table is fitted.',
          '把某一类群经迁移汇入的权重记作 B，容量记作 K。每个槽位的填充概率为 1 − exp(−B/K)。迁移前先将权重量化。猎物输出取决于共享植物资源、捕食、维持及冷热压力。能量项来自生理类比外推，未拟合完整的消化和繁殖生命表。')+
        aside('<b>Scope of mechanics.</b> The large community runs use reduced mechanical equations. Only designated checks solve continuous motions or contact forces. Each challenge states which approximation it replaces.',
          '<b>力学分辨率。</b> 大批量群落计算使用简化方程。只有指定复核求解连续运动或接触力。每项复核都需说明它替换了哪一条近似。'))
    page(9,model,'Memory ends with the individual','记忆随个体消失',
        panel(3,stages,'Information flows during a life. The feedback used to update route preferences precedes the final settlement of duplicate claims. Recruits inherit propensities. Every memory starts empty.',
          '经验在一生中的流向。更新路线偏好的反馈先于重复索取的最终结算。新个体遗传倾向，各自的记忆从空白开始。','src/behaviour.h, src/animal.h, src/arena.h, src/ledger.h')+
        p('There are four action values Q, one per prey guild and route. At an opportunity the animal discounts the stored values by 0.72 + 0.28 r, where r is inherited retention. It uses noisy cues, preferences and recent payoffs to select prey, take a direct or indirect approach, and continue or abandon a pursuit. The relevant value updates after an eligible experience with reward u.',
          '每个猎物类群与路线组合有一个动作值 Q，共四个。每次机会先按 0.72 + 0.28 r 折减旧值，r 是可遗传的保留度。个体结合含噪线索、先天偏好与近期回报，选择猎物、直接接近或绕行，以及继续或放弃追逐。符合反馈条件时，用回报 u 更新相应动作值。')+
        eq('Q ← Q + g(u − Q) &nbsp; &nbsp; , &nbsp; &nbsp; g<sub>peer</sub> = 0.52 g h','3')+
        p('Gain g, retention r and attention to a neighbour h incur a relative daily surcharge 0.065g² + 0.042r² + 0.032h². The developmental term adds 0.062g + 0.035r + 0.026h. Visual and olfactory allocation carry additional costs. These coefficients are hypotheses. Food, work and injury shape the reward. No direct intelligence multiplier enters capture.',
          '更新率 g、保留度 r 和关注同伴的程度 h 对日常预算增加 0.065g² + 0.042r² + 0.032h² 的相对负担，发育项增加 0.062g + 0.035r + 0.026h。视觉和嗅觉另有成本。这些系数均为假设。食物、机械功和伤害影响回报。模型没有把智力设为捕获率乘数。')+
        small('A peer can provide a weighted observation. No joint plan, teaching, language or group hunt is simulated. A fixed environmental pattern may still reverse halfway through a life.','同伴可以提供加权观察。没有模拟共同计划、教学、语言或协同围猎。某些环境允许原有规律在个体生命期中途逆转。'))
    page(10,model,'Which observations count as replicates?','怎样计算独立重复？',
        p('We froze local protocols in stages. Earlier results informed later tests, including two deliberately selected arm settings. A local timestamp or archived script does not constitute public preregistration. The reported intervals address named contrast families. They do not adjust for every choice across the project.',
          '实验方案按阶段在本机冻结。前期结果影响了后续设计，包括有意选出的两个前肢场景。本地时间戳和脚本归档不能充当公开预注册。所报区间校正了列明的比较族，没有为整个项目中的全部选择统一校正。')+
        cap(t('<b>Table 2.</b> Design units. Identifiers follow the executable and protocol archive.','<b>表 2</b>　设计单位。标识符与可执行文件和方案档案对应。'))+
        table(t('Study|Allocation|Unit of uncertainty','研究|分配方式|误差单位'),[
         t('BR · clock|5 laws × 4 clocks × 32|Founding draw','BR 时间|5 规则 × 4 时钟 × 32|创始抽样'),
         t('BK · communities|1,020 settings × 128|History within setting','BK 群落|1,020 条件 × 128|条件内历史'),
         t('BP8 · sweep|2 × 3 × 4,096|Paired key','BP8 运动空间|2 × 3 × 4,096|配对键'),
         t('BP9 · force|3 × 9 × 1,024|Paired key','BP9 承载|3 × 9 × 1,024|配对键'),
         t('CC2 · food|6 strata × 6 rules × 4,096|Key within stratum','CC2 食物|6 分层 × 6 规则 × 4,096|分层内配对键'),
         t('CH · escape|10 rules × 4,096|Paired key','CH 逃逸|10 规则 × 4,096|配对键'),
         t('BQ11 · home|8,192 attempted pairs¹|Pair of histories','BQ11 本地|8,192 对尝试¹|两条历史组成的一对'),
         t('CT · movement|3,584 attempted blocks¹|Block of four histories','CT 迁移|3,584 组尝试¹|四条历史组成的一组')],'left dense')+
        small('¹ Main comparison. Sensitivity sets, donor preparation and recipients are counted separately. A paired key shares indexed random draws across interventions. It does not guarantee identical events after a population changes.','¹ 仅列主要比较。敏感性组、提供创始者的历史与接收历史分开统计。配对键让不同干预共用相同位置的随机抽数，种群改变后事件仍可分叉。')+
        p('For persistence, let D be the treated minus control indicator, averaged over directions before analysis where relevant. Estimate its mean and sample standard error across keys. For equally weighted strata, sum the within-stratum variances of the means divided by the square of the stratum count. Use Welch degrees of freedom. Intervals use two-sided t quantiles with 0.05 divided by the stated family size. They are approximate.',
          '延续指标以处理减对照得到 D。移植实验先在组内对两个方向取平均，再跨组求均值和样本标准误。等权分层时，将各层均值方差相加，除以层数的平方，再使用 Welch 自由度。近似同时区间用双侧 t 分位数，每项误差预算为 0.05 除以该族比较数。')+
        p('For rare binary differences we instead bound the probabilities of a gain and a loss separately by binomial inversion '+ci('clopper')+'. Subtract opposite limits with 0.05/(4m) per tail for m contrasts. This conservative procedure retains uncertainty even with no discordant pairs. We never treat empty adult populations as animals with zero-length arms.',
          '罕见二元事件分别用二项分布反解获益与受损的概率界'+ci('clopper')+'，再把两组相反端点相减，每尾为 0.05/(4m)，m 是比较数。即使没有不一致配对，保守算法也保留不确定性。没有成体的历史不会被算作臂长为零。')+
        small('Random draws use Philox4x32-10, including a 23-bit midpoint uniform grid '+ci('philox')+'. Matching controls sampling noise. It cannot remove structural uncertainty.','随机数使用 Philox4x32-10，均匀抽数取 23 位中点格'+ci('philox')+'。配对有助于降低抽样噪声，无法消除结构不确定性。'))


    page(11,size,'Even the direction of mass change can reverse','连体重变化的方向也可能相反',
        p('The original three-trait test holds a single patch and 88 resource classes fixed in definition. A hunt has two stages with probabilities P and Q. Matching only PQ permits different responses to a larger body. Even when both means are matched, hidden variation in one stage can change the response. For a log-odds shift δ applied to each opportunity with probability p and mean P,',
          '原三性状检验采用一个斑块，保留 88 个资源类别的定义。一次狩猎经历概率为 P 和 Q 的两个阶段。只匹配总成功率 PQ 时，不同机制可对更大个体产生不同响应。即使两个阶段均值也相同，某一阶段的隐藏异质性仍能改变响应。令每次机会的成功率为 p，均值为 P，并对其对数胜算施加位移 δ，有')+
        eq('∂ E[logistic(logit p + δ)] / ∂δ |<sub>δ=0</sub> &nbsp; = &nbsp; P(1−P) − Var(p)','4')+
        panel(4,clocks,'Each stack of four gives clock scenarios of 17, 19.1, 21.7 and 28 years per replacement, from top to bottom. Bars show individual 95% t intervals across 32 founding draws per point. The minus and plus signs label alternative responses selected to challenge the initial slope.',
            '每行自上而下为每次更替 17、19.1、21.7、28 年的时钟情景。每点汇总 32 次创始抽样，横线为单项 95% t 区间。正负号表示为挑战初始斜率而选择的响应方案。',ENDS+' · BR')+
        p('At 19.1 years, alternative factorizations of the same ancestral success rate yielded 6.30 and 8.09 t. Putting variance equal to 0.25 of Bernoulli variance in only the second versus only the first stage yielded 6.64 and 7.56 t. Both comparisons straddled the reference on all four clocks. All 640 runs reached the end.',
          '在 19.1 年时钟下，祖先总成功率相同的两种分解得到 6.30 与 8.09 吨。把伯努利方差的 25% 分别只放在第二阶段或第一阶段，得到 6.64 与 7.56 吨。两组对照在四种时钟下都分处基准两侧。640 条历史均到达终点。')+
        p('Reported mass averages the final 12 half-million-year bins within each run. Across 132 bins the process repeats a stationary rule, with no continental history. Calendar scenarios illustrate the effect of replication depth. The demographic audit in companion 01 explains why a published 61.3-year example was dropped from this comparison '+ci('vitals growth')+'.',
          '所报体重在每条历史内汇总最后 12 个、每个 50 万年的时间段。全部 132 段使用同一定常规则，未输入大陆变化。时钟仅检验重复深度的影响。配套论文 01 的人口学复核解释了本对照排除文献中 61.3 年情景的原因'+ci('vitals growth')+'。'))
    page(12,size,'The other animals change the answer','其他动物也会改变答案',
        panel(5,branches_map,'Darker cells indicate higher mass. Each has 128 starts. Means use 8,994 of 9,216 assignments with final adults. Food settings change several parameters together.',
          '每格从 128 条历史开始。只对最后一次暴露时仍有成体的历史求体重均值。9,216 次分配中有 8,994 次满足条件。深色表示较大体重。三种食物条件同时改变了多个参数。',ROWS+'community.csv')+
        p('Under scarce food and stable routes, evolving prey shifted mean mass from 7.29 to 10.02 t without rivals and from 7.96 to 10.67 t with evolving rivals. Updating gain fell in both comparisons. The histories contributing adults can change too.',
          '在食物稀缺且路线信息稳定时，没有竞争者的组允许猎物演化后，平均体重由 7.29 变为 10.02 吨。有可演化竞争者时由 7.96 变为 10.67 吨。两组的更新率都下降。这里比较的是条件均值，群体成员变化和性状分布变化都可能有贡献。')+
        table(t('Cell|Prey|Rival|Focal¹|Rival¹|Adults²|Gain|Retain','格号|猎物|竞争者|目标¹|竞争者¹|成体²|更新|保留'),[
            [str(k),t('Free','演化') if h else t('Fixed','固定'),t(*r),str(int(g.recruited)),str(round(g.rival_end*128)) if k not in (517,531) else '—',str(int(g.adult_present)),f"{g['focal.learn']:.3f}",f"{g['focal.retain']:.3f}"]
            for k,h,r in [(517,0,('None','缺席')),(531,1,('None','缺席')),(545,0,('Fixed','固定')),(559,1,('Fixed','固定')),(573,0,('Free','演化')),(587,1,('Free','演化')),(581,1,('Free','演化'))]
            for g in [file('community').set_index('cell').loc[k]]],'dense',lines=(6,))+
        small('¹ Terminal presence out of 128. ² Histories with exposed adults. Gain and retention use these histories. In cell 581 only the original three focal coordinates can vary. All other rows permit 26. The comparison changes 23 coordinates at once.',
          '¹ 末次补充后仍有目标或竞争者的历史数，分母 128。² 最后仍有暴露成体的历史数，也是更新率和保留度的分母。581 只开放原三个目标性状，其他行开放 26 个。一次改变 23 个坐标，不能分摊为单项效应。'))
    page(13,size,'How a longer arm can shrink in relative terms','绝对臂长增长，相对臂长却缩短',
        p('Define L as the arm length factor beyond isometry. An adult with M = 1.5 M₀ and L = 0.95 has a physical arm about 1.087 times the reference. We calculate the product within individuals before averaging within and then across histories.',
          '用 L 表示扣除体型等比例变化后的臂长倍数。一名体重为基准 1.5 倍、L 为 0.95 的成体，其绝对臂长约为基准的 1.087 倍。计算时先对每名个体求乘积，再在历史内、历史间依次平均。')+
        eq(t('absolute length ratio','绝对臂长比')+' = L (M / M₀)<sup>1/3</sup>','5')+
        panel(6,arms,'Each connector joins two estimates for one of 72 settings. An endpoint left of 1 is shorter than the reference. The same adult histories enter both quantities. Neither value alone establishes useful force at the hand.',
              '每条细线连接同一条件的两个估计值，共 72 组。落在 1 左边表示短于基准。两种算法使用同一批成体历史。单看任一指标都不能证明手部可提供有效力量。',ROWS+'community.csv')+
        p('All 72 means of L were below one. Absolute length was higher in 24 of 24 usual settings, 12 of 24 scarce settings and none of 24 delayed settings. In the 12 communities with all four guilds evolving, 1,493 of 1,536 assignments retained focal recruits. Only 19 retained recruits and crossed all three arm thresholds defined on the next page.',
          '全部 72 组的 L 均值都小于 1。绝对臂长超过祖先的条件，在常规组为 24/24，稀缺组为 12/24，延迟组为 0/24。只看四个类群都能演化的 12 组，1,536 次分配中有 1,493 次仍有目标后代，只有 19 次同时跨过下一页定义的三道前肢门槛。')+
        aside('<b>Boundary warning.</b> With ordinary information and usual food, the fully evolving community reached 12.56 t on average. At final recruitment a mean 16.6% of focal units lay within one mutation scale (0.052 log units) of the upper mass limit. The delayed economy gave 7.37 t and 2.4%. The high value is sensitive to the cost law and the allowed range.',
          '<b>上界警告。</b> 常规食物和默认信息下，全演化群落平均达到 12.56 吨。末次补充的目标单元，平均 16.6% 距体重上界不足一个变异尺度，即 0.052 个对数单位。换用延迟条件后为 7.37 吨和 2.4%。高体重受到成本函数和允许范围的影响。',True))


    page(14,grip,'An arm that reaches may add little force','够得到，不等于能多承受载荷',
        p('Joint redevelopment requires terminal recruitment and three means among the last exposed adults. Size-adjusted length L ≥ 1.25, contractile area A ≥ 1.20 and grip G > 1. Different adults can supply each mean. This threshold is a study convention. In the 72-setting screen it is a descriptive reanalysis. The following experiments tested this criterion prospectively within their stated settings.',
          '联合强化要求末次仍有后代，且最后一批暴露成体的三个均值同时达标。校正体型后的臂长 L ≥ 1.25，肌肉截面积 A ≥ 1.20，抓持倍数 G > 1。不同个体可分别抬高均值。这个人为门槛在前述 72 组中用于事后描述，在下面各自列明条件的实验中事先设定。')+
        panel(7,sweep,'Differences from assistance off. Each row gives the joint-event count under each rule. Two niches were selected after an earlier screen. Panel A uses eight simultaneous comparisons. B uses 24 and fresh keys. Additional support requires teeth plus hands to meet a directional load that teeth alone cannot meet in the sampled pose.',
              '均为相对关闭辅助的差异，右侧是两种规则下联合事件的次数。A 中两种环境来自前期筛选，同时校正 8 项比较。B 使用新随机键并校正 24 项。额外承载要求同一取样姿态下牙齿单独不够、加上前肢后足以抵住指定方向的力。',ENDS+' · BP8, BP9 · exact_lo, exact_hi')+
        p('In setting 1269, the liberal policy increased joint frequency by 2.83 points [1.67, 3.98]. Its persistence effect was only +0.15 [−0.32, 0.61]. In 1825 those changes were +1.71 [0.08, 3.34] and +5.62 [2.94, 8.28]. The rival retained ordinary tactics but could not assist with its hands.',
          '条件 1269 的宽松政策使联合频率提高 2.83 个百分点 [1.67, 3.98]，延续率仅增加 0.15 [−0.32, 0.61]。条件 1825 的两项变化为 +1.71 [0.08, 3.34] 和 +5.62 [2.94, 8.28]。竞争者保留常规策略，但不能用前肢辅助。')+
        p('In the fresh 1269 cohort, clearance alone still gave 31 versus 10 joint events. Requiring incremental load gave 7 or 8 versus 10. All six primary joint intervals in B included zero. The test allows one sampled posture, assumes friction 1 and ignores many possible grasps. It cannot establish impossibility.',
          '在新的 1269 样本内，仅检查运动空间仍为 31 次对 10 次。要求额外承载后为 7 或 8 次对 10 次。B 的六个主要联合区间都包含零。检验只考察一个被选中的姿态，摩擦系数设为 1，尚有多种抓持方式没有覆盖。'))
    page(15,grip,'A task can change after first contact','第一次接触之后，任务会改变',
        twoplates(13,14,t('Plate 2. Two simulated shoulder-axis choices. The test object, mechanical limits and symmetric motion are assumptions. See companion 02 for the full continuous search and proofs.',
                          '图版 2　两种模拟肩部转轴。测试物、力学上限与镜像动作均属设定。连续搜索与证明详见配套论文 02。'))+
        head('How many motions must be available?','需要多少种动作？')+
        p('An animal may need to select a movement before it feels a load. In a separate rigid model, both forelimbs move until contact. We require an axis that works throughout every mass compatible with one reading, at fixed density, a 10 mm shoulder clearance and the specified joint limits. Searching a continuous direction cone gives these conditional bounds.',
          '动物可能要在感受到重量之前选动作。另一套刚体模型中，双前肢运动到接触为止。对同一个读数可能对应的全部重量，所选转轴都必须有效。密度固定，肩部间隙设为 10 毫米，关节力矩有上限。连续方向锥搜索给出以下条件界。')+
        table(t('Information before load transfer|Requirement over 30–80 kg','载荷转移前可用的信息|覆盖 30 至 80 千克所需条件'),[
            t('Exact reading|Two axes suffice and are necessary','读数准确|最少两种转轴'),
            t('Reading error up to 6 kg|At least four, with a four-axis witness','读数误差不超过 6 千克|最少四种，已有构造'),
            t('Also 0.1° execution error|No first-try guarantee','再允许 0.1° 执行误差|无法保证首次成功'),
            t('Supported touch before transfer¹|Two suffice again','转移前允许有支撑的触探¹|两种又已足够')],'left dense')+
        small('¹ Under the stated feedback and loading rules. A change below 0.2% in one assumed elbow limit can change the minimum. These bounds do not establish dinosaur motor repertoire size.',
              '¹ 仅适用于指定反馈和加载规则。假设肘部上限改变不到 0.2% 即可改变最少动作数。不能据此判断恐龙实际掌握几个动作。')+
        head('Two teeth share one closing moment','两枚牙齿共享一个闭颌力矩')+
        p('Companion 03 reproduces 69 bite forces '+ci('bite')+'. At 25 mm depth, 23 of 56 observed same-skull pairs can each pass 65 MPa in separate tests. None does so simultaneously under that scalar allocation. The best common bound is 49.34 MPa. Staggering depth to 25 and 13 mm permits six of 112 ordered pairs. Different force calibrations can change the answer '+ci('bfcorr')+'. This is a limit on mean pressure, with no fracture-propagation model.',
          '配套论文 03 复算了 69 项咬力'+ci('bite')+'。在深度 25 毫米处，同一头骨内 56 对已知齿形中有 23 对能各自单独超过 65 兆帕。在该标量力矩分配下，同时达到的为零，最高共同上限是 49.34 兆帕。改成 25 和 13 毫米的错深，112 个有序组合中有 6 个达标。换用其他咬力标定也可能改变答案'+ci('bfcorr')+'。这是平均压力上限，没有模拟裂纹扩展。')+
        aside('The two tests isolate mechanical constraints. The community simulator uses selected approximations. The exact axis certificates do not enter its reproductive weights.',
              '两项检验分别研究力学限制。群落模拟器使用选定的近似，精确转轴证明没有直接代入繁殖权重。'))


    page(16,learning,'Protecting food after a successful bite','咬住之后，能否保住食物？',
        p('Here the task changes. A second predator can take a share from an existing claim. With n local rival slots occupied, the chance of a challenge is 1 − (1 − n/64)⁴. A successful hold can protect a parcel. Otherwise the withdrawn mass, adjusted for duplicate claims, goes to the other guild in equal local shares. Both guilds may change limb allocation and axis. Only focal task access is switched.',
          '这里换成另一项任务。竞争者可以从已获得的份额中夺食。当本地有 n 个竞争者单元时，被挑战概率为 1 − (1 − n/64)⁴。抓持成功可以保护一份食物。未保护住的部分经重复索取折减后，由另一类捕食者在本地平分。两类都可以改变前肢骨段分配与转轴。本项只改变目标谱系能否动用前肢护食。')+
        panel(8,contest,'Four equally weighted strata cross 60° and 70° initial excursions with a fixed 60 kg or mixed 40–90 kg task. Each stratum has 4,096 paired keys. The first row uses the ordinary information policy. The next two use handling access. The last two subtract the corresponding comparison without access.',
              '四个等权分层由 60°、70° 初始活动范围分别配合固定 60 千克或混合 40 至 90 千克的任务组成。每层 4,096 个配对。第一行使用正常信息策略，第二和第三行允许护食，末两行再减去无护食权限时的同一比较。',ENDS+' · CC_main')+
        p('There were 15,299 persisting lineages with access and 15,167 without. Gains in 553 pairs and losses in 421 give a net 132. At 40°, the separate low-excursion comparison was +0.04 points [−0.09, 0.17] across 8,192 keys. No extra policy benefit from the interaction was resolved in either pooled group.',
          '允许护食时有 15,299 条谱系延续，关闭时有 15,167 条。553 对由消失变为延续，421 对相反，净增 132 条。单列的 40° 小活动范围组有 8,192 个配对，差异为 +0.04 个百分点 [−0.09, 0.17]。两组汇总中都没有检出明确的额外策略交互收益。')+
        aside('The access contrast in change of L was +0.00028 [−0.00125, 0.00181] in the expanded strata, assigning zero change to a missing final adult group (165 secondary comparisons). Protecting food improved persistence here. An increase in inherited length remains unresolved.',
              '扩展组内，开关护食对 L 变化量的差为 +0.00028 [−0.00125, 0.00181]。末期缺少成体时按零变化处理，共校正 165 项次要比较。这些条件下护食有助延续，是否促使遗传臂长增加仍不确定。'))
    page(17,learning,'An effective memory can still be too costly','有用的记忆也可能太昂贵',
        p('A disabled controller still charges for updating capacity but sets the effective gain to zero. A silent controller temporarily sets gain, retention and social attention to zero during feeding and recalculates costs. Its inherited values are restored before transmission. The first comparison measures usable information at a sunk cost. The second includes the expression costs and other consequences of suppressing those three traits.',
          '付费禁用组仍为更新能力付费，有效更新率设为零。静默组取食时暂时把更新率、保留度、同伴关注度清零，重新计算成本，在遗传之前恢复原值。前一种比较衡量成本已付时能利用的信息，后一种同时包含表达成本及抑制这三个性状引起的其他变化。')+
        panel(9,stresses,'Rows of matched interventions at a 60° starting excursion and mixed task. Conditions share random keys and are sorted once by the net estimate. Intervals adjust for 260 comparisons. Rust indicates a negative interval, teal a positive interval and grey an interval including zero.',
          '两排分别表示两种配对干预，初始活动范围 60°，混合任务。各条件共用随机键，统一按净效应排序。区间校正了 260 项比较。砖红色表示区间为负，青色为正，灰色包含零。',ENDS+' · CC_stress')+
        p('With handling access, the expanded main panel retained 14,273 lineages under silence and 11,651 under paid disabling, out of 16,384 each. Relative to these controls the active policy gained 6.26 and 22.27 points. Across stress settings, the paid advantage was positive in 48, the net advantage positive in 23 and negative in one.',
          '扩展主组允许护食时，静默与付费禁用各有 16,384 条历史，分别延续 14,273 条与 11,651 条。正常表达相比两者分别提高 6.26 和 22.27 个百分点。压力测试中，付费后利用信息的优势有 48 组为正，净效应有 23 组为正、1 组为负。')+
        p('Unpredictable routes gave a net −10.94 points [−17.82, −4.05]. The paid contrast was +4.30 [−3.01, 11.61]. None of the 52 handling-access intervals excluded zero. These are scenarios chosen for stress testing. Their proportions are not estimates of habitat frequencies.',
          '路线不可预测时，净效应为 −10.94 个百分点 [−17.82, −4.05]，付费对照为 +4.30 [−3.01, 11.61]。52 个护食权限区间均包含零。这些条件为压力测试而挑选，其占比不能解释成真实栖息地的频率。'))
    page(18,learning,'Prey can change the information on offer','猎物会改变可供学习的信息',
        p('Each prey unit now inherits z ∈ [−1, 1]. The local route is favourable with probability (1 + z)/2. Predators cannot see z. When the tactic is attached, the target supplies z. When borrowed, a random live unit in the same guild and patch supplies it. The animal paying the predation debit stays the target. Borrowing also breaks correlations with other traits.',
          '每个猎物单元现在遗传一个 z ∈ [−1, 1]。当地基准路线有利的概率为 (1 + z)/2。捕食者看不到 z。策略归属组使用目标自身的 z，借用组则从同地同类活体随机借一个 z。被捕食的损失仍由本次目标承担。借用还会破坏 z 与其他性状的相关性。')+
        eq('X = (E z)² &nbsp; , &nbsp; W = 1 − E(z²) &nbsp; , &nbsp; V = E(z²) − (E z)² &nbsp; , &nbsp; X + W + V = 1','6')+
        panel(10,evasion,'A, illustrative tendencies. A column is a prey unit and colours indicate alternative routes. B, paired interaction in 4,096 histories, both predators active versus both paid but disabled. Each difference compares attached with borrowed. Intervals adjust for 12 comparisons.',
            'A 为原理示意。每列是一个猎物单元，颜色区分两种路线。B 为 4,096 个配对中的交互作用。两类捕食者同时正常更新或同时付费禁用，各自比较策略归属减去借用。区间校正了 12 项比较。',ENDS+' · CH_main')+
        p('For two independent offers from a single occupied patch and guild, X is twice the probability of a matching favourable route minus one. We average by local abundance within guild, then equally across prey guilds. A missing guild scores zero in all three components. The decomposition in (6) applies within occupied groups.',
          '在同地同类有猎物的情况下，独立抽取两次，X 等于有利路线相同的概率乘二再减一。类群内先按地区数量加权，两类猎物再等权平均。某类消失则三个分量都记零。式 (6) 的恒等关系适用于有成员的群体。')+
        p('The late X interaction was −0.0190 [−0.0238, −0.0142]. The persistence interaction was −0.20 points [−2.63, 2.24]. Of 26 challenges with 2,048 keys each, 21 supported a negative X interaction. Neither persistence interaction was resolved in any challenge. When contact depended on pursuit trajectories, all six late X intervals included zero (S6). Experiments with living predators provide a point of comparison '+ci('acara')+'.',
          '后期 X 的交互作用为 −0.0190 [−0.0238, −0.0142]，延续率交互作用为 −0.20 个百分点 [−2.63, 2.24]。26 项挑战各用 2,048 个配对，21 项支持 X 的交互为负。两种延续率交互作用均未能确定。改由追逐轨迹判定接触后，六个后期 X 交互区间均包含零（S6）。现生捕食者实验可作参照'+ci('acara')+'。'))


    page(19,movement,'Much of the benefit travels with the founders','优势大多随创始者一起迁移',
        p('After 132 exposures we paired independently evolved communities under the same forcing. Each donor had to supply six live focal units sampled without replacement from all occupied regions. We removed the focal lineage from both hosts but retained their rivals and prey. We then introduced six local, foreign or naive founders at the same Plains site. Each recipient ran for 264 further exposures on the study sequence.',
          '经过 132 次暴露，在相同外部条件下独立演化的两个群落组成一对。每个来源必须能从全域现存目标单元中不放回抽出六名。清除两边原有的目标谱系，保留竞争者与猎物。随后分别引入六名本地、外来或祖先型创始者，都从同一大平原地点开始。每个接收群落按该实验序列再经历 264 步。')+
        panel(11,donors,'Whole controller. Of 8,192 attempted pairs, 7,625 could supply six founders from both origins. Each eligible pair contributes two directions, analysed as one unit. Counts were 14,607, 14,484 and 2,628 of 15,250 respectively.',
          '正常使用信息。8,192 对中，7,625 对的两边都能提供六名创始者。每个合格配对给出两个方向，合并成一个误差单位。15,250 次方向性移植中，三组分别延续了 14,607、14,484 和 2,628 次。',ROWS+'transplant.csv, '+ENDS+' · BQ')+
        head('Two comparisons answer two questions','两种比较回答不同问题')+
        p('Foreign minus naive was +77.74 percentage points [76.78, 78.71]. Home minus foreign was +0.81 [0.29, 1.33]. The latter interval excludes zero and lies inside the prespecified ±2.5-point band. A positive local advantage can be small. Intervals cover a family of 12 comparisons.',
          '外来相对祖先型提高 77.74 个百分点 [76.78, 78.71]，本地相对外来只提高 0.81 [0.29, 1.33]。后一个区间排除零，同时落在事先给定的 ±2.5 个百分点范围内。局部优势可以同时为正且很小。区间校正了 12 项比较。')+
        p('A donor arriving from another world has already been filtered by the same broad economy. A naive donor has not. This strong transfer contrast includes general adaptation, sorting of viable founders and the artificial difficulty of invading a community of evolved residents. Prior individual experience never crosses with them.',
          '来自另一条历史的创始者，已经受过同类资源条件的筛选。祖先型创始者缺少这段筛选。因此这项巨大差异混合了广义适应、可存活创始者筛选以及进入已演化群落的困难。没有一名创始者把上辈子的经历带到新环境中。')+
        aside('<b>Conditioning matters.</b> Excluding 567 failed pairs answers what happens when a transplant can be formed. It does not estimate survival from random beginnings. This experiment held the external regime common. The next experiment changes it.',
           '<b>分母很重要。</b> 排除 567 个无法配成的组，只能回答移植确实可行时会怎样，无法估计随机起点的总体成功率。这里外部条件相同，下一项实验才改变它。'))
    page(20,movement,'A donor can win in all four environments','四种环境里同一来源都占优',
        p('In an independent replication, regime 0 prohibits dispersal, while regime 1 uses distance without land barriers. Cross donor origin with resident history and future access. Four starts per block must all supply six focal founders. Only 1,800 of 3,584 blocks qualified. Introductions use the opposite tape and run through the remaining 132 exposures.',
          '独立复验中，条件 0 禁止扩散，条件 1 只看距离，忽略陆地障碍。将来源历史、原有群落经历和未来通路交叉组合。每组四个起点都要能提供六名创始者。3,584 组中仅 1,800 组合格。创始者进入另一条随机历史的群落，再运行余下 132 步。')+
        panel(12,crossover,'A paired comparison under both histories and futures. Each marker represents 3,600 directional outcomes. The four open-origin differences have simultaneous 95% intervals of [7.94, 12.62], [2.08, 4.69], [15.85, 22.48] and [8.52, 12.98] percentage points, respectively, among 216 comparisons.',
          '在两种过去和两种未来下分别配对。每点含 3,600 个方向性结果。由上至下，开放来源优势的 95% 同时区间依次为 [7.94, 12.62]、[2.08, 4.69]、[15.85, 22.48] 和 [8.52, 12.98] 个百分点，校正 216 项比较。',ROWS+'cross.csv, '+ENDS+' · CT')+
        p('With equal weights the open-origin margin was +10.90 points [9.39, 12.40]. Counting failed blocks as zero outcomes reduced this to +5.47 [4.65, 6.30]. Matching the donor to residents yielded +4.06 [2.86, 5.26]. Matching it to future routes gave −3.83 [−4.85, −2.80].',
          '等权平均后，开放来源优势为 +10.90 个百分点 [9.39, 12.40]。把失败组全部记零后为 +5.47 [4.65, 6.30]。来源匹配原有群落的优势为 +4.06 [2.86, 5.26]，匹配未来通路却为 −3.83 [−4.85, −2.80]。')+
        p('The future-match contrast is half the change of the donor margin between futures, averaged over resident histories. The advantage narrowed in the open future. It did not reverse. On a log-odds scale the corresponding estimate was +0.050 [−0.084, 0.185] with a separate family of 81. This scale dependence prevents a general claim that matching harms adaptation.',
          '未来匹配差等于来源优势在两种未来下变化量的一半，再对原有群落取平均。开放未来中优势变小，赢家没有改变。换成对数胜算，相应估计为 +0.050 [−0.084, 0.185]，另校正 81 项。不能由某一种尺度推出匹配环境有害。'))
    page(21,section(8,'Virtual lineage records','虚拟谱系档案'),'Five histories from the same starting conditions','相同起点下的五份谱系档案',
        panel(13,profile,'Cell 587. Four selected histories are shown at eight stored exposures. Lines join observations. Intervening fluctuations are unknown in this extract. A fifth history, 048, had only 23 occupied steps and has no final adult trait.',
              '第 587 格。四条入选历史各有八个保存时点，连线只连接观测值。这份摘录没有记录中间的波动。第五条 048 只有 23 个有目标种群的步骤，没有末期成体性状。',ROWS+'trajectories.csv')+
        table(t('ID|Adults|Recruits|Mass, t|L|A|G|Gain|Retain','编号|成体|后代|体重 / 吨|L|A|G|更新|保留'),[
          [f'{int(g.rep):03d}',int(g.adults),int(g.recruits)]+([f'{v:.3f}' for v in [g.kg_body/1000,g.L,g.A,g.G,g.learn,g.retain]] if g.adults else ['—']*6)
          for g in file('profiles').set_index('rep',drop=False).loc[[0,61,73,50,48]].itertuples()],'dense')+
        p('We selected the first history, the only joint threshold crossing, the shortest mean relative arm, the greatest mean gain and the first loss in file order. This is deliberate selection after inspection. Each record is a population mean. The seed is 458609316 plus the displayed integer. The portable world kit runs these keys directly.',
          '我们按文件顺序选首条、唯一跨过联合门槛者、相对臂长均值最短者、更新率均值最高者和首个灭绝例。这是查看结果后的有意选例。性状均为群体均值。随机种子是 458609316 加显示编号的整数。便携生态包可以直接运行这些编号。')+
        aside('History 061 had 121 of 207 adults individually above all three strict cutoffs. Its average relative arm length reached 1.551, while its update gain was 0.225. History 073 retained 189 recruits with L = 0.673. Both trajectories satisfy the same criterion for persistence.',
              '061 号中，有 121/207 名成体自身同时超过三项严格门槛。该群体相对臂长均值达到 1.551，更新率为 0.225。073 号的 L 只有 0.673，仍留下 189 个后代单元。两条历史都满足同一个延续标准。'))


    page(22,tests,'How much does the skull rule decide?','头宽与咬力的关系决定了多少？',
        p('At fixed size, replace b² in the bite proxy by one of six functions of width b. Keep structural mass, neck load and neural charges. Both predators use the same rule. Each law has 2,048 uninterrupted donor histories under scarce food, stable routes and evolving communities. Each successful donor supplies six founders at step 132 for a separate recipient.',
          '在体型给定时，用六个头宽 b 的函数替换咬力代理中的 b²。保留结构质量、颈部负荷和神经开支。两类捕食者使用同一种规则。每种规则都有 2,048 条不间断来源历史，食物稀缺、路线稳定、群落可演化。第 132 步能提供六名创始者的来源另做移植。')+
        panel(14,width_laws,'A, mean final log width relative to isometry among exposed adult populations. B, mean contribution to recipient persistence of replacing the ancestral width coordinate with its evolved value. Order is averaged over all 120 permutations of five inherited sets. The 95% limits retain the original family size of 378.',
             'A 为末期有成体的群体经体型校正后的对数头宽均值。B 为把祖先型头宽替换成演化值对接收群落延续率的平均贡献，对五组遗传性状全部 120 种替换顺序取平均。95% 区间保留原设计的 378 项校正。','results/release/head/natural.csv, results/release/head/shapley.csv')+
        p('Removing the direct force advantage of width changed mean log width from +0.176 to −0.159. With zero change assigned to absent adults, the paired difference was −0.309 [−0.315, −0.303] across a family of 85. A narrower head can still help a transplant if it costs less. The imposed law changes which founders are available.',
          '取消增宽带来的直接咬力优势后，对数头宽均值从 +0.176 转为 −0.159。缺失成体记零变化时，配对差为 −0.309 [−0.315, −0.303]，校正 85 项比较。头更窄若能节约成本，仍可能有利于移植。力学规则还会影响能提供创始者的历史集合。')+
        p('The four forelimb coordinates contributed −1.65 to −0.92 percentage points across these six substitutions. Those effects compare inherited packages from different origins. The benefit in Fig. 8 concerns using arms already present for a separate task. The estimands differ.',
          '这六组中，四项前肢坐标的替换贡献为 −1.65 至 −0.92 个百分点。这里比较的是不同来源的遗传组合。图 8 研究已有前肢能否参与另一项任务。两者的目标量不同。')+
        small('Only the six complete median-position panels are included. The larger factorial design was stopped after these panels. Neither other positions nor the proposed stresses are inferred from them.','仅纳入完整的六个中位齿位面板。更大规模的析因设计到此收束，未从这些结果推断其他位置或拟议压力测试的结果。'))
    page(23,tests,'The cost of averaging two kinds of bite','把两种咬合任务先平均的代价',
        p('At each reached event we require either single-site pressure or an optimistic simultaneous pressure at two adjacent teeth. With probability q of the paired task, compare drawing the task each time with feeding the mean penetration score into the model. Keep the same prey and tooth choices at a given encounter. Later histories may diverge.',
          '每次达到接触时，任务要求单齿压力，或相邻两齿同时达到压力的乐观上限。令双齿任务概率为 q，对比逐次抽取任务与直接代入穿刺分数期望值。对给定遭遇使用相同猎物和牙位，之后的历史可以分叉。')+
        panel(15,reduction,'A fresh sample after an exploratory comparison. The 25%, 50% and 75% settings use 2,048, 4,096 and 2,048 keys. Three switches replace the sampled score by its mean in one pathway at a time. The contributions split interactions by averaging all six orders and sum to the total. Intervals cover 24 contrasts.',
            '探索后另取新样本，25%、50%、75% 分别使用 2,048、4,096、2,048 个配对。三个开关逐一把每条路径的抽样值换成均值。分解对六种顺序取平均来分配交互项，各项之和等于总差。区间校正 24 项。','results/cranial/evolution/response/paths.csv')+
        p('At q = 0.5, persistence rose from 1,714 to 2,070 of 4,096 under pre-averaging. There were 793 gains and 437 losses. Of the +8.69 point difference [6.09, 11.30], +7.40 [5.99, 8.82] was attributed to the injury pathway. Capture and food contributions had intervals spanning zero. These are effects of a computational substitution, with subsequent evolutionary feedback.',
          'q = 0.5 时，预先平均使 4,096 条历史中的延续数由 1,714 升至 2,070，获益 793 对、受损 437 对。差值 +8.69 个百分点 [6.09, 11.30] 中，分配给受伤路径的是 +7.40 [5.99, 8.82]。捕获与食物两项区间均跨零。这里分解的是计算方式改变后、连同后续演化反馈的效应。')+
        p('One injury term grows as the squared positive part of log(load / resisting force) + 0.55. Easy and hard tasks can therefore cost more on average than their mixture suggests. A new 2,048-key control repeated the difference at +7.96 points. With both arm access and updating disabled it was +7.03 [4.60, 9.46]. Without inherited variation both methods lost every lineage. This floor cannot establish equality of mechanisms.',
          '一个伤害项随 log(载荷 / 抵抗力) + 0.55 正部的平方增长。困难和简单任务的平均代价可能超过先平均再计算的结果。新的 2,048 个配对中差值为 +7.96 个百分点。即使同时关闭前肢和经验更新，仍有 +7.03 [4.60, 9.46]。无遗传变异时两种方法都全灭，这个下限不能证明机制相同。')+
        small('Task frequency and injury function are assumptions. The result is a warning about approximation error in this model.','任务频率和受伤函数均为假设。此结果揭示本模型中的近似误差。'))


    page(24,tests,'Numerical agreement has a scale','数值一致要看比较尺度',
        p('Hardware was a Ryzen 9 9950X with 16 cores and 32 threads, 95.60 GiB of visible system memory and a GeForce RTX 5090 with 32,579 MiB visible. FP64 is the reference. The CUDA and CPU ecological kernels share equations. A separately implemented ledger and an independent statistical reader check different failure modes.',
          '本机为 Ryzen 9 9950X，16 核 32 线程，系统可见内存 95.60 GiB，GeForce RTX 5090 可见显存 32,579 MiB。以 FP64 为参考。CUDA 与 CPU 生态内核共用方程。另写的收支计算和独立统计读取程序检验不同类型的错误。')+
        cap(t('<b>Table 3.</b> Measured wall time on two workloads.','<b>表 3</b>　两类负载的实测墙钟时间。'))+
        table(t('Backend|48 histories¹|Relative¹|Food spectrum²','后端|48 条历史¹|倍率¹|连续食物谱²'),[
           t('CPU scalar|53.080 s|1.00×|54.117 s','CPU 标量|53.080 秒|1.00×|54.117 秒'),
           t('CPU 8 workers|10.686 s|4.97×|1.967 s','CPU 8 线程|10.686 秒|4.97×|1.967 秒'),
           t('CPU 32 workers|—|—|0.705 s','CPU 32 线程|—|—|0.705 秒'),
           t('GPU FP64 first|0.969 s|54.76×|—','GPU FP64 首次|0.969 秒|54.76×|—'),
           t('GPU FP64 warm|0.785 s|67.61×|0.253 s','GPU FP64 预热|0.785 秒|67.61×|0.253 秒')],'dense')+
        small('¹ Four guilds × eight regions × 264 steps. Same-process first call, some cached host inputs. Five warm repeats, median. ² Separate grid solver, 256 paths × 512 steps. Threaded CPU uses AVX-512. Three repeats, median. Compilation and acquisition excluded.',
              '¹ 四类群、八区、264 步。同进程内首次调用存在主机缓存，预热后取五次中位数。² 另一网格求解器，256 条路径、512 步，多线程 CPU 使用 AVX-512。三次取中位数。不含编译和数据取得。')+
        head('The same count can hide different extinctions','总数相近仍可能是不同历史消失')+
        p('The 48-history benchmark matched population counts and final inherited coordinates exactly. In 896 further CPU replays all 32 terminal counts per history matched and the maximum scaled discrepancy on checked, rounded outputs was 7.39 × 10<sup>−14</sup>. Separately, in 4,096 matched histories the FP64 and FP32 versions lost 412 and 415 focal lineages. The identities differed in 109 cases. The empirical distribution distance for final focal counts was 0.00635 (Kolmogorov–Smirnov).',
          '48 条历史基准中的种群计数和最终遗传坐标完全一致。另行 CPU 回放的 896 条历史中，每条的 32 个末次计数全部匹配，核对舍入后输出的最大归一化差为 7.39 × 10<sup>−14</sup>。另一批 4,096 条配对历史里，FP64 与 FP32 分别失去 412 和 415 条目标谱系。具体结局有 109 条不同。末期目标数量分布的经验 Kolmogorov–Smirnov 距离为 0.00635。')+
        p('The food-spectrum GPU speedup over 32 CPU workers was 2.79×. For a separate finite decision problem, a 12-worker CPU run took 5.50 ms versus 7.23 ms on the GPU. A 739 s ecological monitoring window gave 95.8% mean device utilization, peak memory 6,736 MiB and peak temperature 60 °C. These samples include concurrent work.',
          '连续食物谱下，GPU 比 32 线程 CPU 快 2.79 倍。另一项有限决策任务中，12 线程 CPU 为 5.50 毫秒，GPU 为 7.23 毫秒。一次 739 秒的生态批次监测中，整卡平均利用率 95.8%，峰值显存 6,736 MiB，最高 60 °C。采样包括同期负载。')+
        aside('Verification targets execution. Identical numerical thresholds can preserve the same error across devices. Near-contact cases therefore need checks with different precision and independent geometry.',
              '数值复核针对执行过程。两个设备可能沿用同一判定门槛并保留相同误差，所以接近接触边界的案例还要用不同精度和独立几何方法检查。',True))
    page(25,end,'Which conclusions survive these tests?','哪些判断经得住这些检验？',
        p('The question began with a possible descendant of <i>Tyrannosaurus rex</i>. A defensible answer takes the form of conditional predictions. They differ in how readily another laboratory could challenge them.',
          '研究从霸王龙可能的后裔出发。能守住的结论是一组有条件的预测。不同结论需要不同证据才能推翻。')+
        head('1 &nbsp; Physical use and inherited investment separate','1　功能收益可以与遗传投入分离')+
        p('We found a small gain from protecting a meal, rare lineages with relatively large arms, and no resolved increase in arm length in the protective task. More permissive contact criteria can inflate redevelopment in selected niches. An informative next test would measure how much load a grasp adds to a bite, in multiple poses, with specified contact materials and realistic motion of both parties.',
          '护食带来小幅收益，少数谱系有相对发达的前肢，但护食实验未检出明确的臂长增长。宽松接触标准会在入选环境中提高联合强化频率。下一项有区分力的检验，是在指定接触材料、多个姿态与双方运动条件下，量出抓持相对单独咬住能多承担多少载荷。')+
        head('2 &nbsp; Learning can alter its own information supply','2　学习可能改变自身的信息来源')+
        p('Updating matters most here when routes repeat. Under an inherited escape rule the change in route repeatability could be decomposed into variability within prey units and diversity among them. A change in those components need not have a detectable population consequence. Testable analogues could randomize tactic ownership in a predator–robot experiment and measure both repeated choices and event costs.',
          '路线能重复时，经验更新在本研究中很有用。猎物策略可遗传时，路线可预测度的改变可拆为单元内部变异和单元之间多样性。两部分发生变化，未必能在种群延续率中检出后果。现生类比实验可以随机分配机器猎物策略的归属，同时记录重复选择和遭遇成本。')+
        head('3 &nbsp; Averages can hide the mechanism','3　平均值会遮盖作用机制')+
        p('Equal ancestral rates allowed either direction of mass change. In a second model, replacing difficult encounters by an average task changed extinction. Both cases point to a missing measurement. Outcomes under repeated or perturbed loads can reveal heterogeneity that a single mean cannot identify.',
          '祖先成功率相同，后期体型仍可能沿相反方向改变。另一模型中，用平均任务替代有难有易的遭遇，会改变灭绝情况。这两项结果都提示应补测同类个体在重复载荷或受控扰动下的表现，以识别单一均值无法揭示的异质性。')+
        aside('<b>What remains open.</b> Genetic architecture, developmental pathways, speciation, sex and age structure, microbiomes, diseases and long-run feedback to atmospheric composition are absent or highly reduced. No reference frequency is known for our task mixtures. The direction of real evolution, the identity of a winning species and the probability of any particular descendant remain undetermined.',
              '<b>仍然开放的问题。</b> 遗传架构、发育通路、物种形成、性别年龄结构、微生物群、疾病以及生物对大气成分的长期反馈均未覆盖或被大幅简化。任务混合比例没有实测依据。真实演化方向、获胜物种和某一后裔出现的概率均不能确定。',True)+
        small('The origin of large size can itself involve distinct developmental changes '+ci('growth_modes growth')+'. No developmental accessibility of a simulated combination follows from its persistence.',
              '大型化本身可以经由不同发育路径实现'+ci('growth_modes growth')+'。一个性状组合能在模拟中延续，并不能证明发育过程允许它出现。'))


    page(26,end,'What a reader can reproduce','读者可以复现到哪一步',
        head('Archive and independent checks','归档与独立检查')+
        p('The local release includes model source, configuration, acquired data or retrieval records, treatment keys, checkpoints, generating scripts and negative results. Within a closed 28-panel subset, 2,374,912 full assignments imply 626,976,768 scheduled updates. The 3,572,300,891,232 predator opportunities are slots, including choices with no pursuit. The separate long-clock model executed 2,037,826,560 replacements. These measures cannot be added to estimate sample size.',
          '本地成果含模型源码、配置、取得的数据或取回记录、处理键、检查点、制图程序和阴性结果。单独统计已封存的 28 个完整面板，2,374,912 次整段分配对应 626,976,768 个计划更新步骤。3,572,300,891,232 次捕食者机会是可决策的槽位，包含放弃或未追逐。另一长时钟模型执行了 2,037,826,560 次更替。这些数量不能相加当成样本量。')+
        table(t('Extract¹|Test|Required locally','独立摘录¹|复核内容|本机依赖'),[
           t('00A EndpointAudit|1,433 estimates from endpoint data|Python 3.10+','00A EndpointAudit|从终点数据重算 1,433 行统计|Python 3.10+'),
           t('00B RerunWorlds|2 example histories or 896 replays|Python and C17','00B RerunWorlds|两条示例或全部 896 条回放|Python 与 C17'),
           t('00C ContactSensitivity|104 statistics and six skull panels|Python 3.10+','00C ContactSensitivity|104 项统计与六组头骨结果|Python 3.10+'),
           t('00D BodyReference|21 bodies and 36 workbook entries|Python 3.10+','00D BodyReference|21 个刚体与 36 行原表|Python 3.10+'),
           t('00E Pursuit|60 contrasts and 1,940 disputed contacts|Python 3.10+¹','00E Pursuit|60 项对比与 1,940 个争议接触|Python 3.10+¹'),
           t('00F Directions|Rankings, controls and individuals|Python, C17 for replays','00F Directions|排序、配对对照与实录个体|Python，回放另需 C17')],'left dense')+
        small('¹ Extract each ZIP and follow its README. A, C and basic checks in D, E and F use the standard library. E offers high-precision replay with python-flint. B and F share original kernels. After relocation, input changes were rejected. Check the named results/release tables and the protocol index for detailed scope.',
         '¹ 解压后按各包 README 操作。A、C 以及 D、E、F 的基础核对使用标准库。E 可另用 python-flint 高精度重算。B 和 F 与原研究共享内核。移到新路径后，故意改动输入的测试均被拒绝。详细范围见 results/release 各表与方案索引。')+
        head('Study status and generative AI disclosure','研究状态与生成式人工智能披露')+
        p('The project initiator posed the scientific question and priorities. OpenAI Codex, a generative AI system, performed literature searches, assembled and wrote simulation and analysis code, ran experiments and checks, produced figures and drafted both languages. The scripts and numerical outputs are available for inspection. The AI is not an author. No named human has been recorded as independently validating the complete analysis or accepting responsibility for a submission.',
          '项目发起者提出科学问题与优先方向。生成式人工智能系统 OpenAI Codex 参与文献检索，编写与整合模拟及分析代码，运行实验和检查，制作图表并起草两种语言的文本。脚本与数值输出均可审查。人工智能不列为作者。当前没有记录表明已有署名研究者独立验证全部分析并承担投稿责任。')+
        p('The manuscripts have not been submitted or peer reviewed. Before submission, responsible human authors must check cited records, judge modelling choices, confirm authorship, funding and competing interests, verify licences and deposit permitted data in a durable repository. No journal endorsement, priority claim or affiliation with OpenAI is implied.',
          '论文尚未投稿或同行评审。投稿前，应由承担责任的研究者核对引文、审查模型、确认署名、经费及利益冲突，核实许可，并把允许公开的材料存入持久仓库。项目没有获得期刊或 OpenAI 背书，也不宣称发现优先权。')+
        aside('No live animals were studied by this project. Numeric experiments are synthetic. The 3D scenes visualize specified reconstructions and archived calculations. Every anatomical interpretation remains subject to expert review.',
              '本项目未对活体动物开展试验。数值实验均为合成数据。三维场景用于解释指定重建与已归档计算，解剖解释仍待专业审查。'))
    datarefs={r['key']:r for r in get(INPUT/'literature/references.json')}
    ext={'inventory':dict(datarefs['inventory'],source='Indiana University Press'),
         'miami':dict(doi='10.1007/978-3-642-80913-2_12',title='Modeling the Primary Productivity of the World',
                       year=1975,pages='237–263',authors=['Lieth, H.'],source='In H. Lieth & R. H. Whittaker, eds., Primary Productivity of the Biosphere. Springer')}
    for i,group in enumerate([
        t('Specimens, mechanics and joint mobility','标本、力学与关节活动'),
        t('Body systems, learning and ecology','身体系统、学习与生态'),
        t('Demography, climate and geography','人口学、气候与地理'),
        t('Environments, statistics and growth','环境、统计与生长')]):
        j=i*10+1
        page(27+i,section(10,'References','参考文献'),group,group,
             listrefs(' '.join(KEYS0.split()[j-1:(j+9 if i<3 else len(KEYS0.split()))]),ext,start=j),depth=1 if not i else 2,style='smallrefs')
    from synthesis_supplement import appendix
    appendix(d,cn,ci)
    from atlas_pages import appendix as atlas
    atlas(d,cn)
    from arm_appendix import append
    append(d,cn)
    return d
if __name__=='__main__':
    args=sys.argv[1:]
    for cn in ([True] if '--cn' in args else [False] if '--en' in args else [False,True]):
        paper(cn).cli()
