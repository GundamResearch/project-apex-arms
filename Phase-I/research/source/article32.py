"""Shared scientific text for forces chapters. Rebuild from the archived evidence."""
from pathlib import Path
from statistics import median
import html,math,csv,json,re,functools
ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'research'/'data'
@functools.lru_cache(None)
def table(fname):
    with (R/(fname+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def pick(fname,**keys):
    return [q for q in table(fname)if all(q[k]==str(v)for k,v in keys.items())]
def one(fname,**keys):
    a=pick(fname,**keys);assert len(a)==1,(fname,keys,len(a));return a[0]
def row(string):return string.split('|')
def articles(zh=False,limit=77):
    pages=[];L=lambda a,b:b if zh else a
    def page(i,title,deck,sources,*body):
        assert len(pages)+45==i
        pages.append((i,title,deck,sources,body))
    p=lambda a,b:('p',L(a,b))
    h=lambda a,b:('h',L(a,b))
    note=lambda a,b:('box',L(a,b))
    eq=lambda t:('eq',t)
    fig=lambda n,a,b,scale=100:('plot',n,L(a,b),scale)
    tab=lambda a,b,lines:('table',row(L(a,b)),[row(x) if type(x)==str else list(x)for x in lines])
    page(45,L('Can one leg improve in two places?','大腿与小腿能否同时受益？'),
       L('In the BHI 3033 reconstruction we change the outline and recompute the motion.',
       '在同一副 Stan 重建骨架中，允许截面向外扩展，让每种构型自行运动，并把横向力纳入检验。'),
       '32_primary.csv · 29_31_cases.csv · 33_transfer.md · 33_cases.csv',
       p('More room can lower peak stress in both regions, at a cost. Some designs cross a muscle path. Others lose their advantage under lateral load.',
         '此前固定外轮廓时，想让所有方向都获益，余地很小。放宽外轮廓后，确实找到了能让大腿和小腿峰值都降低的截面。有的会挤占肌肉路径，有的遇到侧向力就失去优势。'),
       h('Three questions with different answers','三个需要分开回答的问题'),
       tab('Question|Result in the specified model','问题|在指定模型中的答案',[
        L('All directions?|A conditional guarantee for axial load, bending and twist fails with shear.','所有受力方向？|轴力、双向弯曲和扭转有条件保证。一个横向力反例就能打破推广。'),
        L('Both regions?|X31 lowered four peaks in all 32 settings of study 31. Median leg-wide reduction was 30.4% on mesh d.','两处一起改善？|第 31 组中 X31 的 32 个场景均降低四项区域峰值。三维模型中，配对最高值的降幅中位数为 30.4%。'),
        L('Below 100 MPa?|X31 passed in 18 of 32 using the analytical model and in 12 on mesh d.','都在 100 兆帕以内？|X31 在解析法中有 18 组达标，实体网格 d 为 12 组。网格密度、滤波和观察时间都会改变计数。')]),
       note('These are idealized sections in supported, prescribed gaits. No design establishes superior predation.',
           '这些结果没有证明捕猎能力更强。数学结论仅涉及两个理想化截面，运动证据来自外部辅助稳定的预设数字步态。'),
       ('nav',),
       p('In the offline force viewer, restore side force, then remove torque. See pp. 61, 67–70.',
         '快速复核可打开离线受力实验台。颜色来自实体计算。补回横向力后，64 组均一升一降。拿掉扭矩或改读整个截面，减压消失。见第 151、157 至 160 页。'))
    page(46,L('How 31 passes became zero','从 31 组达标到零'),
       L('F27 moved 38 kg of its model allocation from the two shanks to the thighs. How much of the apparent benefit survived a change in the test?',
         'F27 将两侧小腿合计 38 千克的材料配额转给大腿。同一个方案，逐步换成更完整的受力检验，优势还剩多少？'),
       '27b_pairs.csv · 26_27_fine_peaks.csv · 29_27_d_main_peaks.csv · 32_summary.csv',
       fig(36,'F27 in series 27. All three panels use the same 32 settings. The last panel uses analytical flexure. An independent solid calculation makes the same binary calls.',
          '第 27 组的 F27。三栏按完全相同的顺序列出 32 个场景。末栏为解析弯曲剪切，独立实体计算同样没有一组达标。'),
       h('Hold the test still, then change one assumption','先控制条件，再逐项改变假设'),
       p('We first applied the loads recorded for the reference, S15, to the candidate sections. We then updated segment masses and inertias and used the candidate’s own gait. In both cases the stress calculation included axial force, two bending moments and torque. Adding two transverse forces raised some local equivalent stresses even though the applied moments were unchanged.',
          '先把参照 S15 运动时记录的载荷施加在候选截面上。再更新各个骨段的质量与惯量，让改型沿用控制程序，自行生成载荷。这两步都计算轴力、双向弯矩和扭矩。最后保持已有弯矩，补入两个方向的横向力，局部等效应力随之变化。'),
       p('Even at zero passes, F27 reduced the larger peak in all 32 solid comparisons. In every one it raised the less favorable shank ratio above one. A single maximum can hide an exchange between regions.',
          '即便达标数为零，F27 在全部 32 组三维比较中仍降低了两处合计的最高值。每一组里，小腿在较不利接触条件下的应力比又都高于一。一个总峰值会掩盖部位间的转移。'),
       note('A pass here means ≤100 MPa in both regions under both contacts within two seconds. It does not predict a fracture or certify a living animal.',
          '这里的达标，是前两秒内两处在两种接触下都不超过 100 兆帕。这个研究筛选线不能用来预测骨折，也不能证明活体安全。'))
    page(47,L('What changed in the animal','哪些东西随构型改变'),
        L('The target is the same 7,206.496 kg reconstruction. We change a section, update rigid-body properties, and solve the motion again.',
          '以同一副质量 7,206.496 千克的重建模型为起点。每次更换截面，就更新刚体参数，重新积分全身运动。'),
        'setup24.py · study27.py · study31.py · motion24.py · live31/inputs.csv · live31/inertia.csv',
        h('One reference for each paired test','配对比较使用同一参照'),
        p('The geometry and scheduled controls descend from the public Sellers reconstruction [1, 2]. S15 denotes a smoothed, finite representation of the digital shaft profiles. It is neither a scan of the fossil cortex nor a measured wall thickness. The earlier S4 and S5 labels for motion configurations have a different meaning from the S5 and S15 section references here.',
          '骨架和预设控制来自 Sellers 公开重建［1，2］。本章 S15 表示数字骨干轮廓经平滑后的有限表示。化石皮质没有在此重新扫描，壁厚也没有实测。前文运动配置 S4、S5 与本章截面参照 S5、S15 用途不同。'),
        tab('Item|Fixed or recalculated','项目|固定项与重算项',[
          L('Motion|21 bodies, 78 actuators and 3.412272 m³ of modeled muscle. Same initial state, excitation and ground within each pair. Roll and yaw constrained.','运动|21 个刚体，78 个执行器，肌肉模型体积 3.412272 立方米。配对使用相同初态、激励和地面。滚转与偏航受限。'),
          L('Material|154 kg for paired thighs and 139 kg for paired shanks. Each region’s area follows its share of this 293 kg ledger. The shares are model allocations.','材料|双侧大腿 154 千克，小腿 139 千克。各处截面积与它在 293 千克配额中的份额成比例。这是建模分配。'),
          L('Inertia|Split each change across the two pieces in proportion to their mass. Rescale each inertia and add the rotated change in transverse covariance weighted by a sampled participating mass.','惯量|按原有质量比例分摊给每段的两个刚体。先缩放惯量，再将横截面协方差的改变量旋转到刚体坐标，并按抽样的参与质量加权。'),
          L('Geometry|Local origins and attachments fixed. Overall mass is checked in every run. The whole-body centre and tensor follow from the altered mass distribution and pose.','几何|局部原点、附着点保持不变。每次都检查总质量。新的质量分布与姿态共同决定全身重心和惯量。'),
          L('Unchanged scope|No remodeling of joints, feet, skull, muscle thickness, drive or balance control in this follow-up.','本轮范围|不再改造关节、脚、头骨、肌肉厚度、驱动或平衡控制。')]),
        eq('ΔI = mₚ [tr(ΔC) I − ΔC]'),
        p('ΔC is the rotated change in transverse covariance. The participating mass mₚ is the updated ledger share of a piece times the sampled fraction. We reject a nonpositive implied covariance. This is a surrogate radial redistribution, with no measured cortical density field.', 'ΔC 为横向协方差改变量旋转到骨段坐标后的矩阵，mₚ 是分到该骨段的材料质量再乘抽样系数。若反推的协方差不正定则拒绝。这里只近似材料在径向上的重新分布，没有实测皮质密度场。'),
        h('Why treat the two contacts separately?','为什么区分两种足底接触'),
        p('A box limits two tangential components separately. A disk limits their vector norm. Both laws are run and a regional win requires a reduction under each. We first take the higher of the left and right peaks for that region and law. Thus four comparisons are required per setting. A reported overall ratio compares maxima, then takes the median of the paired ratios.',
          '方形摩擦界分别限制两个切向分量，圆形摩擦界限制向量长度。两种模型都要运行。每个部位在每种接触下先取左右侧较大的峰值，因此每组需要四项同时下降。总峰值比先在每组内分别取两构型的最大值相除，再对组间比值取中位数。'),
        note('These tests concern thigh and shank. The earlier six-section maximum also included the tarsus. The two counts should not be pooled.',
            '本章只比较大腿与小腿。前文六截面的总峰值还包含跗部，两类计数应分开阅读。'))
    page(48,L('A prediction that failed','一次没有兑现的预测'),
       L('Spatial averaging can suppress a sharp peak. Smoothing the actual boundary changes the mechanics as well. We tested both operations separately.',
         '空间平均会削弱很尖的峰值。直接改变轮廓还会改变力学响应。两种操作分别检验。'),
       '21_contour.md · 21_geometry.csv · 21_grids.csv · 21_summary.csv · torsion21.py',
       fig(29,'Area-preserving Gaussian smoothing along each polygon boundary, with a separate torsion solution for each outline. The plotted width is a modeling choice.',
          '对多边形轮廓按弧长进行高斯平滑，恢复面积，每次重新求解扭转。图中的平滑宽度是一项建模选择。'),
       h('A small-scale advantage disappeared','小尺度下的优势消失'),
       p('For the earlier B17 intervention we expected at least 32 of 64 paired successes at a 5 mm smoothing scale. We obtained zero. The larger peak fell in all 64 settings, but the median less favorable shank ratio was 1.139. The thigh ratio was 0.984. At 1.25 mm, all 64 passed the two-region comparison. At every tested width from 2.5 to 15 mm none did.',
          '对旧构型 B17，事前预测 5 毫米平滑尺度下至少能有 32 组通过双部位检验，实际是 0 组。合并最高值在全部 64 组都下降，但较不利接触下的小腿应力比中位数为 1.139，大腿为 0.984。1.25 毫米时 64 组全部通过，2.5 至 15 毫米的各个受测尺度都为零。'),
       p('These are replays of stored loads. We did not regenerate motion for each smoothing scale. Neither a pixel pitch nor a smoothing scale measures the original animal’s tissue. This failure motivated the search over explicitly smooth shapes.',
          '这里复用了已经记录的载荷，各平滑尺度没有单独重跑运动。像素间距和平滑宽度都不能当作原动物组织的实测尺寸。这个失败促使后续直接搜索光滑轮廓。'),
       note('The earlier 0, 24 and 64 counts came from moving an averaging window over an unchanged boundary. Those counts answer a different question.',
          '前面的 0、24、64 组来自固定边界、移动取平均的窗口。它们回答的是另一个问题。'))
    if limit<=48:return pages

    page(49,L('A test for every mix of four loads','四种载荷任意组合的判据'),
       L('In an equal-area elastic shaft with free warping, a three-coordinate containment test is necessary and sufficient for no larger peak under every common load.',
       '在等面积、自由翘曲的弹性等截面杆中，可把任意同载下峰值都不增加的问题，化为三维集合的包含问题。'),
       'lift22.py · annulus23.py · certmap23.py · 23_contours.json · 23_certificates.csv',
       fig(30,'Planar views of the response coordinates. A picture of a projection alone cannot prove containment in three dimensions.',
       '响应坐标的平面投影。只看投影图，不能证明三维集合完整包含。',88),
       eq('σ² = (a + p · m)² + q t²     ·     a = F / A     ·     t = √3 T'),
       p('Here σ is von Mises stress, m contains the two bending moments, p their normal-stress coefficients and q the squared shear magnitude per unit torque. Components of pure torsional shear are harmonic. Their squares and that of the affine normal stress are subharmonic, so it suffices to test the outer and inner rims, with a common twist for both shank components.',
          'σ 为米塞斯等效应力，m 是双向弯矩，p 表示单位弯矩的正应力系数，q 是单位扭矩产生的剪应力幅值的平方。纯扭转剪应力各分量为调和函数，其平方与仿射正应力的平方均为次调和函数，最大值可在内外边界上检验。小腿两构件在这一模型里共用扭转率。'),
       h('Both directions of the argument','充要性从哪里来'),
       p('Take the closed convex hull of reference points (p, q) and extend it downward in q. A candidate point inside cannot win a larger maximum because the displayed function is convex in p and increasing in q. An outside point has a strict separating normal (g, λ) with λ ≥ 0. Set a = H, m = g/(2H), t² = λ. Subtract H². The resulting score approaches g · p + λq uniformly on both compact boundary sets, so a sufficiently large finite H exposes a worse load.',
          '取参照点 (p, q) 的闭凸包，再沿 q 负向延伸。上式对 p 为凸函数，对 q 单调不减，故包内点不会给出更大峰值。若有点在外，存在严格分离法向 (g, λ)，其中 λ ≥ 0。令 a = H，m = g/(2H)，t² = λ，扣去 H²。余式在两组紧边界上一致趋于 g · p + λq。取足够大的有限 H 就能构造出更差的载荷。'),
       note('This necessity uses unrestricted signed loads. Pure axial force ties at equal area. There is no positive uniform percentage reduction in stress.',
          '必要性方向允许任意大小、任意符号的载荷。面积相同使纯轴力必然打平，因此不能给出所有受力下都严格为正的应力降幅。'))
    page(50,L('What the certificates actually cover','数值证书记载的保证'),
       L('For three explicit designs we can increase the applied moments while holding axial force fixed, with no larger maximum than either of two reference profiles.',
       '对三个明确构型，在轴力不变的条件下把全部力矩按比例放大，峰值仍不会超过两套参照轮廓各自承受原载荷时的值。'),
       'proof23.py · proof25.py · proof30.py · enclose23.py · certmap23.py · 23, 25, 31 contours and witnesses',
       eq('candidate (κp, κ²q) ∈ hull ↓  reference (p, q)'),
       tab('Shape|Thigh κ|Shank κ|Thigh space|Shank space|Triangles','构型|大腿 κ|小腿 κ|大腿外廓|小腿外廓|三角形数',[
        'C22|1.050|1.200|+23.0%|+44.8%|147,472','R25|1.002|1.200|+33.9%|+43.2%|294,928','H30|1.001|1.160|+44.7%|+41.7%|491,536']),
       p('κ multiplies both bending moments and the torque together. The tabulated numbers are verified lower bounds for the stated idealization. The two tests use the finite S5 and S15 maps separately. Space is the area inside the exterior boundaries including cavities, summed over components. The material areas are fixed at 22,050 mm² and 15,900 + 6,725 mm². Each region has a centered section.',
       'κ 同时放大两个方向的弯矩和扭矩。表内是给定理想模型可核验的下界，分别对有限映射 S5 和 S15 检查。外廓指外边界包住的面积，含空腔，多个构件分别相加。大腿材料面积固定为 22,050 平方毫米，小腿两件固定为 15,900 与 6,725 平方毫米，各部位形心不变。'),
       h('From smooth boundaries to integer checks','从连续边界到整数核验'),
       p('Each hollow component is defined by a finite Laurent map of an annulus, normalized to the specified area. We check orientation, separation and a nonzero metric. A harmonic correction to the squared-radius stress function cancels nonconstant boundary modes. The period condition fixes the hole term. Integrating the resulting field gives the torsion constant.',
        '每个空心构件由圆环的有限洛朗映射定义，再按规定面积归一。检查边界方向、分离和度量非零。用调和修正抵消半径平方应力函数在内外边界上的非恒定模态，并以单值条件限制孔项。由所得场积分计算扭转常数。'),
       p('The checker uses integer discs with 192 fractional bits and outward rounding. For each arc it bounds a cubic interpolation remainder from the fourth derivative. Positive denominator controls turn the cubic quotient into a convex combination of its Bézier control ratios. Integer barycentric tests embed amplified control points and four buffer corners in the downward hull. Explicit slack covers rounding and interpolation.',
        '检查器用 192 位小数精度的整数圆盘运算向外取整。每段由四阶导数约束三次插值余项。分母的控制量为正，故有理三次曲线可表示成贝塞尔控制比值的凸组合。整数重心坐标检查把放大后的控制点及四个余量角点嵌入向下凸包，另行扣除取整和插值误差。'),
       note('The 0.1% thigh margin for H30 is small. The certificates concern the exported analytical maps and their specified mechanics. They are reproducible numerical arguments, without a formal proof assistant or external review.',
        'H30 的大腿力矩余量只有 0.1%。证书只针对导出的解析映射与指定力学关系。它是可复算的数值论证，尚未经过形式化证明系统或外部同行评议。'))
    page(51,L('One side load is enough','一个侧向力就能推翻推广'),
       L('If a section is better for every mix of four loads, will the ranking survive the two missing transverse forces? A single constructed case answers no.',
         '对前述四种载荷的所有组合都占优，加入缺失的两个横向力分量后是否还能保持？一个构造的反例就足以否定这项推广。'),
       'proof26.py · 23_contours.json · 25_contours.json · 32_side_force.csv · flex26.py',
       fig(31,'Analytical shear magnitude in the thigh. The figures in this panel are shear stresses. Under pure shear, multiply by √3 for the equivalent stress shown in the viewer.',
        '大腿的解析剪应力幅值。图中是剪应力，纯剪切下乘以 √3 才是等效应力。实验台另用有限跨度实体模型。'),
       h('A deliberately chosen direction','特意挑选的不利方向'),
       p('Apply 40 and 90 kN along the two local transverse axes through the centroid. Set axial force, torque and bending moments at that cut to zero. Use an isotropic prismatic flexure solution with Poisson ratio 0.30. The direction was selected after a scan. It tests a universal assertion and does not estimate a frequency of occurrence in a gait.',
          '在形心沿截面局部双轴分别施加 40、90 千牛，截面轴力、扭矩及两个弯矩均设为零。采用泊松比 0.30 的各向同性等截面杆弯曲剪切解。方向经搜索后选定，适合检验全称断言，不能用来估计步态中出现的概率。'),
       p('A separate outward-rounded calculation bounds the S15 rim by 10.15 MPa. A Poisson-equation comparison across the annulus adds less than 0.41 MPa for the interior. The global bound is below 10.57 MPa. One verified point each exceeds 16.58 MPa in C22, 19.26 in T25 and 20.30 in R25.',
          '独立向外取整计算给出 S15 边界上界 10.15 兆帕，用圆环上的泊松方程比较处理内部，额外余量小于 0.41 兆帕。全域上界低于 10.57 兆帕。C22、T25、R25 各有一个经核验的点，分别超过 16.58、19.26、20.30 兆帕。'),
       note('The same design may improve a particular gait. This counterexample prevents an all-direction claim once transverse forces are admitted.',
          '某个构型仍可能改善特定步态。该反例排除了把上述全方向保证直接推广到横向力。'))
    page(52,L('Space has a price','材料没增加，空间花在哪里'),
       L('Hollowing or widening the shaft can place material farther from the neutral axis. Muscle paths put a second demand on that same space.',
        '扩大外廓、改变空腔，能把材料移到距中性轴更远的位置。肌肉路径也需要占用同一片空间。'),
       '22_frontier.csv · 23_maps.csv · 25_maps.csv · 30_sweep.csv · 31_maps.csv · 32_paths_plot.csv',
       fig(28,'Matched physical scales. The lines and point samples refer to reconstructed cross sections and projected centerlines in training poses.',
        '各截面采用同一物理比例。轮廓与点分别表示重建的截面和训练姿态中的肌路中心线交点。'),
       h('Search with a moving boundary','让边界成为可优化的变量'),
       p('We optimized smooth nested rims with a sequential quadratic programming method, evaluating bending and torsional response along the evolving curves. The design family enforces material targets and centering, with sampled constraints on support, wall thickness, component spacing and local curvature. The support cap limits distance in a direction relative to a fixed profile. It is distinct from the gross area ratio.',
        '用序列二次规划优化嵌套的光滑边界，随曲线变化重算弯曲和扭转响应。构型族固定材料目标与形心，并抽样约束外部支撑距离、壁厚、构件间距和局部曲率。支撑上限约束相对参照某个方向的外伸距离，和外廓面积比是两个量。'),
       p('C22 used a relative path allowance and preserved some reference conflicts. T25 used an absolute free-path constraint with the original 1.20 support cap. R25 raised the thigh cap to 1.35. Later searches explored up to 1.60. The motion checks use poses outside the training trajectories. No additional volume for muscles, vessels, ligaments or wrapping is guaranteed.',
        'C22 使用相对肌路限制，保留了参照已有的部分冲突。T25 在原 1.20 支撑上限下改用绝对自由肌路约束。R25 将大腿上限提高到 1.35。后续搜索放宽到 1.60。运动复验使用训练轨迹之外的姿势。这里没有给肌肉实体、血管、韧带和绕行预留完整体积。'),
       note('A search that finds no feasible member cannot rule out shapes outside its parameterization. The enlarged envelopes are an explicit resource cost.',
        '未搜到合格成员并不能排除参数族以外的形状。外廓扩张本身就是需要付出的资源代价。'))
    if limit<=52:return pages

    page(53,L('A shape goes back into motion','把截面装回运动的骨架'),
       L('C22 beat the prespecified target of 60 of 64 matched early reductions. A wider range of conditions exposed attrition and two reversals.',
          '原先预测 C22 在 64 个常规场景中至少有 60 个能同时降低四项峰值。结果超过预期，扩展条件后则出现提前中止和两次反转。'),
       '24_holdout.md · 24_summary.csv · 24_blocks.csv · 24_paired.csv · live24/settings.csv',
       fig(32,'Own recorded loads, four-resultant model, 100 μs. Each marker summarizes a setting across two contacts and both sides.',
          '四分量模型采用各自实跑载荷和 100 微秒步长。每个标记汇总一个场景中的两种足底接触和左右两侧。'),
       h('A numerical holdout with visible failures','把没完成的场景也保留在分母里'),
       p('Eight independent scrambles of a seven-dimensional Sobol sequence supplied four offsets each. Each offset was applied at two friction centers, 0.85 and 1.00. Within every pair we matched strength, timing, ground, gradients and the participating fraction of assigned mass. A wider challenge used eight other scrambles with four settings each. The four contacts and models per setting, plus 24 half-step repeats, required 480 integrations.',
         '七维索博尔序列使用八组独立扰乱，每组取四个偏移；每个偏移分别用于摩擦中心 0.85 和 1.00。配对中保持力量、时序、地面、坡度与参与质量比例一致。更宽的条件用另八组独立扰乱，每组四个场景。两构型与两接触交叉，再加 24 个场景的半步长复验，共积分 480 次。'.replace('；','，')),
       p('All 64 primary settings reduced both regions. The median of the larger peak moved from 147.51 to 128.05 MPa, with a paired median reduction of 13.08%. None met 100 MPa. In the wider challenge 18 of 32 passed the relative screen, two reversed and twelve did not supply both complete two-second records.',
          '64 个常规场景全部通过相对检验。总峰值中位数从 147.51 降到 128.05 兆帕，配对降幅中位数为 13.08%。没有一组达到 100 兆帕。扩展条件下，32 个场景有 18 个相对改善，2 个反转，12 个未能取得两套完整的两秒记录。'),
       note('These are correlated scenarios, not 64 independent animals. Counts describe the sampled model inputs. The eight scramble-level means of the worst ratio averaged 0.918.',
          '这些场景彼此有关联，不能当作 64 只独立动物。计数描述的是模型输入样本。先按八组扰乱分别求最不利比值的均值，再平均，得到 0.918。'))
    page(54,L('The one late reversal','追查一次迟来的反转'),
       L('After ten seconds, 41 of the 64 settings had qualified motion for both models and both contacts. C22 retained its four regional gains in 40 of those 41.',
          '十秒后有 41 组在两种构型和两种接触下都满足运动条件。C22 其中 40 组仍保持四项改善。'),
       '24b_reversal.md · 24b_summary.csv · 24b_clock.csv · 24b_exchange.csv · 24b_runs.csv',
       fig(33,'P32, disk contact, thigh. Exchanging the applied histories distinguishes a change in section response from a change in the loads produced by motion.',
         'P32，圆形接触，大腿。交换已记录的载荷，可以区分截面响应的变化和运动产生的载荷变化。'),
       h('Replay the same load on the other shape','交换两边的载荷'),
       p('At the original step, the S15 thigh reached 146.32 MPa on its own history. C22 on the same history reached 127.78. On the C22 history they reached 208.81 and 187.19 MPa, respectively. C22 reduced the peak within either column. Comparing each shape on its own history reversed the ranking.',
          '原步长下，S15 大腿用自身载荷时达到 146.32 兆帕，同一载荷换成 C22 为 127.78。改用 C22 的实际载荷，两者分别达到 208.81 和 187.19 兆帕。在任何一列里，C22 都会降低应力。让双方各用自身载荷，排序就反过来。'),
       p('We repeated the complete episode twelve times across three step sizes and both contacts. The four original-step streams matched their recorded hashes. At 50 and 25 μs the anomalous late maximum disappeared. We retain the original exception because it is real for that numerical setting. It is a poor basis for inferring a repeatable biological instability.',
         '按三种步长、两种构型和两种接触共重跑 12 次。原步长的四条载荷流哈希与原记录一致。改成 50 和 25 微秒后，那个临近结束的异常峰消失。原结果对相应数值条件成立，仍保留在表中，但不足以支持可重复的生物失稳推论。'),
       note('For the 41 matched settings the median modeled cost-per-distance ratio was about 1.00045. There is no substantial energy saving here.',
         '41 个配对场景的模型单位距离代价比中位数约为 1.00045，看不出显著的节能收益。'))
    page(55,L('Can a muscle path still get through?','还给肌肉路径留了多少空间'),
       L('A wider profile can reduce stress while crossing an existing muscle line. The answer depends on how the line ends are treated.',
         '扩宽外廓可以降低应力，也可能与已有肌肉路径相交。处理路径端点的方式会影响结论。'),
       '25b_summary.csv · 25b_paths.csv · 30_dense.md · 30_dense.csv · 30_diagnostics.csv · 30_sweep.csv',
       fig(34,'A rising minimum distance from training lines consumes some of the load advantage. Each point is the best member found under the specified search cap.',
         '训练肌路的最小间距要求提高，部分力学余量随之消失。每一点只是对应限制下搜到的最佳成员。'),
       tab('Study 25|Four lower|Clear lines|Both|At 10 s, matched','第 25 组|四项下降|路径净空|两者兼有|十秒合格配对中',[
            'C22|32 / 32|0 / 32|0 / 32|0 / 25','T25|0 / 32|32 / 32|0 / 32|1 / 24','R25|32 / 32|32 / 32|32 / 32|23 / 25']),
       p('The primary check uses 5 ms poses, 48 samples on wrapped arcs, and projected crossings more than 30 mm from both line ends. The silhouette includes the cavity. We subtract a sampling allowance from the nearest boundary distance. R25 exceeded the prediction of at least 28 joint passes. A 25 μs subset retained all eight.',
         '主要检查以 5 毫秒姿态、绕行弧 48 点为准，取距路径两端均超过 30 毫米的截面交点。判断占用时把空腔算入外形，最近边界距离还要扣除离散采样余量。R25 超过事先预测的 28 组，25 微秒子集也保持 8 组通过。'),
       p('In 64 diagnostic replays we sampled all 2.56 million integration steps and 96 arc points. Minimum adjusted distance was 1.717 mm. Excluding 10 or 50 mm gave the same minimum. Including the ends instead produced 5.12 million intersections of the two attached FB lines. A line with a gap is not a finite muscle with an insertion.',
         '另做 64 次诊断复跑，逐一检查 256 万个积分步，绕行弧细化到 96 点。扣除余量的最小距离为 1.717 毫米。排除 10 或 50 毫米时最小值相同。计入端点后，两侧有附着的 FB 路径共出现 512 万次相交。中心线能通过，并不代表有厚度的肌肉及附着结构能通过。'))
    page(56,L('The cutoff can decide the count','滤波会改变达标计数'),
       L('A short impact and a sustained force can give very different peaks. We tested eight cutoff frequencies and the raw numerical signal.',
         '短暂的冲击和持续的受力可能给出很不一样的峰值。用八种截止频率和原始数值信号分别检验。'),
       '28_bandwidth.md · 28_25_summary.csv · 28_27_summary.csv · 28_31_summary.csv · bands28.py',
       fig(35,'R25 against S15 on its own histories, six resultants, two-second windows. The raw signal is a time-step-dependent numerical diagnostic.',
         'R25 与 S15 各自的实跑载荷，六分量模型，前两秒。原始信号是依赖积分步长的数值诊断。'),
       h('Where the threshold enters','筛选线为什么敏感'),
       p('We apply a second-order causal Butterworth low-pass filter to each local resultant before computing stresses. The primary cutoff is 5 Hz with zero initial state. The model contains idealized contact impulses. There is no animal measurement that selects a unique bandwidth or establishes 100 MPa as an injury boundary.',
         '在计算应力之前，对每个局部载荷分量使用二阶因果巴特沃斯低通滤波，主分析为 5 赫兹，初始状态为零。接触中有理想化冲量。没有这只动物的测量数据可以指定唯一的带宽，或确定 100 兆帕是损伤界线。'),
       p('R25 kept its relative four-cell advantage in all 32 settings for every tested bandwidth. The absolute count changed from 32 at 3 Hz to zero at 4 Hz. X31 was different. Its analytical relative count was 32 at 5 and 6 Hz, 27 at 7.5 Hz and zero without filtering.',
         'R25 在所有测试带宽中都保持 32 组相对改善。绝对达标数从 3 赫兹的 32 组到 4 赫兹的 0 组。X31 则不同。解析法相对改善在 5、6 赫兹为 32 组，7.5 赫兹为 27 组，不滤波时为 0 组。'),
       note('The 5 Hz comparison is useful because it was fixed ahead of these tests. That does not calibrate its physical fidelity.',
         '5 赫兹的价值在于检验前就已固定，便于公平比较。是否忠实反映活体骨骼的载荷传递，仍需另行校准。'))
    if limit<=56:return pages

    page(57,L('An independent solid calculation','用三维实体独立复算'),
       L('A second stress solver receives the same six load histories. It replaces the assumed sharing rule in the shank with the forces transmitted through two rigid plates.',
          '另一套求解器接收同样的六条载荷历史。小腿的两个构件由同一对刚性端板联结，分担比例由弹性求解自然决定。'),
       'solid29.py · direct29.py · 29_direct.csv · 29_circle_d.csv · 29_build_d.csv · 31_build_d.csv · 31b_balance.csv',
       h('Two solvers with different assumptions','两套求解器采用不同假设'),
       p('The analytical model superposes axial and bending stress, free torsion and Saint-Venant flexure in each annular component. An inhomogeneous Neumann solution restores the traction-free boundary. Torque is adjusted to remove the moment already supplied by the transverse forces. The primary rule shares those forces by area. For each component the fine grid samples 8,192 angles by 33 log-radius positions.',
         '解析法在每个环形构件中叠加轴向与弯曲正应力、自由扭转和圣维南弯曲剪切。求解非齐次诺伊曼问题以满足侧边界零面力，扣除横向力已经贡献的扭矩。主规则按材料面积分担横向力。每构件精细网格为 8,192 个角位置与 33 个对数径向位置。'),
       p('The solid model extrudes the sections as straight prisms. The left plate is fixed. The right plate receives a wrench translated from the middle section, including the half-span lever arm. Linear isotropic elasticity uses ν = 0.30 and a common unit modulus. Scaling this modulus changes deflection but cancels from stresses under these specified force boundary conditions. Shear and normal stresses all enter the invariant.',
         '实体法将截面沿直线拉伸成等截面柱，固定左端板。中截面载荷换算到右端板时包含半跨度的力臂。线弹性、各向同性，泊松比 0.30，使用共同的单位模量。在给定力边界下，统一缩放模量会改变位移，应力中的比例因子相消。所有正应力和剪应力都参与计算。'),
       eq('2 σ² = (σₓ − σᵧ)² + (σᵧ − σz)² + (σz − σₓ)² + 6 (τₓᵧ² + τᵧz² + τₓz²)'),
       tab('Mesh|Sectors|Wall|Axial|Thigh DOF|Shank DOF','网格|周向|壁厚|轴向|大腿自由度|小腿自由度',
          [[k,str(t),str(r),str(z),f'{6*t*(2*r+1)*(2*z+1):,}',f'{12*t*(2*r+1)*(2*z+1):,}']for k,t,r,z in [('a',32,2,64),('b',64,3,128),('c',96,4,256),('d',128,5,512)]]),
       p('The 27-node hexahedra use 4 × 4 × 3 Gauss integration. Repeated Schur elimination doubles the identical axial stack. The table counts full degrees of freedom before condensation. We recover unaveraged element results at 5 × 5 points per middle face, averaging the two axial derivatives. The transfer matrices are solved once per geometry, then reused.',
          '27 节点六面体用 4 × 4 × 3 高斯积分。舒尔消元反复将轴向相同的单元层数翻倍。表列静力凝聚前的自由度。在中截面逐单元取 5 × 5 点，两侧轴向导数取平均，横截面相邻单元不取平均。每套几何只求一次传递矩阵，随后复用。'),
       note('Against direct sparse assembly on small meshes, the largest relative central discrepancy was 2.10 × 10⁻¹¹ or less. On d the largest scaled force-balance discrepancy was 8.06 × 10⁻⁵. The circular test had a 0.157% maximum normalized field discrepancy. These checks do not validate a dinosaur bone.',
          '小网格和直接稀疏组装比较，中截面最大相对差不超过 2.10 × 10⁻¹¹。网格 d 的最大归一化合力平衡误差为 8.06 × 10⁻⁵ 以内。圆环测试的最大归一化场差约 0.157%。这些检查不能替代真实骨骼验证。'))
    page(58,L('Where the peak moved','热点在什么位置'),
       L('Two redesigns transfer the same 38 kg. Small differences in contour and load response can place their largest stress on different parts of the wall.',
         '两种构型都转移 38 千克。轮廓和载荷响应的差异，足以让最高应力出现在骨壁的不同位置。'),
       '31_shear.md · 31_match.csv · 31_derivatives.csv · 29_31_d_main_peaks.csv · 32_solid_faces.csv',
       fig(37,'One shaft and one contact law. Each field uses the actual wrench at that design’s maximum. Times can differ. The case endpoint also considers the other leg, region and contact law.',
         '单侧、单截面、单接触的例子。每张图用该构型达到自身峰值时的实际载荷，时间可以不同。正式场景判定还需检查另一条腿、另一部位和另一接触模型。'),
       h('A search that included the missing forces','把漏掉的力纳入搜索'),
       p('F27 came from a four-resultant search. To find X31 we trained on eight prior W27 and F27 motion settings, sampling around the earlier four- and six-resultant maxima. We included the transverse response in the shape derivative and relaxed the shank support limit from 1.20 to 1.35. The thigh limit was 1.60. Both training objective and geometry budget changed, so neither alone explains the difference.',
         'F27 来自四分量搜索。为寻找 X31，使用早期 W27 和 F27 的八个运动场景，在四分量与六分量旧峰值附近选取训练载荷。把横向剪切响应纳入形状导数，小腿支撑上限从 1.20 放至 1.35，大腿上限为 1.60。目标和空间预算都改变了，无法把差别全部归因于其中之一。'),
       p('Directional finite differences exposed errors up to 0.00314 in coarse derivative tests. In four dense tests the largest discrepancy was below 3.29 × 10⁻⁸. After switching from the training boundary solver to the archived Laurent shapes, the largest recorded normalized transverse discrepancy was below 0.171%.',
          '方向有限差分检查发现，粗离散的导数测试误差一度达到约 0.00314。四项加密测试的最大差小于 3.29 × 10⁻⁸。由训练用边界求解器切换到归档洛朗轮廓后，记录的横向响应归一化最大差小于 0.171%。'),
       note('X31 uses 192 kg in the thighs and 101 kg in the shanks. Its gross outer areas increase by 62.6% and 22.4% respectively. Equal mass does not imply equal anatomical space.',
         'X31 给大腿分配 192 千克，小腿 101 千克。外廓分别增加 62.6% 和 22.4%。质量相等仍可能需要更多解剖空间。'))
    page(59,L('Two predictions before the next run','先记录预测，再打开结果'),
       L('Six bodies, 32 settings and both contacts at 50 μs, with eight settings repeated at 25 μs. Both predictions were logged before these motions were generated.',
          '六套构型，32 个场景，两种足底接触，步长 50 微秒。另将其中八个场景用 25 微秒复算。生成这批运动前已经把两项预测记入本地文件。'),
       '31b_holdout.md · 31b_paths.csv · 26_31_fine_peaks.csv · 32_primary.csv · 32_check.csv',
       fig(38,'Prediction one concerns a relative improvement with clearance. Prediction two concerns an absolute screen with clearance. The sampled gaps only test component centerlines.',
          '预测一要求相对改善和净距同时成立。预测二要求绝对筛选和净距同时成立。净距只检查抽样的肌路中心线。'),
       h('The overlap matters','两种方法共同支持哪些场景'),
       p('Both methods agreed on all 32 G31 passes. For Z31 the solid model accepted 19 of the 26 settings accepted analytically. No extra setting passed only in the solid model. In both cases the stated minimum count was exceeded. Z31 still made the shank comparison worse. A favorable absolute result alone cannot establish bilateral improvement across regions.',
         'G31 的 32 组，两种方法完全一致。Z31 在解析法达标的 26 组里有 19 组也通过实体检验，没有仅实体法达标的场景。两项预测都超过所写下的最低计数。但 Z31 的小腿比较仍然变差，绝对达标无法单独证明两处共同改善。'),
       p('X31 was exploratory here. We found 18 analytical settings that both lowered all regional peaks and met 100 MPa. Twelve also passed the solid calculation, all inside the same set. We used this observation to specify a new replication before generating series 33.',
         'X31 在本轮属于探索结果。解析法的 18 个场景同时满足四项下降与不超过 100 兆帕，实体法通过其中 12 组。根据这个结果，在生成第 33 组运动之前规定了新的复验目标。'),
       note('The timestamps and hashes are local records. They make the sequence inspectable but do not constitute a publicly registered study.',
          '时间记录和哈希保留在本机，能查阅研究顺序，不能当作公开预注册。'))
    page(60,L('The shank can pay for the thigh','大腿减负，代价可能在小腿'),
       L('The design with the lowest median combined maximum is a poor choice if the aim is to make both regions better.',
          '若追求两个部位一起改善，按总峰值中位数最低来选构型会产生误导。'),
       '29_31_cases.csv · 29_31_summary.csv · 31_maps.csv · 32_summary.csv',
       fig(39,'The less favorable of the two contact ratios for each region. Values below zero on both axes mean all four tests improved.',
          '各部位取两种接触中较不利的比值，再换算为百分比变化。两个坐标都在零以下，意味着四项指标全部改善。'),
       h('A different answer under a different objective','目标不同，入选者也会不同'),
       p('The solid median maximum fell from 143.71 MPa in S15 to 100.51 in X31 and 99.72 in Z31. The corresponding median changes computed within pairs were −30.36% and −30.83%. Yet Z31 raised the less favorable shank ratio by a median 11.22%, while X31 lowered it by 7.34%.',
         '三维模型的总峰值中位数从 S15 的 143.71 降到 X31 的 100.51 和 Z31 的 99.72 兆帕。逐组计算变化率后，其中位数分别为 −30.36% 和 −30.83%。然而小腿在较不利接触下的应力比，Z31 中位数升高 11.22%，X31 降低 7.34%。'),
       p('G31 transfers no mass between regions. It preserved over 11 mm of sampled free centerline clearance and reduced all four peaks in this set, yet none of its cases met the absolute screen. H30, with a four-load certificate, narrowly lost one own-motion comparison. These tests order the same candidates differently.',
          'G31 没有跨部位转移质量，保持超过 11 毫米的采样自由肌路净距，并在这批场景里降低全部四项峰值，但绝对筛选一组也没通过。具有四载荷证书的 H30 在自身运动中仍有一组以很小差距落后。这些检验对同一组构型给出了不同排序。'),
       note('These are trade-offs among the candidates examined. No optimal design or evolutionary pathway follows from the comparison.',
          '这里只比较了已经接受检验的候选构型，不能由此认定最优形状或真实演化路线。'))
    if limit<=60:return pages

    page(61,L('One force, opposite effects','同一股力，两种相反的结果'),
       L('Both designs moved 38 kg from shanks to thighs. Restoring the recorded transverse forces increased the peak in F27 and reduced it in X31 in every new setting.',
         '两种设计都将 38 千克材料从小腿转给大腿。把横向力补回去，每个新场景中 F27 的最高应力都上升，X31 都下降。'),
       '35_interference.md · 35_cases.csv · 35_curves.csv · 35_summary.csv · check_interference.py',
       fig(40,'Only the two transverse components vary. Each value is a new maximum over all sampled sites and time steps, both sides, both regions and both contacts. The right panel lists one change per setting.',
          '只改变两个横向分量。每个数都跨全部采样位置和积分步、左右两侧、两个部位和两种接触重新求最大值。右栏每个点为一组变化。'),
       eq('σ(α)² = ‖u‖² + 2α u · v + α² ‖v‖²'),
       p('At a given site, u is the weighted deviatoric response to axial force and moments, and v is the response to the transverse force. Their cross term can be negative. For X31 in series 33, restoring the force lowered stress at the old maximum by a median 14.25 MPa. A new maximum elsewhere recovered 5.93 MPa. The median net change was −8.31 MPa. The medians need not add exactly.',
          '在同一位置与时刻，u 表示轴力和力矩引起的加权偏应力响应，v 表示横向力响应。二者的交叉项可能为负。第 33 组 X31 的原热点在补回横向力后，降幅中位数为 14.25 兆帕。热点转移后，中位数又回升 5.93 兆帕。净变化中位数为 −8.31 兆帕，各项中位数不必精确相加。'),
       p('Using the very same S15 history on both shapes gave +13.69 MPa for F27 and −7.93 MPa for X31. Exchanging F27 and X31 histories also preserved every sign. The effect survives fixing the load. The diagnostic changes resultants algebraically without solving a new motion.',
          '把完全相同的 S15 载荷施加到两者上，F27 的变化中位数为 +13.69 兆帕，X31 为 −7.93。互换两者载荷，升降方向也全部保持。这个诊断只在代数上更改载荷分量，未声称新载荷能由活体动作实现。'),
       note('The idea arose from series 31. The diagnostic prediction was logged after some series 33 motion data existed and before computing their zero-force comparison. This is an internal replication.',
         '想法来自第 31 组。记录诊断预测时，第 33 组已有部分运动数据，尚未计算移除横向力后的对照。因此这是内部复验。'))
    page(62,L('A range of directions preserves the sign','方向偏转，升降方向仍能保持'),
       L('At fixed motion and on the d mesh, the sign comparison extends to positive attenuations through full amplitude and local rotations up to 30° either way.',
        '固定运动，在网格 d 上，横向力可以缩小到任意正比例，最大不超过原值，局部方向还能向两侧各偏转 30°。'),
       '36_angle.md · 36_cases.csv · 36_summary.csv · angle36.py · check_angles.py',
       fig(41,'The triangular test uses two deliberately amplified force vectors as bounds. The curve reports the smallest X31 margin across settings, without the separate derivative condition for F27.',
          '三角形的两个端点故意超过原力幅值，用作包络。曲线显示 X31 在所有受测场景中最小的端点余量。F27 的导数条件单独检查。',94),
       eq('V± = V ± tan(h) R V      ·      0 &lt; ρ ≤ 1      ·      |θ| ≤ h'),
       p('Let R turn the transverse vector V by 90°. Every permitted vector ρ Rθ V is a convex combination of zero and V±. A norm of a linear elastic response plus a constant is convex. For X31 both extreme maxima are below the zero-transverse maximum. The weight on the extremes sums to ρ cos θ &gt; 0. The decrease therefore holds across the sector, even if the perturbation differs by step and shaft.',
          'R 将原横向力 V 旋转 90°。允许范围内的任意向量 ρ Rθ V 都是零向量与 V± 的凸组合。线弹性响应加常量后再取范数是凸函数。X31 在两个端点的最大值都低于移除横向力后的最高值，端点总权重为 ρ cos θ &gt; 0。因此扇形内都能下降，即使每步、每骨段的扰动不同。'),
       p('For F27 it suffices to keep the old maximizing site. Its zero-force response has a positive inner product with each extreme increment. Any nonzero permitted addition raises its norm. On d, all 32 and 64 cases passed both tests. The smallest X31 slack at 30° was 1.421 and 1.327 MPa respectively.',
          'F27 只需看移除横向力时的最大点。该点原响应与两个端点的增量分别做内积，结果均为正，所以允许范围内任何非零增量都会提高其范数。在网格 d 上，两批 32 组和 64 组全部通过这两项条件。30° 时 X31 的端点最小余量分别为 1.421 和 1.327 兆帕。'),
       note('The convexity argument is exact. The finite-mesh inequalities use floating point checks on the sampled time and space grid. This is a sensitivity range, without an empirical distribution of force directions.',
          '凸性推导是精确的。网格端点的不等式来自离散时间和空间上的浮点复核。这个角度用于敏感性测试，没有对应实测分布。'))
    if limit<=62:return pages

    page(63,L('Which signs survive refinement?','加密网格后还剩下什么？'),
       L('At just 1% of the original transverse force the F27 increase disappears in most cases on grid e. The claim about arbitrarily small loads is too strong.',
       '横向力只有原值的 1% 时，网格 e 的大多数 F27 场景都不再增压。不能把结论推广到任意微小载荷。'),
       '34_mesh.md · 34_summary.csv · 36_summary.csv · 37_finite.md · 37_cases.csv · check_sector.py',
       fig(42,'The denser meshes e and f use 160 and 192 sectors, six elements across the wall and 512 axially. The f shank has 30,700,800 degrees of freedom before condensation.',
       '网格 e、f 分别有 160 和 192 个周向分区，壁厚方向 6 层，轴向 512 层。网格 f 的小腿在凝聚前有 30,700,800 个自由度。',94),
       h('A weaker statement holds on all three grids','在三套网格上都成立的较弱结论'),
       p('Use a support plane at the full-load F27 maximum P₁. Let D and H be projections of the V and RV responses onto the normalized deviator there. With D positive, write s = D cos 30° − |H| sin 30°. A lower bound on the rise above the zero-force peak P₀ over the entire 50–100% sector is',
       '在原幅值下 F27 的最大点 P₁ 取支撑平面。令 D 和 H 为 V 与 RV 响应沿该点单位偏应力向量的投影。当 D 为正，记 s = D cos 30° − |H| sin 30°。幅值为 50% 至 100% 时，相对零横向力峰值 P₀ 的增量下界为'),
       eq('P₁ − P₀ − D + min(s / 2, s)'),
       p('For X31 multiply the endpoint slack on the previous page by √3 / 4. Across 96 settings on three grids, the smallest F27 and X31 margins were 1.295 and 0.563 MPa. Both signs hold in this finite sector. All checks used the original discrete times. The 288 tests include repeated meshes.',
       'X31 则把上一页的端点余量乘 √3 / 4。三套网格重复检查 96 个场景，F27 与 X31 的最小余量分别为 1.295 与 0.563 兆帕。这个有限扇形内升降方向均保持。共有 288 次网格检查，均限于原离散时刻。'),
       note('The F27 test at 1% gives 64, 6 and 49 increases in series 33. A sign at vanishing amplitude cannot be inferred from any single resolution.',
       '第 33 组在 1% 幅值时，三套网格读出 64、6、49 次上升。只看一套分辨率，无法判断微小幅值下的方向。'))
    page(64,L('The new two-second test','新场景中的两秒检验'),
       L('X31 passed the relative test in 64 of 64 new settings. The stricter combined test yielded 25 passes against a previously recorded target of at least 12.',
       '新一批 64 组中，X31 全部通过相对比较。更严格的联合标准事先要求至少 12 组，实际为 25 组。'),
       '33_transfer.md · 33_settings.csv · 33_runs.csv · 33_paths.csv · 33_cases.csv · 33_blocks.csv',
       fig(43,'Each pair has the same external conditions, command pattern, muscle allocation and total body mass. Every design has its own mass distribution and simulated motion.',
       '成对比较保持环境条件、动作指令、肌肉配额和全身体重相同，各自重算质量分布与运动。',95),
       h('Which comparison is being counted?','这次统计的是哪一种比较？'),
       p('We drew two scrambled Sobol offsets in each of 16 new blocks, then tested both friction centres. Five bodies and two contact laws give 640 integrations at a 50 µs step. A selected 16 settings supplied 160 more at 25 µs. All 800 reached two seconds. The two friction settings within a pair share the same offset.',
       '新增 16 个区组，每组两个扰乱的 Sobol 偏移，再分别使用两个摩擦中心。五种构型、两种接触模型，以 50 微秒推进，共 640 次积分。预选 16 组以 25 微秒再跑 160 次。800 次都达到两秒。同一偏移对应的两个摩擦条件有关联。'),
       p('At 5 Hz on d, the median peak fell from 145.18 to 100.89 MPa. The median of paired reductions was 30.95%. Taking the less favourable contact ratio separately for each part gave 24.98% improvement in the thigh and 7.74% in the shank. The largest of all 256 ratios was 0.9614. X31 retained a sampled gap of at least 2.096 mm.',
       '在 5 赫兹、网格 d 上，最高应力的中位数由 145.18 降至 100.89 兆帕。逐对求降幅后中位数为 30.95%。分部位取两种接触中较不利的比值，大腿降幅中位数 24.98%，小腿 7.74%。全部 256 个比值最大为 0.9614。X31 的抽样肌路间隙至少 2.096 毫米。'),
       note('Fourteen blocks supplied a joint pass. Dropping any one block left 21–25 successes among 60 settings. These designed settings are not a population sample.',
       '16 个区组中有 14 个至少出现一次联合通过。依次删去一个区组，余下 60 组中有 21 至 25 组通过。这些设计条件不能当作自然种群抽样。'))
    page(65,L('The longer prediction failed','时间拉长，预测落空'),
       L('We expected eight joint passes across 64 ten-second settings. Only four survived. Keeping the original denominator matters.',
       '事先预期 64 组中至少 8 组在十秒内联合达标，实际仅 4 组。必须保留原始分母。'),
       '33_transfer.md · 33_transition.csv · 33_summary.csv · 33_blocks.csv · check_forces.py',
       fig(44,'All four full-window successes were already among the 25 short-window successes. P02, P11, P17 and P28 were in four different blocks.',
       '完整窗口的 4 个成功场景均来自短窗口通过的 25 组。P02、P11、P17、P28 来自四个不同区组。',96),
       h('An unavailable comparison differs from a stress increase','缺失配对和应力上升要分开'),
       p('S15 supplied two qualified contact trajectories in 53 settings and X31 in 43. Only 39 settings supplied both bodies. Of those, 32 still improved in all four cells. Four cleared the combined test, 4/39 among comparable motions and 4/64 under the original plan.',
       'S15 有 53 组在两种接触下都得到合格轨迹，X31 有 43 组。两者共同合格的是 39 组，其中 32 组仍降低四项峰值，4 组通过联合检验。报告可比轨迹时为 4/39，按原计划则为 4/64。'),
       p('Of the 25 early passes, 13 lost a matched qualified trajectory. Eight more were observed failures. Five of the eight still improved relatively but crossed the stress line. The other three also lost a regional advantage. Every integration step through ten seconds entered the peak search for eligible motions.',
       '早期通过的 25 组中，有 13 组失去完整合格配对。另外 8 组观察到失利，其中 5 组仍有相对优势但超过应力线，3 组还丢掉了局部优势。合格轨迹的十秒峰值搜索涵盖每个积分步。'),
       note('Among the 39 pairs the median peak ratio remained 0.701. The median mechanical work per distance ratio was 1.0005 and the median speed difference +0.013 m/s. These small differences do not establish a locomotor advantage.',
       '39 对的峰值比中位数仍为 0.701。单位路程机械功比中位数为 1.0005，速度差中位数约 +0.013 米/秒。没有足够证据认为运动效率提高。'))
    page(66,L('How stable is a pass?','达标计数有多稳？'),
       L('The regional ranking and the absolute line answer different questions. One is much less sensitive to numerical choices here.',
       '部位间的相对排名和过不过固定门槛是两个问题。在这组实验中，两者对数值选择的敏感度差异很大。'),
       '33_summary.csv · 33_transition.csv · 34_cases.csv · 34_summary.csv · 34_staging.json',
       fig(45,'All 64 settings retained the four relative reductions at each displayed frequency. The line is a reporting convention. We lack a measured failure threshold for these constructions.',
       '图中各截止频率下，64 组均保留四项相对下降。应力线是报告规则，没有对应这些构型的实测失效阈值。',93),
       tab('Check|2 s|10 s|Both windows use 5 Hz','检验|两秒|十秒|均按 5 赫兹',[
        L('d · specified|25 / 64|4 / 64|Original endpoints','d · 指定|25 / 64|4 / 64|原定指标'),
        L('e · denser|26 / 64|5 / 64|Same trajectories','e · 加密|26 / 64|5 / 64|共用轨迹'),
        L('f · denser|28 / 64|5 / 64|Same trajectories','f · 加密|28 / 64|5 / 64|共用轨迹'),
        L('All three|25 / 64|4 / 64|Intersection of passes','三套均过|25 / 64|4 / 64|逐组取交集')]),
       p('The two denser grids both yielded five late passes. They disagreed on two labels among the 39 pairs across all three grids. At 25 µs, eight of 16 settings passed early, with seven positives shared across time steps. Only one positive was shared at ten seconds. These repeats cannot increase the primary denominator.',
       '两套加密网格均有 5 组在十秒达标，但三套网格在 39 组中有 2 组标签不完全一致。改用 25 微秒时，16 组中有 8 组早期达标，其中 7 组与原步长共同通过。十秒时两个步长只共同保留 1 组。重复计算不能扩大主要检验的分母。'),
       note('At 98, 99, 100, 101 and 102 MPa the early d-mesh counts were 2, 10, 25, 33 and 53. Single-digit pass differences deserve little biological weight.',
       '在 98、99、100、101、102 兆帕下，网格 d 的两秒结果依次为 2、10、25、33、53 组。少量达标数差异不宜作生物学解读。'))
    if limit<=66:return pages

    page(67,L('Take the twist away','拿掉扭矩，减压消失'),
       L('Is simple bending enough? Removing torque eliminated every reduction caused by restoring transverse force in the two designs.',
       '只靠弯曲能解释这个现象吗？扭矩归零后，两个构型都没有再出现横向力引起的峰值下降。'),
       '39_twist.md · 39_mirror.csv · 39_peaks.csv · 39_cases.csv · 39_summary.csv · check_twist.py',
       fig(46,'Every point comes from its own recorded series 33 motion. Compare the units carefully. The remaining changes without torque are measured in kPa.',
       '各点使用第 33 组各自的运动载荷。左右图单位不同。移除扭矩后剩余的变化用千帕计。',94),
       h('A symmetry test','利用对称性检验机制'),
       p('Reflection across the middle of a uniform prism swaps the identical plates. The fixed end defines the rigid reference. In the symmetry plane, axial force and bending generate even components, while torsion and lateral load generate the two shear components with an axial index. These groups are orthogonal in the von Mises norm.',
       '将均匀柱体沿中截面镜像，两个相同端板互换，固定端用于消除刚体运动。轴力与弯曲在对称面产生偶对称分量。扭矩与横向力产生带轴向下标的两个剪切分量。这两类分量在冯·米塞斯范数下正交。'),
       eq('σ² = ‖u‖² + ‖T w + v‖²     →     ‖u‖² + ‖v‖²  when  T = 0'),
       p('The new u contains only axial force and bending. At T = 0 the side-load increment in squared stress cannot be negative at any point. The measured minimum increase over 128 peak comparisons was 0.00137 MPa. Reversing torque acts like reversing both transverse forces. The largest discrepancy across paired maxima was 1.35 × 10⁻⁷ MPa.',
       '此处 u 只含轴力与弯曲。T = 0 时，横向力引起的应力平方增量在每个位置都非负。128 次峰值比较的最小增幅为 0.00137 兆帕。反转扭矩和反转横向力等效，两种反转的配对峰值最大差 1.35 × 10⁻⁷ 兆帕。'),
       note('The mechanism is destructive superposition of shear at a hot spot. Midplane symmetry need not hold in a curved or tapered bone.',
       '机制是热点附近两组剪应力部分抵消。弯曲或变截面的骨骼未必具有这种中面对称性。'))
    page(68,L('A small difference in outline','外形到底差多少'),
       L('The two thigh sections have almost the same width, about 322 mm. Their material areas are equal at 27,490.91 mm². Their shank shapes differ more.',
       '两个大腿截面的宽度都约为 322 毫米，材料面积同为 27,490.91 平方毫米。两者的小腿形状差异更大。'),
       '27_maps.csv · 31_maps.csv · 41_shape.csv · 41_boundary.csv · 39_cases.csv · 39_summary.csv',
       fig(47,'No translation, rescaling or best-fit rotation. On each rim, the largest distance to the nearest point on the other rim is taken in both directions.',
       '不平移、不缩放，也不旋转配准。每条边界先求到另一条边界的最近距离，再取双向最大值。',94),
       p('We sampled 65,536 points per Fourier curve. For coefficients cₖ, the distance to the nearest sample is at most π Σ |k cₖ| / 65,536. Adding the source allowance and subtracting the target allowance from each directed sample distance bounds the continuous comparison. This is numerical geometry, with ordinary floating-point arithmetic.',
       '每条傅里叶曲线取 65,536 点。若系数为 cₖ，连续边界到相邻采样点的距离至多为 π Σ |k cₖ| / 65,536。对每个单向离散最大距离加上出发边界余量得到上界，减去目标边界余量得到下界。这里采用普通浮点数值计算。'),
       h('Where is torque defined?','扭矩相对哪里定义？'),
       p('Removing V while holding torque fixed about a displaced origin changes the remaining torque by up to |r| |V|. The norm of the unit torsion response bounds the resulting change at every site. For the own-motion comparisons, any shift below 42.6 mm preserves the two signs at two seconds on d. This is a sufficient bound on the reference convention.',
       '若绕偏移后的原点保持扭矩不变，移除 V 后剩余扭矩最多相差 |r| |V|。乘以单位扭矩响应的最大范数，得到各点变化上界。各自运动、网格 d、前两秒时，原点偏移小于 42.6 毫米足以保留两种符号。这是参考点选择的充分界。'),
       note('At ten seconds, 39 F27–X31 pairs were eligible. All retained both signs, exceeding the 80% target. The S15–X31 test also had 39 pairs, but only 36 settings coincide. The two counts cannot be interchanged.',
       '十秒时，F27 与 X31 共同合格的 39 组全部保留相反响应，超过预设的 80%。S15 与 X31 也有 39 对，但两份名单只重合 36 组，不能互换。'))
    page(69,L('A lower peak, a higher average','最高点降了，整体读数却升了'),
       L('Hold the complete S15 thigh load history fixed. Now change only the thigh shape, or how we read the stress field.',
       '把 S15 的整段大腿载荷固定下来。接下来只换大腿的截面形状，或者只换应力读法。'),
       '41_location.md · 41_forms.csv · 41_peaks.csv · 41_cases.csv · 41_summary.csv · check_location.py',
       fig(48,'Changes are relative to the zero-transverse calculation on the same shape. Both legs and both contact laws contribute. The two plots have different vertical scales.',
       '每个差值都以同一构型移除横向力时的结果为基准，涵盖两条腿和两种接触。注意左右图纵轴不同。',93),
       p('At each time, integrate squared stress over all material, divide by area and take a square root. Only then maximize over time, limb and contact. The effect on X31 reverses. The largest point value falls in 64 of 64 tests, but the peak spatial RMS rises in all 64. For F27 both readouts rise. The joint sign contrast goes from 64 to zero, on each of d, e and f.',
       '先在每个时刻把应力平方对全部材料积分，除以面积再开方。之后才在时间、左右腿与接触之间取最大值。X31 的单点最高值在 64 组中全部下降，但空间均方根的峰值全部上升。F27 两者都上升。两构型一升一降的组数从 64 变成零，在 d、e、f 上一致。'),
       eq('R²(t) = w(t)ᵀ [ ∫ Bᵀ M B dA / A ] w(t)'),
       p('B maps the six resultants w to stress and M defines von Mises squared. Six by six Gauss quadrature per face gave normalized coefficient differences under 6.4 × 10⁻¹¹ against four by four. Using the elastic compliance instead of M, with unit modulus, also gave an increase in both shapes in every setting.',
       'B 将广义载荷 w 映射到应力，M 定义冯·米塞斯应力平方。每个面取 6 × 6 高斯点，与 4 × 4 的归一化系数差小于 6.4 × 10⁻¹¹。把 M 换成单位弹性模量下的柔度矩阵，作为应变能对照，两种构型在每组中也都升高。'),
       note('Local cancellation can coexist with a higher distributed load measure. Neither readout identifies biological failure without a tissue model.',
       '局部抵消和整体读数上升可以同时出现。若缺少组织模型，不能仅靠其中一种读数断言骨骼会失效。'))
    page(70,L('A moving strip through the wall','把测量窗沿着截面移动'),
       L('Between a point and the entire section, there is no unique way to choose an averaging region. We tried one more that keeps the material area fixed.',
       '从单点到完整截面，中间的测量范围有多种定义。这里让每扇窗覆盖相同数量的材料，沿周向移动。'),
       '42_windows.md · 42_columns.csv · 42_peaks.csv · 42_cases.csv · check_windows.py',
       fig(49,'The counts are identical on d, e and f. Testing 13 areas does not imply a monotone relation. The largest count among these choices was 15 at one eighth of the material.',
       'd、e、f 上计数一致。13 种窗宽下，变化并不单调。所测窗宽中，覆盖八分之一材料时，相反响应最多，为 15 组。',98),
       h('A finite search over a continuous shift','用有限个位置覆盖连续移动'),
       p('Integrate the squared stresses over the full wall depth of each angular column. Treat this column mean as constant in a coordinate measuring cumulative material area. For fixed width, the integral over a sliding strip is piecewise linear in its starting position. The maximum occurs with a start or an end on a column boundary. Both families were searched with circular wraparound.',
       '把每个周向分区的全壁厚应力平方积分，在累积材料面积坐标上将区内均值视为常数。窗宽给定时，积分是起点位置的分段线性函数。最大值必能在起点或终点与分区边缘重合时取得。两类位置都搜索，允许跨越周向零点。'),
       p('A scalar CPU integration re-evaluated all 9,984 retained spatial maximizers. The largest discrepancy was 2.1 × 10⁻¹² MPa. The entire-wall endpoint agreed with the direct area integral. The zero at the narrowest width is informative. Even that strip spans the wall, so it never becomes a point.',
       '独立标量程序重算全部 9,984 个保留时刻的空间最大值，最大差约 2.1 × 10⁻¹² 兆帕。覆盖完整面积时与直接积分一致。最窄窗的计数也是零，原因值得注意，即使最窄的条带也贯穿壁厚，与单点并不等价。'),
       note('This was an exploratory choice after seeing the whole-section result. The discrete column model resolves all translations of its own window. It leaves spatial discretization error in the underlying continuous field.',
       '看到全截面结果后才追加此探索。对这套分区近似，窗口的平移已覆盖完整。原连续应力场仍有空间离散误差。'))
    if limit<=70:return pages

    page(71,L('A gait that breaks the pattern','一种打破规律的步态'),
       L('After the twist check we tried four commands in 32 new settings. The faster published gait erased both short-window results. All comparisons were available.',
         '扭矩检验后，又在 32 个新场景中尝试四套指令。换成较快的公开步态，两项短时结果都消失了，所有场景都有可比数据。'),
       '40_drives.md · 40_settings.csv · 40_runs.csv · 40_cases.csv · 40_summary.csv · 40_availability.csv',
       fig(50,'S4 + 23 and S4 + 104 apply two previously selected T13 command vectors to every design. All rows keep the same eight blocks of offsets. The cutoffs were recorded before new motions.',
         'S4 + 23 和 S4 + 104 分别把早先 T13 挑出的两套指令施加给所有构型。四行共用八个区组的扰动量。判断标准在新运动前记录。',93),
       p('Each setting used S15, F27 and X31, two contact laws and four controls. All 768 integrations reached two seconds. The forecast for each S4-derived command was at least 28 joint signs in 32 settings and at least 28 regional improvements with a clear candidate path. Both tests gave 32 for all three commands. Adding the 100 MPa screen to the latter left 9, 14 and 5 respectively.',
         '每个场景包括 S15、F27、X31，两种接触与四种控制。768 次积分全都达到两秒。三套 S4 系指令事先各要求相反响应至少 28 组、区域改善且候选路径留空也至少 28 组。两项都各得到 32 组。后一项再加 100 兆帕门槛，依次剩下 9、14、5 组。'),
       p('We predicted fewer than 28 joint signs on S5. We observed none. The median X31 peak ratio to S15 went from 0.700 under S4 to 1.063 under S5. All 32 X31 thighs improved against S15 under both laws, but every shank comparison worsened. On S4 and its two variants the ten-second combined counts were only 3, 2 and 1.',
         '事先预测 S5 下相反响应少于 28 组，实际为零。X31 与 S15 峰值比的中位数从 S4 的 0.700 变为 S5 的 1.063。32 组大腿仍在两种接触下全部改善，但所有小腿比较都恶化了。S4 及两套变体在十秒的联合达标数仅为 3、2、1。'),
       note('S5 changes initial state and drive together. Only 31 of its 192 runs completed ten seconds. A short stress comparison supplies no evidence for sustained fast running.',
         'S5 同时改变初始状态与控制指令。其 192 次仿真中仅 31 次跑完十秒。短时应力比较不足以证明能够持续快跑。'))
    if limit<=71:return pages

    page(72,L('The peak moves down the leg','峰值从大腿移到小腿'),L('The thigh still improves. The change of controlling region explains why that improvement can disappear in a leg-wide score.','大腿仍然受益。决定整条后肢读数的部位改变，足以令总体优势消失。'),
       '45_summary.csv · 45_train.csv · 46_both.csv · 46_screen.csv',
       fig(51,'Highest von Mises stress over both sides and both contacts. Connecting segments pair the two regions of X31 within a setting.','左右两腿、两种接触中的最大等效应力。每条线把同一场景中 X31 的两处骨干连起来。',94),
       p('S15 peaks on the thigh in both gaits. For X31 the controlling region switches in 32 of 32 settings, including when both sections receive the same S15 histories. Restoring transverse loads to its S5 replay lowers the thigh peak in 29 settings. It lowers the leg-wide peak in none.',
         '两种步态下，S15 的峰值都落在大腿。X31 的控制部位在 32 组中全部切换，把 S15 的载荷原封不动给两种截面也如此。S5 回放中恢复横向力，X31 大腿峰值有 29 组降低，整条腿一次也没有。'),
       h('A design that failed the space test','一个过不了空间检验的方案'),
       p('We ranked nine other sections by the worst candidate/reference ratio in the first four blocks of S15 replay. C22 won at 0.915. We then computed its own 128 motions. All eight regional comparisons improved in every one of the 16 reserved settings. Requiring positive clearance eliminated all 16, as predicted from an earlier collision.',
         '在 S15 回放的前四个区组中，用最不利一项的候选与基线比值给另外九种截面排名。C22 以 0.915 胜出。随后单独运行它的 128 次运动，另留的 16 组中八项应力比较全部改善。但要求候选肌路间隙为正，16 组全部落选，与早先发现的冲突相符。'),
       note('These 16 settings test one selection rule inside an already examined experiment. A second rule needs a fresh set.','这 16 组属于考察过的实验，只能内部复核一次选择规则。第二种规则要用全新的验证集。'))
    if limit<=72:return pages
    def tall(b,k):return sum(int(r[k])for r in pick('47_both',body=b))
    nr,nx,ns=[tall(b,k)for b,k in [('R25','both'),('X31','both'),('R25','both_screen')]]
    k,v,late=[one('47_summary',arm=a,body='R25',window=w)for a,w in [('K',2),('V',2),('K',10)]]
    mr,mv=[format(100*(1-float(z['median_ratio'])),'.1f')for z in (k,v)]
    page(73,L('One section for two gaits','一套截面，两种步态'),L('A different choice after a failed space check. The test uses eight new blocks, with paired environments and matched drives throughout.','空间检验失败后重新选择。试验使用八个新的区组，环境逐组配对，指令保持相同。'),
       '47_robust.md · 46_screen.csv · 47_both.csv · 47_summary.csv · 47_choice.csv',
       fig(52,'At 5 Hz a pass requires lower thigh and shank peaks under both contact laws. Each design has its own dynamics. A missing pair counts as a miss.','在 5 赫兹下，两种接触都要降低大腿和小腿峰值。各构型运行自己的动力学。没有配对也计作未通过。',92),
       p('First require 160 of 160 clear paths in previous records, then minimize the same worst ratio. R25 won at 0.926. It keeps the S15 material areas in both regions but changes the outer envelope. We recorded forecasts of at least 24 joint passes for R25 and fewer than eight for X31 before 384 new integrations.',
         '先要求历史记录中的 160 项路径检查全部通过，再按同样方法把最大比值降到最低。R25 以 0.926 胜出。它保留 S15 两处骨材面积，但改变外部空间。384 次新积分前，预测 R25 至少通过 24 组，X31 少于 8 组。'),
       p(f"R25 passed {nr} of 32 settings, X31 passed {nx}. Median reductions in R25’s leg-wide peak were {mr}% on S4 and {mv}% on S5. Adding a 100 MPa screen left {ns} joint passes for R25. In the separate S4 ten-second test it passed all conditions in {late['joint']} of 32, with {late['pairs']} valid pairs.",
         f"32 组中 R25 通过 {nr} 组，X31 通过 {nx} 组。R25 整腿峰值降幅的中位数在 S4 与 S5 分别为 {mr}% 和 {mv}%。另加 100 兆帕线，两种步态同时达标的 R25 剩 {ns} 组。另看 S4 十秒，32 组中 {late['pairs']} 组可配对，全部条件都满足的有 {late['joint']} 组。"),
       h('What if we leave S15 out?','去掉参照后，两者谁更好？'),
       p('In a separate exploratory comparison X31 had the lower thigh peak in all 128 paired cells. R25 had the lower shank peak in all 128. X31 had a lower leg-wide peak in every S4 setting and R25 in every S5 setting. Comparing the worse of each design’s two gaits favoured R25 in 32 of 32 settings, by a median 18.19 MPa. Comparing the equal-weight mean favoured it in only nine.',
         '另作探索性直接比较。X31 的大腿峰值在 128 项配对中全部较低，R25 的小腿峰值则全部较低。比较整腿，S4 每组都是 X31 占优，S5 每组都是 R25 占优。若取各自较差的步态，R25 在 32 组中全部胜出，差值中位数为 18.19 兆帕。若两种步态等权取平均，它只在 9 组胜出。'),
       p('The weight on S5 that ties the two mean scores varies from 45.7% to 78.1% across settings. These weights encode the question asked. They have no empirical interpretation as time budgets.',
         '让两者加权平均相等的 S5 权重在各场景间从 45.7% 变到 78.1%。权重表示评价选择，没有实测的步态时间分配含义。'),
       note('R25 takes 33.9% more thigh space and 43.2% more shank space. S15 itself fails the path test. It supplies a stress reference only. Space, stability and endurance remain unresolved.','R25 大腿和小腿的外廓面积分别多出 33.9% 和 43.2%。S15 自身也没通过路径检查，只提供应力参照。空间、稳定性与耐久性仍未解决。'))
    if limit<=73:return pages
    it=table('48_traction')
    predicts=sum(int(x['primary'])for x in it)
    second=sum(int(x['secondary'])for x in it)
    left,right=[sum(int(x[k+'_equal_R'])for x in it)for k in ('P','Q')]
    shift=100*median(float(x['delta_w'])for x in it if x['delta_w'])
    page(74,L('The ground changes the choice','地面会改变选择'),L('The gap between traction settings narrows by a third. The hypothesis now has to work on new ground conditions.','把两档抓力参数之差缩小三分之一，再换一批扰动条件，检验刚发现的现象。'),
       '48_traction.md · 47_traction.csv · 48_traction.csv · check_traction.py',
       fig(53,'S4 advantage A = R25 minus X31. S5 advantage B = X31 minus R25. Both use the leg-wide peak in MPa. With A and B positive the tie occurs at w = A / (A + B).',
          'S4 差值 A 为 R25 减去 X31，S5 差值 B 为 X31 减去 R25。取整腿峰值，单位兆帕。两数为正时，打平所需的 S5 权重为 A / (A + B)。',90),
       p('At equal weights all nine wins for R25 occurred at the lower traction centre. The observed increase of 0.15 in traction moved the tie up in all 16 pairs. We then chose centres of 0.875 and 0.975, used eight new scrambled blocks and ran 256 motions with both candidates, both laws and both gaits.',
         '等权时，R25 的九次胜出全在较低抓力一侧。抓力参数增加 0.15 后，16 对的交点都上移。随后把中心值改为 0.875 和 0.975，在八个新扰动区组中，对两种构型、两种接触和两套步态做了 256 次积分。'),
       p(f"We predicted at least 14 pairs with both gaps positive, A growing, B shrinking and paths clear. We obtained {predicts} of 16. For an upward shift of at least 7.5 percentage points as well, we predicted at least 12 and obtained {second}. Median shift was {shift:.1f} points. Equal-weight R25 wins went from {left} to {right} of 16.",
         f"事先要求两项差值保持正数、A 增大、B 缩小且肌路留空，预测至少 14 对，实际 {predicts} 对。还要求交点上移至少 7.5 个百分点，预测至少 12 对，实际 {second} 对。上移中位数为 {shift:.1f} 个百分点。等权时，R25 胜出的对数从 16 对中的 {left} 对变为 {right} 对。"),
       note('Offsets are matched within each pair. The intervention is a contact-model parameter. It does not identify ancient terrain, gait choice or injury risk.','每对内其他扰动相同。干预的是接触模型的参数，不能据此辨认古代地貌、步态选择或受伤风险。'))
    if limit<=74:return pages
    page(75,L('Finding a peak without hints','不看答案，重新找峰值'),L('Could pruning or the accelerator have manufactured the sign reversal? A CPU-only script can search every time and site in a full example.','剪枝或加速卡是否制造了相反响应？一份只依赖 CPU 的程序能搜索完整样例的每一个时刻与位置。'),
       'scan43.py · 43_box.csv.gz · 43_disk.csv.gz · 43_F27.csv.gz · 43_X31.csv.gz · 43_unprompted.csv',
       h('What the second program receives','第二个程序拿到什么'),
       p('Input is the unfiltered S15 thigh resultants from P01 of study 33, plus the d mesh response matrices for both shapes. A separate difference equation reconstructs the causal 5 Hz Butterworth response from rest. NumPy contracts the six Cauchy stress components into a quadratic form for every site.',
         '输入为第 33 组试验 P01 中 S15 的未滤波大腿载荷，以及两种形状的 d 网格响应矩阵。程序另写递推式，从零初态重建 5 赫兹因果巴特沃斯响应。NumPy 将每个位置的六个柯西应力分量组合为二次型。'),
       eq('40,000 × 16,000 × 2 × 2 × 2 × 2 = 10,240,000,000'),
       p('Each of 40,000 samples is paired with all 16,000 locations. Repeat for two legs, two laws, two sections and two force states. There is no time shortlist. The script reads the reference peak table only after it has committed all 16 maxima in memory.',
         '四万个时刻逐一匹配一万六千个位置，覆盖左右腿、两种接触、两种截面和两种横向力状态。不预选时刻。程序找到全部 16 个峰值并存入内存后才读取原始答案。'),
       tab('Section|Off, MPa|On, MPa|Change, MPa','截面|移除，兆帕|恢复，兆帕|差值，兆帕',[
           'F27|97.78685|111.49267|+13.70582','X31|104.89425|96.99624|−7.89801']),
       p('Both peak indices matched in 16 of 16 fields. Maximum absolute discrepancy was 2.41 × 10⁻⁹ MPa. The recorded run took 10.51 s. These values refer to one paired setting. The medians in Fig. 48 use all 64 settings.',
         '16 个峰值的时间索引和空间索引全部一致。最大绝对差为 2.41 × 10⁻⁹ 兆帕。本次记录用时 10.51 秒。这里仅用一个配对场景，图 48 的中位数采用全部 64 组。'),
       h('What could still be wrong','仍然可能错在哪里'),
       note('This test checks temporal filtering, stress assembly and the search. It reuses the same motion and finite-element responses. It cannot validate the bone geometry, elastic law or drive against a living animal.',
         '本项核对时间滤波、应力组合和搜索。运动和有限元响应仍然共用，因此不能据此证明骨骼几何、弹性本构或驱动符合真实动物。'))
    if limit<=75:return pages

    v=json.loads((R/'44_summary.json').read_text('utf8'))
    hw=table('44_hardware')
    r=one('44_hardware',task='47_motion',stage='transfer')
    z=table('44_fields')
    dt=sum(float(q['cuda_ms'])for q in z)/1000
    wall=sum(float(q['elapsed_s'])for q in z)
    added=sum(int(q['integrations'])for q in table('44_integrations')[1:])
    page(76,L('Accounting for the work','逐项核对计算量'),L('An integration is one time history. A new way of scoring it adds no new animal and no new integration.','一次积分产生一段运动记录。改变判分方式不会多出一只动物，也不会多算一次运动。'),
       '44_integrations.csv · 44_fits.csv · 44_fields.csv · 44_hardware.csv · 47_motion_summary.json',
       tab('Unit|Count|Scope','单位|数量|范围',[
          [L('Screened designs','快速筛选方案'),'12,582,912',L('Both size policies','两类体型政策合计')],
          [L('Previous integrations','前期积分'),'70,065',L('Original motion registry','原始运动总账')],
          [L('Additional integrations','新增积分'),f'{added:,}',L('Series 24 to 48','第 24 至 48 组')],
          [L('All integrations','累计积分'),f"{v['integrations']:,}",L('Includes 1,500 diagnostics','含 1,500 次诊断')],
          [L('Time steps','时间步'),f"{v['steps']:,}",L('Includes early stops','计入提前停止前的步数')],
          [L('Section searches','截面搜索'),f"{v['searches']:,}",L('170,377 objective calls','170,377 次目标调用')],
          [L('Field evaluations','场点评估'),f"{v['evaluations']:,}",L('Instrumented batches only','仅含记录的批次')]]),
       h('What ran on the machine','本机实测'),
       p(f"On a Ryzen 9 9950X, the 384 motions of study 47 used 23 workers in 547.62 s. The median sampled process load was {float(r['process_active_cores_median']):.1f} logical CPUs. The GeForce RTX 5090 evaluated the recorded batches in {dt:.1f} s of accumulated CUDA timing. Sum of batch wall times was {wall:.1f} s. Parallel work overlaps. These values cannot be divided to obtain a speedup.",
         f"锐龙 9 9950X 用 23 个工作进程在 547.62 秒内完成第 47 组的 384 次运动，进程负荷采样中位数为 {float(r['process_active_cores_median']):.1f} 个逻辑处理器。RTX 5090 记录的各批 CUDA 计时合计 {dt:.1f} 秒，批次墙钟时间相加为 {wall:.1f} 秒。并发任务存在重叠，两数相除不能得到加速比。"),
       p(f"Across {v['field_tables']} recorded cost tables the maximum absolute difference for {v['cpu_fields']:,} CPU comparisons was {v['max_MPa']:.2e} MPa. The direct time-by-site check on the previous page is separate. Device memory and utilization samples include other processes. The hardware report documents the earlier matched timing tests.",
         f"{v['field_tables']} 张成本表记录了 {v['cpu_fields']:,} 次 CPU 比较，最大绝对差 {v['max_MPa']:.2e} 兆帕。上页逐点穷举另计。设备显存和利用率读数包含其他进程。早期同任务的加速比测试见硬件报告。"),
       note('Count settings, blocks and designs separately. Repeated contact models and deterministic transformations of one trajectory are paired observations.',
         '区分场景、区组和构型。两种接触模型与同一轨迹的多次确定性变换都按配对观测处理。'))
    if limit<=76:return pages
    page(77,L('What would change the conclusion?','什么证据会改变结论？'),L('This is a computational experiment on an extinct animal’s reconstruction. The candidate names identify files, not species.','这是在灭绝动物重建上进行的计算实验。候选名仅用于区分文件，没有生物分类含义。'),
       'protocols/ledger.txt · TABLES.md · check.html · source/check_cross.py · source/scan43.py',
       h('Three ways to challenge the result','三种检验结论的办法'),
       p('Measure both periosteal and endosteal profiles at a documented shaft station. A realistic envelope or muscle volume could exclude every alternative here. Replace the idealized section by heterogeneous curved bone and apply independently measured shear and torsion. A section-wide metric already removes the apparent relief.',
         '在标明位置的骨干部位同时测量内外轮廓。真实的空间和肌肉体积可能排除这里的每个方案。再换成弯曲且材料不均匀的骨骼，输入独立测量的剪力和扭矩。仅仅把本研究的指标改成全截面均方根，局部减压现象已经消失。'),
       p('Test control policies fitted without candidate labels, with the same search effort, in an unsupported three-dimensional model. Validate the frequencies against force-plate data in living analogues before interpreting a threshold. Neither an extinct animal’s true gait nor a hunting outcome is observed here.',
         '在无外部稳定约束的三维模型上，隐藏构型名，以相同搜索量拟合控制。解释门槛前要用现生动物测力台数据校验频带。这里没有观察到灭绝动物的真实步态或捕猎结局。'),
       h('Primary sources and numerical references','原始材料与数值方法参考'),
       p('[1] Sellers et al. (2017). Investigating the running abilities of Tyrannosaurus rex using stress-constrained multibody dynamic analysis. PeerJ 5, e3420. DOI 10.7717/peerj.3420.',
         '［1］Sellers 等（2017），以应力约束多体动力学研究霸王龙奔跑能力。PeerJ 5，e3420。DOI 10.7717/peerj.3420。'),
       p('[2] W. Sellers (2017). Model files, figshare, DOI 10.6084/m9.figshare.4700275.v1, CC BY 4.0. Derived geometry, solver changes, load extraction, filtering, candidate sections and displays are project adaptations.',
         '［2］W. Sellers（2017），figshare 模型文件，DOI 10.6084/m9.figshare.4700275.v1，CC BY 4.0。项目另做几何处理、求解修改、载荷提取、滤波、截面构建和可视化。'),
       p('Method references include DefElement, Lagrange elements, the DOLFINx linear elasticity demonstration, MFEM StaticCondensation and the sectionproperties theory guide. None supplies material measurements for Stan.',
         '数值方法参照 DefElement 拉格朗日单元、DOLFINx 线弹性示例、MFEM 静态凝聚及 sectionproperties 理论指南。这些资料没有提供 Stan 的材料实测值。'),
       note('Forecasts are timestamped locally. No third party registered them. This independent study has not been peer reviewed. The data package includes tests that failed.',
         '预测在本机留存时间和摘要，没有第三方预注册。本项独立计算研究尚未同行评议。数据包保留了未通过的检验。'))
    return pages
