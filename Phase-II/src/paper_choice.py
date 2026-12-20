"""04. A finite task, mechanical feasibility flags, binary anatomical reports and transfer."""
from choice_figures import *
P='04_OneBit'
def paper():
    d=Article(P,'One bit about an arm. A binary measure of segment allocation can outperform exact total length in a grasp model',
        'One bit about an arm','Functional morphology   /   Information and action')
    d.style="""
    .first h1{font-size:43px;margin:2px 0 8px}
    .first .sub{color:var(--teal);font:21px/1.22 var(--title);margin:0 0 14px}
    .first .flow>p:not(.note){font-size:15.55px;line-height:1.43}
    .first .by{margin-bottom:12px}
    .first .flow figure{margin:11px 0}
    .small .flow>p:not(.note){font-size:15.6px;line-height:1.42}
    .smallrefs .refs p{font:14px/1.35 Georgia,serif;margin-bottom:8px}
    .mono{font-family:Consolas,monospace;font-size:.94em}
    """
    def pg(tag,title,s,style='',depth=1):
        d.page(title,label(tag)+h2(title)+s,depth=depth,tag=tag,css=style)
    def f(i,g,txt,src):
        return d.fig('Fig'+str(i),g(),f'<b>Figure {i}.</b> '+txt,src)
    def t(v):return f'{int(v):,}'
    example_row=data().loc[202];a=example_row
    assert (a.only_mass,a.known_length,a.allocation_score,a.joint_value,a.available)==(1865,1879,2003,2023,2256)
    d.page('Abstract',
        label('Research note   /   Discrete motor decisions')
        +'<h1>One bit about an arm</h1>'
        +'<div class="sub">A binary measure of segment allocation can outperform exact total length in a grasp model</div>'
        +'<div class="by">Project APEX &nbsp; · &nbsp; Research draft &nbsp; · &nbsp; 20 December 2026</div>'
        +f(1,split,'Equal sums, disjoint solutions. A, two shaft models drawn straight for comparison. Exchange d moves length from the upper arm to the forearm relative to a common ratio. B, every accepted tilt in a sampled grasp task. Rings mark the actions of a binary policy. The two builds differ by 60 mm per segment.',FLAGS+'   ·   condition 202, i = 4, j = 8 or 20, 70 kg')
        +h3('Abstract')
        +para("""Which dimension of a limb matters when choosing a movement? Using an articulated reconstruction as a starting geometry, we varied the forelimb shafts of a <i>Tyrannosaurus</i> model. A controller knew the mass of a presented object and could receive one binary report about the arm. We maximised the number of feasible choices on a grid of 609 builds, six loads and 41 shoulder tilts.

In a development setting, knowing the combined shaft length exactly covered 1,879 of 3,654 build–load pairs. One bit about how that length was divided covered 2,003. A single bit based on both coordinates could cover at most 2,023. One unloaded wrist-span comparison attained the bound. With independent errors of ±0.5 mm across loads, that fixed rule covered 2,021.

An allocation bit beat complete length information in 378 of 450 conditions under separate calibration. It tied in 54 and lost in 18. Transporting the same actions was less reliable. The result concerns conditional mechanical opportunities. It neither assigns a function to fossil forelimbs nor estimates a sensory threshold in a living animal.""")
        +note('Keywords &nbsp; · &nbsp; segment proportions, side information, constrained motion, action selection, exact optimisation'),css='first')
    pg('01   /   Question','What would a controller need to know?',
        para("""A long and a short forearm can end at different places even when paired with upper arms that make the two sums equal. It follows that total length can fail to identify a suitable action. This observation does not tell us whether a much poorer measurement of how length is allocated could be more useful on a whole task set.

Debate about the small forelimbs of <i>Tyrannosaurus</i> includes their potential functions and the evolution of reduction among theropods """+cite(1,2)+""". Here the forelimbs supply a demanding geometry for a question about information. We neither infer a habit from one feasible grasp nor require the task to have occurred in nature.""")
        +h3('What varies, and when')
        +para("""Imagine two stages. A reporter reads the arm once. It sends either 0 or 1 to a controller. The controller later learns the object mass and must choose one shoulder tilt. This abstracts the distinction between sensing and choosing familiar from grip experiments and work on grasping under uncertainty """+cite(3,4)+""". An anatomical measurement is available before the particular task arrives.

Our problem is related to coding with side information """+cite(5)+""". The receiver already knows one variable, the mass. The report need not identify the arm. Any action that passes the assigned test earns one point. The score can therefore improve when an ambiguous report groups arms that share useful angles.""")
        +table('Known quantity|When available|Allowed dependence',[
        'Environment|At calibration|May set both report and actions',
        'Build|Before load|May set the binary report',
        'Mass|At presentation|May select one action per report',
        'Outcome|After action|No retry or trial update'],'left dense')
        +h3('Boundaries of the comparison')
        +para("""The animal does not receive a direct advantage for having a sensor. We measure what information permits under an optimised policy. All pairs have equal weight, including those no tested tilt can handle. A zero score can therefore reflect the task, the movement menu or information loss. We give the maximum with full information in each comparison.""")
        +box('The unit is a build at a specified mass. There are 3,654 such pairs per condition. A count is a property of this table, not a sample of animals or an estimate of hunting success.'))
    pg('02   /   Mechanical model','Two lengths and one fixed offset',
        para("""The published dynamic model and associated geometry """+cite(6,7)+""" provide a starting mount. The BHI 3033 inventory """+cite(8)+""" does not provide an intact, individually measured arm for this exercise. The dimensions below are joint-to-joint vectors of the reconstruction. Fossil joint mobility depends on missing tissues and articulation constraints """+cite(9,10,11)+""". Our screened rotations do not reproduce cartilage or muscle routing.""")
        +h3('Building the grid')
        +para("""Use the lengths P = 377.057 mm and Q = 192.514 mm from shoulder to elbow and along the forearm. Retain the hand link R = 241.280 mm. Let s range from 0.9 to 1.4 in 0.025 increments. Transfer d from −70 to 70 mm in 5 mm increments. Positive d lengthens the forearm at the expense of the upper arm.""")
        +eq('p = sP − d &nbsp; , &nbsp; q = sQ + d &nbsp; , &nbsp; p + q = s(P + Q)','1')
        +para("""The reference wrist-to-shoulder displacement uses two link vectors and a fixed elbow offset. The 18 mm offset and the hand are excluded from the reported shaft sum. At each s, all 29 allocations have the same shaft sum and nominal arm mass. The forearm share is Q/(P+Q) + d/[s(P+Q)]. A sign test on d therefore compares the forearm fraction to its reference value even when s is unknown.""")
        +table('Model factor|Values|Count',[
           'Shaft scale|90 to 140% of the reference sum|21',
           'Exchange|−70 to +70 mm|29',
           'Load|40, 50, 60, 70, 80, 90 kg|6',
           'Signed tilt|−20° to +20° at 1° steps|41',
           'Allowed shoulder excursion|40°, 50°, 60°, 70°, 72°|5',
           'Moment rule|Projected, also resultant at shoulder|2',
           'Friction coefficient|0.8, 1, 1.2|3',
           'Capacity multiplier|0.8 to 1.2 at 0.1 steps|5',
           'Aspect ratio|0.55, 0.70, 1.00|3'],'left dense',lines=(4,))
        +note('The last five factors form 450 conditions. The development setting, index 202, uses 60°, projected moments, friction and capacity one, aspect 0.70. Earlier exploration informed the choice of motion family and load range.'))
    pg('02   /   Mechanical model','What qualifies as a hold?',
        para("""We rotate the two rigid forelimbs symmetrically with the trunk fixed, letting contact stop the motion. Each tilt selects an axis on a great circle through the reference direction at azimuth 320°. The commanded tilt is distinct from the subsequent angle travelled. A trial presents a centred ellipsoid between the hands. Its transverse semiaxis b follows from mass m, density 950 kg m⁻³ and aspect H. The other two semiaxes are Hb.""")
        +eq('b = [3m / (4π × 950 H²)]<sup>1/3</sup>','2')
        +para("""The presentation may adjust to the commanded trajectory. We retain a single principal contact with the prescribed 2° downward normal, screen the sweep, exposed hand vertex, object clearance and local pitch slack, and require that the stop fall within the allowed excursion. We impose neither pickup from the ground nor a single material position common to all possible axes.""")
        +h3('Force and self weight')
        +para("""At full load, each hand supplies vertical force Z = 9.80665m/2 N. Let θ = 2° and μ be friction. Resolve the squeeze in the contact plane. At a multiplier of 1.025 over the minimum horizontal squeeze, horizontal force Y and normal force N are""")
        +eq('Y = 1.025 Z / tan(arctan μ − θ) &nbsp; , &nbsp; N = Y cos θ − Z sin θ','3')
        +para("""The force split is prescribed. Optimising all admissible forces would ask a different question """+cite(12)+""". Let ℓ = [s(P+Q)+R]/(P+Q+R). Each side has mass ℓ(4.528149 + √ℓ − 1) kg. The self-weight bound during approach and the moments at full contact must pass. The normal cap is 650 N. The three joint caps are 360, 189 and 54 N m. Multiply all caps by the capacity setting times min(1, ℓ<sup>3/4</sup>).""")
        +para("""The projected rule uses the signed moments on the prescribed axes with symmetric limits. The additional rule also bounds the three-dimensional shoulder moment by the shoulder cap. Neither limits every off-axis wrist and elbow reaction. These are assumed capacities, not measured muscle strengths.""")
        +box('The study concerns choices among sampled contact opportunities. A different experiment in this release, 02, studies continuous axis sets and errors in the load reading. Its geometric guarantees cannot be imported into this task.'),depth=2)


    pg('03   /   Decision problem','The same bit must work at every mass',
        para("""Write F(b,m,a) = 1 for a feasible action a on build b at mass m, zero otherwise. Here b indexes the whole arm. Under a fixed condition, the reporter sends e(b) before the load is revealed. The decoder maps report and load to an action. For a fixed report the optimal score is""")
        +eq('V(e) = ∑<sub>m</sub> ∑<sub>z</sub> max<sub>a</sub> ∑<sub>b : e(b)=z</sub> F(b,m,a)','4')
        +para("""For binary reports z takes two values. No requirement forces the classes to have the same size. When the report uses a single variable, it can group nonadjacent values. In an ordered version we permit just one threshold. When the report can use both variables it may select any subset of the 609 arms.""")
        +f(2,tasks,'Two slices at the reference shaft sum. Rows show exchange in millimetres. Green cells pass. The red line separates d > 0 from d ≤ 0. Dark strokes are the action chosen in each class by an optimal sign rule. At 60 kg it favours a smaller tilt for positive d. At 80 kg many such arms have no feasible move.',FLAGS+'   ·   example at s = 1, columns 60 and 80 kg, mask.csv')
        +para("""If the reporter could change its label after learning the mass, it could group arms by the better of two actions separately at each mass. This establishes a useful upper bound. We do not give the reporter that extra information in the main analysis."""))
    obs=cube();all0=obs.reshape(609,6,41)
    split0=np.tile(np.arange(29)>14,21)
    split1=r('transfer_readings').distance.values<941
    def binary(k):return all0[k].sum(0).max(-1)+all0[~k].sum(0).max(-1)
    v=np.array([all0.sum(0).max(-1),obs.sum(1).max(-1).sum(0),binary(split0),binary(split1),obs.sum(0).max(-1).sum(0),all0.any(-1).sum(0)])
    assert list(v.sum(1))==[1865,1879,2003,2023,2243,2256]
    pg('04   /   Development setting','A coarse allocation cue beats exact length',
        f(3,example,'Optimal coverage by report type. The horizontal scale starts at 1,800 to show differences. Of 3,654 pairs, 1,398 have no feasible action. Complete length means observing s, while complete exchange means observing d. Each score is optimized separately in the same condition.',META+'   ·   row 202')
        +para("""Mass alone covers 1,865 pairs. The remaining opportunity is 391 pairs, the difference from full knowledge of the arm and load. One bit of allocation recovers 138 of these (35.3%). Exact total length recovers 14. The best binary report about both coordinates recovers 158 (40.4%).""")
        +cap('<b>Table 1.</b> Counts out of 609 at each load. The same report is used for all six columns.')
        +table('Report|40 kg|50 kg|60 kg|70 kg|80 kg|90 kg|Total',[[name,*row,t(row.sum())] for name,row in zip(['Mass only','Length, exact','Exchange, bit','Both, bit','Exchange, exact','Both, exact'],v)],'dense',lines=(2,4))
        +para("""In this setting the allocation bit adds 68 cases at 60 kg and 65 at 70 kg, out of 138 added in total. It changes nothing at three masses. The joint bit trades a loss of one case at 70 kg for gains of 13 and eight at 60 and 80 kg."""))
    pg('05   /   Exact search','The best one-coordinate report',
        para("""At n possible levels, complementary binary reports implement the same action rule after exchanging labels. Fix the first level at zero. This leaves 2<sup>n−1</sup> partitions, including the constant. For each report we pre-sum feasible cases over the hidden coordinate and apply (4). The search considers 2<sup>20</sup> patterns for length and 2<sup>28</sup> for exchange in each setting.""")
        +h3('An independent bound on the optimum')
        +para("""At any partial assignment of levels, consider a pair of actions for a given mass. A level already assigned must take its assigned action. A free level may take whichever gives more cases. Maximising this optimistic sum over pairs and adding across masses gives an upper bound. It permits a free level to choose its label independently at different masses.

We remove an action if a single other action does at least as well at every level of that mass. Identical rows require only one representative. We recursively fix a label and prune subtrees below the witnessed score. A better leaf would falsify the proposed optimum. If the pessimistic sum, using the smaller count at every free level, reaches the same bound, every completion ties. This check independently counts the optimal partitions.""")
        +cap('<b>Table 2.</b> Development setting. Counts of optimal partitions identify complementary reports. Actions below are signed degrees in order of increasing mass.')
        +table('Coordinate|One threshold|Any bit|Optimal partitions|Mass-specific upper bound',[
          'Length|1,872|1,872|292|1,875','Exchange|2,003|2,003|1|2,074'],'dense')
        +table('Optimal exchange bit|40|50|60|70|80|90',[
          'd ≤ 0 mm|20|20|20|19|16|15','d > 0 mm|15|13|9|7|2|−20'],'dense')
        +para("""The unique allocation split at index 202 ignores the magnitude of d. One optimal decoder is shown. An action in an empty part of the table carries no physical interpretation. The exact command lists can have ties even when the partition is unique.""")
        +box('Across 450 conditions, unrestricted reports improve on one threshold in 101 cases for allocation and 232 for length. The largest gains are 16 and 23 pairs, respectively.'))
    u=data();col='complete_delta'
    assert (u[col]>0).sum()==378 and (u[col]<0).sum()==18 and np.all(np.sign(u.binary_delta)==np.sign(u[col]))
    results=[]
    for key,z in u.groupby('rom'):
        v=z[col]
        results.append([str(int(key))+'°',int((z.available==0).sum()),int((v>0).sum()),int((v==0).sum()),int((v<0).sum()),vtxt(v.min()),vtxt(v.max())])
    pg('06   /   Sensitivity','Where the comparison reverses',
        para("""For each of the 450 settings we recalibrated both alternatives. An allocation bit beat full length in 378 settings, tied in 54 and lost in 18. Replacing full length by its own best binary report yielded the same ordering in each setting. Magnitudes differed.""")
        +f(4,effects,'Differences by maximum excursion. Each row contains 90 conditions. The short dark line marks the median. Repeated values share a marker. Losses cluster close to zero and are enumerated in Table 3.',META+'   ·   allocation_score − known_length')
        +cap('<b>Table 3.</b> No access counts conditions with no feasible pair. These also enter the tie column.')
        +table('Limit|No access|Win|Tie|Loss|Minimum|Maximum',results,'dense')
        +para("""In condition 13 the projected rule, 40° excursion, friction 0.8, capacity 1.2 and aspect 0.7 left only 30 feasible pairs. Full length attained all 30. A bit of allocation covered 26. In contrast, all 270 cases with at least 60° of excursion favoured allocation on this grid. The grid weights are choices, so this fraction does not estimate a probability of transfer."""))
    g=r('grids');summ=[]
    for name,z in g.groupby('grid',sort=False):
        q=z.difference;v=z.loc[z.condition==202].iloc[0]
        summ.append([name,t(v.n),v['actions'],v.length,v['split'],int((q>0).sum()),int((q==0).sum()),int((q<0).sum())])
    pg('06   /   Sensitivity','A single threshold across environments',
        para("""We now retain the partition chosen at index 202 in every setting. Only the action decoder can adjust. The 0 mm cut wins against exact length 324 times, ties 86 times and loses 40 times. All 270 high-excursion comparisons still favour the split, but the smallest margin is four pairs. These checks were designed after examining the grid.""")
        +cap('<b>Table 4.</b> Reusing the sign of d on subsets. Length and Split are counts in setting 202. The last three columns compare all 450 settings in each row.')
        +table('Grid|Pairs|Tilts|Length|Split|Win|Tie|Loss',summ,'dense',lines=(1,5))
        +note('Growth ij keeps alternate shaft scales and alternate exchange values, starting at indices i and j. Command k keeps every fourth tilt starting at index k. All indices start at zero. The nominal mass support is unchanged.')
        +h3('Why the grid matters')
        +para("""On growth01, a condition with at least 60° of excursion favours length by one pair. Conversely, none of the four sparse movement menus shows any losses. Removing actions can erase the events that revealed a better choice. A weaker movement menu can therefore make a report look more consistently superior.

The original grid includes 29 exchange levels but only 21 shaft sums. A secondary complete-information comparison retained every possible subset of 21 exchange levels, a total of 4,292,145 subsets. With equal numbers of levels the full exchange advantage at index 202 ranged from 210 to 315 pairs. It was strictly positive for all subsets in 332 conditions. This separate analysis compared complete measurements of both variables.""")
        +box('All rows reuse existing mechanical records. The planned intermediate-angle and intermediate-build replications were suspended during archiving. None of the results in this table use newly positioned limbs.'),depth=2)


    pg('07   /   Joint information','An upper bound over 2⁶⁰⁸ possible reports',
        para("""Could the allocation result reflect the choice to observe one coordinate in isolation? We let one binary label depend arbitrarily on the full arm. The nominal search space has 2<sup>608</sup> distinct partitions up to label exchange.

Replace each decoder by two lists of actions A and B, one entry per mass. For a build b let n<sub>A</sub>(b) count its successful entries in the first list. Once the lists are fixed, the best possible report picks the larger count. The optimum is exactly""")
        +eq('V* = max<sub>A,B</sub> ∑<sub>b</sub> max{n<sub>A</sub>(b), n<sub>B</sub>(b)}','5')
        +para("""To see equality, any one-bit rule implements two lists and earns at most their score. Conversely, assigning each build to its higher-scoring list attains the expression. A tie may be settled either way.""")
        +h3('Excluding the remaining decoders')
        +para("""For mass m write U<sub>m</sub> for the largest union of two feasible-build sets. Even a reporter who knows the mass can cover at most U<sub>m</sub>. After assigning actions on the first k masses, let u<sub>b</sub> and v<sub>b</sub> denote the accumulated successes under the two lists. The following quantity bounds every completion.""")
        +eq('B<sub>k</sub> = ∑<sub>b</sub> max(u<sub>b</sub>, v<sub>b</sub>) + ∑<sub>m &gt; k</sub> U<sub>m</sub>','6')
        +para("""One additional task can raise the maximum by at most one on each build where either action succeeds. We discard duplicate or subset commands and prune any branch unable to improve on the best attained score. The primary program updates bit sets of builds at different differences in cumulative success. A second implementation counts successes in two integer arrays and tests the next higher score directly.""")
        +box('The sum of the six union bounds was 2,075 in setting 202. A shared report attained 2,023 and the search excluded 2,024. The joint bit improved on the better one-coordinate bit in 346 settings. Its maximum improvement was 30 pairs.'))
    pg('07   /   Joint information','A physical readout for a binary answer',
        para("""Two lists attaining the upper bound assign different scores to 482 arms. We noticed a linear separation between the two groups in the development data. Can a measurement at a single pose reproduce that partition?""")
        +f(5,partitions,'The teal and navy builds prefer opposite programs in Table 5. Grey builds tie and can be assigned either label. Gold is the 941 mm span threshold at the corrected measurement pose. No colour encodes anatomical plausibility.',FLAGS+'   ·   response.json, transfer_readings.csv')
        +cap('<b>Table 5.</b> Two lists of shoulder tilts in degrees. The span is read once without an object.')
        +table('Wrist span|40 kg|50 kg|60 kg|70 kg|80 kg|90 kg',['&lt; 941 mm|20|20|8|6|4|9','≥ 941 mm|20|20|20|19|16|15'],'dense')
        +para("""A 19° tilt and 49° rotation provide the readout. The first program is strictly better on 158 builds, the second on 324. Of the 127 ties some admit different successes at different masses. In this model the pose is available for all 609 builds at excursion limits of 50° or higher. We make no claim that a real animal could sense this distance."""),depth=2)
    pg('08   /   Readout error','Geometry of a failed pilot',
        para("""Let p₀ and q₀ now denote the two fixed segment vectors in metres. Let o be the elbow offset and S the shoulder centre. At an unloaded rotation matrix R<sub>u</sub> the right wrist centre is""")
        +eq('w = S + R<sub>u</sub> [o + s (p₀ + q₀) + d (q₀/Q − p₀/P)]','7')
        +para("""Here d, P and Q all use millimetres. The two hands are mirror images across the midplane, so the distance between wrist centres is −2,000w<sub>y</sub> mm. For a fixed pose this is affine in s and d. A threshold therefore defines a line. Whether that line separates the two classes depends on the mechanical table.""")
        +h3('How the offset changed the score')
        +para("""The first proposed measurement used 16° of tilt, 50° of rotation and a threshold of 954 mm. It accidentally treated the separate 18 mm elbow offset as part of the scalable forearm. Forward kinematics disagreed by up to 7.2014 mm. We retained the original threshold, used the correct offset and obtained 2,021 rather than the expected 2,023. The earlier Boolean action table and bound did not use this comparator.""")
        +table('Measurement|Last short¹|First long¹|Cut|Cases',[
        '16° tilt, 50° stroke|955.438|955.902|954|2,021',
        '19° tilt, 49° stroke|939.776|942.033|941|2,023'],'dense')
        +note('¹ Extremes in mm among builds with a strict preference for the corresponding program. Tied builds are excluded from the extrema.')
        +para("""The second readout was selected on the same data after checking integer tilt and stroke pairs. It is a construction. It has not received an independent test on new builds. Recomputing all wrist locations by direct rotation gave maximum distance discrepancies below 1.2 × 10<sup>−12</sup> mm. This checks arithmetic alone.""")
        +box('The gap between the two classes of strict preferences is 2.257 mm. A disturbance can harm individual tasks well before the total preference for a list changes.'))
    pg('08   /   Readout error','One reading or a new reading each time?',
        para("""Suppose the true span is y and a measurement can take any value in [y−ε, y+ε]. If this interval straddles the cut, an adversary may choose either report. A reading reused across masses guarantees the smaller of two total counts. With independent adversarial choices at each mass, only tasks that both programs solve are guaranteed.""")
        +f(6,uncertainty,'Worst-case counts across preselected errors. Orange and blue keep 941 mm and both lists. Green maximises the per-task guarantee over all thresholds and lists at the same measurement pose. Lines connect sampled radii. At zero all scores equal 2,023.',SOURCE+'transfer_error.csv')
        +para("""At ±0.5 mm, three builds can send either label. The fixed controller still guarantees 2,023 cases under the once-only criterion and 2,021 under the per-task criterion. Recalibration restores 2,023 for the latter. At ±10 mm the best recalibrated per-task count is 2,003. At ±150 mm it falls to the mass-only score of 1,865.""")
        +h3('Reoptimising under the per-task criterion')
        +para("""Sort all endpoints y±ε. Between consecutive endpoints every build is committed to one label or ambiguous. For each mass, maximise hits on the committed sets plus the intersection of the two hit sets on ambiguous builds. Sum across masses and retain the best cut. Equal endpoints change together. A single list for both labels is always allowed."""),
        style='small',depth=2)
    hh=data().query('accessible==1')
    rows0=[]
    for k,n in [('frozen','Fixed split and actions'),('decoder','Retuned actions'),('retrained','Retuned actions and cut'),('joint_value','Best joint bit')]:
        s=hh[k]-hh.only_mass
        rows0.append([n,int((s>0).sum()),int((s==0).sum()),int((s<0).sum()),t(hh[k].sum())])
    pg('09   /   Transfer','A good measurement and a poor action',
        para("""We kept the wrist pose fixed across the other task settings. Ninety conditions permit only 40° of excursion and cannot reach the readout. The remaining 360 include the development setting. Each comparator is evaluated against the best mass-only policy trained for the current condition.""")
        +f(7,transfer,'Both readouts use the same 941 mm cut. The lower points retain both action lists from setting 202. The upper points choose the best lists for the current environment. Each vertical segment joins the two scores relative to mass alone.',SOURCE+'transfer_transfer.csv')
        +cap('<b>Table 6.</b> All comparisons are against the mass-only total of 590,484 covered pairs.')
        +table('Information and calibration|Win|Tie|Loss|Total',rows0,'dense')
        +para("""In condition 224 the task changed to a sphere with friction and capacity 1.2. Using the original lists gave 908 cases against 1,744 for mass alone. The same threshold with retuned commands gave 1,818. A retuned decoder can always ignore a report. A frozen decoder does not have that option. The first row thus measures a cost of transport, with unequal calibration opportunities."""))


    pg('10   /   Verification','How the scores were checked',
        h3('From a contact to a Boolean entry')
        +para("""The 450 condition tables contain 67,416,300 command flags. We independently reconstructed them using stored moment coefficients for 197,258 principal contacts and an alternative force calculation. Of these contacts, 196,632 had positive pitch slack. All 8,706,224 positive and all 58,710,076 negative entries matched.""")
        +eq('Y = 1.025 Z (cos θ + μ sin θ) / (μ cos θ − sin θ)','8')
        +para("""The smallest absolute difference between normalized effort and a tested capacity setting was 2.47 × 10<sup>−8</sup> among the accepted-pitch records. This diagnostic covers the load test. It gives no margin on pitch or on an unmodelled change in the tissue envelope.

A preliminary independent implementation had set arm mass proportional to length and held strength constant. It disagreed with the earlier subgrid in 11,665 of 16,335,000 flags. The study implementation already used the coupled scaling on page 4. Restoring that scaling in the check removed every discrepancy before the denser table was analysed. Protocol 107h documents the correction.""")
        +h3('From flags to decisions')
        +table('Calculation|Method|Cross-check',[
         'Scalar bit|121,267,814,400 partition scores|900 optima and tie counts',
         'Joint bit|Branch and bound on program pairs|450 lower and upper tests in C',
         'Wrist span|Affine formula (7)|1,218 direct rotations',
         'Equal grid sizes|1,931,465,250 subset scores|GPU and CPU counts match'],
         'left dense')
        +para("""The portable solver includes direct enumeration on 75 tiny random tables. Its optional C check searches for each reported joint optimum and then rejects the next integer. These procedures validate the discrete optimisation independently of the mechanical assumptions. Exact integer results on this grid do not certify a continuous best action.""")
        +box('The raw contact logs and mechanical programs remain in the research directory. The portable 04 kit starts with selected contact coefficients. The equal-grid-size GPU sweep is recorded separately and is not repeated by that kit.'))
    pg('11   /   Interpretation','What a successful report can establish',
        para("""The best single report need not describe the most obvious dimension of a limb. At the same total shaft length, the positions of the elbow and wrist can make the mechanically admissible action sets disjoint. The sign of an exchange against a reference proportion can be valuable because an action list can then adapt to that difference. Performance is concentrated in a few load classes. It can vanish when an environment or excursion changes.""")
        +h3('What remains unobserved')
        +para("""The comparison between two builds in Figure 1 works because the controller has exact knowledge of mass in advance, a choice of tilted axes, and permission to present the object in an appropriate position. A natural encounter may provide none of these. The 941 mm rule additionally presumes a measurable span, bilateral symmetry and tightly controlled execution. The controller was selected with access to the full development table.

The finite contact library cannot establish how many movements a real animal used. A different constraint on the object position could eliminate some opportunities, while active elbows or compliant contact could introduce others. Shaft lengths and capacity settings were sampled as a grid without a genetic covariance model. Even the equal-level calculation assigns equal weight to specific builds. Real population frequencies are unknown.""")
        +h3('The testable implication')
        +para("""One experiment could present identical tasks to a physical linkage and vary the available readout. A useful comparison would hide the arm configuration, randomise the segment allocation at fixed sum, fix the object presentation across controllers, and evaluate held-out builds after calibration. Failure under that restriction would locate an important dependence of the model. This experiment has not been performed.""")
        +box('Our conditional finding is that one bit of segment allocation can carry more decision value than a complete length reading. It establishes neither selection for a larger arm nor an evolved ability to measure it.')
        +h3('Code and responsibility')
        +para("""The study is exploratory. The initiator framed the project. OpenAI Codex assembled data, wrote and ran code, performed checks, drew figures and drafted the text. No AI is an author. Human verification, authorship, disclosures, rights review and a durable repository remain necessary before submission. No living animals were used."""),'small')
    cache={v['key']:v for v in get(INPUT/'literature/references.json')}
    extra={'inventory':dict(cache['inventory'],source='Indiana University Press'),
           'padian':dict(cache['padian'],authors=['Padian K.'])}
    pg('12   /   References','Evidence and computational materials',
        listrefs('padian scherer grip robot sideinfo sellers scan inventory elbow epiphysis articular boyd',extra)
        +h3('Reproduction index')
        +para("""Tables are in <span class="mono">results/release/choice/</span>. Extract <span class="mono">04_OneBit.zip</span> and run <span class="mono">python -I check_arm_loads.py</span> and <span class="mono">python -I replay_choice.py</span> using Python 3.10 or later. Add <span class="mono">--native</span> with a C17 compiler for the second implementation. The kit contains protocols 107–107p, including amended and incomplete work.""")
        +note('Figure sources are in src/choice_figures.py. Protocol changes are indexed with the code.'),'smallrefs')
    return d
if __name__=='__main__':paper().cli()
