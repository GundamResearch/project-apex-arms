"""Illustrated mechanics and decision manuscript. Sources in load_figures and the proof kits."""
from load_figures import *
import pandas as pd
P='02_OneReading'
CARPENTER='https://www.researchgate.net/profile/Kenneth-Carpenter-2/publication/295369946_OSTEOLOGY_AND_FUNCTIONAL_MORPHOLOGY_OF_THE_FORELIMB_IN_TYRANNOSAURIDS_AS_COMPARED_WITH_OTHER_THEROPODS_DINOSAURIA/links/58c6f263a6fdccde55e412ad/OSTEOLOGY-AND-FUNCTIONAL-MORPHOLOGY-OF-THE-FORELIMB-IN-TYRANNOSAURIDS-AS-COMPARED-WITH-OTHER-THEROPODS-DINOSAURIA.pdf'
J=PFX+'apposition/'
D=J+'spacing/decision/'
S=J+'size/replay/'
V=PFX+'referee/'
SCENE='3D library · Source/reading.json · One reading.blend'
def header(n,s):return label(n)+h2(s)
def paper():
    d=Article(P,'How many grasping motions does an uncertain load require? A mechanical test on reconstructed Tyrannosaurus forelimbs','Forelimbs · Mechanics and decisions','Functional morphology   /   Motor control')
    d.style="""
    .first h1{font-size:38.8px;line-height:1.075;margin:0 0 7px}
    .subt{font:18.5px/1.35 var(--title);color:var(--teal);margin:0 0 14px}
    .first figure{margin-top:17px}.first .flow>p{font-size:15.45px;line-height:1.39}.first .flow>p.note{font:13.1px/1.35 var(--sans)}
    .su h2{font-size:28.3px}.su h3{font-size:16.7px}
    .su table{font:13px/1.27 var(--sans)}.su td,.su th{padding:4px 6px}
    .smallt table{font:12.9px/1.25 var(--sans)}.smallt td,.smallt th{padding:3.3px 6px}
    .k{font:700 14.5px/1.34 var(--sans);color:var(--teal)}
    .accent{color:var(--accent);font-weight:700}
    """
    d.page('Abstract',
       label('Research article    /    A conditional mechanical bound')
       +'<h1>How many grasping motions<br>does an uncertain load require?</h1>'
       +'<div class="subt">A mechanical test on reconstructed <i>Tyrannosaurus</i> forelimbs</div>'
       +'<div class="by">Project APEX &nbsp; · &nbsp; Research draft &nbsp; · &nbsp; 20 December 2026</div>'
       +h3('Abstract')
       +para("""A successful digital pose says little about how an animal might choose a movement before contact. We ask how many shoulder axes suffice to hold every member of a family of presented ellipsoids. A rigid mirrored model can stop on contact. It must choose its axis from one uncertain observation. We test a continuous cone of directions.

At fixed density, a 30–80 kg range and a stipulated 10 mm separation of shoulder meshes, an accurate cue requires two axes. A ±6 kg error requires exactly four. Allow 0.1° of execution error as well and no collection of axes guarantees a first-try hold. A supported touch makes two sufficient again. With mass independent of size, four commands and synchronized load transfer can cover the full range without a mass reading.

A change of less than 0.2% in the assumed elbow limit can alter the minimum. These bounds distinguish the value of information from the existence of a pose. Their sensitivity and uncertain joint anatomy preclude an inference of grasping behaviour in life.""")
       +d.fig('Fig1',first(),'<b>Figure 1. Both loads can read as 74 kg.</b> One nominal command works for both. The stopping angle and the elbow demand differ. At the right the elbow has less than 0.06 N m to spare under a 189 N m limit. Model values only. Adapted reconstruction [1, 2].',SCENE+' · 68 and 80 kg')
       +note('<b>Keywords</b> &nbsp; Grasp mechanics, bounded uncertainty, robust control, interval analysis, Theropoda'),css='first')
    d.page('The biological question',
       header('01    /    Introduction','A pose and a decision answer different questions')
       +para(f"""A short forelimb can exert force. Whether it can apply the right force at a reachable point is a second question. A third arises before the limb moves. How much must be known about the object to choose a suitable movement? A comparison of separately optimized poses silently gives the controller that information for free.

We take the <i>Tyrannosaurus rex</i> reconstruction used in a locomotion study {cite(1,2)} as a difficult, reproducible test geometry. BHI 3033 appears in a published inventory with 190 bones. We find no listed arm elements in that inventory {cite(3)}. The model’s arms are reconstructed. An effort scale comes from a calculation for a different individual, FMNH PR 2081 {cite(4)}. Neither source establishes the action tested here.""")
       +h3('Why separate reach, force and information?')
       +para(f"""Grasping prey and avoiding injury during feeding have figured in discussions of short theropod arms {cite(4,5,6)}. Evolutionary comparisons address the origins of reduction {cite(7)}. A geometric experiment can constrain one proposed task under specified assumptions. It cannot identify the selective history that produced the bones.

The admissible motions themselves are uncertain. Cartilage, joint preparation, and the way two surfaces remain opposed all affect what an investigator will call a possible pose {cite(8,9,10,11)}. We therefore vary a separation constraint and report an alignment measure separately. Neither is a fitted physiological limit.""")
       +h3('A deliberately small decision problem')
       +para(f"""Work on grip regulation and robust robotic grasping distinguishes conditions before contact from what can be adjusted during contact {cite(12,13,14)}. Here a command selects a constant shoulder axis. Rotation stops at first contact. The initial choice can be wrong even if the same two arms, given better information, could hold every object individually.

The construction is related to zero-error decisions with side information {cite(15)}. A single reading defines a set of possible objects. Two readings must lead to different commands if that combined set contains two objects with no common motion. A lower bound of this kind does not require a probability distribution or a particular learning algorithm.""")
       +box('<b>Two tests.</b> First we tie size to mass and let force adjust to the true load. Then we separate volume from mass and prescribe the same inward squeeze for all weights. In both, the test rig can place the object to suit the realized motion.'))
    d.page('Test fixture',
       header('02    /    Methods','The command sets the axis. Contact sets the stop.')
       +para("""We reflect the right arm to make a bilateral pair. The humerus, forearm and hand rotate as one assembly through at most 60° about a shoulder axis within a 20° cone. Elbow and wrist angles remain at the mounted values. Each choice specifies one axis and its mirror. If execution error is allowed, the entire error cap must fit within the cone. The two arms always move as exact reflections.""")
       +d.fig('Fig2',motion(),'<b>Figure 2. The mechanical task.</b> A, lateral detail of the working geometry [1, 2]. B, frontal section of a homogeneous ellipsoid at full load. Each hand supplies an inward component S and half the weight. Tangent marks show the tilted contact planes. The calculation ignores acceleration and slip transients.',SCENE+' · force equations (1–2)')
       +para("""The transverse semiaxis is <i>b</i>. Both other semiaxes are 0.7<i>b</i>. A fixed density of 950 kg/m³ initially ties <i>b</i> to mass <i>m</i>. The inward supporting normal on the right tilts 2° below horizontal. Each contact must lie at a supporting plane of the rigid hand. Coulomb friction with coefficient one bounds the resultant force to 45° from the normal. At full load the minimum horizontal squeeze per side follows from the remaining 43° of elevation.""")
       +eq('S<sub>min</sub> = (mg / 2) tan 47° , &nbsp;&nbsp;&nbsp; S ≥ r S<sub>min</sub> , &nbsp;&nbsp;&nbsp; g = 9.80665 m s<sup>−2</sup>','1')
       +para("""We usually require a multiplier <i>r</i> of 1.025. Normal force is capped at 650 N. The shoulder, elbow and wrist have respective limits of 360, 189 and 54 N m about their axes, and total shoulder moment cannot exceed 360 N m. We include arm weight. The cap values, presentation rule and joint axes are experimental settings. See Supplement S1–S3 for inputs, modifications and derivations.""")
       +note('<b>Presentation matters.</b> The fixture supplies the fore–aft position and height for each realized motion and object. Only the lateral reach is solved. This favorable rule removes the need to aim at a fixed external target. It is shared by positive and negative tests.'))
    d.page('First decision',
       header('03    /    Known density','Four commands cover every allowed reading')
       +para("""Let <i>s</i> be a reading with |<i>s</i> − <i>m</i>| ≤ <i>e</i>. A choice must work for every true mass in [30, 80] kg compatible with <i>s</i>. Start with exact execution and require at least 10 mm between the humeral and shoulder girdle surfaces on both sides throughout the motion. At <i>e</i> = 6 kg we can cover all readings with the following four commands.""")
       +d.fig('Fig3',one_set(),'<b>Figure 3. Turning mass coverage into a decision rule.</b> A, certified intervals of success. B, the corresponding intervals of safe observed values, including readings outside the true mass range. Endpoints are included. A and B work over a shared 0.2 kg band of readings. B and C meet at 73 kg, C and D at 73.8 kg.',V+'menu.json · four-primary')
       +cap('<b>Table 1.</b> An explicit solution for ±6 kg. At a tie either adjoining command works.')
       +table('Command|Tilt δ|Azimuth φ|Assigned reading (kg)|Largest stroke¹|Elbow bound¹',[
          (code,rec['spec'][0]+'°',rec['spec'][1]+'°',ts,f'{math.ceil(rec["rotation_deg_upper_micro"]/1000)/1000:.3f}°',f'{math.ceil(rec["limits"][1]*1000)/1000:.3f} N m')
          for code,rec,ts in zip('ABCD',[ACTIONS[k] for k in NAMES],['24–68.1','68.1–73','73–73.8','73.8–86'])])
       +note('¹ Rounded upward over each complete interval in A. Tilt specifies direction relative to the reference axis. Stroke specifies how far the arm turns around that axis. The two angles have different roles.')
       +para("""For example, 73.3 kg can mean anything between 67.3 and 79.3 kg. Command C covers that whole interval. Command D is justified at 74 kg because even its lightest possible load is then 68 kg. Only the first decision uses the noisy reading. The force rule in this first test uses the true weight, and the fixture still sets the presentation."""))
    d.page('Proof of minimality',
       header('04    /    Incompatibility','Why three cannot suffice')
       +para("""Consider the four readings in Figure 4. If two share a command, that command must work for every mass in the union of their possible intervals. We can rule this out six times using four incompatible pairs. The mechanical obstruction applies even if each mass has its own stop angle and squeeze above the required minimum.""")
       +d.fig('Fig4',ambiguity(),'<b>Figure 4. Four readings force four different choices.</b> A, possible true masses at ±6 kg. B, each edge is backed by an exclusion over all axes. The dark vertical edge on the right uses 62.375 and 79.25 kg, which occur at opposite extremes of readings 2 and 3.',V+'menu.json · four-primary · clique')
       +cap('<b>Table 2.</b> Exclusions used at 10 mm. The first row also holds with relaxed constraints.')
       +table('Mass pair (kg)|Readings separated|Reason this is enough|Proof cells¹',[
        '30 and 80|1, 4|The endpoints require different axes.|421',
        '30 and 74.375|1, 2 and 1, 3|Both middle intervals include 74.375.|26,986',
        '62.375 and 79.25|2, 3|Their opposite extremes conflict.|8,518',
        '67.25 and 80|2, 4 and 3, 4|Both middle intervals include 67.25.|9,391'])
       +note('¹ Terminal cells in the independent Cartesian calculation. The endpoint proof permits zero separation and a multiplier of one. Remaining rows use 10 mm and 1.025. See Figure 5 and S4.')
       +para("""The four readings must therefore have distinct commands. Together with Table 1 this proves an exact minimum, without limiting how finely the commands can be specified. At a larger error, two incompatible masses can give the very same reading. For example, 67.25 and 80 kg both allow 73.625 kg at an error of 6.375 kg. No increase in the number of commands resolves that observation."""))

    d.page('All directions',
       header('05    /    Verification','How to rule out every possible axis')
       +para(f"""A grid can miss a useful direction between samples. We therefore bound whole cells. Each cell contains candidate axes, and each object gets a separate interval of possible stopping angles. A cell is discarded only when a necessary condition fails throughout. Subdivision continues wherever the enclosure is inconclusive. We use real-ball arithmetic {cite(16)} with integer projections and check exact coverage of the starting domain.""")
       +d.fig('Fig5',diskmap(),'<b>Figure 5. Two complete exclusions.</b> Axes are projected onto an orthogonal plane with dimensionless coordinates (sin δ cos φ, sin δ sin φ). The rim is at 20°. Colour records the first decisive test in each cell. The pale grid shows larger subdivisions only. Counts include cells wholly outside the disk. They do not estimate probabilities. A uses the minimum squeeze and no spacing requirement. B uses a 1.025 multiplier and 10.1 mm.',V+'unspaced.json.gz, wall1.json.gz')
       +para("""For reach, we bound all hand vertices that could support the contact plane. For overload, we require the elbow to exceed its limit even at the minimum permitted squeeze, with any additional squeeze making the violation worse. For a spacing failure, one pair of material points proved too close is enough. A successful motion instead requires checking every potentially conflicting triangle pair along the entire approach.

We repeated the nominal exclusions in two coordinate systems, using a polar subdivision and a Cartesian disk. The latter contracts contact times by interval Newton steps. The calculations use the same source geometry. Neither is a second anatomical reconstruction."""))
    d.page('Sensitivity to execution and separation',
       header('06    /    Sensitivity','A tenth of a millimetre can remove the guarantee')
       +para("""At ±6 kg, increasing the required separation of the shoulder meshes changes the minimum. At 10.1 mm both bodies in Figure 1 can still read as 74 kg. They can no longer share any command. The switch occurs above 10.03 mm and at or below 10.1 mm.""")
       +d.fig('Fig6',intervals(),'<b>Figure 6. Proven regions in a model parameter.</b> Under exact execution the gaps between bars remain unresolved. Arrows extend to zero or above 10.1 mm. No cartilage thickness has been inferred.',V+'menu.json')
       +h3('Errors in choosing and executing a command interact')
       +para("""Let <i>h</i> bound the angular error of a command in any direction. At <i>h</i> = 0.1° and 10 mm, just two perturbations per command suffice to exclude a joint solution for 68 and 80 kg. Smaller cue error, reduced separation or a lower squeeze requirement can each restore the guarantee.""")
       +cap('<b>Table 3.</b> Selected exact minima for known density. All use the same object and mounting rules.')
       +table('Gap (mm)|Minimum r|Cue error (kg)|Axis error h|Minimum commands',[
         '10|1.025|0–3.2|0°|2','10|1.025|3.5625–5.6|0°|3','10|1.025|6|0–0.02°|4','10|1.025|6|0.1°|None suffice',
         '10|1.025|1.5|0.1°|2','9.5|1.025|6|0.1°|3','10|1.001|6|0.1°|3'],lines=[4])
       +note('The first two ranges leave a gap. The minima concern a guarantee on the first attempt.'),css='smallt')
    d.page('Supported sensing',
       header('07    /    Feedback','A light touch can replace a noisy first reading')
       +para("""Now allow a preliminary touch while a stand bears the entire weight. One inward motion with a squeeze of 45 N per hand is safe over the whole range at <i>h</i> = 0.1° and 10 mm in this rig. The observation is the angle where the hand stops. This is a measurement of geometry. With density fixed, it also conveys information about mass.""")
       +d.fig('Fig7',feel(),'<b>Figure 7. A supported probe sorts the two commands.</b> A, the nominal first-contact angle, calculated from the moving hand vertex. B, enclosed angle intervals at the limiting masses include execution error. Light bars add the observation error to each end. The decision threshold lies strictly between the expanded intervals.',J+'precision/touch_192.json and hand vertex 13278')
       +h3('The rule')
       +para("""Use a 19.9° tilt and 314° azimuth for the probe. Unload. At a reading of 46.45° or higher, use that same choice for the hold. Otherwise withdraw and present the object for a 5.8° tilt at azimuth 338°. The former holds 30–73 kg, the latter 70–80 kg. The overlap admits either outcome on ambiguous cases.

Even after ±0.2° observation error, objects at or below 70 kg must be sent to the first command and those at or above 73 kg to the second. A fresh execution error is allowed on reapplication. The endpoint obstruction in Figure 5A still requires at least two choices for a completed hold.""")
       +box('<b>The price of information.</b> The test adds a supported, reversible contact and may require a second presentation. If a missed touch ends the opportunity, this policy need not be attractive. The result establishes sufficiency under these rules. It gives no evidence of a sensory threshold in a living animal.',True))
    d.page('Separate size and weight',
       header('08    /    Independent loads','Can size alone guide the choice?')
       +para("""To remove the link between volume and weight, define a size index <i>k</i> = 950<i>V</i> with volume <i>V</i> in m³. One unit is about 1.053 litres. Let size and mass independently take any value from 30 to 80. Even objects of equal size can now have very different weights. The implied density range, 356.25 to 2,533⅓ kg/m³, is an engineering stress test. Keep the 10 mm gap, 0.1° execution error and 1.025 squeeze multiplier.""")
       +h3('One inward force schedule for every weight')
       +para("""An ideal stand transfers a fraction <i>f</i> of the weight to the two hands, from zero to one. Passive vertical reactions balance that fraction equally. Inward pressure increases in step, using the squeeze needed for the heaviest load. A command receives no weight reading.""")
       +eq('S<sub>*</sub> = 1.025 (80 g / 2) tan 47° ≈ 431.17 N , &nbsp;&nbsp; F = (0, f S<sub>*</sub>, f m g / 2)','2')
       +d.fig('Fig8',forces(),'<b>Figure 8. Order of loading matters.</b> A, the allowed force paths fill a triangle. The red dashed line instead applies full squeeze without transferring weight. B, at the upper size endpoint of each of four commands, nominal execution, the latter preload violates the wrist limit in every case. Green spans the moments at full transfer for 30–80 kg. The examples illustrate sensitivity and do not rule out other schedules.',S+'preload_224.json')
       +para("""At each posture the joint moments are affine in contact force, with an offset from arm weight. The norm bounds and friction cones define convex constraints. Checking the three corners therefore covers every mass and every fraction of synchronous transfer. At zero force the grip is unloaded. Applying the full squeeze first can remove the counteracting torque from the vertical reaction, overloading the wrist.""")
       +note('This is an existence proof for a prescribed transfer law. It assumes that passive sharing and force regulation work exactly. We have not solved the mechanics of the stand, tissue compliance or neural control.'))

    d.page('Unknown mass',
       header('09    /    Results','Four choices even with exact size information')
       +para("""A scalar reading estimates <i>k</i> and says nothing about <i>m</i>. Four commands cover the full size–mass square with an error bound of one. To exclude three we need just four sizes on one edge of the square, where mass is fixed at 80 kg.""")
       +cap('<b>Table 4.</b> Full-square guarantees at 189 N m. Error and switch values are in size units. The listed readings force distinct actions, except in the final row where one observation is itself ambiguous.')
       +table('Error bound e|Minimum|Switch readings|Readings used for exclusion',[
        (a['error'],str(len(a['actions'])) if a['actions'] else 'Impossible',', '.join(kg(v) for v in a['switches']) or '—',', '.join(kg(v) for v in a['cues'])) for a in CRDATA])
       +para("""Each incompatible pair is tested with the option to increase squeeze above the required minimum. On the 80 kg edge even that freedom cannot reduce the number of commands. With increasing error, a larger range of objects must share a motion. At an error of 3, six readings are mutually incompatible. At 6, a single reading of 74 can indicate sizes 68 and 80. No command covers both.""")
       +h3('Observation by touch still works')
       +para("""Use the first command of the four, with tilt 19.9° and azimuth 307.5°, as a supported probe. The object remains on the stand under a 45 N inward touch per hand. Release the pressure, use only the stopping angle, and re-present if the command changes. The two rules below tolerate fresh bounded execution error, without a prior reading of either size or mass.""")
       +cap('<b>Table 5.</b> Sufficient policies for an angular reading. Starting at the left of a chain, advance once for each threshold strictly above the observed angle. Command definitions are in S6.')
       +table('Readout error|Commands in order|Descending thresholds (°)',[
        '±0.15°|ℓ, m, n, o|52.92, 49.55, 46.845','±0.275°|ℓ, e, f, g, d|53.36, 50.52, 48.035, 46.34'])
       +para("""Four is minimal even with exact size information. Five is sufficient at the larger readout error. We lack a matching lower bound for that case. Unknown shape would require a new test.""")
       +box('<b>Scope.</b> Geometry supplies enough information to select the axis. The support mechanism still responds to weight. An animal’s ability to regulate this reaction remains unknown.'),css='su')
    d.page('Rounding sensitivity',
       header('10    /    How much precision is meaningful?','A rounded input changes the minimum')
       +para(f"""The reference elbow scale borrows a working force estimate from Carpenter and Smith {cite(4)}, pp. 110–111. Multiplying the printed 650.6 N by 0.29 m gives 188.674 N m. The change to 189 N m is about 0.17%. At a size error of one unit, that difference changes the minimum from five commands to four. Both calculations use identical geometry and loading rules.""")
       +d.fig('Fig9',layouts(),'<b>Figure 9. Two constructions at a size error of one unit.</b> Each coloured bar covers all masses at the indicated sizes. Shading marks overlap between neighbouring choices. A shared width of two units suffices for this error. The two panels have separate command names. Lower bounds come from incompatible observations, independently of the choice of bars.',S+'weights_224.json, decimal_forces_224.json')
       +h3('The source does not resolve that difference')
       +para("""The same pages give intermediate moment terms of 81 and 107.9, summing to 188.9 N m when expressed as moments. Using intermediate forces of 1,474 and 1,962 N and a 0.055 m moment arm instead gives 188.98 N m. These are ways to combine rounded entries from one calculation. They are neither independent observations nor an uncertainty distribution.

A refined test brackets the switch. At 188.830 N m five are necessary. At 188.837 N m four suffice (S7). Both intermediate products therefore permit four. At 188.674 N m, exact size information still permits four, while errors from 1 through 1.5 require five. More numerical precision cannot determine which input is biologically appropriate.""")
       +note('This is a sensitivity test of a torque scale borrowed from another specimen. We impose it symmetrically at a fixed elbow angle. The source estimated flexor force in a specific model. Its assumptions do not determine the limits of the present rig.'))
    d.page('Mesh interpretation',
       header('11    /    Anatomical uncertainty','Clear of bone does not imply a working joint')
       +para(f"""A large gap can leave little opposing surface. To audit that possibility, we traced rays from near-joint triangles at 121 steps of each motion. We report the area of emitting faces whose rays meet selected opposing faces within 40 mm and with normals within 45° of opposition. Treat the statistic as a geometric diagnostic. Compare the surface tests in {cite(11)}.""")
       +d.fig('Fig10',surface(),'<b>Figure 10. Different surface definitions give different trends.</b> The four commands in Table 1 each approach the smallest object in their own verified interval. A uses the facing subset of the girdle. B includes all nearby emitting humeral faces. Several paths nearly coincide. The curves are sampled statistics, separate from continuous triangle separation proofs.',D+'{light,bridge,connector,heavy}_rays.csv.gz · mirror 0, radius 80, smooth')
       +para("""In the facing subset, the girdle estimate starts at 29.77 cm² and falls to 9.43–10.86 cm² at contact. For the humerus with the same facing rule it falls from 14.99 to 7.54–10.01 cm². Including all nearby faces gives 15.24 to 16.80–19.52 cm² for the humerus. A single favourable curve would conceal that dependence.""")
       +h3('An important choice of mount')
       +para("""The original geometry left only about 6.87 mm between the shoulder meshes at rest. A fixed translation in the sagittal plane improved separation. We chose it using a different pair of axes before searching the full cone. Those two axes alone could never maintain 10 mm over the prescribed 60° sweeps anywhere in the translation box we tested. Other azimuths could, at the selected mount.

The translation does not establish articular engagement. A stricter alignment criterion could remove some or all of the successful commands. No ligament model, cartilage map or joint reaction limit is fitted here."""))

    d.page('Discussion',
       header('12    /    Discussion','What can a repertoire tell us about evolution?')
       +para("""A large family of postures can still leave a controller without a safe first choice. A single useful observation can also make several actions redundant. The contrast between Figures 5 and 7 arises without changing one bone. The implications extend to digital reconstructions where each object has been given a separate optimized pose. Such poses are candidates for a behavioural rule. To establish that rule one must say which variables are observable when the action begins.""")
       +h3('The outcome worth testing')
       +para("""Our proposed experimental contrast holds material geometry and effort limits constant while changing the timing of information. In a physical rig, a controller could be randomized between one estimate, a reversible supported probe and a loaded first contact. At fixed density the predicted advantage of probing comes from overlap between the ranges of two actions. When mass and size vary independently the controller also needs a load-sharing mechanism. Force sensors on the stand and both contacts could directly test the difference between a ramp and premature squeeze.

Moving the elbow at fixed total arm length would test whether proportions change the cost of choosing a motion. This would require plausible costs for movement and feedback, and tests on objects outside the fitted set.""")
       +h3('Limits that can change the result')
       +para("""The contact-normal convention, axis family, available excursion, shoulder registration, symmetry, mass allocation and squeeze reserve all narrow the problem. Allowing the elbows to flex or admitting more contact normals may invalidate the exclusions. Independent left and right errors, limits on articular alignment or a fixed target position may invalidate the constructions. The inferred counts also assume that an axis is the unit stored by a controller. A continuous feedback law might organize control in an entirely different way.

The loads are ideal rigid ellipsoids. We have no soft-body contact patch, ligament strain, angular momentum exchange, escape struggle or injury process. The endpoints describe holding an object against gravity. The task is neither a simulated kill nor a census of natural movements. A proof about this rig cannot decide why tyrannosaur forelimbs became short or whether they would subsequently enlarge.""")
       +box('<b>Conclusion.</b> In a declared grasp model it is possible to prove the number of movement choices required by an observation. The dependence on information survives removal of the mass–size correlation. Specific counts are fragile enough that they should travel with the controller, geometry and uncertainty assumptions that produced them.'))
    cache={x['key']:x for x in get(INPUT/'literature/references.json')}
    prior=dict(cache['inventory'],source='Indiana University Press')
    extras={'inventory':prior,
       'carp2001':'<span class="idx">4.</span> Carpenter K., Smith M. (2001). Forelimb osteology and biomechanics of <i>Tyrannosaurus rex</i>. In Tanke D. H. and Carpenter K. (eds), <i>Mesozoic Vertebrate Life</i>. Indiana University Press, 90–116. '+refurl('Chapter, pp. 110–111',CARPENTER),
       'padian':dict(cache['padian'],authors=['Padian K.'])}
    d.page('References and specimens',
       header('Literature    /    1 of 2','Specimens and functional morphology')
       +listrefs('sellers scan inventory carp2001 carpenter padian scherer epiphysis elbow',extras)
       +h3('Provenance of the illustrations')
       +para(f"""The digital bones in Figures 1 and 2 are adapted from Sellers and colleagues {cite(1,2)} under {refurl('CC BY 4.0','https://creativecommons.org/licenses/by/4.0/')}. We changed coordinates, units, mounting and poses, reflected the working limb and added material colours, a test load and annotations. The original authors have not reviewed or endorsed these changes.""")
       +note('The specimen inventory was checked against the '+refurl('BHI 3033 treatment','https://tb.plazi.org/GgServer/xhtml/A56387B0FF8B7079B0C4FF1294D7F5D5/6')+'. The absence of an element in a published inventory is a statement about the list. It does not establish what may have been found or identified later.'))
    d.page('References and availability',
       header('Literature    /    2 of 2','Joint motion, decisions and computation')
       +listrefs('mononykus articular grip robot boyd sideinfo intervals',extras,10)
       +h3('Data and code availability')
       +para("""The accompanying archive contains portable checks for the two load models, the declared geometry, command and exclusion tables, and source code for the figures. The full project also includes the original mesh archive, larger whole-body collision screens, failed proposals, supplementary sensitivity runs and the scripts that created the review inputs. See the reproducibility guide at the end of the supplement.

These are deterministic bounds. The full-coverage calculations do not require random seeds or a null distribution. Proposal searches and mathematical checks play different roles. The claims use successful interval certificates and rational comparisons. No unresolved search result is classified as an exclusion.""")
       +h3('Research status')
       +para("""This computational study used an AI coding agent to develop the tests, carry out the analysis, draft the text and prepare the figures. No new specimen handling or live-animal work was involved. Local protocol records preserve the order of development and changes. The work has not undergone independent review. Human contributors must verify the material, resolve authorship, funding and competing interests, and approve a repository release before submission.""")
       +note('The interactive laboratory is an illustrative companion. The proof files and numeric inputs, including the reference convention for reflected axes, govern the reproducible claims.'))

    def supp(j,name,body,mini=False):
        d.page('S'+str(j)+'   '+name,header('Supplement   /   S'+str(j),name)+body,
              depth=1,tag='Supplementary methods and results',css='su'+(' smallt' if mini else ''))
    a=get(INPUT/'traits/arm_facts.json')
    assert abs(sum(map(float,SPEC['kg']))-a['arm_segments_kg'])<1.e-9
    assert len(a['arm_actuators'])==10
    abc=lambda v:' &nbsp; '.join(f'{float(q):+.6f}'.replace('-','−') for q in v)
    supp(1,'What the reconstruction supplies',
      para(f"""We use the digital model of Sellers et al. {cite(1,2)}. The working frame is hip-centred with <i>x</i> anterior, <i>y</i> to the animal’s left and <i>z</i> upward. Coordinates precede the common sagittal translation. Exact inputs, including unrounded pin locations, are in <code>data/declared.json</code>.""")
      +cap('<b>Table S1.</b> Mounted joint locations in metres and reference directions before modification. An axis is normalized before use. Positive shoulder travel here uses the negative of the supplied first direction.')
      +table('Joint|Point (x, y, z)|Direction',[(j,abc(v),abc(SPEC['axes'][j])) for j,v in SPEC['pins'].items()])
      +para("""Translate forearm and hand geometry and the wrist pin by 18 mm along the normalized vector (514, −306, −802). This intervention resolves a digital elbow overlap at the mounted angles. No new rotation is introduced. The elbow pivot stays fixed. Then translate both moving assemblies, pivots and target by (−10, 0, −4.513552) mm relative to the fixed girdle and axial skeleton. The second shift preserves internal moments and the lateral reach equation. It changes the shoulder separation test.""")
      +cap('<b>Table S2.</b> Declared right-side masses and centres after the distal translation, before common translation. A small computational enclosure of ±10⁻⁸ in kg or m is used in the replay.')
      +table('Segment|Mass (kg)|Mass centre (m)',[(i,f'{float(m0):.7f}',abc(v)) for i,m0,v in zip(('Upper arm','Forearm','Hand'),SPEC['kg'],SPEC['com'])])
      +h3('A substantial mass uncertainty')
      +para("""The three records sum to 4.52815 kg per side. Multiplying the areas and fibre lengths of ten arm-related actuators by an assumed density of 1,060 kg/m³ gives 180.85 kg. This includes shoulder actuators and potentially trunk-supported tissue. We lack a measured distribution of that total among the moving segments.

We retain the declared segment values to define a reproducible mechanical example. Given uncertainty about how much muscle moves and where, the effort bounds should be treated as conditional even at nominal settings. The small numerical boxes are irrelevant to this biological uncertainty.""")
      +note('The numerical inputs represent one idealized individual in a reconstruction. No cross-individual variation, muscle force–length curve, fatigue or reliability of the borrowed effort scale is inferred.'))
    supp(2,'Contact geometry and equilibrium',
      para("""Let <i>u</i> be the negative reference shoulder axis after normalization. Let <i>p</i> be the normalized projection of vertical on the plane perpendicular to <i>u</i>, and <i>q</i> = <i>u</i> × <i>p</i>. A command has tilt δ and azimuth φ. Let <i>a</i> be its unit vector, <i>O</i> the shoulder and <i>v</i> a hand vertex measured from <i>O</i>. Its position at stroke θ is <i>X</i> = <i>O</i> + R(<i>a</i>, θ)<i>v</i>. The opposite limb follows the reflected positions.""")
      +eq('a = u cos δ + (p cos φ + q sin φ) sin δ','S1')
      +para("""Write γ = 2° and <i>n</i> = (0, cos γ, −sin γ). The hand must support the object at a point maximizing <i>n</i> · <i>X</i> over the hand. A tie can include an edge or face. The inward object normal there is <i>n</i>. With <i>b</i> the transverse semiaxis, the contact vector relative to the centre is (0, −<i>w</i>, 0.49<i>w</i> tan γ). The centre is on the midplane. The surface equation gives""")
      +eq('b = [3k / (4π × 0.49 × 950)]<sup>1/3</sup> , &nbsp;&nbsp; w = b / √(1 + 0.49 tan² γ) , &nbsp;&nbsp; X<sub>y</sub> = −w .','S2')
      +para("""Use <i>k</i> = <i>m</i> in the fixed-density case. Once lateral contact is solved, the fixture sets the remaining centre coordinates. At full support, equal vertical and opposite lateral forces cancel roll. Force balance also requires zero net longitudinal force. The two contact points differ only along <i>y</i>, so any nonzero equal and opposite longitudinal components would introduce a yaw couple. They must each vanish for point contacts without applied moments.""")
      +h3('Force limits and virtual work')
      +para("""For the right contact set <i>F</i> = (0, S, <i>mg</i>/2). Its normal component is N = S cos γ − (<i>mg</i>/2) sin γ. The tangential magnitude is S sin γ + (<i>mg</i>/2) cos γ. Requiring it to be at most N yields (1). A squeeze reserve is defined on S, not on N. The maximum of 650 N applies to N. If both components scale together from zero the friction inequality is preserved.""")
      +eq('M<sub>j</sub> = (X − J<sub>j</sub>) × F + ∑<sub>i ≥ j</sub> (C<sub>i</sub> − J<sub>j</sub>) × m<sub>i</sub> g e<sub>z</sub>','S3')
      +para("""This is the resisting moment required from the arm. At joint <i>j</i>, <i>J</i> is the pivot and the sum runs over distal segment centres <i>C</i>. All points and axes refer to the current posture. Compare the magnitude of the projection along each joint axis with its assigned limit, and additionally the shoulder norm. The limits are symmetric. They impose no finite limit on the off-axis wrist or elbow reaction moment.""")
      +note('Numerical examples use the same positive horizontal squeeze convention throughout. Mechanical force is measured in newtons. Contact area is absent, so we make no inference about local pressure or tissue damage.'))
    supp(3,'Continuous construction and failure tests',
      h3('First contact')
      +para("""With <i>B</i> = <i>v</i><sub>y</sub> − <i>a</i><sub>y</sub>(<i>a</i> · <i>v</i>), <i>C</i> = (<i>a</i> × <i>v</i>)<sub>y</sub> and <i>d</i> = −<i>w</i> − <i>O</i><sub>y</sub> − <i>v</i><sub>y</sub>, the lateral condition is <i>d</i> = <i>C</i> sin θ + <i>B</i> (cos θ − 1). On the increasing branch the numerically convenient root is""")
      +eq('θ = 2 arctan [ d / ( C + √(C² − d(2B + d)) ) ] .','S4')
      +para("""The constructions use vertex 13278, zero-based in the archived hand. The successful checks require it to be the unique maximizer of the transformed support projection at the root. We also check positive velocity along the final plane normal for every hand vertex throughout approach. For a rotating vector each component of velocity is a combination of sine and cosine. Over an interval shorter than π the component is a positive sine-weighted interpolation of its end values at interior angles. Two strict endpoint signs suffice.

A portable alternative uses quaternion rotation and real-ball bisection or interval Newton steps. The raw support list has 14,881 vertices. A candidate can be discarded only when its largest projection relative to a particular reference vertex is strictly negative throughout the cell. Directed integer rounding bounds dot products. The choice of reference can affect cost but cannot justify elimination on its own.""")
      +h3('What an exclusion must cover')
      +para("""No particular contact vertex or grip magnitude is assumed for the lower bounds. Instead we enclose the possible supporting vertices, their convex combinations and lateral roots separately for each body. The Cartesian check starts with the square [−0.35, 0.35]² and discards cells wholly outside the radius sin 20°. The polar version covers all azimuths directly. End-pose interference is sufficient to reject a motion. Failure to find a collision establishes nothing.

For elbow overload, both torque and its derivative with respect to inward force are enclosed. At the lower squeeze bound we require a signed excess over the torque limit and a derivative of the same sign. A larger squeeze therefore cannot help. A calculation with inconclusive interval signs must subdivide, use another valid test, or remain unresolved.""")
      +box('<b>Check on coverage.</b> Subdivision starts with the entire parameter domain. For binary splits, a leaf at depth <i>d</i> accounts for 2<sup>−d</sup> of its measure. For a quadtree the factor is 4<sup>−d</sup>. Rational weights must sum exactly to one with no outstanding cells. Boundaries are closed and may occur in adjoining cells.'))

    alternatives=['nine','room','relax','fine','step','chain','last']
    supp(4,'Decision bounds at fixed density',
       para("""An action is safe at <i>s</i> if it covers [<i>s</i> − <i>e</i>, <i>s</i> + <i>e</i>] ∩ [30, 80]. For intervals ending at <i>b</i> and starting at <i>a</i>, switch at (<i>a</i> + <i>b</i>)/2 if <i>b</i> − <i>a</i> ≥ 2<i>e</i>. For a lower bound, join two readings when their union of possible masses contains a forbidden pair. A complete subgraph of size <i>n</i> forces at least <i>n</i> commands. A self-edge prevents a guarantee. This graph need not detect failures involving larger sets.""")
       +cap('<b>Table S3.</b> Additional successful commands. Gap is a verified minimum requirement in mm. Command names below supplement A–D in Table 1.')
       +table('Command|δ (°)|φ (°)|Mass (kg)|Squeeze ratio|Gap (mm)',
         [(k,d0,q,l+'–'+h,r,gg) for k in alternatives for d0,q,l,h,r,gg in [ACTIONS[k]['spec']]])
       +cap('<b>Table S4.</b> From successful commands to upper bounds. Except for the final row the minimum ratio is 1.025. A command may use a higher ratio than required.')
       +table('Gap (mm)|Error (kg)|Command order|Switches (kg)',[
         '10|3.2|A, D|71','10|5.6|A, B, D|68.1, 73.4',
         '10.03|6|fine, step, chain, last|68, 73, 73.8','9|6.1|A, nine|68.1',
         '9.89|6|A, B, room|68.1, 73','10, r ≥ 1.001|6|A, B, relax|68.1, 72'])
       +h3('Additional obstructions')
       +para("""At 10 mm and error 3.5625 kg, the readings 30, 70.8125 and 80 force three choices by Table 2. At 9.5 mm and error 6 use 30, 69.5 and 80. In addition to the two endpoints, the pairs 30/75.5 and 63.5/80 are forbidden. At ratio 1.001 and 10 mm the corresponding middle observation is 69.75, with new pairs 30/75.75 and 63.75/80.

Any guarantee extends to weaker requirements. Exclusions extend to stronger ones. In Figure 6 this monotonicity carries the lower and upper bounds across each interval. It does not fill gaps between them.""")
       +note('The two indicated masses must be covered together. No interval of failure between them is assumed.'))
    movements=get(BASE/'observation/caps_224.json')
    supp(5,'Execution error and a reversible probe',
       para("""A command is at most 20° − <i>h</i> from the cone axis. Its realization may be anywhere inside a spherical cap of radius <i>h</i>. Parameterize the displacement by a rotation <i>x</i> along its meridian and a transverse tilt <i>y</i>. The cosine of the displacement is cos <i>x</i> cos <i>y</i>. Cover [−<i>h</i>, <i>h</i>]² and discard only cells with the product strictly below cos <i>h</i>. The realized axis is constant during the stroke.""")
       +cap('<b>Table S5.</b> Sufficient commands. All angles are degrees. The probe uses the first row’s direction on the entire 30–80 kg interval with a stand. Its contact force is 45 N horizontally.')
       +table('Name|δ|φ|h|kg|Gap (mm)|Ratio',[(z['test'],st(float(d0)),st(float(q)),st(float(h)),l+'–'+u,g,r) for z in movements[:-1] for d0,q,h,l,u,g,r,end in [z['inputs']]])
       +para("""For the four bounded-motion solutions in Table 3, read each consecutive chain by name. Small/large uses 71.5 kg for a prior cue, a–d uses 68, 73, 73.8 kg, and the mid and soft triples both use 68 and 73 kg. The auxiliary pair a/nine uses 68 kg. To exclude any guaranteed choice for 68/80 kg at 10 mm and <i>h</i> = 0.1°, the meridional realizations ±<i>h</i> alone suffice. A polar search disposed of 14,929 nodes including internal splits at 224-bit working precision.""")
       +h3('Supported contact')
       +para("""The small command can touch every presented body before 58.27°. Its grip need not bear weight while probing. The separate worst-case moment estimates for a horizontal 45 N touch use norm bounds that also accommodate forces up to 60 N. The corresponding shoulder, elbow and wrist bounds are 45.58, 29.65 and 14.16 N m.

At 70 kg the probe stroke is above 46.70°. At 73 kg it is below 46.20°. Monotonicity in size makes 46.45° a safe threshold even at ±0.25° readout error. Figure 7 uses ±0.2°. If densities can vary by ±3/143 of the reference, these two masses can have equal volumes. The same probe need no longer distinguish them."""))
    eqcases=get(REV/'weights_224.json')
    decimals=get(REV/'decimal_forces_224.json')
    def show(k):return 'ℓ' if k=='l' else k
    def upper_table(r):
        return [(show(a['test']),d,q,l+'–'+u,t, f'{a["cells"]:,}') for a in r for d,q,l,u,t in [a['inputs']]]
    supp(6,'Independent size and mass',
       para("""At each compatible size, every mass from 30 to 80 kg is possible. The triangle in Figure 8 includes zero load. A 45 N supported probe is tested separately.""")
       +cap('<b>Table S6.</b> Upper constructions at 189 N m. The probe shares command ℓ. Stroke ceilings are working enclosures in degrees. Counts give retained interval cells for force and contact, excluding pruned regions.')
       +table('ID|Tilt (°)|Azimuth (°)|Size range|Stroke ceiling|Cells',upper_table(eqcases))
       +para("""For the four, five and six choices in Table 4 use ℓmno, ℓefgd and ℓrstuo respectively. Every exclusion uses a pair of sizes at 80 kg. At 224 bits, 28 pairs required 328,202 polar search nodes including internal splits.""")
       +cap('<b>Table S7.</b> Separate command IDs for 188.674 N m. These IDs are local to this test.')
       +table('ID|Tilt (°)|Azimuth (°)|Size range|Stroke ceiling|Cells',upper_table(decimals))
       +para("""At exact size AHIE works. Even 189 N m needs four. At error 1 to 1.5 use ABCDE, switching at 42.5, 53.3, 62.8 and 71.4. Readings 30, 46.1, 58.4, 69.9 and 80 are incompatible at error 1. Both tests retain 0.1° execution error."""),True)
    low=get(REV/'critical_lower_224.json')
    cross=get(REV/'critical_cross_224.json')
    assert len(low)==len(cross)==10 and all(a['area']=='1' and a['effort']=='188.830' for a in low+cross)
    assert sum(a['nodes'] for a in low)==34006 and sum(a['nodes'] for a in cross)==25446
    supp(7,'A narrow transition at fixed leverage',
       para("""For fixed execution error of 0.1°, separation 10 mm, size error 1, and minimum ratio 1.025, define <i>L</i><sub>4</sub> as the infimum of elbow limits for which four commands cover the full size–mass square. At 188.830 N m five commands are necessary. At 188.837 N m four suffice. This leaves a bracket 0.007 N m wide. No inference about attainment at the infimum is needed.""")
       +cap('<b>Table S8.</b> The refined four-command construction at 188.837 N m. These replace the axes of ℓmno in this test. Switch at 46.005058, 58.362480 and 69.748536.')
       +table('ID|Tilt (°)|Azimuth (°)|Size range|Stroke ceiling|Cells',upper_table(get(REV/'critical_forces_224.json')))
       +h3('A lower bound for all commands')
       +para("""At 188.830 N m use the five readings 30, 46.004842, 58.362286, 69.748571 and 80. For each pair, choose the smallest size within one unit of the lower reading and the largest size within one unit of the upper, clipping at 30 and 80. No command works for both at mass 80 kg. The constructive five-command result from Table S7 applies unchanged.

The error can point in a different direction for each constraint. This follows because a guarantee must hold for <i>every</i> permitted perturbation. In difficult cells we use the smaller object for reach and shoulder distance, and the larger for elbow effort. Whenever a supporting point is uniquely required and the first-root formula is regular on a cell, differentiate each slack <i>g</i><sub>i</sub> with respect to tilt and azimuth. For any fixed nonnegative integer weights <i>c</i><sub>i</sub>, feasibility requires their weighted sum to be nonnegative.""")
       +eq('∑ c<sub>i</sub> g<sub>i</sub>(x) ∈ ∑ c<sub>i</sub> g<sub>i</sub>(x<sub>0</sub>) + (∑ c<sub>i</sub> ∇g<sub>i</sub>(B)) · (B − x<sub>0</sub>) , &nbsp; x ∈ B .','S5')
       +para("""Here B is a closed rectangle and <i>x</i><sub>0</sub> its centre. We choose weights to reduce the combined slope, then use only the outward interval test. If its upper endpoint is negative the cell is impossible. The dual calculation visited 34,006 nodes, with 76 terminal cells closed by combining constraints. A second implementation using forward differentiation through a rational half-angle rotation required 25,446 nodes. It shares contact screening, the input and the interval library.""")
       +note('This local refinement permits different adversarial directions for different inequalities. It does not require several simultaneous errors on one physical attempt. A single failure at any permitted direction is enough.'))

    ma=get(REV/'mass_224.json')
    assert len(ma['block'])==10 and sum(r['nodes'] for r in ma['block'])==33890
    supp(8,'Uncertainty in the mass that actually moves',
       para("""With geometry, centres and effort limits fixed, scale all moving segment masses on both sides by the same unknown factor β ∈ [1, 1 + δ]. Require one rule to cover that entire range. This is an inert mass stress. A stronger arm or displaced mass centre is a different experiment. Keep the independent-size test with error 1, <i>h</i> = 0.1° and an elbow cap of 189 N m.""")
       +d.fig('FigS1',massroom(),'<b>Figure S1. Two distinct meanings of failure.</b> Top, one fixed-density nominal hold in Figure 1. Below, optimal counts for the size–mass square with uncertain moving mass. A lost pose can be replaced by a different direction. Unmarked values between 3.4% and 5% remain unresolved for the minimum.',S+'mass_224.json')
       +h3('Bounding the extra moment')
       +para("""For a rigid assembly the norm of the first mass moment about a pin, multiplied by gravity, bounds the full self-weight moment in every orientation. The right-side bounds are 14, 4.67 and 1.48 N m at shoulder, elbow and wrist. Multiply each by δ to bound the extra demand. The Table S8 construction at δ = 0.034 and the ABCDE construction at δ = 0.068 stay below the limits.""")
       +eq('188.837 + 0.034 × 4.67 = 188.99578 , &nbsp; 188.674 + 0.068 × 4.67 = 188.99156 .','S6')
       +para("""The nominal ceilings of 338 N m for the shoulder norm and 53.5 N m at the wrist also have sufficient slack. Conversely, repeating all ten conflicts at β = 1.05 and a limit of 189 N m excludes four in 33,890 nodes. The original four-command lower bound still applies at β = 1. Hence the minimum is four through +3.4% and five between +5% and +6.8% inclusive.

The fixed hold D in Figure 1 needs 185.4523 N m from the contact and about 3.4947 N m from arm weight, acting in the same sense. The 189 N m cap is reached after roughly 1.52% extra mass, about 69 g on a 4.528 kg assembly. This margin applies to that particular hold. It is much smaller than the perturbations tolerated by reselecting the axes.""")
       +note('Extra decimals in equation S6 document the arithmetic. All mass perturbations are hypothetical, and all intervals quoted here concern the model only.'))
    supp(9,'Shoulder clearance and surface alignment',
       h3('Moving triangles')
       +para("""The humerus has 8,982 triangles and the shoulder girdle 75,860 in the diagnostic meshes. Broad-phase bounding boxes retain all potentially close faces. For a fixed axis, a point at radius <i>R</i> moves within <i>R</i> Δθ²/8 of its endpoint chord over angle Δθ in radians. We enclose a moving triangle by the convex hull of its endpoint triangles plus this padding and a coordinate allowance. For a two-dimensional axis error cell use all eight corner triangles of the three-parameter box. Its interpolation bound is""")
       +eq('ε ≤ 0.411 (Δθ² + 3 Δx² + 3 Δy²) / 8 &nbsp; + &nbsp; 2 × 10<sup>−9</sup> m .','S7')
       +para("""Here 0.411 m bounds the pivot radius. Differentiating Rodrigues’ formula twice with respect to either axis angle gives the factor three on this domain. Each first or second derivative of the unit axis has norm at most one. For θ ≤ 60° the coefficient bound is sin θ + 4(1 − cos θ) &lt; 3. Interpolating one variable at a time adds the errors. Integer separating projections certify clearance. A heuristic proposes directions. Inconclusive tests require further subdivision.

The original mount gives 6.87286–6.87288 mm at rest. For tilts of 6° and 20° at azimuth 320°, the common full 60° sweep leaves 2.88884–2.88886 mm. Over all sagittal shifts of at most ±10 mm in each coordinate, the best minimum is between 9.68616 and 9.68618 mm. The lower construction uses the S1 shift. For the upper bound, a fixed pair of material points suffices on each of 38 rectangles. Its squared distance is convex in translation, so it suffices to bound the four corners. Other azimuths are free in the main search.""")
       +h3('What a surface score measures')
       +para("""For Figure 10 take faces whose rest centroids lie within 80 mm of the pin. Average unit face normals at each vertex and normalize, then average at each face and normalize again. The facing subsets require a direction within 75° of the shoulder-to-elbow vector for the girdle and its reverse for the humerus. Both emitting and receiving faces are filtered. A ray from the centroid counts the emitting triangle’s area if its first intersection meets the mask, distance and opposition criteria. Varying the mask, ray direction or normal rule changes the statistic.

A separate binary64 check against a filled torso envelope including the girdle places 335 proximal humeral vertices inside it at rest. Omitting triangles having a vertex within 80 mm of the pivot leaves a positive separating margin in that diagnostic. A trunk-only envelope clears the full limb. A filled outer hull can place material in a joint cavity. We neither treat the outer hull as anatomy nor claim soft-tissue clearance.""")
       +note('No collision screen for the whole body is used to prove the minimum. The exact task enforces rigid hand support, arm effort and bilateral humerus–girdle spacing. The other screens are supplementary controls.'))
    supp(10,'Failed proposals and the cost of another try',
       h3('A negative control for certification')
       +para("""One optimizer proposed four commands at a capacity of 188.825 N m. It used a limited set of candidate face pairs to estimate separation. Two of the four proposals failed full surface verification. We reconstructed admissible angle perturbations and exhibited explicit points on the opposing triangles. At the first contact of the hand, each pair is already too close.""")
       +cap('<b>Table S9.</b> Counterexamples to preliminary designs. Error azimuth is measured in the local tangent frame at the commanded axis, on the 0.1° error circle. The last column bounds true minimum distance from above.')
       +table('Tilt (°)|Azimuth (°)|Error azimuth (°)|k|Face indices¹|Distance ≤ (mm)',
         [(v['tilt'],v['azimuth'],v['error_azimuth'],v['k'],str(v['material'][0])+' / '+str(v['material'][1]),f'{v["upper_nm"]/1e6:.6f}') for v in get(REV/'miss_224.json')])
       +note('¹ Zero-based indices in the humeral and reflected girdle face arrays. The audit reconstructs the two material points with nonnegative rational barycentric coordinates and checks the support vertex with all hand points.')
       +para("""Adding point proposals near the difficult edge and optimizing again led to the valid Table S8 construction. The failed candidates alone do not exclude all potential solutions at the earlier setting. The exclusion in S7 does that separately.""")
       +h3('A different policy for a missed first attempt')
       +para("""For the known-density case with 10 mm, ±6 kg and exact execution, permit two commands and one retry. An oracle declares a miss without injury and the opportunity disappears with probability λ after a miss. Randomize the order of A and D fairly and ignore the initial reading. Their intervals cover every mass. The first attempt succeeds with probability at least one half. A retry then guarantees success if the opportunity remains.

The bound is sharp for two commands. If their union misses a mass, their worst-case guarantee is zero. Otherwise some observation cannot be assigned a single reliable action, since four are necessary. For each possible first action there is a compatible object it misses. The adversary can choose an object missed by the more probable first choice. Even a perfect second action cannot improve the worst-case probability beyond""")
       +eq('P<sub>success</sub> = 1 − λ / 2 .','S8')
       +para("""At unit benefit and a charge <i>c</i> per attempt between zero and one, the worst-case net advantage of an assured first hold over this retry is [λ + (1 − λ)<i>c</i>]/2 before storage costs. Divide by two for the break-even cost of each additional command in a four-command set. This is a decision calculation. No release dynamics, distress, injury or retreat is modelled."""))
    supp(11,'Reproducibility guide',
       para("""Extract <b>APEX Load.zip</b> into a writable folder. Python 3.12 with NumPy and python-flint is sufficient. The full sequence has no GPU or network requirement after dependency installation. Use ordinary Python with assertions enabled. From the extracted folder, run""")
       +'<pre>python -m pip install -r requirements.txt\npython review_all.py</pre>'
       +cap('<b>Table S10.</b> The entry point runs nine checks. The last uses force records written by earlier steps.')
       +table('Program|Question addressed',[
         'run.py|Do the known-density exclusions, constructions, switches and retry bound agree?',
         'observe.py|Do the execution-error caps and supported probe work across all errors?',
         'size_review.py|Can size alone choose a command when mass is unknown?',
         'round_ready.py|Does the change to 188.674 N m alter the optimum?',
         'critical_ready.py|Do four commands work at 188.837 N m?',
         'critical_miss.py|Can two failures be established by material points?',
         'critical_dual.py|Can any four commands work at 188.830 N m?',
         'critical_cross.py|Does a different derivative formula reproduce all ten exclusions?',
         'mass_check.py|How does uncertainty in moving mass affect the minimum?'],'left')
       +h3('Independent checks and shared components')
       +para("""The Cartesian disk and quaternions provide alternatives to the original polar and half-angle calculations. The review reuses triangle separation code with a new partition. The mass–size exclusions share an angular search. Both derivative checks share a support filter and mesh. This is internal reproducibility.

The default is 144 bits. For a second run set <code>APEX_PROOF_PREC=224</code> and <code>APEX_SUBSET=20</code> in the environment. Check the final PASS and the <code>replay/</code> folder. SHA256 detects changes to bundled files relative to this copy.""")
       +h3('Where to find the complete analysis')
       +para("""See <code>src/paper_load.py</code>, <code>src/load_figures.py</code> and the figure catalogue. Under <code>results/object/allocation/axis_choice/</code> look for <code>referee</code>, <code>observation</code> and <code>apposition/size/replay</code>. Protocols 105, 106 and 110 and their amendments document design changes.""")
       +note('The companion 3D scenes illustrate motion. Small deviations due to floating-point rendering are expected. The program evaluates the underlying geometry in SI units before rendering.'))
    return d
if __name__=='__main__':paper().cli()