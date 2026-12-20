"""A bounded question about shared loading and an audit of individual pressures."""
from moment_figures import *
P='03_OneMoment'
def head(num,t):return label(num)+h2(t)
def pr(n,x=2):return f'{float(n):,.{x}f}'
def archive(k):return 'results/cranial/'+k
def paper():
    d=Article(P,'One moment, many teeth. Limits on simultaneous tooth pressures in Tyrannosaurus rex','Simultaneous pressure · T. rex','Comparative biomechanics   /   Reanalysis')
    d.style="""
    .first h1{font-size:47px;line-height:1.07;margin:0 0 8px}
    .first .subt{font:20.3px/1.35 var(--title);color:var(--teal);margin:0 0 14px}
    .first .flow>p{font-size:15.6px;line-height:1.395}
    .first .flow>p.note{font:13px/1.3 var(--sans)}
    .brief h2{font-size:27.8px}
    .brief h3{font-size:16.5px}
    .brief table{font:13.05px/1.28 var(--sans)}
    .brief td,.brief th{padding:4.1px 5.3px}
    .audit code{font-size:13px}
    .audit table{font-size:13px}
    .legend h3{margin-top:14px}
    .bibliography .refs p{font-size:14px;line-height:1.38;margin-bottom:10px}
    .bibliography .flow>p:not(.note){font-size:15px;line-height:1.38}
    """
    d.page('Abstract',
        label('Research article   /   Mechanics of feeding')
        +'<h1>One moment, many teeth</h1>'
        +'<div class="subt">Limits on simultaneous tooth pressures in <i>Tyrannosaurus rex</i></div>'
        +'<div class="by">Project APEX &nbsp; · &nbsp; Research draft &nbsp; · &nbsp; 20 December 2026</div>'
        +h3('Abstract')
        +para("""A bite can leave several marks. Could two teeth each sustain high mean pressure at the same time? We reanalyse the scalar jaw model of Gignac and Erickson (2017). At fixed geometry the highest attainable minimum pressure is the reciprocal of the sum of reciprocal single-site pressure limits. This result allows arbitrary sharing of a single closing moment.

We reproduce 69 bite forces. At 25 mm from the tip, 17 of 29 available profiles exceed 65 MPa individually. In 23 of 56 within-specimen pairs both sites exceed this benchmark separately. None can reach it together. The best common pressure is 49.34 MPa. With one site at 25 mm and the other at 13 mm, six of 112 ordered combinations qualify.

The result reverses under some alternative force calibrations. It also leaves room for sequential penetration, local stress concentrations and crack propagation. The most permissive missing pair lies in a different skull from the best pair measured. We provide an auditable way to distinguish those limitations before using tooth pressure as a trait in evolutionary models.""")
        +d.fig('Fig1',fig_cover(),'<b>Figure 1. Two positions share one closing moment.</b> The upper sections are lifted to reveal the 25 mm plane. Circular polygons encode cast areas from [1]. Display shape and separation are illustrative. F and G refer to workbook columns. R4 and R5 are right maxillary positions.',LOC+'limits.csv · 3D library · One moment.blend')
        +note('<b>Keywords</b> &nbsp; Osteophagy, bite force, serial contacts, static equilibrium, sensitivity analysis'),css='first')
    d.page('Question and evidence',
        head('01   /   Introduction','How can several teeth leave a mark?')
        +para(f"""Bone preservation records damage after a feeding event. It seldom records when one contact began to unload. In <i>Tyrannosaurus</i>, evidence for bone processing includes deep punctures, extensive local damage and material interpreted as comminuted bone. Gignac and Erickson linked such evidence to high individual pressures, tooth geometry and the joint action of the dentition {cite(1)}. A high pressure at one tooth and a set of adjacent marks answer different mechanical questions.

As an example, Wyenberg-Henzler and colleagues describe an embedded tyrannosaurid tooth and additional marks on an <i>Edmontosaurus</i> skull, MOR 1627. One interpretation places penetration anterior to shallower contacts {cite(2)}. Several contacts could coexist while reaching different depths. Their peak loads need not coincide. The specimen motivates a comparison of depths. We assign it no force or pressure.""")
        +h3('The question left by single-site estimates')
        +para(f"""Work on crocodilians separates bite force from tooth pressure {cite(3)}. A puncture-and-pull action can impose further loads on curved, serrated teeth {cite(4)}. Recent comparisons across piranhas emphasize the role of the tooth row and the difficulty of comparing different definitions of surface area {cite(5)}. Here we keep a single published definition fixed.

The 2017 study describes simultaneous damage and computes each tooth’s pressure with the full moment available at that position {cite(1)}. That is the appropriate question for an isolated maximum. We ask a further question. Which sets of maxima, or smaller target values, could be sustained under a <i>shared</i> budget? A successful test indicates a possible allocation. It gives no guarantee that a particular jaw and substrate can realize it.""")
        +h3('Three quantities to keep distinct')
        +table('Quantity|Unit|What has to be specified',[
            'Closing moment|N cm|Adductor forces, moment arms, level of activation',
            'Individual force|N|Moment available to one contact and its out-lever',
            'Nominal pressure|MPa|That force divided by a projected area in mm²'])
        +box('<b>Scope.</b> The scalar model supplies an optimistic test of concurrent normal loads in the upper dentition. It excludes additional demands from the palate, other teeth and asymmetric stabilization. Those constraints could reduce feasibility. External loading, dynamics or a different definition of contact area could change the model itself.'))
    d.page('Shared moment theorem',
        head('02   /   Model','A sharp bound for a specified set of contacts')
        +para("""Let a particular skull have a bilateral closing moment <i>M</i> &gt; 0. At a fixed gape, site <i>i</i> has a positive out-lever <i>L</i>ᵢ and positive area <i>A</i>ᵢ at its specified depth. A non-negative contact force <i>F</i>ᵢ acts normally in the direction used to define the lever. With no other demands, the admissible forces satisfy""")
        +eq('∑ᵢ Lᵢ Fᵢ ≤ M &nbsp;&nbsp;&nbsp;&nbsp; and &nbsp;&nbsp;&nbsp;&nbsp; pᵢ = Fᵢ / Aᵢ .',1)
        +para("""Define <i>C</i>ᵢ = <i>M</i> / (<i>L</i>ᵢ<i>A</i>ᵢ), the isolated pressure at full moment. Each target <i>t</i>ᵢ costs a fraction <i>t</i>ᵢ / <i>C</i>ᵢ. A vector of non-negative targets is attainable in this model exactly when""")
        +eq('∑ᵢ tᵢ / Cᵢ ≤ 1 .',2)
        +para("""Necessity follows by adding the minimum moments required. For sufficiency choose <i>F</i>ᵢ = <i>A</i>ᵢ<i>t</i>ᵢ and leave any excess moment unused. In particular, among all divisions of the moment, the largest pressure that every member of the set can sustain is""")
        +eq('P'+sup('∗')+' = '+frac('M','∑ᵢ Lᵢ Aᵢ')+' = ( ∑ᵢ Cᵢ⁻¹ )⁻¹ .',3)
        +para("""At the optimum the moment share of site <i>i</i> is <i>L</i>ᵢ<i>A</i>ᵢ / ∑ⱼ <i>L</i>ⱼ<i>A</i>ⱼ. Each site then carries exactly the same pressure. Increasing one share at full budget must decrease another. For two equal isolated limits the common limit is half of either. Differences in levers matter even at equal area.""")
        +h3('What can be optimized without fitting a jaw?')
        +para("""For arbitrary contact choice, rank sites within one skull by increasing <i>L</i>ᵢ<i>A</i>ᵢ. The cheapest <i>k</i> maximize the common limit over sets of size <i>k</i>. The largest affordable prefix also gives the maximum simultaneous count. Exchange a more expensive selection for a cheaper unused site to prove both claims. Adjacency or common-side restrictions require a separate search. We enumerate every available subset to retain all such answers.""")
        +box('<b>Mechanical interpretation.</b> This is an allocation bound for fixed scalar coefficients. Optimal forces can be incompatible with a rigid jaw, the surface normal, constraints at either joint or the compliance of real tissue. These omissions make an exclusion useful within the model and a positive result provisional.'))
    d.page('Inputs and comparisons',
        head('03   /   Data and analysis','Seven skulls, 29 area profiles and 56 pairs')
        +para(f"""The input is the unmodified electronic supplement to Gignac and Erickson {cite(1)}. We read the two spreadsheet sheets as XML. S1 supplies the reference adductor reconstruction for BHI 3033. S2 contains widths, levers, muscle values, moments, bite forces, cross-sectional areas and individual pressures. We preserve the spatial and force conventions of the source throughout the primary analysis.""")
        +h3('Measurements and reconstructions')
        +para("""The area measurements come from casts at seven distances from the tooth tip. They approximate projected contact areas. We retain the source’s designation M3–M5 for the third through fifth maxillary positions. Muscle forces, stress assumptions and moments are reconstructions. Nominal pressure is a derived quantity. Multiplying N by cm gives N cm. The quotient N/mm² is numerically equal to MPa.

S2E and S2F span B through AD. Each column contributes seven areas and pressures. Within each specimen we combine distinct columns only. The counts 6, 5, 5, 1, 2, 5 and 5 give 191 nonempty subsets and 56 pairs. We call two consecutive positions on the same printed side adjacent. Pairs across the midline provide a permissive comparison. No three-dimensional coplanarity assumption is inferred from adjacency.""")
        +h3('Benchmarks and exact comparisons')
        +para(f"""We use the endpoints 65 and 71 MPa of the cortical shear range cited in the source {cite(1)} as fixed numerical benchmarks. Normal pressure and shear stress are distinct quantities. The test deliberately reproduces a numerical comparison. It cannot determine tissue failure. Single-position counts use strict exceedance. An exact target attained at equality is feasible.

Decimal inputs are read as fractions. Four conventions cross two moments with two assignments of force to profile [Supplement S1]. Our primary calculation uses the stored moments and the force sites inferred from all seven stored pressure–area products. We also test the printed labels. Q and AB are the only disputed columns.""")
        +box('<b>Design.</b> This is an enumeration of a small published dataset. Teeth in one skull share a calibration. We give counts and leave-one-skull-out sensitivity in place of confidence intervals for a hypothetical sampled population. The additional missing-position analysis was motivated by the observed inventory.'))
    d.page('Single-site pressures',
        head('04   /   Results','The count at 25 mm depends on its denominator')
        +para("""At the displayed 25 mm level, 17 of 29 profiles (58.6%) exceed 65 MPa. Twelve (41.4%) exceed 71 MPa. Removing the ten profiles flagged in the source for the apical analysis gives 13 and 9 of 19. All four numerical conventions yield the same counts at this depth.""")
        +d.fig('Fig2',singlemap(),'<b>Figure 2. The complete S2F series in MPa.</b> Calculations use stored precision. Colours use unrounded values. Highlighted column, 25 mm. Positions are printed labels. Q and AB multiply back to a force on the other side. The ten marked tips remain visible for auditing the workbook.',LOC+'pressures.csv · profiles.csv')
        +para("""How many individuals have at least one high-pressure tooth? Six of seven above 65 MPa and five above 71 MPa. Giving every skull the same weight yields mean fractions of 66.7% and 49.0%. These answers describe different sampling units."""),
        css='brief')


    one=pick('per_specimen',depth=25,target=65)
    two=pick('per_specimen',depth=25,target=71).set_index('specimen')
    pairs=pick('limits',size=2,mm=25)
    inventory=[]
    for row in one.itertuples():
        z=pairs[pairs.specimen==row.specimen]
        inventory.append([row.specimen,str(row.sites),f'{row.smallest_MPa:.1f}–{row.largest_MPa:.1f}' if row.sites>1 else pr(row.largest_MPa,1),
            str(row.assigned),str(two.loc[row.specimen].assigned),str(len(z)),pr(z.limit_MPa.max()) if len(z) else '—'])
    d.page('Specimen counts',
        head('04   /   Results','A result for a specimen can hide a weaker site')
        +cap('<b>Table 1.</b> Single-position and best shared pressures at 25 mm. Pressures in MPa. Counts at 65 and 71 use individual positions. Each pair comes from one specimen.')
        +table('Specimen|Sites|Single range|&gt; 65|&gt; 71|Pairs|Best pair',inventory+[['All','29','37.2–124.0','17','12','56','49.34']],lines=(7,))
        +h3('A reproducibility distinction')
        +para(f"""The source reports exceedance to at least 25 mm for “nearly all maxillary teeth” {cite(1)}. We cannot recover this wording as a count of the published columns at that depth. At 19 mm, 25 of 29 exceed 65 MPa. At 25 mm, omitting one skull at a time gives 50.0–70.8%. The original report of 31 cast crowns and 29 accessible series leaves a difference of two. Even if both additional crowns were distinct and above the threshold, the count would be 19 of 31.

The pressure range in the source abstract can be reproduced at the apex after applying the ten stated exclusions. The extremes there are 717.54 and 2,974.39 MPa. The left M5 of BHI 3033, illustrated in the source, reaches 63.65 MPa at 25 mm. This matches the figure’s description of a slightly shallower crossing. Profile counts, apical ranges and a single illustrated example should be reported separately.""")
        +h3('A visible selection effect')
        +para("""All five available positions in FMNH PR 2081 exceed both benchmarks at 25 mm. In BHI 4100 none exceeds either. Picking an example from the former skull gives a different impression from sampling the latter. One of the seven skulls supplies only one profile. It contributes to the individual count and contributes no observed pair.""")
        +note('A profile is a column in the area table. Distinct columns may represent uncertain side assignments. We make no inference about missing specimens, excluded casts or unrepresented positions from the column discrepancy.'),css='brief')
    d.page('Common-pressure limits',
        head('04   /   Results','Separate maxima cannot be assigned together')
        +para("""At 25 mm, 23 of 56 pairs have two individual limits above 65 MPa. Fourteen have both above 71 MPa. No pair jointly reaches either level. The best is MOR 980 right M3 and M5. At 49.34 MPa the optimal allocation is 60.2% of moment to M3 and 39.8% to M5. Equal moment would allow only 40.98 MPa. Removing any other contacts already gives those two the entire budget.""")
        +d.fig('Fig3',simplex(),'<b>Figure 3. Each point assigns two pressures.</b> A shaded triangle includes all scalar allocations, including unused moment. The diagonal assigns equal pressure. The dark point is its last feasible point. The orange target is outside both triangles. Axis scales differ between panels.',LOC+'limits.csv')
        +h3('Even the reference pair is sensitive to selection')
        +para("""For BHI 3033 the best pair includes F, flagged for apical damage. Excluding all flagged sites gives 39.11 MPa for the left M4 and right M5. Also requiring adjacency leaves only left M3 and M4 at 34.54 MPa. Across the seven specimens, there are 15 adjacent pairs, 8 other pairs on one side and 33 pairs across sides. The best adjacent pair, FMNH PR 2081 left M4 and M5, reaches 48.93 MPa.

Every additional loaded tooth adds a positive cost. Hence no set of three or more of these columns can meet the same target at this depth. This conclusion follows for the recorded areas and moment estimates. It places no comparable bound on stresses at a small contacting edge."""))
    d.page('Equal and unequal depths',
        head('04   /   Results','Depth offsets and unloading make a difference')
        +para("""At 13 mm, 29 pairs satisfy the joint 65 MPa test. At 19 mm, just one remains, FMNH PR 2081 N and Q. Even substituting the printed force for the disputed Q series gives 69.03 MPa. Removing that column altogether leaves no success at 19 mm. At 25 mm the negative result is insensitive to this choice.""")
        +d.fig('Fig4',depth(),'<b>Figure 4. The feasible set shrinks with depth.</b> Panel A counts unordered within-skull pairs. Panel B allows both assignments of two depths to each pair. Its diagonal therefore doubles A. All workbook profiles, including the ten marked tips, are used here to keep the denominators fixed. The 1 mm row is an arithmetic check.',LOC+'limits.csv · unequal.csv')
        +h3('A deep tooth can coexist with a shallower one')
        +para("""Condition on one tooth at 25 mm. At the other site 53 ordered assignments can reach 1 mm, 25 reach 7 mm, six reach 13 mm and none reaches 19 mm at the same pressure target. Between measured depths we know a bracket under monotonicity. Linear interpolation of area gives estimates within that bracket. It places the deepest equal-depth pair at 19.92 mm, or 18.92 mm without Q and AB. These values do not measure a stopping depth.""")
        +h3('Two peaks separated in time')
        +para("""If an earlier contact F of BHI 3033 at 25 mm unloads while G reaches 65 MPa at 25 mm, F may retain at most 28.6% of its own 65 MPa demand. Reversing the order leaves only 12.3% for G. Complete unloading permits either sequence. This is an accounting condition. It does not prescribe a stroke or a crack path."""))
    d.page('Unrepresented sites',
        head('04   /   Results','The missing pair closest to a reversal')
        +para("""There are 42 M3–M5 out-levers in S2. Thirteen printed slots lack area series. Let every missing area be at least <i>x</i> at 25 mm. For a pair involving at least one such slot, a common target <i>T</i> can be attained for some allowed areas only if""")
        +eq('x ≤ '+frac('M / T − ∑'+sub('known')+' Lᵢ Aᵢ','∑'+sub('missing')+' Lᵢ')+' .',4)
        +para("""This is sharp for positive <i>x</i>. Set the missing areas to the floor to attain the most favourable case. The test requires no assumption about why the areas are missing.""")
        +d.fig('Fig5',missing(),'<b>Figure 5. A sensitivity across all 105 pairs.</b> A numerical lever can exist without a preserved, measurable crown. In B, blue-green indicates the 65 MPa region and orange the scenario where both areas meet the pooled observed minimum. Only the printed-side convention is used. The diagonal denotes equal areas.',LOC+'slots.csv · missing.csv')
        +para("""With no lower bound beyond positivity, 23 of 33 singly missing pairs and all 16 doubly missing pairs could pass. Giving all missing sites the observed minimum of 167.596 mm² excludes every pair. The strongest challenge is LACM 23844, left M4 and M5. Their critical common floor is 167.052 mm². Using proportional forces moves it to 167.544 mm² and gives 64.980 MPa at the observed minimum.

A gap of 0.052 mm² is a warning against extrapolation. No biological bound at the observed minimum has been established. Even a sub-percent shift could matter here. Among pairs missing only one profile, MOR 980 right M5 and left M4 give the largest critical missing area, 132.590 mm², with stored moments."""))
    d.page('Model substitution',
        head('04   /   Results','A different muscle estimate can reverse the answer')
        +para(f"""The minimum extra moment for the leading observed pair at 25 mm and 65 MPa is 31.73%. For BHI 3033 the required total is 1.64887 times the reference. At a 67 cm posterior lever this corresponds to 40.021 kN. To probe model dependence we map three adult posterior static forces from the correction to Bates and Falkingham’s dynamic study to this lever {cite(6,7,8)}.""")
        +d.fig('Fig6',calibrate(),'<b>Figure 6. An explicit reversal for BHI 3033.</b> Each step adds an observed pair whose two sites can both reach 65 MPa at 25 mm. Vertical markers use the reference reconstruction and three values from corrected Table 2 in [7]. These are force mappings with areas and levers held fixed.',LOC+'projected.csv · limits.csv')
        +h3('The mapping is consequential')
        +para("""At 33,123 N no pair passes. At 44,940 N five of 15 pass. At 53,735 N all pass. Choosing the other posterior lever of 70.5 cm instead gives 0, 10 and 15. Multiplying the corresponding anterior estimates by 130 cm also gives 0, 10 and 15. These mappings use different implied moments. They cannot be treated as interchangeable observations of the same quantity.""")
        +h3('What remains invariant')
        +para(f"""Under a uniform moment multiplier, every pressure limit scales by that multiplier and the optimal shares remain fixed. Pressure feasibility may change discontinuously at a benchmark. The comparison exposes the sensitivity to force reconstruction and jaw position. It does not independently identify either. Muscle architecture alone can contribute large uncertainty in this system {cite(8)}."""))


    d.page('Experimental comparison',
        head('05   /   Independent comparison','A peak force does not identify the peak moment')
        +para(f"""As a separate example we reanalyse 17 slow tests from a replica tooth pressed into bovine bone {cite(9)}. The replica derives from BMR P2002.4.1. We use that catalogue number in view of recent taxonomic work {cite(10)}. Neither the tooth nor the test substrate matches the BHI 3033 reconstruction. We use the measurements only to ask what two peak values reveal about simultaneity.""")
        +d.fig('Fig7',bench(),'<b>Figure 7. Two distinct sensitivities.</b> A, 17 trial summaries from [9]. Solid line fits all slow observations, dashed line only peaks below 10 kN. B, every pair of distinct peak loads assigned in both orders to 15 BHI 3033 lever pairs. No two teeth were measured simultaneously in these trials.',archive('indent/trials.csv · fits.csv · timing.csv'))
        +para("""Let non-negative moments have peaks <i>u</i> and <i>v</i>. Their joint peak lies between max(<i>u</i>, <i>v</i>) and <i>u</i> + <i>v</i>. Disjoint pulses and aligned peaks attain the two limits. Of 4,080 assignments, 3,946 fit the reference moment at either extreme. The other 134 fit only with suitably separated demand. Retaining only slow peaks below the nominal 10 kN range leaves 3,150 assignments. Even aligned peaks all fit in this subset.""")
        +h3('A different question from two 25 mm contacts')
        +para("""These trials use a different shape, cortical thickness, actuator protocol and outcome. Neither peak force nor displacement converts directly to a 25 mm projected footprint. The two thickest slow trials also lie just above the nominal force range. The subset choice materially changes the fitted line in the original study. Supplement S4 gives the filter audit."""))
    d.page('Interpretation and tests',
        head('06   /   Discussion','What would change the inference?')
        +para("""A shared moment limits high, extensive, simultaneous pressure in one particular calculation. A sequence of shallow contacts could still deliver decisive local stresses. A partially unloaded tooth might guide a crack while a neighbour takes most of the force. Either interpretation is compatible with substantial bone processing. Our calculation resolves neither one.""")
        +h3('Test the contact area before optimizing the muscles')
        +para("""For MOR 980 W and Y, a common effective area fraction of 0.7591 would put the best pair at the 65 MPa criterion with the published moment. Smaller areas would raise nominal pressure further. Fissures, edge contact, partial immersion and an oblique substrate could change the projected area in either direction. An experiment that records both projected contact area and force at two sites would distinguish a small contact from an unusually large torque.

A synchronized fixture with two independently instrumented indenters could record the two loads, offsets and normal directions. A known shared actuator moment would permit comparison with equation (1) at each instant. Force histories would separate timing from peak magnitudes. Measurements of damage would be needed for a second, distinct test of any failure law.""")
        +h3('Which missing measurements have value?')
        +para("""If material permits, the left M4–M5 pair of LACM 23844 most directly probes the pooled lower-envelope result. A new measurement of left M4 in MOR 980 can exploit an existing neighbour. The first comparison needs two profiles, the second needs one. The test requires specimen-specific dimensions and a check of tooth identity. Availability and access must be checked before planning a measurement campaign.""")
        +h3('Consequences for evolutionary simulation')
        +para("""A feeding model must choose whether an animal needs one pressure threshold, two simultaneous thresholds, staggered loading or an entirely different performance criterion. An automatic reward for a larger jaw based only on isolated maxima hides that choice. These results justify comparing those alternatives on matched simulated histories. No rate of double puncture or heritable advantage is estimated from this sample.""")
        +box('<b>Conclusion.</b> The observed-pair exclusion is exact in the stated numerical model. A different moment, smaller effective area or different timing can reverse its biological interpretation.'))
    d.page('References and declarations',
        head('References','Sources and scope of reuse')
        +listrefs('bite embed croc puncture piranha bfmodel bfcorr bfmuscle indent reassessment sakamoto')
        +h3('Research status')
        +para("""An independent computational reanalysis of publicly archived records. No new specimens, living animals or tissues were examined. The source authors did not review or endorse this work. We claim no priority for the elementary allocation identity. The contribution is a specimen-resolved test with explicit counterexamples and executable checks.""")
        +note('The manuscript and code were prepared with OpenAI Codex. Before submission, the responsible human authors must verify the data, claims, rights and disclosures. No journal decision or independent review is implied.'),css='brief bibliography')
    s1=pick('formulas',mode=None,disagrees=1)
    rows=[[v.cell,v.workbook,v.consistent_rule,pr(v.replay_N,1),pr(v.proportional_N,1),f'{v.delta_Ncm/100:+.2f}'] for v in s1.itertuples()]
    d.page('S1 · Formula trace',
        head('Supplement S1   /   Workbook audit','Seven numerical differences in 48 formulas')
        +para("""Reading the unmodified XML supplement avoids silent recalculation. For the eight components in S1, the row of vertical forces agrees with S2B. Multiply each by its S1 moment arm and activation fraction, sum and double. The result is 1,626,208.4 N cm for BHI 3033. Substituting the S2A arms with more decimal places gives 1,626,538.39 N cm. The stored reference uses the first convention.

For each other specimen we evaluate the workbook’s ratio expressions recursively. We also multiply the reference component by the specimen-to-reference width ratio. Seven cells give different results. Six cells use a width in the preceding row as denominator. H20 uses the force in H19 as its starting point. We preserve the workbook and report both results. The maximum absolute shift in total moment is 1.30%. With the side reassignment included, the largest relative change in pressure is 1.72%.""")
        +cap('<b>Table S1.</b> Formula strings without the leading equals sign. Forces are vertical components in N. ΔM is proportional minus replayed moment in N m, including both sides.')
        +table('Cell|Stored expression|Direct ratio|Replay|Ratio|ΔM',rows)
        +h3('Force trace and side assignment')
        +para("""The 69 numerical bite values equal moment divided by out-lever to within 1.6 × 10⁻¹¹ N. All seven integer ranges agree with Table 1 of [1]. In 189 of 203 cells the product of S2E area and S2F pressure recovers the force at the printed position. The 14 exceptions cover all seven depths of two columns.

At 25 mm, Q of FMNH PR 2081 is printed R5. Its 94.76 MPa and area imply 22,638 N, consistent with L5 instead of the R5 value of 22,423 N. AB of RTMP 81.6.1 is printed L3 and implies 13,222 N, consistent with R3. The L3 value is 13,324 N. We cannot establish whether the assignment, the area label or another convention accounts for either mismatch.""")
        +note('The force columns in S2 are numerical values. This replay establishes arithmetic agreement with the published values. It does not recover the authors’ intermediate software or resolve their intent.'),css='brief',tag='Supplementary information   /   Reproducibility')


    changes=pd.read_csv(ROOT_C/'follow.csv')
    rows=[[v.specimen,v.entry,v.group,pr(v.as_stored_mm2,1),pr(v.reweighted_mm2,1),f'{v.difference_pct:+.2f}%']
          for v in changes.itertuples() if abs(v.difference_pct)>.001]
    d.page('S2 · Provenance beyond the source',
        head('Supplement S2   /   Data lineage','A difference can propagate to a muscle group')
        +para(f"""Sakamoto {cite(11)} supplies a second opportunity to check these calculations. We located a numerical match for all 56 component values in the sheet Gignac2017 of Supplement 2. The three grouped areas match rows 26–32 of the Data sheet. For the six extrapolated specimens the conversion we recover is 100 × 1.134495564 / 32.4 times each supplied force. We preserve this coefficient as a property of the workbook. For the reference we use its tabulated areas in row 29 of Gignac2017, multiplied by 100 to give mm².

Numbering the eight force components in S2B from 1 to 8, the three sums use (1, 2, 3, 5), (4, 6) and (7, 8). Holding the conversion and grouping fixed while substituting the proportional rule in Table S1 changes six of 21 grouped areas. This can increase the proportional discrepancy compared with that of the total moment because some components offset one another before summation.""")
        +cap('<b>Table S2.</b> All six changed groups. Row is the Data sheet row of [11], Supplement 2. Areas in mm². The alternative is an arithmetic sensitivity.')
        +table('Specimen|Row|Group|Original|Alternative|Change',rows)
        +h3('Where the trace ends')
        +para("""The three <i>T. rex</i> dry-skull group values in Supplements 3 and 9 of [11] match AMNH 5027. We do not identify them with any of the seven rows in Table S1’s source workbook. Consequently this exercise does not demonstrate an effect on fitted models or published predictions in [11].

For BHI 3033 alone, three entries in Supplement 2 sum to approximately 115,000, 226,000 and 228,000 mm². The smaller series uses a skull length of 1,265 mm. The other two use 1,426 mm. Reconstruction, grouping, posture, scaling and measurement conventions matter. We do not pool these as independent replicates or treat the extrema as confidence limits.""")
        +note('Crosswalks appear in results/cranial/follow.csv and independent.json. The workbook and sheet labels are retained for reproducibility.'),css='brief',tag='Supplementary information   /   Provenance')
    bounds=pd.read_csv(ROOT_C/'robust.csv')
    z=bounds[(bounds['mode']=='published')&(bounds.teeth==2)&(bounds.mm==25)&(bounds.target==65)&(bounds.subset=='all')]
    a=[[f'{v.moment_multiplier:.2f}',f'{v.lever_uncertainty:.0%}',f'{v.footprint_uncertainty:.0%}',pr(v.best_upper),
       v.always,v.possible,v.excluded] for v in z.itertuples()]
    d.page('S3 · Perturbation and computation',
        head('Supplement S3   /   Robustness','How much would the inputs have to change?')
        +para("""Let a common moment multiplier be <i>g</i>. Allow levers and footprints to vary independently within relative bounds <i>u</i> and <i>v</i> below one. Because every term in equation (3) is positive, the two extreme multipliers of the common limit are""")
        +eq(frac('g','(1 + u)(1 + v)')+' &nbsp;&nbsp;&nbsp; and &nbsp;&nbsp;&nbsp; '+frac('g','(1 − u)(1 − v)')+' .','S1')
        +cap('<b>Table S3.</b> Observed pairs meeting 65 MPa at 25 mm throughout a box, anywhere in it (including throughout), or nowhere. “Upper” is the largest pressure limit under favourable inputs, in MPa. The ranges are illustrative perturbations.')
        +table('g|u|v|Upper|Throughout|Anywhere|Nowhere',a,lines=(4,7))
        +h3('Independent numerical checks')
        +para("""Across four modes, seven levels and 191 sets, 5,348 bounds use exact fractions. Another 10,976 cover all two-site grid combinations. We built a second linear program in forces with a pressure objective and an SI moment constraint. HiGHS dual simplex solved 6,510 distinct input sets after removing duplicates. We checked primal feasibility, dual signs, stationarity and the objective gap. The maximum relative difference in common pressure was 5.22 × 10⁻¹⁵. All classifications agreed.

For the missing slots, an independent bisection in force units checked 392 boundaries across two targets and four modes. The maximum difference from equation (4) was below 5 × 10⁻¹³ mm². Numerical precision cannot compensate for an unknown footprint or a questionable lever."""),
        css='brief',tag='Supplementary information   /   Robustness')
    reg=get(ROOT_C/'indent/enumeration.json')
    assert reg['subsets']==131054 and reg['singular']==1
    rows=[]
    for k,v in enumerate(reg['cases']):
        rows.append([['All slow','Below 10 kN','No fracture','Both filters'][k],v['n'],pr(v['slope']),pr(v['intercept']),pr(v['r2'],4),
             *[pr(q['pred_N'],0) for q in v['predictions']]])
    d.page('S4 · Laboratory filter audit',
        head('Supplement S4   /   A separate reproducibility test','Which observations generated the fitted lines?')
        +para(f"""The text and Figure 6B legend in Peterson, Tseng and Brink {cite(9)} describe different filters. The text identifies a fracture exclusion. A literal reading of the caption also removes forces at or above 10,000 N. Two high observations remain visible near that level in the panel. Can the reported coefficients identify which subset was used?

We match force, thickness and indentation dimensions from the supplement to Table 1. Use 17 observations at 1 mm/s, setting aside five faster trials. Fit force in N to cortical thickness in mm with an intercept by unweighted least squares. Require each of the printed slope and intercept to match within 0.005, and R² within 0.00005. Treat exact ties as matches.""")
        +cap('<b>Table S4.</b> Slope in N/mm, intercept and fitted values in N. The two right columns use target thicknesses from [9]. The 0.4 mm point is outside the observed range.')
        +table('Selection|n|Slope|Intercept|R²|0.4 mm|7.5 mm',rows,lines=(2,))
        +h3('An exhaustive check')
        +para("""Of 131,054 subsets with at least two trials, one has zero thickness variance. For the other 131,053, exactly one subset matches each reported triple. The first is the full series. The second keeps trials 1, 3, 5–9 and 11–16, omitting only the four marked fractures. Both include trials 11 and 13 at 10,024.6 and 10,028.7 N. The result holds for the printed table, the XML spreadsheet digits and an independent matrix calculation.

Removing those two trials also removes the only thicknesses above 8.5 mm. The lower R² after that change cannot diagnose the instrument. It describes a different restricted range. We retain the published fits and identify the ambiguity of the legend. Our enumeration concerns these records and this regression family.""")
        +h3('Sensitivity with the original subset fixed')
        +para("""For all 17 cases, increasing both high observations by 1 N changes the predicted force at 7.5 mm by +0.322 N and at 0.4 mm by −0.262 N. These follow from the exact least-squares weights. The accompanying file contains trial summaries. We found no per-trial force–time arrays in the spreadsheet that would recover joint timing."""),
        css='brief',tag='Supplementary information   /   Laboratory data')
    d.page('S5 · Reproduction guide',
        head('Supplement S5   /   Verification','Two small archives suffice for the main audits')
        +h3('One moment')
        +para("""Use <code>reproduction/03_OneMoment.zip</code>. Extract to a new folder. The unchanged supplementary workbook is an Office XML zip despite its .xls extension. Do not resave it. From the extracted folder run""")
        +box('<code>python -I -B moment_recheck.py</code>')
        +para("""Python 3.11 or later is sufficient. The program checks the input hashes, repeats the calculations from [1] with exact fractions, performs the force mappings from [7], and compares the SHA-256 values of all 20 new tables and summaries. Read <code>limits.csv</code> and <code>missing_bounds.csv</code> for the two different pair inventories.""")
        +h3('Trial subsets')
        +para("""Use <code>reproduction/03B_TrialFilters.zip</code>. The article XML, experiment workbook and source Figure 6 are included for independent inspection [9]. Run""")
        +box('<code>python -I -B subset_replay.py</code>')
        +para("""The script compares exact integer ratios with rounding intervals without fitting on a graphical image. Its two JSON files can be compared directly with the supplied reference results.""")
        +h3('Full project')
        +table('Further check|Source in src/|Primary result under results/cranial/',[
           'Alternate workbook reader|cranial_audit.py|independent.json',
           'Independent optimization|force_lp.py|optimiser.json',
           'Missing slots|hidden_validate.py|hidden_test.json',
           'Trial and peak bounds|indentation.py|indent/checks.json',
           'Matrix cross-check|filter_kit.py|indent/verification.json',
           'Figures and paper|moment_figures.py|See media/figures/03_OneMoment'])
        +note('The full scripts use additional dependencies listed with the project. Protocols 111, 111b, 111f, 111h and 111i record scope and ordering. The local hashes do not constitute preregistration. The independent optimizations use deterministic inputs. No random search enters the bounds.')
        +note('Source tables and measurements are credited to [1], [7], [9] and [11]. The open supplements used in [1] and [9] retain their CC BY 4.0 attribution. The plate, organization and analyses here are adaptations and new calculations by PROJECT APEX.'),
        css='brief audit',tag='Supplementary information   /   Verification')
    return d
if __name__=='__main__':paper().cli()
