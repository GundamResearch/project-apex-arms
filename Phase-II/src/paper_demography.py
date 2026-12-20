"""The print-ready demography paper and its mathematical supplement."""
from press import *
import life_figures as plots
from life_figures import read
P='01_Replacement'
def paper():
    d=Article(P,'Feasibility of generation times in stationary life tables for Tyrannosaurus rex','Life tables · Tyrannosaurus rex','Palaeobiology   /   Demography')
    d.style=""".display{font:17px/1.44 var(--title);margin-top:-2px}.k{font-weight:700;color:var(--teal)}
    .author{font:14px/1.42 var(--sans);color:var(--muted);margin:0 0 16px}
    .start h1{font-size:38.5px}.start .splash{font:18.1px/1.33 var(--sans);color:var(--teal);margin:6px 0 18px}
    .supp h2{font-size:28px}.supp .overline{color:var(--teal)}
    .rowtable table{font-size:12.6px}.rowtable td,.rowtable th{padding:2.35px 5px}
    """
    d.page('Abstract',
      label('Quantitative note   /   Reproducibility study')
      +'<h1>Feasibility of generation times<br>in stationary life tables for<br><i>Tyrannosaurus rex</i></h1>'
      +'<div class="by">Project APEX &nbsp; · &nbsp; Research draft &nbsp; · &nbsp; 20 December 2026</div>'
      +h3('Abstract')
      +para(f"""Converting years to generations in an abundance estimate requires a mean age at reproduction. One approach infers survival by requiring exactly one replacement per newborn. What if no survival curve can meet that requirement? We test all 32 deterministic scenarios of the GTR model in Griebeler (2023, Table 3) {cite(1)}.

A terminal survival probability of 0.001 sets a lower bound on lifetime output. In 13 scenarios this bound alone exceeds replacement. Four of the 13 report generation times inside the reproductive window and would escape a simple age check. Of 19 cases admitting a solution, three report ages below the minimum attainable under any nonincreasing survival curve with the same endpoints and reconstructed fertility. We derive sharp age bounds, including a version that needs only gross output and an annual ceiling.

A separate calculation recovers the printed age of 65.954 years in a 28-year model as a first moment with weights summing to 3.141. The arithmetic diagnoses the published quantities. How an implementation produced them requires separate verification. We give a portable audit and sensitivity analyses, without proposing a revised census.""")
      +d.fig('Fig1',plots.exhibit(),'<b>Figure 1. One cohort under two checks.</b> Reptile calibration, constant output from age 14. At the printed survival shape, dividing the first moment by net output gives 21 years. That operation leaves the reproductive imbalance in A untouched. Green in B spans the model’s reproductive ages. Data from [1], Table 3, row 02.','results/life/controls.csv · T3-02')
      +note('<b>Keywords</b> &nbsp; Age structure, fecundity, partial identification, survivorship, numerical reproducibility'),css='start')
    d.page('Question and definitions',
      label('01   /   Framework')+h2('Why the weights must sum to one')
      +para(f"""A fossil assemblage can inform growth and the distribution of ages at death {cite(2,3)}. The expected number of new individuals produced at every reproductive age is much less accessible. In a stationary population model this uncertainty may be assigned either to fertility or to survival. Marshall et al. {cite(4)} estimated a constant reproductive rate from a survival schedule. Griebeler {cite(1,5)} instead specified several fertility schedules and estimated a survival parameter. These inverse problems have different feasibility conditions.""")
      +h3('Case definition')
      +para(f"""We audit the latter procedure as defined in equations 1 and 4–9 and Table 3 of [1]. A generation time above the model’s maximum age prompted the audit. All 32 GTR cases enter the primary set. The four rows labelled MTR and 23 modelled comparisons for living species in Table 4 remain separate. The data are model summaries. They represent alternative inputs, so the row counts have no interpretation as frequencies among individuals.

Let age <i>x</i> run in integer years from birth (0) through <i>L</i>, inclusive. Let ℓ<sub>x</sub> be the probability of reaching <i>x</i>, with ℓ<sub>0</sub> = 1, ℓ<sub>L</sub> = <i>f</i> and survival nonincreasing. Let <i>b</i><sub>x</sub> ≥ 0 be expected output at age <i>x</i> conditional on survival, zero before maturity <i>s</i> &gt; 0. Use the source’s units for the replacement calculation. Define gross output <i>G</i>, net output <i>R</i> and its first age moment <i>T</i>.""")
      +eq('G = ∑<sub>x</sub> b<sub>x</sub> , &emsp; R = ∑<sub>x</sub> ℓ<sub>x</sub> b<sub>x</sub> , &emsp; T = ∑<sub>x</sub> x ℓ<sub>x</sub> b<sub>x</sub> .',1)
      +para("""Here <i>G</i> is the source’s GRR, <i>R</i> its R<sub>0</sub> and <i>T</i> the right side of its generation-time equation. In our notation <i>T</i> is distinct from geological duration. For positive <i>R</i>, the mean age of reproduction within this cohort is <i>g</i> = <i>T</i>/<i>R</i>. At replacement, <i>R</i> = 1, hence <i>g</i> = <i>T</i>. For changing populations a parent’s age in a cross-section can require further weighting.""")
      +h3('A direct implication of the survival floor')
      +eq('f G &nbsp; ≤ &nbsp; R &nbsp; ≤ &nbsp; G − (1 − f) b<sub>L</sub> .',2)
      +para("""The lower extreme assigns survival <i>f</i> at every positive age. The upper one assigns survival 1 until the last age. Convex mixtures attain every value between them. The resulting feasibility test holds without choosing a mortality curve. With <i>f</i> = 0.001, gross output greater than 1,000 rules out replacement even if mortality before maturity is as high as the model allows."""))
    d.page('Survival family and numerical audit',
      label('02   /   Methods')+h2('A bracket before a root')
      +para(f"""The survival family in [1, eq. 4] interpolates between both extremes. Write <i>u</i> = <i>x</i>/<i>L</i>. Algebra gives a form with a continuous value at λ = 0.""")
      +eq('ℓ<sub>x</sub>(λ) = f + (1 − f) '+frac('∫<sub>u</sub><sup>1</sup> exp(λt) dt','∫<sub>0</sub><sup>1</sup> exp(λt) dt')+' .',3)
      +para("""For 0 &lt; <i>u</i> &lt; 1 the fraction is the tail probability of a variable on [0, 1] with density proportional to exp(λ<i>t</i>). Its derivative is the covariance of <i>t</i> and the indicator of <i>t</i> ≥ <i>u</i>, strictly positive. Its limits as λ tends to negative or positive infinity are 0 and 1. At λ = 0 it is 1 − <i>u</i>.

Consequently, with some fertility at an interior age and <i>f</i> &lt; 1, a unique finite λ solves <i>R</i> = 1 exactly when 1 lies strictly inside (2). An equality requires a limiting curve. With only terminal births the parameter cannot be identified from replacement.""")
      +h3('What was compared')
      +para(f"""We read the open article twice with separate PDF parsers and compared 577 numerical cells. Four maturity settings (14–17 years), two annual egg calibrations (209.379 and 53.453) and four age profiles give 32 combinations at <i>L</i> = 28. We retained printed inputs including rounded annual values. To test a contradiction directly, we extended each reported continuous output by half a unit at its printed precision in both directions.

We reconstructed age profiles using the earlier method {cite(5)} and separately ran its archived R functions and search block {cite(6)}. We used cancellation-resistant evaluation, an expanding bracket and a safeguarded scalar solve. Independent checks used direct high-precision summation, bisection and linear programming. The main classifications also have short proofs from the printed columns. The supplement distinguishes these calculations from any inference about the unavailable 2023 executable.""")
      +box('<b>Verification rule.</b> Reject an empty bracket, identify limiting cases separately, check the residual <i>R</i> − 1 after convergence, then check the support of the parent-age distribution. A narrowing search interval alone can terminate even when every trial lies on the same side of replacement.')
      +note('The 28-year endpoint is an input to the audited model. This analysis places no upper limit on the lifespan of an actual tyrannosaur.'))
    d.page('Primary results',
      label('03   /   Results')+h2('Thirteen scenarios cannot reach replacement')
      +para("""All 13 exclusions are in the reptile calibration. They comprise four constant, four rising, four declining and one unimodal schedule. The smallest excluded total is 1,015.570. Even its lower rounding endpoint gives <i>R</i> ≥ 1.0155695. The other 19 schedules admit a unique finite solution when reconstructed from the printed inputs.""")
      +d.fig('Fig2',plots.cohort(),'<b>Figure 2. Lower bound on net reproduction, <i>fG</i>.</b> Large numbers use printed gross totals and <i>f</i> = 0.001. Small numbers identify rows in [1], Table 3, counting all data rows from 01. Rust identifies a failed replacement condition. Blue marks three additional age discrepancies under reconstructed fertility. Green means these two checks alone give no exclusion.','results/life/controls.csv · results/life/monotone.csv')
      +h3('An age inside the lifespan can still be inadmissible')
      +para("""Nine published ages exceed 28 years and one falls below maturity. Four impossible rows pass both age limits (05, 13, 22 and 31). Row 05 illustrates the problem. The stated annual peak yields a survival-floor first moment of 18.034 years, well within the lifespan. But the total weight must exceed one. A typical-looking number can therefore hide the same failure as the conspicuous example in Figure 1.""")
      +note('The terms “reptile” and “bird” identify the source of each allometric calibration in [1]. Both are hypotheses for converting adult body mass into annual egg output.'))
    d.page('Age bounds at fixed fertility',
      label('03   /   Results')+h2('Nineteen solutions and their age limits')
      +para("""At replacement, even an arbitrary survival curve can put only so much weight on early ages. Begin with the compulsory contribution <i>f b</i><sub>x</sub> at each age. Allocate the remaining weight 1 − <i>fG</i> as early as possible, up to (1 − <i>f</i>)<i>b</i><sub>x</sub> at each interior age. This gives the minimum. The maximum follows by assigning constant survival before the terminal age, after birth. Both extrema are attainable (Supplement S2).""")
      +d.fig('Fig3',plots.bands(),'<b>Figure 3. Mean parent age under exact replacement.</b> Each line spans the full interval with the reconstructed fertility profile and fixed endpoints. Circles denote unique solutions of (3). Triangles use the printed ages. R and B denote reptile and bird calibrations. Rising is the hyperbolic curve. Nearby markers can overlap.','results/life/controls.csv · results/life/monotone.csv · f=0.001, q=1')
      +para("""For the three feasible reptile rows the stated ages are 17.544, 17.193 and 16.182 years. The corresponding minima are 18.366, 18.996 and 19.597 years. Even changing the shape of mortality cannot bridge these gaps. For all 16 bird rows the reported age lies within the respective interval. Passing this test leaves the other reported columns to be checked separately."""))
    more(d)
    return d



def more(d):
    d.page('Bounds without a fertility curve',
      label('04   /   Partial identification')+h2('What if the age profile is unknown?')
      +para("""Suppose births occur between ages <i>k</i> and <i>L</i>. Can a gross total <i>G</i> and annual ceiling <i>A</i> alone rule out a reported mean?""")
      +h3('A sharp bound from three numbers')
      +para("""Set <i>H</i> = (1 − <i>fG</i>)/(1 − <i>f</i>). Write <i>D</i><sub>A</sub>(<i>w</i>) for the smallest first moment of a total <i>w</i> that can be placed on consecutive ages starting at zero, at most <i>A</i> in any year. Filling earliest years first gives, with <i>j</i> = ⌊<i>w</i>/<i>A</i>⌋,""")
      +eq('D<sub>A</sub>(w) = j w − A j (j + 1) / 2 .',4)
      +para("""If replacement is possible, the minimum over both survival and fertility curves is""")
      +eq('g<sub>min</sub> = k + f D<sub>A</sub>(G) + (1 − f) D<sub>A</sub>(H) .',5)
      +para("""The reason is that output at any age can be split into a compulsory share and an adjustable share. Both can be packed toward the earliest possible age without violating the order of survival. Supplement S3 gives the proof and the matching upper limit.""")
      +cap('<b>Table 1. Three ages tested with progressively more information.</b> All values in years.')
      +table('Row|<i>s</i>|Stated age|Cap only<br><i>k</i> = <i>s</i>|Cap only<br><i>k</i> = <i>s</i> + 1|Known curve<br>minimum|Fitted<br>mean',[
        '14|15|17.544|16.700|<b>17.700</b>|18.366|18.430',
        '23|16|17.193|<b>17.481</b>|<b>18.481</b>|18.996|19.127',
        '32|17|16.182|<b>18.174</b>|<b>19.174</b>|19.597|19.822'])
      +note('The two cap columns show conservative lower bounds rounded down to 0.001 after allowing fieldwise rounding. Bold values exceed the upper rounding endpoint of the stated age. The known-curve and fitted columns use the recorded annual parameter and ordinary rounding.')
      +para("""Even allowing births at maturity, the cap and total rule out rows 23 and 32. The Weibull schedule used in [5, 6] gives zero output at maturity. With that single additional fact, the bound excludes row 14 as well. These results do not require a particular rate of senescence.""")
      +h3('A second check across calibrations')
      +para("""If two fertility curves are proportional, their gross birth-age means are equal. Decreasing survival cannot move any such mean later. The reported age for the bird calibration thus gives a lower bound on the gross mean for its reptile counterpart. Applying the survival floor to this shared quantity independently rules out simultaneous agreement within each of the three pairs (S3)."""))
    d.page('Mixed scenarios',
      label('05   /   Sensitivity analysis')+h2('Can mixing schedules hide the problem?')
      +para("""The simulation summaries in [1, Table 2] also warrant a support check. For constant reptile output, the 2.5th, 50th and 97.5th percentiles are 53.0, 61.3 and 69.2 years. All three exceed 28. In a new draw of one million cases, summing the raw moments after a width-only search yields 53.021, 61.303 and 69.162. None of these draws has a finite replacement solution. This numerical agreement is conditional on the reconstruction in S7.""")
      +h3('A lower bound that needs no search')
      +para("""In any draw the unscaled moment is at least <i>f</i> ∑<sub>x</sub> <i>x b</i><sub>x</sub>. When this minimum exceeds 28, every permissible survival curve exceeds the age limit in its raw moment. Choose one of four fertility profiles uniformly and independently. Use the reptile calibration and the separate marginal distributions of mass and maturity defined in S7. Allow arbitrary dependence between those two inputs.""")
      +d.fig('Fig4',plots.riskcurve(),'<b>Figure 4. When the minimum raw moment exceeds 28 years.</b> Lines range over all couplings of the two input distributions. Dots give independence. The rule for turning maturity into an integer matters. Numbers above intervals are percentages. The lower limit for rounding up is about 49.99993%.','results/life/forced/risk.csv · sd_ratio=1, floor=0.001, Reptile, mix')
      +para("""With nearest-year ages, about 52.02–63.83% of draws necessarily exceed 28. A simpler three-event argument proves a lower bound of 51.89% (S8). Hence the population median raw moment must exceed the lifespan under these assumptions. Rounding up instead puts the lower endpoint just below half. The conclusion does not extend to every sampling convention or to a mixture of both egg models.""")
      +note('The intervals describe reconstructed probability models. The original draw-level failure rates remain unknown.'))
    d.page('Discussion',
      label('06   /   Discussion')+h2('What the calculation changes')
      +para("""The first distinction concerns existence. A very negative fitted shape can represent an attempt to lower survival close to its minimum. No further adjustment of that shape can overcome <i>fG</i> &gt; 1. Reducing the annual number of effective recruits or changing the terminal probability can, but either step changes the biological model. In the example in Figure 1, reducing <i>f</i> below approximately 0.0003184 would clear the lower barrier. There is no evidence in the table that this is the appropriate biological value.""")
      +h3('From an age to a count')
      +para("""In the abundance calculation of [1, 4], a geological duration divided by generation time gives the number of generations. If standing numbers and duration were held fixed, an age of 65.954 rather than 21 would divide the count by about 3.14. This arithmetic is illustrative. Rescaling the age alone does not balance the life table. Refitting survival can also change the average mass of mature animals and the implied standing density.

For example, for constant bird output beginning at 14, the admissible mean age is about 19.61–20.90 years. Under a fixed mass trajectory, density law and 2.4 Myr interval, the corresponding cumulative density spans about 974–1,160 individuals per km² (S6). Changing terminal survival to 0.0001 widens the range to about 1,001–3,087. The sensitivity to a small numerical floor can therefore survive the conversion to abundance.""")
      +h3('What can be decided from the published record')
      +para("""The 13 primary exclusions require only the gross totals, monotonic survival and the specified endpoint. The next three require some information about when births occur. The conditional adult columns allow further direct checks, but may have used different age conventions. Supplement S5 presents numerical matches that make this ambiguity concrete. The code for the 2021 method, the equations published in 2023 and an actual historical run carry different evidential weight.

The most useful replication would archive the later program, verify the age indices with a hand-worked cohort, and report bracket status and residuals for every simulated draw. If some draws are excluded, the resulting change in the distribution of input traits should be reported. A changed model needs fresh biological justification. These checks leave the historical abundance of <i>Tyrannosaurus rex</i> unresolved.""")
      +box('<b>Implication for evolutionary simulations.</b> Before converting changes in growth or learning time to a reproductive penalty, test whether the assumed ancestral cohort can replace itself. Otherwise an apparent advantage can originate in an inconsistent baseline.'))
    d.page('References and provenance',
      label('Sources   /   Access and scope')+h2('References and research materials')
      +listrefs('vitals life_tables growth_rate abundance life_method life_code')
      +h3('Materials and provenance')
      +para("""The open copy of [1] at Mainz and the copy of [5] at GEO-LEO are retained with source URLs and SHA-256 checksums. Table values are reproduced under CC BY 4.0 with new labels, calculations and diagrams. The 2021 software record [6] supplies the earlier R source. For 2023, the publisher lists Appendix S1 and Tables S1–S2. Their contents could not be retrieved through the available publisher endpoint. The present analysis therefore stops at the equations, tables and independently available earlier code.""")
      +h3('Use and disclosure')
      +para("""Codex (OpenAI) assisted with research design, source retrieval, programming, experiments, visualization and drafting for Project APEX. This is an unsubmitted computational manuscript. No independent human verification, author endorsement or journal review is implied. The data audit followed discovery of an out-of-range age. Local method records are available, including exploratory checks. They do not constitute public preregistration.""")
      +h3('Reading the supplement')
      +para(goto(10,'S1 · Table reconstruction')+' &nbsp; / &nbsp; '+goto(11,'S2 · Survival and age limits')+' &nbsp; / &nbsp; '+goto(12,'S3 · Fertility bounds')+'<br>'+goto(13,'S4 · Adult columns')+' &nbsp; / &nbsp; '+goto(14,'S5 · Age conventions')+' &nbsp; / &nbsp; '+goto(15,'S6 · Cumulative density')+'<br>'+goto(16,'S7 · Random inputs')+' &nbsp; / &nbsp; '+goto(17,'S8 · Dependence bounds')+' &nbsp; / &nbsp; '+goto(18,'S9 · Verification')))
    supplement(d)


def supplement(d):
    def s(i,title,body,extra=''):
        d.page(f'S{i} · '+title,label('Supplement  /  S'+str(i))+h2(title)+body,depth=1,css='supp '+extra,tag='Demography   /   Supplementary information')
    rows=[]
    for i,v in enumerate(plots.key().itertuples()):
        alt=v.type[0]+' · '+dict(step='S',hyperbolic='H',linear='L',Weibull='W')[v.form]
        sel=lambda x,d=3:'—' if math.isnan(x) else f'{x:.{d}f}'.replace('-','−')
        ink='rust' if v.impossible_even_rounded else ('teal' if v.type=='Bird' else 'dim')
        rows.append([v.id[3:],alt,v.sm,f'{v.gross:.3f}',sel(v.shape),f'<span class="{ink}">{v.recomputed_R:.4f}</span>',sel(v.g),sel(v.unscaled_moment),sel(v.root),sel(v.stable_time)])
    s(1,'All deterministic GTR cases in Table 3',
      note('ID is the printed data row. R and B in the second column denote reptile and bird calibration. S, H, L and W denote constant, hyperbolic, linear and Weibull output. Columns to the right of the shape show the implied net output, printed age, recalculated first moment and new replacement solution. Ages in years.')
      +'<div class="rowtable">'+table('ID|Type|<i>s</i>|<i>G</i>|λ print|<i>R</i>|<i>g</i> print|<i>T</i>|λ fit|<i>g</i> fit',rows,'',range(4,32,4))+'</div>'
      +note('Dashes identify an empty solution set. Fertilities use printed annual parameters. Shape and age are rounded for display here. Calculations use full internal precision. Underlying file <code>results/life/controls.csv</code>.'))
    s(2,'Age bounds with a known schedule',
      h3('Curve definitions and timing')
      +para("""For <i>x</i> = <i>s</i>, …, <i>L</i>, set <i>u</i> = (<i>x</i> − <i>s</i>)/(<i>L</i> − <i>s</i>) and <i>w</i>(<i>u</i>) = <i>u</i> exp[−(<i>u</i>/0.30)²]. Use <i>A</i> for the annual output scale. The discrete profiles reconstructed from [5, 6] are""")
      +table('Profile|Output in year <i>x</i>|At maturity|At final age',[
        'Constant|<i>A</i>|<i>A</i>|<i>A</i>',
        'Hyperbolic|<i>A</i> [1 − (0.001/<i>A</i>)<sup><i>u</i></sup>]|0|<i>A</i> − 0.001',
        'Linear|<i>A</i> (1 − <i>u</i>)|<i>A</i>|0',
        'Weibull|<i>A w</i>(<i>u</i>) / max<sub>ages</sub> <i>w</i>|0|positive'])
      +note('The 0.001 inside the hyperbolic profile is held fixed when the survival floor changes. The maximum in the Weibull expression is over integer reproductive ages. All earlier births are zero.')
      +h3('Proof for fixed output by age')
      +para("""Assume <i>R</i> = 1 lies in the closed interval (2). Put <i>C</i> = ∑<sub>x&lt;L</sub> <i>b</i><sub>x</sub> and let <i>y</i><sub>x</sub> = (ℓ<sub>x</sub> − <i>f</i>)<i>b</i><sub>x</sub>. Its total is 1 − <i>fG</i>. To minimize <i>T</i>, fill these weights in order of increasing age up to (1 − <i>f</i>)<i>b</i><sub>x</sub> for <i>x</i> &lt; <i>L</i>. Moving any available weight earlier weakly lowers the moment. The resulting schedule assigns survival 1 up to a possible partial year and <i>f</i> thereafter, so the relaxed optimum respects monotonicity.

For the maximum, give interior ages weights proportional to <i>b</i><sub>x</sub>. Age has nonpositive covariance with survival under these weights, since the pairwise differences have opposite signs. Thus among preterminal ages, weighting by survival cannot raise the mean above the one with constant survival. The preterminal total is fixed at 1 − <i>f b</i><sub>L</sub>. With <i>C</i> &gt; 0, setting all positive interior survivals to (1 − <i>f b</i><sub>L</sub>)/<i>C</i> attains the upper endpoint. With <i>C</i> = 0 the age is fixed at <i>L</i>. Convex combinations yield the entire interval.""")
      +h3('Independent checks')
      +para("""For 55 GTR and living-species rows, we crossed four endpoint probabilities with four effective-output factors, giving 880 design points. Of these, 844 allowed a stationary curve under the numeric schedules. Linear optimization with the survival vector as decision variable agreed with the analytic age endpoints to within 2.85 × 10<sup>−13</sup> years. Feasibility is a property of these inputs, including the chosen years and output units."""))
    s(3,'Sharp bounds under an annual ceiling',
      para("""Let <i>n</i> = <i>L</i> − <i>k</i> + 1, <i>A</i> &gt; 0, 0 ≤ <i>f</i> &lt; 1 and <i>H</i> = (1 − <i>fG</i>)/(1 − <i>f</i>). Write <i>h</i><sub>x</sub> = (ℓ<sub>x</sub> − <i>f</i>)<i>b</i><sub>x</sub>/(1 − <i>f</i>). Then 0 ≤ <i>h</i><sub>x</sub> ≤ <i>b</i><sub>x</sub>, <i>h</i><sub>L</sub> = 0 and ∑ <i>h</i><sub>x</sub> = <i>H</i>. The necessary and sufficient conditions are""")
      +eq('G ≤ n A , &emsp; 0 ≤ H ≤ min{G, (n − 1) A} .','S1')
      +para("""To see sufficiency, pack both totals from age <i>k</i> at capacity <i>A</i>. On the support of <i>b</i>, the ratio <i>h</i>/<i>b</i> starts at or below 1, never rises and can end at 0. Set ℓ = <i>f</i> + (1 − <i>f</i>)<i>h</i>/<i>b</i> there, extending through empty ages monotonically with the specified endpoints. This construction minimizes both first moments separately and proves (5).""")
      +h3('Latest feasible mean')
      +para("""Fix <i>z</i> = <i>b</i><sub>L</sub>. Pack <i>v</i> = <i>G</i> − <i>z</i> from age <i>L</i> − 1 backwards. Constant interior survival (1 − <i>fz</i>)/<i>v</i> then maximizes the preterminal mean by S2. The shortest gross mean distance to <i>L</i> among these births is 1 + <i>D</i><sub>A</sub>(<i>v</i>)/<i>v</i>. Both this distance and the preterminal weight decrease weakly with <i>z</i>. Taking <i>z</i> = min{<i>A</i>, <i>G</i> − <i>H</i>} therefore gives""")
      +eq('g<sub>max</sub> = L − (1 − f z) [ 1 + D<sub>A</sub>(v) / v ] .','S2')
      +para("""If <i>v</i> = 0 the maximum is <i>L</i>. For fixed <i>b</i>, survival can vary continuously to its constant interior value. Feasible <i>b</i> form a convex set with a linear cap on <i>b</i><sub>L</sub>, so interpolating them and using constant interior survival fills the remaining gap. If <i>H</i> = 0, survival <i>f</i> at every positive age works throughout.""")
      +h3('A check across proportional schedules')
      +para("""Let μ be the common gross mean. Under replacement <i>g</i><sub>B</sub> ≤ μ because survival is nonincreasing. The reptile row has <i>g</i><sub>R</sub> ≥ <i>k</i> + <i>fG</i><sub>R</sub>(μ − <i>k</i>). Using <i>k</i> = <i>s</i> and the most favourable rounding endpoints of the bird age and reptile gross total gives lower limits of 17.7816, 18.5741 and 18.9913 years, rounded down. The comparison requires proportional schedules and replacement in both rows. It cannot identify which premise fails.""")
      +h3('Rounding and verification')
      +para("""For the lower bound, use the largest allowed <i>A</i> in both packed sums, the smallest <i>G</i> in the first and the smallest allowable <i>H</i> in the second. Allowing these choices independently weakens the test safely. We enumerated 30,504 small fertility profiles on finite grids and checked 55,731 replacement vertices with rational arithmetic. A separate 512-case linear optimization check included 228 empty cases. The largest discrepancy on feasible cases was 2.14 × 10<sup>−14</sup> years or less."""))
    later(d,s)


def later(d,s):
    s(4,'Can the two adult columns coexist?',
      para("""Given survival to maturity, set <i>w</i><sub>i</sub> = ℓ<sub>s+i</sub>/ℓ<sub>s</sub> and <i>n</i> = <i>L</i> − <i>s</i> + 1. Under [1, eqs 6–8], remaining lifetime <i>E</i> and reproductive value <i>V</i> have the same weights. Hence""")
      +eq('E = ∑<sub>i</sub> w<sub>i</sub> , &emsp; V = ∑<sub>i</sub> w<sub>i</sub> b<sub>s+i</sub> ≤ G , &emsp; ℓ<sub>s</sub> V = R .','S3')
      +para("""For constant output <i>nV</i> = <i>EG</i>. Rising fertility gives <i>nV</i> ≤ <i>EG</i> and declining fertility reverses the inequality, by covariance. At half a final printed unit, 17 of 24 ordered GTR rows fail this test, including all four rising reptile rows in which <i>V</i> exceeds <i>G</i>. For row 06, constant output gives 4.670 × 53.453 = 249.626 future births versus 464.788 reported.""")
      +d.fig('FigS1',plots.conditional(),'<b>Figure S1. Tests independent of the fitted curve.</b> The green line (A) or polygon (B) spans possible combinations. The rust point uses both published conditional values. Both panels use the 14-year bird calibration. Terminal survival and replacement constraints have deliberately been relaxed.','results/life/prefix.csv · results/life/extracted.csv · T3-06 and T3-07')
      +para("""To see the joint restriction, append <i>w</i><sub>n</sub> = 0. The differences <i>w</i><sub>j−1</sub> − <i>w</i><sub>j</sub> are nonnegative and sum to one. They express (<i>E</i>, <i>V</i>) as a mixture of points (<i>j</i>, ∑<sub>i&lt;j</sub> <i>b</i><sub>s+i</sub>) for <i>j</i> = 1,…,<i>n</i>. Conversely every such mixture yields an admissible conditional survival curve. At fixed <i>E</i> each extreme needs at most two of these points.

Even after enclosing the annual inputs and both printed outputs, 22/32 GTR pairs lie outside the resulting region. Eighteen remain outside when omitting either endpoint from either sum independently and allowing two full units of last-place variation in every tested field. These tests retain the original denominator."""))
    s(5,'Alternative age conventions',
      para("""We explored alternative age conventions after seeing the tables. A match suggests a check for future replication. It cannot establish how the numbers were produced.""")
      +h3('Two shortened sums and a shared shape')
      +para("""For GTR, omit the final contribution from the sums in [1, eqs 5–6]. Within each egg calibration and profile, use the printed shape at maturity 17 for all four maturity settings. Denote the resulting survival vector by ℓ*. Keeping <i>s</i> specific to the current row gives""")
      +eq('E<sub>0</sub>* = ∑<sub>x=0</sub><sup>L−1</sup> ℓ*<sub>x</sub> , &emsp; E* = ∑<sub>x=s</sub><sup>L−1</sup> ℓ*<sub>x</sub> / ℓ*<sub>s</sub> .','S4')
      +para("""Both quantities match all 32 printed entries at their reported precision. Shortening the sums while retaining each row’s own shape gives 20 matches per column. Sixteen reptile rows already share virtually flat adult survival, so these matches contain little information about the choice of row.""")
      +h3('A shift in the conditional value')
      +para("""Return to each row’s printed shape. Condition on survival one year later, start there, and evaluate fertility a further year ahead. Continue the same formula through <i>L</i> + 1, truncate negative linear values at zero, and keep the original Weibull scale.""")
      +eq('V* = ∑<sub>x=s+1</sub><sup>L</sup> ℓ<sub>x</sub> b<sub>x+1</sub> / ℓ<sub>s+1</sub> .','S5')
      +para("""This expression matches 28/32 entries. The four exceptions are below. Extending the schedule beyond death is solely a diagnostic. Such a value has a different interpretation from (S3) and cannot be used to establish replacement.""")
      +table('Row|Profile|Printed <i>V</i>|Shifted <i>V</i>*|Difference',[
         [v.id[3:],v.form.capitalize(),f'{v.alt_V-v.error_V:.3f}',f'{v.alt_V:.4f}',f'{v.error_V:+.4f}'.replace('-','−')] for v in read('conventions').itertuples() if not v.alt_matches_V])
      +note('These expressions gave the most matches among 10 birth-lifetime, 20 adult-lifetime and 24 value calculations per GTR row. See <code>scores_offsets.csv</code>.')
      +para("""For Table 4, the shortened sums with row-specific shapes match all 23 pairs. Formula (S5) also matches all 23 values if annual fertility is inferred as <i>G</i>/<i>n</i>. This gives 0.5 and 441.5 for rows 13 and 17, which list 1.00 and 411.50 respectively. Those substitutions are confined to the diagnostic.""" ),"compact")
    s(6,'Cumulative density and alternate inputs',
      para("""For fixed mature output <i>b</i> at every age from <i>s</i>, replacement fixes total adult survival at 1/<i>b</i>. Any nondecreasing function of age has the same extremizing curves as age itself. Thus for an increasing mass trajectory <i>M</i><sub>x</sub>, the bounds for both mean age and ecological mass <i>M</i><sub>e</sub> are attained together. Source [1, Table 1] uses the following scaling. Mass in the first two expressions is in kilograms.""")
      +eq('M<sub>x</sub> = 5 + '+frac('7090','1 + exp[−0.55 (x − 16.2)]')+' , &emsp; M<sub>e</sub> = '+frac('∑<sub>x≥s</sub> ℓ<sub>x</sub> M<sub>x</sub>','∑<sub>x≥s</sub> ℓ<sub>x</sub>')+' .','S6')
      +eq('N / area = 10<sup>2.991</sup> (1000 M<sub>e</sub>)<sup>−0.75</sup> × 2,400,000 / g .','S7')
      +para("""Equation (S7) is monotone decreasing in both arguments. Its exact conditional range follows by evaluating the two joint endpoints. The multiplier in front of <i>g</i><sup>−1</sup> uses a fixed 2.4 Myr span. The cumulative count is in individuals per km² over that span.""")
      +cap('<b>Table S1. Endpoint sensitivity at age 14, constant annual output.</b> Densities rounded to individuals per km². All entries use the same mass and density assumptions.')
      +table('Calibration|<i>f</i>|Range of <i>g</i> (yr)|Fitted <i>g</i>|Density range|Fitted density',[
        'Reptile|0.001|Empty|—|—|—',
        'Reptile|0.0001|16.20–20.66|17.29|992–2,068|1,587',
        'Reptile|0.000001|14.02–20.50|15.69|1,004–3,648|2,079',
        'Bird|0.001|19.61–20.90|19.93|974–1,160|1,097',
        'Bird|0.0001|14.56–20.54|16.44|1,001–3,087|1,790',
        'Bird|0.000001|14.01–20.50|16.07|1,004–3,668|1,903'],lines=[3])
      +h3('Effective recruitment')
      +para("""An alternative is to multiply every age’s output by <i>q</i>. For fixed <i>f</i> = 0.001 the 32 deterministic schedules admit 19, 24, 32 and 32 finite replacement solutions at <i>q</i> = 1, 0.5, 0.25 and 0.1 respectively. At <i>f</i> = 0.0001, 0.000001 or zero, all 32 admit solutions for each tested <i>q</i>. Very low fertility can eventually violate the upper bound in (2). None of these factors estimates survival from egg to hatchling. A new factor must be reconciled with the life table’s starting age to avoid counting the same mortality twice."""))
    end(d,s)


def end(d,s):
    s(7,'Sampling assumptions and sensitivity',
      para("""We reconstructed marginal distributions from [1, Table 1] and specified additional conventions. Independently draw maximum mass <i>M</i> and age of maturity from normals centred on 7,090 kg and 15.5 years. Interpret 1,985 kg and 1.5 years as central 95% half-widths and divide each by 1.959964 for the standard deviation. Keep positive masses and integer maturities 1–23, rounding to nearest unless specified. With <i>m</i> = log<sub>10</sub> <i>M</i> in kilograms, [6] gives""")
      +eq('log<sub>10</sub> A<sub>R</sub> = 0.927 + 0.362 m , &emsp; log<sub>10</sub> A<sub>B</sub> = 0.872 + 0.726 m − 0.746 min(2.6, m) .','S8')
      +para("""For the full mixture choose calibration and profile independently with equal probabilities. For density, draw the log intercept from a normal with mean 2.991 and 95% half-width 1.188. Use a uniform duration of 1.2–3.6 Myr and replace 7090 in (S6) with the mass draw. The table here is per unit area. Exploratory files with a total use a separate area assumption of 2.3 million km², 95% half-width 880,000 km², positive normal. The area printed in [1, Table 1] is 23 million km². Our choice to illustrate an alternative scale is not a resolution of that discrepancy.""")
      +cap('<b>Table S2. Both calibrations, one million paired inputs, nearest-year maturity.</b> Available <i>n</i> counts cases contributing to the summary, including failed roots under the width-only rule.')
      +table('Rule|<i>f</i>|<i>q</i>|Available <i>n</i>|Median age term|Median per km²',[
        'Width only|0.001|1|1,000,000|20.862|748',
        'Keep roots|0.001|1|610,621|19.124|1,057',
        'Lower floor|0.0001|1|1,000,000|18.383|1,260',
        'Scale output|0.001|0.25|1,000,000|18.682|1,123',
        'Zero floor|0|1|1,000,000|17.786|1,334'])
      +note('The first row divides duration by the unscaled moment. All remaining rows require a root and use the normalized age. Changing inputs and conditioning on a subset answer different questions. Magnitudes here are illustrative.')
      +h3('Why a mixture median is hard to reproduce')
      +para("""In the four-profile reptile mixture, a width-only calculation gave a sample median of 33.00 versus 38.5 in [1]. The reconstructed population median is 34.62, in a very low-density region. For one million independent draws a conservative central 95% range for the sample median is 31.45–45.10. Changing the total weight on linear and Weibull profiles from 0.499 to 0.501, splitting each pair evenly, moves the population median from 45.13 to 31.44. A single sample median is weak evidence about the implementation."""))
    s(8,'Dependence bounds and a short proof',
      h3('A sufficient condition for a majority')
      +para("""Use the nearest-year reptile mixture in S7, retaining independence of profile choice but allowing mass and maturity to depend arbitrarily on each other. For each row below, the smallest <i>f</i> ∑ <i>x b</i><sub>x</sub> at the stated mass cutoff over every eligible maturity age exceeds 28. Output increases with mass above these cutoffs. Write <i>p</i> for the probability of the age condition and <i>r</i> for the probability of mass below the cutoff. The probability that both criteria hold is at least max(0, <i>p</i> − <i>r</i>).""")
      +table('Profile|Maturity|Mass (kg)|Minimum|<i>p</i>|<i>r</i>|Lower bound',[
        'Constant|≤ 19|≥ 1,500|28.042|&gt; 0.999999|&lt; 0.000001|&gt; 0.999998',
        'Rising|≤ 19|≥ 2,100|28.103|&gt; 0.999999|&lt; 0.000001|&gt; 0.999998',
        'Linear|≤ 16|≥ 8,050|28.025|0.904333|0.828408|0.075925',
        'Weibull|—|—|—|—|—|0'])
      +para("""Using unrounded probabilities, their sum divided by four is 0.518981. This proof needs only normal tail probabilities and finite age sums. It assigns no successes to the Weibull profile. The vanishingly small lower tail where the rising output formula would be negative is excluded from these events.""")
      +h3('A sharper calculation')
      +para("""For each age and profile solve for the mass where the minimum moment is 28, then partition the mass distribution at all such cutoffs. In each age-by-bin cell the event has constant probability over the independent profile choice. Minimize and maximize its expectation over nonnegative cell masses with fixed row and column totals. Any solution lifts to the continuous problem by distributing each cell according to its within-bin conditional law. Thus the bounds are sharp for the chosen marginals.

We rescaled binary approximations to integer flows, balanced rounding at the largest age mass and checked dual feasibility and equality of primal and dual values. This certifies the discretized programs. Independent high-precision calculations on 184 thresholds gave maximum relative deviation below 8.3 × 10<sup>−15</sup>. The minimum moment’s median ranges from about 28.65 to 38.06 years over couplings.""")
      +box("""<b>Different event.</b> Applying the same construction to <i>fG</i> &gt; 1 for the mixture of both egg models gives about 37.44–40.40%, with 38.98% under independence. These frequencies describe an infeasible replacement balance, regardless of whether the moment exceeds 28."""))
    s(9,'Independent verification and limitations',
      h3('Direct reproduction of earlier calculations')
      +para("""We evaluated the functions and bisection body (lines 670–697) in the 2021 R archive [6] with the later printed inputs using webR (R 4.6.0). The search starts at −999 and 1000. A width of 0.1 gives 15 halvings. The resulting shape agrees at printed precision in 28/32 cases. The four exceptions are 07, 14, 23 and 32. Holding the printed shape instead, annual inputs reproduce all 32 gross totals at printed precision and 30 of the 32 first moments. The largest age discrepancy is under 0.000616 years. Using unrounded allometric inputs changes some last digits.

The four MTR reference ages in Table 3 are reproduced by using survival exp{−(0.002/0.2214)[exp(0.2214<i>x</i>) − 1]} and setting constant mature output to enforce replacement. We do not impose the GTR survival floor on these rows. Among the 23 modelled living species in Table 4, five gross totals independently exceed 1,000. This concerns the life tables used in the comparison, with no inference about the actual populations.""")
      +h3('Numerical checks')
      +para("""A 75-digit implementation checked the deterministic solutions. In 119 CUDA jobs, 84,242,880 scenario evaluations reused common random inputs. A full paired CPU replay matched every feasibility decision. A near-limit shape first exceeded our 10<sup>−8</sup> scaled error criterion. After avoiding cancellation in CPU survival and checking the case at 80 digits, a complete rerun had maxima of 4.14 × 10<sup>−11</sup> for shape and 1.85 × 10<sup>−15</sup> for normalized age, rounded up. The denominator is max(1, |CPU value|).

For S7, above 29 years, an in-bracket root cannot account for an extreme raw moment. Equation (3) bounds the absolute logarithmic slope of positive survival by one. Thus 15 halvings leave at most 28 exp(1999/65536) &lt; 28.87 years. The upper tail then uses the final midpoint on the all-left search path (−998.96949768). We obtained the CDF above 29 by solving for the mass threshold at each profile and age and summing the corresponding normal probabilities. We enclosed the even-sample median with beta quantiles for ranks 500,000 and 500,001.""")
      +h3('Fast local audit')
      +'<pre>python src/check_stationary.py results/life/extracted.csv\npython src/capped.py results/life/extracted.csv\npython src/check_floor.py</pre>'
      +note('These checks use the Python standard library. All paths are relative to the reproduction package. The scripts test the printed inputs, including the alternative conventions, independently of the 2021 executable. The data, protocol notes, additional verification code and provenance records accompany the manuscript.'))
if __name__=='__main__':paper().cli()
