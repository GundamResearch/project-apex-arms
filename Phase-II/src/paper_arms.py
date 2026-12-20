"""A focused paper drawn from the two APEX II length analyses. No new simulations."""
from press import *
from arm_appendix import diagram,bounds,paired,Z
from atlas_pages import armmeans
rr=OUT/'release'
def eng(e,c):return e
def f(x,n=4):return f'{float(x):.{n}f}'.replace('-','−')
def front():
    score=get(Z/'scores.json')
    n=score['sign_relative_then_absolute']
    q=Chart(150,'Agreement and disagreement across paired histories')
    q.text(2,18,'Both lengths fell',15,TEAL,700)
    q.text(666,18,'Both rose',15,RUST,700,'end')
    q.text(2,44,'856 pairs',19,NAV,600)
    q.text(666,44,'492 pairs',19,NAV,600,'end')
    L=0
    for label,col in [('--',TEAL),('-+',PURPLE),('+-',PURPLE),('++',RUST)]:
        w=n[label]/1475*664
        q.rect(2+L,59,w-1.4,35,col)
        if label=='-+':q.line(2+L+w,94,2+L+w,112,PURPLE,1.4)
        L+=w
    q.text(2,128,'1,475 matched pairs',15,MUTE,500)
    q.text(416,132,'127 changed in opposite directions',14,PURPLE,600,'middle')
    return q
def study():
    s=get(Z/'scores.json');assert list(s['fates'].values())==[25,18,18,1475]
    rel=s['statistics']['L'];ab=s['statistics']['absolute']
    assert (rel['shorter'],ab['shorter'],rel['settings_below'],ab['settings_below'])==(920,919,12,12)
    assert f(rel['delta'],5)=='−0.06015' and f(ab['delta'],5)=='−0.07296'
    assert f(rel['upper'],5)=='−0.00892' and f(ab['upper'],5)=='0.00291'
    assert len(paired())==1475
    d=Article('05_ArmContact','Shorter forelimbs with contact enabled in a simulated tyrannosaur community',
              'Forelimb contact and length','Evolutionary modelling  /  Research note')
    d.style="""
    .brief h1{font-size:43px;line-height:1.08;margin-bottom:14px}
    .brief .byline{margin:0 0 22px;color:var(--muted);font:600 13px var(--sans)}
    .brief .abstract{font-size:17.35px;line-height:1.39}
    .notehead{font:20px/1.36 var(--title);color:var(--nav);margin-bottom:14px}
    .testline{border-top:1px solid var(--line);border-bottom:1px solid var(--line);display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin:17px 0;padding:13px 0}
    .testline b{display:block;font:600 25px var(--title);color:var(--nav)}
    .testline span{font:13.5px/1.4 var(--sans);color:var(--muted)}
    .logic .equation{margin:8px 0}
    .paper05 .refs p{font-size:13.9px;line-height:1.33;margin-bottom:8px}
    .paper05 .refs a{overflow-wrap:anywhere}
    .paper05 .work th,.paper05 .work td{font-size:13.4px;line-height:1.25;padding:3.1px 5.3px}
    .paper05 .work th:nth-child(2),.paper05 .work td:nth-child(2){text-align:left}
    .paper05 .work td:nth-child(5),.paper05 .work td:nth-child(7){font-weight:700}
    .paper05 .snippet{font:14px/1.57 Consolas,monospace;color:var(--nav);background:#ecf4f4;padding:10px 12px;margin:13px 0 17px;white-space:pre-wrap}
    """
    def pg(label0,title,content,style=''):
        d.page(title,label(label0)+h2(title)+content,css='compact paper05 '+style)
    def g(i,chart,desc,path='arm_audit/blocks.csv'):
        return d.fig('Arm'+str(i),chart,'<b>Figure '+str(i)+'.</b> '+desc,'results/release/'+path)
    def lead(x):return '<div class="notehead">'+x+'</div>'
    def stats(a):return '<div class="testline">'+''.join('<div><b>'+n+'</b><span>'+x+'</span></div>' for n,x in a)+'</div>'
    p=para
    d.page('Title and abstract',label('Computational palaeobiology     /     Exploratory analysis')+
      '<h1>Shorter forelimbs with contact enabled in a simulated tyrannosaur community</h1>'+
      '<div class="byline">PROJECT APEX II　 /　 20 December 2026　 /　 Research draft for independent evaluation</div>'+
      g(1,front(),'Each pair compares contact enabled with contact blocked for both predator guilds. Size-adjusted and absolute arm length are measured in the last exposed adults. The central segments show the two kinds of disagreement.','arm_audit/sums.csv.gz')+
      h3('Abstract')+
      p('A forelimb can improve a hold while increasing the costs of capture. We asked whether permitting its use would change evolved length in a model community conditional on tyrannosaur survival beyond the end of the Cretaceous. We reanalysed twelve settings with two evolving predators and two evolving prey guilds. Each setting received 128 paired stochastic histories. Contact added force, work and injury risk. Blocking it retained the anatomy and its maintenance costs.','abstract')+
      p('Both treatments produced terminal recruits in 1,493 of 1,536 histories, with 36 discordant outcomes. In the 1,475 pairs with adults in both treatments, the mean size-adjusted length difference was −0.0602 ancestral units (Monte Carlo SE 0.0056), giving each setting equal weight. The absolute length difference was −0.0730 (SE 0.0065). Both measures fell on average in all twelve settings. They rose together in 492 pairs. Extreme scores for missing adults could reverse the pooled absolute contrast.','abstract')+
      p('The association is conditional on a specified contact law, shared changes in both predators and the survival criterion. The experiment separates the availability of a mechanical task from the direction of an inherited response. It does not establish how fossil tyrannosaurs used their arms.','abstract')+
      note('<b>Evidence status.</b> Post hoc analysis of saved simulations. This paper reports the same observations as supplements S7–S8 to <i>After the boundary</i>. OpenAI Codex assisted the study. See '+goto(7,'replication')+' and '+goto(8,'disclosure')+'.'),
      css='paper05 brief compact')
    pg('01    /    Rationale and design','A mechanical benefit can have a cost',
      p('A predatory function for short theropod forelimbs has long been considered '+cite(1)+'. A separate hypothesis concerns injury avoidance when several animals feed from a carcass '+cite(2)+'. Forelimb reduction recurred across non-avian theropods, with evidence implicating skull robusticity and body size '+cite(3)+'. A recent comparison of 247 dinosaurs found different mass–limb relationships among clades '+cite(4)+'. These comparisons motivate a narrower question. If a limb can aid a hold and its use has a cost, which way does mean length move?')+
      p('We intervene on opportunities for contact within a simulated community. This is a test of a stipulated mechanism. No carcass-biting injury from another predator is modelled. The design does not test the historical cause of short arms or infer a species-wide allometric exponent.')+
      h3('Conditional history and founder')+
      p('We assume that the focal lineage has already survived the end-Cretaceous crisis. A published digital model of BHI 3033 supplies a reference mass of 7,206.50 kg and the starting frame '+cite(5,6)+'. Its forelimbs are inferred. We use a 25-part mass account and a simplified contact geometry. Holding force, injury probabilities and behaviour have no direct calibration to living tyrannosaurs.')+
      p('Eight geographic windows move across North America and northeast Asia. Land and coastlines use reconstructions of historical Earth '+cite(7,8)+'. Temperature and precipitation are interpolated from 19 HadCM3L-C fields '+cite(9)+'. End fields are extended at the edges. The 264 ecological exposures sample 66 Myr of environmental forcing. They cannot represent every generation or the climate on a planet without the impact.')+
      h3('Twelve settings fixed by the original grid')+
      table('Food schedule|Resource factor|Meal coefficient|Days per offer|Maturation charge',[
        ['Usual','1.00','0.17','2.4','0'],['Scarce','0.62','0.09','4.8','0'],['Delayed','0.82','0.14','2.8','0.18']],'dense')+
      note('Table 1. Selected inputs. The scarce schedule also changes fecundity and the available residue. The delayed schedule changes intake and the scaling penalty for producing larger offspring. These are bundled settings.')+
      p('Each schedule was crossed with four regimes of information about the more rewarding route. One has partial predictability. Three higher-contrast regimes randomise the route, keep it stable, or reverse it halfway through the 24 opportunities of a lifetime. Both prey guilds and both predators could evolve. We compare paired treatments inside every cell of this 3 × 4 subgrid.')+
      box('The 72-setting context on '+goto(7,'page 7')+' also crosses fixed or evolving prey with an absent, fixed or evolving competitor. Here we analyse only the twelve settings allowing change in all four guilds. They are a complete experimental subset, selected for this question after inspection.'))
    pg('02    /    Model and intervention','What changes when the hands can engage?',
      p('Each predator has 26 inherited coordinates, including four for forelimb length, contractile area, angular excursion and grip. Five prey coordinates govern mass, defence, vigilance, escape and diet. Individuals make foraging decisions, update route values from experience and face finite food supplies. Recruits inherit propensities. They begin with empty memories.')+
      h3('From contact to capture')+
      p('After approach and a jaw interaction, the model checks a possible grip against an interpolated map of target geometry, arm length and joint excursion. Write q for its non-negative score, s for the cube root of mass relative to the reference, A and G for muscle area and grip factors and B for the load-bearing section factor. The additional force in newtons is')+
      eq(m('H = 1300 s² q min(A, G√A, B<sup>3/2</sup>).'),'1')+
      p('The coefficient is a model assumption. With jaw force F, resisting load R, bite extraction factor u, neck load N and prey defence d, the conditional holding probability is given by')+
      eq(m('logit p = 0.34 + 1.85 ln[(F + H)/R] + 0.56 ln u − 0.76 max(0, N − 1) − 0.24 d.'),'2')+
      p('When H is positive the model charges additional effort and injury. The work term grows with applied force, reach and muscle allocation. The injury term includes squared excursion and a squared relative load involving reach, resistance and support. Additional harm can decrease when the combined force reduces stress. The resulting changes in intake and harm can oppose each other.')+
      box('<b>Intervention.</b> In the blocked treatment we set contact to zero in both predator guilds. No forelimb force, contact work or contact injury is incurred. The forelimbs still contribute to mass allocation, maintenance and developmental penalties. Both treatments permit further inheritance and change.')+
      h3('From intake to recruitment')+
      p('Claims on duplicate kills are scaled before reproduction. Local contributions depend on intake, maintenance, injury and development. Available migrants link demes. Each inherited coordinate can come from either of two sampled parents, with perturbations reflected at its allowed bounds. A counter-based random stream is addressed by block, replicate, census, location and slot. Matched keys align stochastic inputs. They do not identify the same animal after the two histories diverge.')+
      note('Setting j uses 128 keys beginning at 458309316 + 50000 k, where k runs from 0 to 11 in Table 2 order. The C17 source is in the 00F kit. The master source separates the lookup and force in contact.h, the encounter in behaviour.h and parent sampling in ledger.h. The full synthesis, pp. 4–10, describes the coupled accounts.'),'logic')
    pg('03    /    Analysis','The paired history is the unit of comparison',
       p('Each history begins with 40 focal breeding units on the northern Great Plains. Each region has 30 competitors and two prey guilds of 90 and 84 groups. We recorded adult morphology at the start of the last feeding step and counted recruits after that step. The indicators of focal presence at these two points agree for all 3,072 treatment records used here.')+
       h3('Measuring an arm before averaging')+
       p('For adult i let mᵢ be log mass relative to the reference and aᵢ the residual log forelimb coordinate. The two length ratios are Lᵢ = exp(aᵢ) and Uᵢ = exp(aᵢ + mᵢ/3). Each equals one at the reference. We divide each sum of ratios by its own pre-feeding count of adults. This preserves within-history variation and avoids substituting a function of mean body mass.')+
       p('Let dⱼᵣ be the enabled mean minus the blocked mean for replicate r in setting j. Let nⱼ count pairs with adults in both treatments and sⱼ denote the sample standard deviation of their differences. With J = 12, the target and its simulation standard error are')+
       eq(m('D = (1/J) ∑ⱼ meanᵣ(dⱼᵣ),　 SE(D) = √[∑ⱼ sⱼ²/nⱼ] / J.'),'3')+
       p('Each setting receives the same weight. Pairs are independent across the twelve blocks of pseudorandom keys by design. We report Monte Carlo variability conditional on the fixed model and qualifying pairs. Settings are deliberately chosen. The intervals do not incorporate uncertainty in physiology, ecology or choice of estimand.')+
       h3('Four ways to challenge the contrast')+
       p('We recompute with equal weights on individual pairs and omit each setting once. We split each setting by its original replicate numbers 0–63 and 64–127. For the log measure we change the mass exponent from zero to one third. Finally we bound assigned scores for missing endpoints with and without tying both members of a double loss. This last exercise changes the target from a comparison conditional on adults to a score for all assignments.')+
       box('The broader BK design preceded this directional analysis. The contact comparison, the choice to summarise absolute lengths and the sensitivity checks followed inspection of results. The halves share a design and a discovery history. Neither is an independent confirmation.',True)+
       note('No significance test is used to translate agreement among the twelve settings into a probability of a historical event. All twelve contrasts are reported on the next page.')+
       h3('Matched means')+
       p('On the matched set the average of the twelve means under contact was 0.94135 for L and 1.03731 for U. Under blocked contact these means were 1.00150 and 1.11027, respectively. The table on the next page uses unrounded data.'))

    vals=readcsv(Z/'blocks.csv')
    entries=[]
    names={'ordinary':'Mixed','wind':'Random','stable':'Stable','flip':'Reversed'}
    for r in vals:
        if r['outcome']!='L':continue
        z=next(z for z in vals if z['outcome']=='absolute' and z['cell']==r['cell'])
        entries.append([r['cell'],names[r['regime']],r['n'],r['shorter'],f(r['delta']),f(r['se']),f(z['delta']),f(z['se'])])
    pg('04    /    Matched results','Both measures fell in all twelve settings',
      lead('Mean differences were −0.06015 in adjusted length (SE 0.00557) and −0.07296 in absolute length (SE 0.00647), in ancestral units.')+
      g(2,diagram(eng),'A. One point per matched pair with both adult censuses nonempty. Quadrants give counts. B. Each row averages the paired differences for one setting. Every estimate is enabled minus blocked. Points can overlap.','arm_audit/sums.csv.gz')+
      cap('<b>Table 2.</b> The three blocks follow Table 1. L− counts pairs with lower adjusted length under contact. SE is the Monte Carlo standard error.')+
      table('Setting|Route|Pairs|L−|Δ adjusted|SE|Δ absolute|SE',entries,'work',[4,8])+
      note('Adjusted length declined in 920 pairs and increased in 555. Absolute length declined in 919 and increased in 556.'))
    pg('05    /    Sensitivity','The same survival count hid 36 changes',
      stats([('1,475','Both treatments retained the lineage'),('18 + 18','Only one retained it, equally often'),('25','Both treatments lost it')])+
      p('The two recruitment proportions were both 1,493/1,536. Agreement of totals conceals a change in outcome for 36 keys. A specific extinct population supplies no adult forelimb length. We therefore keep arbitrary missing values out of the paired comparison and assess their potential influence separately.')+
      g(3,bounds(eng),'Dots are the paired estimates. Bars assign extreme scores to all missing observations, tying double losses or letting each vary freely. Thin lines extend 1.96 Monte Carlo SE on either side of the corresponding estimate. These are pointwise diagnostics for fixed rules, without adjustment for selection.','arm_audit/scores.json')+
      p('To maximise the contrast, score an absent enabled endpoint at the upper limit and an absent blocked endpoint at the lower limit. To minimise the contrast, reverse those assignments. For L use exp(−0.65) to exp(0.84). For U the bounds additionally include the mass factors exp(−1.61/3) and exp(0.75/3). Each difference now uses all 128 assignments per setting, with equal weights across settings.')+
      table('Outcome|Double losses|Lower bound|Upper bound|SE of upper',[
         ['Adjusted','Tied','−0.08017','−0.03812','0.00653'],['Adjusted','Free','−0.10938','−0.00892','0.00853'],
         ['Absolute','Tied','−0.10309','−0.04053','0.00824'],['Absolute','Free','−0.14653','+0.00291','0.01157']],'dense')+
      note('<b>Table 3.</b> Under the widest assignment, three adjusted and four absolute setting contrasts admit a positive score. The pooled adjusted upper limit is only 1.05 simulation SE below zero. Adding 1.96 SE gives +0.00781. These bounds do not justify unconditional predictions for missing phenotypes.'))
    pg('06    /    Discussion and reproducibility','A result about a task, within a model',
       p('The median of paired differences was negative in each setting for both measures, as were both key halves. Giving each pair equal weight yielded −0.06034 and −0.07335 for L and U. Omitting one setting in turn gave ranges of −0.06232 to −0.05765 and −0.07590 to −0.06784. The same sign held in every setting for mean log length a + (⅓ − b)m throughout 0 ≤ b ≤ ⅓. This follows by linearity from the endpoint values. It need not hold for other nonlinear summaries.')+
       g(4,armmeans(eng),'A different comparison. Across the wider 72-setting reference grid, each dot is a mean among histories with adults relative to the ancestor. Counts at right are above one. These settings include the twelve contact settings. The wider grid is descriptive and shares keys across community conditions.','directions/directions.csv')+
       p('Comparison with an ancestor and comparison with a control answer different questions. On the matched set the absolute arm was longer than the ancestral reference on average under either treatment. Enabling contact left the shorter of the two means. The broader grid included 36 increases in absolute length but no increase in mean adjusted length.')+
       p('The intervention bundles work, injury and force, with a common rule for both predator guilds. Its contrast cannot identify a causal contribution from tissue costs alone, isolate effects on the focal lineage alone or attribute the outcome to direct selection on length. Extinction, indirect competition and inherited associations can all change the last adult census. Independent biological estimates of the cost of a grip and a factorial separation of the two predators would materially change the interpretation.')+
       box('<b>Replication.</b> In the compact review folder run <b>python check_arms.py</b>. Extract 00F and run <b>python atlas_controls.py</b> there. With C17, <b>python atlas_people.py</b> replays three selected pairs. A second array calculation agreed on 65 summaries to within 2 × 10⁻¹⁶. Both checks reuse the underlying simulations.'))
    pg('07    /    Transparency','Data, limitations and references',
       p('<b>Availability.</b> The compact archive contains 3,072 treatment records with sums and denominators, the 12-setting analysis, the 72-setting reference and the 00F forward checks. The full research master retains the originating arrays. Their slice addresses, offsets and hashes are in results/release/arm_audit/slices.csv. The extraction matched 15,360 shared numerical fields in 00F exactly. The portable extended edition includes the full source tree. The local bundles have no public repository identifier.')+
       p('<b>Scope.</b> The result is conditional on both treatments retaining adults. Physical feasibility of a posture cannot establish frequency of use. Model persistence carries no specific probability for an alternative Earth.')+
       p('<b>Contributor statement.</b> The project initiator framed the question and priorities. OpenAI Codex assisted literature searches, experimental design, software, simulation, analysis, checks, graphics and writing. Neither an external human replication nor a biological review is recorded. A responsible human author must verify the results and specify authorship, data rights, funding and competing interests before submission. No AI system is an author.')+
       h3('References')+
       listrefs('carpenter padian scherer fabbri sellers scan maps coast skeelsdata',extra={
          'padian':'<span class="idx">2.</span> Padian K (2022). Why tyrannosaurid forelimbs were so short: An integrative hypothesis. <i>Acta Palaeontologica Polonica</i> <b>67</b>. '+doi('10.4202/app.00921.2021'),
          'fabbri':'<span class="idx">4.</span> Fabbri M, Nebreda SM, Napoli JG et al. (2026). New short-armed troodontid sheds light on the mosaic assembly of the diverse theropod body plan. <i>Proceedings of the National Academy of Sciences</i>. '+doi('10.1073/pnas.2614965123')}))
    return d
if __name__=='__main__':study().cli()
