# PROJECT APEX · Beyond Tyrannosaurus

**How much could the body of *T. rex* change, and what might its descendants have evolved if they survived the end of the Cretaceous?** We tested whole-body designs, then modeled populations competing for food. A design that lowers stress in one bone can shift the load elsewhere. A learned behavior can help catch prey yet cost a lineage more than it gains.

[**Biomechanics paper**](papers/APEX.pdf) · [**Evolution paper**](papers/00_AfterTheBoundary.pdf) · [中文报告](papers/00_APEX_CN.pdf) · [**Run a simulation**](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/00B_RerunWorlds.zip) · [**All downloads**](https://github.com/GundamResearch/project-apex-arms/releases)

| Research question | Scale of the test | Explore |
|---|---|---|
| Which body designs survive the first mechanical screen? | **12,582,912** proposals across 12 runs | [Search code](Phase-I/src/search.py) · [Run totals](Phase-I/results/qualification.csv) |
| What changes under motion and load? | **49,152** designs selected for dynamics | [Solver](Phase-I/src/dynamics.py) · [Results](Phase-I/results/dynamics.json) |
| How do predators change alongside prey and rivals? | **26** heritable traits per predator guild · **72** ecological settings | [Ecology engine](world.c) · [Illustrated results](papers/00_Directions_EN.pdf) |
| When does learning pay for itself? | **52** stress tests · **512** random keys per condition | [Learning rule](world.c#L697-L729) · [Paper, p. 17](papers/00_AfterTheBoundary.pdf#page=17) |
| Does using the forelimbs favor longer arms? | **18,432** treatment records in a follow-up analysis | [Forelimb audit](Forelimbs.md) · [Data](records.csv) |

**Public archive** · [Phase I lab and data · 235 MB](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/APEX-I.zip) · [Phase II papers, 3D lab and replay kits · 412 MB](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/APEX-II.zip) · [Optional raw arrays and run logs](DOWNLOADS.md). Counts describe different stages and overlapping experiments. They cannot be added as independent trials.

![Side view of the digital tyrannosaur used in the Phase I exhibit](figures/tyrannosaur.webp)

## I · Can a better design move the problem elsewhere?

Of the 12.58 million proposed designs, [5,865,392 met feasibility constraints](Phase-I/results/screen.json) and 43,236 passed the strict screen. The dynamics pool used a separate selection rule. The [12 batch archives](DOWNLOADS.md) record 16 generations per run with 65,536 proposals per generation, including parameters, outputs and parent indices.

Under 64 paired load histories, restoring sideways forces changed peak thigh stress by a median of **+13.69 MPa** in design F27 and **−7.93 MPa** in X31. Stress averaged across the section by the root-mean-square measure rose in both. A lower peak alone is a poor reason to declare a winner.

[77-page study](papers/APEX.pdf) · [Model and CUDA code](Phase-I/src) · [Research scripts](Phase-I/research/source) · [Input tables](Phase-I/data/inputs) · [Selection and dynamics arrays](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Selection.zip)

## II · What changed over simulated generations?

**Body proportions.** In the main community model, necks and forelimbs became shorter relative to body scale, while investment in neck muscle and tooth crowns increased. Mean absolute arm length exceeded the ancestral reference in **36 of 72** settings. After accounting for body size, it fell below the reference in **all 72**. These means describe histories with surviving adults.

[English synthesis · 46 pages](papers/00_AfterTheBoundary.pdf) · [中文研究报告](papers/00_APEX_CN.pdf) · [Individual profiles](papers/00_Directions_EN.pdf) · [演化方向图谱](papers/00_Directions_CN.pdf) · [Source tree](Phase-II/src)

![Absolute and size-adjusted arm lengths across ecological settings](figures/Arms.png)

**Learning.** The model compared active learning with two controls. When the control still paid for learning capacity, 48 of 52 stress conditions showed a positive effect on lineage persistence. With expression costs included in the comparison, 23 showed a clear gain and one showed a clear loss. On unpredictable routes, the estimated net change was **−10.94 percentage points**. These selected scenarios do not estimate how common such environments were.

**Forelimb contact.** The [original paper](papers/05_ArmContact.pdf) compared contact enabled versus blocked in 12 settings. The [expanded audit](Forelimbs.md) reused saved runs across 72. Both mean length measures were lower with contact enabled in every setting. Yet in setting 318, absolute arm length increased in **65 of 128** matched histories. Large changes can outweigh more frequent small changes. This intervention answers a different question from the comparison with the ancestor.

[Contact rule](world.c#L650-L674) · [Methods](METHODS.md) · [Protocol](PLAN.md) · [Sensitivity](stress.csv) · [Original audit kit](https://github.com/GundamResearch/project-apex-arms/releases/tag/v1.0.1)

## Four more questions in the archive

| Working paper | What it tests |
|---|---|
| [Generation times](papers/01_Replacement.pdf) | Can stationary life tables support the generation times used in abundance estimates? |
| [Grasp under uncertain loads](papers/02_OneReading.pdf) | How many different grasping motions does a reconstructed forelimb need? |
| [One moment, many teeth](papers/03_OneMoment.pdf) | Can several teeth sustain high pressure at the same time under a shared jaw moment? |
| [One bit about an arm](papers/04_OneBit.pdf) | When is knowing how length is divided between segments more useful than knowing total length? |

## Reproduce a result

**Run the model forward.** Extract the [23 MB ecology kit](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/00B_RerunWorlds.zip) into a writable directory and run `python run_world.py` there. Use Python 3.10+, a C17 compiler and about 2 GB of free memory on a 64-bit little-endian machine. The runner compiles [world.c](world.c) and checks two previously selected histories against archived outputs. One lineage persists and one disappears. These examples test the implementation, not extinction frequency.

**Check stored results.** Clone this repository or extract the GitHub source ZIP. In the root, run the three commands below with Python 3.12. They use only the standard library. The first two independently calculate the same comparisons from shared records. The third checks search totals.

~~~sh
python -I -B audit.py
python -I -B sql_check.py
python -I -B Phase-I/check.py
~~~

## Download by question

* [Phase I](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/APEX-I.zip) · Extract and open index.html or forces.html. Run `python -B -S source/verify.py`. Includes force histories, verification scripts, figures, film and sources.
* [Phase II](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/APEX-II.zip) · In the extracted APEX Review directory open index.html for the bilingual lab and 3D viewer. Run `python -B verify.py` then `python -B check_arms.py`. The archive includes focused replay kits, protocols, evidence tables and hardware notes.
* [Search and replay guide](DOWNLOADS.md) · Optional batch arrays, parents, seeds, selection, dynamics and smaller experiments. Source trees in Git are for inspection. Use downloaded kits for runnable layouts. Full workstation caches, third-party software and all intermediate trajectories are outside this release.

**Interpretation.** Survival across the end-Cretaceous crisis is an assumption. Our environmental inputs sample reconstructions of actual Earth. The results describe conditional possibilities in this model family.

**Status** · Working papers awaiting peer review. OpenAI Codex assisted with experimental design, code, analysis, checking, figures and writing. No independent replication or institutional endorsement is claimed. Historical archive labels describe preparation before release. Cite the specific paper, version and experiment. See [media credits](figures/CREDITS.md) and each archive’s source notes for third-party terms. No blanket relicensing is implied.

[Review questions](REVIEW.md) · [Companion study on Acrocanthosaurus](https://github.com/GundamResearch/project-titan)
