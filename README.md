# PROJECT APEX · Beyond Tyrannosaurus

**Would a tyrannosaur that used its arms evolve longer ones?** In this model, permitting forelimb contact yielded shorter mean arms than blocking contact in **72 of 72 settings**. In setting 318, **65 of 128** paired histories went the other way for absolute length. The sizes of the changes matter.

[Read the contact study](Forelimbs.md) · [18,432 records](records.csv) · [Original small kit](https://github.com/GundamResearch/project-apex-arms/releases/download/v1.0.1/APEX-contact-audit.zip) · [Original arrays](https://github.com/GundamResearch/project-apex-arms/releases/download/v1.0.1/BK-arrays.zip) · [Research downloads](https://github.com/GundamResearch/project-apex-arms/releases)

## Check the claims in a minute

Download or clone this repository. From its root, use Python 3.12 with assertions enabled. No GPU or extra libraries are needed for these three checks.

~~~sh
python -I -B audit.py
python -I -B sql_check.py
python -I -B Phase-I/check.py
~~~

The first two analyses use the same treatment records and different implementations. The third reconciles search totals. [Design](PLAN.md) · [Methods](METHODS.md) · [Sensitivity](stress.csv) · [Model kernel](world.c).

## II · After the boundary

[English working paper](papers/00_AfterTheBoundary.pdf) · [中文研究报告](papers/00_APEX_CN.pdf) · [Directions and individuals](papers/00_Directions_EN.pdf) · [演化方向与个体](papers/00_Directions_CN.pdf) · [Browse source](Phase-II/src)

![Forelimb length relative to the ancestral reference](figures/Arms.png)

**Two comparisons answer different questions.** Relative to the ancestor, 36 of 72 setting means increased in absolute length. All 72 declined after adjustment for body size. Comparing contact enabled with contact blocked is a different test. The paper first examined 12 ecological settings. The [expanded analysis](Forelimbs.md) covers those 12 and another 60 using saved runs. It is exploratory and reuses observations.

These simulations assume survival across the end-Cretaceous crisis. Environmental reconstructions describe Earth’s actual history. They cannot uniquely predict an alternate one. Behavioral rules and costs are model assumptions. Mean changes do not describe every animal.

## I · The cost of a lower peak

[Working paper](papers/APEX.pdf) · [Mechanics and CUDA](Phase-I/src) · [Research scripts](Phase-I/research/source) · [Search table](Phase-I/results/qualification.csv) · [Precision](Phase-I/results/screen.json)

Restoring transverse forces under 64 paired S15 histories raised median peak thigh stress by **13.69 MPa** in F27 and lowered it by **7.93 MPa** in X31. Whole-section RMS stress rose in both. A favorable peak can hide a cost elsewhere.

Across 12 runs, 12,582,912 proposals yielded 5,865,392 feasible candidates and 43,236 strict screen passes. A separate selection rule sent 49,152 candidates to dynamics. The strict count is not the size of the dynamics pool. See the paper for later tests and failed designs.

## Download by question

* [Phase I](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/APEX-I.zip) · Extract and open index.html or forces.html. Run `python -B -S source/verify.py`. Includes force histories, verification scripts, figures, film and sources.
* [Phase II](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/APEX-II.zip) · In the extracted APEX Review directory open index.html for the bilingual lab and 3D viewer. Run `python -B verify.py` then `python -B check_arms.py`. The archive includes focused replay kits, protocols, evidence tables and hardware notes.
* [Search and replay guide](DOWNLOADS.md) · Optional batch arrays, parents, seeds, selection, dynamics and smaller experiments. Source trees in Git are for inspection. Use downloaded kits for runnable layouts. Full workstation caches, third-party software and all intermediate trajectories are outside this release.

**Status** · Working papers awaiting peer review. OpenAI Codex assisted with experimental design, code, analysis, checking, figures and writing. No independent replication or institutional endorsement is claimed. Historical archive labels describe preparation before release. Cite the specific paper, version and experiment. See [media credits](figures/CREDITS.md) and each archive’s source notes for third-party terms. No blanket relicensing is implied.
