# Would using its arms favor a longer-armed tyrannosaur?

**PROJECT APEX · Reanalysis of Research Log 07 · 20 December 2026**

In this simulation, allowing forelimb contact yielded shorter mean arms in all 72 comparisons with contact blocked. The same direction held for both absolute and size-adjusted length. In **setting 318**, however, the absolute length increased in 65 of 128 matched pairs. The average difference was still negative. Anyone can inspect those 128 pairs.

This repository contains an exploratory analysis of previously simulated populations. Its authors used OpenAI Codex for design, implementation, checking and writing. No independent replication, external expert endorsement or peer review is claimed. The result describes one model family conditional on survival across the K–Pg boundary. The 264 environmental exposures sample reconstructions of actual Earth. They cannot tell us how a world without the impact would have developed.

[Download the small audit kit](https://github.com/GundamResearch/project-apex-arms/releases/download/v1.0.1/APEX-contact-audit.zip) · [Original arrays, 107 MB](https://github.com/GundamResearch/project-apex-arms/releases/download/v1.0.1/BK-arrays.zip) · [Review questions](REVIEW.md)

## Try to disprove the result

Download or clone this directory. In a terminal with CPython 3.12 run

    python -I -B audit.py
    python -I -B sql_check.py

Both commands use only the standard library. They work offline. The first verifies SHA-256 hashes and calculates all 72 estimates on two populations. The second uses SQLite joins and checks 288 estimates plus 144 sensitivity rows. Both share the input records. Passing both tests establishes computational consistency within this project.

- [All 18,432 treatment records](records.csv) include the sums, denominators, planned keys and losses. [The 72 results](settings.csv) and [sensitivity checks](stress.csv) are plain CSV.
- [How the numbers were obtained](METHODS.md) explains the denominator, scenario definitions, raw file check and simulation replay. [The extension protocol](PLAN.md) was recorded locally before this extraction, after earlier results were known.
- [The contact rule](world.c#L650-L674) makes this result biologically debatable. Added force can help retain prey. Longer reach enters the cost and injury equations directly. Both predator guilds receive the switch when present. This comparison cannot isolate any of these mechanisms.
- [Review request and reporting form](REVIEW.md) gives a concrete task for a numerical reviewer and a separate question for a palaeobiologist.

## What changed since Log 07?

The original contact comparison used **12** settings with evolving prey and a rival. A separate 72-setting comparison measured change from the ancestor. This extension compares **contact on versus off** in all six community designs using the existing runs. The original 12 sit inside the 72. The extension adds 60 setting contrasts and no new simulation runs.

| Prey | Rival | Matched with adults | Adjusted difference | Absolute difference |
|---|---|---:|---:|---:|
| Fixed | Absent | 1,498 | −0.06051 | −0.05159 |
| Evolving | Absent | 1,497 | −0.05247 | −0.05616 |
| Fixed | Fixed | 1,486 | −0.06832 | −0.05873 |
| Evolving | Fixed | 1,485 | −0.06453 | −0.06948 |
| Fixed | Evolving | 1,487 | −0.05497 | −0.04871 |
| Evolving | Evolving | 1,475 | −0.06015 | −0.07296 |

Each row weights 12 settings equally. A difference of −0.06 means six hundredths of the ancestral reference unit. It does not imply a 6% decline from the blocked group. The same 1,536 planned random keys recur in all six rows. Treating 72 signs as independent trials would overstate the evidence.

## Where the headline breaks down

- Among 8,928 comparable pairs, 3,372 had a positive adjusted difference and 3,455 a positive absolute difference. In the original 12 settings, 492 pairs increased on both measures.
- Restricting every comparison to the 1,424 keys with adult populations in all 12 treatments per key preserves both negative mean signs in every setting. This selects a more persistent subset.
- A nominal mean ± 1.96 simulation standard errors reaches zero in 13 of 72 adjusted comparisons and 14 of 72 absolute comparisons. These intervals describe simulation noise only. No multiplicity correction was applied.
- If every missing adult endpoint is independently scored at the most adverse permitted extreme, 17 adjusted and 20 absolute comparisons can reach or cross zero. Extinct populations have no measurable arm length.
- A consistent sign across ecological settings could reflect a shared cost formula. A compelling next test would separate holding force, work and injury under alternative length scaling, then test on fresh keys. No such causal explanation is claimed here.

This focused release covers the forelimb comparison. It does not establish the wider claims about neural investment, the life-table analysis or workstation performance.
