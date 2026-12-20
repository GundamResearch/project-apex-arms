# Optional data and replays

Each Phase I batch archive holds one run. F and O denote fixed and open size, E and R guided and random sampling, and 1–3 the replicate. Each holds 16 generations of 65,536 proposals. Extract into Phase-I to populate results/search, or check directly without extraction with `python -I -B Phase-I/check.py Search-FE1.zip`. Pass multiple ZIP paths to check more. This compares all generation hashes with the run logs. The no-argument command checks the qualification totals only.

NPZ keys A and Y are 30 design rows and 23 output rows by candidate column. See variables and outputs in each run.json. Parents, leaders and elite arrays record selection. These are search outputs. Use the qualification table for the final screen, since precision changes some borderline decisions. The Selection archive contains fronts, pool and dynamics tables and arrays.

* [Search-FE1.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-FE1.zip) · [run log](Phase-I/results/search/FE1/run.json)
* [Search-FE2.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-FE2.zip) · [run log](Phase-I/results/search/FE2/run.json)
* [Search-FE3.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-FE3.zip) · [run log](Phase-I/results/search/FE3/run.json)
* [Search-FR1.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-FR1.zip) · [run log](Phase-I/results/search/FR1/run.json)
* [Search-FR2.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-FR2.zip) · [run log](Phase-I/results/search/FR2/run.json)
* [Search-FR3.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-FR3.zip) · [run log](Phase-I/results/search/FR3/run.json)
* [Search-OE1.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-OE1.zip) · [run log](Phase-I/results/search/OE1/run.json)
* [Search-OE2.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-OE2.zip) · [run log](Phase-I/results/search/OE2/run.json)
* [Search-OE3.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-OE3.zip) · [run log](Phase-I/results/search/OE3/run.json)
* [Search-OR1.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-OR1.zip) · [run log](Phase-I/results/search/OR1/run.json)
* [Search-OR2.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-OR2.zip) · [run log](Phase-I/results/search/OR2/run.json)
* [Search-OR3.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Search-OR3.zip) · [run log](Phase-I/results/search/OR3/run.json)
* [Selection.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/Selection.zip)

## Phase II

Extract each separately. Read its README before running. These are identical copies of the kits in APEX-II.zip. The ecological replay requires a C17 compiler.

* [00A_EndpointAudit.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/00A_EndpointAudit.zip)
* [00B_RerunWorlds.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/00B_RerunWorlds.zip)
* [00C_ContactSensitivity.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/00C_ContactSensitivity.zip)
* [00D_BodyReference.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/00D_BodyReference.zip)
* [00E_Pursuit.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/00E_Pursuit.zip)
* [00F_Directions.zip](https://github.com/GundamResearch/project-apex-arms/releases/download/v2.0.0/00F_Directions.zip)
