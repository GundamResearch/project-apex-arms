# From a stored simulation to a number

## Repeat one pair with a calculator

Filter records.csv to setting 318 and rep 0. The key is 458459316. Contact enabled gives 377 adults and a sum of 412.6056605440093 absolute ratios. Blocked contact gives 368 and 469.33614686174053. The first mean minus the second is −0.18092524. Average those differences over all 128 matched keys in that setting for −0.01971426. Count strictly positive differences for 65. Do not divide by recruits. Different numbers of animals in each history make averaging all animals a different question.

## Dictionary

- block combines a food and development schedule (usual, thin or delayed) with a route regime (ordinary, wind, stable or flip). The latter three represent random, stable or reversing routes. Resource bundles change multiple parameters.
- guild starts with H for evolving prey or H0 for fixed prey. Suffix R means an evolving rival, R0 a fixed rival and no suffix an absent rival. Fixed refers to the evolution switch.
- setting identifies the reference branch. cell addresses the actual saved treatment. rep ranges from 0 to 127. seed is the planned random key, reused within a block. Shared keys couple the inputs without requiring identical subsequent events.
- on is 1 for contact available and 0 for blocked. Both sides retain the limb. adults counts the final exposed adults of the focal lineage. recruits counts their subsequent replacements. Presence agrees for these records. Absent adults have zero sums and no defined mean.
- For individual log mass m relative to the 7,206.50 kg reference and log arm coordinate a, sum_L adds exp(a) and sum_U adds exp(a + m/3) over the adults. The ancestral value is one on either scale. Dividing by the number of adults comes after exponentiation.
- In settings.csv, both, only_on, only_off and neither count the four presence patterns. L and U average paired differences where both populations have adults. The common columns retain only keys with all six comparisons defined. In stress.csv, reverse_pairs counts strictly positive differences. Each simulation SE is the sample standard deviation of the paired differences divided by the square root of the pair count.
- For stress scores, replace each missing endpoint independently by its minimum or maximum, including two absent sides. Average over all 128 planned keys. Log limits are [−0.65, 0.84] for L and [−0.65 − 1.61/3, 0.84 + 0.75/3] for U. Exponentiate before scoring. These deliberately broad bounds do not impose joint body feasibility.

## Check the stored arrays

The companion BK-arrays.zip contains the frozen plan, 96 source shards and their metadata. Some shards contain adjacent conditions that are outside this analysis. Place it one directory above this folder. With NumPy available run

    python -B extract.py ../BK-arrays.zip

The script checks addresses, control settings and hashes, then reproduces records.csv byte for byte. The planned inputs for each matched comparison must differ only by the contact switch. The archive SHA-256 is 8b4ce028fa2685641cd1bbdc590ac6f4a5b0cc94b3a030f7649958fe1e93f88e. File hashes check consistency against this edition. They cannot establish when data were generated or whether the modelling choices are correct.

## Inspect the simulator

The copy of world.c contains the shared numerical kernel. Search for C_CONTACT, C_CONTACTCOST and C_ARMRISK. Inspect grip_site, the holding threshold, the added stress and the work term together. genes.csv and parameters.csv list model coordinates and defaults. Per-cell overrides are in the companion plan. The shared reconstruction, cost law and environmental inputs limit transfer to biology.

A separate earlier forward replay kit, 00F_Directions.zip, has SHA-256 a69f8673da197e4cc1579c987f5a7ee41ad4a491780a908fd877ee1e496ef196. It includes a C17 driver, compiled inputs, third-party credits and instructions. When available, extract that kit separately and run python atlas_people.py with a supported compiler. It reruns six selected treatment histories in settings 332, 672 and 1012. It does not regenerate these 18,432 assignments. This repository supports endpoint verification even without the replay kit.

## Interpretation

The cost and force laws are hypotheses. Stan is a reconstructed reference. The source studies do not measure the evolutionary contrast tested here. Relevant background includes [Sellers et al.](https://doi.org/10.7717/peerj.3420), [Gignac and Erickson](https://doi.org/10.1038/s41598-017-02161-w) and [Snively et al.](https://doi.org/10.7717/peerj.6432). No implication of endorsement is intended.
