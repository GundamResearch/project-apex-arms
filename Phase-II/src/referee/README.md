# PROJECT APEX
## Can a choice of shoulder axis substitute for a precise cue?

A small computational review of the contact, separation and decision arguments. Tested with Python 3.12, NumPy and python-flint. The tested versions are in requirements.txt. No CUDA installation, internet access or manuscript repository is needed once the packages are present.

```text
python -m pip install -r requirements.txt
python run.py
```

The command checks the original files against SHA256.tsv and writes fresh results to replay/. Run with assertions enabled in a writable folder. Set APEX_REVIEW to choose another output directory. For a second precision, set APEX_PROOF_PREC to 224 and APEX_SUBSET to 20 before running. Hashing detects file changes relative to this copy. It cannot establish authorship.

### What is being tested?

Two reflected forelimbs grasp a presented homogeneous ellipsoid. Its mass ranges continuously from 30 to 80 kg. Density is 950 kg/m³. The transverse semiaxis b sets both other semiaxes to 0.7 b. Hard-hand contact is restricted to a supporting plane with normal inclined down by 2° from the inward lateral. Both actions and collision tests use the reconstructed right arm and a reflected copy. An 18 mm forearm translation compensates for an overlap at the original elbow. For both arms and all tests here, the shoulder system and object are translated together −10 mm along x and −4.513552 mm along z. This sensitivity setting was chosen by a geometric search. It preserves the lateral equation and internal lever arms. None of these modifications estimates a soft tissue measurement.

One action chooses a constant shoulder axis within 20° of the nominal axis and turns from the mounted pose until contact, at most 60°. Elbow and wrist angles stay at zero. The two contacts bear gravity statically with no external support on the load. Static friction coefficient 1, joint limits 360, 189 and 54 N m along the axes, 360 N m total shoulder moment, 650 N per contact normal. At the right hand the force on the load is (0,S,mg/2). Moment and force balance require equal vertical and opposite inward forces, with zero longitudinal force. The minimum lateral squeeze is (mg/2) tan 47°. The tested policy requires at least a specified multiple of this squeeze. The positive constructions use exact force values conditional on the actual load. The gap threshold is the smallest permitted distance between any humeral and scapulocoracoid triangle. Soft tissue, cartilage, joint congruence and an ability to sense or control these exact forces are not established.

Before the attempt the only input selecting the action is a scalar cue s, satisfying |s−m| ≤ e. Stroke length stops at contact even if s differs from m. The target is presented in the pose appropriate to this idealized grasp. The caller does not have to predict the angle from s. This favorable rule is part of the model. Menus consist of fixed axes, and the question concerns guaranteed performance on the first attempt for every permitted mass and cue.

### Reading the results

At e = 6 kg and a 2.5% minimum excess squeeze, the minimum number of axes is as follows. Rows cover proven values only. Intermediate thresholds are unresolved.

| Required space | Minimum axes |
|---|---:|
| 0–9 mm | 2 |
| 9.5–9.89 mm | 3 |
| 10–10.03 mm | 4 |
| 10.1 mm and higher | No menu guarantees success |

At 10 mm and e = 6 kg, reducing the required reserve to 0.1% gives exactly three. This is a test of sensitivity to assumptions. A larger space may impair articular engagement. These are surfaces of a reconstruction. The bounds neither establish a living range of motion nor estimate evolutionary probabilities.

1. **positive.py** verifies a continuum of successful postures per axis. It uses quaternion rotation with bisection of the contact angle, full integer supporting projections and adaptive interval subdivision of mass. The speed test keeps the whole moving hand behind the final contact plane until the chosen instant. The roots bracket the first encounter. Force and moment tests cover all masses in each cell.
2. **bilateral.py** calls the original **bone_envelope.py** with a fresh angular subdivision. This is a replay, shared code with the main study. Chord interpolation of a circular trajectory has maximum deviation at most radius times the squared interval width in radians divided by eight. The swept triangle is thus contained in the convex hull of its two endpoint triangles plus a ball of that radius and the coordinate rounding allowance. Exact integer separating projections exclude each surviving pair of faces. Candidate normals can be suboptimal, which would force more subdivision. The millimetre thresholds are assumptions.
3. **negative.py** is a second implementation of the lower bounds. A Cartesian square covers a disk of possible axes, including all azimuths. Only squares wholly outside the disk may be dropped for that reason. A support calculation first screens all 14,881 hand vertices. For each remaining cell of axes, interval Newton steps enclose possible times for each load independently. Elbow effort and shoulder obstruction are necessary tests. For the latter a single pair of material points too close is sufficient. Triangle indices and rational barycentric weights are checked against the archived geometry. A heuristic selects a candidate. Only real-ball inequalities exclude a cell. Each successful proof accounts for exactly the area of the entire square. The main study instead uses the polar cone and an analytic inverse.
4. **menu.py** checks rational lower and upper bounds. For each listed cue, any mass in its uncertainty interval could be true. If two cues together contain a forbidden pair of masses, they cannot be assigned the same action. If just one cue contains such a pair, no first-try guarantee is possible. Conversely, adjacent positive intervals overlapping by at least 2e give explicit switches at their overlap midpoints. Smaller error or clearance requirements preserve feasibility. Lower bounds transfer to larger requirements.
5. **feedback.py** enumerates binary outcomes for an optimistic retry. If a failure is harmless and a second trial is available with probability 1−p after a miss, random ordering of two covering actions guarantees probability at least 1−p/2. With two actions this is sharp where the necessary menu for one try exceeds two. Either some mass is uncovered, or an ambiguous cue forces opposite first actions for two possible true states. The less frequently selected action then has probability at most one half. When one cue contains a forbidden pair, the upper bound applies to any number of first options. The return motion and costs of a real injury are not simulated. The cost table uses unit benefit, prices per attempted motion and equal charges per stored extra action. It describes decision rules, not dinosaur learning ability.

### Scope of the package

The component checks are intentionally small. The full archive contains separate whole-body and target-clearance controls, original simulations and the complete axial meshes. This kit omits those large tests, moving prey, transient impact, tissue mechanics and evolutionary simulation. The independent computations share one specified geometric model, parameter assumptions and numeric library. They are not independent anatomical evidence or external peer review.

The forensic data file data/rig.npz contains only numeric arrays in documented units. The mesh source, transformations and license are recorded in data/declared.json and CREDIT.md. The nominal mass and centre inputs are fixed decimals with small numerical boxes. The boxes describe rounding sensitivity, not biological uncertainty. Code and manuscript were prepared with AI assistance and require human review before submission.
