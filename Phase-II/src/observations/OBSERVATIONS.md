## Supplement · movement error and a supported probe

Run `python observe.py` in the same folder as `run.py`. No extra packages or data are required. A typical review runs both commands. The first establishes the zero-movement-error baseline and the lower bounds on menu size. The second recomputes the new exclusions, sufficient motions and observation rules. Notation and assumptions follow README.md.

The executed axis may differ from the command by up to h degrees in any direction. This angle stays constant within a movement. The two shoulders execute reflected copies. The entire uncertainty disk must lie in the cone. The ellipsoid is still presented in the pose required by the actual mass and **realized** motion. This strong assumption makes these results upper limits on the ability to cope with presentation errors.

| Bounded cue error (kg) | Directional error (°) | Minimum space (mm) | Minimum squeeze ratio | Smallest guaranteed menu |
|---:|---:|---:|---:|---:|
| 1.5 | 0.10 | 10 | 1.025 | 2 |
| 6 | 0.02 | 9 | 1.025 | 2 |
| 6 | 0.02 | 10 | 1.025 | 4 |
| 6 | 0.10 | 10 | 1.025 | Impossible |
| 6 | 0.10 | 9.5 | 1.025 | 3 |
| 6 | 0.10 | 10 | 1.001 | 3 |

For positive results the lower bounds carry over from the original problem, since zero movement error is possible. Files with conditional assignments in caps.py give the matching upper bounds. For the exclusion take reading 74 kg. Both 68 and 80 kg must be served by the same command. The polar domain of commanded axes is covered exactly by recursive rectangles. At either of the two radial error endpoints, loss of even one of the two required masses is enough to disqualify a rectangle. The same check finds that even a known 80 kg mass cannot be guaranteed for h = 2°. These are sufficient tests for impossibility. They cannot certify a solution by failing to find an obstruction.

The positive calculation in caps.py uses quaternion rotation, interval Newton contraction, integer support bounds and a cover in three variables. An error disk is enclosed by the square of angular deviations x and y in a local coordinate frame, where cos(distance) = cos(x) cos(y). Only cells certified outside the disk are dropped. For the swept shoulders the application implementation cap_geometry.py is replayed with new subdivisions and stop angles. For a triangle at radius ≤411 mm, the rotation interpolation errors in arc angle, x and y together are at most 411 mm × (Δarc² + 3Δx² + 3Δy²)/8 with widths in radians. Bound the norm of both axis derivatives by one in Rodrigues' formula. The factor three bounds the second derivative with respect to either axis variable when arc ≤60°. Integer projections test the convex hull of the eight corner triangles enlarged by that margin and 2 nm for rounding.

A further test permits a preliminary supported contact, complete withdrawal and re-presentation if needed. Command **small** at first. The object is held by an external stand that initially carries the full weight. A 45 N inward squeeze per side is sufficient for a probe under the stated friction and force limits. If the indicated angle of contact is at least 46.45°, keep that motion and load. Otherwise withdraw and switch to **large**. This works with angular observation error up to 0.25° and movement error up to 0.1°, given the reset conditions. No mass reading is required to select a motion. Force sharing after selection remains ideal.

The contact stop decreases with mass at a fixed realized axis because the hand moves monotonically inward. For every permitted first axis, the point has not yet reached the 70 kg transverse position at 46.70° and has already reached the 73 kg position by 46.20°. The 70–73 kg overlap allows either choice. The interval tests in reflex.py verify the signs directly. Unknown density spoils the mass interpretation. A 70 kg and a 73 kg object have identical volume at densities 950 × (1 ∓ 3/143) kg/m³ respectively. The weights must then be re-evaluated at that common geometry. Neither failure nor success for the altered physical task follows from this observation alone.

The full project also includes axial and body-envelope checks and an assessment of shoulder surface opposition. The compact review covers the arm, load and scapulocoracoid assembly. No allowance for an escaping prey item, soft tissues or unknown joint mobility is implicit. Results describe an ideal active sensing task. There is no test of intelligence in extinct animals here.
