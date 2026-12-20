from transverse import *
from pathlib import Path
from decimal import Decimal
import shutil,zipfile,json
import transverse_replay as review
P=TRANS/'check'
def setup():
    P.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(Path(review.__file__),P/'check.py')
    shutil.copyfile(TRANS/'angles.bin',P/'angles.bin')
    q=INPUT/'traits'/'arm_facts.json'
    a=json.loads(q.read_text(encoding='utf-8'),parse_float=str)
    put(P/'pins.json',dict(credit=a['credit'],source_sha256=sha(q),angles_sha256=sha(P/'angles.bin'),
        pins=a['pins'],axes=a['axes']))
def check():
    setup();r=review.run(P,192);put(TRANS/'external.json',r)
if __name__=='__main__':check()


def pack():
    from io_apex import readcsv
    shutil.copyfile(TRANS/'angles.csv',P/'bounds.csv')
    (P/'requirements.txt').write_text('python-flint==0.9.0\n',encoding='utf-8')
    (P/'README.md').write_text('''# APEX · A directional effect of changing two bone lengths

## Run

Use Python 3.12 in an environment with python-flint 0.9.0. From the extracted folder run

    python -m pip install -r requirements.txt
    python check.py

The second command is offline. No GPU, mesh viewer, simulation engine, optimized search, or local path is required. Do not disable assertions. A Linux or macOS build was not tested. The checker uses 192-bit Arb balls. An ordinary text editor can open the input landmark file and the summary CSV.

## Meaning

The six input quantities are three joint positions in metres and three reference axes. The positions originate in the digital model accompanying Sellers et al. (2017), not independent measurements of an intact fossil limb. See pins.json for source and credit. These are data adapted from https://doi.org/10.6084/m9.figshare.4700275.v1 under https://creativecommons.org/licenses/by/4.0/ . The accompanying derivation and code are for reproducibility. No affiliation or endorsement is implied.

p points from shoulder to elbow. q points from elbow to wrist. q_e is q rotated through the elbow angle. Increasing both shafts by a fraction translates the hand by that fraction times p + q_e. Transferring length from the upper to the lower shaft translates the hand by that length times q_e/|q| − p/|p|. Compare these vectors after rotation about the shoulder. Unit = 1 normalizes both vectors to one unit of Cartesian movement at each elbow flexion. Unit = 0 uses the original 90–140% vs −70 to +70 mm grid spans, i.e. one half the first vector vs 0.14 m times the second. The rigid hand and the fixed elbow spacer cancel.

The reference positive shoulder swing is about the negative of the supplied shoulder axis. Consider every axis in a 20° cap about that direction and every position throughout the stated shoulder and elbow intervals. The y direction points medially from the right arm. Winner "exchange" guarantees inward displacement larger than the absolute displacement from growth, by more than the indicated margin. Winner "scale" guarantees outward change larger than the absolute change from exchange. For scale entries growth moves the right hand away from the midplane. Margins are fractions on unit rows and metres otherwise.

Locked elbow, original spans. Scale dominates from 0 to 6.94196° of shoulder rotation. Exchange dominates from 24.45043° to 72°. Between these regimes the axis can change the answer. At 60–72° the unflexed exchange magnitude wins by at least 43.6 mm. An all-axis guarantee holds through 18.09153° of elbow flexion at 60°. A counterexample occurs at 18.09154°. The unit comparison has a different answer. With flexion anywhere in 0–67.5° the normalized exchange wins throughout 54.38030–72°.

These sharp transitions describe the exact digital parameters. No paleontological precision of these magnitudes is assumed. The comparisons do not require that a joint can physically attain the pose and do not test collision, muscle loads, stable grip or fitness. See the other APEX analyses for those filters.

## Why rechecking coefficients is enough

Write z = tan(t/2) for shoulder excursion t. Let u be a signed sum or difference of the two comparison vectors and m the tested margin. The y component of the rotated u minus m, multiplied by 1+z², is quadratic in z. With i and j set to the two endpoints l,l then l,h and h,h of the z interval, the three Bernstein coefficients are

    C(a) = (1−ij)u_y − (1+ij)m + (i+j)(u × e_y)·a + 2ij a_y(a·u).

They are quadratic functions of the unit axis a. The certificate supplies numbers λ and ν with ν ≥ 0. The checker verifies by all leading principal minors that C(a) + λ(a·a−1) − ν(a·a0−cos 20°) is a strictly positive definite homogeneous quadratic in (a,1), for every elbow angle in the cell. The first added term vanishes on the unit sphere and the second is nonpositive on the cap around a0. Thus all three Bernstein coefficients are positive there. The Bernstein weights on the interval are nonnegative and sum to one.

The file angles.bin is zlib-compressed JSON. The checker tests contiguous coverage with exact rational endpoints, independently constructs elbow and shoulder rotations with quaternions, and subdivides whenever the interval evaluation is too wide. Opposite-order witnesses are checked by direct rotation across the full claimed witness interval. The checker does not call the original multiplier search or the original positivity routine.
''',encoding='utf-8')
    out=ROOT/'reproduction'/'APEX Directions.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as f:
        for p in sorted(P.iterdir()):f.write(p,p.name)
    print('ready',out.stat().st_size,sha(out))
if __name__=='__main__':pack()
