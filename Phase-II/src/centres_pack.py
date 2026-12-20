from centre_ranges import *
import centres_review as review
import shutil,zipfile
K=LOC/'review'
def build():
    K.mkdir(exist_ok=True,parents=True)
    inpath=INPUT/'traits'/'arm_facts.json'
    pins=json.loads(inpath.read_text(encoding='utf-8'),parse_float=str)
    put(K/'pins.json',dict(credit=pins['credit'],source_sha256=sha(inpath),records_sha256=sha(LOC/'records.json'),
        pins=pins['pins'],axes=pins['axes']))
    for f in ['bounds.csv','records.json','verification.json']:shutil.copyfile(LOC/f,K/f)
    shutil.copyfile(Path(review.__file__),K/'check.py')
    r=review.run(K);put(LOC/'independent.json',r)
    shutil.copyfile(ROOT/'protocol/109c_centres.md',K/'derivation.md')
    (K/'requirements.txt').write_text('python-flint==0.9.0\n',encoding='utf-8')
    (K/'README.md').write_text('''# APEX · Robustness to joint-centre errors

Use Python 3.12 and run the following in this directory

    python -m pip install -r requirements.txt
    python check.py

The second command is offline. Assertions must be enabled. No GPU or numerical optimizer needed. Tested on Windows. The review uses 192-bit Arb intervals to recheck the estimates by a Schur complement, principal minors and direct quaternion rotations. The optimizer originally used 144-bit proof arithmetic and was replayed at 224 bits with an LDL test on the full matrix. Neither program has to trust the numerical accuracy of a candidate optimizer.

The three joint locations come from a digital reconstruction accompanying Sellers et al. (2017). The numbers are adapted from https://doi.org/10.6084/m9.figshare.4700275.v1 under https://creativecommons.org/licenses/by/4.0/ . See pins.json for credit. Their accuracy is unknown. All six directions and positions in the file are in the original coordinate system. Right-hand inward movement is positive y. Positive shoulder motion is about the negative of the starting axis.

Use p = elbow − shoulder, q = wrist − elbow. Rotate about the shoulder with zero elbow flexion. The change in shaft scale from 90% to 140% translates every hand point by 0.5(p + q), prior to rotation. The shift from −70 to +70 mm of distal allocation translates them by 0.14(q/|q| − p/|p|) in metres. The comparison concerns the y component after rotation of the latter vector minus the absolute y component of the former. It does not tell whether a given arm could attain the pose, or what muscle forces it could sustain.

The three radii are *independent per joint*, in 3D with a Euclidean bound. The cap refers to the half-angle of the axis set. All excursions from 60° to 72° are tested. Every positive margin given in bounds.csv is a strict universal lower bound and has a witness within 0.001 mm. A row with margin zero gives a strict guarantee at that radius and has a counterexample at a radius larger by 0.0001 mm. At cap 20° the break therefore occurs between 17.6148 and 17.6149 mm. Other brackets are 9.5553–9.5554 mm at 25° and 1.3591–1.3592 mm at 30°. These digits specify the mathematical model, not a statement of anatomical precision.

See derivation.md for the proof. records.json contains proposals and witnesses. verification.json includes specific centre displacements in millimetres. Values in bounds.csv for positivity pivots are diagnostic estimates and should not be interpreted as millimetres.
''',encoding='utf-8')
    target=ROOT/'reproduction'/'APEX Centres.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as f:
        for p in sorted(K.iterdir()):f.write(p,p.name)
    print('ready',target.stat().st_size,sha(target))
if __name__=='__main__':build()
