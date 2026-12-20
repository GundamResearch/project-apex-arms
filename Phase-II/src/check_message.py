"""Make a tiny, standalone decision catalogue with no dependencies."""
from experience import *
import replay_bits as check,shutil
import zipfile
BASE=CP/'portable'
def run():
    settings,_=tables()
    v=library()
    a=BASE;a.mkdir(exist_ok=True,parents=True)
    rows=[]
    for i,w in enumerate(v):
        for j,u in enumerate(w):
            rows.append(dict(id=i,shaft_scale=settings['percent'][i//15],exchange_mm=settings['mm'][i%15],
                   kg=settings['offered'][j],tilt_deg=' '.join(str(settings['tilt'][k]) for k in np.flatnonzero(u))))
    dump(a/'moves.csv',rows)
    r=get(CP/'messages.json')
    put(a/'decisions.json',{k:r[k] for k in ['whole','sorted_bins','queries','design']})
    shutil.copyfile(Path(check.__file__),a/'check.py')
    (a/'README.md').write_text('''# APEX · Which arm did I inherit?

In a terminal, change to the extracted folder and run python check.py with Python 3.10+ and assertions enabled. It needs only the standard library, uses no network and takes about a second or two on a modern desktop.

The file moves.csv lists every admissible tilt in signed degrees, from −20 to +20 in steps of 4. An empty entry means none passed. The shaft scaling is percent of the sum of the two long-bone reference chords, with the hand unchanged. Positive exchange shifts length toward the distal segment. Loads are in kg. This is the CA model with a 60° excursion, azimuth 320°, ellipsoid aspect 0.70, contact normal at 2°, friction 1, capacity multiplier 1, axial torque limits and nominal shoulder mount. It is a specific discrete set of simulated possibilities.

The file decisions.json contains constructive witnesses. Each set of identities is a hexadecimal bit set, index 0 in the least significant bit. Probes [cue, action] use zero-based cue 0–5 for loads 40–90 kg and action 0–10 for tilts −20 to +20°. A terminal list of six actions need only hit when at least one is possible. Eight messages can cover all opportunities. With only exchange available, ten ordered bins suffice and no nine arbitrary exchange classes suffice. Feedback supplies a different signal. Pass or fail on each chosen calibration trial is noiseless and deterministic for a persistent build. Calibration trials use the same menus as the endpoint. They are counted, not valued as food. Four are necessary and sufficient in the worst case when adaptive, seven if specified in advance.

The small check verifies the finite decision results by a second algorithm. It does not validate the anatomical assumptions or numerical mechanics creating the initial catalogue. Separate validations in the parent study cover those parts. No interpretation as biological memory capacity or physically observed performance is intended.
''',encoding='utf-8')
    check.run(a)
    paths=sorted(a.iterdir())
    out=ROOT/'reproduction'/'APEX Decisions.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as f:
        for p in paths:f.write(p,p.name)
    print(out.name,out.stat().st_size,sha(out))
if __name__=='__main__':run()
