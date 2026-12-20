"""Export geometry and the declared mass model, not the results of a search."""
from io_apex import *
from rotation_menu import ref,arm
from shoulder_certificate import JG
from whole_hand import raw_integer
import bone_envelope as be
import numpy as np
def run():
    lib=Path(os.environ['APEX_LIB'])/'Source/Review';lib.mkdir(parents=True,exist_ok=True)
    V,J,U,C,W=ref()
    x=raw_integer('RightHand')
    av,af,bv,bf=be.compact(arm.source_default())
    q=JG/'decision/opponents.npy'
    opponents=np.load(q,allow_pickle=False)
    y=get(INPUT/'traits/arm_facts.json')
    f=lib/'rig.npz'
    np.savez_compressed(f,hand=x,upper=av,upper_f=af,girdle=bv,girdle_f=bf,pairs=opponents)
    exact=lambda v:str(round(float(v),12))
    meta=dict(axes=y['axes'],pins=y['pins'],hip_origin=arm.body.REF['hip_origin'],
       com=[[exact(k) for k in u] for u in C],kg=[exact(k) for k in W],tolerance='1e-8',
       spacer=[514,-306,-802],length_mm=18,move_nm=[-10000000,0,-4513552],
       unit='Source vertices in integer micrometres, decimal pins and segment centres in metres',
       material='Each row of pairs contains upper face, opposite girdle face and two triples of barycentric integers with sum 100000000',
       source=arm.DOI,archive=arm.SRC_SHA,sha256=sha(f),license=arm.CREDIT)
    put(lib/'declared.json',meta)
    print(meta)
if __name__=='__main__':run()
